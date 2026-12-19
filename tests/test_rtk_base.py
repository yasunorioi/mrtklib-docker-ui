"""Tests for the RTK base-station registry + coordinate API (backbone)."""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from mrtklib_web_ui.main import app
from mrtklib_web_ui.api import rtk_base

MAC = "aabbccddeeff"


@pytest.fixture
def client(tmp_path, monkeypatch):
    # Redirect the /workspace-backed storage to a tmp dir for the test.
    monkeypatch.setattr(rtk_base, "RTK_BASE_DIR", tmp_path / "rtk_base")
    monkeypatch.setattr(rtk_base, "STATIONS_FILE", tmp_path / "rtk_base" / "stations.json")
    # Default to no caster so a coord poll does not auto-start logging; tests
    # that exercise auto-start set MRTK_RTK_CASTER themselves.
    monkeypatch.delenv("MRTK_RTK_CASTER", raising=False)
    return TestClient(app)


def test_first_coord_poll_registers_new(client):
    r = client.get(f"/api/rtk-base/{MAC}/coord")
    assert r.status_code == 200
    assert r.json() == {"status": "none"}

    stations = client.get("/api/rtk-base/stations").json()
    assert len(stations) == 1
    st = stations[0]
    assert st["mac"] == MAC
    assert st["state"] == "new"
    assert st["mountpoint"] == MAC  # kit self-names by MAC when none reported
    assert st["coord_status"] == "none"
    assert st["first_seen"] and st["adopted_at"] is None


def test_mac_canonicalized_and_validated(client):
    # Colon form is accepted and canonicalized to bare lowercase hex.
    assert client.get("/api/rtk-base/AA:BB:CC:DD:EE:FF/coord").status_code == 200
    assert client.get("/api/rtk-base/stations").json()[0]["mac"] == "aabbccddeeff"
    # Malformed MACs are rejected (also blocks path traversal).
    assert client.get("/api/rtk-base/nothexnothex/coord").status_code == 400
    assert client.get("/api/rtk-base/aabb/coord").status_code == 400


def test_adopt(client):
    client.get(f"/api/rtk-base/{MAC}/coord")  # register as new
    r = client.post(f"/api/rtk-base/{MAC}/adopt", json={"friendly": "eniwa-f9p"})
    assert r.status_code == 200
    body = r.json()
    assert body["state"] == "active"
    assert body["friendly"] == "eniwa-f9p"
    assert body["adopted_at"]
    # Adopting an unseen station is a 404.
    assert client.post("/api/rtk-base/010203040506/adopt", json={}).status_code == 404


def test_set_and_read_coord(client):
    client.get(f"/api/rtk-base/{MAC}/coord")
    rtk_base.set_coord(MAC, {
        "status": "ready", "frame": "JGD2011",
        "ecef": {"x": 1.0, "y": 2.0, "z": 3.0},
    })
    r = client.get(f"/api/rtk-base/{MAC}/coord").json()
    assert r["status"] == "ready"
    assert r["ecef"]["x"] == 1.0
    # coord_status is reflected in the operator list.
    assert client.get("/api/rtk-base/stations").json()[0]["coord_status"] == "ready"


def test_delete(client):
    client.get(f"/api/rtk-base/{MAC}/coord")
    assert client.delete(f"/api/rtk-base/{MAC}").status_code == 200
    assert client.get("/api/rtk-base/stations").json() == []
    assert client.delete(f"/api/rtk-base/{MAC}").status_code == 404


def test_log_requires_caster(client, monkeypatch):
    monkeypatch.delenv("MRTK_RTK_CASTER", raising=False)
    r = client.post(f"/api/rtk-base/{MAC}/log", json={"duration_hours": 1})
    assert r.status_code == 400 and "caster" in r.json()["detail"].lower()


def test_log_rejects_bad_duration(client):
    r = client.post(f"/api/rtk-base/{MAC}/log", json={"duration_hours": 0})
    assert r.status_code == 400


def test_log_kicks_background_job(client, monkeypatch):
    monkeypatch.setenv("MRTK_RTK_CASTER", "caster:2101")
    from mrtklib_web_ui.services import rtk_base_logger

    async def _noop(*a, **k):
        return {"status": "ready"}

    monkeypatch.setattr(rtk_base_logger, "run_logging_job", _noop)
    r = client.post(f"/api/rtk-base/{MAC}/log", json={"duration_hours": 2})
    assert r.status_code == 200 and r.json()["status"] == "logging"


# ── pending (precise ephemeris) + retry orchestration ────────────────────────

def test_pending_stations_lists_only_waiting(client):
    client.get(f"/api/rtk-base/{MAC}/coord")  # register
    rtk_base.set_coord(MAC, {
        "status": "pending", "obs_path": "/workspace/x.obs",
        "obs_year": 2026, "obs_doy": 353,
    })
    # a ready station must not be listed as pending
    client.get("/api/rtk-base/010203040506/coord")
    rtk_base.set_coord("010203040506", {"status": "ready"})

    pend = rtk_base.pending_stations()
    assert [p["mac"] for p in pend] == [MAC]
    assert pend[0]["obs_path"] == "/workspace/x.obs"
    assert pend[0]["obs_year"] == 2026 and pend[0]["obs_doy"] == 353


def test_retry_pending_reruns_existing_and_skips_missing(client, monkeypatch, tmp_path):
    obs = tmp_path / "x.obs"
    obs.write_text("obs")

    client.get(f"/api/rtk-base/{MAC}/coord")
    rtk_base.set_coord(MAC, {"status": "pending", "obs_path": str(obs)})
    # a pending station whose logged obs was cleaned up is skipped, not re-run
    client.get("/api/rtk-base/010203040506/coord")
    rtk_base.set_coord("010203040506", {"status": "pending", "obs_path": str(tmp_path / "gone.obs")})

    async def _noop(*a, **k):
        return None

    monkeypatch.setattr(rtk_base, "_kick_ppp", _noop)
    monkeypatch.setattr(rtk_base, "resolve_path", lambda s: Path(s))
    monkeypatch.setattr(rtk_base, "is_within", lambda p, root: True)

    r = client.post("/api/rtk-base/retry-pending")
    assert r.status_code == 200
    body = r.json()
    assert body["retried"] == 1 and body["stations"] == [MAC]


def test_retry_pending_none_waiting(client):
    r = client.post("/api/rtk-base/retry-pending")
    assert r.status_code == 200
    assert r.json() == {"retried": 0, "stations": []}


# ── auto-start logging on first coord poll (one-tap UX) ──────────────────────

def test_coord_poll_no_autostart_without_caster(client):
    # No caster configured: a poll just registers the station, status stays none.
    assert client.get(f"/api/rtk-base/{MAC}/coord").json() == {"status": "none"}


def test_coord_poll_autostarts_logging_once(client, monkeypatch):
    monkeypatch.setenv("MRTK_RTK_CASTER", "caster:2101")
    scheduled = []

    def fake_create_task(coro):
        coro.close()  # we only assert it was scheduled; don't run the job
        scheduled.append(1)

    monkeypatch.setattr(rtk_base.asyncio, "create_task", fake_create_task)

    # First poll reserves the station (status -> queued) and kicks one job.
    assert client.get(f"/api/rtk-base/{MAC}/coord").json()["status"] == "queued"
    # A rapid second poll sees the reservation and must not double-kick.
    assert client.get(f"/api/rtk-base/{MAC}/coord").json()["status"] == "queued"
    assert len(scheduled) == 1


def test_coord_poll_stores_reported_mountpoint(client):
    # The device reports the caster mountpoint it pushes to; the cloud stores it
    # so the logger subscribes to the right one (not the MAC default).
    client.get(f"/api/rtk-base/{MAC}/coord?mp=eniwa-f9p")
    assert client.get("/api/rtk-base/stations").json()[0]["mountpoint"] == "eniwa-f9p"
    # An invalid mountpoint is ignored, keeping the previous value.
    client.get(f"/api/rtk-base/{MAC}/coord?mp=bad/slash")
    assert client.get("/api/rtk-base/stations").json()[0]["mountpoint"] == "eniwa-f9p"


def test_coord_poll_autostart_uses_reported_mountpoint(client, monkeypatch):
    monkeypatch.setenv("MRTK_RTK_CASTER", "caster:2101")
    seen = {}
    monkeypatch.setattr(rtk_base.asyncio, "create_task", lambda coro: (coro.close(), seen))

    from mrtklib_web_ui.services import rtk_base_logger
    client.get(f"/api/rtk-base/{MAC}/coord?mp=eniwa-f9p")
    assert rtk_base_logger.station_mountpoint(MAC) == "eniwa-f9p"


def test_reset_coord_reenables_autostart(client, monkeypatch):
    monkeypatch.setenv("MRTK_RTK_CASTER", "caster:2101")
    kicks = []
    monkeypatch.setattr(rtk_base.asyncio, "create_task", lambda coro: kicks.append(coro.close()))

    assert client.get(f"/api/rtk-base/{MAC}/coord").json()["status"] == "queued"  # 1st kick
    assert len(kicks) == 1
    rtk_base.set_coord(MAC, {"status": "ready"})  # survey finished
    assert client.get(f"/api/rtk-base/{MAC}/coord").json()["status"] == "ready"   # no re-kick
    assert len(kicks) == 1

    # Re-survey: reset drops the coordinate, so the next poll kicks a fresh job.
    assert client.post(f"/api/rtk-base/{MAC}/reset").json() == {"status": "none"}
    assert client.get(f"/api/rtk-base/{MAC}/coord").json()["status"] == "queued"
    assert len(kicks) == 2


def test_coord_poll_no_autostart_when_already_ready(client, monkeypatch):
    client.get(f"/api/rtk-base/{MAC}/coord")  # register (no caster yet → none)
    rtk_base.set_coord(MAC, {"status": "ready", "frame": "ITRF (current epoch)"})

    monkeypatch.setenv("MRTK_RTK_CASTER", "caster:2101")
    scheduled = []
    monkeypatch.setattr(rtk_base.asyncio, "create_task", lambda coro: scheduled.append(coro.close()))

    r = client.get(f"/api/rtk-base/{MAC}/coord")
    assert r.json()["status"] == "ready"
    assert scheduled == []  # a determined station is never re-logged on poll
