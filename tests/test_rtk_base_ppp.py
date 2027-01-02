"""Tests for base-station PPP: .pos parsing + job orchestration state machine.

mrtk itself is not run here — the parser is pure and the orchestration takes an
injected runner, so both are verifiable without the binary.
"""

import asyncio
import tomllib

import pytest

from mrtklib_web_ui.api import rtk_base
from mrtklib_web_ui.services import rtk_base_ppp, semidyna

MAC = "aabbccddeeff"

POS_LLH = """\
% program   : RTKLIB
%  GPST                  latitude(deg) longitude(deg)  height(m)   Q  ns   sdn(m)   sde(m)   sdu(m)
2024/01/01 00:00:00.000   43.0000000  141.0000000   100.000  2  8   0.100  0.120  0.300
2024/01/01 00:00:30.000   43.0000010  141.0000010   100.010  1  10  0.008  0.009  0.020
"""

POS_ECEF = """\
%  GPST                x-ecef(m)      y-ecef(m)      z-ecef(m)   Q  ns   sdx(m)   sdy(m)   sdz(m)
2024/01/01 00:00:00.000  -3955900.100  3350500.200  4380100.300  1  9  0.010  0.011  0.012
"""

POS_UNSOLVED = """\
%  GPST                  latitude(deg) longitude(deg)  height(m)   Q  ns
2024/01/01 00:00:00.000   43.0  141.0  100.0  0  0
"""


def test_parse_pos_llh_takes_last_solved():
    sol = rtk_base_ppp.parse_pos(POS_LLH)
    assert sol is not None
    assert sol["n_epochs"] == 2
    assert sol["q"] == 1 and sol["ns"] == 10
    assert sol["llh"]["lat"] == pytest.approx(43.0000010)
    assert sol["llh"]["h"] == pytest.approx(100.010)
    assert sol["sd"]["n"] == pytest.approx(0.008)
    assert sol["accuracy_h"] == pytest.approx((0.008**2 + 0.009**2) ** 0.5)


def test_parse_pos_ecef():
    sol = rtk_base_ppp.parse_pos(POS_ECEF)
    assert sol is not None
    assert "ecef" in sol and "llh" not in sol
    assert sol["ecef"]["x"] == pytest.approx(-3955900.100)
    assert sol["sd"]["z"] == pytest.approx(0.012)


def test_parse_pos_no_solution_returns_none():
    assert rtk_base_ppp.parse_pos(POS_UNSOLVED) is None
    assert rtk_base_ppp.parse_pos("% header only\n") is None


@pytest.fixture
def recorder(monkeypatch):
    calls = []
    monkeypatch.setattr(rtk_base, "set_coord", lambda mac, coord: calls.append((mac, coord)))
    return calls


def test_run_ppp_job_success(recorder):
    async def runner(_obs):
        return 0, POS_LLH, "precise"

    coord = asyncio.run(rtk_base_ppp.run_ppp_job(MAC, "/workspace/x.obs", runner))
    assert [c[1]["status"] for c in recorder] == ["processing", "ready"]
    assert coord["status"] == "ready"
    assert coord["frame"].startswith("ITRF")
    assert coord["ephemeris"] == "precise"
    assert coord["llh"]["lat"] == pytest.approx(43.0000010)


def test_run_ppp_job_nonzero_exit(recorder):
    async def runner(_obs):
        return 1, "", "broadcast"

    coord = asyncio.run(rtk_base_ppp.run_ppp_job(MAC, "/workspace/x.obs", runner))
    assert coord["status"] == "failed" and "exited 1" in coord["error"]
    assert [c[1]["status"] for c in recorder] == ["processing", "failed"]


def test_run_ppp_job_runner_raises(recorder):
    async def runner(_obs):
        raise RuntimeError("boom")

    coord = asyncio.run(rtk_base_ppp.run_ppp_job(MAC, "/workspace/x.obs", runner))
    assert coord["status"] == "failed" and "boom" in coord["error"]


def test_run_ppp_job_broadcast_unsolved_is_pending(recorder, monkeypatch):
    monkeypatch.setattr(rtk_base_ppp, "get_credential", lambda svc: ("u", "p"))
    # Broadcast-only PPP gives Q=0 (precise clocks not published yet): the job is
    # pending, not failed, and records the obs path so the retry can re-run it.
    async def runner(_obs):
        return 0, POS_UNSOLVED, "broadcast"

    coord = asyncio.run(rtk_base_ppp.run_ppp_job(MAC, "/workspace/x.obs", runner))
    assert [c[1]["status"] for c in recorder] == ["processing", "pending"]
    assert coord["status"] == "pending"
    assert coord["obs_path"] == "/workspace/x.obs"
    assert "precise ephemeris" in coord["reason"]


def test_run_ppp_job_precise_unsolved_is_failed(recorder):
    # With precise ephemeris present and still no solution, it is a real failure.
    async def runner(_obs):
        return 0, POS_UNSOLVED, "precise"

    coord = asyncio.run(rtk_base_ppp.run_ppp_job(MAC, "/workspace/x.obs", runner))
    assert coord["status"] == "failed" and "no solved epoch" in coord["error"]


def test_llh_ecef_roundtrip():
    lat, lon, h = 43.06, 141.35, 123.4
    x, y, z = semidyna.llh_to_ecef(lat, lon, h)
    assert 6.3e6 < (x * x + y * y + z * z) ** 0.5 < 6.4e6  # near Earth surface
    la, lo, hh = semidyna.ecef_to_llh(x, y, z)
    assert la == pytest.approx(lat, abs=1e-9)
    assert lo == pytest.approx(lon, abs=1e-9)
    assert hh == pytest.approx(h, abs=1e-4)


def test_run_ppp_job_itrf_derives_ecef(recorder):
    async def runner(_obs):
        return 0, POS_LLH, "precise"

    coord = asyncio.run(rtk_base_ppp.run_ppp_job(MAC, "/workspace/x.obs", runner))
    assert coord["frame"].startswith("ITRF")
    x, y, z = semidyna.llh_to_ecef(coord["llh"]["lat"], coord["llh"]["lon"], coord["llh"]["h"])
    assert coord["ecef"]["x"] == pytest.approx(x)
    assert coord["ecef"]["z"] == pytest.approx(z)


def test_run_ppp_job_applies_semidyna(recorder, monkeypatch):
    # Fake 今期→元期: shift latitude by +1 arcsec; verify frame + value + ecef.
    monkeypatch.setattr(semidyna, "to_genki", lambda lat, lon, h, par: (lat + 1 / 3600, lon, h))

    async def runner(_obs):
        return 0, POS_LLH, "precise"

    coord = asyncio.run(
        rtk_base_ppp.run_ppp_job(MAC, "/workspace/x.obs", runner, semidyna_par="/x/SemiDyna.par")
    )
    assert "元期" in coord["frame"]
    assert coord["llh"]["lat"] == pytest.approx(43.0000010 + 1 / 3600)
    assert "ecef" in coord


def test_precise_config_is_float_ppp_that_mrtk_accepts():
    # mrtk refuses correction=igs with AR on unless ionosphere=est-stec (rc 254)
    from mrtklib_web_ui.services.mrtk_post_service import MrtkPostService

    toml = tomllib.loads(
        MrtkPostService().generate_conf_file(rtk_base_ppp.ppp_static_config("precise"))
    )
    pos = toml["positioning"]
    assert (pos["mode"], pos["correction"]) == ("ppp-static", "igs")
    assert pos["satellite_ephemeris"] == "precise"
    assert pos["atmosphere"]["ionosphere"] == "dual-freq"
    assert toml["ambiguity_resolution"]["mode"] == "off"
    assert toml["files"]["satellite_atx"] == rtk_base_ppp.SATELLITE_ATX


def test_broadcast_config_does_not_ask_for_igs():
    # igs + broadcast is refused -> "failed", which is never retried
    config = rtk_base_ppp.ppp_static_config("broadcast")
    assert config.positioning.ephemeris_option == "broadcast"
    assert config.positioning.correction != "igs"


def test_no_ephemeris_at_all_is_pending_without_running_mrtk(recorder, monkeypatch):
    # Same-day F9P log: the stream has no ephemeris and the day's broadcast file
    # is not out yet. mrtk would exit 255 -> "failed", which is never retried.
    from mrtklib_web_ui.services import mrtk_post_service, rtk_base_eph

    async def no_products(*_a, **_k):
        return {"nav": [], "sp3": [], "clk": []}

    async def must_not_run(*_a, **_k):
        raise AssertionError("mrtk must not run without ephemeris")

    monkeypatch.setattr(rtk_base_eph, "obs_days", lambda _p: [(2026, 363), (2026, 364)])
    monkeypatch.setattr(rtk_base_eph, "ensure_products", no_products)
    monkeypatch.setattr(mrtk_post_service.MrtkPostService, "run_mrtk_post", must_not_run)

    coord = asyncio.run(
        rtk_base_ppp.run_ppp_job(MAC, "/workspace/x.obs", rtk_base_ppp.default_ppp_runner)
    )
    assert coord["status"] == "pending"
    assert (coord["obs_year"], coord["obs_doy"]) == (2026, 364)


def _write_par(path, encoding):
    """A SemiDyna par of one 5 km cell, with a Japanese header as in GSI's files."""
    lines = ["for SemiDynaEXE    Ver.1.0.0", "", "地殻変動補正パラメータ"] + [""] * 12
    lines.append("MeshCode dB(sec)  dL(sec) dH(m)")
    lines += [f"{code}  -0.01800   0.03600   0.01000" for code in (36230600, 36230605, 36230650, 36230655)]
    path.write_bytes(("\r\n".join(lines) + "\r\n").encode(encoding))
    return str(path)


@pytest.mark.parametrize("encoding", ["cp932", "utf-8"])
def test_to_genki_reads_par_with_japanese_header(tmp_path, encoding):
    par = _write_par(tmp_path / "SemiDyna2026.par", encoding)
    lat, lon, h = semidyna.to_genki(24.01, 123.77, 50.0, par)
    assert lat == pytest.approx(24.01 + 0.018 / 3600, abs=1e-9)
    assert lon == pytest.approx(123.77 - 0.036 / 3600, abs=1e-9)
    assert h == pytest.approx(49.99, abs=1e-6)


@pytest.mark.parametrize("valid_par", [True, False])
def test_failed_correction_ends_as_failed(tmp_path, recorder, valid_par):
    # POS_LLH is outside the area of the valid par. Neither case may stay
    # "processing", nor publish the uncorrected ITRF coordinate.
    path = tmp_path / "SemiDyna2026.par"
    if valid_par:
        _write_par(path, "cp932")
    else:
        path.write_text("not a par file\n")

    async def runner(obs):
        return 0, POS_LLH, "precise"

    coord = asyncio.run(rtk_base_ppp.run_ppp_job(MAC, "/x.obs", runner, semidyna_par=str(path)))
    assert coord["status"] == "failed"
    assert "semi-dynamic correction failed" in coord["error"]
    assert "llh" not in coord and "ecef" not in coord


@pytest.mark.parametrize("cred, expected", [
    (("u", "p"), "not published yet"),
    (None, "no NASA Earthdata credentials"),
])
def test_pending_reason_tells_missing_credentials(recorder, monkeypatch, cred, expected):
    monkeypatch.setattr(rtk_base_ppp, "get_credential", lambda svc: cred)

    async def runner(obs):
        return 0, "", "broadcast"

    coord = asyncio.run(rtk_base_ppp.run_ppp_job(MAC, "/workspace/x.obs", runner))
    assert coord["status"] == "pending"
    assert coord["obs_path"] == "/workspace/x.obs"  # kept for the retry
    assert expected in coord["reason"]


def test_runner_hands_over_the_products_of_every_day(monkeypatch, tmp_path):
    from types import SimpleNamespace

    from mrtklib_web_ui.services import mrtk_post_service, rtk_base_eph

    async def products(days, _fetch):
        assert days == [(2026, 365), (2027, 1)]
        return {"nav": ["n1", "n2"], "sp3": ["o1", "o2"], "clk": ["c1", "c2"]}

    jobs = []

    async def run(_self, job):
        jobs.append(job)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(rtk_base_eph, "obs_days", lambda _p: [(2026, 365), (2027, 1)])
    monkeypatch.setattr(rtk_base_eph, "ensure_products", products)
    monkeypatch.setattr(mrtk_post_service.MrtkPostService, "run_mrtk_post", run)
    _, _, ephemeris = asyncio.run(rtk_base_ppp.default_ppp_runner(str(tmp_path / "x.obs")))
    assert ephemeris == "precise"
    assert jobs[0].input_files.nav_file == "n1"
    assert jobs[0].input_files.correction_files == ["n2", "o1", "o2", "c1", "c2"]
