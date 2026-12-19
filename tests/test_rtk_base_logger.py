"""Tests for the caster-subscription logger: URL building, mountpoint
resolution, and the subscribe→log→convert→PPP orchestration state machine.

mrtk / a live caster are not used here — the runners are injected, so the whole
chain is verifiable without the binary (mirrors test_rtk_base_ppp).
"""

import asyncio
from pathlib import Path

import pytest

from mrtklib_web_ui.api import rtk_base
from mrtklib_web_ui.services import rtk_base_logger, rtk_base_ppp

MAC = "aabbccddeeff"

POS_LLH = """\
%  GPST                  latitude(deg) longitude(deg)  height(m)   Q  ns   sdn(m)   sde(m)   sdu(m)
2024/01/01 00:00:30.000   43.0000010  141.0000010   100.010  1  10  0.008  0.009  0.020
"""


# ── caster URL + mountpoint ──────────────────────────────────────────────────

def test_caster_source_url_none_without_env(monkeypatch):
    monkeypatch.delenv("MRTK_RTK_CASTER", raising=False)
    assert rtk_base_logger.caster_source_url("s3ntrip-x") is None


def test_caster_source_url_anonymous(monkeypatch):
    monkeypatch.setenv("MRTK_RTK_CASTER", "rtk.toiso.fit:2101")
    monkeypatch.delenv("MRTK_RTK_CASTER_USER", raising=False)
    assert rtk_base_logger.caster_source_url("s3ntrip-ab") == "ntrip://rtk.toiso.fit:2101/s3ntrip-ab"


def test_caster_source_url_with_credentials(monkeypatch):
    monkeypatch.setenv("MRTK_RTK_CASTER", "rtk.toiso.fit:2101")
    monkeypatch.setenv("MRTK_RTK_CASTER_USER", "u")
    monkeypatch.setenv("MRTK_RTK_CASTER_PASS", "p")
    assert rtk_base_logger.caster_source_url("m") == "ntrip://u:p@rtk.toiso.fit:2101/m"


def test_station_mountpoint_derives_default(monkeypatch):
    monkeypatch.setattr(rtk_base, "get_station", lambda mac: None)
    assert rtk_base_logger.station_mountpoint(MAC) == f"s3ntrip-{MAC}"


def test_station_mountpoint_honours_registry(monkeypatch):
    monkeypatch.setattr(rtk_base, "get_station", lambda mac: {"mountpoint": "eniwa-f9p"})
    assert rtk_base_logger.station_mountpoint(MAC) == "eniwa-f9p"


# ── orchestration ─────────────────────────────────────────────────────────────

@pytest.fixture
def recorder(monkeypatch):
    calls = []
    monkeypatch.setattr(rtk_base, "set_coord", lambda mac, coord: calls.append((mac, coord)))
    return calls


@pytest.fixture
def caster(monkeypatch):
    monkeypatch.setenv("MRTK_RTK_CASTER", "caster:2101")
    monkeypatch.delenv("MRTK_RTK_CASTER_USER", raising=False)
    monkeypatch.setattr(rtk_base, "get_station", lambda mac: None)


def test_run_logging_job_success(recorder, caster, monkeypatch, tmp_path):
    monkeypatch.setattr(rtk_base, "_station_dir", lambda mac: tmp_path)
    seen = {}

    async def relay(url, out, dur):
        seen["url"] = url
        Path(out).write_bytes(b"\xd3\x00rtcm")  # non-empty log
        return 0

    async def convert(rtcm, obs, nav):
        seen["rtcm"] = rtcm
        Path(obs).write_text("obs")  # non-empty RINEX
        return 0

    async def ppp(obs, nav):
        seen["ppp_obs"], seen["ppp_nav"] = obs, nav
        return 0, POS_LLH

    coord = asyncio.run(rtk_base_logger.run_logging_job(MAC, 60.0, relay, convert, ppp))
    assert seen["url"] == f"ntrip://caster:2101/s3ntrip-{MAC}"
    assert coord["status"] == "ready"
    assert coord["llh"]["lat"] == pytest.approx(43.0000010)
    # logging status published first, ready last
    assert recorder[0][1]["status"] == "logging"
    assert recorder[-1][1]["status"] == "ready"
    # no broadcast nav file was written -> PPP got nav=""
    assert seen["ppp_nav"] == ""


def test_run_logging_job_passes_broadcast_nav(recorder, caster, monkeypatch, tmp_path):
    monkeypatch.setattr(rtk_base, "_station_dir", lambda mac: tmp_path)
    got = {}

    async def relay(url, out, dur):
        Path(out).write_bytes(b"x")
        return 0

    async def convert(rtcm, obs, nav):
        Path(obs).write_text("obs")
        Path(nav).write_text("nav")  # convert emitted a broadcast nav
        return 0

    async def ppp(obs, nav):
        got["nav"] = nav
        return 0, POS_LLH

    asyncio.run(rtk_base_logger.run_logging_job(MAC, 60.0, relay, convert, ppp))
    assert got["nav"].endswith(f"{MAC}.nav")


def test_run_logging_job_no_caster(recorder, monkeypatch):
    monkeypatch.delenv("MRTK_RTK_CASTER", raising=False)
    monkeypatch.setattr(rtk_base, "get_station", lambda mac: None)

    async def relay(url, out, dur):  # pragma: no cover - must not be called
        raise AssertionError("relay should not run without a caster")

    coord = asyncio.run(
        rtk_base_logger.run_logging_job(MAC, 60.0, relay, relay, None)  # type: ignore[arg-type]
    )
    assert coord["status"] == "failed" and "caster" in coord["error"]


def test_run_logging_job_relay_no_data(recorder, caster, monkeypatch, tmp_path):
    monkeypatch.setattr(rtk_base, "_station_dir", lambda mac: tmp_path)

    async def relay(url, out, dur):
        return 1  # nothing logged

    async def convert(rtcm, obs, nav):  # pragma: no cover
        raise AssertionError("convert should not run after a failed relay")

    coord = asyncio.run(rtk_base_logger.run_logging_job(MAC, 60.0, relay, convert, None))  # type: ignore[arg-type]
    assert coord["status"] == "failed" and "relay" in coord["error"]


def test_run_logging_job_convert_empty_obs(recorder, caster, monkeypatch, tmp_path):
    monkeypatch.setattr(rtk_base, "_station_dir", lambda mac: tmp_path)

    async def relay(url, out, dur):
        Path(out).write_bytes(b"x")
        return 0

    async def convert(rtcm, obs, nav):
        return 0  # exits 0 but writes no obs file

    coord = asyncio.run(rtk_base_logger.run_logging_job(MAC, 60.0, relay, convert, None))  # type: ignore[arg-type]
    assert coord["status"] == "failed" and "no RINEX" in coord["error"]


def test_run_logging_job_relay_raises(recorder, caster, monkeypatch, tmp_path):
    monkeypatch.setattr(rtk_base, "_station_dir", lambda mac: tmp_path)

    async def relay(url, out, dur):
        raise RuntimeError("boom")

    coord = asyncio.run(rtk_base_logger.run_logging_job(MAC, 60.0, relay, None, None))  # type: ignore[arg-type]
    assert coord["status"] == "failed" and "boom" in coord["error"]


def test_default_ppp_runner_signature_matches_logger():
    # The logger hands its PPP runner (obs, nav); default_ppp_runner must accept it.
    import inspect
    params = list(inspect.signature(rtk_base_ppp.default_ppp_runner).parameters)
    assert params[:2] == ["obs_path", "nav_path"]
