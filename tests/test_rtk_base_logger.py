"""Tests for the caster-subscription logger: URL building, mountpoint
resolution, and the subscribe→log→convert→PPP orchestration state machine.

mrtk / a live caster are not used here — the runners are injected, so the whole
chain is verifiable without the binary (mirrors test_rtk_base_ppp).
"""

import asyncio
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest

from mrtklib_web_ui.api import rtk_base
from mrtklib_web_ui.services import rtk_base_logger, rtk_base_ppp

MAC = "aabbccddeeff"
LOG_START = datetime(2027, 1, 2, 8, 59, 26, tzinfo=timezone.utc)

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
    assert rtk_base_logger.station_mountpoint(MAC) == MAC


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

    async def convert(rtcm, obs, nav, log_start):
        seen["rtcm"] = rtcm
        Path(obs).write_text("obs")  # non-empty RINEX
        return 0

    async def ppp(obs, nav):
        seen["ppp_obs"], seen["ppp_nav"] = obs, nav
        return 0, POS_LLH, "precise"

    coord = asyncio.run(rtk_base_logger.run_logging_job(MAC, 60.0, relay, convert, ppp))
    assert seen["url"] == f"ntrip://caster:2101/{MAC}"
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

    async def convert(rtcm, obs, nav, log_start):
        Path(obs).write_text("obs")
        Path(nav).write_text("nav")  # convert emitted a broadcast nav
        return 0

    async def ppp(obs, nav):
        got["nav"] = nav
        return 0, POS_LLH, "precise"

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

    async def convert(rtcm, obs, nav, log_start):  # pragma: no cover
        raise AssertionError("convert should not run after a failed relay")

    coord = asyncio.run(rtk_base_logger.run_logging_job(MAC, 60.0, relay, convert, None))  # type: ignore[arg-type]
    assert coord["status"] == "failed" and "relay" in coord["error"]


def test_run_logging_job_convert_empty_obs(recorder, caster, monkeypatch, tmp_path):
    monkeypatch.setattr(rtk_base, "_station_dir", lambda mac: tmp_path)

    async def relay(url, out, dur):
        Path(out).write_bytes(b"x")
        return 0

    async def convert(rtcm, obs, nav, log_start):
        return 0  # exits 0 but writes no obs file

    coord = asyncio.run(rtk_base_logger.run_logging_job(MAC, 60.0, relay, convert, None))  # type: ignore[arg-type]
    assert coord["status"] == "failed" and "no RINEX" in coord["error"]


def test_run_logging_job_relay_raises(recorder, caster, monkeypatch, tmp_path):
    monkeypatch.setattr(rtk_base, "_station_dir", lambda mac: tmp_path)

    async def relay(url, out, dur):
        raise RuntimeError("boom")

    coord = asyncio.run(rtk_base_logger.run_logging_job(MAC, 60.0, relay, None, None))  # type: ignore[arg-type]
    assert coord["status"] == "failed" and "boom" in coord["error"]


# ── RTCM3 MSM normalization (F9P multiple-message-bit quirk) ──────────────────

def _frame(msg: int, mmb: int, extra: bytes = b"\x00" * 6) -> bytes:
    """Build a minimal RTCM3 frame: 12-bit msg, 12-bit sta, 30-bit time, 1-bit
    DF393 (mmb), then padding. Enough header bytes to carry bit 54."""
    bits = (msg << (120 - 12)) | (0 << (120 - 24)) | (0 << (120 - 54)) | (mmb << (120 - 55))
    payload = bits.to_bytes(15, "big") + extra
    header = bytes([0xD3, (len(payload) >> 8) & 0x03, len(payload) & 0xFF])
    return header + payload + rtk_base_logger._crc24q(header + payload).to_bytes(3, "big")


def _read_mmb(frame: bytes) -> int:
    payload = frame[3:-3]
    return (payload[rtk_base_logger._MMB_BYTE] & rtk_base_logger._MMB_MASK) and 1 or 0


def test_normalize_clears_mmb_on_msm_and_fixes_crc():
    raw = _frame(1074, mmb=1) + _frame(1084, mmb=1) + _frame(1094, mmb=1)
    out, n_frames, n_cleared = rtk_base_logger.normalize_rtcm_mmb(raw)
    assert n_frames == 3 and n_cleared == 3
    # every output frame has mmb=0 and a valid CRC
    i = 0
    seen = 0
    while i < len(out):
        ln = ((out[i + 1] & 3) << 8) | out[i + 2]
        frame = out[i:i + 6 + ln]
        assert rtk_base_logger._crc24q(frame[:-3]) == int.from_bytes(frame[-3:], "big")
        assert _read_mmb(frame) == 0
        seen += 1
        i += 6 + ln
    assert seen == 3


def test_normalize_passes_non_msm_through_unchanged():
    raw = _frame(1005, mmb=1)  # 1005 is not MSM; must be copied verbatim
    out, n_frames, n_cleared = rtk_base_logger.normalize_rtcm_mmb(raw)
    assert n_frames == 1 and n_cleared == 0
    assert out == raw


def test_normalize_leaves_already_zero_mmb():
    raw = _frame(1077, mmb=0)
    out, _n, n_cleared = rtk_base_logger.normalize_rtcm_mmb(raw)
    assert n_cleared == 0 and out == raw


def test_normalize_resyncs_past_junk_and_bad_crc():
    good = _frame(1074, mmb=1)
    bad = bytes([0xD3, 0x00, 0x02, 0xAA, 0xBB, 0x00, 0x00, 0x00])  # bad CRC frame
    raw = b"\x00\xff" + bad + good  # leading junk + a bad-CRC D3 + a good frame
    out, n_frames, n_cleared = rtk_base_logger.normalize_rtcm_mmb(raw)
    assert n_frames == 1 and n_cleared == 1  # only the good frame survives
    assert _read_mmb(out) == 0


def test_is_msm_classification():
    assert all(rtk_base_logger._is_msm(m) for m in (1074, 1077, 1084, 1094, 1117, 1127))
    assert not any(rtk_base_logger._is_msm(m) for m in (1005, 1006, 1230, 1019, 1070, 1078))


def test_default_ppp_runner_signature_matches_logger():
    # The logger hands its PPP runner (obs, nav); default_ppp_runner must accept it.
    import inspect
    params = list(inspect.signature(rtk_base_ppp.default_ppp_runner).parameters)
    assert params[:2] == ["obs_path", "nav_path"]


# ── real runners: mrtk's stderr must never block it ──────────────────────────

@pytest.fixture
def chatty_mrtk(tmp_path, monkeypatch):
    """A fake `mrtk` that writes 1 MB to stderr before its output file."""
    bindir = tmp_path / "bin"
    bindir.mkdir()
    fake = bindir / "mrtk"
    fake.write_text(
        f"#!{sys.executable}\n"
        "import sys\n"
        "sys.stderr.write('x' * 1_000_000)\n"
        "args = sys.argv\n"
        "flag = '-o' if args[1] == 'convert' else '-out'\n"
        "open(args[args.index(flag) + 1], 'w').write('data')\n"
    )
    fake.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bindir}{os.pathsep}{os.environ['PATH']}")


def test_convert_runner_is_not_blocked_by_stderr(chatty_mrtk, tmp_path, monkeypatch):
    monkeypatch.setattr(rtk_base_logger, "CONVERT_TIMEOUT_S", 10)
    log = tmp_path / "a.rtcm3"
    log.write_bytes(b"")
    obs = tmp_path / "a.obs"
    rc = asyncio.run(
        rtk_base_logger.default_convert_runner(str(log), str(obs), str(tmp_path / "a.nav"), LOG_START)
    )
    assert rc == 0  # 124 = timed out
    assert obs.read_text() == "data"


def test_convert_runner_passes_the_log_start_in_utc(tmp_path, monkeypatch):
    """Without -tr mrtk dates the log by its modification time, the end of the log,
    and a 24 h one converts to no observations (exit code 0)."""
    exe = tmp_path / "mrtk"
    exe.write_text(f'#!/bin/sh\necho "$@" > {tmp_path}/args\n')
    exe.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path), prepend=os.pathsep)
    log = tmp_path / "a.rtcm3"
    log.write_bytes(b"")

    asyncio.run(rtk_base_logger.default_convert_runner(
        str(log), str(tmp_path / "a.obs"), str(tmp_path / "a.nav"), LOG_START))

    assert "-tr 2027/01/02 08:59:26 " in (tmp_path / "args").read_text()


def test_run_logging_job_hands_convert_the_start_of_the_log(recorder, caster, monkeypatch, tmp_path):
    monkeypatch.setattr(rtk_base, "_station_dir", lambda mac: tmp_path)
    seen = {}

    async def relay(url, out, dur):
        seen["relay"] = datetime.now(tz=timezone.utc)
        await asyncio.sleep(0.05)
        Path(out).write_bytes(b"x")
        return 0

    async def convert(rtcm, obs, nav, log_start):
        seen["start"] = log_start
        return 1

    asyncio.run(rtk_base_logger.run_logging_job(MAC, 60.0, relay, convert, None))  # type: ignore[arg-type]
    assert seen["start"] <= seen["relay"]


def test_relay_runner_is_not_blocked_by_stderr(chatty_mrtk, tmp_path):
    out = tmp_path / "a.rtcm3"
    assert asyncio.run(rtk_base_logger.default_relay_runner("ntrip://x/y", str(out), 10)) == 0
    assert out.read_text() == "data"
