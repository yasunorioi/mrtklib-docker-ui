"""Caster-subscription logger (slice c): subscribe to the base station's caster
mountpoint, log the RTCM3 stream to a file, convert it to RINEX, then kick the
PPP job — all without the station having to upload anything itself.

This is the cloud side of 案X (the cloud subscribes to the caster), which makes
the FW's RAWX-upload increment unnecessary. The chain is:

    ntrip://<caster>/s3ntrip-<mac>  ──mrtk relay──▶  <mac>.rtcm3
                                    ──mrtk convert──▶  <mac>.obs (+ .nav)
                                    ──run_ppp_job──▶  coord.json (ITRF→元期)

Scope / testability (mirrors rtk_base_ppp): the orchestration state machine
`run_logging_job` takes injected relay/convert runners and a PppRunner, so it is
unit-tested on any host. The real `mrtk relay` / `mrtk convert` invocations
(`default_relay_runner`, `default_convert_runner`) need the binary + a live
caster and only run inside the Docker image.
"""

import asyncio
import logging
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Awaitable, Callable, Optional

from mrtklib_web_ui.api import rtk_base
from mrtklib_web_ui.services import rtk_base_ppp
from mrtklib_web_ui.services.mrtk_args import epoch_args

logger = logging.getLogger(__name__)

# A relay runner subscribes to `source_url`, logs to `out_path` for up to
# `duration_s`, and returns a return code (0 = got a non-empty log).
RelayRunner = Callable[[str, str, float], Awaitable[int]]
# A convert runner turns the RTCM3 log into RINEX (obs_path [+ nav_path]). The last
# argument is when the log was started (UTC): RTCM3 itself does not carry the date.
ConvertRunner = Callable[[str, str, str, datetime], Awaitable[int]]
# A PPP runner here takes (obs_path, nav_path) so the logger can hand it the
# broadcast nav convert just produced, and returns (rc, pos_text, ephemeris)
# like rtk_base_ppp.PppRunner. rtk_base_ppp.default_ppp_runner matches.
PppWithNav = Callable[[str, str], Awaitable[tuple[int, str, str]]]

# Decimate to 30 s: the design notes finer sampling does not improve a static
# PPP solution (idea-note 座標決定の手法).
LOG_INTERVAL_S = 30

# Upper bound for `mrtk convert`: a healthy convert of even a 24 h log is seconds,
# so if it is still running after this something is wrong — kill it so the
# logging job fails cleanly instead of blocking on it forever.
CONVERT_TIMEOUT_S = 300


# ── RTCM3 MSM normalization (missing epoch terminator) ─────────────────────────
#
# MSM messages carry a "multiple message bit" (DF393, payload bit 54): 1 = more
# messages of this epoch follow, 0 = last one. An RTKLIB/mrtk converter flushes
# an observation epoch only on DF393=0, so a stream that loses the last MSM of
# each epoch yields ZERO RINEX epochs. Base firmware before 2026-12-30 did that:
# it dropped the tail of every burst, and with it the ZED-F9P's terminating 1124.
# Clearing DF393 on each MSM frame (and fixing the CRC) makes every message a
# self-terminating epoch, which the converter accepts (one RINEX record per
# system, same time tag). Kept for such streams and for lost messages in
# general. Non-MSM frames and bad-CRC bytes pass through unchanged.

def _crc24q(data: bytes) -> int:
    crc = 0
    for b in data:
        crc ^= b << 16
        for _ in range(8):
            crc <<= 1
            if crc & 0x1000000:
                crc ^= 0x1864CFB
    return crc & 0xFFFFFF


def _is_msm(msg: int) -> bool:
    """RTCM3 MSM1–7 for any GNSS: 1071–1077, 1081–1087, … 1131–1137."""
    return (msg // 10) in (107, 108, 109, 110, 111, 112, 113) and 1 <= (msg % 10) <= 7


_MMB_BYTE = 54 // 8       # DF393 is payload bit 54 …
_MMB_MASK = 1 << (7 - 54 % 8)  # … bit 6 of byte 6 (0x02)


def normalize_rtcm_mmb(raw: bytes) -> tuple[bytes, int, int]:
    """Clear the MSM multiple-message bit (DF393) on every MSM frame so a strict
    converter flushes each epoch. Returns (output, n_frames, n_cleared).

    Walks RTCM3 frames (0xD3, 10-bit length, payload, 3-byte CRC24Q). A frame
    with a valid CRC whose message is MSM gets DF393 cleared and its CRC redone;
    every other valid frame is copied verbatim. A byte that does not start a
    valid frame is skipped (resync), dropping stream junk and partial frames.
    """
    out = bytearray()
    i = 0
    n_frames = n_cleared = 0
    n = len(raw)
    while i + 6 <= n:
        if raw[i] != 0xD3 or (raw[i + 1] & 0xFC) != 0:
            i += 1
            continue
        ln = ((raw[i + 1] & 0x03) << 8) | raw[i + 2]
        if i + 3 + ln + 3 > n:
            break
        header, payload = raw[i:i + 3], raw[i + 3:i + 3 + ln]
        crc = int.from_bytes(raw[i + 3 + ln:i + 6 + ln], "big")
        if _crc24q(header + payload) != crc:
            i += 1  # false preamble; resync
            continue
        n_frames += 1
        msg = (payload[0] << 4) | (payload[1] >> 4) if len(payload) >= 2 else -1
        if _is_msm(msg) and len(payload) > _MMB_BYTE and payload[_MMB_BYTE] & _MMB_MASK:
            payload = bytearray(payload)
            payload[_MMB_BYTE] &= ~_MMB_MASK
            out += header + payload + _crc24q(header + bytes(payload)).to_bytes(3, "big")
            n_cleared += 1
        else:
            out += raw[i:i + 6 + ln]
        i += 3 + ln + 3
    return bytes(out), n_frames, n_cleared


def _now() -> str:
    return datetime.now(tz=timezone.utc).isoformat()


def caster_source_url(mountpoint: str) -> Optional[str]:
    """Build the NTRIP client URL the cloud uses to subscribe to a mountpoint.

    Caster is configured by env (flat, like the rest of the kit):
      MRTK_RTK_CASTER       host:port of the caster (required)
      MRTK_RTK_CASTER_USER  source/consumer user (optional)
      MRTK_RTK_CASTER_PASS  password (optional)
    Returns None when no caster is configured.
    """
    host = os.environ.get("MRTK_RTK_CASTER", "").strip()
    if not host:
        return None
    user = os.environ.get("MRTK_RTK_CASTER_USER", "").strip()
    pw = os.environ.get("MRTK_RTK_CASTER_PASS", "")
    cred = f"{user}:{pw}@" if user else ""
    return f"ntrip://{cred}{host}/{mountpoint}"


def station_mountpoint(mac: str) -> str:
    """The caster mountpoint for a station: the registry value (what the device
    reported via coord poll ?mp=) if present, else the bare MAC (the kit's
    self-naming default)."""
    st = rtk_base.get_station(mac)
    if st and st.get("mountpoint"):
        return str(st["mountpoint"])
    return mac


async def run_logging_job(
    mac: str,
    duration_s: float,
    relay_runner: RelayRunner,
    convert_runner: ConvertRunner,
    ppp_runner: PppWithNav,
    semidyna_par: Optional[str] = None,
) -> dict[str, Any]:
    """Orchestrate subscribe→log→convert→PPP for one station and publish via
    set_coord. status: logging -> (convert) -> processing -> ready | failed.

    The runners are injected so this state machine is testable without the mrtk
    binary or a live caster. coord.json carries intermediate statuses the device
    / operator UI can show; the device only loads a coord once status == 'ready'.
    """
    mac = rtk_base._check_mac(mac)
    mountpoint = station_mountpoint(mac)
    source_url = caster_source_url(mountpoint)
    if source_url is None:
        coord = {
            "status": "failed",
            "error": "no caster configured (set MRTK_RTK_CASTER)",
            "computed_at": _now(),
        }
        rtk_base.set_coord(mac, coord)
        return coord

    station_dir = rtk_base._station_dir(mac)
    rtcm_path = str(station_dir / f"{mac}.rtcm3")
    obs_path = str(station_dir / f"{mac}.obs")
    nav_path = str(station_dir / f"{mac}.nav")

    rtk_base.set_coord(mac, {
        "status": "logging",
        "mountpoint": mountpoint,
        "duration_s": duration_s,
        "started_at": _now(),
    })

    def _fail(error: str) -> dict[str, Any]:
        coord = {"status": "failed", "error": error, "computed_at": _now()}
        rtk_base.set_coord(mac, coord)
        return coord

    log_start = datetime.now(tz=timezone.utc)
    try:
        rc = await relay_runner(source_url, rtcm_path, duration_s)
    except Exception as e:  # noqa: BLE001 — any runner failure becomes a status
        return _fail(f"relay error: {e}")
    if rc != 0:
        return _fail(f"mrtk relay exited {rc} (no data logged from {mountpoint}?)")

    try:
        rc = await convert_runner(rtcm_path, obs_path, nav_path, log_start)
    except Exception as e:  # noqa: BLE001
        return _fail(f"convert error: {e}")
    if rc != 0:
        return _fail(f"mrtk convert exited {rc}")
    if not Path(obs_path).is_file() or Path(obs_path).stat().st_size == 0:
        return _fail("convert produced no RINEX observations")

    # Hand off to the PPP state machine (sets processing -> ready | failed),
    # feeding it the broadcast nav convert just produced (if any).
    nav_arg = nav_path if Path(nav_path).is_file() else ""
    return await rtk_base_ppp.run_ppp_job(
        mac, obs_path,
        lambda obs: ppp_runner(obs, nav_arg),
        semidyna_par=semidyna_par,
    )


# ── Real runners (container-only) ─────────────────────────────────────────────
#
# mrtk writes progress to stderr for as long as it runs (convert: per epoch,
# relay: every 5 s). Never give it a PIPE that nobody reads: once the pipe is
# full mrtk blocks on the write. That was the hang on a 3 h log, and it would
# stop a relay after about 4 h.

async def default_relay_runner(source_url: str, out_path: str, duration_s: float) -> int:
    """Real relay: `mrtk relay -in ntrip://.../<mount> -out <file>` for
    duration_s, then terminate. Returns 0 if a non-empty log was written.

    Container-only: needs the mrtk binary and a live caster.
    """
    cmd = ["mrtk", "relay", "-in", source_url, "-out", out_path]
    proc = await asyncio.create_subprocess_exec(
        *cmd,
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.DEVNULL,
        stderr=asyncio.subprocess.DEVNULL,  # see "Real runners" note
    )
    try:
        await asyncio.wait_for(proc.wait(), timeout=duration_s)
    except asyncio.TimeoutError:
        # mrtk relay runs until killed; stopping it after duration_s is normal.
        proc.terminate()
        try:
            await asyncio.wait_for(proc.wait(), timeout=5.0)
        except asyncio.TimeoutError:
            proc.kill()
            await proc.wait()
    try:
        has_data = Path(out_path).is_file() and Path(out_path).stat().st_size > 0
    except OSError:
        has_data = False
    return 0 if has_data else 1


async def default_convert_runner(
    rtcm_path: str, obs_path: str, nav_path: str, log_start: datetime
) -> int:
    """Real convert: RTCM3 log → RINEX obs (+ broadcast nav), 30 s decimation.

    Container-only. Precise ephemeris for PPP is wired separately (see
    rtk_base_ppp.default_ppp_runner TODO); here we emit the broadcast nav.

    The captured stream is first MSM-normalized (see normalize_rtcm_mmb) so the
    converter actually flushes epochs; without it the F9P stream yields 0 obs.

    Without -tr, mrtk takes the date from the file's modification time, which is
    the END of the log: one of more than ~12 h then converts to no observations
    at all, still with exit code 0 (MRTKLIB 0.7.21).
    """
    conv_in = rtcm_path
    try:
        out, n_frames, n_cleared = normalize_rtcm_mmb(Path(rtcm_path).read_bytes())
        conv_in = rtcm_path + ".norm"
        Path(conv_in).write_bytes(out)
        logger.info("rtcm normalize: %d frames, DF393 cleared on %d", n_frames, n_cleared)
    except OSError as e:
        logger.warning("rtcm normalize skipped (%s); converting raw", e)

    cmd = [
        "mrtk", "convert", "-r", "rtcm3",
        "-ti", str(LOG_INTERVAL_S),
        *epoch_args("-tr", f"{log_start.astimezone(timezone.utc):%Y/%m/%d %H:%M:%S}"),
        "-o", obs_path, "-n", nav_path,
        conv_in,
    ]
    proc = await asyncio.create_subprocess_exec(
        *cmd,
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.DEVNULL,
        stderr=asyncio.subprocess.DEVNULL,  # see "Real runners" note
    )
    try:
        await asyncio.wait_for(proc.wait(), timeout=CONVERT_TIMEOUT_S)
    except asyncio.TimeoutError:
        logger.warning("mrtk convert exceeded %ds (hung?); terminating", CONVERT_TIMEOUT_S)
        proc.terminate()
        try:
            await asyncio.wait_for(proc.wait(), timeout=5.0)
        except asyncio.TimeoutError:
            proc.kill()
            await proc.wait()
        return 124  # non-zero → run_logging_job fails cleanly (timeout sentinel)
    return proc.returncode if proc.returncode is not None else 1
