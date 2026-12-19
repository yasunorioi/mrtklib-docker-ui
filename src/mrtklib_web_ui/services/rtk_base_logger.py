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

logger = logging.getLogger(__name__)

# A relay runner subscribes to `source_url`, logs to `out_path` for up to
# `duration_s`, and returns a return code (0 = got a non-empty log).
RelayRunner = Callable[[str, str, float], Awaitable[int]]
# A convert runner turns the RTCM3 log into RINEX (obs_path [+ nav_path]).
ConvertRunner = Callable[[str, str, str], Awaitable[int]]
# A PPP runner here takes (obs_path, nav_path) so the logger can hand it the
# broadcast nav convert just produced. rtk_base_ppp.default_ppp_runner matches.
PppWithNav = Callable[[str, str], Awaitable[tuple[int, str]]]

# Decimate to 30 s: the design notes finer sampling does not improve a static
# PPP solution (idea-note 座標決定の手法).
LOG_INTERVAL_S = 30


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
    """The caster mountpoint for a station: the registry value if present,
    else the derived default (`s3ntrip-<mac>`, matching the FW's auto-naming)."""
    st = rtk_base.get_station(mac)
    if st and st.get("mountpoint"):
        return str(st["mountpoint"])
    return f"s3ntrip-{mac}"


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

    try:
        rc = await relay_runner(source_url, rtcm_path, duration_s)
    except Exception as e:  # noqa: BLE001 — any runner failure becomes a status
        return _fail(f"relay error: {e}")
    if rc != 0:
        return _fail(f"mrtk relay exited {rc} (no data logged from {mountpoint}?)")

    try:
        rc = await convert_runner(rtcm_path, obs_path, nav_path)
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
        stderr=asyncio.subprocess.PIPE,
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


async def default_convert_runner(rtcm_path: str, obs_path: str, nav_path: str) -> int:
    """Real convert: RTCM3 log → RINEX obs (+ broadcast nav), 30 s decimation.

    Container-only. Precise ephemeris for PPP is wired separately (see
    rtk_base_ppp.default_ppp_runner TODO); here we emit the broadcast nav.
    """
    cmd = [
        "mrtk", "convert", "-r", "rtcm3",
        "-ti", str(LOG_INTERVAL_S),
        "-o", obs_path, "-n", nav_path,
        rtcm_path,
    ]
    proc = await asyncio.create_subprocess_exec(
        *cmd,
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.DEVNULL,
        stderr=asyncio.subprocess.PIPE,
    )
    await proc.wait()
    return proc.returncode if proc.returncode is not None else 1
