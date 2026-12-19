"""RTK base-station registry + coordinate API (backbone).

Base stations are identified by their Ethernet MAC (see ~/Downloads/idea-note.md).
A station appears as "new" on first contact (its first coord poll — the MAC hook),
the operator adopts it, and the (future) PPP job writes the determined 元期(JGD)
coordinate to coord.json which the device polls to load into F9P Fixed mode.

Storage (writable root is /workspace only):
  /workspace/rtk_base/stations.json   # registry: mac -> {state, friendly, ...}
  /workspace/rtk_base/<mac>/coord.json # determined coordinate + status

Auth: these routes are NOT public — when MRTK_AUTH_TOKEN is set the device must
send `Authorization: Bearer <token>` (flat single-token model; per-device keys
are a future provisioning layer, not built here).
"""

import asyncio
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from mrtklib_web_ui.paths import WORKSPACE_ROOT, is_within, resolve_path

router = APIRouter()

RTK_BASE_DIR = WORKSPACE_ROOT / "rtk_base"
STATIONS_FILE = RTK_BASE_DIR / "stations.json"

_MAC_RE = re.compile(r"^[0-9a-f]{12}$")
_MOUNTPOINT_RE = re.compile(r"^[A-Za-z0-9_-]{1,32}$")
_registry_lock = asyncio.Lock()


def _check_mac(mac: str) -> str:
    """Canonicalize + validate a MAC to 12 lowercase hex. Rejects anything else,
    which also blocks path traversal (the MAC is used as a directory name)."""
    canon = mac.lower().replace(":", "").replace("-", "")
    if not _MAC_RE.match(canon):
        raise HTTPException(status_code=400, detail="MAC must be 12 hex digits")
    return canon


def _clean_mountpoint(mp: Optional[str]) -> Optional[str]:
    """A caster mountpoint the device reports on its coord poll. Restricted to
    NTRIP-safe chars so it is safe to put in the subscription URL; anything
    invalid is ignored (returns None → keep the existing/default)."""
    if not mp:
        return None
    mp = mp.strip()
    return mp if _MOUNTPOINT_RE.match(mp) else None


def _now() -> str:
    return datetime.now(tz=timezone.utc).isoformat()


def _station_dir(mac: str) -> Path:
    d = RTK_BASE_DIR / mac
    d.mkdir(parents=True, exist_ok=True)
    return d


def _read_registry() -> dict[str, Any]:
    if not STATIONS_FILE.exists():
        return {}
    try:
        return json.loads(STATIONS_FILE.read_text())
    except (json.JSONDecodeError, OSError):
        return {}


def _write_registry(reg: dict[str, Any]) -> None:
    RTK_BASE_DIR.mkdir(parents=True, exist_ok=True)
    STATIONS_FILE.write_text(json.dumps(reg, indent=2, ensure_ascii=False))


def get_station(mac: str) -> Optional[dict[str, Any]]:
    """The registry entry for a MAC (already-canonical), or None if unseen.

    Used by the caster logger to resolve the station's mountpoint without
    re-deriving it (so an operator who renamed the mountpoint is honoured)."""
    return _read_registry().get(mac)


async def _touch_station(mac: str, mountpoint: Optional[str] = None) -> dict[str, Any]:
    """Register the station as 'new' on first contact; refresh last_seen after.

    `mountpoint` is what the device reports it pushes RTCM to (coord poll ?mp=).
    The device is the source of truth, so a reported value is stored/updated; the
    default for a never-reporting station is the bare MAC (the kit self-names by
    MAC — no per-station mountpoint config needed)."""
    async with _registry_lock:
        reg = _read_registry()
        st = reg.get(mac)
        if st is None:
            st = {
                "state": "new",  # new -> (operator adopt) -> active
                "friendly": None,
                "mountpoint": mountpoint or mac,
                "first_seen": _now(),
                "last_seen": _now(),
                "adopted_at": None,
            }
        else:
            st["last_seen"] = _now()
            if mountpoint:
                st["mountpoint"] = mountpoint
        reg[mac] = st
        _write_registry(reg)
        return st


# ---- coord.json: written by the (future) PPP job, read by the device ----

def _coord_path(mac: str) -> Path:
    return _station_dir(mac) / "coord.json"


def read_coord(mac: str) -> dict[str, Any]:
    p = _coord_path(mac)
    if not p.exists():
        return {"status": "none"}
    try:
        return json.loads(p.read_text())
    except (json.JSONDecodeError, OSError):
        return {"status": "none"}


def set_coord(mac: str, coord: dict[str, Any]) -> None:
    """Publish a determined coordinate (called by the PPP job, future slice).

    `coord` should carry: status, epoch, frame, ecef{x,y,z}, llh{lat,lon,h},
    accuracy, computed_at.
    """
    mac = _check_mac(mac)
    _coord_path(mac).write_text(json.dumps(coord, indent=2, ensure_ascii=False))


def pending_stations() -> list[dict[str, Any]]:
    """Stations whose coord is waiting on precise ephemeris (status 'pending'),
    with the logged obs file to re-run. Drives POST /retry-pending — the PPP job
    writes `obs_path` into the pending coord (rtk_base_ppp._pending_coord)."""
    out: list[dict[str, Any]] = []
    for mac in sorted(_read_registry()):
        c = read_coord(mac)
        if c.get("status") == "pending" and c.get("obs_path"):
            out.append({
                "mac": mac, "obs_path": c["obs_path"],
                "obs_year": c.get("obs_year"), "obs_doy": c.get("obs_doy"),
            })
    return out


class AdoptRequest(BaseModel):
    friendly: str | None = None


class ComputeRequest(BaseModel):
    """Trigger a PPP computation on a logged observation file (already staged
    under /workspace). nav_path is the precise ephemeris (optional)."""

    obs_path: str
    nav_path: str | None = None


class LogRequest(BaseModel):
    """Subscribe to this station's caster mountpoint and log for a window, then
    auto-convert + PPP. duration_hours defaults to 1h; the design wants at least
    1–3h, ideally 24h (idea-note)."""

    duration_hours: float = 1.0


def _check_workspace_file(value: str) -> str:
    """Validate an input path is an existing file inside /workspace."""
    p = resolve_path(value)
    if not is_within(p, WORKSPACE_ROOT) or not p.is_file():
        raise HTTPException(status_code=400, detail=f"Not a file under /workspace: {value}")
    return str(p)


@router.get("/stations")
async def list_stations() -> list[dict[str, Any]]:
    """Operator view: all known stations (new/active) with their coord status."""
    reg = _read_registry()
    out: list[dict[str, Any]] = []
    for mac, st in sorted(reg.items()):
        out.append({"mac": mac, **st, "coord_status": read_coord(mac).get("status", "none")})
    return out


@router.get("/{mac}/coord")
async def get_coord(mac: str, mp: Optional[str] = None) -> dict[str, Any]:
    """Device polls its determined coordinate. The first poll registers the
    station as 'new' (the MAC hook) and, when a caster is configured, auto-starts
    the logging→PPP job so the operator need only tap 'survey' on the device.

    `mp` is the caster mountpoint the device pushes RTCM to (so the cloud logger
    subscribes to the right one); omitted → the stored/default mountpoint."""
    mac = _check_mac(mac)
    await _touch_station(mac, _clean_mountpoint(mp))
    _autostart_logging(mac)
    return read_coord(mac)


@router.post("/{mac}/adopt")
async def adopt_station(mac: str, body: AdoptRequest) -> dict[str, Any]:
    """Operator adopts a seen station: mark active and set a friendly name."""
    mac = _check_mac(mac)
    async with _registry_lock:
        reg = _read_registry()
        st = reg.get(mac)
        if st is None:
            raise HTTPException(status_code=404, detail="Station not seen yet")
        st["state"] = "active"
        if body.friendly:
            st["friendly"] = body.friendly
        st["adopted_at"] = _now()
        reg[mac] = st
        _write_registry(reg)
        return {"mac": mac, **st}


async def _kick_ppp(mac: str, obs_path: str, par: Optional[str], nav_path: str = "") -> None:
    """Run one PPP job for a station. Shared by /compute and /retry-pending.
    Lazy import avoids a circular import (rtk_base_ppp imports this module)."""
    from mrtklib_web_ui.services import rtk_base_ppp

    await rtk_base_ppp.run_ppp_job(
        mac, obs_path,
        lambda p: rtk_base_ppp.default_ppp_runner(p, nav_path),
        semidyna_par=par,
    )


@router.post("/{mac}/compute")
async def compute(mac: str, body: ComputeRequest) -> dict[str, str]:
    """Kick a PPP-static computation on a logged obs file (background task).
    Sets coord status to 'processing' immediately; poll coord for the result."""
    mac = _check_mac(mac)
    obs_path = _check_workspace_file(body.obs_path)
    nav_path = _check_workspace_file(body.nav_path) if body.nav_path else ""

    from mrtklib_web_ui.services import semidyna

    par = semidyna.resolve_par_path()  # 運用者設置の SemiDyna par（無ければ ITRF のまま）
    asyncio.create_task(_kick_ppp(mac, obs_path, par, nav_path))
    return {"status": "processing"}


@router.post("/retry-pending")
async def retry_pending() -> dict[str, Any]:
    """Re-run every station waiting on precise ephemeris (status 'pending').

    Each job re-fetches ephemeris for its obs date: now-published precise →
    ready (cm); still missing → stays pending. Idempotent, so it is meant to be
    hit on a schedule (precise IGS products publish ~1 day rapid / ~2 weeks
    final) to finalize cm determination without the operator re-triggering.
    Set MRTK_RTK_RETRY_HOURS to have the server poll this itself (main.py)."""
    from mrtklib_web_ui.services import semidyna

    par = semidyna.resolve_par_path()
    kicked: list[str] = []
    for job in pending_stations():
        p = resolve_path(job["obs_path"])
        if not is_within(p, WORKSPACE_ROOT) or not p.is_file():
            continue  # logged obs was cleaned up — leave the pending record as-is
        asyncio.create_task(_kick_ppp(job["mac"], str(p), par))
        kicked.append(job["mac"])
    return {"retried": len(kicked), "stations": kicked}


def _log_hours_default() -> float:
    """Logging window for an auto-started job, from MRTK_RTK_LOG_HOURS (default
    1h; the design wants ≥1–3h, ideally 24h — the operator tunes it by env)."""
    try:
        h = float(os.environ.get("MRTK_RTK_LOG_HOURS", "").strip() or "1")
    except ValueError:
        h = 1.0
    return h if h > 0 else 1.0


async def _kick_logging(mac: str, duration_s: float, par: Optional[str]) -> None:
    """Run one subscribe→log→convert→PPP job. Shared by /log and the auto-start
    on first coord poll. Lazy import avoids a circular import (the services
    import this module)."""
    from mrtklib_web_ui.services import rtk_base_logger, rtk_base_ppp

    await rtk_base_logger.run_logging_job(
        mac, duration_s,
        rtk_base_logger.default_relay_runner,
        rtk_base_logger.default_convert_runner,
        rtk_base_ppp.default_ppp_runner,
        semidyna_par=par,
    )


def _autostart_logging(mac: str) -> bool:
    """On the device's first coord poll (it polls only after Survey-In converges
    and it is pushing RTCM), kick the cloud logging→PPP automatically so the
    operator taps nothing beyond the station's own survey button. Idempotent:
    only when no job has started yet (coord status 'none') and a caster is
    configured. Reserves the status synchronously so a rapid second poll does not
    double-kick. Returns True if a job was started."""
    if read_coord(mac).get("status") != "none":
        return False

    from mrtklib_web_ui.services import rtk_base_logger, semidyna

    mountpoint = rtk_base_logger.station_mountpoint(mac)
    if rtk_base_logger.caster_source_url(mountpoint) is None:
        return False  # no caster → nothing to subscribe to; leave status 'none'

    set_coord(mac, {"status": "queued", "mountpoint": mountpoint, "queued_at": _now()})
    par = semidyna.resolve_par_path()
    asyncio.create_task(_kick_logging(mac, _log_hours_default() * 3600.0, par))
    return True


@router.post("/{mac}/log")
async def log_and_compute(mac: str, body: LogRequest) -> dict[str, str]:
    """Kick the caster-subscription logger (background): subscribe to the
    station's mountpoint for duration_hours, then auto-convert + PPP. Sets coord
    status to 'logging' immediately; poll coord for progress and the result."""
    mac = _check_mac(mac)
    if body.duration_hours <= 0:
        raise HTTPException(status_code=400, detail="duration_hours must be > 0")

    # Lazy import avoids a circular import (the services import this module).
    from mrtklib_web_ui.services import rtk_base_logger, semidyna

    if rtk_base_logger.caster_source_url(rtk_base_logger.station_mountpoint(mac)) is None:
        raise HTTPException(status_code=400, detail="No caster configured (set MRTK_RTK_CASTER)")

    par = semidyna.resolve_par_path()  # 運用者設置の SemiDyna par（無ければ ITRF のまま）
    asyncio.create_task(_kick_logging(mac, body.duration_hours * 3600.0, par))
    return {"status": "logging"}


@router.post("/{mac}/reset")
async def reset_coord(mac: str) -> dict[str, str]:
    """Device re-survey: drop the determined coordinate (status → none) so the
    next coord poll auto-starts a fresh logging→PPP. Without this a re-survey
    would re-adopt the stale 'ready' coordinate from the previous location."""
    mac = _check_mac(mac)
    set_coord(mac, {"status": "none"})
    return {"status": "none"}


@router.delete("/{mac}")
async def delete_station(mac: str) -> dict[str, str]:
    """Remove a station from the registry (coord.json left on disk)."""
    mac = _check_mac(mac)
    async with _registry_lock:
        reg = _read_registry()
        if reg.pop(mac, None) is None:
            raise HTTPException(status_code=404, detail="Station not found")
        _write_registry(reg)
    return {"status": "deleted"}
