"""Base-station PPP: run `mrtk post` (PPP-static) on logged observations, parse
the .pos result, and publish the ITRF (current-epoch) coordinate via
rtk_base.set_coord.

Scope of this slice (a): stop at the ITRF current-epoch solution
(status "ready", frame "ITRF (current epoch)"). The ITRF→JGD(元期) semi-dynamic
correction is a SEPARATE following slice.

`mrtk` itself only runs inside the Docker image. `parse_pos` and the
orchestration state machine (`run_ppp_job`) are pure/injected and unit-tested on
any host; the real `mrtk` invocation (`default_ppp_runner`) is wired for the
container.
"""

from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, Awaitable, Callable, Optional

from mrtklib_web_ui.api import rtk_base
from mrtklib_web_ui.services import rtk_base_eph, semidyna
from mrtklib_web_ui.services.credentials import get_credential

if TYPE_CHECKING:
    from mrtklib_web_ui.services.mrtk_post_service import MrtkPostConfig

# Bundled in the image (IGS20, matches the IGS final products).
SATELLITE_ATX = "/opt/mrtklib/corrections/madoca/igs20.atx"

# A PPP runner takes an obs file path and returns
# (returncode, pos_text, ephemeris) where ephemeris is "precise" | "broadcast".
# The state machine needs the ephemeris kind to tell a genuine failure from
# "precise ephemeris not published yet" — the latter is `pending`, not `failed`,
# and is re-run (POST /retry-pending) once the IGS product lands.
PppRunner = Callable[[str], Awaitable[tuple[int, str, str]]]


def _now() -> str:
    return datetime.now(tz=timezone.utc).isoformat()


def parse_pos(text: str) -> Optional[dict[str, Any]]:
    """Parse an RTKLIB/mrtk .pos file; return the final solved static solution.

    Handles both llh and ecef output. For static PPP the last solved epoch
    (Q != 0) is the estimate. Returns None if no epoch is solved.
    """
    kind: Optional[str] = None  # "llh" | "ecef"
    last: Optional[dict[str, Any]] = None
    n_epochs = 0

    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith("%"):
            low = line.lower()
            if "latitude" in low:
                kind = "llh"
            elif "x-ecef" in low:
                kind = "ecef"
            continue

        parts = line.split()
        if len(parts) < 7:  # date time + 3 coords + Q + ns
            continue
        try:
            c0, c1, c2 = float(parts[2]), float(parts[3]), float(parts[4])
            q, ns = int(parts[5]), int(parts[6])
        except ValueError:
            continue

        if kind is None:  # no header seen: lat is always < 1000, ECEF is ~1e6
            kind = "ecef" if abs(c0) > 1000 else "llh"
        n_epochs += 1
        if q == 0:
            continue
        sd = []
        if len(parts) >= 10:
            try:
                sd = [float(parts[7]), float(parts[8]), float(parts[9])]
            except ValueError:
                sd = []
        last = {"kind": kind, "epoch": f"{parts[0]} {parts[1]}",
                "q": q, "ns": ns, "sd": sd, "coords": (c0, c1, c2)}

    if last is None:
        return None

    out: dict[str, Any] = {
        "q": last["q"], "ns": last["ns"],
        "epoch": last["epoch"], "n_epochs": n_epochs,
    }
    c = last["coords"]
    if last["kind"] == "llh":
        out["llh"] = {"lat": c[0], "lon": c[1], "h": c[2]}
        if last["sd"]:
            out["sd"] = {"n": last["sd"][0], "e": last["sd"][1], "u": last["sd"][2]}
            out["accuracy_h"] = (last["sd"][0] ** 2 + last["sd"][1] ** 2) ** 0.5
    else:
        out["ecef"] = {"x": c[0], "y": c[1], "z": c[2]}
        if last["sd"]:
            out["sd"] = {"x": last["sd"][0], "y": last["sd"][1], "z": last["sd"][2]}
    return out


def _pending_coord(obs_path: str) -> dict[str, Any]:
    """A run that could not solve only because there is no precise ephemeris:
    not yet published (broadcast-only PPP gives Q=0), or no Earthdata credentials
    to fetch it with, which the operator has to set. Records what the retry needs
    (`obs_path`, read back by rtk_base.pending_stations) so POST /retry-pending
    re-runs it once the IGS product lands; the obs date is kept for the operator
    view ("waiting on precise eph for 2026/doy353")."""
    if get_credential("earthdata"):
        reason = "precise ephemeris not published yet; will finalize to cm when it is"
    else:
        reason = ("no NASA Earthdata credentials, so no ephemeris can be fetched; "
                  "set EARTHDATA_USER / EARTHDATA_PASSWORD or save them in the UI, then retry")
    coord: dict[str, Any] = {
        "status": "pending",
        "reason": reason,
        "obs_path": obs_path,
        "computed_at": _now(),
    }
    days = rtk_base_eph.obs_days(obs_path)
    if days:  # the last one: its products are published last
        coord["obs_year"], coord["obs_doy"] = days[-1]
    return coord


async def run_ppp_job(
    mac: str,
    obs_path: str,
    runner: PppRunner,
    semidyna_par: Optional[str] = None,
    frame_itrf: str = "ITRF (current epoch)",
) -> dict[str, Any]:
    """Orchestrate one PPP computation and publish via set_coord.

    status: processing -> ready | failed. `runner` does the real mrtk run and is
    injected so this state machine is testable without the mrtk binary. If
    `semidyna_par` is given, the ITRF(今期) solution is converted to 測地成果(元期);
    otherwise it is left in ITRF. ECEF is always derived for F9P Fixed.
    """
    rtk_base.set_coord(mac, {"status": "processing", "computed_at": _now()})
    try:
        rc, pos_text, ephemeris = await runner(obs_path)
    except Exception as e:  # noqa: BLE001 — any runner failure becomes a status
        coord = {"status": "failed", "error": f"runner error: {e}", "computed_at": _now()}
        rtk_base.set_coord(mac, coord)
        return coord

    if rc != 0:
        coord = {"status": "failed", "error": f"mrtk post exited {rc}", "computed_at": _now()}
        rtk_base.set_coord(mac, coord)
        return coord

    sol = parse_pos(pos_text)
    if sol is None:
        # No solved epoch. With broadcast-only ephemeris that is the expected
        # same-day outcome (PPP needs precise clocks → Q=0 without them), so this
        # is `pending`, not `failed`: it finalizes to cm once precise publishes
        # (~1 day rapid / ~2 weeks final) and the retry re-runs it. With precise
        # ephemeris present and still no solution, it is a genuine failure.
        if ephemeris != "precise":
            coord = _pending_coord(obs_path)
            rtk_base.set_coord(mac, coord)
            return coord
        coord = {
            "status": "failed",
            "error": "no solved epoch in .pos (precise ephemeris present)",
            "computed_at": _now(),
        }
        rtk_base.set_coord(mac, coord)
        return coord

    # Final llh from the .pos (handle either output format).
    if "llh" in sol:
        lat, lon, hgt = sol["llh"]["lat"], sol["llh"]["lon"], sol["llh"]["h"]
    else:
        lat, lon, hgt = semidyna.ecef_to_llh(
            sol["ecef"]["x"], sol["ecef"]["y"], sol["ecef"]["z"]
        )

    frame = frame_itrf
    if semidyna_par:  # 今期(ITRF) → 元期(測地成果)。par 未設置ならスキップ=ITRFのまま。
        try:
            lat, lon, hgt = semidyna.to_genki(lat, lon, hgt, semidyna_par)
        except Exception as e:  # noqa: BLE001 — unreadable par, or outside its area
            # Not the ITRF value instead: the device would load a wrong-frame coordinate.
            coord = {
                "status": "failed",
                # Type only: str() of jgdtrans' out-of-area error raises itself
                "error": f"semi-dynamic correction failed ({type(e).__name__}): "
                         f"{Path(semidyna_par).name} is unreadable or does not cover the position",
                "computed_at": _now(),
            }
            rtk_base.set_coord(mac, coord)
            return coord
        frame = "測地成果2011/2024 (水平; 元期)"

    x, y, z = semidyna.llh_to_ecef(lat, lon, hgt)
    coord: dict[str, Any] = {
        "status": "ready", "frame": frame, "ephemeris": ephemeris, "computed_at": _now(),
        "llh": {"lat": lat, "lon": lon, "h": hgt},
        "ecef": {"x": x, "y": y, "z": z},
        "q": sol["q"], "ns": sol["ns"], "epoch": sol["epoch"], "n_epochs": sol["n_epochs"],
    }
    if "accuracy_h" in sol:
        coord["accuracy_h"] = sol["accuracy_h"]
    if "sd" in sol:
        coord["sd"] = sol["sd"]
    rtk_base.set_coord(mac, coord)
    return coord


def ppp_static_config(ephemeris: str) -> "MrtkPostConfig":
    """PPP-static settings for `mrtk post`.

    With precise ephemeris: float PPP on IGS products, as MRTKLIB's own
    conf/igs/rnx2rtkp_ppp.toml. The form defaults (AR continuous, broadcast
    ionosphere) are refused by mrtk for correction=igs. Receiver antenna
    calibration stays off: the kit's antenna is not in the ANTEX.

    With broadcast ephemeris the defaults are kept: mrtk then exits 0 without a
    solution, which run_ppp_job turns into `pending`. correction=igs with
    broadcast would be refused and end as `failed`, never retried.
    """
    from mrtklib_web_ui.services.mrtk_post_service import MrtkPostConfig

    config = MrtkPostConfig()
    pos = config.positioning
    pos.positioning_mode = "ppp-static"
    pos.ephemeris_option = ephemeris
    if ephemeris == "precise":
        pos.correction = "igs"
        pos.atmosphere.ionosphere = "dual-freq"
        pos.atmosphere.troposphere = "est-ztdgrad"
        pos.corrections.satellite_antenna = True
        pos.corrections.phase_windup = "on"
        pos.corrections.tidal_correction = "on"
        config.ambiguity_resolution.mode = "off"
        config.files.satellite_atx = SATELLITE_ATX
    return config


async def default_ppp_runner(obs_path: str, nav_path: str = "") -> tuple[int, str, str]:
    """Real runner: build a PPP-static job and run `mrtk post` via the existing
    MrtkPostService (so the PPP TOML is generated by the proven path).

    Container-only: needs the `mrtk` binary + inputs; not run on the dev host.

    The base's RTCM carries observations only, so ephemeris is fetched for the
    obs days (rtk_base_eph): precise orbit+clock (cm-level) when already
    published, else broadcast nav (meter-level, finalize later). Needs Earthdata
    creds for the fetch; without them PPP has no ephemeris and will not solve.
    """
    from mrtklib_web_ui.services.mrtk_post_service import (
        MrtkPostInputFiles,
        MrtkPostJob,
        MrtkPostService,
    )

    nav_file = nav_path
    corrections: list[str] = []
    ephemeris = "broadcast"
    days = rtk_base_eph.obs_days(obs_path)
    if days:
        prods = await rtk_base_eph.ensure_products(days, rtk_base_eph.default_fetcher)
        if prods["nav"]:
            # mrtk finds out the type of each input itself, so the nav files of
            # further days can go with the corrections
            nav_file, *corrections = prods["nav"]
        if prods["sp3"]:
            corrections += prods["sp3"] + prods["clk"]
            ephemeris = "precise"

    if not nav_file and not corrections:
        # Same-day log of an observation-only stream (ZED-F9P RTCM): not even the
        # broadcast file is out yet, and mrtk exits 255 without any ephemeris.
        # Report "nothing solved yet" so the job ends `pending` and is retried.
        return 0, "", ephemeris

    out_pos = str(Path(obs_path).with_suffix(".pos"))
    job = MrtkPostJob(
        config=ppp_static_config(ephemeris),
        input_files=MrtkPostInputFiles(
            rover_obs_file=obs_path,
            base_obs_file=None,
            nav_file=nav_file,
            correction_files=corrections,
            output_file=out_pos,
        ),
    )
    result = await MrtkPostService().run_mrtk_post(job)
    try:
        pos_text = Path(out_pos).read_text()
    except OSError:
        pos_text = ""
    return result.returncode, pos_text, ephemeris
