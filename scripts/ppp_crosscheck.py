"""Cross-check a base-station PPP coordinate between two independent engines.

    uv run python scripts/ppp_crosscheck.py MRTK.pos LIBGNSS.pos
    uv run python scripts/ppp_crosscheck.py MRTK.pos LIBGNSS.pos \
        --truth -3957184.9683 3310231.0088 3737703.8193

The RTK固定局キット determines a base coordinate with `mrtk post` PPP-static
(services/rtk_base_ppp.py). This script compares that solution against an
independent engine (libgnss++ `gnss ppp`, PyPI `gnsspp`) so a single-engine
blunder cannot silently become a station's permanent coordinate. It reads two
`.pos` files, extracts a robust coordinate from each, and reports the ECEF
difference split into horizontal and vertical, passing only when both are
inside their thresholds (exit 0 pass, 1 fail — CI-friendly).

Why NOT reuse services/rtk_base_ppp.py: parse_pos() takes the *last solved
epoch*. That is correct for RTKLIB/mrtk (its static filter accumulates, so the
last epoch is the best estimate) but a trap for libgnss++, whose PPP-static can
diverge to metres over the last ~hour of a daily pass while still flagging the
epochs valid (measured 2026-12-21 on IGS Tsukuba: last ~4.5% of epochs up to
2.2 m off, status still 1). So here the coordinate is the *median over the
converged tail with outlier rejection*, which is robust to that divergence and
also fine for mrtk.

Horizontal and vertical get separate thresholds on purpose: float PPP (AR off)
pins horizontal to ~cm but leaves a larger vertical bias (ZTD / antenna PCO
correlation) that differs between implementations — ~6 cm between mrtk and
libgnss++ on the Tsukuba full-day set, with horizontal agreeing to 3 mm.

Pure stdlib (no numpy). Formats auto-detected: RTKLIB/mrtk (`date time x y z Q`
or `date time lat lon h Q` in decimal degrees, the format the base-station PPP
job writes) and libgnss++ (`week tow x y z lat lon h status`). Heights are
ellipsoidal; llh is converted to ECEF on reading.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

# WGS84 / GRS80 (identical to the metre for this purpose)
_A = 6378137.0
_F = 1.0 / 298.257223563
_E2 = _F * (2.0 - _F)


def ecef_to_llh(x: float, y: float, z: float) -> tuple[float, float]:
    """ECEF -> geodetic lat/lon (radians). Bowring's closed form; enough for a
    local ENU reference frame."""
    lon = math.atan2(y, x)
    p = math.hypot(x, y)
    if p < 1e-9:  # on the spin axis
        return (math.copysign(math.pi / 2, z), lon)
    b = _A * (1.0 - _F)
    theta = math.atan2(z * _A, p * b)
    lat = math.atan2(
        z + (_E2 / (1.0 - _E2)) * b * math.sin(theta) ** 3,
        p - _E2 * _A * math.cos(theta) ** 3,
    )
    return (lat, lon)


def llh_to_ecef(lat_deg: float, lon_deg: float, h: float) -> tuple[float, float, float]:
    """Geodetic lat/lon (degrees) and ellipsoidal height (m) -> ECEF (m)."""
    lat, lon = math.radians(lat_deg), math.radians(lon_deg)
    n = _A / math.sqrt(1.0 - _E2 * math.sin(lat) ** 2)
    return (
        (n + h) * math.cos(lat) * math.cos(lon),
        (n + h) * math.cos(lat) * math.sin(lon),
        (n * (1.0 - _E2) + h) * math.sin(lat),
    )


def ecef_delta_to_enu(
    dx: float, dy: float, dz: float, lat: float, lon: float
) -> tuple[float, float, float]:
    """An ECEF vector difference -> local East/North/Up at (lat, lon)."""
    sl, cl, so, co = math.sin(lat), math.cos(lat), math.sin(lon), math.cos(lon)
    e = -so * dx + co * dy
    n = -sl * co * dx - sl * so * dy + cl * dz
    u = cl * co * dx + cl * so * dy + sl * dz
    return (e, n, u)


def _median(xs: list[float]) -> float:
    s = sorted(xs)
    n = len(s)
    mid = n // 2
    return s[mid] if n % 2 else 0.5 * (s[mid - 1] + s[mid])


def parse_pos_ecef(path: Path) -> list[tuple[float, float, float]]:
    """Every solved epoch's ECEF x/y/z (metres) from an RTKLIB/mrtk or
    libgnss++ .pos file. Unsolved epochs (Q/status == 0) are dropped."""
    text = path.read_text()
    fmt: str | None = None  # "rtklib" | "libgnss"
    rows: list[tuple[float, float, float]] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith("%"):
            low = line.lower()
            if "libgnss" in low or "gps_week" in low:
                fmt = "libgnss"
            continue
        parts = line.split()
        if len(parts) < 6:
            continue
        if fmt is None:  # first data line: a date token (YYYY/MM/DD) means RTKLIB
            fmt = "rtklib" if "/" in parts[0] else "libgnss"
        qcol = 5 if fmt == "rtklib" else 8
        if len(parts) <= qcol:
            continue
        try:
            x, y, z = float(parts[2]), float(parts[3]), float(parts[4])
            q = int(float(parts[qcol]))
        except ValueError:
            continue
        if q == 0:  # unsolved
            continue
        # An ECEF position on the ground is ~6400 km from the origin, so values in
        # the range of degrees can only be lat/lon.
        if fmt == "rtklib" and abs(x) <= 90.0 and abs(y) <= 360.0:
            x, y, z = llh_to_ecef(x, y, z)
        rows.append((x, y, z))
    return rows


def converged_coord(
    rows: list[tuple[float, float, float]], window: float, outlier_m: float
) -> dict:
    """Robust static coordinate: per-axis median over the last `window` fraction
    of solved epochs, then drop epochs > `outlier_m` from that median (the
    libgnss++ end-of-pass divergence) and recompute. Also reports the surviving
    scatter so a noisy solution is visible rather than silently trusted."""
    if not rows:
        raise ValueError("no solved epochs")
    n = len(rows)
    tail = rows[int(n * (1.0 - window)) :] or rows
    med = tuple(_median([r[i] for r in tail]) for i in range(3))
    kept = [r for r in tail if math.dist(r, med) <= outlier_m]
    rejected = len(tail) - len(kept)
    if kept:
        med = tuple(_median([r[i] for r in kept]) for i in range(3))
    # scatter: max 3D deviation of survivors from the final median
    scatter = max((math.dist(r, med) for r in kept), default=0.0)
    return {
        "ecef": med,
        "n_total": n,
        "n_window": len(tail),
        "n_kept": len(kept),
        "n_rejected": rejected,
        "scatter_m": scatter,
    }


def _fmt_enu(e: float, n: float, u: float) -> str:
    h = math.hypot(e, n)
    return f"H={h * 100:6.2f}cm  V={abs(u) * 100:6.2f}cm  3D={math.sqrt(e * e + n * n + u * u) * 100:6.2f}cm"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Cross-check a base PPP coordinate between two engines."
    )
    ap.add_argument("pos_a", type=Path, help="first .pos (e.g. mrtk post output)")
    ap.add_argument("pos_b", type=Path, help="second .pos (e.g. libgnss++ gnss ppp)")
    ap.add_argument("--label-a", default="engine A", help="name for pos_a")
    ap.add_argument("--label-b", default="engine B", help="name for pos_b")
    ap.add_argument(
        "--truth",
        type=float,
        nargs=3,
        metavar=("X", "Y", "Z"),
        help="known ECEF (m); also report each engine's error against it",
    )
    ap.add_argument(
        "--window",
        type=float,
        default=0.5,
        help="fraction of trailing epochs for the converged median (default 0.5)",
    )
    ap.add_argument(
        "--outlier",
        type=float,
        default=1.0,
        help="reject epochs this many metres from the window median (default 1.0)",
    )
    ap.add_argument(
        "--max-h",
        type=float,
        default=0.05,
        help="max horizontal engine-to-engine difference, m (default 0.05)",
    )
    ap.add_argument(
        "--max-v",
        type=float,
        default=0.15,
        help="max vertical engine-to-engine difference, m (default 0.15)",
    )
    args = ap.parse_args(argv)

    try:
        a = converged_coord(parse_pos_ecef(args.pos_a), args.window, args.outlier)
        b = converged_coord(parse_pos_ecef(args.pos_b), args.window, args.outlier)
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    # ENU reference: engine A's coordinate
    lat, lon = ecef_to_llh(*a["ecef"])

    def line(label: str, c: dict) -> None:
        print(
            f"  {label:<12} ECEF {c['ecef'][0]:.4f} {c['ecef'][1]:.4f} {c['ecef'][2]:.4f}"
        )
        note = ""
        if c["n_rejected"]:
            note = f"  [rejected {c['n_rejected']} diverged epoch(s)]"
        print(
            f"  {'':<12} from {c['n_kept']}/{c['n_window']} converged epochs "
            f"(of {c['n_total']} solved), scatter {c['scatter_m'] * 100:.1f}cm{note}"
        )

    print("Converged coordinates:")
    line(args.label_a, a)
    line(args.label_b, b)

    de = tuple(b["ecef"][i] - a["ecef"][i] for i in range(3))
    e, n, u = ecef_delta_to_enu(*de, lat, lon)
    h = math.hypot(e, n)
    print(f"\nEngine-to-engine ({args.label_b} - {args.label_a}):")
    print(f"  {_fmt_enu(e, n, u)}")

    if args.truth:
        print("\nVs truth:")
        for label, c in ((args.label_a, a), (args.label_b, b)):
            d = tuple(c["ecef"][i] - args.truth[i] for i in range(3))
            te, tn, tu = ecef_delta_to_enu(*d, lat, lon)
            print(f"  {label:<12} {_fmt_enu(te, tn, tu)}")

    ok_h = h <= args.max_h
    ok_v = abs(u) <= args.max_v
    print(
        f"\nThresholds: horizontal <= {args.max_h * 100:.1f}cm "
        f"[{'PASS' if ok_h else 'FAIL'}], vertical <= {args.max_v * 100:.1f}cm "
        f"[{'PASS' if ok_v else 'FAIL'}]"
    )
    passed = ok_h and ok_v
    print("RESULT:", "PASS — engines agree" if passed else "FAIL — engines disagree")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
