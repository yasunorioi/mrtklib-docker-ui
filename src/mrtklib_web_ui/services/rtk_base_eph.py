"""Ephemeris products for base-station PPP.

`mrtk post` PPP-static needs satellite orbits/clocks the F9P stream does not
carry (the base emits observations only — no RTCM ephemeris). This module finds
the days the RINEX obs covers and fetches, into a shared cache, the broadcast
nav and (when already published) the precise orbit+clock for each of them. All stations reuse one cached copy per day (idea-note: 精密暦は全局で共有キャッシュ).

Source is NASA CDDIS via the existing Earthdata downloader (same creds as the
Data Downloader tool). Broadcast nav stays gzip-compressed (`mrtk post` reads it),
but precise products are decompressed here: `mrtk post` silently ignores a
`.SP3.gz` and then solves no epoch (checked with MRTKLIB 0.7.19 and 0.7.21).
Rapid products are out in 1 to ~4 days, final ones (fallback) in ~2 weeks, so a
same-day run falls back to broadcast nav; the cm solution finalizes once precise
is published and the job is re-run — matching the design's two-stage timing.

Testability: the orchestration takes an injected `fetch`, so date parsing and
the cache/fallback logic are unit-tested without the network or Earthdata.
"""

import gzip
import logging
import os
import shutil
import tempfile
import zlib
from datetime import date, timedelta
from pathlib import Path
from typing import Awaitable, Callable, Optional

from mrtklib_web_ui.paths import WORKSPACE_ROOT

logger = logging.getLogger(__name__)

EPH_CACHE_DIR = WORKSPACE_ROOT / "rtk_base" / "eph"

# (sp3, clk) product types, in order of preference. Rapid first: on 3 h windows of
# TSK2 (2026 doy 359, against its 24 h solution) the GFZ multi-GNSS rapid was as good
# as a final product (H 1-3 cm, U within 5 cm), and it is out in days, not ~2 weeks.
# CODE's rapid has no BeiDou but is out the next day, GFZ's about 4 days later
# (2027-01-02); 24 h of ENIW on 2026 doy 360 agree within 1 cm between the two.
PRECISE_PRODUCTS = (
    ("sp3_gfz_rapid", "clk_gfz_rapid"),
    ("sp3_cod_rapid", "clk_cod_rapid"),
    ("sp3", "clk"),
)

# A day with less data than this is left out: a log of one day often starts or ends
# a few epochs beyond it, and its products would be missing or fetched for nothing.
MIN_DAY_SECONDS = 600.0

Day = tuple[int, int]  # year, day of year

# Fetch one CDDIS product (product_type, year, doy) into dest_dir; return the
# local path or None. Injected so the orchestration is testable offline.
Fetcher = Callable[[str, int, int, Path], Awaitable[Optional[Path]]]


def obs_date(obs_path: str) -> Optional[Day]:
    """(year, day-of-year) from a RINEX obs 'TIME OF FIRST OBS' header line, or
    None if absent/unparsable."""
    try:
        with open(obs_path, encoding="utf-8", errors="replace") as fp:
            for line in fp:
                if "TIME OF FIRST OBS" in line:
                    parts = line.split()
                    y, m, d = int(parts[0]), int(parts[1]), int(parts[2])
                    return y, date(y, m, d).timetuple().tm_yday
                if "END OF HEADER" in line:
                    break
    except (OSError, ValueError, IndexError):
        return None
    return None


# Rapid products. The Data Downloader does not offer them (final products only), and
# IGS's own rapid is GPS only with 5-min clocks.
RAPID_NAMES = {
    # GPS, GLONASS, Galileo, BeiDou, QZSS
    "sp3_gfz_rapid": "GFZ0MGXRAP_{day:%Y%j}0000_01D_05M_ORB.SP3.gz",
    "clk_gfz_rapid": "GFZ0MGXRAP_{day:%Y%j}0000_01D_30S_CLK.CLK.gz",
    # GPS, GLONASS, Galileo
    "sp3_cod_rapid": "COD0OPSRAP_{day:%Y%j}0000_01D_05M_ORB.SP3.gz",
    "clk_cod_rapid": "COD0OPSRAP_{day:%Y%j}0000_01D_30S_CLK.CLK.gz",
}


def igs_product_url(product_type: str, year: int, doy: int) -> tuple[str, str]:
    """(filename, CDDIS url) of a product: brdc, sp3, clk (IGS final) as in the
    Data Downloader, plus the RAPID_NAMES."""
    from mrtklib_web_ui.api import downloader  # lazy: avoid import cycle
    day = date(year, 1, 1) + timedelta(days=doy - 1)
    if product_type in RAPID_NAMES:
        gps_week = (day - downloader.GPS_EPOCH).days // 7
        path = f"products/{gps_week}/{RAPID_NAMES[product_type].format(day=day)}"
    else:
        path = downloader._igs_product_path(product_type, "IGS", day)
    return path.rsplit("/", 1)[1], f"{downloader.CDDIS_ARCHIVE}/{path}"


def obs_days(obs_path: str) -> list[Day]:
    """The days a RINEX 3/4 obs file covers, in order, without those it only
    touches (MIN_DAY_SECONDS). If that leaves none, the day with the most data;
    without epoch lines, the day in the header. Empty if there is no date."""
    span: dict[date, tuple[float, float]] = {}  # first and last second of the day
    try:
        with open(obs_path, encoding="utf-8", errors="replace") as fp:
            for line in fp:
                if not line.startswith(">"):
                    continue
                try:
                    y, m, d, hh, mm, ss = line[1:].split()[:6]
                    day, t = date(int(y), int(m), int(d)), int(hh) * 3600 + int(mm) * 60 + float(ss)
                except ValueError:
                    continue
                first, last = span.get(day, (t, t))
                span[day] = (min(first, t), max(last, t))
    except OSError:
        return []
    if not span:
        ymd = obs_date(obs_path)
        return [ymd] if ymd else []
    length = {day: last - first for day, (first, last) in span.items()}
    days = [day for day in sorted(span) if length[day] >= MIN_DAY_SECONDS]
    return [(d.year, d.timetuple().tm_yday) for d in days or [max(length, key=lambda d: length[d])]]


async def default_fetcher(product_type: str, year: int, doy: int, dest_dir: Path) -> Optional[Path]:
    """Real fetcher: a product from CDDIS via the Earthdata downloader. Returns the
    local path (also if already cached), or None without credentials or on failure."""
    from mrtklib_web_ui.api import downloader  # lazy: avoid import cycle
    cred = downloader.get_credential("earthdata")
    if not cred:
        return None
    filename, url = igs_product_url(product_type, year, doy)
    dest = Path(dest_dir) / filename
    # 404 = not published yet, which is normal here: not a failed download
    entry = await downloader._download_file(url, dest, auth=cred, missing_codes=(404,))
    return dest if entry["status"] in ("completed", "skipped") else None


def gunzip_cached(path: Path) -> Path:
    """Decompress `x.gz` to `x` beside it (kept as cache) and return `x`; a path
    without .gz is returned as is. Written via a temp file, so a concurrent job
    never reads a half-written product. Raises OSError/EOFError if corrupt."""
    if path.suffix != ".gz":
        return path
    dest = path.with_suffix("")
    if dest.is_file():
        return dest
    fd, tmp = tempfile.mkstemp(prefix=dest.name, suffix=".part", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as out, gzip.open(path, "rb") as src:
            shutil.copyfileobj(src, out)
        os.replace(tmp, dest)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    return dest


async def _precise_pair(
    sp3_type: str, clk_type: str, day: Day, fetch: Fetcher, cache_dir: Path
) -> Optional[tuple[str, str]]:
    """Orbit and clock of one day, decompressed, or None unless both are there."""
    sp3 = await fetch(sp3_type, *day, cache_dir)
    clk = await fetch(clk_type, *day, cache_dir) if sp3 else None
    if not (sp3 and clk):
        return None
    try:
        return str(gunzip_cached(sp3)), str(gunzip_cached(clk))
    except (OSError, EOFError, zlib.error) as e:
        # Broken download: drop it so the next retry fetches it again.
        logger.warning("precise products unreadable (%s); will re-fetch", e)
        sp3.unlink(missing_ok=True)
        clk.unlink(missing_ok=True)
        return None


async def ensure_products(
    days: list[Day],
    fetch: Fetcher,
    want_precise: bool = True,
    cache_dir: Path = EPH_CACHE_DIR,
) -> dict[str, list[str]]:
    """Ensure the ephemeris of all days is in the cache; return {nav, sp3, clk},
    each a list of paths. Broadcast nav is always attempted; precise is
    best-effort, and empty unless one product covers every day: the clocks of two
    centres differ by an offset, which would jump at midnight."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    out: dict[str, list[str]] = {"nav": [], "sp3": [], "clk": []}

    for day in days:
        nav = await fetch("brdc", *day, cache_dir)
        if nav:
            out["nav"].append(str(nav))

    if want_precise and days:
        for sp3_type, clk_type in PRECISE_PRODUCTS:
            pairs = []
            # The last day first: if it is not out yet, the others are not needed
            for day in reversed(days):
                pair = await _precise_pair(sp3_type, clk_type, day, fetch, cache_dir)
                if pair is None:
                    break
                pairs.insert(0, pair)
            if len(pairs) == len(days):
                out["sp3"], out["clk"] = [p[0] for p in pairs], [p[1] for p in pairs]
                break
        else:
            logger.info("precise products not available for %s; broadcast only",
                        ", ".join(f"{y:04d} doy {doy:03d}" for y, doy in days))
    return out
