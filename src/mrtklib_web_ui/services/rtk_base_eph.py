"""Ephemeris products for base-station PPP.

`mrtk post` PPP-static needs satellite orbits/clocks the F9P stream does not
carry (the base emits observations only — no RTCM ephemeris). This module finds
the observation date from the RINEX obs and fetches, into a shared cache, the
broadcast nav and (when already published) the IGS precise orbit+clock for that
day. All stations reuse one cached copy per day (idea-note: 精密暦は全局で共有キャッシュ).

Source is NASA CDDIS via the existing Earthdata downloader (same creds as the
Data Downloader tool). Products stay gzip-compressed — `mrtk post` decompresses
its inputs itself. Precise (OPSFIN) has ~2-week latency, so a same-day run falls
back to broadcast nav (meter-level); the cm solution finalizes once precise is
published and the job is re-run — matching the design's two-stage timing.

Testability: the orchestration takes an injected `fetch`, so date parsing and
the cache/fallback logic are unit-tested without the network or Earthdata.
"""

import logging
from datetime import date
from pathlib import Path
from typing import Awaitable, Callable, Optional

from mrtklib_web_ui.paths import WORKSPACE_ROOT

logger = logging.getLogger(__name__)

EPH_CACHE_DIR = WORKSPACE_ROOT / "rtk_base" / "eph"

# Fetch one CDDIS product (product_type, year, doy) into dest_dir; return the
# local path or None. Injected so the orchestration is testable offline.
Fetcher = Callable[[str, int, int, Path], Awaitable[Optional[Path]]]


def obs_date(obs_path: str) -> Optional[tuple[int, int]]:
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


async def default_fetcher(product_type: str, year: int, doy: int, dest_dir: Path) -> Optional[Path]:
    """Real fetcher: IGS product from CDDIS via the Earthdata downloader."""
    from mrtklib_web_ui.api.downloader import fetch_igs_product  # lazy: avoid import cycle
    return await fetch_igs_product(product_type, year, doy, dest_dir)


async def ensure_products(
    year: int,
    doy: int,
    fetch: Fetcher,
    want_precise: bool = True,
    cache_dir: Path = EPH_CACHE_DIR,
) -> dict[str, Optional[str]]:
    """Ensure the day's ephemeris is in the cache; return {nav, sp3, clk} paths
    (str) or None each. Broadcast nav is always attempted; precise is best-effort
    (sp3 AND clk must both succeed to be usable)."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    out: dict[str, Optional[str]] = {"nav": None, "sp3": None, "clk": None}

    nav = await fetch("brdc", year, doy, cache_dir)
    out["nav"] = str(nav) if nav else None

    if want_precise:
        sp3 = await fetch("sp3", year, doy, cache_dir)
        clk = await fetch("clk", year, doy, cache_dir)
        if sp3 and clk:
            out["sp3"], out["clk"] = str(sp3), str(clk)
        else:
            logger.info("precise products not available for %04d doy %03d; broadcast only", year, doy)
    return out
