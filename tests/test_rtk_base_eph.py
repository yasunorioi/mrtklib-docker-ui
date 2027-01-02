"""Tests for base-station PPP ephemeris: obs-date parsing + the cache/fallback
orchestration (fetch injected, so no network / Earthdata needed)."""

import asyncio
import gzip
from pathlib import Path

from mrtklib_web_ui.services import rtk_base_eph

RINEX_HEAD = """\
     3.04           OBSERVATION DATA    M: Mixed            RINEX VERSION / TYPE
CONVBIN 0.7.19                          20261219 030713 UTC PGM / RUN BY / DATE
     2026    12    19    03    23   00.0000000     GPS         TIME OF FIRST OBS
                                                            END OF HEADER
"""


def test_obs_date_parses_time_of_first_obs(tmp_path):
    p = tmp_path / "x.obs"
    p.write_text(RINEX_HEAD)
    # 2026-12-19 is day-of-year 353
    assert rtk_base_eph.obs_date(str(p)) == (2026, 353)


def test_obs_date_none_when_absent(tmp_path):
    p = tmp_path / "x.obs"
    p.write_text("     3.04           OBSERVATION DATA\n                 END OF HEADER\n")
    assert rtk_base_eph.obs_date(str(p)) is None
    assert rtk_base_eph.obs_date(str(tmp_path / "missing.obs")) is None


def _fetch_factory(available):
    calls = []

    async def fetch(pt, year, doy, dest_dir):
        calls.append((pt, year, doy))
        if pt not in available:
            return None
        path = dest_dir / f"{pt}.gz"
        path.write_bytes(gzip.compress(pt.encode()))
        return path

    return fetch, calls


def test_ensure_products_precise_when_sp3_and_clk(tmp_path):
    fetch, calls = _fetch_factory({"brdc", "sp3", "clk"})
    out = asyncio.run(rtk_base_eph.ensure_products(2026, 353, fetch, cache_dir=tmp_path))
    assert out["nav"].endswith("brdc.gz")
    # mrtk ignores a .SP3.gz without an error, so precise is handed over plain
    for key in ("sp3", "clk"):
        assert not out[key].endswith(".gz")
        assert Path(out[key]).read_bytes() == key.encode()
    assert not list(tmp_path.glob("*.part"))
    assert ("brdc", 2026, 353) in calls


def test_ensure_products_broadcast_only_when_precise_missing(tmp_path):
    fetch, _ = _fetch_factory({"brdc"})  # sp3/clk 404 (not yet published)
    out = asyncio.run(rtk_base_eph.ensure_products(2026, 353, fetch, cache_dir=tmp_path))
    assert out["nav"].endswith("brdc.gz")
    assert out["sp3"] is None and out["clk"] is None


def test_ensure_products_corrupt_precise_is_refetched(tmp_path):
    async def fetch(product_type, year, doy, dest_dir):
        p = dest_dir / f"{product_type}.gz"
        p.write_bytes(b"not gzip")
        return p

    out = asyncio.run(rtk_base_eph.ensure_products(2026, 353, fetch, cache_dir=tmp_path))
    assert out["sp3"] is None and out["clk"] is None  # -> pending, not failed
    assert sorted(p.name for p in tmp_path.iterdir()) == ["brdc.gz"]


def test_ensure_products_half_precise_is_dropped(tmp_path):
    fetch, _ = _fetch_factory({"brdc", "sp3"})  # clk missing -> precise unusable
    out = asyncio.run(rtk_base_eph.ensure_products(2026, 353, fetch, cache_dir=tmp_path))
    assert out["sp3"] is None and out["clk"] is None


def test_ensure_products_skips_precise_when_not_wanted(tmp_path):
    fetch, calls = _fetch_factory({"brdc", "sp3", "clk"})
    out = asyncio.run(
        rtk_base_eph.ensure_products(2026, 353, fetch, want_precise=False, cache_dir=tmp_path)
    )
    assert out["nav"].endswith("brdc.gz")
    assert out["sp3"] is None
    assert [c[0] for c in calls] == ["brdc"]  # no sp3/clk fetch attempted


def test_igs_product_url_templates():
    from mrtklib_web_ui.services.rtk_base_eph import igs_product_url
    # Broadcast nav lives under data/daily/YYYY/DDD/YYp/ (NOT products/<week>/).
    fn, url = igs_product_url("brdc", 2026, 353)
    assert fn == "BRDC00IGS_R_20263530000_01D_MN.rnx.gz"
    assert url.endswith(f"gnss/data/daily/2026/353/26p/{fn}")
    # Precise orbit/clock live under products/<gps_week>/.
    fn_sp3, url_sp3 = igs_product_url("sp3", 2026, 353)
    assert fn_sp3 == "IGS0OPSFIN_20263530000_01D_15M_ORB.SP3.gz"
    assert "/gnss/products/" in url_sp3
    # Rapid = GFZ multi-GNSS (30 s clocks, all systems the F9P tracks).
    for product_type, tail in (("sp3_rapid", "05M_ORB.SP3.gz"), ("clk_rapid", "30S_CLK.CLK.gz")):
        fn, url = igs_product_url(product_type, 2026, 364)
        assert fn == f"GFZ0MGXRAP_20263640000_01D_{tail}"
        assert url.endswith(f"gnss/products/2451/{fn}")


def test_ensure_products_prefers_rapid(tmp_path):
    fetch, calls = _fetch_factory({"brdc", "sp3_rapid", "clk_rapid", "sp3", "clk"})
    out = asyncio.run(rtk_base_eph.ensure_products(2026, 353, fetch, cache_dir=tmp_path))
    assert Path(out["sp3"]).read_bytes() == b"sp3_rapid"
    assert Path(out["clk"]).read_bytes() == b"clk_rapid"
    assert [c[0] for c in calls] == ["brdc", "sp3_rapid", "clk_rapid"]


def test_ensure_products_never_mixes_rapid_and_final(tmp_path):
    # rapid clk missing -> the whole final pair, not rapid sp3 + final clk
    fetch, _ = _fetch_factory({"brdc", "sp3_rapid", "sp3", "clk"})
    out = asyncio.run(rtk_base_eph.ensure_products(2026, 353, fetch, cache_dir=tmp_path))
    assert Path(out["sp3"]).read_bytes() == b"sp3"
    assert Path(out["clk"]).read_bytes() == b"clk"


def test_default_fetcher_maps_download_status(tmp_path, monkeypatch):
    from mrtklib_web_ui.api import downloader
    calls = []
    status = "completed"

    async def fake_download(url, dest, **kwargs):
        calls.append((url, dest, kwargs))
        return {"status": status}

    monkeypatch.setattr(downloader, "_download_file", fake_download)
    monkeypatch.setattr(downloader, "get_credential", lambda svc: ("u", "p"))

    def fetch():
        return asyncio.run(rtk_base_eph.default_fetcher("sp3_rapid", 2026, 364, tmp_path))

    expected = tmp_path / "GFZ0MGXRAP_20263640000_01D_05M_ORB.SP3.gz"
    assert fetch() == expected
    assert calls[0][1] == expected
    # Not published yet (404) is reported as unavailable, not as a failed download
    assert calls[0][2] == {"auth": ("u", "p"), "missing_codes": (404,)}
    status = "skipped"
    assert fetch() == expected
    status = "unavailable"
    assert fetch() is None
    monkeypatch.setattr(downloader, "get_credential", lambda svc: None)
    assert fetch() is None
    assert len(calls) == 3
