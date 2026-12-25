"""scripts/ppp_crosscheck.py: .pos formats and the pass/fail verdict."""

import importlib.util
import math
from pathlib import Path

import pytest

from mrtklib_web_ui.services import semidyna

_SCRIPT = Path(__file__).parents[1] / "scripts" / "ppp_crosscheck.py"
_spec = importlib.util.spec_from_file_location("ppp_crosscheck", _SCRIPT)
assert _spec and _spec.loader
cc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cc)

XYZ = (-3957184.9683, 3310231.0088, 3737703.8193)


def _rtklib(path: Path, a: float, b: float, c: float) -> Path:
    path.write_text("% GPST\n" + "".join(
        f"2026/12/01 00:00:{i:02d}.000 {a:.9f} {b:.9f} {c:.4f} 6 10\n" for i in range(60)))
    return path


def _libgnss(path: Path, dx: float = 0.0, diverge: float = 0.0) -> Path:
    path.write_text("% libgnss++ gps_week tow\n" + "".join(
        f"2400 {i} {XYZ[0] + dx + (diverge if i >= 57 else 0):.4f} {XYZ[1]:.4f} {XYZ[2]:.4f} 36 140 70 1\n"
        for i in range(60)))
    return path


@pytest.mark.parametrize("llh", [(36.1, 140.08, 70.0), (-33.9, -70.5, 500.0), (0.0, 0.0, 0.0)])
def test_llh_to_ecef_matches_semidyna(llh):
    assert math.dist(cc.llh_to_ecef(*llh), semidyna.llh_to_ecef(*llh)) < 1e-3


def test_llh_pos_is_read_as_ecef(tmp_path):
    rows = cc.parse_pos_ecef(_rtklib(tmp_path / "a.pos", *semidyna.ecef_to_llh(*XYZ)))
    assert len(rows) == 60
    assert math.dist(rows[0], XYZ) < 1e-3


@pytest.mark.parametrize("fmt", ["llh", "xyz"])
def test_verdict(tmp_path, fmt):
    coord = semidyna.ecef_to_llh(*XYZ) if fmt == "llh" else XYZ
    a = str(_rtklib(tmp_path / "a.pos", *coord))
    # agreeing engines pass, even when the end of the pass diverges
    assert cc.main([a, str(_libgnss(tmp_path / "b.pos", 0.01, diverge=2.2))]) == 0
    assert cc.main([a, str(_libgnss(tmp_path / "c.pos", 0.5))]) == 1
