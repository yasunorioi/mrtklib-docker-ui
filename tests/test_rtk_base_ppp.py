"""Tests for base-station PPP: .pos parsing + job orchestration state machine.

mrtk itself is not run here — the parser is pure and the orchestration takes an
injected runner, so both are verifiable without the binary.
"""

import asyncio

import pytest

from mrtklib_web_ui.api import rtk_base
from mrtklib_web_ui.services import rtk_base_ppp

MAC = "aabbccddeeff"

POS_LLH = """\
% program   : RTKLIB
%  GPST                  latitude(deg) longitude(deg)  height(m)   Q  ns   sdn(m)   sde(m)   sdu(m)
2024/01/01 00:00:00.000   43.0000000  141.0000000   100.000  2  8   0.100  0.120  0.300
2024/01/01 00:00:30.000   43.0000010  141.0000010   100.010  1  10  0.008  0.009  0.020
"""

POS_ECEF = """\
%  GPST                x-ecef(m)      y-ecef(m)      z-ecef(m)   Q  ns   sdx(m)   sdy(m)   sdz(m)
2024/01/01 00:00:00.000  -3955900.100  3350500.200  4380100.300  1  9  0.010  0.011  0.012
"""

POS_UNSOLVED = """\
%  GPST                  latitude(deg) longitude(deg)  height(m)   Q  ns
2024/01/01 00:00:00.000   43.0  141.0  100.0  0  0
"""


def test_parse_pos_llh_takes_last_solved():
    sol = rtk_base_ppp.parse_pos(POS_LLH)
    assert sol is not None
    assert sol["n_epochs"] == 2
    assert sol["q"] == 1 and sol["ns"] == 10
    assert sol["llh"]["lat"] == pytest.approx(43.0000010)
    assert sol["llh"]["h"] == pytest.approx(100.010)
    assert sol["sd"]["n"] == pytest.approx(0.008)
    assert sol["accuracy_h"] == pytest.approx((0.008**2 + 0.009**2) ** 0.5)


def test_parse_pos_ecef():
    sol = rtk_base_ppp.parse_pos(POS_ECEF)
    assert sol is not None
    assert "ecef" in sol and "llh" not in sol
    assert sol["ecef"]["x"] == pytest.approx(-3955900.100)
    assert sol["sd"]["z"] == pytest.approx(0.012)


def test_parse_pos_no_solution_returns_none():
    assert rtk_base_ppp.parse_pos(POS_UNSOLVED) is None
    assert rtk_base_ppp.parse_pos("% header only\n") is None


@pytest.fixture
def recorder(monkeypatch):
    calls = []
    monkeypatch.setattr(rtk_base, "set_coord", lambda mac, coord: calls.append((mac, coord)))
    return calls


def test_run_ppp_job_success(recorder):
    async def runner(_obs):
        return 0, POS_LLH

    coord = asyncio.run(rtk_base_ppp.run_ppp_job(MAC, "/workspace/x.obs", runner))
    assert [c[1]["status"] for c in recorder] == ["processing", "ready"]
    assert coord["status"] == "ready"
    assert coord["frame"].startswith("ITRF")
    assert coord["llh"]["lat"] == pytest.approx(43.0000010)


def test_run_ppp_job_nonzero_exit(recorder):
    async def runner(_obs):
        return 1, ""

    coord = asyncio.run(rtk_base_ppp.run_ppp_job(MAC, "/workspace/x.obs", runner))
    assert coord["status"] == "failed" and "exited 1" in coord["error"]
    assert [c[1]["status"] for c in recorder] == ["processing", "failed"]


def test_run_ppp_job_runner_raises(recorder):
    async def runner(_obs):
        raise RuntimeError("boom")

    coord = asyncio.run(rtk_base_ppp.run_ppp_job(MAC, "/workspace/x.obs", runner))
    assert coord["status"] == "failed" and "boom" in coord["error"]


def test_run_ppp_job_unsolved(recorder):
    async def runner(_obs):
        return 0, POS_UNSOLVED

    coord = asyncio.run(rtk_base_ppp.run_ppp_job(MAC, "/workspace/x.obs", runner))
    assert coord["status"] == "failed" and "no solved epoch" in coord["error"]
