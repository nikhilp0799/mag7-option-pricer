"""Sweep summaries (src/robustness.py) on a small synthetic results table and the real CSV."""

from __future__ import annotations

import math

import pandas as pd
import pytest

from src import robustness


def _row(ticker, window, basis, **kw):
    base = {
        "ticker": ticker,
        "window": window,
        "basis": basis,
        "error": "",
        "warnings": "",
        "iv_ratio": 1.0,
        "iv_shift_ratio": 1.0,
        "gbm_martingale_pct": 0.001,
        "mix_martingale_pct": 0.001,
        "gbm_martingale_z": 0.5,
        "mix_martingale_z": -0.5,
    }
    for z_col, itm_col in robustness.Z_PAIRS:
        base[z_col], base[itm_col] = 0.5, 50_000
    base.update(kw)
    return base


@pytest.fixture
def table() -> pd.DataFrame:
    return pd.DataFrame(
        [
            _row("AAA", "1y", "window", iv_ratio=0.9, iv_shift_ratio=3.0, z_mix_call=-2.5),
            _row("AAA", "2y", "window", iv_ratio=1.2, iv_shift_ratio=0.8),
            # rare event: 5 paying paths, so its huge z is not reliable
            _row("AAA", "1y", "full", z_gbm_put=9.0, itm_gbm_put=5, iv_ratio=50.0),
            # large % error but a noisy estimate: small z
            _row("BBB", "1y", "window", mix_martingale_pct=0.004, warnings="degenerate"),
            # small % error but a precise estimate: large z
            _row("CCC", "1y", "window", gbm_martingale_pct=0.002, gbm_martingale_z=-3.4),
            _row("BBB", "2y", "window", error="ValueError: boom"),
        ]
    )


def test_summarize(table):
    sm = robustness.summarize(table)
    assert sm.n_cases == 6 and sm.n_errors == 1 and sm.n_tickers == 3
    assert sm.max_abs_z == pytest.approx(2.5)
    assert sm.n_z_over_4 == 0
    assert sm.n_z_skipped == 1
    assert sm.max_martingale_pct == pytest.approx(0.004)
    assert sm.max_martingale_abs_z == pytest.approx(3.4)
    assert sm.n_martingale_fail == 1
    assert sm.iv_ratio_range == (0.9, 1.2)  # full basis and failed cases excluded
    assert sm.iv_shift_ratio_range == (0.8, 3.0)


def test_reliable_abs_z_keeps_zero_itm():
    df = pd.DataFrame([_row("AAA", "1y", "window", z_gbm_put=0.0, itm_gbm_put=0)])
    assert robustness.reliable_abs_z(df)["z_gbm_put"].iloc[0] == 0.0


def test_case_and_grid(table):
    assert robustness.case(table, "AAA", "2y")["iv_ratio"] == 1.2
    with pytest.raises(KeyError):
        robustness.case(table, "ZZZ", "1y")
    grid = robustness.iv_ratio_grid(table)
    assert list(grid.columns) == ["1y", "2y"]
    assert grid.loc["AAA", "1y"] == "0.90 (3.00)"
    assert grid.loc["BBB", "1y"] == "1.00 (1.00)"
    assert pd.isna(grid.loc["BBB", "2y"])  # errored case left blank


def test_worst_martingale_case(table):
    worst = robustness.worst_martingale_case(table)  # by |z|
    assert worst["ticker"] == "CCC" and worst["martingale_model"] == "GBM"
    assert worst["martingale_z"] == pytest.approx(-3.4)
    assert worst["martingale_pct"] == pytest.approx(0.002)
    by_pct = robustness.worst_martingale_case(table, by="pct")
    assert by_pct["ticker"] == "BBB" and by_pct["martingale_model"] == "Mixture"
    assert by_pct["martingale_pct"] == pytest.approx(0.004)
    assert by_pct["martingale_z"] == pytest.approx(-0.5)
    with pytest.raises(ValueError):
        robustness.worst_martingale_case(table, by="bogus")


def test_committed_sweep_csv_summarizes_cleanly():
    results = robustness.load_results()
    sm = robustness.summarize(results)
    assert sm.n_cases == len(results) > 0
    assert sm.n_errors == 0
    assert math.isfinite(sm.max_abs_z) and sm.max_abs_z < 4
    assert sm.n_martingale_fail == 0 and sm.max_martingale_abs_z <= 3
    lo, hi = sm.iv_ratio_range
    assert 0 < lo <= hi
