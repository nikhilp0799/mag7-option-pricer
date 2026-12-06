"""Robustness sweep across all 7 tickers (scripts/sweep.py), offline snapshots only.

The window-basis cases run by default. The full-history-basis cases are marked
``slow``; run them with ``pytest -m slow`` (or ``pytest -m ""`` for everything).
"""

from __future__ import annotations

import math

import pytest

from scripts import sweep

CASES = [(t, y) for t in sweep.TICKERS for y in sweep.WINDOW_YEARS]
IDS = [f"{t}-{y}y" for t, y in CASES]
IV_RATIO_BOUNDS = (0.8, 1.6)
MAX_Z = 4.0
MAX_MARTINGALE_Z = 3.0  # the app's sampling-noise threshold


def _check_common(row: dict) -> None:
    assert row["error"] == "", row["error"]
    assert row["drift_method"] == "equal"  # the default
    for z_col, itm_col in sweep.Z_PAIRS:
        itm = row[itm_col]
        if itm == 0 or itm >= sweep.MIN_ITM_PATHS:  # skip rare events: SE unreliable
            assert abs(row[z_col]) < MAX_Z, (z_col, row[z_col], itm)
    assert abs(row["gbm_martingale_z"]) <= MAX_MARTINGALE_Z, row["gbm_martingale_z"]
    assert abs(row["mix_martingale_z"]) <= MAX_MARTINGALE_Z, row["mix_martingale_z"]


@pytest.mark.parametrize("ticker,years", CASES, ids=IDS)
def test_window_basis(ticker, years):
    row = sweep.run_case(ticker, years, "window")
    _check_common(row)
    # Near-the-money strikes: every z-score is meaningful.
    for _, itm_col in sweep.Z_PAIRS:
        assert row[itm_col] >= sweep.MIN_ITM_PATHS
    iv, ratio = row["mix_iv"], row["iv_ratio"]
    if math.isfinite(iv):
        lo, hi = IV_RATIO_BOUNDS
        assert lo <= ratio <= hi, (ticker, years, iv, row["sigma"])


@pytest.mark.slow
@pytest.mark.parametrize("ticker,years", CASES, ids=IDS)
def test_full_history_basis(ticker, years):
    # Deep in-the-money strikes (K/S0 down to ~0.004): the call's implied vol sits
    # far out in the smile's left wing, so the IV/sigma band does not apply.
    row = sweep.run_case(ticker, years, "full")
    _check_common(row)
    iv = row["mix_iv"]
    assert math.isnan(iv) or iv > 0


def test_window_start():
    assert sweep.window_start(1) == sweep.date(2024, 1, 1)
    assert sweep.window_start(5) == sweep.date(2020, 1, 1)


def test_z_score_handles_zero_se():
    est = sweep.MCEstimate(0.0, 0.0, 0.0, 0.0, 100, 0.95)
    assert sweep.z_score(est, 1e-9, S0=100.0) == 0.0
    assert math.isinf(sweep.z_score(est, 1.0, S0=100.0))


def test_run_sweep_records_errors_instead_of_raising():
    results = sweep.run_sweep(tickers=["AAPL"], years=[1], bases=["bogus"], n=1_000)
    assert len(results) == 1
    assert results.loc[0, "error"].startswith("ValueError: strike_basis must be")
