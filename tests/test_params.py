"""Offline tests for parameter estimation."""

from __future__ import annotations

import math
from datetime import date

import numpy as np
import pandas as pd
import pytest

from src import data, params
from src.data import DataSource

# --- helpers -----------------------------------------------------------------


def _series(values, start="2024-01-01") -> pd.Series:
    idx = pd.bdate_range(start, periods=len(values), name="Date")
    return pd.Series(np.asarray(values, dtype=float), index=idx, name="Close")


def _frame(values, start="2024-01-01") -> pd.DataFrame:
    return _series(values, start).to_frame()


def _random_walk(n: int, seed: int, s0: float = 100.0, daily_sd: float = 0.02) -> np.ndarray:
    rng = np.random.default_rng(seed)
    rets = rng.normal(0.0005, daily_sd, n - 1)
    return s0 * np.exp(np.concatenate([[0.0], np.cumsum(rets)]))


WINDOW = _frame(_random_walk(120, seed=1, s0=100.0), start="2024-01-01")
FULL = _frame(_random_walk(1000, seed=2, s0=400.0), start="2020-01-01")
SNAPSHOT_SOURCE = DataSource(source="snapshot", snapshot_last_date=date(2026, 12, 3))


def fake_prices(ticker, start=None, end=None):
    return WINDOW, SNAPSHOT_SOURCE


def fake_history(ticker):
    return FULL, SNAPSHOT_SOURCE


def fake_rate(as_of_date=None):
    return 0.0315, "snapshot"


FAKES = {"price_loader": fake_prices, "history_loader": fake_history, "rate_loader": fake_rate}


def _build(**kwargs):
    args = {"ticker": "AAPL", "start": "2024-01-01", "end": "2024-06-14", **kwargs}
    return params.build_inputs(**args, **FAKES)


# --- estimators --------------------------------------------------------------


def test_strike_matches_known_quantile():
    prices = _series([10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110])
    # 60th percentile of 11 evenly spaced points: index 0.6 * 10 = 6 -> 70.
    assert params.estimate_strike(prices) == 70.0
    assert params.estimate_strike(prices) == np.quantile(prices.to_numpy(), 0.60, method="linear")


def test_strike_matches_np_quantile_on_price_levels():
    prices = _series(_random_walk(257, seed=7))
    expected = np.quantile(prices.to_numpy(), 0.60, method="linear")
    assert params.estimate_strike(prices) == expected
    assert params.estimate_strike(prices, q=0.25) == np.quantile(prices.to_numpy(), 0.25)


def test_strike_rejects_bad_quantile():
    with pytest.raises(ValueError, match="quantile"):
        params.estimate_strike(_series([1, 2, 3]), q=1.5)


def test_volatility_zero_for_constant_log_return():
    prices = _series(100.0 * np.exp(0.001 * np.arange(300)))
    assert params.estimate_volatility(prices) == pytest.approx(0.0, abs=1e-12)


def test_volatility_matches_known_sample_std():
    rng = np.random.default_rng(42)
    rets = rng.normal(0.0, 0.015, 500)
    prices = _series(50.0 * np.exp(np.concatenate([[0.0], np.cumsum(rets)])))
    expected = np.std(rets, ddof=1) * math.sqrt(252)
    assert params.estimate_volatility(prices) == pytest.approx(expected, abs=1e-10)


def test_volatility_custom_trading_days():
    prices = _series(_random_walk(200, seed=3))
    v252 = params.estimate_volatility(prices)
    v365 = params.estimate_volatility(prices, trading_days=365)
    assert v365 == pytest.approx(v252 * math.sqrt(365 / 252))


def test_estimate_spot_returns_last_value():
    prices = _series([5.0, 6.0, 7.5, 7.0])
    assert params.estimate_spot(prices) == 7.0
    assert params.estimate_spot(prices.to_frame()) == 7.0


def test_estimate_spot_respects_end_date():
    prices = _series([5.0, 6.0, 7.5, 7.0])  # 2024-01-01 .. 2024-01-04
    assert params.estimate_spot(prices, end="2024-01-03") == 7.5


def test_log_returns_length_and_no_nans():
    prices = _series(_random_walk(100, seed=5))
    rets = params.log_returns(prices)
    assert len(rets) == len(prices) - 1
    assert not rets.isna().any()
    assert rets.iloc[0] == pytest.approx(math.log(prices.iloc[1] / prices.iloc[0]))


def test_log_returns_drops_input_nans():
    prices = _series([100.0, np.nan, 101.0, 102.0])
    rets = params.log_returns(prices)
    assert len(rets) == 2
    assert not rets.isna().any()


def test_log_returns_rejects_non_positive_prices():
    with pytest.raises(ValueError, match="positive"):
        params.log_returns(_series([1.0, 0.0, 2.0]))


# --- build_inputs ------------------------------------------------------------


def test_build_inputs_window_basis():
    inp = _build()
    closes = WINDOW["Close"]
    assert inp.strike_basis == "window"
    assert inp.S0 == closes.iloc[-1]
    assert inp.K == np.quantile(closes.to_numpy(), 0.60)
    assert inp.sigma == pytest.approx(params.estimate_volatility(closes))
    assert inp.n_obs == len(WINDOW)
    assert inp.k_n_obs == len(WINDOW)
    assert inp.T == 1.0
    assert inp.price_source == "snapshot"
    assert "2026-12-03" in inp.price_source_detail
    assert inp.mu_daily == pytest.approx(params.log_returns(closes).mean())
    assert inp.sigma_daily * math.sqrt(252) == pytest.approx(inp.sigma)


def test_window_and_full_strike_basis_differ():
    win = _build(strike_basis="window")
    full = _build(strike_basis="full")
    assert full.K == np.quantile(FULL["Close"].to_numpy(), 0.60)
    assert win.K != full.K
    # S0 and sigma always come from the window.
    assert full.S0 == win.S0
    assert full.sigma == win.sigma
    assert full.k_n_obs == len(FULL)
    assert full.k_first_obs == FULL.index[0].date()


def test_full_basis_excludes_prices_after_end_date():
    # History runs well past the End Date, with a huge jump right after it.
    end = pd.Timestamp("2024-06-14")
    idx = pd.bdate_range("2020-01-01", "2026-06-30", name="Date")
    closes = np.where(idx <= end, 100.0 + np.arange(len(idx)) * 0.01, 10_000.0)
    history = pd.DataFrame({"Close": closes}, index=idx)

    def long_history(ticker):
        return history, SNAPSHOT_SOURCE

    inp = params.build_inputs(
        "AAPL",
        "2024-01-01",
        end,
        strike_basis="full",
        price_loader=fake_prices,
        history_loader=long_history,
        rate_loader=fake_rate,
    )
    upto_end = history.loc[:end, "Close"]
    assert inp.K == np.quantile(upto_end.to_numpy(), 0.60)
    assert inp.K < 10_000.0
    assert inp.k_last_obs == end.date()  # End Date itself is included
    assert inp.k_n_obs == len(upto_end)
    assert inp.k_first_obs == date(2020, 1, 1)


def test_moneyness_is_spot_over_strike():
    inp = _build()
    assert inp.moneyness == pytest.approx(inp.S0 / inp.K)


def test_r_override_is_used_and_labelled():
    inp = _build(r_override=0.05)
    assert inp.r == 0.05
    assert inp.r_source == "user override"


def test_default_rate_path_uses_rate_loader():
    seen = {}

    def rate_loader(as_of_date=None):
        seen["as_of"] = as_of_date
        return 0.0315, "snapshot"

    inp = params.build_inputs(
        "AAPL",
        "2024-01-01",
        "2024-06-14",
        price_loader=fake_prices,
        history_loader=fake_history,
        rate_loader=rate_loader,
    )
    assert inp.r == 0.0315
    assert inp.r_source == "snapshot"
    assert seen["as_of"] == "2024-06-14"


def test_build_inputs_is_frozen():
    inp = _build()
    with pytest.raises(AttributeError):
        inp.S0 = 1.0


# --- validation --------------------------------------------------------------


def test_one_month_window_is_enough():
    def month_prices(ticker, start=None, end=None):
        return _frame(_random_walk(19, seed=9)), SNAPSHOT_SOURCE  # the shortest calendar month

    inp = params.build_inputs(
        "AAPL",
        "2023-02-01",
        "2023-02-28",
        price_loader=month_prices,
        history_loader=fake_history,
        rate_loader=fake_rate,
    )
    assert inp.n_obs == 19 < params.SHORT_WINDOW_OBSERVATIONS


def test_too_few_rows_raises():
    def short_prices(ticker, start=None, end=None):
        return _frame(_random_walk(params.MIN_OBSERVATIONS - 1, seed=9)), SNAPSHOT_SOURCE

    with pytest.raises(ValueError, match="choose a longer date range"):
        params.build_inputs(
            "AAPL",
            "2024-01-01",
            "2024-02-09",
            price_loader=short_prices,
            history_loader=fake_history,
            rate_loader=fake_rate,
        )


@pytest.mark.parametrize("T", [0, 0.0, -1.0, 11, 10.5, float("nan")])
def test_bad_maturity_raises(T):
    with pytest.raises(ValueError, match="Maturity T"):
        _build(T=T)


def test_maturity_bounds_inclusive_at_ten_years():
    assert _build(T=10).T == 10.0


def test_bad_strike_basis_raises():
    with pytest.raises(ValueError, match="strike_basis"):
        _build(strike_basis="history")


@pytest.mark.parametrize("r", [0.5, -0.06, float("inf")])
def test_bad_r_override_raises(r):
    with pytest.raises(ValueError, match="override"):
        _build(r_override=r)


def test_constant_prices_raise_on_zero_volatility():
    def flat_prices(ticker, start=None, end=None):
        return _frame(np.full(60, 100.0)), SNAPSHOT_SOURCE

    with pytest.raises(ValueError, match="volatility"):
        params.build_inputs(
            "AAPL",
            "2024-01-01",
            "2024-03-22",
            price_loader=flat_prices,
            history_loader=fake_history,
            rate_loader=fake_rate,
        )


# --- real snapshot -----------------------------------------------------------


def test_real_snapshot_aapl_sanity(monkeypatch):
    def _fail(symbol):
        raise ConnectionError("network disabled in tests")

    monkeypatch.setattr(data, "_fetch_live", _fail)

    inp = params.build_inputs("AAPL", "2023-01-01", "2024-12-31")
    window, _ = data.load_prices("AAPL", "2023-01-01", "2024-12-31")
    closes = window["Close"]

    assert inp.price_source == "snapshot"
    assert inp.r_source == "snapshot"
    assert 0.10 < inp.sigma < 0.60
    assert closes.min() <= inp.K <= closes.max()
    assert inp.S0 > 0
    assert inp.S0 == closes.iloc[-1]
    assert 0.0 < inp.r < 0.2
    assert inp.n_obs == len(closes)
    assert inp.first_obs == date(2023, 1, 3)
    assert inp.last_obs == date(2024, 12, 31)


# --- display -----------------------------------------------------------------


def test_to_display_rows_covers_core_parameters():
    inp = _build()
    rows = inp.to_display_rows()
    assert all(len(row) == 3 for row in rows)
    by_name = {name: (value, why) for name, value, why in rows}
    labels = list(by_name)
    for key in ("S0", "K", "sigma", "r", "T"):
        assert any(key in label for label in labels), f"no row for {key}"
    assert by_name["Strike K"][0] == inp.K
    assert "60th percentile" in by_name["Strike K"][1]
    assert f"({inp.n_obs} obs)" in by_name["Strike K"][1]
    assert by_name["Spot S0"][0] == inp.S0
    assert by_name["Volatility sigma"][0] == inp.sigma
    assert by_name["Risk-free rate r"][0] == inp.r
    assert by_name["Maturity T (years)"][0] == inp.T


def test_display_rows_label_full_basis_and_override():
    rows = {n: why for n, _, why in _build(strike_basis="full", r_override=0.02).to_display_rows()}
    assert rows["Strike K"] == (
        "60th percentile of all adjusted closes from first available date to End Date "
        f"({len(FULL)} obs)"
    )
    assert rows["Risk-free rate r"] == "User override, continuously compounded"
    assert _build(r_override=0.02).irx_discount_yield is None


def test_display_rows_show_discount_yield_and_continuous_rate():
    inp = _build()  # fake_rate: r = 0.0315 from the snapshot
    rows = {n: why for n, _, why in inp.to_display_rows()}
    d = inp.irx_discount_yield
    assert d == pytest.approx((1 - math.exp(-0.0315 * 91 / 365)) * 360 / 91)
    assert rows["Risk-free rate r"].startswith(
        f"13-week T-bill discount yield d = {d:.3%}, converted to continuously "
        f"compounded r = {inp.r:.3%}"
    )
