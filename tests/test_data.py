"""Offline tests for the data layer: live fetches are forced to fail."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src import data


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    """Make every live yfinance fetch fail so tests use the snapshots only."""

    def _fail(symbol):
        raise ConnectionError(f"network disabled in tests ({symbol})")

    monkeypatch.setattr(data, "_fetch_live", _fail)


# --- snapshots -------------------------------------------------------------


@pytest.mark.parametrize("ticker", list(data.MAG7))
def test_snapshot_files_exist_and_non_empty(ticker):
    path = data.snapshot_path(ticker)
    assert path.exists(), f"missing snapshot {path}"
    df = pd.read_csv(path, index_col=0, parse_dates=True)
    assert not df.empty
    assert "Close" in df.columns


def test_irx_snapshot_exists():
    assert data.snapshot_path(data.RISK_FREE_SYMBOL).name == "IRX.csv"
    assert data.snapshot_path(data.RISK_FREE_SYMBOL).stat().st_size > 0


def test_mag7_is_ordered_seven_tickers():
    assert list(data.MAG7) == ["AAPL", "MSFT", "NVDA", "GOOGL", "AMZN", "META", "TSLA"]


# --- load_prices / load_full_history --------------------------------------


def test_snapshot_fallback_is_used_and_labelled():
    df, src = data.load_prices("AAPL", "2023-01-01", "2023-12-31")
    assert src.source == "snapshot"
    full = pd.read_csv(data.snapshot_path("AAPL"), index_col=0, parse_dates=True)
    assert src.snapshot_last_date == full.index.max().date()
    assert not df.empty


def test_slicing_respects_date_bounds():
    start, end = pd.Timestamp("2022-03-01"), pd.Timestamp("2022-06-30")
    df, _ = data.load_prices("MSFT", start, end)
    assert df.index.min() >= start
    assert df.index.max() <= end
    # Both bounds are trading days, so inclusive slicing must keep them.
    assert df.index.min() == start
    assert df.index.max() == end


def test_output_shape_sorted_and_clean():
    df, _ = data.load_prices("nvda", "2020-01-01", "2020-12-31")  # case-insensitive
    assert list(df.columns) == ["Close"]
    assert isinstance(df.index, pd.DatetimeIndex)
    assert df.index.is_monotonic_increasing
    assert not df.index.has_duplicates
    assert not df["Close"].isna().any()
    assert (df["Close"] > 0).all()


def test_open_ended_range_matches_full_history():
    full, src = data.load_full_history("TSLA")
    sliced, _ = data.load_prices("TSLA")
    assert src.source == "snapshot"
    pd.testing.assert_frame_equal(full, sliced)


def test_full_history_contains_sliced_window():
    full, _ = data.load_full_history("META")
    window, _ = data.load_prices("META", "2024-01-01", "2024-03-31")
    assert full.index.min() < window.index.min()
    assert full.index.max() >= window.index.max()
    pd.testing.assert_frame_equal(full.loc[window.index], window)


def test_invalid_ticker_raises():
    with pytest.raises(ValueError, match="Unknown ticker"):
        data.load_prices("IBM", "2023-01-01", "2023-12-31")
    with pytest.raises(ValueError, match="Unknown ticker"):
        data.load_full_history("NFLX")


@pytest.mark.parametrize("start,end", [("2023-06-01", "2023-01-01"), ("2023-06-01", "2023-06-01")])
def test_start_not_before_end_raises(start, end):
    with pytest.raises(ValueError, match="must be before"):
        data.load_prices("AAPL", start, end)


def test_range_with_no_data_raises():
    # META was not listed before May 2012.
    with pytest.raises(ValueError, match="No META data"):
        data.load_prices("META", "2000-01-01", "2005-01-01")


def test_live_result_is_used_when_available(monkeypatch):
    idx = pd.bdate_range("2024-01-01", periods=5)
    live = pd.DataFrame({"Close": np.arange(1.0, 6.0)}, index=idx)
    monkeypatch.setattr(data, "_fetch_live", lambda symbol: live)
    df, src = data.load_prices("GOOGL", idx[1], idx[3])
    assert src.source == "live"
    assert src.snapshot_last_date is None
    assert len(df) == 3


def test_empty_live_result_falls_back_to_snapshot(monkeypatch):
    monkeypatch.setattr(data, "_fetch_live", lambda symbol: pd.DataFrame())
    _, src = data.load_prices("AMZN", "2023-01-01", "2023-12-31")
    assert src.source == "snapshot"


def test_normalize_handles_yfinance_multiindex():
    idx = pd.DatetimeIndex(["2024-01-03", "2024-01-02", "2024-01-04"])
    cols = pd.MultiIndex.from_product([["Close", "Open"], ["AAPL"]], names=["Price", "Ticker"])
    raw = pd.DataFrame([[3.0, 9.0], [np.nan, 9.0], [5.0, 9.0]], index=idx, columns=cols)
    out = data._normalize(raw)
    assert list(out.columns) == ["Close"]
    assert out.index.is_monotonic_increasing
    assert out["Close"].tolist() == [3.0, 5.0]


# --- risk-free rate --------------------------------------------------------


@pytest.mark.parametrize("as_of", [None, "2024-06-28", "2023-12-31", "2019-07-15"])
def test_risk_free_rate_is_decimal(as_of):
    rate, label = data.get_risk_free_rate(as_of)
    assert label == "snapshot"
    assert isinstance(rate, float)
    assert 0.0 < rate < 0.2


def test_risk_free_rate_uses_last_close_on_or_before_date():
    irx = pd.read_csv(data.snapshot_path("^IRX"), index_col=0, parse_dates=True)
    # 2023-12-31 is a Sunday: expect the last trading day before it.
    d = irx.loc[:"2023-12-31", "Close"].iloc[-1] / 100
    rate, _ = data.get_risk_free_rate("2023-12-31")
    assert rate == pytest.approx(data.discount_yield_to_continuous(d), abs=1e-15)
    assert rate > d  # a continuously compounded rate sits above the discount yield


# Reference values from Python's decimal module at 40 significant digits.
@pytest.mark.parametrize(
    "d,expected",
    [(0.05, 0.05101753035441984470839), (0.0421, 0.04291347077720314491463)],
)
def test_discount_yield_to_continuous_known_values(d, expected):
    assert data.discount_yield_to_continuous(d) == pytest.approx(expected, abs=1e-12)


def test_discount_yield_to_continuous_zero_and_monotone():
    assert data.discount_yield_to_continuous(0.0) == 0.0
    grid = np.linspace(-0.01, 0.20, 500)
    r = np.array([data.discount_yield_to_continuous(d) for d in grid])
    assert (np.diff(r) > 0).all()


def test_discount_yield_round_trip_and_bad_input():
    for d in (0.0, 0.001, 0.0421, 0.15):
        r = data.discount_yield_to_continuous(d)
        assert data.continuous_to_discount_yield(r) == pytest.approx(d, abs=1e-14)
    with pytest.raises(ValueError, match="non-positive"):
        data.discount_yield_to_continuous(4.0)  # 1 - 4 * 91/360 < 0


def test_risk_free_rate_default_when_no_sources(monkeypatch, tmp_path):
    monkeypatch.setattr(data, "SNAPSHOT_DIR", tmp_path)
    rate, label = data.get_risk_free_rate("2024-01-02")
    assert label == "default"
    assert rate == data.DEFAULT_RISK_FREE_RATE


# --- offline switch ----------------------------------------------------------


def test_offline_env_skips_live_fetch(monkeypatch):
    calls = []

    def _spy(symbol):
        calls.append(symbol)
        raise AssertionError("live fetch must not be called when MAG7_OFFLINE=1")

    monkeypatch.setattr(data, "_fetch_live", _spy)
    monkeypatch.setenv("MAG7_OFFLINE", "1")
    assert data.is_offline()

    df, src = data.load_prices("NVDA", "2024-01-01", "2024-06-30")
    rate, label = data.get_risk_free_rate("2024-06-30")
    full, full_src = data.load_full_history("NVDA")

    assert calls == []
    assert src.source == full_src.source == "snapshot"
    assert src.snapshot_last_date is not None
    assert label == "snapshot"
    assert 0.0 < rate < 0.2
    assert not df.empty and len(full) > len(df)


@pytest.mark.parametrize("value,expected", [("1", True), ("true", True), ("0", False), ("", False)])
def test_is_offline_values(monkeypatch, value, expected):
    monkeypatch.setenv("MAG7_OFFLINE", value)
    assert data.is_offline() is expected


def test_slice_window_matches_load_prices():
    full, _ = data.load_full_history("AMZN")
    window, _ = data.load_prices("AMZN", "2021-03-01", "2021-09-30")
    pd.testing.assert_frame_equal(
        data.slice_window(full, "AMZN", "2021-03-01", "2021-09-30"), window
    )
    with pytest.raises(ValueError, match="must be before"):
        data.slice_window(full, "AMZN", "2021-09-30", "2021-03-01")


def test_rate_on_or_before_handles_missing_history():
    assert data.rate_on_or_before(None, "default", "2024-01-02") == (
        data.DEFAULT_RISK_FREE_RATE,
        "default",
    )
    history, label = data.load_risk_free_history()
    assert label == "snapshot"
    # Before the first ^IRX observation (1960) there is nothing: default.
    assert data.rate_on_or_before(history, label, "1950-01-03")[1] == "default"


def test_snapshot_only_loaders_never_fetch(monkeypatch):
    monkeypatch.delenv(data.OFFLINE_ENV_VAR, raising=False)

    def _fail(symbol):
        raise AssertionError("snapshot-only loader called yfinance")

    monkeypatch.setattr(data, "_fetch_live", _fail)
    df, source = data.load_snapshot_history("msft")
    assert source.source == "snapshot" and source.snapshot_last_date == df.index[-1].date()
    rates, label = data.load_snapshot_risk_free_history()
    assert label == "snapshot" and not rates.empty
    with pytest.raises(ValueError):
        data.load_snapshot_history("IBM")
