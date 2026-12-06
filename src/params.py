"""Parameter estimation: turn historical prices into option pricing inputs.

All estimators are pure functions of a price series. ``build_inputs`` wires
them to the data layer and returns a frozen ``PricingInputs`` record that the
pricers and the UI consume.

Definitions (matching the README "Assumptions" section):

* S0    - last adjusted close in the selected window.
* K     - 60th percentile (linear interpolation) of adjusted close *levels*,
          over the selected window (default) or, optionally, over the full
          available history up to and including the End Date (no look-ahead).
* sigma - sample std (ddof=1) of daily log returns in the window x sqrt(252).
* r     - 13-week T-bill (^IRX) on or before the End Date, converted from its
          bank discount yield d to a continuously compounded rate
          r = -ln(1 - d * 91/360) * 365/91 (in ``src.data``), unless the user
          overrides it with a continuously compounded rate.
* T     - maturity in years, a user input (default 1.0).
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd

from src.data import (
    DataSource,
    DateLike,
    continuous_to_discount_yield,
    get_risk_free_rate,
    load_full_history,
    load_prices,
)

TRADING_DAYS = 252
DEFAULT_STRIKE_QUANTILE = 0.60
MIN_OBSERVATIONS = 15  # three trading weeks: any calendar month (19-23 closes) prices
SHORT_WINDOW_OBSERVATIONS = 60  # below this (about three months) estimates are noisy
MAX_MATURITY_YEARS = 10.0
R_OVERRIDE_BOUNDS = (-0.05, 0.25)
STRIKE_BASES = ("window", "full")

PriceLoader = Callable[..., tuple[pd.DataFrame, DataSource]]
HistoryLoader = Callable[[str], tuple[pd.DataFrame, DataSource]]
RateLoader = Callable[..., tuple[float, str]]


# --- estimators --------------------------------------------------------------


def _as_series(prices: pd.Series | pd.DataFrame) -> pd.Series:
    """Accept a price Series or a frame with a ``Close`` column."""
    if isinstance(prices, pd.DataFrame):
        if "Close" not in prices.columns:
            raise ValueError("Price frame has no 'Close' column.")
        prices = prices["Close"]
    series = pd.Series(prices, dtype=float).dropna()
    if series.empty:
        raise ValueError("Price series is empty.")
    return series


def log_returns(prices: pd.Series | pd.DataFrame) -> pd.Series:
    """Daily log returns ``ln(P_t / P_{t-1})`` with NaNs dropped.

    The result has one fewer element than the (NaN-free) input and is indexed
    by the later date of each pair.
    """
    p = _as_series(prices)
    if (p <= 0).any():
        raise ValueError("Prices must be strictly positive to take log returns.")
    return np.log(p / p.shift(1)).dropna()


def estimate_spot(prices: pd.Series | pd.DataFrame, end: DateLike = None) -> float:
    """Spot price S0: the last adjusted close on or before ``end``.

    With ``end=None`` this is simply the last value of the (date-sorted) series.
    """
    p = _as_series(prices)
    if isinstance(p.index, pd.DatetimeIndex):
        p = p.sort_index()
        if end is not None:
            p = p.loc[: pd.Timestamp(end)]
    if p.empty:
        raise ValueError(f"No prices on or before {end}.")
    return float(p.iloc[-1])


def estimate_strike(prices: pd.Series | pd.DataFrame, q: float = DEFAULT_STRIKE_QUANTILE) -> float:
    """Strike K: the ``q`` quantile of price *levels* (linear interpolation)."""
    if not 0.0 <= q <= 1.0:
        raise ValueError(f"Strike quantile must be in [0, 1], got {q}.")
    p = _as_series(prices)
    return float(np.quantile(p.to_numpy(), q, method="linear"))


def estimate_volatility(
    prices: pd.Series | pd.DataFrame, trading_days: int = TRADING_DAYS
) -> float:
    """Annualised volatility: sample std (ddof=1) of daily log returns x sqrt(trading_days)."""
    rets = log_returns(prices)
    if len(rets) < 2:
        raise ValueError("Need at least 3 prices to estimate volatility.")
    return float(rets.std(ddof=1) * math.sqrt(trading_days))


# --- inputs record -----------------------------------------------------------


def _fmt_date(d: date | None) -> str:
    return d.isoformat() if d is not None else "n/a"


def _describe_source(source: DataSource) -> str:
    if source.source == "live":
        return "live yfinance download"
    if source.source == "snapshot":
        return f"offline snapshot (data through {_fmt_date(source.snapshot_last_date)})"
    return source.source


@dataclass(frozen=True)
class PricingInputs:
    """Everything a pricer needs, plus provenance for display.

    ``start``/``end`` are the dates the user asked for; ``first_obs``/``last_obs``
    are the first and last trading days actually in the window. ``k_first_obs``,
    ``k_last_obs`` and ``k_n_obs`` describe the sample K was computed from (the
    window, or the full history up to the End Date when ``strike_basis == "full"``).
    ``price_snapshot_last_date`` is the snapshot's last date when prices came
    from the offline snapshot, else ``None``.
    """

    ticker: str
    start: date
    end: date
    S0: float
    K: float
    sigma: float
    r: float
    T: float
    strike_basis: str
    strike_quantile: float
    n_obs: int
    price_source: str
    price_source_detail: str
    r_source: str
    mu_daily: float
    sigma_daily: float
    first_obs: date
    last_obs: date
    k_first_obs: date
    k_last_obs: date
    k_n_obs: int
    price_snapshot_last_date: date | None = None

    @property
    def moneyness(self) -> float:
        """S0 / K: above 1 the call is in the money, below 1 the put is."""
        return self.S0 / self.K

    def _strike_explanation(self) -> str:
        pct = f"{self.strike_quantile * 100:g}th percentile"
        if self.strike_basis == "full":
            return (
                f"{pct} of all adjusted closes from first available date to End Date "
                f"({self.k_n_obs} obs)"
            )
        span = f"{_fmt_date(self.k_first_obs)} to {_fmt_date(self.k_last_obs)} ({self.k_n_obs} obs)"
        return f"{pct} of adjusted closes over the selected window, {span}"

    @property
    def irx_discount_yield(self) -> float | None:
        """The ^IRX discount yield d that r was converted from (None if r is not from ^IRX)."""
        if self.r_source not in ("live", "snapshot"):
            return None
        return continuous_to_discount_yield(self.r)

    def _rate_explanation(self) -> str:
        if self.r_source == "user override":
            return "User override, continuously compounded"
        if self.r_source == "default":
            return (
                "Default constant, continuously compounded (^IRX unavailable live and in snapshot)"
            )
        where = "live yfinance" if self.r_source == "live" else "offline snapshot"
        return (
            f"13-week T-bill discount yield d = {self.irx_discount_yield:.3%}, converted to "
            f"continuously compounded r = {self.r:.3%} via r = −ln(1 − d·91/360)·365/91; "
            f"^IRX close on or before {_fmt_date(self.end)} ({where})"
        )

    def to_display_rows(self) -> list[tuple[str, float, str]]:
        """Rows of (parameter, value, formula/explanation) for the UI table."""
        window = f"{_fmt_date(self.first_obs)} to {_fmt_date(self.last_obs)}"
        return [
            (
                "Spot S0",
                self.S0,
                f"Last adjusted close on or before the End Date ({_fmt_date(self.last_obs)})",
            ),
            ("Strike K", self.K, self._strike_explanation()),
            (
                "Volatility sigma",
                self.sigma,
                f"Sample std (ddof=1) of daily log returns x sqrt({TRADING_DAYS}) = "
                f"{self.sigma_daily:.6f} x {math.sqrt(TRADING_DAYS):.4f}, "
                f"over {window} ({self.n_obs - 1} returns)",
            ),
            ("Risk-free rate r", self.r, self._rate_explanation()),
            ("Maturity T (years)", self.T, "User input"),
            (
                "Daily log-return mean",
                self.mu_daily,
                f"Mean of ln(P_t / P_t-1) over {window} (reference only)",
            ),
            (
                "Daily log-return std",
                self.sigma_daily,
                f"Sample std (ddof=1) of ln(P_t / P_t-1) over {window}",
            ),
        ]


# --- builder -----------------------------------------------------------------


def _validate_scalar_inputs(T: float, strike_basis: str, r_override: float | None) -> None:
    if not isinstance(T, int | float) or not math.isfinite(T) or T <= 0 or T > MAX_MATURITY_YEARS:
        raise ValueError(
            f"Maturity T must be greater than 0 and at most {MAX_MATURITY_YEARS:g} years, got {T}."
        )
    if strike_basis not in STRIKE_BASES:
        raise ValueError(f"strike_basis must be 'window' or 'full', got {strike_basis!r}.")
    if r_override is not None:
        lo, hi = R_OVERRIDE_BOUNDS
        if not math.isfinite(r_override) or not lo <= r_override <= hi:
            raise ValueError(
                f"Risk-free rate override must be a decimal between {lo} and {hi} "
                f"(e.g. 0.045 for 4.5%), got {r_override}."
            )


def build_inputs(
    ticker: str,
    start: DateLike,
    end: DateLike,
    T: float = 1.0,
    strike_basis: str = "window",
    r_override: float | None = None,
    strike_quantile: float = DEFAULT_STRIKE_QUANTILE,
    *,
    price_loader: PriceLoader = load_prices,
    history_loader: HistoryLoader = load_full_history,
    rate_loader: RateLoader = get_risk_free_rate,
) -> PricingInputs:
    """Estimate all pricing inputs for ``ticker`` over ``[start, end]``.

    S0 and sigma always come from the selected window. K comes from the window
    (``strike_basis="window"``, default) or from the full available history up
    to and including the End Date (``strike_basis="full"``; never uses prices
    after the valuation date). r is ``r_override`` when given, otherwise the
    ^IRX rate on or before ``end``. The loaders are injectable for testing.
    """
    _validate_scalar_inputs(T, strike_basis, r_override)

    df, source = price_loader(ticker, start, end)
    prices = _as_series(df)
    n_obs = len(prices)
    if n_obs < MIN_OBSERVATIONS:
        raise ValueError(
            f"Only {n_obs} price rows between {start} and {end}; at least "
            f"{MIN_OBSERVATIONS} are needed. Please choose a longer date range."
        )

    S0 = estimate_spot(prices)
    rets = log_returns(prices)
    mu_daily = float(rets.mean())
    sigma_daily = float(rets.std(ddof=1))
    sigma = estimate_volatility(prices)
    if not math.isfinite(sigma) or sigma <= 0:
        raise ValueError(
            f"Estimated volatility is {sigma}; prices in the window may be constant. "
            "Please choose a different date range."
        )

    if strike_basis == "full":
        full_df, _ = history_loader(ticker)
        cutoff = pd.Timestamp(end).normalize() if end is not None else prices.index[-1]
        strike_prices = _as_series(full_df).sort_index().loc[:cutoff]
    else:
        strike_prices = prices
    K = estimate_strike(strike_prices, strike_quantile)

    if r_override is not None:
        r, r_source = float(r_override), "user override"
    else:
        r, r_source = rate_loader(end)
        r = float(r)

    first_obs, last_obs = prices.index[0].date(), prices.index[-1].date()
    return PricingInputs(
        ticker=str(ticker).strip().upper(),
        start=pd.Timestamp(start).date() if start is not None else first_obs,
        end=pd.Timestamp(end).date() if end is not None else last_obs,
        S0=S0,
        K=K,
        sigma=sigma,
        r=r,
        T=float(T),
        strike_basis=strike_basis,
        strike_quantile=float(strike_quantile),
        n_obs=n_obs,
        price_source=source.source,
        price_source_detail=_describe_source(source),
        r_source=r_source,
        mu_daily=mu_daily,
        sigma_daily=sigma_daily,
        first_obs=first_obs,
        last_obs=last_obs,
        k_first_obs=strike_prices.index[0].date(),
        k_last_obs=strike_prices.index[-1].date(),
        k_n_obs=len(strike_prices),
        price_snapshot_last_date=source.snapshot_last_date,
    )
