"""Cached data loading and pricing, the only place the UI calls ``st.cache_data``.

Every wrapper takes primitive arguments so each widget change recomputes only
what depends on it:

* one full price history per ticker and one ^IRX history (1 h TTL), sliced
  locally, so changing dates never re-downloads;
* pricing inputs per (ticker, dates, T, strike basis, rate override);
* GBM and mixture runs additionally per (N, seed), and the mixture per drift method.
"""

from __future__ import annotations

from datetime import date

import pandas as pd
import streamlit as st

from src import data, gbm, mixture
from src.gbm import GBMResult, price_gbm
from src.mixture import MixtureResult, price_mixture
from src.params import PricingInputs, build_inputs, log_returns
from ui.sidebar import Settings

CACHE_TTL = 3600


@st.cache_data(ttl=CACHE_TTL, show_spinner=False)
def cached_full_history(ticker: str):
    return data.load_full_history(ticker)


@st.cache_data(ttl=CACHE_TTL, show_spinner=False)
def cached_rf_history():
    return data.load_risk_free_history()


def window_loader(ticker: str, start=None, end=None):
    """Same contract as ``data.load_prices``, served from the cached full history."""
    full, source = cached_full_history(ticker)
    return data.slice_window(full, ticker, start, end), source


def rate_loader(as_of_date=None):
    """Same contract as ``data.get_risk_free_rate``, served from the cached ^IRX history."""
    history, label = cached_rf_history()
    return data.rate_on_or_before(history, label, as_of_date)


@st.cache_data(ttl=CACHE_TTL, show_spinner=False)
def compute_inputs(
    ticker: str, start: date, end: date, T: float, strike_basis: str, r_override: float | None
) -> PricingInputs:
    return build_inputs(
        ticker,
        start,
        end,
        T=T,
        strike_basis=strike_basis,
        r_override=r_override,
        price_loader=window_loader,
        history_loader=cached_full_history,
        rate_loader=rate_loader,
    )


@st.cache_data(ttl=CACHE_TTL, show_spinner=False)
def compute_window(ticker: str, start: date, end: date) -> pd.DataFrame:
    """Window prices with a LogReturn column (NaN on the first day)."""
    df, _ = window_loader(ticker, start, end)
    out = df[["Close"]].copy()
    out["LogReturn"] = log_returns(df)
    return out


@st.cache_data(ttl=CACHE_TTL, show_spinner=False)
def compute_gbm(
    ticker: str,
    start: date,
    end: date,
    T: float,
    strike_basis: str,
    r_override: float | None,
    n: int,
    seed: int,
) -> GBMResult:
    inputs = compute_inputs(ticker, start, end, T, strike_basis, r_override)
    return price_gbm(inputs, n=n, seed=seed)


@st.cache_data(ttl=CACHE_TTL, show_spinner=False)
def compute_mixture(
    ticker: str,
    start: date,
    end: date,
    T: float,
    strike_basis: str,
    r_override: float | None,
    n: int,
    seed: int,
    drift_method: str = mixture.DEFAULT_DRIFT_METHOD,
) -> MixtureResult:
    inputs = compute_inputs(ticker, start, end, T, strike_basis, r_override)
    returns = compute_window(ticker, start, end)["LogReturn"].dropna()
    return price_mixture(inputs, returns=returns, n=n, seed=seed, drift_method=drift_method)


@st.cache_data(ttl=CACHE_TTL, show_spinner=False)
def compute_smile(
    ticker: str,
    start: date,
    end: date,
    T: float,
    strike_basis: str,
    r_override: float | None,
    n: int,
    seed: int,
    drift_method: str = mixture.DEFAULT_DRIFT_METHOD,
) -> pd.DataFrame:
    inputs = compute_inputs(ticker, start, end, T, strike_basis, r_override)
    rn = compute_mixture(ticker, start, end, T, strike_basis, r_override, n, seed, drift_method).rn
    return mixture.implied_vol_smile(inputs.S0, inputs.r, inputs.T, rn)


@st.cache_data(ttl=CACHE_TTL, show_spinner=False)
def gbm_paths_csv(*args) -> bytes:
    """All simulated GBM paths as CSV; args are compute_gbm's arguments."""
    return gbm.paths_frame(compute_gbm(*args)).to_csv(index=False, float_format="%.6f").encode()


@st.cache_data(ttl=CACHE_TTL, show_spinner=False)
def mixture_paths_csv(*args) -> bytes:
    """All simulated mixture paths as CSV; args are compute_mixture's arguments."""
    frame = mixture.paths_frame(compute_mixture(*args))
    return frame.to_csv(index=False, float_format="%.6f").encode()


@st.cache_data(ttl=CACHE_TTL, show_spinner=False)
def results_summary_csv(*args) -> bytes:
    """One row per model x option (prices, SEs, CIs, benchmarks, IVs, key inputs) as CSV;
    args are compute_mixture's arguments."""
    inputs = compute_inputs(*args[:6])
    frame = mixture.results_summary(inputs, compute_gbm(*args[:8]), compute_mixture(*args))
    return frame.to_csv(index=False, float_format="%.10g").encode()


# --- Settings-level helpers used by app.py and the tabs ---------------------------


def load_inputs(settings: Settings) -> tuple[PricingInputs, pd.DataFrame]:
    return compute_inputs(*settings.input_key), compute_window(*settings.input_key[:3])


def gbm_for(settings: Settings) -> GBMResult:
    return compute_gbm(*settings.input_key, *settings.sim)


def mixture_for(settings: Settings) -> MixtureResult:
    return compute_mixture(*settings.input_key, *settings.sim, settings.drift_method)


def smile_for(settings: Settings) -> pd.DataFrame:
    return compute_smile(*settings.input_key, *settings.sim, settings.drift_method)


def gbm_csv_for(settings: Settings) -> bytes:
    return gbm_paths_csv(*settings.input_key, *settings.sim)


def mixture_csv_for(settings: Settings) -> bytes:
    return mixture_paths_csv(*settings.input_key, *settings.sim, settings.drift_method)


def summary_csv_for(settings: Settings) -> bytes:
    return results_summary_csv(*settings.input_key, *settings.sim, settings.drift_method)
