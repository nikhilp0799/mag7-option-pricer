"""Streamlit UI for the Mag 7 Option Pricer.

The UI only gathers inputs, calls ``src`` modules and renders results; all
estimation and pricing logic lives in ``src/``. Expensive work is cached with
``st.cache_data`` on primitive arguments, so each widget change recomputes
only what depends on it:

* one full price history per ticker and one ^IRX history (1 h TTL), sliced
  locally, so changing dates never re-downloads;
* pricing inputs per (ticker, dates, T, strike basis, rate override);
* GBM and mixture runs additionally per (N, seed).
"""

from __future__ import annotations

import traceback
from datetime import date

import pandas as pd
import streamlit as st

from src import analytics, data, plots
from src.gbm import GBMResult, price_gbm
from src.mixture import MixtureResult, price_mixture
from src.params import PricingInputs, build_inputs, log_returns

DEFAULT_START = date(2023, 1, 1)
DEFAULT_END = date(2024, 12, 31)
MIN_DATE = date(1980, 1, 1)
N_CHOICES = [10_000, 50_000, 100_000, 250_000]
DEFAULT_N = 100_000
STRIKE_BASIS_OPTIONS = {
    "Selected window (default)": "window",
    "Full history up to End Date": "full",
}
CACHE_TTL = 3600
TAB_LABELS = [
    "① Data & Parameters",
    "② GBM Monte Carlo",
    "③ Mixture Monte Carlo",
    "④ Convergence & Comparison",
    "⑤ Methodology",
]

st.set_page_config(page_title="Mag 7 Option Pricer", page_icon="📈", layout="wide")


# --- cached data and computation ---------------------------------------------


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
) -> MixtureResult:
    inputs = compute_inputs(ticker, start, end, T, strike_basis, r_override)
    returns = compute_window(ticker, start, end)["LogReturn"].dropna()
    return price_mixture(inputs, returns=returns, n=n, seed=seed)


# --- small UI helpers --------------------------------------------------------


def is_dark_theme() -> bool:
    try:
        return st.context.theme.type == "dark"
    except Exception:  # theme info unavailable (e.g. bare or test runs)
        return False


def show_unexpected_error(message: str) -> None:
    st.error(f"{message} Try different inputs or reload the page.")
    with st.expander("Technical details", expanded=False):
        st.code(traceback.format_exc(), language="text")


def chart(fig) -> None:
    # width="stretch" is the non-deprecated form of use_container_width=True.
    st.plotly_chart(fig, width="stretch", theme="streamlit")


def fmt_money(x: float) -> str:
    return f"${x:,.2f}"


# --- sidebar: Component I inputs ---------------------------------------------


def sidebar_inputs() -> dict:
    sb = st.sidebar
    sb.title("Component I — Inputs")
    ticker = sb.selectbox(
        "Stock",
        list(data.MAG7),
        index=0,
        format_func=lambda t: f"{data.MAG7_SHORT.get(t, t)} ({t})",
        key="ticker",
    )
    today = date.today()
    start = sb.date_input(
        "Start Date", value=DEFAULT_START, min_value=MIN_DATE, max_value=today, key="start"
    )
    end = sb.date_input(
        "End Date", value=DEFAULT_END, min_value=MIN_DATE, max_value=today, key="end"
    )

    with sb.expander("Model settings"):
        T = st.number_input(
            "Maturity T (years)",
            min_value=0.05,
            max_value=10.0,
            value=1.0,
            step=0.25,
            format="%.2f",
            key="T",
        )
        basis_label = st.radio(
            "Strike basis", list(STRIKE_BASIS_OPTIONS), index=0, key="strike_basis"
        )
        st.caption(
            'The assignment sets K at the 60th percentile of the "entire price history". '
            "By default that is read as the whole selected window (Start to End Date). "
            "The alternative uses every close from the first available date up to the "
            "End Date. It never uses later prices, but split-adjusted prices from decades "
            "ago can make K far below S0."
        )
        st.caption("Risk-free rate: by default the 13-week T-bill (^IRX) on the End Date.")
        override = st.checkbox("Override rate", value=False, key="override_rate")
        r_override = None
        if override:
            r_pct = st.number_input(
                "Risk-free rate (%)",
                min_value=-5.0,
                max_value=25.0,
                value=4.0,
                step=0.25,
                format="%.2f",
                key="r_pct",
            )
            r_override = round(float(r_pct) / 100.0, 10)
        n = st.selectbox(
            "Simulations N",
            N_CHOICES,
            index=N_CHOICES.index(DEFAULT_N),
            format_func=lambda v: f"{v:,}",
            key="n",
        )
        st.caption("Assignment specifies 100,000.")
        seed = st.number_input(
            "Random seed", min_value=0, max_value=2**32 - 1, value=42, step=1, key="seed"
        )

    return {
        "ticker": ticker,
        "start": start,
        "end": end,
        "T": float(T),
        "strike_basis": STRIKE_BASIS_OPTIONS[basis_label],
        "r_override": r_override,
        "n": int(n),
        "seed": int(seed),
    }


# --- header ------------------------------------------------------------------


def render_header() -> None:
    st.title("Magnificent 7 Option Pricer")
    st.caption(
        "INFO7374 Trading System Engineering — Final Project · Monte Carlo pricing of "
        "European options under GBM and a two-component normal mixture"
    )


def render_sources(inputs: PricingInputs) -> None:
    why = (
        f"offline mode ({data.OFFLINE_ENV_VAR}=1)" if data.is_offline() else "live data unavailable"
    )
    col_p, col_r = st.columns(2)
    with col_p:
        if inputs.price_source == "live":
            st.caption("Prices: live (Yahoo Finance)")
        else:
            last = inputs.price_snapshot_last_date
            last_txt = last.isoformat() if last else "unknown"
            st.warning(f"Prices: bundled snapshot (last date {last_txt}) — {why}")
    with col_r:
        if inputs.r_source == "live":
            st.caption("Risk-free rate: live 13-week T-bill (^IRX, Yahoo Finance)")
        elif inputs.r_source == "user override":
            st.caption(f"Risk-free rate: user override ({inputs.r:.2%})")
        elif inputs.r_source == "snapshot":
            st.warning(f"Risk-free rate: bundled ^IRX snapshot — {why}")
        else:
            st.warning(f"Risk-free rate: default {inputs.r:.2%} — ^IRX unavailable")


# --- tab 1: data & parameters --------------------------------------------------


def render_moneyness_note(inputs: PricingInputs) -> None:
    m = inputs.moneyness
    if 0.8 <= m <= 1.2:
        st.caption(f"S0/K = {m:.2f}: the options are near the money.")
        return
    sample = (
        "the selected window"
        if inputs.strike_basis == "window"
        else "the history used for the strike"
    )
    pct = f"{inputs.strike_quantile * 100:g}th-percentile"
    if m > 1:
        st.info(
            f"S0/K = {m:.2f}. {inputs.ticker} trended up during {sample}, so most of its "
            f"closes were below the End Date close and the {pct} strike sits well below S0. "
            "The call is in the money and the put is out of the money."
        )
    else:
        st.info(
            f"S0/K = {m:.2f}. {inputs.ticker} trended down during {sample}, so most of its "
            f"closes were above the End Date close and the {pct} strike sits well above S0. "
            "The call is out of the money and the put is in the money."
        )
    if m > 5 or m < 0.2:
        worthless = "put" if m > 1 else "call"
        st.warning(
            f"S0/K = {m:.1f} is extreme. This is typical of the full-history strike basis, "
            "because split-adjusted prices from decades ago are tiny. One option will be "
            f"nearly worthless (here the {worthless})."
        )


PARAM_FORMATS = {
    "Spot S0": fmt_money,
    "Strike K": fmt_money,
    "Volatility sigma": lambda v: f"{v:.2%}",
    "Risk-free rate r": lambda v: f"{v:.3%}",
    "Maturity T (years)": lambda v: f"{v:g} yrs",
    "Daily log-return mean": lambda v: f"{v:.4%}",
    "Daily log-return std": lambda v: f"{v:.4%}",
}

STAT_FORMATS = {
    "Count": lambda v: f"{v:,.0f}",
    "Skewness": lambda v: f"{v:.3f}",
    "Excess kurtosis": lambda v: f"{v:.3f}",
}


def render_data_tab(inputs: PricingInputs, window: pd.DataFrame, dark: bool) -> None:
    cols = st.columns(6)
    q_label = f"{inputs.strike_quantile * 100:g}th pct"
    metrics = [
        ("Spot S0", fmt_money(inputs.S0)),
        (f"Strike K ({q_label})", fmt_money(inputs.K)),
        ("Volatility σ (annualised)", f"{inputs.sigma:.2%}"),
        ("Risk-free r", f"{inputs.r:.2%}"),
        ("Maturity T (yrs)", f"{inputs.T:.2f}"),
        ("Moneyness S0/K", f"{inputs.moneyness:.3f}"),
    ]
    for col, (label, value) in zip(cols, metrics, strict=True):
        col.metric(label, value)
    render_moneyness_note(inputs)

    prices = window["Close"]
    returns = window["LogReturn"].dropna()

    left, right = st.columns(2)
    with left:
        st.subheader("Adjusted close")
        chart(
            plots.price_history_fig(
                prices,
                inputs.S0,
                inputs.K,
                inputs.first_obs,
                inputs.last_obs,
                q=inputs.strike_quantile,
                dark=dark,
            )
        )
    with right:
        st.subheader("Distribution of closing prices")
        if inputs.strike_basis == "full":
            st.caption(
                "Histogram of the selected window. K is computed from the full history, "
                "so it may fall outside this range."
            )
        chart(plots.price_distribution_fig(prices, inputs.K, q=inputs.strike_quantile, dark=dark))

    left, right = st.columns([3, 2])
    with left:
        st.subheader("Daily log returns")
        chart(plots.returns_distribution_fig(returns, dark=dark))
    with right:
        st.subheader("Return statistics")
        summary = analytics.return_summary(returns)
        summary["Value"] = [
            STAT_FORMATS.get(name, lambda v: f"{v:.4%}")(value)
            for name, value in zip(summary["Statistic"], summary["Value"], strict=True)
        ]
        st.dataframe(summary, hide_index=True, width="stretch")
        st.caption(
            "Excess kurtosis > 0 means fatter tails than a normal distribution: large "
            "daily moves are more common than GBM assumes. This motivates Component III."
        )

    st.subheader("Pricing parameters")
    rows = [
        (name, PARAM_FORMATS.get(name, lambda v: f"{v:,.6g}")(value), how)
        for name, value, how in inputs.to_display_rows()
    ]
    table = pd.DataFrame(rows, columns=["Parameter", "Value", "How it is computed"])
    st.table(table.set_index("Parameter"))  # st.table wraps the long explanations

    csv = window.rename_axis("Date").to_csv(float_format="%.10g").encode("utf-8")
    st.download_button(
        "Download window prices and log returns (CSV)",
        data=csv,
        file_name=f"{inputs.ticker}_{inputs.first_obs}_{inputs.last_obs}_prices.csv",
        mime="text/csv",
    )


# --- tabs 2-5: placeholders until step 6/7 -----------------------------------


def render_gbm_tab(inputs: PricingInputs, result: GBMResult | None) -> None:
    st.info("Coming in step 6/7")


def render_mixture_tab(inputs: PricingInputs, result: MixtureResult | None) -> None:
    st.info("Coming in step 6/7")


def render_comparison_tab(
    inputs: PricingInputs, gbm_result: GBMResult | None, mix_result: MixtureResult | None
) -> None:
    st.info("Coming in step 6/7")


def render_methodology_tab() -> None:
    st.info("Coming in step 6/7")


# --- main --------------------------------------------------------------------


def main() -> None:
    params = sidebar_inputs()
    render_header()

    if params["start"] >= params["end"]:
        st.error("Start Date must be before End Date.")
        st.stop()

    key = (
        params["ticker"],
        params["start"],
        params["end"],
        params["T"],
        params["strike_basis"],
        params["r_override"],
    )
    try:
        with st.spinner("Loading prices and estimating parameters…"):
            inputs = compute_inputs(*key)
            window = compute_window(*key[:3])
    except ValueError as exc:
        st.error(str(exc))
        st.stop()
    except Exception:
        show_unexpected_error("Something went wrong while loading data or estimating parameters.")
        st.stop()

    render_sources(inputs)

    gbm_result: GBMResult | None = None
    mix_result: MixtureResult | None = None
    try:
        with st.spinner(f"Running {params['n']:,} Monte Carlo simulations…"):
            gbm_result = compute_gbm(*key, params["n"], params["seed"])
            mix_result = compute_mixture(*key, params["n"], params["seed"])
    except ValueError as exc:
        st.error(f"Pricing failed: {exc}")
    except Exception:
        show_unexpected_error("Something went wrong while running the simulations.")

    tabs = st.tabs(TAB_LABELS)
    with tabs[0]:
        render_data_tab(inputs, window, dark=is_dark_theme())
    with tabs[1]:
        render_gbm_tab(inputs, gbm_result)
    with tabs[2]:
        render_mixture_tab(inputs, mix_result)
    with tabs[3]:
        render_comparison_tab(inputs, gbm_result, mix_result)
    with tabs[4]:
        render_methodology_tab()


main()
