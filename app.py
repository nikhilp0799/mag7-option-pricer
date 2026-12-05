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

from src import analytics, data, gbm, mixture, plots
from src.analytics import MCEstimate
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
DRIFT_OPTIONS = {label: method for method, label in mixture.DRIFT_METHODS.items()}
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
        drift_label = st.radio(
            "Mixture risk-neutral drift",
            list(DRIFT_OPTIONS),
            index=list(DRIFT_OPTIONS.values()).index(mixture.DEFAULT_DRIFT_METHOD),
            key="drift_method",
        )
        st.caption(
            "Per-regime: every regime grows at r, so the historical regime means are used only "
            "for fitting. Common shift: keeps the historical gap between regime drifts."
        )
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
        "drift_method": DRIFT_OPTIONS[drift_label],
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


# --- shared rendering for the simulation tabs ----------------------------------

FIRST_ROWS = 10
PATH_LABELS = {
    "path": "Path #",
    "regime": "Regime",
    "Z": "Z",
    "S_T": "S_T",
    "call_payoff": "Call payoff",
    "put_payoff": "Put payoff",
    "discounted_call": "Discounted call",
    "discounted_put": "Discounted put",
}


def step(number: int, title: str, caption: str) -> None:
    """Sub-section heading quoting the assignment step, plus a one-line caption."""
    st.subheader(f"Step {number} — {title}")
    st.caption(caption)


def fmt_ci(lo: float, hi: float) -> str:
    return f"[{fmt_money(lo)}, {fmt_money(hi)}]"


def fmt_num(x: float, spec: str) -> str:
    return "n/a" if pd.isna(x) else format(x, spec)


def first_paths_table(frame: pd.DataFrame) -> None:
    shown = frame.rename(columns=PATH_LABELS)
    formats = {c: "{:,.2f}" for c in shown.columns if c not in ("Path #", "Regime", "Z")}
    st.dataframe(
        shown.style.format({"Z": "{:.4f}", **formats}),
        hide_index=True,
        width="stretch",
    )


def paths_download(label: str, csv_fn, file_name: str, key: str) -> None:
    # A callable is only run when the button is clicked, so 100k rows are never
    # serialised on a normal rerun; the CSV itself is cached.
    st.download_button(
        label, data=csv_fn, file_name=file_name, mime="text/csv", on_click="ignore", key=key
    )


def price_cards(call: MCEstimate, put: MCEstimate, model: str) -> None:
    left, right = st.columns(2)
    for col, kind, est in ((left, "Call", call), (right, "Put", put)):
        col.metric(
            f"{kind} price ({model} Monte Carlo)",
            fmt_money(est.price),
            delta=f"{est.conf:.0%} CI {fmt_ci(est.ci_low, est.ci_high)}",
            delta_color="off",
            delta_arrow="off",
            help=f"Standard error ${est.std_error:,.4f} with N = {est.n:,} paths.",
            border=True,
        )


def results_table(rows: pd.DataFrame, bench: str, short: str, extra: dict | None = None) -> None:
    """Format ``analytics.benchmark_comparison`` output as the results table."""
    table = pd.DataFrame(
        {
            "Option": rows["option"],
            "MC price": rows["mc_price"].map(fmt_money),
            "Std error": rows["std_error"].map(lambda v: f"${v:,.4f}"),
            "95% CI": [fmt_ci(lo, hi) for lo, hi in zip(rows.ci_low, rows.ci_high, strict=True)],
            bench: rows["benchmark"].map(lambda v: f"${v:,.4f}"),
            f"MC − {short}": rows["error"].map(lambda v: f"{v:+,.4f}"),
            f"(MC − {short})/SE": rows["z_score"].map(lambda v: fmt_num(v, "+.2f")),
        }
    )
    for name, values in (extra or {}).items():
        table[name] = values
    st.dataframe(table, hide_index=True, width="stretch")


def render_checks(checks: list[analytics.Check]) -> None:
    st.markdown("**Validation checks**")
    st.markdown(
        "\n".join(f"- {'✅' if c.passed else '⚠️'} **{c.label}**: {c.detail}" for c in checks)
    )


def zero_variance_info(inputs: PricingInputs, call: MCEstimate, put: MCEstimate) -> None:
    """Explain a zero-width CI instead of letting [$0.00, $0.00] look like a bug."""
    for kind, est, other in (("put", put, "call"), ("call", call, "put")):
        if est.std_error != 0.0:
            continue
        side = "S_T ≥ K" if kind == "put" else "S_T ≤ K"
        st.info(
            f"Every simulated {kind} finishes out of the money ({side} on all {est.n:,} paths), "
            f"so every {kind} payoff is 0 and the {kind} price is {fmt_money(est.price)} with "
            f"zero standard error: its 95% CI collapses to zero width. This is not an error. "
            f"With S0/K = {inputs.moneyness:.2f} the {other} finishes in the money on every "
            "path, which is typical of the full-history strike basis."
        )


# --- tab 2: GBM Monte Carlo ------------------------------------------------------


def render_gbm_tab(inputs: PricingInputs, result: GBMResult | None, key: tuple, dark: bool):
    if result is None:
        st.info("GBM results are unavailable; see the error above.")
        return
    st.caption(
        "Component II: price the options by simulating terminal prices under risk-neutral "
        "Geometric Brownian Motion, using S0, K, σ, r and T from tab ①."
    )

    step(
        1,
        "Generate 100,000 random observations from a standard normal distribution",
        f"Z₁ … Z_N ~ N(0, 1) from NumPy's default_rng(seed); this run uses N = {result.n:,}. "
        "Bars are the binned sample density, the line is the exact N(0, 1) pdf.",
    )
    cols = st.columns(4)
    cols[0].metric("N (simulations)", f"{result.n:,}")
    cols[1].metric("Sample mean of Z", f"{result.z_mean:+.4f}", help="Should be close to 0.")
    cols[2].metric("Sample std of Z", f"{result.z_std:.4f}", help="Should be close to 1.")
    cols[3].metric("Seed", f"{result.seed}")
    chart(plots.standard_normal_fig(result.Z, dark=dark))

    step(
        2,
        "Simulate future stock prices using Geometric Brownian Motion",
        "Each Z becomes one terminal price under the risk-neutral drift r. The histogram "
        "shows the central 99.8% of paths; S_T is lognormal, so it is right-skewed.",
    )
    st.latex(
        r"S_T = S_0 \exp\!\Big(\big(r - \tfrac{\sigma^2}{2}\big)T + \sigma\sqrt{T}\,Z\Big)"
        rf"\qquad S_0 = {inputs.S0:,.2f},\ r = {inputs.r:.4f},\ "
        rf"\sigma = {inputs.sigma:.4f},\ T = {inputs.T:g}"
    )
    summ = analytics.terminal_summary(result.S_T, inputs.K)
    cols = st.columns(5)
    cols[0].metric("Mean S_T", fmt_money(summ["mean"]))
    cols[1].metric("Median S_T", fmt_money(summ["median"]))
    cols[2].metric("5th percentile", fmt_money(summ["p05"]))
    cols[3].metric("95th percentile", fmt_money(summ["p95"]))
    cols[4].metric(
        "P(S_T > K)",
        f"{summ['prob_above_strike']:.2%}",
        help="Risk-neutral probability that the call finishes in the money.",
    )
    chart(plots.terminal_price_fig(result.S_T, inputs.S0, inputs.K, dark=dark))

    step(
        3,
        "Calculate the call and put payoff for each simulated stock price",
        "Payoffs at maturity, path by path. Zero payoffs are left out of the bars and "
        "reported in each panel title.",
    )
    st.latex(
        r"\text{call}_i = \max(S_{T,i} - K,\ 0) \qquad \text{put}_i = \max(K - S_{T,i},\ 0)"
        rf"\qquad K = {inputs.K:,.2f}"
    )
    chart(plots.payoff_fig(result.call_payoff, result.put_payoff, dark=dark))
    st.markdown(f"**First {FIRST_ROWS} simulated paths**")
    first_paths_table(gbm.paths_frame(result, FIRST_ROWS))
    paths_download(
        f"Download all {result.n:,} simulated paths (CSV)",
        lambda: gbm_paths_csv(*key, result.n, result.seed),
        f"{inputs.ticker}_gbm_paths_seed{result.seed}.csv",
        key="gbm_paths_csv",
    )

    step(
        4,
        "Calculate the average payoff and discount it at the risk-free rate",
        "The Monte Carlo price is the discounted mean payoff; its standard error gives "
        "the 95% confidence interval. Black-Scholes is the exact benchmark.",
    )
    st.latex(
        r"C = e^{-rT}\,\frac{1}{N}\sum_{i=1}^{N}\text{call}_i \qquad "
        r"P = e^{-rT}\,\frac{1}{N}\sum_{i=1}^{N}\text{put}_i \qquad "
        r"\text{SE} = \frac{s}{\sqrt{N}},\ \ \text{CI}_{95\%} = \hat{V} \pm 1.96\,\text{SE}"
    )
    price_cards(result.call, result.put, "GBM")
    zero_variance_info(inputs, result.call, result.put)
    rows = analytics.benchmark_comparison(
        {"Call": (result.call, result.bs_call), "Put": (result.put, result.bs_put)}
    )
    results_table(rows, "Black-Scholes", "BS")
    render_checks(
        analytics.validation_checks(
            result.call,
            result.put,
            result.bs_call,
            result.bs_put,
            result.mc_parity_gap,
            result.discounted_mean_ST,
            inputs.S0,
            benchmark_name="Black-Scholes",
        )
    )


# --- tab 3: mixture Monte Carlo ----------------------------------------------------


def render_mixture_tab(
    inputs: PricingInputs,
    result: MixtureResult | None,
    gbm_result: GBMResult | None,
    window: pd.DataFrame,
    key: tuple,
    dark: bool,
):
    if result is None:
        st.info("Mixture results are unavailable; see the error above.")
        return
    fit, rn = result.fit, result.rn
    st.caption(
        "Component III: replace the single normal of GBM with a two-regime mixture fitted "
        "to the window's daily log returns, then price by Monte Carlo on the same Z draws."
    )

    step(
        1,
        "Fit a two-component normal mixture to historical daily log returns",
        "Expectation-maximisation (scikit-learn GaussianMixture, 10 restarts). Components "
        "are ordered by volatility: Calm, then Turbulent.",
    )
    comp = pd.DataFrame(
        {
            "Component": list(mixture.REGIME_NAMES),
            "Weight": [f"{w:.1%}" for w in fit.weights],
            "Daily mean": [f"{m:+.4%}" for m in fit.means_daily],
            "Daily std": [f"{s:.4%}" for s in fit.stds_daily],
            "Annualised vol": [f"{v:.2%}" for v in fit.annual_vols],
        }
    )
    st.dataframe(comp, hide_index=True, width="stretch")
    cols = st.columns(4)
    cols[0].metric("BIC (1 component)", f"{fit.bic_1:,.1f}")
    cols[1].metric("BIC (2 components)", f"{fit.bic_2:,.1f}")
    cols[2].metric("ΔBIC = BIC₁ − BIC₂", f"{fit.delta_bic:+,.1f}")
    cols[3].metric("EM converged", "✅ Yes" if fit.converged else "⚠️ No")
    st.caption(
        "Lower BIC is better. ΔBIC > 10 is strong evidence that the mixture fits the returns "
        "better than a single normal, after penalising its 3 extra parameters."
    )
    calm = f"Calm component × p₁ ({fit.weights[0]:.0%})"
    turb = f"Turbulent component × p₂ ({fit.weights[1]:.0%})"
    chart(
        plots.returns_distribution_fig(
            window["LogReturn"].dropna(),
            extra_densities={
                "Two-component mixture": fit.pdf,
                calm: lambda x: fit.component_pdfs(x)[0],
                turb: lambda x: fit.component_pdfs(x)[1],
            },
            styles={calm: {"dash": "dash"}, turb: {"dash": "dash"}},
            dark=dark,
        )
    )

    equal = rn.drift_method == "equal"
    step(
        2,
        "Use the mixture as the risk-neutral stock-price distribution",
        f"Each path keeps one regime for the whole horizon of D = 252·T = {rn.D:g} trading "
        f"days. Risk-neutral drift: {mixture.DRIFT_METHODS[rn.drift_method]}.",
    )
    st.latex(
        r"X = \ln\frac{S_T}{S_0} \sim \sum_{i=1}^{2} p_i\,"
        r"\mathcal{N}\!\big(\mu_i,\ v_i^2\big), \qquad v_i = s_i\sqrt{D},\quad D = 252\,T"
    )
    if equal:
        st.latex(
            r"\mu_i = rT - \tfrac{1}{2}v_i^2"
            r"\quad\Longrightarrow\quad "
            r"S_0\, e^{\mu_i + v_i^2/2} = S_0\, e^{rT}\ \text{for each } i"
            r"\quad\Longrightarrow\quad "
            r"E[S_T] = S_0 \sum_{i=1}^{2} p_i\, e^{\mu_i + v_i^2/2} = S_0\, e^{rT}"
        )
        st.markdown(
            "**Why this choice.** Risk-neutral pricing must not depend on how fast the stock "
            "happened to rise in the sample; GBM replaces the historical drift with r for the "
            "same reason. Here each regime is given its own risk-neutral drift, so every regime "
            "has forward S0·e^(rT) and the mixture is exactly risk-neutral. The historical "
            "regime means are used only to fit the mixture: what carries over to pricing are "
            "the regime **weights** and **volatilities**, a variance mixture with fatter tails "
            "than a single lognormal. The alternative common shift (sidebar) keeps the "
            "historical drift gap between regimes, which grows with T and can make the "
            "distribution two-humped for stocks with a strong trend in one regime."
        )
    else:
        st.latex(
            r"\mu_i = m_i D + c,\qquad "
            r"c = rT - \ln\sum_{i=1}^{2} p_i\, e^{\,m_i D + s_i^2 D/2}"
            r"\quad\Longrightarrow\quad "
            r"E[S_T] = S_0 \sum_{i=1}^{2} p_i\, e^{\mu_i + v_i^2/2} = S_0\, e^{rT}"
        )
        st.markdown(
            "**Why this choice.** Both regime means are moved by the same constant c, so the "
            "mixture as a whole is risk-neutral while the *historical* gap between the regime "
            f"drifts, (m₂ − m₁)·D = {rn.means[1] - rn.means[0]:+.3f} here, is kept. The "
            "regimes then have different forwards, and because that gap grows with T a "
            "large historical drift difference can dominate the price. The per-regime "
            "martingale (sidebar, recommended) removes this dependence on historical drift."
        )
    forwards = rn.forwards(inputs.S0)
    st.dataframe(
        pd.DataFrame(
            {
                "Component": list(mixture.REGIME_NAMES),
                "Weight": [f"{w:.1%}" for w in rn.weights],
                "RN log-mean μᵢ": [f"{m:+.5f}" for m in rn.means],
                "Log-std vᵢ": [f"{v:.5f}" for v in rn.stds],
                "Forward S0·e^(μᵢ+vᵢ²/2)": [fmt_money(f) for f in forwards],
            }
        ),
        hide_index=True,
        width="stretch",
    )
    expected = mixture.expected_terminal_price(inputs.S0, rn)
    forward = analytics.forward_price(inputs.S0, inputs.r, inputs.T)
    cols = st.columns(3)
    if equal:
        cols[0].metric(
            "Regime log-mean gap |μ₁ − μ₂|",
            f"{rn.mean_spread:.4f}",
            help="Under the per-regime martingale this is (v₂² − v₁²)/2: only the vols differ.",
        )
    else:
        cols[0].metric("Shift c", f"{rn.shift_c:+.5f}")
    cols[1].metric("Analytic E[S_T]", f"${expected:,.4f}")
    cols[2].metric(
        "S0·e^(rT)",
        f"${forward:,.4f}",
        delta=(
            f"difference {abs(expected - forward):.1e}: equal to machine precision"
            if abs(expected - forward) < 1e-9 * inputs.S0
            else f"difference {expected - forward:+,.6f}"
        ),
        delta_color="off",
        delta_arrow="off",
    )

    step(
        3,
        "Simulate the mixture distribution of terminal stock prices",
        "Two-stage draw per path: first a regime label (Calm with probability p₁, from an "
        "independent stream seeded with seed + 1), then a normal from that regime using the "
        "same Z as GBM.",
    )
    st.latex(
        r"\text{label}_j = \begin{cases}1 & U_j \le p_1\\ 2 & U_j > p_1\end{cases},\qquad "
        r"S_{T,j} = S_0\, e^{\mu_{\text{label}_j} + v_{\text{label}_j} Z_j}"
    )
    cols = st.columns(3)
    cols[0].metric("Calm weight p₁", f"{rn.weights[0]:.2%}")
    cols[1].metric(
        "Realised Calm fraction",
        f"{result.regime_fraction:.2%}",
        delta=f"{(result.regime_fraction - rn.weights[0]) * 100:+.2f} pts vs p₁",
        delta_color="off",
        delta_arrow="off",
    )
    cols[2].metric("Turbulent paths", f"{int(round((1 - result.regime_fraction) * result.n)):,}")
    if gbm_result is not None:
        chart(
            plots.terminal_comparison_fig(
                result.S_T, gbm_result.S_T, inputs.S0, inputs.K, dark=dark
            )
        )
        tails_g = analytics.tail_probabilities(gbm_result.S_T, inputs.S0)
        tails_m = analytics.tail_probabilities(result.S_T, inputs.S0)
        st.caption(
            "Same bins for both models. " + mixture.describe_tails(gbm_result, result, inputs.S0)
        )
        st.dataframe(
            pd.DataFrame(
                {
                    "Tail event": list(tails_g),
                    "GBM": [f"{v:.2%}" for v in tails_g.values()],
                    "Mixture": [f"{v:.2%}" for v in tails_m.values()],
                    "Mixture ÷ GBM": [
                        f"{m / g:.2f}×" if g > 0 else "n/a"
                        for g, m in zip(tails_g.values(), tails_m.values(), strict=True)
                    ],
                }
            ),
            hide_index=True,
            width="stretch",
        )
    else:
        chart(
            plots.terminal_price_fig(
                result.S_T, inputs.S0, inputs.K, dark=dark, name="Mixture S_T", role="mixture"
            )
        )

    step(
        4,
        "Calculate call and put payoffs for each simulated price",
        "Same payoff functions as GBM, applied to the mixture prices.",
    )
    st.latex(r"\text{call}_j = \max(S_{T,j} - K,\ 0) \qquad \text{put}_j = \max(K - S_{T,j},\ 0)")
    chart(plots.payoff_fig(result.call_payoff, result.put_payoff, dark=dark, role="mixture"))
    st.markdown(f"**First {FIRST_ROWS} simulated paths**")
    first_paths_table(mixture.paths_frame(result, FIRST_ROWS))
    paths_download(
        f"Download all {result.n:,} simulated mixture paths (CSV)",
        lambda: mixture_paths_csv(*key, result.n, result.seed, result.drift_method),
        f"{inputs.ticker}_mixture_paths_seed{result.seed}.csv",
        key="mixture_paths_csv",
    )

    step(
        5,
        "Estimate option prices and confidence intervals",
        "Discounted mean payoff with its 95% CI, checked against the exact "
        "lognormal-mixture closed form.",
    )
    st.latex(
        r"C = e^{-rT}\sum_{i=1}^{2} p_i\big[F_i N(d_{1,i}) - K N(d_{2,i})\big],\quad "
        r"F_i = S_0 e^{\mu_i + v_i^2/2},\ d_{1,i} = \frac{\ln(F_i/K) + v_i^2/2}{v_i},\ "
        r"d_{2,i} = d_{1,i} - v_i"
    )
    price_cards(result.call, result.put, "mixture")
    zero_variance_info(inputs, result.call, result.put)
    rows = analytics.benchmark_comparison(
        {"Call": (result.call, result.cf_call), "Put": (result.put, result.cf_put)}
    )
    ivs = [result.implied_vol_call, result.implied_vol_put]
    results_table(
        rows,
        "Closed form",
        "CF",
        extra={"Implied vol": [fmt_num(v, ".2%") for v in ivs]},
    )
    render_checks(
        analytics.validation_checks(
            result.call,
            result.put,
            result.cf_call,
            result.cf_put,
            result.mc_parity_gap,
            result.discounted_mean_ST,
            inputs.S0,
            benchmark_name="Closed-form",
        )
    )
    iv = result.implied_vol_call
    cols = st.columns(3)
    cols[0].metric("Black-Scholes implied vol (mixture)", fmt_num(iv, ".2%"))
    cols[1].metric("GBM σ (historical)", f"{inputs.sigma:.2%}")
    cols[2].metric(
        "Difference",
        fmt_num((iv - inputs.sigma) * 100, "+.2f") + " vol pts",
    )
    st.caption(
        "The implied vol is the single σ that makes Black-Scholes reproduce the mixture price "
        "at this strike; it differs from the historical σ because the mixture's fat tails "
        "change the option value without changing the overall variance much."
    )
    for warning in result.warnings:
        st.warning(warning)


# --- tab 4: convergence & comparison ---------------------------------------------


def convergence_table_view(payoffs, benchmark: float, n: int, title: str) -> None:
    sizes = sorted({*analytics.DEFAULT_TABLE_SIZES, n})
    t = analytics.convergence_table(payoffs, sizes=sizes, benchmark=benchmark)
    st.markdown(f"**{title}**")
    st.dataframe(
        pd.DataFrame(
            {
                "N": t["n"].map(lambda v: f"{v:,}"),
                "Estimate": t["estimate"].map(lambda v: f"${v:,.4f}"),
                "Std error": t["std_error"].map(lambda v: f"${v:,.4f}"),
                "95% CI": [fmt_ci(lo, hi) for lo, hi in zip(t.ci_low, t.ci_high, strict=True)],
                "CI width": t["ci_width"].map(lambda v: f"${v:,.4f}"),
                "|MC − benchmark|": t["abs_error_vs_benchmark"].map(lambda v: f"${v:,.4f}"),
            }
        ),
        hide_index=True,
        width="stretch",
    )


def render_comparison_tab(
    inputs: PricingInputs,
    gbm_result: GBMResult | None,
    mix_result: MixtureResult | None,
    smile: pd.DataFrame | None,
    dark: bool,
) -> None:
    if gbm_result is None or mix_result is None:
        st.info("Both simulations are needed for this tab; see the error above.")
        return
    g, m = gbm_result, mix_result
    series = [
        ("GBM call", g.discounted_call_payoffs, g.bs_call, "Black-Scholes", "normal", "solid"),
        ("GBM put", g.discounted_put_payoffs, g.bs_put, "Black-Scholes", "normal", "dash"),
        ("Mixture call", m.discounted_call_payoffs, m.cf_call, "Closed form", "mixture", "solid"),
        ("Mixture put", m.discounted_put_payoffs, m.cf_put, "Closed form", "mixture", "dash"),
    ]
    paths = {name: analytics.convergence_path(pay) for name, pay, *_ in series}

    st.subheader("Section A — Convergence")
    st.caption(
        "Running Monte Carlo estimate as more paths are averaged (first n draws), with its "
        "95% confidence band and the exact benchmark."
    )
    for row in (series[:2], series[2:]):
        cols = st.columns(2)
        for col, (name, _, bench, label, role, _) in zip(cols, row, strict=True):
            with col:
                st.markdown(f"**{name}**")
                chart(plots.convergence_fig(paths[name], bench, label, role=role, dark=dark))
    st.markdown("**Standard error vs number of simulations**")
    chart(
        plots.se_loglog_fig(
            [(name, paths[name], role, dash) for name, _, _, _, role, dash in series], dark=dark
        )
    )
    st.caption(
        "Monte Carlo error falls as 1/√N: on log-log axes every series runs parallel to the "
        "slope −½ reference, so 100× more paths buy one more correct decimal."
        + (
            " Series with zero-variance payoffs have SE = 0 and are omitted."
            if any(p["std_error"].iloc[-1] == 0 for p in paths.values())
            else ""
        )
    )
    left, right = st.columns(2)
    for col, pair in ((left, series[:2]), (right, series[2:])):
        with col:
            for name, pay, bench, label, *_ in pair:
                convergence_table_view(pay, bench, g.n, f"{name} (benchmark: {label})")

    st.subheader("Section B — GBM vs Mixture comparison")
    st.caption("Both models use the same S0, K, r, T and the same standard normal draws.")
    comp = mixture.model_comparison(g, m)
    st.dataframe(
        pd.DataFrame(
            {
                "Option": comp["option"],
                "GBM MC [95% CI]": [
                    f"{fmt_money(r.gbm_mc)} {fmt_ci(r.gbm_ci_low, r.gbm_ci_high)}"
                    for r in comp.itertuples()
                ],
                "Black-Scholes": comp["black_scholes"].map(fmt_money),
                "Mixture MC [95% CI]": [
                    f"{fmt_money(r.mix_mc)} {fmt_ci(r.mix_ci_low, r.mix_ci_high)}"
                    for r in comp.itertuples()
                ],
                "Mixture closed form": comp["mix_closed_form"].map(fmt_money),
                "Mixture − GBM": [
                    f"{r.diff:+,.2f} ({fmt_num(r.diff_pct, '+.1%')})" for r in comp.itertuples()
                ],
            }
        ),
        hide_index=True,
        width="stretch",
    )
    chart(plots.price_comparison_fig(comp, dark=dark))
    st.caption("Solid bars are Monte Carlo (with 95% CI error bars); hatched bars are exact.")

    st.markdown("**Implied-volatility smile**")
    if smile is not None:
        k_over_s = inputs.K / inputs.S0
        chart(plots.smile_fig(smile, inputs.sigma, k_over_s, m.implied_vol_call, dark=dark))
        lo, hi = smile["moneyness"].min(), smile["moneyness"].max()
        outside = (
            f" The actual K/S0 = {k_over_s:.2f} lies outside the plotted range."
            if not lo <= k_over_s <= hi
            else ""
        )
        st.caption(
            "Each mixture closed-form price is inverted to the Black-Scholes σ that matches it. "
            "GBM implies a flat vol; the mixture produces a smile/skew, which is what real "
            "option markets show." + outside
        )

    st.markdown("**Key takeaways**")
    st.markdown("\n".join(f"- {t}" for t in mixture.key_takeaways(inputs, g, m)))


def render_methodology_tab() -> None:
    st.info("Coming in step 7")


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
    smile: pd.DataFrame | None = None
    sim = (params["n"], params["seed"])
    try:
        with st.spinner(f"Running {params['n']:,} Monte Carlo simulations…"):
            gbm_result = compute_gbm(*key, *sim)
            mix_result = compute_mixture(*key, *sim, params["drift_method"])
            smile = compute_smile(*key, *sim, params["drift_method"])
    except ValueError as exc:
        st.error(f"Pricing failed: {exc}")
    except Exception:
        show_unexpected_error("Something went wrong while running the simulations.")

    dark = is_dark_theme()
    tabs = st.tabs(TAB_LABELS)
    with tabs[0]:
        render_data_tab(inputs, window, dark=dark)
    for tab, render in (
        (tabs[1], lambda: render_gbm_tab(inputs, gbm_result, key, dark)),
        (tabs[2], lambda: render_mixture_tab(inputs, mix_result, gbm_result, window, key, dark)),
        (tabs[3], lambda: render_comparison_tab(inputs, gbm_result, mix_result, smile, dark)),
    ):
        with tab:
            try:
                render()
            except Exception:
                show_unexpected_error("Something went wrong while drawing this tab.")
    with tabs[4]:
        render_methodology_tab()


main()
