"""Tab ①: the window's prices and returns, and the pricing inputs derived from them."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src import analytics, plots
from src.params import PricingInputs
from ui.components import chart
from ui.format import fmt_money, fmt_num, fmt_pct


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
        if inputs.strike_basis == "full":
            why = (
                "This is typical of the full-history strike basis, because split-adjusted "
                "prices from decades ago are tiny"
            )
        else:
            why = (
                f"The window reaches back to {inputs.k_first_obs}, and split-adjusted prices "
                "that far back are tiny next to today's"
            )
        st.warning(
            f"S0/K = {m:.1f} is extreme. {why}. One option will be nearly worthless "
            f"(here the {worthless})."
        )


PARAM_FORMATS = {
    "Spot S0": fmt_money,
    "Strike K": fmt_money,
    "Volatility sigma": fmt_pct,
    "Risk-free rate r": lambda v: fmt_pct(v, 3),
    "Maturity T (years)": lambda v: f"{v:g} yrs",
    "Daily log-return mean": lambda v: fmt_pct(v, 4),
    "Daily log-return std": lambda v: fmt_pct(v, 4),
}

STAT_FORMATS = {
    "Count": lambda v: f"{v:,.0f}",
    "Skewness": lambda v: fmt_num(v, ".3f"),
    "Excess kurtosis": lambda v: fmt_num(v, ".3f"),
}


def render(inputs: PricingInputs, window: pd.DataFrame, dark: bool) -> None:
    cols = st.columns(6)
    q_label = f"{inputs.strike_quantile * 100:g}th pct"
    metrics = [
        ("Spot S0", fmt_money(inputs.S0)),
        (f"Strike K ({q_label})", fmt_money(inputs.K)),
        ("Volatility σ (annualised)", fmt_pct(inputs.sigma)),
        ("Risk-free r", fmt_pct(inputs.r)),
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
            STAT_FORMATS.get(name, lambda v: fmt_pct(v, 4))(value)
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
