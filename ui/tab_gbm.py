"""Tab 2: Component II, the GBM Monte Carlo pricer, one section per assignment step."""

from __future__ import annotations

import streamlit as st

from src import analytics, gbm, plots
from src.gbm import GBMResult
from src.params import PricingInputs
from ui import compute
from ui.components import (
    FIRST_ROWS,
    chart,
    csv_download,
    first_paths_table,
    price_cards,
    results_table,
    step,
    zero_variance_info,
)
from ui.format import fmt_money, fmt_pct, render_checks
from ui.sidebar import Settings


def render(inputs: PricingInputs, result: GBMResult | None, settings: Settings, dark: bool) -> None:
    if result is None:
        st.info("GBM results are unavailable; see the error above.")
        return
    st.caption(
        "Component II: price the options by simulating terminal prices under risk-neutral "
        "Geometric Brownian Motion, using S0, K, σ, r and T from tab 1."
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
        fmt_pct(summ["prob_above_strike"]),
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
    csv_download(
        f"Download all {result.n:,} simulated paths (CSV)",
        lambda: compute.gbm_csv_for(settings),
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
            result.martingale,
            result.mc_parity_gap,
            benchmark_name="Black-Scholes",
        ),
        note=analytics.PARITY_NOTE,
    )
