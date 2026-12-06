"""Tab ④: Monte Carlo convergence and the GBM-vs-mixture comparison."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src import analytics, mixture, plots
from src.gbm import GBMResult
from src.mixture import MixtureResult
from src.params import PricingInputs
from ui import compute
from ui.components import chart, csv_download
from ui.format import fmt_ci, fmt_money, fmt_money4, fmt_num
from ui.sidebar import Settings


def convergence_table_view(payoffs, benchmark: float, n: int, title: str) -> None:
    sizes = sorted({*analytics.DEFAULT_TABLE_SIZES, n})
    t = analytics.convergence_table(payoffs, sizes=sizes, benchmark=benchmark)
    st.markdown(f"**{title}**")
    st.dataframe(
        pd.DataFrame(
            {
                "N": t["n"].map(lambda v: f"{v:,}"),
                "Estimate": t["estimate"].map(fmt_money4),
                "Std error": t["std_error"].map(fmt_money4),
                "95% CI": [fmt_ci(lo, hi) for lo, hi in zip(t.ci_low, t.ci_high, strict=True)],
                "CI width": t["ci_width"].map(fmt_money4),
                "|MC − benchmark|": t["abs_error_vs_benchmark"].map(fmt_money4),
            }
        ),
        hide_index=True,
        width="stretch",
    )


def render(
    inputs: PricingInputs,
    gbm_result: GBMResult | None,
    mix_result: MixtureResult | None,
    smile: pd.DataFrame | None,
    settings: Settings,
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

    csv_download(
        "Download results summary (CSV)",
        lambda: compute.summary_csv_for(settings),
        f"{inputs.ticker}_{inputs.first_obs}_{inputs.last_obs}_results_summary.csv",
        key="results_summary_csv",
    )
    st.caption(
        "One row per model × option: MC price, standard error, 95% CI, benchmark, implied vol "
        "and the key inputs (S0, K, σ, r, T, strike basis, drift method, N, seed)."
    )
