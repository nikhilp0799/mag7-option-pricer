"""Tab ③: Component III, Monte Carlo under a two-component normal mixture."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src import analytics, mixture, plots
from src.gbm import GBMResult
from src.mixture import MixtureResult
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
from ui.format import fmt_money, fmt_money4, fmt_num, fmt_pct, render_checks
from ui.sidebar import Settings


def render(
    inputs: PricingInputs,
    result: MixtureResult | None,
    gbm_result: GBMResult | None,
    window: pd.DataFrame,
    settings: Settings,
    dark: bool,
) -> None:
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
    cols[1].metric("Analytic E[S_T]", fmt_money4(expected))
    cols[2].metric(
        "S0·e^(rT)",
        fmt_money4(forward),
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
    cols[0].metric("Calm weight p₁", fmt_pct(rn.weights[0]))
    cols[1].metric(
        "Realised Calm fraction",
        fmt_pct(result.regime_fraction),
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
                    "GBM": [fmt_pct(v) for v in tails_g.values()],
                    "Mixture": [fmt_pct(v) for v in tails_m.values()],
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
    csv_download(
        f"Download all {result.n:,} simulated mixture paths (CSV)",
        lambda: compute.mixture_csv_for(settings),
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
        extra={"Implied vol": [fmt_pct(v) for v in ivs]},
    )
    checks = analytics.validation_checks(
        result.call,
        result.put,
        result.cf_call,
        result.cf_put,
        result.martingale,
        result.mc_parity_gap,
        benchmark_name="Closed-form",
    )
    if result.drift_method == "equal":
        # Next to the noisy MC martingale check: the model itself is exact.
        checks.append(
            analytics.analytic_forward_check(result.expected_ST, inputs.S0, inputs.r, inputs.T)
        )
    render_checks(checks, note=analytics.PARITY_NOTE)
    iv = result.implied_vol_call
    cols = st.columns(3)
    cols[0].metric("Black-Scholes implied vol (mixture)", fmt_pct(iv))
    cols[1].metric("GBM σ (historical)", fmt_pct(inputs.sigma))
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
