"""Tab 5: Methodology, written for a grader.

Constants are read from ``src`` and sweep numbers from ``docs/sweep_results.csv``
at run time, so the text cannot drift away from the code or the evidence.
"""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd
import streamlit as st

from src import analytics, data, mixture, params, robustness
from ui.format import fmt_pct

TESTS_DIR = Path(__file__).resolve().parent.parent / "tests"

# (component, bullet quoted from the assignment, where it is done in the app).
# README.md quotes the same bullets; tests/test_methodology.py keeps them in step.
REQUIREMENTS: tuple[tuple[str, str, str], ...] = (
    (
        "I",
        "Ask user to choose one stock from the Magnificent 7.",
        "Sidebar · Stock selector",
    ),
    (
        "I",
        "Allow user to specify Start Date and End Date.",
        "Sidebar · Start Date / End Date",
    ),
    (
        "II",
        "Define input parameters using historical data: Set stock price, strike price "
        "(60th quantile of the entire price history), volatility, interest rate and maturity.",
        "1. Data & Parameters · metric cards and Pricing parameters table",
    ),
    (
        "II",
        "Generate random numbers: Generate 100,000 random observations from a standard "
        "normal distribution.",
        "2. GBM Monte Carlo · Step 1",
    ),
    (
        "II",
        "Simulate future stock prices: Apply the Geometric Brownian Motion formula to "
        "generate possible stock prices at maturity.",
        "2. GBM Monte Carlo · Step 2",
    ),
    (
        "II",
        "Calculate option payoffs: Calculate the call and put payoff for each simulated "
        "stock price.",
        "2. GBM Monte Carlo · Step 3",
    ),
    (
        "II",
        "Discount expected payoffs: Calculate the average payoff and discount it at the "
        "risk-free interest rate.",
        "2. GBM Monte Carlo · Step 4",
    ),
    (
        "III",
        "Use the Monte-Carlo experiment to generates stock prices from a two-component "
        "normal mixture. Then use mixture model as the underlying risk-neutral stock-price "
        "distribution for Monte Carlo option pricing.",
        "3. Mixture Monte Carlo · Steps 1–2",
    ),
    (
        "III",
        "Simulate the mixture distribution of terminal stock prices.",
        "3. Mixture Monte Carlo · Step 3",
    ),
    (
        "III",
        "Calculate call and put payoffs for each simulated price.",
        "3. Mixture Monte Carlo · Step 4",
    ),
    (
        "III",
        "Estimate option prices, confidence intervals, and convergence.",
        "3. Mixture Monte Carlo · Step 5 (prices, CIs); 4. Convergence & Comparison · "
        "Section A (convergence)",
    ),
)

REFERENCES = (
    "Black, F. and Scholes, M. (1973). The Pricing of Options and Corporate Liabilities. "
    "*Journal of Political Economy*, 81(3).",
    "Glasserman, P. (2003). *Monte Carlo Methods in Financial Engineering*. Springer.",
    "Hull, J. C. *Options, Futures, and Other Derivatives*. Pearson.",
    "Dempster, A. P., Laird, N. M. and Rubin, D. B. (1977). Maximum Likelihood from "
    "Incomplete Data via the EM Algorithm. *Journal of the Royal Statistical Society, "
    "Series B*, 39(1).",
    "Ritchey, R. J. (1990). Call Option Valuation for Discrete Normal Mixtures. "
    "*Journal of Financial Research*, 13(4).",
    "Melick, W. R. and Thomas, C. P. (1997). Recovering an Asset's Implied PDF from Option "
    "Prices: An Application to Crude Oil during the Gulf Crisis. *Journal of Financial "
    "and Quantitative Analysis*, 32(1).",
)

TEST_AREAS = {
    "test_data.py": "data layer: live/snapshot fallback, offline mode, ^IRX lookup and "
    "discount-yield conversion",
    "test_build_snapshot.py": "snapshot builder keeps completed daily closes only",
    "test_params.py": "S0, 60th-percentile K (both bases, no look-ahead), σ, r, T",
    "test_gbm.py": "GBM steps, Black-Scholes agreement, parity and martingale z",
    "test_mixture.py": "EM fit, both drift methods, closed form, implied vol, smile",
    "test_analytics.py": "MC estimator, CIs, convergence, implied vol, martingale z-test, checks",
    "test_plots.py": "every figure builds in light and dark themes",
    "test_app.py": "headless UI runs (AppTest): tabs, inputs, errors, downloads, fallback",
    "test_format.py": "shared money / percent / CI formatters and the check renderer",
    "test_methodology.py": "this tab, the requirements checklist and the README",
    "test_robustness.py": "sweep summaries quoted on this page",
    "test_sweep.py": "robustness sweep (window basis by default; full basis is slow)",
}


def _sci(x: float) -> str:
    """1e-08 -> 1e-8."""
    mantissa, exp = f"{x:.0e}".split("e")
    return f"{mantissa}e{int(exp)}"


def count_tests(tests_dir: Path = TESTS_DIR) -> dict[str, int]:
    """Number of test functions per ``tests/test_*.py`` file (parametrised cases count once)."""
    pattern = re.compile(r"^\s*def test_", re.MULTILINE)
    return {
        p.name: len(pattern.findall(p.read_text(encoding="utf-8")))
        for p in sorted(tests_dir.glob("test_*.py"))
    }


def requirements_markdown() -> str:
    """The checklist as a Markdown table; README.md embeds the same table."""
    lines = [
        "| Component | Requirement (quoted from the assignment) | Where in the app | Status |",
        "|---|---|---|:-:|",
    ]
    lines += [f"| {c} | {text} | {where} | Done |" for c, text, where in REQUIREMENTS]
    return "\n".join(lines)


# --- sections -----------------------------------------------------------------------


def _overview() -> None:
    st.subheader("1. Overview")
    st.markdown(
        "The app prices a European call and put on one Magnificent 7 stock by Monte Carlo, "
        "using inputs estimated from the price history the user selects. Component II "
        "simulates terminal prices under risk-neutral Geometric Brownian Motion and checks "
        "the result against Black-Scholes. Component III fits a two-component normal "
        "mixture to the daily log returns, turns it into a risk-neutral terminal "
        "distribution and prices under it, checked against an exact closed form. Every "
        "price comes with a standard error, a 95% confidence interval and a convergence "
        "study, and the two models are compared on the same random numbers."
    )


def _data() -> None:
    st.subheader("2. Data")
    st.markdown(
        f"""
- **Prices.** Daily adjusted closes from Yahoo Finance via `yfinance`
  (`auto_adjust=True`, so splits and dividends are folded into the history). The full
  history of the ticker is downloaded once, cached for an hour, and sliced to the
  selected window locally, so changing dates never re-downloads.
- **Snapshot fallback.** If the download fails or returns nothing, the app uses the CSV
  snapshots bundled in `data/snapshots/` and says so in a warning under the title,
  with the snapshot's last date.
- **Offline mode.** Setting `{data.OFFLINE_ENV_VAR}=1` skips the network entirely and
  uses the snapshots for prices and the rate (used for the tests, screenshots and demos).
- **Risk-free rate.** The 13-week US T-bill (`{data.RISK_FREE_SYMBOL}`) on or before the
  End Date. If the live series is unavailable the bundled `{data.RISK_FREE_SYMBOL}` snapshot
  is used, and if that has no value either the rate falls back to
  {data.DEFAULT_RISK_FREE_RATE:.0%} (continuously compounded). The sidebar also lets the user
  override it; the override is used as entered, as a continuously compounded rate.
- **Rate conversion.** `{data.RISK_FREE_SYMBOL}` is quoted as a bank discount yield d, in
  percent: a {data.TBILL_DAYS}-day bill costs 1 − d·{data.TBILL_DAYS}/360 per dollar of face
  value. The data layer converts it to the continuously compounded rate the pricing formulas
  need, so everything downstream receives r:
"""
    )
    st.latex(
        rf"r = -\ln\!\Big(1 - d\,\frac{{{data.TBILL_DAYS}}}{{360}}\Big)\cdot"
        rf"\frac{{365}}{{{data.TBILL_DAYS}}}"
    )
    example_r = data.discount_yield_to_continuous(0.0421)
    st.markdown(
        f"For example d = 4.21% gives r = {example_r:.3%}, "
        f"{(example_r - 0.0421) * 1e4:.0f} basis points higher. Tab 1 shows both d and r."
    )


def _inputs() -> None:
    q = params.DEFAULT_STRIKE_QUANTILE
    st.subheader("3. Input parameters")
    st.markdown("**S0, the spot price.** The last adjusted close in the selected window.")
    st.markdown(
        f"**K, the strike.** The {q * 100:g}th percentile of adjusted close *levels*, with "
        "linear interpolation:"
    )
    st.latex(rf"K = Q_{{{q:g}}}\big(\{{S_t : t \in \text{{sample}}\}}\big)")
    st.markdown(
        "- **Selected window (default).** The sample is every close from the Start Date to "
        "the End Date.\n"
        "- **Full history up to End Date (option).** The sample is every close from the "
        "first available date to the End Date.\n\n"
        'The assignment asks for the 60th quantile of "the entire price history", and it '
        "also asks the user to choose the Start and End Dates. The window default reads the "
        "price history as the one the user selected. The full-history reading would put "
        "decades of split-adjusted prices into K (Apple's earliest adjusted closes are about "
        "$0.10), so K would sit far below S0 and one option would be nearly worthless "
        "regardless of the dates chosen. Both bases use only prices on or before the End "
        "Date, so neither looks ahead."
    )
    st.markdown(
        "**σ, the volatility.** The sample standard deviation (ddof = 1) of daily log "
        f"returns in the window, annualised with √{params.TRADING_DAYS}:"
    )
    st.latex(
        r"r_t = \ln\frac{S_t}{S_{t-1}},\qquad "
        r"\sigma = \sqrt{252}\,\sqrt{\frac{1}{n-1}\sum_{t=1}^{n}\big(r_t - \bar r\big)^2}"
    )
    st.markdown(
        f"**r, the risk-free rate.** The `{data.RISK_FREE_SYMBOL}` discount yield on or before "
        "the End Date, converted to a continuously compounded rate (section 2).\n\n"
        f"**T, the maturity.** A user input in years (default 1, at most "
        f"{params.MAX_MATURITY_YEARS:g}). The mixture uses the matching trading-day "
        f"horizon D = {params.TRADING_DAYS}·T."
    )


def _gbm() -> None:
    st.subheader("4. Component II: Geometric Brownian Motion")
    st.markdown("**Step 1. Random numbers.** N = 100,000 independent draws (seeded):")
    st.latex(r"Z_1, \dots, Z_N \overset{\text{iid}}{\sim} \mathcal{N}(0, 1)")
    st.markdown("**Step 2. Terminal prices.** Under the risk-neutral measure the drift is r, so:")
    st.latex(
        r"S_{T,i} = S_0 \exp\!\Big(\big(r - \tfrac{1}{2}\sigma^2\big)T"
        r" + \sigma\sqrt{T}\,Z_i\Big)"
    )
    st.markdown("**Step 3. Payoffs.**")
    st.latex(r"\text{call}_i = \max(S_{T,i} - K,\ 0),\qquad \text{put}_i = \max(K - S_{T,i},\ 0)")
    st.markdown("**Step 4. Discounted average, with its standard error and 95% CI.**")
    st.latex(
        r"\hat V = e^{-rT}\,\frac{1}{N}\sum_{i=1}^{N}\text{payoff}_i,\qquad "
        r"\text{SE} = \frac{s}{\sqrt N},\qquad \text{CI}_{95\%} = \hat V \pm 1.96\,\text{SE}"
    )
    st.markdown(
        "Here s is the sample standard deviation of the discounted payoffs. By the central "
        "limit theorem the error shrinks like 1/√N."
    )
    st.markdown("**Benchmark: Black-Scholes.**")
    st.latex(
        r"C = S_0 N(d_1) - K e^{-rT} N(d_2),\quad P = K e^{-rT} N(-d_2) - S_0 N(-d_1),\quad "
        r"d_{1,2} = \frac{\ln(S_0/K) + (r \pm \sigma^2/2)T}{\sigma\sqrt T}"
    )
    st.markdown(
        "Under GBM the terminal price is exactly lognormal, and Black-Scholes is the exact "
        "discounted expectation that the Monte Carlo estimates. So the Black-Scholes value "
        "should fall inside the Monte Carlo 95% CI in about 95% of runs, and the gap "
        "should shrink like 1/√N. Agreement checks every part of the engine at once: the "
        "random numbers, the risk-neutral drift, the payoffs and the discounting. A bug in "
        "any of them shows up as a gap many standard errors wide."
    )


def _mixture() -> None:
    st.subheader("5. Component III: two-component normal mixture")

    st.markdown("**Why a mixture.**")
    st.markdown(
        "Daily stock returns usually have fatter tails than a normal distribution: large "
        "moves are more common than GBM allows. Tab 1 reports the window's excess kurtosis, "
        "which is positive when the tails are fatter than normal. A mixture of a calm and a "
        "turbulent normal reproduces this. The fit is judged by BIC, which penalises the "
        "mixture's three extra parameters, and tab 3 reports ΔBIC = BIC₁ − BIC₂. A ΔBIC "
        "above 10 is strong evidence for two components."
    )
    st.latex(
        r"r_t \sim p_1\,\mathcal{N}(m_1, s_1^2) + p_2\,\mathcal{N}(m_2, s_2^2),"
        r"\qquad p_1 + p_2 = 1"
    )

    st.markdown("**The EM fit.**")
    st.markdown(
        "Expectation-maximisation (Dempster, Laird & Rubin, 1977) through scikit-learn's "
        "`GaussianMixture`:\n"
        "- Returns are standardised before fitting and the parameters are mapped back "
        "afterwards. This keeps scikit-learn's fixed variance regulariser negligible.\n"
        f"- The tolerance is {_sci(mixture.EM_TOL)} (scikit-learn's default of 1e-3 stops "
        f"early when the components overlap), with at most {mixture.EM_MAX_ITER:,} "
        "iterations.\n"
        f"- {mixture.N_INIT} random restarts are made, and the best likelihood is kept.\n"
        "- The components are ordered by standard deviation: component 1 is "
        f"*{mixture.REGIME_NAMES[0]}* and component 2 is *{mixture.REGIME_NAMES[1]}*.\n"
        "- A one-component fit is also made, for the BIC comparison."
    )

    st.markdown("**Horizon assumption: one regime per path.**")
    st.latex(
        r"X = \ln\frac{S_T}{S_0} \sim \sum_{i=1}^{2} p_i\,\mathcal{N}\big(\mu_i,\ v_i^2\big),"
        r"\qquad v_i = s_i\sqrt{D},\quad D = 252\,T"
    )
    st.markdown(
        "Each simulated path stays in one regime for the whole horizon, which keeps the "
        "mixture's fat tails at the option's maturity. If the regime were redrawn every "
        "day, the sum of 252 daily returns would be close to normal by the central limit "
        "theorem, and the mixture would price almost exactly like GBM. This is a modelling "
        "choice: it assumes regimes persist over the life of the option (section 7)."
    )

    st.markdown("**Risk-neutral drift.** Both methods make E[S_T] = S0·e^(rT) exactly.")
    st.markdown("*Per-regime martingale (default):*")
    st.latex(
        r"\mu_i = rT - \tfrac{1}{2}v_i^2 \;\Longrightarrow\; "
        r"S_0\,e^{\mu_i + v_i^2/2} = S_0\,e^{rT}\ \text{ for each regime}"
    )
    st.markdown("*Common shift (option):*")
    st.latex(r"\mu_i = m_i D + c,\qquad c = rT - \ln\sum_{i=1}^{2} p_i\,e^{\,m_i D + s_i^2 D/2}")
    _drift_evidence()

    st.markdown("**Two-stage simulation with common random numbers.**")
    st.latex(
        r"U_j \sim \mathcal{U}(0,1),\quad "
        r"L_j = \begin{cases}1 & U_j \le p_1\\ 2 & U_j > p_1\end{cases},\quad "
        r"S_{T,j} = S_0\,e^{\mu_{L_j} + v_{L_j} Z_j}"
    )
    st.markdown(
        "The Z are the same draws GBM uses, and the regime labels come from an independent "
        "stream seeded with seed + 1. Because the random numbers are shared, the "
        "differences between GBM and mixture prices in tab 4 come from the models, not "
        "from simulation noise (Glasserman, 2003)."
    )

    st.markdown("**Closed-form benchmark: a mixture of lognormals** (Ritchey, 1990).")
    st.latex(
        r"C = e^{-rT}\sum_{i=1}^{2} p_i\big[F_i N(d_{1,i}) - K N(d_{2,i})\big],\quad "
        r"F_i = S_0 e^{\mu_i + v_i^2/2},\ d_{1,i} = \frac{\ln(F_i/K) + v_i^2/2}{v_i},\ "
        r"d_{2,i} = d_{1,i} - v_i"
    )
    st.markdown(
        "The put follows from put-call parity. The mixture Monte Carlo is checked against "
        "this closed form exactly as GBM is checked against Black-Scholes."
    )

    lo, hi = mixture.SMILE_MONEYNESS.min(), mixture.SMILE_MONEYNESS.max()
    st.markdown("**Implied volatility and the smile.**")
    st.markdown(
        "The implied vol is the σ for which Black-Scholes reproduces the mixture "
        f"closed-form price. It is found with Brent's method on [{analytics.IV_BOUNDS[0]:g}, "
        f"{analytics.IV_BOUNDS[1]:g}] and is reported as n/a when the price has no time "
        f"value. The smile repeats this at {mixture.SMILE_MONEYNESS.size} strikes from "
        f"K/S0 = {lo:.1f} to {hi:.1f}, each time inverting the out-of-the-money option. GBM "
        "implies a flat line at σ, while the mixture's fat tails produce a smile (Melick & "
        "Thomas, 1997)."
    )


def _drift_evidence() -> None:
    try:
        results = robustness.load_results()
        sm = robustness.summarize(results)
        tsla = robustness.case(results, "TSLA", "2y")
    except (OSError, KeyError, ValueError):
        st.markdown(
            "The default is the per-regime martingale. The robustness sweep results "
            "(`docs/sweep_results.csv`) are not available to quote here."
        )
        return
    lo, hi = sm.iv_ratio_range
    slo, shi = sm.iv_shift_ratio_range
    st.markdown(
        "**Why per-regime is the default.** Risk-neutral pricing should not depend on how "
        "fast the stock happened to rise during the sample, which is why GBM replaces the "
        "historical drift with r. The common shift keeps the historical gap between regime "
        "drifts, (m₂ − m₁)·D. That gap grows with T, and a strong trend in one regime can "
        "split the terminal distribution into two humps, so a noisy drift estimate ends up "
        "setting the price. Under the per-regime martingale only the weights and the "
        "regime volatilities carry over from the fit.\n\n"
        f"The robustness sweep (section 6) shows the difference. Across the window-basis "
        f"cases, mixture implied vol ÷ σ runs from **{lo:.2f}** to **{hi:.2f}** under "
        f"per-regime but from **{slo:.2f}** to **{shi:.2f}** under the common shift. For TSLA over "
        f"{tsla['start']} to {tsla['end']}, the common shift implies "
        f"**{fmt_pct(tsla['iv_shift'], 0)}** against the historical σ of "
        f"{fmt_pct(tsla['sigma'], 0)}, while the per-regime method implies "
        f"**{fmt_pct(tsla['mix_iv'], 0)}**."
    )


def _validation() -> None:
    st.subheader("6. Validation")
    zmax = analytics.MARTINGALE_Z_MAX
    st.markdown(
        "**Checks in the app.** Tabs 2 and 3 run four checks on every run, each shown "
        "as passed or as a warning (tab 3 adds a fifth, exact check, described below):\n"
        "- Benchmark call price inside the 95% CI.\n"
        "- Benchmark put price inside the 95% CI.\n"
        f"- Martingale: e^(−rT)·mean(S_T) equals S0 up to Monte Carlo noise, |z| ≤ {zmax:g}.\n"
        "- Put-call parity: the same z. The Monte Carlo parity gap "
        "C − P − (S0 − K·e^(−rT)) equals the martingale error exactly, because each path's "
        "call payoff minus put payoff is S_T − K, so C − P = e^(−rT)·(mean S_T − K).\n\n"
        "The martingale z divides the error by its own standard error:"
    )
    st.latex(
        r"\text{SE}_M = \frac{\operatorname{std}\big(e^{-rT}S_T\big)}{\sqrt{N}},\qquad "
        r"z = \frac{e^{-rT}\,\overline{S_T} - S_0}{\text{SE}_M}"
    )
    st.markdown(
        "A fixed tolerance, such as 0.5% of S0, would fail a correct model whose S_T is very "
        "dispersed (a rare, volatile regime makes the sample mean noisy) and would pass a "
        "biased one at large N. Under the per-regime drift, tab 3 also shows the exact "
        "analytic check E[S_T] = S0·e^(rT) from the closed form: the model is exactly "
        "risk-neutral, and only its Monte Carlo estimate is noisy.\n\n"
        "When every path gives the same payoff, the CI has zero width. The benchmark must "
        "then match to "
        f"{_sci(analytics.ZERO_VARIANCE_ABS_TOL)}·S0. Tab 4 shows convergence: the running "
        "estimate with its band, the standard error against N on log-log axes (slope "
        "−½), and tables at N = 1,000 to 100,000."
    )

    counts = count_tests()
    if counts:
        rows = [(name, n, TEST_AREAS.get(name, "")) for name, n in counts.items() if n > 0]
        st.markdown(
            f"**Test suite.** {sum(counts.values())} test functions in {len(rows)} files "
            "(pytest; parametrised tests run more cases). By default the slow full-basis "
            "sweep tests are skipped; run them with `pytest -m slow`."
        )
        table = ["| File | Tests | Covers |", "|---|--:|---|"]
        table += [f"| `{name}` | {n} | {area} |" for name, n, area in rows]
        st.markdown("\n".join(table))

    try:
        results = robustness.load_results()
    except (OSError, ValueError):
        st.info("Robustness sweep results (docs/sweep_results.csv) are not available.")
        return
    sm = robustness.summarize(results)
    windows = sorted(set(results["window"]), key=robustness.WINDOW_ORDER.index)
    st.markdown(
        f"**Robustness sweep** (`scripts/sweep.py`, read from `docs/sweep_results.csv`). "
        f"{sm.n_tickers} tickers × {len(windows)} windows ({', '.join(windows)}, ending "
        f"{results['end'].iloc[0]}) × 2 strike bases = {sm.n_cases} cases, each at "
        "N = 100,000 with seed 42 on the bundled snapshots:\n"
        f"- Cases that raised an error: **{sm.n_errors}**.\n"
        f"- Largest |MC − benchmark| / SE: **{sm.max_abs_z:.2f}**, and **{sm.n_z_over_4}** "
        "prices above 4. Prices with 1–"
        f"{robustness.MIN_ITM_PATHS - 1} paying paths are excluded "
        f"({sm.n_z_skipped} of them), because their standard error is unreliable.\n"
        f"- Martingale check: largest |z| **{sm.max_martingale_abs_z:.2f}**, and "
        f"**{sm.n_martingale_fail}** of {2 * (sm.n_cases - sm.n_errors)} model runs outside "
        f"|z| ≤ {analytics.MARTINGALE_Z_MAX:g}. {_martingale_note(results)}"
    )
    st.markdown(
        "Mixture implied vol ÷ historical σ (window basis), under the default per-regime "
        "drift, with the common shift in brackets:"
    )
    st.dataframe(robustness.iv_ratio_grid(results), width="stretch")


def _martingale_note(results: pd.DataFrame) -> str:
    """Name the largest martingale error in % of S0 and show its z-score."""
    worst = robustness.worst_martingale_case(results, by="pct")
    where = (
        f"{worst['ticker']} {worst['window']} {worst['basis']} basis, {worst['martingale_model']}"
    )
    verdict = (
        "within Monte Carlo noise"
        if abs(worst["martingale_z"]) <= analytics.MARTINGALE_Z_MAX
        else "outside Monte Carlo noise"
    )
    reason = (
        " That fit has a rare, very volatile regime, which makes the sample mean of S_T noisy."
        if worst["warnings"]
        else ""
    )
    return (
        f"The largest error as a share of S0 is {100 * worst['martingale_pct']:.3f}% "
        f"({where}), but its z is {worst['martingale_z']:+.2f}, {verdict}.{reason}"
    )


def _limitations() -> None:
    st.subheader("7. Assumptions & limitations")
    st.markdown(
        f"""
- **European options only.** There is no early exercise, so the prices are not valid
  for American options.
- **No dividend yield in pricing.** Adjusted closes fold dividends into the history,
  but the pricers assume no dividends are paid before maturity.
- **Constant r and σ** over the life of the option. GBM has a single σ, and each mixture
  regime has a constant volatility.
- **Historical, not implied, volatility.** σ and the mixture are estimated from past
  returns, not calibrated to option market prices.
- **i.i.d. daily returns for the fit.** The EM fit treats daily returns as independent
  draws, with no volatility clustering.
- **Regime fixed per path.** Each path stays in one regime until maturity (section 5).
  This is stronger than daily switching and gives the heaviest tails.
- **The 60th-percentile strike** depends on the window's trend. In a strongly trending
  window K can sit far from S0, so the options are deep in or out of the money and one
  price is close to intrinsic value. This is much more likely on the full-history basis.
- **Short windows.** The window needs at least {params.MIN_OBSERVATIONS} closes, so any
  calendar month can be priced, but below {params.SHORT_WINDOW_OBSERVATIONS} closes the app
  warns that σ and especially the five-parameter mixture fit rest on very few returns.
"""
    )


def _requirements() -> None:
    st.subheader("8. Requirements checklist")
    st.markdown(requirements_markdown())


def _references() -> None:
    st.subheader("9. References")
    st.markdown("\n".join(f"- {r}" for r in REFERENCES))


def render() -> None:
    st.caption(
        "How every number in the app is produced, and the evidence that it is right. "
        "Constants and sweep figures on this page are read from the code and "
        "docs/sweep_results.csv when the page loads."
    )
    for section in (
        _overview,
        _data,
        _inputs,
        _gbm,
        _mixture,
        _validation,
        _limitations,
        _requirements,
        _references,
    ):
        section()
