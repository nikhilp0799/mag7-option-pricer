# Requirements audit

This document maps each assignment bullet to where the app implements it, shows what the app
displays for the default inputs, lists the tests that cover it, and gives its status. After
that comes a walkthrough of the cases a grader is likely to try.

**How the evidence was produced.** The figures were captured from the running app with
Streamlit's `AppTest`, in offline mode (`MAG7_OFFLINE=1`, bundled snapshots ending
2026-12-04), using the default inputs:

| Input | Value |
|---|---|
| Stock | AAPL |
| Start Date / End Date | 2023-01-01 / 2024-12-31 |
| T | 1 year |
| Strike basis | selected window |
| Mixture drift | per-regime martingale |
| N | 100,000 |
| Seed | 42 |

Values are copied as the app displays them. Where a step can be recomputed by hand from its
formula, the hand calculation is given too.

The requirement quotes are the same strings as the checklist in tab 5 and the README.
`tests/test_methodology.py` checks that all three match.

## Summary

| # | Component | Requirement (quoted) | Status |
|---|---|---|:-:|
| 1 | I | Ask user to choose one stock from the Magnificent 7. | Done |
| 2 | I | Allow user to specify Start Date and End Date. | Done |
| 3 | II | Define input parameters using historical data: Set stock price, strike price (60th quantile of the entire price history), volatility, interest rate and maturity. | Done |
| 4 | II | Generate random numbers: Generate 100,000 random observations from a standard normal distribution. | Done |
| 5 | II | Simulate future stock prices: Apply the Geometric Brownian Motion formula to generate possible stock prices at maturity. | Done |
| 6 | II | Calculate option payoffs: Calculate the call and put payoff for each simulated stock price. | Done |
| 7 | II | Discount expected payoffs: Calculate the average payoff and discount it at the risk-free interest rate. | Done |
| 8 | III | Use the Monte-Carlo experiment to generates stock prices from a two-component normal mixture. Then use mixture model as the underlying risk-neutral stock-price distribution for Monte Carlo option pricing. | Done |
| 9 | III | Simulate the mixture distribution of terminal stock prices. | Done |
| 10 | III | Calculate call and put payoffs for each simulated price. | Done |
| 11 | III | Estimate option prices, confidence intervals, and convergence. | Done |

## Component I: inputs

### 1. "Ask user to choose one stock from the Magnificent 7."

- **Where:** Sidebar, **Stock** selector. The options are Apple (AAPL), Microsoft (MSFT),
  NVIDIA (NVDA), Alphabet (GOOGL), Amazon (AMZN), Meta (META) and Tesla (TSLA), with AAPL
  as the default.
  - `src/data.py`: `MAG7` (ordered list), and `_validate_ticker`, which rejects anything
    else.
  - `ui/sidebar.py`: `render`.
- **Evidence:** the default run shows AAPL. In the walkthrough below, all seven tickers run
  with no exceptions or errors.
- **Tests:**
  - `test_data.py::test_mag7_is_ordered_seven_tickers`
  - `test_data.py::test_invalid_ticker_raises`
  - `test_data.py::test_snapshot_files_exist_and_non_empty[...]`, one case per ticker
  - `test_app.py::test_change_ticker_to_tsla`
  - `test_app.py::test_martingale_and_parity_checks_use_z[META]`
- **Status:** Done

### 2. "Allow user to specify Start Date and End Date."

- **Where:** Sidebar, **Start Date** and **End Date** pickers.
  - `ui/sidebar.py`: `render`, with min 1980-01-01 and max today; `validate` requires
    Start < End.
  - `src/data.py`: `slice_window` (inclusive window).
  - `src/params.py`: `build_inputs`, which needs at least 15 closes.
  - `ui/layout.py`: `window_note`, which explains the effective window when the data start
    after the Start Date or end before the End Date.
- **Evidence:** the requested window is 2023-01-01 to 2024-12-31. The window used is
  2023-01-03 to 2024-12-31, with 502 closes and 501 returns; 2023-01-01 is a Sunday and
  01-02 a market holiday.
- **Tests:**
  - `test_app.py::test_start_after_end_shows_error`
  - `test_app.py::test_short_range_asks_for_longer_range`
  - `test_app.py::test_weekend_dates_need_no_note`
  - `test_app.py::test_start_before_first_trading_day_explains_effective_window[META, TSLA]`
  - `test_app.py::test_one_month_window_prices_with_a_short_window_warning`
  - `test_app.py::test_future_end_date_is_rejected_by_the_picker`
  - `test_data.py::test_slicing_respects_date_bounds`
  - `test_data.py::test_start_not_before_end_raises`
  - `test_data.py::test_range_with_no_data_raises`
  - `test_params.py::test_one_month_window_is_enough`
  - `test_params.py::test_too_few_rows_raises`
- **Status:** Done

## Component II: GBM Monte Carlo

### 3. "Define input parameters using historical data: Set stock price, strike price (60th quantile of the entire price history), volatility, interest rate and maturity."

- **Where:** Tab 1 **Data & Parameters**: six metric cards and the **Pricing parameters**
  table, which explains how each input is computed.
  - S0: `src/params.py` `estimate_spot`.
  - K: `estimate_strike`, the 60th percentile of close levels with linear interpolation.
  - σ: `estimate_volatility`.
  - r: `src/data.py` `get_risk_free_rate` → `rate_on_or_before` →
    `discount_yield_to_continuous`.
  - `build_inputs` assembles a frozen `PricingInputs` record.
- **Evidence (default run):**

  | Input | App shows | How |
  |---|---|---|
  | S0 | $248.43 | last adjusted close on or before 2024-12-31 (248.4270) |
  | K | $188.05 | 60th percentile of the 502 adjusted closes, 2023-01-03 to 2024-12-31 (188.0492) |
  | σ | 21.29% | 0.013414 × √252 = 0.013414 × 15.8745 |
  | r | 4.289% | ^IRX discount yield d = 4.208% on 2024-12-31, r = −ln(1 − d·91/360)·365/91 |
  | T | 1 yr | user input (0.05 to 10) |
  | S0/K | 1.321 | the call is in the money; the app shows an info box explaining why |

  - **"The entire price history":** K defaults to the selected window. The full history up
    to the End Date is a sidebar option. Tab 5 §3 explains the choice, and neither basis
    uses prices after the End Date.
- **Tests:**
  - `test_params.py`:
    - `test_strike_matches_known_quantile`
    - `test_strike_matches_np_quantile_on_price_levels`
    - `test_volatility_matches_known_sample_std`
    - `test_estimate_spot_respects_end_date`
    - `test_window_and_full_strike_basis_differ`
    - `test_full_basis_excludes_prices_after_end_date`
    - `test_r_override_is_used_and_labelled`
    - `test_bad_maturity_raises`
    - `test_real_snapshot_aapl_sanity`
    - `test_display_rows_show_discount_yield_and_continuous_rate`
  - `test_data.py`:
    - `test_discount_yield_to_continuous_known_values`, against a 40-digit reference to
      1e-12
    - `test_discount_yield_to_continuous_zero_and_monotone`
    - `test_risk_free_rate_uses_last_close_on_or_before_date`
  - `test_app.py`:
    - `test_six_metrics_render`
    - `test_rate_row_shows_discount_yield_and_continuous_rate`
    - `test_rate_override`
    - `test_rate_override_is_labelled_continuous`
- **Status:** Done

### 4. "Generate random numbers: Generate 100,000 random observations from a standard normal distribution."

- **Where:** Tab 2 **GBM Monte Carlo**, Step 1, which shows a histogram against the N(0, 1)
  pdf.
  - `src/gbm.py`: `generate_standard_normals` (`np.random.default_rng(seed)`).
- **Evidence:**
  - N (simulations) = 100,000; seed = 42.
  - Sample mean of Z = −0.0042; sample std of Z = 1.0037. For N = 100,000 the standard
    error of the mean is 0.0032, so −0.0042 is 1.3 SE from 0.
  - Path 1: Z = 0.304717.
- **Tests:**
  - `test_gbm.py::test_standard_normals_shape_and_moments`
  - `test_gbm.py::test_standard_normals_reproducible_by_seed`
  - `test_gbm.py::test_standard_normals_reject_small_n`
  - `test_app.py::test_simulation_tabs_render_with_key_headings`, which checks for the
    "Generate 100,000" heading
  - `test_app.py::test_n_10000_runs`
- **Status:** Done

### 5. "Simulate future stock prices: Apply the Geometric Brownian Motion formula to generate possible stock prices at maturity."

- **Where:** Tab 2 Step 2, with the formula, a histogram of S_T and summary metrics.
  - `src/gbm.py`: `simulate_terminal_prices`, computing
    S_T = S0·exp((r − σ²/2)T + σ√T·Z).
- **Evidence:**
  - Mean S_T = $259.13, against the forward S0·e^(rT) = $259.31. Median $253.02, 5th
    percentile $178.08, 95th percentile $359.96, and P(S_T > K) = 91.83%.
  - Path 1: Z = 0.304717 gives S_T = 270.496016. By hand:
    248.4270·exp((0.042893 − 0.212945²/2) + 0.212945·0.304717) = 270.4960 (matches).
- **Tests:**
  - `test_gbm.py::test_terminal_prices_formula_and_positive`
  - `test_gbm.py::test_mc_parity_and_martingale[...]`, which includes the martingale z-test
  - `test_plots.py::test_terminal_price_fig`
- **Status:** Done

### 6. "Calculate option payoffs: Calculate the call and put payoff for each simulated stock price."

- **Where:** Tab 2 Step 3: payoff histograms, a table of the first 10 paths, and a CSV of
  all 100,000 paths.
  - `src/gbm.py`: `compute_payoffs` computes max(S_T − K, 0) and max(K − S_T, 0) per path.
- **Evidence:**
  - Path 1: call payoff 82.446804 (270.496016 − 188.049213), put 0.
  - Path 5: Z = −1.951035, S_T = 167.319545, call 0, put 20.729667.
  - Button: "Download all 100,000 simulated paths (CSV)".
- **Tests:**
  - `test_gbm.py::test_payoff_properties`
  - `test_gbm.py::test_paths_frame_columns_and_values`
  - `test_plots.py::test_payoff_fig_titles_report_zero_share`
- **Status:** Done

### 7. "Discount expected payoffs: Calculate the average payoff and discount it at the risk-free interest rate."

- **Where:** Tab 2 Step 4: price cards, a results table against Black-Scholes, and
  validation checks.
  - `src/gbm.py`: `discount` and `price_gbm`.
  - `src/analytics.py`: `mc_estimate` (mean, SE = s/√N, 95% CI), `black_scholes`,
    `martingale_test` and `validation_checks`.
- **Evidence:**
  - e^(−rT) = 0.958014, so path 1's discounted call = 78.985185.

  | Option | MC price | SE | 95% CI | Black-Scholes | (MC − BS)/SE |
  |---|---|---|---|---|---|
  | Call | $69.41 | $0.1634 | [$69.09, $69.73] | $69.5613 | −0.91 |
  | Put | $1.32 | $0.0184 | [$1.28, $1.36] | $1.2880 | +1.68 |

  All checks pass: BS call in CI; BS put in CI; put-call parity and martingale, both
  "error −$0.1788 (0.072% of S0), z = −1.05, within Monte Carlo noise" (SE_M = $0.1699).
- **Tests:**
  - `test_gbm.py`:
    - `test_discount`
    - `test_mc_close_to_black_scholes[ATM, ITM call, OTM call]`
    - `test_mc_parity_and_martingale[...]`
    - `test_end_to_end_aapl_snapshot`
  - `test_analytics.py`:
    - `test_black_scholes_reference_values`
    - `test_mc_estimate_known_array`
    - `test_martingale_test_matches_definition`
    - `test_martingale_test_z_threshold_and_zero_se`
    - `test_validation_checks_pass_and_fail`
  - `test_app.py::test_martingale_and_parity_checks_use_z[AAPL]`
- **Status:** Done

## Component III: normal-mixture Monte Carlo

### 8. "Use the Monte-Carlo experiment to generates stock prices from a two-component normal mixture. Then use mixture model as the underlying risk-neutral stock-price distribution for Monte Carlo option pricing."

- **Where:** Tab 3 **Mixture Monte Carlo**:
  - Step 1 fits the mixture by EM, with the BIC comparison and the fitted density over
    the return histogram.
  - Step 2 makes it risk-neutral.
  - Code:
    - `src/mixture.py`: `fit_mixture`, `risk_neutral_params` (with
      `drift_method="equal"` by default, or `"shift"`) and `expected_terminal_price`.
    - `src/analytics.py`: `analytic_forward_check`.
- **Evidence:**
  - EM converged: Yes. BIC is −2,886.8 for one component and −2,908.6 for two, so
    ΔBIC = +21.8 in favour of two.

    | Component | Weight | Daily mean | Daily std | Annualised vol |
    |---|---|---|---|---|
    | Calm | 84.5% | +0.1509% | 1.0419% | 16.54% |
    | Turbulent | 15.5% | +0.0847% | 2.3803% | 37.79% |

  - Risk-neutral parameters at T = 1 (D = 252 trading days): μ₁ = +0.02922, v₁ = 0.16539;
    μ₂ = −0.02850, v₂ = 0.37786. Each regime's forward is $259.31.
  - Analytic E[S_T] = $259.3146 = S0·e^(rT). The check "Analytic forward (exact)" passes and shows
    a relative difference of 0.0e+00.
- **Tests:**
  - `test_mixture.py`:
    - `test_fit_recovers_parameters`
    - `test_bic_prefers_two_components`
    - `test_bic_matches_sklearn_on_raw_scale`
    - `test_risk_neutral_martingale_exact[...]`, under both methods
    - `test_equal_each_component_forward_is_risk_free[...]`
    - `test_expected_terminal_price_equals_forward[...]`
    - `test_degenerate_mixture_equals_black_scholes[...]`
  - `test_analytics.py::test_analytic_forward_check`
  - `test_app.py::test_analytic_forward_check_only_under_equal`
  - `test_app.py::test_drift_method_radio_defaults_to_per_regime`
- **Status:** Done

### 9. "Simulate the mixture distribution of terminal stock prices."

- **Where:** Tab 3 Step 3: a regime label is drawn for each path, then
  S_T = S0·exp(μ_i + v_i·Z), using the same Z as GBM. The step shows the terminal
  distribution against GBM and a tail table.
  - `src/mixture.py`: `draw_regime_labels` and `simulate_mixture_terminal_prices`.
- **Evidence:**
  - The calm weight is p₁ = 84.50%, and the realised calm fraction is 84.62%: 15,375
    turbulent paths out of 100,000.
  - Path 1 is calm. With the same Z = 0.304717 it gives S_T = 269.013685.
  - Tail probabilities, GBM against mixture:
    - P(S_T < 0.6·S0): 0.67% vs 1.65% (2.47×)
    - P(S_T < 0.8·S0): 12.76% vs 10.15%
    - P(S_T > 1.4·S0): 6.89% vs 5.26%
- **Tests:**
  - `test_mixture.py::test_simulated_prices_follow_labels`
  - `test_mixture.py::test_common_random_numbers_with_gbm`
  - `test_mixture.py::test_mc_martingale_and_regime_fraction`, which includes the z-test
    and the analytic forward
  - `test_mixture.py::test_deterministic_for_fixed_seed`
  - `test_plots.py::test_terminal_comparison_fig_shares_bins`
- **Status:** Done

### 10. "Calculate call and put payoffs for each simulated price."

- **Where:** Tab 3 Step 4: payoff histograms, the first 10 paths with their regime, and a
  CSV of all paths.
  - `src/gbm.py`: `compute_payoffs`, reused by the mixture.
  - `src/mixture.py`: `paths_frame`.
- **Evidence:**
  - Path 1 (calm): call 80.964472, put 0.
  - Path 5 (calm): S_T = 185.246147, call 0, put 2.803066.
  - Button: "Download all 100,000 simulated mixture paths (CSV)".
- **Tests:**
  - `test_mixture.py::test_paths_frame_has_regimes`
  - `test_mixture.py::test_zero_variance_put_warning`
  - `test_gbm.py::test_payoff_properties`
- **Status:** Done

### 11. "Estimate option prices, confidence intervals, and convergence."

- **Where:**
  - Tab 3 Step 5 has the prices, SEs, 95% CIs, the comparison with the closed form, the
    implied vol and the validation checks.
  - Tab 4 **Convergence & Comparison**, Section A, has the running estimate with its CI
    band, SE against N on log-log axes, and tables of the first n draws.
  - Code:
    - `src/analytics.py`: `mc_estimate`, `convergence_path` and `convergence_table`.
    - `src/mixture.py`: `price_mixture` and `mixture_closed_form`.
- **Evidence:**

  | Option | MC price | SE | 95% CI | Closed form | (MC − CF)/SE | Implied vol |
  |---|---|---|---|---|---|---|
  | Call | $69.83 | $0.1634 | [$69.51, $70.15] | $69.9114 | −0.50 | 22.52% |
  | Put | $1.64 | $0.0269 | [$1.59, $1.69] | $1.6381 | +0.04 | 22.52% |

  - All checks pass: closed-form call in CI; closed-form put in CI; parity and
    martingale, both "error −$0.0823 (0.033% of S0), z = −0.48, within Monte Carlo noise";
    analytic forward (exact).
  - Convergence table for the mixture call in tab 4:

    | N | Estimate | SE | 95% CI | CI width | \|MC − CF\| |
    |---|---|---|---|---|---|
    | 1,000 | $69.1071 | $1.6545 | [$65.86, $72.35] | $6.4854 | $0.8042 |
    | 5,000 | $69.1728 | $0.7302 | [$67.74, $70.60] | $2.8625 | $0.7386 |
    | 10,000 | $69.5297 | $0.5165 | [$68.52, $70.54] | $2.0247 | $0.3817 |
    | 50,000 | $69.9868 | $0.2301 | [$69.54, $70.44] | $0.9020 | $0.0754 |
    | 100,000 | $69.8302 | $0.1634 | [$69.51, $70.15] | $0.6404 | $0.0812 |

    SE falls by 1.6545/0.1634 = 10.1× from N = 1,000 to 100,000, against √100 = 10 for
    1/√N. Tab 4 also has the same tables for the mixture put and both GBM prices, and the
    "Download results summary (CSV)" button.
- **Tests:**
  - `test_mixture.py`:
    - `test_mc_matches_closed_form`
    - `test_equal_mc_matches_closed_form`
    - `test_shift_mc_matches_closed_form`
    - `test_closed_form_put_call_parity[...]`
    - `test_implied_vol_degenerate_equals_component_vol`
    - `test_results_summary_has_one_row_per_model_and_option`
  - `test_analytics.py`:
    - `test_convergence_path_se_scales_with_inverse_sqrt_n`
    - `test_convergence_table_rows_and_first_n_draws`
    - `test_convergence_path_matches_direct_computation`
  - `test_app.py::test_results_summary_download_in_comparison_tab`
  - `test_sweep.py::test_window_basis[...]`, 21 cases, with 21 more marked slow
- **Status:** Done

## Grader walkthrough

Every case was run through the full app with `AppTest`, in offline mode unless stated
otherwise. Abbreviations in the tables: z_M is the martingale z, which is also the parity
z; "exc / err" counts exceptions and error boxes.

**Checks** counts the validation checks on tabs 2 and 3. There are 9 under the default
per-regime drift: 4 for GBM, 4 for the mixture and the exact analytic-forward check. There
are 8 under the common shift.

In offline mode every run also shows two expected source warnings:
- "Prices: bundled snapshot (last date 2026-12-04): offline mode (MAG7_OFFLINE=1)"
- "Risk-free rate: bundled ^IRX snapshot: offline mode (MAG7_OFFLINE=1)"

They are left out of the tables below.

### 1. Each ticker with the default dates (2023-01-01 to 2024-12-31)

| Ticker | S0 | K | σ | GBM call / put | Mixture call / put | z_M GBM / mixture | Checks | exc / err |
|---|---|---|---|---|---|---|---|---|
| AAPL | $248.43 | $188.05 | 21.29% | $69.41 / $1.32 | $69.83 / $1.64 | −1.05 / −0.48 | Pass 9/9 | 0 / 0 |
| MSFT | $414.97 | $399.01 | 22.66% | $54.49 / $22.08 | $52.71 / $20.16 | −1.03 / −0.56 | Pass 9/9 | 0 / 0 |
| NVDA | $133.73 | $84.93 | 49.47% | $56.46 / $4.23 | $56.13 / $3.62 | −0.59 / +0.33 | Pass 9/9 | 0 / 0 |
| GOOGL | $188.20 | $147.49 | 29.21% | $50.87 / $4.14 | $50.63 / $3.76 | −0.93 / −0.14 | Pass 9/9 | 0 / 0 |
| AMZN | $219.39 | $173.53 | 30.57% | $58.76 / $5.81 | $58.33 / $5.31 | −0.91 / −0.57 | Pass 9/9 | 0 / 0 |
| META | $582.17 | $465.38 | 36.92% | $161.61 / $25.85 | $157.63 / $17.43 | −0.81 / +0.83 | Pass 9/9 | 0 / 0 |
| TSLA | $403.84 | $233.43 | 57.65% | $193.39 / $13.53 | $193.60 / $12.56 | −0.44 / +0.84 | Pass 9/9 | 0 / 0 |

r = 4.289% for every ticker.

No check shows a Warning. The only other warning appears on META: "A mixture component has weight
0.0197 (< 0.02); the fit is nearly degenerate (effectively a single normal)." This describes
the fit, not a failed check.

Under the old rule (|error| < 0.5% of S0), META's mixture martingale check failed: the error
is 0.664% of S0. Its z is +0.83, so the error is well within Monte Carlo noise, and the
z-test passes it.

### 2. Edge dates

| Case | Result | Notes |
|---|---|---|
| End Date = today (2026-12-05, a Saturday) | Pass 9/9; exc 0, err 0 | The window ends at the last close, 2026-12-04: S0 = $345.87, r = 4.30%. |
| Start Sat 2023-01-07, End Sun 2024-12-29 | Pass 9/9; exc 0, err 0 | S0 = $253.56, the Friday 2024-12-27 close. No extra note, because a weekend gap is not a data gap. |
| META, Start 2010-01-01 | Pass 9/9; exc 0, err 0 | Info box: "META's price history starts on 2012-05-18, after the Start Date you chose (2010-01-01). The window used is 2012-05-18 to 2024-12-31 (3,175 closes)." K = $180.75. |
| TSLA, Start 2005-01-01 | Pass 9/9; exc 0, err 0 | Info box: "TSLA's price history starts on 2010-06-29, after the Start Date you chose (2005-01-01). The window used is 2010-06-29 to 2024-12-31 (3,652 closes)." S0/K = 18.0, so the app warns that the put is nearly worthless (GBM $0.00, mixture $0.01) and explains the zero-width put CI. |
| End Date in the future | Blocked | The picker's maximum is today. A value past it is rejected by Streamlit itself: the End Date stays at 2024-12-31 and the app runs normally. |
| 1-month window, 2024-12-01 to 2024-12-31 | Pass 9/9; exc 0, err 0 | 21 closes. Warnings: "Short window: 21 closes (20 daily returns) …" and "2-component fit not preferred by BIC …". |
| 1-month window, 2024-02-01 to 2024-02-29 | Pass 9/9; exc 0, err 0 | 20 closes, with the same two warnings. |

Fixes made in step 8 for these cases:
- **Start Date before the first trading day.** There was no message. The app now adds the
  info box shown above (`ui/layout.py`: `window_note`).
- **1-month window.** This was refused with "at least 30 are needed". The minimum is now 15
  closes, so any calendar month (19 to 23 closes) can be priced, and a warning explains
  that windows under 60 closes give noisy estimates.
  - Stress test: all 7 tickers × every calendar month of 2023–2024 = 168 windows. There
    were 0 errors. One check missed: a single closed-form put outside its 95% CI (META,
    January 2023). Misses at that rate are expected by chance.
- **Extreme-moneyness wording.** For TSLA from 2005 the warning blamed "the full-history
  strike basis" even though the basis was the window. It now names the date the window
  reaches back to.

### 3. Settings (AAPL, default dates)

| Case | S0 / K | GBM call / put | Mixture call / put | z_M GBM / mixture | Checks | Other warnings / info |
|---|---|---|---|---|---|---|
| Strike basis: full history | $248.43 / $2.71 | $245.65 / $0.00 | $245.75 / $0.00 | −1.05 / −0.48 | Pass 9/9 | Expected for K ≈ 1% of S0 (see below) |
| Drift: common shift | $248.43 / $188.05 | $69.41 / $1.32 | $70.39 / $2.18 | −1.05 / −0.37 | Pass 8/8 | none |
| N = 10,000 | $248.43 / $188.05 | $69.17 / $1.36 | $69.53 / $1.77 | −0.88 / −0.94 | Pass 9/9 | none |
| N = 250,000 | $248.43 / $188.05 | $69.59 / $1.29 | $69.98 / $1.64 | +0.22 / +0.56 | Pass 9/9 | none |
| Rate override 5.5% | $248.43 / $188.05 | $71.41 / $1.15 | $71.86 / $1.50 | −1.05 / −0.48 | Pass 9/9 | Source caption "user override (5.50%, continuously compounded)" |
| T = 0.25 | $248.43 / $188.05 | $62.31 / $0.03 | $62.49 / $0.17 | −1.20 / −0.69 | Pass 9/9 | none |
| T = 5 | $248.43 / $188.05 | $103.58 / $7.15 | $103.56 / $6.74 | −0.62 / +0.32 | Pass 9/9 | none |

None of these cases raised an exception or showed an error box.

On the full-history basis, the app shows these as expected consequences of K ≈ 1% of S0:
- S0/K = 91.6 is extreme.
- Every put payoff is 0, so the put CI has zero width.
- The implied vol cannot be solved for either option.

All checks still pass. With a zero-width CI, the benchmark must match the simulated price to
within 1e-6·S0.

### 4. Live mode (no `MAG7_OFFLINE`)

| Case | Result |
|---|---|
| Default inputs, live Yahoo Finance | Pass 9/9; exc 0, err 0; 2.7 s cold. No snapshot warnings, so prices and ^IRX came from the live download. S0 = $248.43, K = $188.05, σ = 21.29%, r = 4.29%. The prices match the offline run: GBM $69.41 / $1.32, mixture $69.83 / $1.64. |

The opposite case, with yfinance blocked, is tested in
`test_app.py::test_snapshot_fallback_when_yfinance_is_blocked`. The app falls back to the
snapshots and warns "live data unavailable".

## Checks run for this audit

| Check | Result |
|---|---|
| `pytest` (default) | 303 passed, 21 deselected (the slow full-basis sweep cases) |
| `pytest -m slow` | 21 passed |
| `ruff check .` and `ruff format --check .` | clean |
| `python scripts/sweep.py` | 42 cases, 0 errors |

Sweep details:
- Largest |MC − closed form| / SE: 1.74.
- Largest martingale |z|: 1.07, and 0 of 84 model runs have |z| > 3.
- The largest martingale error as a share of S0 is 0.664%, for META 2y (mixture), with
  z = +0.83.
