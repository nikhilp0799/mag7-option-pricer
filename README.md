# Mag 7 Option Pricer

A Streamlit app that prices European call and put options on any Magnificent 7 stock by Monte Carlo
simulation, under Geometric Brownian Motion and under a two-component normal mixture of returns.

**Live demo:** <STREAMLIT_URL>

Final project for INFO7374 Trading System Engineering.

## Screenshots

All screenshots use the default inputs (AAPL, 2023-01-01 to 2024-12-31, T = 1, N = 100,000, seed 42)
in offline mode, unless the caption says otherwise.

![Tab 1: Data & Parameters](docs/screenshots/tab1_data.png)
*① Data & Parameters: S0, the 60th-percentile strike K, σ, r and T, the price history,
the return distribution and how each input is computed.*

![Tab 2: GBM Monte Carlo](docs/screenshots/tab2_gbm.png)
*② GBM Monte Carlo: the four assignment steps, from 100,000 normal draws to discounted
prices with 95% confidence intervals and the Black-Scholes benchmark.*

![Tab 3: Mixture Monte Carlo](docs/screenshots/tab3_mixture.png)
*③ Mixture Monte Carlo: the EM fit with calm and turbulent regimes, the risk-neutral mixture,
the terminal distribution against GBM, and prices checked against the lognormal-mixture
closed form.*

![Tab 3 for TSLA](docs/screenshots/tab3_mixture_tsla.png)
*③ for TSLA over the same dates: a much heavier turbulent regime.*

![Tab 4: Convergence & Comparison](docs/screenshots/tab4_convergence.png)
*④ Convergence & Comparison: running estimates converging to the benchmarks, standard error
falling like 1/√N, GBM against the mixture, and the implied-volatility smile.*

![Tab 5: Methodology](docs/screenshots/tab5_methodology.png)
*⑤ Methodology: the full method with formulas, the validation evidence and the requirements
checklist.*

## Features

- **Component I: inputs.** Choose any Magnificent 7 stock and any Start and End Date.
  Optional settings cover the maturity, the strike basis, a risk-free rate override, the
  mixture drift method, N and the seed.
- **Live data with a safety net.** Adjusted closes and the 13-week T-bill come from Yahoo
  Finance. If the download fails the app falls back to bundled snapshots, and it always says
  which source it used.
- **Component II: GBM Monte Carlo.** Each assignment step has its own section, with formulas,
  charts, the first simulated paths and a CSV of all paths. Prices come with standard errors
  and 95% CIs and are checked against Black-Scholes.
- **Component III: mixture Monte Carlo.**
  - An EM fit of a calm/turbulent mixture, with ΔBIC evidence.
  - A risk-neutral mixture under either drift method.
  - A two-stage simulation on the same random numbers as GBM.
  - A check against an exact lognormal-mixture closed form, plus the implied vol.
- **Convergence and comparison.**
  - Running estimates with confidence bands, and standard error against N on log-log axes.
  - Convergence tables.
  - A GBM-vs-mixture price comparison and the implied-vol smile.
  - A downloadable results summary (CSV).
- **Built-in validation.** Every run checks that the benchmark is inside each CI, and tests
  put-call parity and the martingale condition against Monte Carlo noise (|z| ≤ 3), with ✅
  or ⚠️ for each. Under the default drift it also shows the exact analytic check
  E[S_T] = S0·e^(rT).
- **Methodology tab.** The method written for a reader, with live sweep evidence and the
  requirements checklist.

## Quick start

Requires Python 3.11.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt          # runtime only
pip install -r requirements-dev.txt      # adds pytest and ruff, for development
streamlit run app.py
```

To run offline, without network calls (prices and ^IRX come from `data/snapshots/`, and the app
labels them as such):

```bash
MAG7_OFFLINE=1 streamlit run app.py
```

## Requirements checklist

Each assignment bullet, quoted exactly, with where the app does it. The same table is in tab
⑤ Methodology. [docs/REQUIREMENTS_AUDIT.md](docs/REQUIREMENTS_AUDIT.md) goes further: for
each bullet it gives the code, the values the app shows for the default inputs and the tests
that cover it, followed by a walkthrough of edge cases.

| Component | Requirement (quoted from the assignment) | Where in the app | Done |
|---|---|---|:-:|
| I | Ask user to choose one stock from the Magnificent 7. | Sidebar · Stock selector | ✅ |
| I | Allow user to specify Start Date and End Date. | Sidebar · Start Date / End Date | ✅ |
| II | Define input parameters using historical data: Set stock price, strike price (60th quantile of the entire price history), volatility, interest rate and maturity. | ① Data & Parameters · metric cards and Pricing parameters table | ✅ |
| II | Generate random numbers: Generate 100,000 random observations from a standard normal distribution. | ② GBM Monte Carlo · Step 1 | ✅ |
| II | Simulate future stock prices: Apply the Geometric Brownian Motion formula to generate possible stock prices at maturity. | ② GBM Monte Carlo · Step 2 | ✅ |
| II | Calculate option payoffs: Calculate the call and put payoff for each simulated stock price. | ② GBM Monte Carlo · Step 3 | ✅ |
| II | Discount expected payoffs: Calculate the average payoff and discount it at the risk-free interest rate. | ② GBM Monte Carlo · Step 4 | ✅ |
| III | Use the Monte-Carlo experiment to generates stock prices from a two-component normal mixture. Then use mixture model as the underlying risk-neutral stock-price distribution for Monte Carlo option pricing. | ③ Mixture Monte Carlo · Steps 1–2 | ✅ |
| III | Simulate the mixture distribution of terminal stock prices. | ③ Mixture Monte Carlo · Step 3 | ✅ |
| III | Calculate call and put payoffs for each simulated price. | ③ Mixture Monte Carlo · Step 4 | ✅ |
| III | Estimate option prices, confidence intervals, and convergence. | ③ Mixture Monte Carlo · Step 5 (prices, CIs); ④ Convergence & Comparison · Section A (convergence) | ✅ |

## Methodology summary

The full method, with every formula, is in the app's **⑤ Methodology** tab. In short:

- **Inputs.**
  - S0 is the last adjusted close in the window.
  - K is the 60th percentile of adjusted close levels in the selected window. That is the
    default reading of "the entire price history"; the full history up to the End Date is an
    option, and neither basis looks ahead.
  - σ is the sample standard deviation (ddof = 1) of daily log returns × √252.
  - r is the 13-week T-bill (^IRX) on or before the End Date. ^IRX is quoted as a bank
    discount yield d, so the data layer converts it to a continuously compounded rate,
    r = −ln(1 − d·91/360)·365/91 (d = 4.208% on 2024-12-31 gives r = 4.289%). A user
    override is taken as a continuously compounded rate.
  - T is a user input (default 1 year).
- **GBM.**
  - S_T = S0·exp((r − σ²/2)T + σ√T·Z) for 100,000 standard normals Z.
  - The prices are the discounted mean payoffs, with SE = s/√N and a 95% CI.
  - Black-Scholes gives the exact benchmark.
- **Mixture.**
  - A two-component Gaussian mixture is fitted to daily log returns by EM: standardised
    returns, tolerance 1e-8, 10 restarts, ordered calm then turbulent.
  - It is scaled to the horizon with one regime per path.
  - It is made risk-neutral with the **per-regime martingale** μᵢ = rT − vᵢ²/2 (default) or
    the common shift.
  - Paths are simulated in two stages on the same Z as GBM and priced against the closed
    form for a mixture of lognormals.
- **Validation checks.**
  - The benchmark (Black-Scholes or the mixture closed form) must lie inside each 95% CI.
  - Martingale: z = (e^(−rT)·mean(S_T) − S0) / SE_M with SE_M = std(e^(−rT)·S_T)/√N; it
    passes when |z| ≤ 3. A fixed tolerance in % of S0 would fail correct but very dispersed
    models and pass biased ones at large N.
  - Put-call parity: the Monte Carlo parity gap equals the martingale error exactly
    (C − P = e^(−rT)·(mean S_T − K)), so it uses the same z.
- **Why per-regime is the default.** The common shift keeps the historical drift gap between
  regimes, which grows with T and can let a noisy drift estimate set the price. Across the
  robustness sweep, mixture implied vol ÷ σ is 0.83–1.33× under per-regime and 0.88–12.9×
  under the common shift. For TSLA 2023–2024 the implied vol is 56% under per-regime and 114%
  under the common shift.

## Validation & testing

```bash
pip install -r requirements-dev.txt
pytest                  # default suite; skips tests marked "slow"
pytest -m slow          # also the full-history-basis robustness cases
ruff check . && ruff format --check .
```

The suite runs fully offline on the bundled snapshots. It covers:
- the data layer, snapshot fallback, the ^IRX discount-yield conversion and the snapshot
  builder;
- parameter estimation;
- both pricers against their closed forms;
- the martingale/parity z-test, implied vol and the smile;
- every figure;
- the Methodology tab and this README's checklist;
- the UI headlessly through Streamlit's `AppTest`: every tab, input changes, error handling,
  downloads, and the snapshot fallback with yfinance blocked.

**Robustness sweep.** `python scripts/sweep.py` prices every ticker over 1-, 2- and 5-year
windows ending 2024-12-31 on both strike bases. That is 42 cases at N = 100,000 with seed 42,
written to `docs/sweep_results.csv`; `--bases window` runs the window basis only. The
Methodology tab reads its figures from that CSV. Results:
- No case raised an error.
- Every reliable Monte Carlo price is within 4 standard errors of its closed form.
- Every martingale check passes: the largest |z| is 1.07, across 84 model runs (GBM and
  mixture in each case). The largest error as a share of S0 is 0.66%, for META 2y (the
  default dates), where the mixture has a rare, very volatile regime; its z is +0.83, well
  within Monte Carlo noise.

**Regenerating data.**

```bash
python scripts/build_snapshot.py   # refresh data/snapshots/*.csv from Yahoo Finance
python scripts/sweep.py            # rerun the sweep (rewrites docs/sweep_results.csv)
```

## Deploying

1. Push to GitHub.
2. On [Streamlit Community Cloud](https://share.streamlit.io), choose **New app**.
3. Select repository `nikhilp0799/mag7-option-pricer`, branch `main`, main file `app.py`.
4. Under **Advanced settings**, choose **Python 3.11**.
5. Click **Deploy**.

Community Cloud installs `requirements.txt`, which lists runtime dependencies only.
`.streamlit/config.toml` turns off rerun-on-save and hides tracebacks from visitors
(`showErrorDetails = "none"`). If Yahoo Finance is unreachable from the server, the app
uses the bundled snapshots and shows a warning.

## Project structure

```
app.py                     Streamlit entry point: sidebar, header, five tabs, footer
ui/
  sidebar.py               Component I inputs and validation -> Settings dataclass
  compute.py               All st.cache_data wrappers (data, inputs, GBM, mixture, CSVs)
  format.py                Shared money / percent / CI formatters and the ✅/⚠️ check list
  components.py            Shared widgets (price cards, results tables, steps) and the
                           per-tab error boundary
  layout.py                Header, how-to, data-source badges, footer
  tab_data.py              ① Data & Parameters
  tab_gbm.py               ② GBM Monte Carlo
  tab_mixture.py           ③ Mixture Monte Carlo
  tab_convergence.py       ④ Convergence & Comparison
  tab_methodology.py       ⑤ Methodology (and the requirements checklist)
src/
  data.py                  Prices and ^IRX: live yfinance with snapshot fallback
  params.py                S0, K, σ, r, T estimation
  gbm.py                   GBM Monte Carlo pricer
  mixture.py               Mixture fit, risk-neutral mixture, MC pricer, closed form,
                           smile, comparison and results summary
  analytics.py             Black-Scholes, implied vol, MC estimator, convergence, checks
  robustness.py            Sweep summaries shared by the sweep script and tab ⑤
  plots.py                 Plotly figures (light and dark)
scripts/
  build_snapshot.py        Rebuilds data/snapshots/*.csv
  sweep.py                 Robustness sweep -> docs/sweep_results.csv
data/snapshots/            Offline CSV histories (Mag 7 + ^IRX)
docs/                      Screenshots, sweep results and the requirements audit
tests/                     pytest suite
.streamlit/config.toml     Streamlit server/client settings
requirements.txt           Runtime dependencies
requirements-dev.txt       Runtime + pytest and ruff
LICENSE                    MIT
```

## Assumptions & limitations

- **European options only.** There is no early exercise.
- **No dividend yield in pricing.** Adjusted closes include dividends in the history, but the
  pricers assume none are paid before maturity.
- **Constant r and σ** over the option's life, and a constant volatility within each mixture
  regime.
- **Historical volatility, not implied.** Nothing is calibrated to option market prices.
- **i.i.d. daily returns** for the mixture fit, with no volatility clustering.
- **Regime fixed per path** for the whole horizon, which gives heavier tails than daily
  switching.
- **The 60th-percentile strike** follows the window's trend, so in strongly trending windows
  (and especially on the full-history basis) the options can be deep in or out of the money.
- **Data constraints.** The window needs at least 15 trading days (any calendar month works),
  and the app warns that estimates are noisy below 60; T is at most 10 years.

## References

- Black, F. and Scholes, M. (1973). The Pricing of Options and Corporate Liabilities.
  *Journal of Political Economy*, 81(3).
- Glasserman, P. (2003). *Monte Carlo Methods in Financial Engineering*. Springer.
- Hull, J. C. *Options, Futures, and Other Derivatives*. Pearson.
- Dempster, A. P., Laird, N. M. and Rubin, D. B. (1977). Maximum Likelihood from Incomplete
  Data via the EM Algorithm. *Journal of the Royal Statistical Society, Series B*, 39(1).
- Ritchey, R. J. (1990). Call Option Valuation for Discrete Normal Mixtures. *Journal of
  Financial Research*, 13(4).
- Melick, W. R. and Thomas, C. P. (1997). Recovering an Asset's Implied PDF from Option
  Prices: An Application to Crude Oil during the Gulf Crisis. *Journal of Financial and
  Quantitative Analysis*, 32(1).

## License

[MIT](LICENSE) © 2026 Nikhil Pandey

## Author

Nikhil Pandey · INFO7374 Trading System Engineering · Final Project
