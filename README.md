# Mag 7 Option Pricer

A Streamlit app for pricing European call and put options on the "Magnificent 7"
stocks (AAPL, MSFT, NVDA, GOOGL, AMZN, META, TSLA). The user picks a ticker and a
start/end date; the app loads split- and dividend-adjusted daily closes from
Yahoo Finance (falling back to bundled CSV snapshots when offline), estimates
model parameters from the selected window, and prices the option by Monte Carlo
simulation under Geometric Brownian Motion and under a two-component normal
mixture of returns, using the 13-week T-bill yield (^IRX) as the risk-free rate.
Built as the final project for INFO7374 Trading System Engineering.

## Setup

Requires Python 3.11.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run

```bash
streamlit run app.py
```

For an offline demo (no network calls; prices and the ^IRX rate come from the
bundled snapshots in `data/snapshots/`, and the app labels them as such):

```bash
MAG7_OFFLINE=1 streamlit run app.py
```

## Test

```bash
pytest            # fast suite (the default skips tests marked "slow")
pytest -m slow    # full-history-basis robustness sweep
```

Tests run offline against the snapshots in `data/snapshots/`. To refresh the
snapshots with the latest full histories:

```bash
python scripts/build_snapshot.py
```

## Project structure

```
app.py                  Streamlit entry point
src/data.py             Price and risk-free rate loading (live + snapshot fallback)
src/params.py           Parameter estimation
src/gbm.py              GBM Monte Carlo pricer
src/mixture.py          Two-component normal mixture Monte Carlo pricer
src/analytics.py        Statistics and model comparison
src/plots.py            Plotly figures
scripts/build_snapshot.py  Rebuilds data/snapshots/*.csv
scripts/sweep.py        Robustness sweep across all tickers -> docs/sweep_results.csv
data/snapshots/         Offline CSV price histories (Mag 7 + ^IRX)
docs/                   Screenshots and sweep results
tests/                  pytest suite
```

## Features

_TODO_

## Methodology

### Component II — GBM Monte Carlo

Implemented in `src/gbm.py`, with the shared estimators in `src/analytics.py`.
Each step below is its own function.

1. **Random draws**: generate N = 100,000 independent standard normals
   Z_i ~ N(0, 1) using NumPy's `default_rng` with a fixed seed (default 42), so
   results are reproducible.
2. **Terminal prices** under risk-neutral geometric Brownian motion:

   ```text
   S_T,i = S0 * exp((r - sigma^2 / 2) * T + sigma * sqrt(T) * Z_i)
   ```

3. **Payoffs** for each path:

   ```text
   call_i = max(S_T,i - K, 0)
   put_i  = max(K - S_T,i, 0)
   ```

4. **Discounting and averaging**: the Monte Carlo price is the mean of the
   discounted payoffs:

   ```text
   Y_i = exp(-r * T) * payoff_i
   price = (1 / N) * sum(Y_i)
   ```

5. **Standard error and confidence interval**: with s the sample standard
   deviation of the Y_i (ddof = 1):

   ```text
   SE = s / sqrt(N)
   CI = price ± z * SE, where z = Phi^-1(1 - (1 - conf) / 2) (1.96 for 95%)
   ```

6. **Black-Scholes benchmark** (European, no dividends):

   ```text
   d1 = [ln(S0 / K) + (r + sigma^2 / 2) * T] / (sigma * sqrt(T))
   d2 = d1 - sigma * sqrt(T)
   C  = S0 * N(d1) - K * exp(-r * T) * N(d2)
   P  = K * exp(-r * T) * N(-d2) - S0 * N(-d1)
   ```

**Diagnostics**:
- The put-call parity gap, C - P - (S0 - K * exp(-r * T)). This is exactly 0
  for Black-Scholes. For the Monte Carlo prices it reflects sampling error only.
- The martingale check: exp(-r * T) * mean(S_T) should be close to S0. For GBM
  the Monte Carlo parity gap equals this martingale error exactly.
- Convergence: the running estimate with its confidence interval at
  log-spaced sample sizes, and a table at N = 1k, 5k, 10k, 50k and 100k that
  uses the first N draws. The SE shrinks like 1 / sqrt(N).

### Component III — Two-component normal mixture

Implemented in `src/mixture.py`. It reuses the GBM normals, payoffs and
discounting, and the shared estimators in `src/analytics.py`.

**Why a mixture?** Daily stock returns are not normal. They have fat tails
(excess kurtosis) and some skew: most days are calm, and a minority of
turbulent days produce large moves. A single normal, which is what GBM
assumes, understates the chance of large moves. A two-component mixture
captures this with a "calm" and a "turbulent" regime. For AAPL 2023–2024 the
sample excess kurtosis of daily log returns is 2.6, and the BIC of the
2-component fit is about 22 points lower (better) than the 1-component fit.
That is strong evidence for the second component. The app reports both BICs
and warns if the mixture is not preferred.

1. **Fit**: fit a Gaussian mixture to the selected window's daily log returns
   with `GaussianMixture(n_components=2, covariance_type="full", n_init=10)`.
   Returns are standardised for the fit and mapped back afterwards, and EM runs
   to a tolerance of 1e-8. The components are ordered by standard deviation:
   component 1 is calm, component 2 is turbulent.

   ```text
   r_daily ~ p_1 * N(m_1, s_1^2) + p_2 * N(m_2, s_2^2),   p_1 + p_2 = 1,  s_1 < s_2
   BIC = -2 * logL + k * ln(n)      (k = 2 for one normal, 5 for the mixture)
   ```

2. **Horizon scaling** (regime-mixture assumption): with D = 252 * T trading
   days, each simulated path stays in one regime for the whole horizon, with
   log-std v_i = s_i * sqrt(D) in regime i:

   ```text
   X = ln(S_T / S0) ~ p_1 * N(mu_1, v_1^2) + p_2 * N(mu_2, v_2^2)
   ```

   This is a modelling choice. It keeps the fat tails at the option horizon.
   Redrawing the regime every day would make the sum of D daily returns close
   to normal again, by the central limit theorem.

3. **Risk-neutral drift** (sidebar setting "Mixture risk-neutral drift"). The
   historical regime means m_i are used only to fit the mixture, not to price
   it, just as GBM replaces the historical drift with r. Two methods are
   available:

   - **Per-regime martingale (default, recommended)**: every regime gets its
     own risk-neutral drift, so each one has forward S0 * exp(r * T):

     ```text
     mu_i = r * T - v_i^2 / 2
     =>  S0 * exp(mu_i + v_i^2 / 2) = S0 * exp(r * T) for each i
     =>  E[S_T] = S0 * exp(r * T)   exactly
     ```

     Only the weights and the regime volatilities carry over from the fit.
     The terminal distribution is a variance mixture of lognormals, with
     fatter tails than GBM and an implied-volatility smile.

   - **Common shift**: shift both historical means by one constant c:

     ```text
     c    = r * T - log( sum_i p_i * exp(m_i * D + s_i^2 * D / 2) )   (logsumexp)
     mu_i = m_i * D + c
     ```

     This is also risk-neutral, but it keeps the historical drift gap
     (m_2 - m_1) * D, which grows with T. For TSLA 2023–2024 the turbulent
     regime averaged +0.89% a day, so the regime log-means end up about 1.9
     apart. That makes the distribution two-humped and gives a 114% implied
     vol against a 58% historical sigma, so a noisy drift estimate ends up
     setting the price. The app warns when |mu_1 - mu_2| > max(v_1, v_2)
     under this method.

4. **Monte Carlo**: use the same N = 100,000 standard normals Z as GBM
   (common random numbers, so the two models are compared on the same draws).
   Each path's regime comes from an independent stream seeded with seed + 1:

   ```text
   U_j ~ Uniform(0, 1);   label_j = 2 if U_j > p_1 else 1
   X_j   = mu_label_j + v_label_j * Z_j
   S_T,j = S0 * exp(X_j)
   ```

   Payoffs, discounting, SE, CI and convergence work exactly as in
   Component II.

5. **Closed-form benchmark**: a mixture of lognormals prices as a weighted sum
   of Black-Scholes-type terms:

   ```text
   F_i  = S0 * exp(mu_i + v_i^2 / 2)
   d1_i = (ln(F_i / K) + v_i^2 / 2) / v_i,    d2_i = d1_i - v_i
   C = exp(-r * T) * sum_i p_i * [F_i * N(d1_i) - K * N(d2_i)]
   P = exp(-r * T) * sum_i p_i * [K * N(-d2_i) - F_i * N(-d1_i)]
   ```

   When both components have the same volatility, this reduces to
   Black-Scholes with sigma = s * sqrt(252) (under either drift method).

6. **Implied volatility**: the Black-Scholes sigma that reproduces each
   closed-form mixture price, solved with Brent's method on [1e-4, 5] (NaN if
   there is no root). Comparing it with the GBM sigma shows how much the fat
   tails change the price.

### Robustness sweep

`python scripts/sweep.py` prices every ticker over 1-, 2- and 5-year windows
ending 2024-12-31, with both strike bases (42 cases, offline snapshots,
N = 100,000, seed 42), and writes `docs/sweep_results.csv`. Under the
per-regime martingale, every Monte Carlo price is within 4 standard errors of
its closed form and the martingale error stays below 1% of S0. On the window
basis, the mixture implied vol is between 0.83 and 1.33 times the historical
sigma, compared with 0.88 to 12.9 times under the common shift.

## Assumptions

All inputs are estimated from split- and dividend-adjusted daily closes
(see `src/params.py`).

- **Spot price S0**: the last adjusted close in the selected window, i.e. on or
  before the End Date.
- **Strike price K**: the 60th percentile (linear interpolation) of adjusted
  closing price *levels*, not returns. By default, "entire price history" in the
  assignment is read as the full selected window, Start Date to End Date. An
  optional "full history" setting instead uses every adjusted close from the
  first available date up to and including the End Date. It never uses prices
  after the End Date, so there is no look-ahead. Because adjusted prices from
  decades ago are very small, the full-history K can be far below S0.
- **Volatility sigma**: the sample standard deviation (ddof = 1) of daily log
  returns ln(P_t / P_{t-1}) over the selected window, annualised by multiplying
  by sqrt(252), assuming 252 trading days per year.
- **Risk-free rate r**: the 13-week US T-bill yield (Yahoo Finance `^IRX`,
  converted from percent to a decimal), using the last close on or before the
  End Date. If the live download fails, the bundled snapshot is used, then a
  default of 4%. The user can override r with any value from -5% to 25%.
- **Maturity T**: a user input in years, with a default of 1 year. It must be
  greater than 0 and at most 10 years.
- **Minimum data**: the selected window must contain at least 30 trading days.

## Screenshots

_TODO_
