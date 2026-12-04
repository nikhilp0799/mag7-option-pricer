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

## Test

```bash
pytest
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
data/snapshots/         Offline CSV price histories (Mag 7 + ^IRX)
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
