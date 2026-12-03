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

_TODO_

## Assumptions

All inputs are estimated from split- and dividend-adjusted daily closes
(see `src/params.py`).

- **Spot price S0**: the last adjusted close in the selected window, i.e. on or
  before the End Date.
- **Strike price K**: the 60th percentile (linear interpolation) of adjusted
  closing price *levels*, not returns. By default the percentile is taken over the
  selected window. With the "full history" option it is taken over the entire
  available history for the ticker, which can include dates after the End Date.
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
