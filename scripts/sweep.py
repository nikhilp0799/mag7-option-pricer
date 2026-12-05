"""Robustness sweep: price every Mag 7 ticker over several windows and bases.

For each ticker x window (1, 2 and 5 years ending 2024-12-31) x strike basis
(selected window, full history up to the End Date), using the bundled
snapshots only, the default mixture drift method, N = 100,000 and seed 42:

    build_inputs -> price_gbm -> price_mixture

and record the inputs, all prices, the mixture implied vol (also under the
old "shift" drift method, from the closed form), dBIC, warnings, and the
Monte Carlo z-scores against each closed-form benchmark.

Usage:
    python scripts/sweep.py                  # full sweep -> docs/sweep_results.csv
    python scripts/sweep.py --bases window   # window basis only
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from collections.abc import Iterable
from datetime import date
from functools import cache
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import data  # noqa: E402
from src.analytics import MCEstimate, implied_volatility  # noqa: E402
from src.gbm import price_gbm  # noqa: E402
from src.mixture import (  # noqa: E402
    DEFAULT_DRIFT_METHOD,
    mixture_closed_form,
    price_mixture,
    risk_neutral_params,
)
from src.params import STRIKE_BASES, build_inputs, log_returns  # noqa: E402

TICKERS: tuple[str, ...] = tuple(data.MAG7)
END = date(2024, 12, 31)
WINDOW_YEARS: tuple[int, ...] = (1, 2, 5)
BASES: tuple[str, ...] = ("window", "full")
N_PATHS = 100_000
SEED = 42
OUT_CSV = ROOT / "docs" / "sweep_results.csv"
ZERO_SE_TOL = 1e-6  # zero-variance payoffs: benchmark must match to this fraction of S0
MIN_ITM_PATHS = 100  # fewer in-the-money paths than this: the CLT standard error is unreliable


def window_start(years: int, end: date = END) -> date:
    """First day of a ``years``-long window ending on ``end`` (calendar years)."""
    return date(end.year - years + 1, 1, 1)


# --- snapshot-only loaders, cached per process ----------------------------------


@cache
def _full_history(ticker: str):
    return data.load_snapshot_history(ticker)


@cache
def _rate_history():
    return data.load_snapshot_risk_free_history()


def price_loader(ticker: str, start=None, end=None):
    full, source = _full_history(ticker)
    return data.slice_window(full, ticker, start, end), source


def rate_loader(as_of_date=None):
    history, label = _rate_history()
    return data.rate_on_or_before(history, label, as_of_date)


# --- one case ----------------------------------------------------------------------


def z_score(est: MCEstimate, benchmark: float, S0: float) -> float:
    """(MC - benchmark) / SE; for a zero SE, 0 if they agree and inf otherwise."""
    gap = est.price - benchmark
    if est.std_error > 0:
        return gap / est.std_error
    return 0.0 if abs(gap) <= ZERO_SE_TOL * max(S0, 1.0) else math.copysign(math.inf, gap)


def _ratio(x: float, y: float) -> float:
    return x / y if math.isfinite(x) and y > 0 else float("nan")


def run_case(
    ticker: str,
    years: int,
    basis: str,
    n: int = N_PATHS,
    seed: int = SEED,
    drift_method: str = DEFAULT_DRIFT_METHOD,
) -> dict:
    """Price one configuration; errors are recorded, not raised."""
    start = window_start(years)
    row: dict = {"ticker": ticker, "window": f"{years}y", "start": start, "end": END}
    row["basis"] = basis
    t0 = time.perf_counter()
    try:
        inputs = build_inputs(
            ticker,
            start,
            END,
            strike_basis=basis,
            price_loader=price_loader,
            history_loader=_full_history,
            rate_loader=rate_loader,
        )
        prices, _ = price_loader(ticker, start, END)
        returns = log_returns(prices)
        g = price_gbm(inputs, n=n, seed=seed)
        m = price_mixture(inputs, returns=returns, n=n, seed=seed, drift_method=drift_method)

        # Implied vol under the old common-shift method, from the closed form only.
        rn_shift = risk_neutral_params(m.fit, inputs.r, inputs.T, drift_method="shift")
        cf_shift_call, _ = mixture_closed_form(inputs.S0, inputs.K, inputs.r, inputs.T, rn_shift)
        iv_shift = implied_volatility(
            cf_shift_call, inputs.S0, inputs.K, inputs.r, inputs.T, kind="call"
        )
        S0 = inputs.S0
        row.update(
            S0=S0,
            K=inputs.K,
            moneyness=inputs.moneyness,
            sigma=inputs.sigma,
            r=inputs.r,
            gbm_call=g.call.price,
            gbm_put=g.put.price,
            bs_call=g.bs_call,
            bs_put=g.bs_put,
            mix_call=m.call.price,
            mix_put=m.put.price,
            cf_call=m.cf_call,
            cf_put=m.cf_put,
            mix_iv=m.implied_vol_call,
            iv_ratio=_ratio(m.implied_vol_call, inputs.sigma),
            iv_shift=iv_shift,
            iv_shift_ratio=_ratio(iv_shift, inputs.sigma),
            delta_bic=m.fit.delta_bic,
            n_warnings=len(m.warnings),
            z_gbm_call=z_score(g.call, g.bs_call, S0),
            z_gbm_put=z_score(g.put, g.bs_put, S0),
            z_mix_call=z_score(m.call, m.cf_call, S0),
            z_mix_put=z_score(m.put, m.cf_put, S0),
            itm_gbm_call=int((g.call_payoff > 0).sum()),
            itm_gbm_put=int((g.put_payoff > 0).sum()),
            itm_mix_call=int((m.call_payoff > 0).sum()),
            itm_mix_put=int((m.put_payoff > 0).sum()),
            gbm_martingale_pct=abs(g.martingale_error) / S0,
            mix_martingale_pct=abs(m.martingale_error) / S0,
            drift_method=m.drift_method,
            warnings=" | ".join(m.warnings),
            error="",
        )
    except Exception as exc:  # recorded so one bad case doesn't stop the sweep
        row["error"] = f"{type(exc).__name__}: {exc}"
    row["seconds"] = round(time.perf_counter() - t0, 3)
    return row


def run_sweep(
    tickers: Iterable[str] = TICKERS,
    years: Iterable[int] = WINDOW_YEARS,
    bases: Iterable[str] = BASES,
    n: int = N_PATHS,
    seed: int = SEED,
    drift_method: str = DEFAULT_DRIFT_METHOD,
) -> pd.DataFrame:
    rows = [
        run_case(t, y, b, n=n, seed=seed, drift_method=drift_method)
        for t in tickers
        for y in years
        for b in bases
    ]
    return pd.DataFrame(rows)


# --- reporting ---------------------------------------------------------------------


Z_PAIRS = (
    ("z_gbm_call", "itm_gbm_call"),
    ("z_gbm_put", "itm_gbm_put"),
    ("z_mix_call", "itm_mix_call"),
    ("z_mix_put", "itm_mix_put"),
)


def reliable_abs_z(results: pd.DataFrame) -> pd.DataFrame:
    """|z| per price, NaN where the z-score is not meaningful.

    A z-score needs the CLT standard error to be trustworthy, so it is kept
    when at least ``MIN_ITM_PATHS`` paths pay off, or when no path pays off
    (zero SE, where ``z_score`` already compares the price directly). With
    1 to 99 paying paths, a rare event, SE itself is too noisy to judge.
    """
    out = {}
    for z_col, itm_col in Z_PAIRS:
        itm = results[itm_col]
        ok = (itm >= MIN_ITM_PATHS) | (itm == 0)
        out[z_col] = results[z_col].abs().where(ok)
    return pd.DataFrame(out, index=results.index)


def summary_table(results: pd.DataFrame) -> pd.DataFrame:
    """Compact per-case view for printing."""
    ok = results[results["error"] == ""].copy()
    ok["max|z|"] = reliable_abs_z(ok).max(axis=1)
    ok["mart%"] = 100 * ok[["gbm_martingale_pct", "mix_martingale_pct"]].max(axis=1)
    cols = {
        "ticker": "ticker",
        "window": "win",
        "basis": "basis",
        "moneyness": "S0/K",
        "sigma": "sigma",
        "mix_iv": "IV",
        "iv_ratio": "IV/sig",
        "iv_shift": "IV(shift)",
        "iv_shift_ratio": "IVs/sig",
        "delta_bic": "dBIC",
        "n_warnings": "warn",
        "max|z|": "max|z|",
        "mart%": "mart%",
    }
    return ok[list(cols)].rename(columns=cols)


def print_summary(results: pd.DataFrame) -> None:
    errors = results[results["error"] != ""]
    view = summary_table(results)
    with pd.option_context("display.width", 160, "display.max_rows", 200):
        print(view.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    ok = results[results["error"] == ""]
    z = reliable_abs_z(ok)
    skipped = int(z.isna().to_numpy().sum())
    mart = 100 * ok[["gbm_martingale_pct", "mix_martingale_pct"]].to_numpy().max()
    win = ok[ok["basis"] == "window"]
    print()
    print(f"cases: {len(results)}, errors: {len(errors)}")
    print(
        f"max |z| over MC prices: {np.nanmax(z.to_numpy()):.2f}; prices with |z| > 4: "
        f"{int((z > 4).to_numpy().sum())}; rare-event prices skipped "
        f"(1-{MIN_ITM_PATHS - 1} paying paths): {skipped}"
    )
    print(f"max martingale error: {mart:.3f}% of S0")
    print(
        f"window basis IV/sigma: {win['iv_ratio'].min():.3f} to {win['iv_ratio'].max():.3f} "
        f"(old shift method: {win['iv_shift_ratio'].min():.3f} to "
        f"{win['iv_shift_ratio'].max():.3f})"
    )
    for _, e in errors.iterrows():
        print(f"ERROR {e['ticker']} {e['window']} {e['basis']}: {e['error']}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n", type=int, default=N_PATHS)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--bases", nargs="+", default=list(BASES), choices=sorted(STRIKE_BASES))
    parser.add_argument("--out", type=Path, default=OUT_CSV)
    args = parser.parse_args(argv)

    t0 = time.perf_counter()
    results = run_sweep(bases=args.bases, n=args.n, seed=args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.out, index=False, float_format="%.10g")
    print_summary(results)
    print(
        f"\nwrote {args.out.relative_to(ROOT) if args.out.is_relative_to(ROOT) else args.out}"
        f" ({len(results)} rows) in {time.perf_counter() - t0:.1f}s"
    )
    return 1 if (results["error"] != "").any() else 0


if __name__ == "__main__":
    raise SystemExit(main())
