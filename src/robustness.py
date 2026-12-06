"""Summaries of the robustness sweep (``scripts/sweep.py`` -> ``docs/sweep_results.csv``).

Shared by the sweep script, its tests and the Methodology tab, so every place
that quotes a sweep number reads it from the results rather than hard-coding it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src.analytics import MARTINGALE_Z_MAX  # same pass threshold as the app

RESULTS_CSV = Path(__file__).resolve().parent.parent / "docs" / "sweep_results.csv"
MIN_ITM_PATHS = 100  # fewer in-the-money paths than this: the CLT standard error is unreliable
Z_PAIRS: tuple[tuple[str, str], ...] = (
    ("z_gbm_call", "itm_gbm_call"),
    ("z_gbm_put", "itm_gbm_put"),
    ("z_mix_call", "itm_mix_call"),
    ("z_mix_put", "itm_mix_put"),
)
WINDOW_ORDER = ("1y", "2y", "5y")
MARTINGALE_Z_COLUMNS = ("gbm_martingale_z", "mix_martingale_z")
MARTINGALE_PCT_COLUMNS = ("gbm_martingale_pct", "mix_martingale_pct")


def load_results(path: Path = RESULTS_CSV) -> pd.DataFrame:
    """Read the sweep CSV; a missing ``error`` value means the case ran cleanly."""
    df = pd.read_csv(path, dtype={"error": object, "warnings": object})
    for col in ("error", "warnings"):
        values = df[col] if col in df else pd.Series(None, index=df.index, dtype=object)
        df[col] = values.fillna("").astype(str)
    return df


def reliable_abs_z(results: pd.DataFrame) -> pd.DataFrame:
    """|z| per price, NaN where the z-score is not meaningful.

    A z-score needs the CLT standard error to be trustworthy, so it is kept
    when at least ``MIN_ITM_PATHS`` paths pay off, or when no path pays off
    (zero SE, where the price is compared directly). With 1 to 99 paying
    paths, a rare event, SE itself is too noisy to judge.
    """
    out = {}
    for z_col, itm_col in Z_PAIRS:
        itm = results[itm_col]
        ok = (itm >= MIN_ITM_PATHS) | (itm == 0)
        out[z_col] = results[z_col].abs().where(ok)
    return pd.DataFrame(out, index=results.index)


@dataclass(frozen=True)
class SweepSummary:
    n_cases: int
    n_errors: int
    max_abs_z: float
    n_z_over_4: int
    n_z_skipped: int
    max_martingale_pct: float  # as a fraction of S0
    max_martingale_abs_z: float  # (e^{-rT} mean S_T - S0) / SE_M, GBM and mixture
    n_martingale_fail: int  # cases x models with |z| > MARTINGALE_Z_MAX
    iv_ratio_range: tuple[float, float]  # window basis, default drift method
    iv_shift_ratio_range: tuple[float, float]  # window basis, common-shift method
    n_tickers: int


def summarize(results: pd.DataFrame) -> SweepSummary:
    ok = results[results["error"] == ""]
    z = reliable_abs_z(ok).to_numpy(dtype=float)
    win = ok[ok["basis"] == "window"]
    mart = ok[list(MARTINGALE_PCT_COLUMNS)].to_numpy(dtype=float)
    mart_z = ok[list(MARTINGALE_Z_COLUMNS)].abs().to_numpy(dtype=float)
    return SweepSummary(
        n_cases=len(results),
        n_errors=int((results["error"] != "").sum()),
        max_abs_z=float(np.nanmax(z)) if np.isfinite(z).any() else math.nan,
        n_z_over_4=int(np.nansum(z > 4)),
        n_z_skipped=int(np.isnan(z).sum()),
        max_martingale_pct=float(np.nanmax(mart)) if mart.size else math.nan,
        max_martingale_abs_z=float(np.nanmax(mart_z)) if mart_z.size else math.nan,
        n_martingale_fail=int(np.nansum(mart_z > MARTINGALE_Z_MAX)),
        iv_ratio_range=(float(win["iv_ratio"].min()), float(win["iv_ratio"].max())),
        iv_shift_ratio_range=(
            float(win["iv_shift_ratio"].min()),
            float(win["iv_shift_ratio"].max()),
        ),
        n_tickers=int(results["ticker"].nunique()),
    )


def case(results: pd.DataFrame, ticker: str, window: str, basis: str = "window") -> pd.Series:
    """The single row for one ticker / window / basis."""
    rows = results[
        (results["ticker"] == ticker) & (results["window"] == window) & (results["basis"] == basis)
    ]
    if len(rows) != 1:
        raise KeyError(f"No unique sweep case for {ticker} {window} {basis}.")
    return rows.iloc[0]


def iv_ratio_grid(results: pd.DataFrame, basis: str = "window") -> pd.DataFrame:
    """Ticker x window grid of 'IV/sigma (common-shift IV/sigma)' strings."""
    sub = results[(results["basis"] == basis) & (results["error"] == "")]
    tickers = list(dict.fromkeys(sub["ticker"]))
    windows = [w for w in WINDOW_ORDER if w in set(sub["window"])]
    grid = pd.DataFrame(index=pd.Index(tickers, name="Ticker"), columns=windows, dtype=object)
    for _, row in sub.iterrows():
        new, old = row["iv_ratio"], row["iv_shift_ratio"]
        grid.loc[row["ticker"], row["window"]] = (
            f"{new:.2f} ({old:.2f})" if pd.notna(new) and pd.notna(old) else "n/a"
        )
    return grid


def worst_martingale_case(results: pd.DataFrame, by: str = "z") -> pd.Series:
    """The successful case with the largest martingale error (GBM or mixture).

    ``by="z"`` (default) ranks by |z|, the sampling-noise measure the app uses;
    ``by="pct"`` ranks by the error as a fraction of S0. The returned row gains
    ``martingale_pct`` and ``martingale_z`` for the model that is worse on the
    chosen measure, and ``martingale_model`` ("GBM" or "Mixture").
    """
    if by not in ("z", "pct"):
        raise ValueError(f"by must be 'z' or 'pct', got {by!r}.")
    ok = results[results["error"] == ""]
    z = ok[list(MARTINGALE_Z_COLUMNS)].abs().to_numpy(dtype=float)
    pct = ok[list(MARTINGALE_PCT_COLUMNS)].to_numpy(dtype=float)
    score = z if by == "z" else pct
    i, j = np.unravel_index(int(np.nanargmax(score)), score.shape)
    row = ok.iloc[i].copy()
    row["martingale_model"] = ("GBM", "Mixture")[j]
    row["martingale_pct"] = float(pct[i, j])
    row["martingale_z"] = float(ok.iloc[i][MARTINGALE_Z_COLUMNS[j]])
    return row
