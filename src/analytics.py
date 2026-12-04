"""Pricing analytics shared by every Monte Carlo engine.

Everything here is model-agnostic: the functions take an array of
*discounted* payoffs (one per simulated path) and know nothing about how the
paths were generated, so the GBM and normal-mixture engines both reuse them.

* ``black_scholes``     - closed-form European call/put benchmark.
* ``implied_volatility`` - Black-Scholes implied vol of a call or put price.
* ``mc_estimate``       - price, standard error and confidence interval.
* ``parity_gap``        - put-call parity residual C - P - (S0 - K e^{-rT}).
* ``convergence_path``  - running estimate and CI at log-spaced sample sizes.
* ``convergence_table`` - estimate/CI at fixed sample sizes using the first n draws.
* ``return_summary``    - descriptive statistics of daily log returns.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.stats import kurtosis, norm, skew

CONVERGENCE_COLUMNS = ["n", "estimate", "std_error", "ci_low", "ci_high"]
DEFAULT_TABLE_SIZES = (1_000, 5_000, 10_000, 50_000, 100_000)


def _z_value(conf: float) -> float:
    """Two-sided normal critical value, e.g. 1.96 for ``conf=0.95``."""
    if not 0.0 < conf < 1.0:
        raise ValueError(f"Confidence level must be strictly between 0 and 1, got {conf}.")
    return float(norm.ppf(1.0 - (1.0 - conf) / 2.0))


def _as_payoff_array(discounted_payoffs) -> np.ndarray:
    x = np.asarray(discounted_payoffs, dtype=float).ravel()
    if x.size < 2:
        raise ValueError("Need at least 2 simulated payoffs to estimate a standard error.")
    if not np.isfinite(x).all():
        raise ValueError("Payoffs contain NaN or infinite values.")
    return x


# --- Black-Scholes -----------------------------------------------------------


def black_scholes(S0: float, K: float, r: float, sigma: float, T: float) -> tuple[float, float]:
    """European call and put prices under Black-Scholes (no dividends).

    d1 = [ln(S0/K) + (r + sigma^2/2) T] / (sigma sqrt(T)),  d2 = d1 - sigma sqrt(T)
    C  = S0 N(d1) - K e^{-rT} N(d2)
    P  = K e^{-rT} N(-d2) - S0 N(-d1)
    """
    if S0 <= 0 or K <= 0:
        raise ValueError("S0 and K must be positive.")
    if sigma <= 0 or T <= 0:
        raise ValueError("sigma and T must be positive.")
    sqrt_t = math.sqrt(T)
    d1 = (math.log(S0 / K) + (r + 0.5 * sigma**2) * T) / (sigma * sqrt_t)
    d2 = d1 - sigma * sqrt_t
    disc_k = K * math.exp(-r * T)
    call = S0 * norm.cdf(d1) - disc_k * norm.cdf(d2)
    put = disc_k * norm.cdf(-d2) - S0 * norm.cdf(-d1)
    return float(call), float(put)


IV_BOUNDS = (1e-4, 5.0)


def implied_volatility(
    price: float, S0: float, K: float, r: float, T: float, kind: str = "call"
) -> float:
    """Black-Scholes implied volatility of a European ``kind`` ("call"/"put") price.

    Solves black_scholes(S0, K, r, sigma, T) = price for sigma with Brent's
    method on [1e-4, 5]. Returns NaN when no root lies in that bracket, e.g.
    when the price is at or below intrinsic value or above the no-arbitrage bound.
    """
    if kind not in ("call", "put"):
        raise ValueError(f"kind must be 'call' or 'put', got {kind!r}.")
    if not math.isfinite(price):
        return float("nan")
    idx = 0 if kind == "call" else 1
    lo, hi = IV_BOUNDS

    def objective(sigma: float) -> float:
        return black_scholes(S0, K, r, sigma, T)[idx] - price

    try:
        f_lo, f_hi = objective(lo), objective(hi)
        if f_lo == 0.0:
            return lo
        if f_lo * f_hi > 0:
            return float("nan")
        return float(brentq(objective, lo, hi, xtol=1e-12, rtol=1e-12, maxiter=500))
    except (ValueError, RuntimeError):
        return float("nan")


def parity_gap(call: float, put: float, S0: float, K: float, r: float, T: float) -> float:
    """Put-call parity residual ``C - P - (S0 - K e^{-rT})``; zero when parity holds."""
    return float(call - put - (S0 - K * math.exp(-r * T)))


# --- Monte Carlo estimate ----------------------------------------------------


@dataclass(frozen=True)
class MCEstimate:
    """A Monte Carlo price with its standard error and confidence interval."""

    price: float
    std_error: float
    ci_low: float
    ci_high: float
    n: int
    conf: float

    @property
    def ci_width(self) -> float:
        return self.ci_high - self.ci_low

    def contains(self, value: float) -> bool:
        """True if ``value`` lies inside the confidence interval."""
        return self.ci_low <= value <= self.ci_high


def mc_estimate(discounted_payoffs, conf: float = 0.95) -> MCEstimate:
    """Mean of discounted payoffs with SE = s / sqrt(n) and a normal CI.

    s is the sample std (ddof=1) and the CI is price +/- z * SE with
    z = Phi^-1(1 - (1 - conf) / 2).
    """
    z = _z_value(conf)
    x = _as_payoff_array(discounted_payoffs)
    n = x.size
    price = float(x.mean())
    se = float(x.std(ddof=1) / math.sqrt(n))
    return MCEstimate(
        price=price,
        std_error=se,
        ci_low=price - z * se,
        ci_high=price + z * se,
        n=n,
        conf=conf,
    )


# --- convergence -------------------------------------------------------------


def convergence_path(discounted_payoffs, n_points: int = 200, conf: float = 0.95) -> pd.DataFrame:
    """Running MC estimate at about ``n_points`` log-spaced sample sizes from 100 to N.

    Uses cumulative sums of x and x^2, so the cost is O(N) however many points
    are requested. Data are shifted by the full-sample mean before squaring,
    which leaves the variance unchanged and avoids catastrophic cancellation.
    Columns: n, estimate, std_error, ci_low, ci_high.
    """
    if n_points < 2:
        raise ValueError("n_points must be at least 2.")
    z = _z_value(conf)
    x = _as_payoff_array(discounted_payoffs)
    total = x.size

    first = max(2, min(100, total))
    sizes = np.unique(np.round(np.geomspace(first, total, n_points)).astype(np.int64))
    sizes = sizes[(sizes >= 2) & (sizes <= total)]

    shift = x.mean()
    d = x - shift
    cs1 = np.cumsum(d)
    cs2 = np.cumsum(d * d)
    s1 = cs1[sizes - 1]
    s2 = cs2[sizes - 1]
    nf = sizes.astype(float)
    mean_d = s1 / nf
    var = np.clip((s2 - nf * mean_d**2) / (nf - 1.0), 0.0, None)
    se = np.sqrt(var / nf)
    estimate = mean_d + shift

    return pd.DataFrame(
        {
            "n": sizes,
            "estimate": estimate,
            "std_error": se,
            "ci_low": estimate - z * se,
            "ci_high": estimate + z * se,
        }
    )


def convergence_table(
    discounted_payoffs,
    sizes: Iterable[int] = DEFAULT_TABLE_SIZES,
    benchmark: float | None = None,
    conf: float = 0.95,
) -> pd.DataFrame:
    """Estimate, SE and CI using the FIRST n draws for each n in ``sizes``.

    Sizes larger than the number of draws are skipped. Columns: n, estimate,
    std_error, ci_low, ci_high, ci_width, and abs_error_vs_benchmark when a
    benchmark (e.g. the Black-Scholes price) is given.
    """
    x = _as_payoff_array(discounted_payoffs)
    columns = [*CONVERGENCE_COLUMNS, "ci_width"]
    if benchmark is not None:
        columns.append("abs_error_vs_benchmark")

    rows = []
    for n in sizes:
        n = int(n)
        if n < 2 or n > x.size:
            continue
        est = mc_estimate(x[:n], conf=conf)
        row = {
            "n": n,
            "estimate": est.price,
            "std_error": est.std_error,
            "ci_low": est.ci_low,
            "ci_high": est.ci_high,
            "ci_width": est.ci_width,
        }
        if benchmark is not None:
            row["abs_error_vs_benchmark"] = abs(est.price - benchmark)
        rows.append(row)
    return pd.DataFrame(rows, columns=columns)


# --- descriptive statistics ----------------------------------------------------


def return_summary(returns) -> pd.DataFrame:
    """Descriptive statistics of daily log returns as a two-column frame.

    Rows: count, mean, std (ddof=1), skewness, excess kurtosis (Fisher, so a
    normal distribution scores 0), min, max. Skewness and kurtosis use
    ``scipy.stats`` with ``bias=False``.
    """
    x = np.asarray(returns, dtype=float).ravel()
    x = x[np.isfinite(x)]
    if x.size < 4:
        raise ValueError("Need at least 4 returns for summary statistics.")
    stats = {
        "Count": float(x.size),
        "Mean": float(x.mean()),
        "Std dev": float(x.std(ddof=1)),
        "Skewness": float(skew(x, bias=False)),
        "Excess kurtosis": float(kurtosis(x, fisher=True, bias=False)),
        "Min": float(x.min()),
        "Max": float(x.max()),
    }
    return pd.DataFrame({"Statistic": list(stats), "Value": list(stats.values())})
