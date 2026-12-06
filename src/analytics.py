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
* ``binned_histogram``  - pre-binned histogram (so the UI never ships raw draws).
* ``terminal_summary`` / ``tail_probabilities`` - summaries of simulated S_T.
* ``benchmark_comparison`` / ``validation_checks`` - MC vs a closed-form benchmark.
* ``martingale_test``   - sampling-noise (z) test of E[e^{-rT} S_T] = S0.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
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
NO_TIME_VALUE_TOL = 1e-9  # as a fraction of max(S0, K)


def implied_volatility(
    price: float, S0: float, K: float, r: float, T: float, kind: str = "call"
) -> float:
    """Black-Scholes implied volatility of a European ``kind`` ("call"/"put") price.

    Solves black_scholes(S0, K, r, sigma, T) = price for sigma with Brent's
    method on [1e-4, 5]. Returns NaN when no root lies in that bracket, e.g.
    when the price is at or below intrinsic value or above the no-arbitrage bound,
    and when the price has no measurable time value (it is indistinguishable
    from the price at sigma = 1e-4, so sigma is not identified).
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
        if f_lo >= -NO_TIME_VALUE_TOL * max(S0, K):
            # The price has (numerically) no time value above the lowest-vol price,
            # e.g. a deep in-the-money option: any small sigma fits, so report NaN
            # instead of the bracket's lower bound.
            return float("nan")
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


# --- histograms ----------------------------------------------------------------

DEFAULT_BINS = 100
MAX_BINS = 200
HISTOGRAM_NORMS = ("density", "probability", "count")


@dataclass(frozen=True, eq=False)
class BinnedHistogram:
    """A histogram computed with NumPy, ready to draw as bars.

    ``heights`` are densities (per unit of x), probabilities or counts, as
    requested. Densities and probabilities are relative to ``n_total``, every
    finite input value, so values outside the edges count against the total:
    with ``norm="density"``, ``sum(heights * widths) == coverage``.
    """

    edges: np.ndarray
    counts: np.ndarray
    heights: np.ndarray
    n_total: int

    @property
    def centers(self) -> np.ndarray:
        return 0.5 * (self.edges[:-1] + self.edges[1:])

    @property
    def widths(self) -> np.ndarray:
        return np.diff(self.edges)

    @property
    def coverage(self) -> float:
        """Share of the input that falls inside the edges."""
        return float(self.counts.sum() / self.n_total) if self.n_total else 0.0


def _finite(x) -> np.ndarray:
    a = np.asarray(x, dtype=float).ravel()
    return a[np.isfinite(a)]


def bin_edges(*samples, bins: int = DEFAULT_BINS, clip: tuple[float, float] = (0.0, 1.0)):
    """Equal-width edges spanning the ``clip`` quantile range of all samples.

    Passing several samples gives common edges, so their histograms can be
    overlaid bar for bar. ``clip=(0.001, 0.999)`` trims extreme draws that
    would otherwise stretch the axis.
    """
    if not 1 <= bins <= MAX_BINS:
        raise ValueError(f"bins must be between 1 and {MAX_BINS}, got {bins}.")
    lo_q, hi_q = clip
    if not 0.0 <= lo_q < hi_q <= 1.0:
        raise ValueError(f"clip must satisfy 0 <= low < high <= 1, got {clip}.")
    arrays = [a for a in (_finite(x) for x in samples) if a.size]
    if not arrays:
        raise ValueError("Need at least one finite value to bin.")
    lo = min(float(np.quantile(a, lo_q)) for a in arrays)
    hi = max(float(np.quantile(a, hi_q)) for a in arrays)
    if hi <= lo:  # constant data: give the single value a unit-wide bin
        pad = 0.5 * max(abs(lo), 1.0) * 1e-3 if lo else 0.5
        lo, hi = lo - pad, hi + pad
    return np.linspace(lo, hi, bins + 1)


def binned_histogram(
    x,
    bins: int = DEFAULT_BINS,
    *,
    edges: np.ndarray | None = None,
    clip: tuple[float, float] = (0.0, 1.0),
    norm: str = "density",
) -> BinnedHistogram:
    """Bin ``x`` with ``np.histogram``; see ``BinnedHistogram`` for ``norm``."""
    if norm not in HISTOGRAM_NORMS:
        raise ValueError(f"norm must be one of {HISTOGRAM_NORMS}, got {norm!r}.")
    a = _finite(x)
    if a.size == 0:
        raise ValueError("Need at least one finite value to bin.")
    edges = bin_edges(a, bins=bins, clip=clip) if edges is None else np.asarray(edges, float)
    if edges.ndim != 1 or edges.size < 2 or edges.size - 1 > MAX_BINS:
        raise ValueError(f"edges must define between 1 and {MAX_BINS} bins.")
    counts, _ = np.histogram(a, bins=edges)
    if norm == "density":
        heights = counts / (a.size * np.diff(edges))
    elif norm == "probability":
        heights = counts / a.size
    else:
        heights = counts.astype(float)
    return BinnedHistogram(edges=edges, counts=counts, heights=heights, n_total=int(a.size))


# --- simulated terminal prices -------------------------------------------------


def forward_price(S0: float, r: float, T: float) -> float:
    """Risk-neutral expected terminal price ``S0 e^{rT}``."""
    return float(S0 * math.exp(r * T))


def terminal_summary(S_T, K: float) -> dict[str, float]:
    """Mean, median, 5th/95th percentiles of S_T and the risk-neutral P(S_T > K)."""
    x = _finite(S_T)
    if x.size == 0:
        raise ValueError("Need at least one simulated price.")
    p05, median, p95 = np.quantile(x, [0.05, 0.50, 0.95])
    return {
        "mean": float(x.mean()),
        "median": float(median),
        "p05": float(p05),
        "p95": float(p95),
        "prob_above_strike": float(np.mean(x > K)),
    }


TAIL_LEVELS: tuple[tuple[str, float], ...] = (("<", 0.8), ("<", 0.6), (">", 1.4))


def tail_probabilities(
    S_T, S0: float, levels: Sequence[tuple[str, float]] = TAIL_LEVELS
) -> dict[str, float]:
    """Share of simulated prices beyond multiples of S0, e.g. ``P(S_T < 0.8·S0)``."""
    x = _finite(S_T)
    if x.size == 0:
        raise ValueError("Need at least one simulated price.")
    out: dict[str, float] = {}
    for op, mult in levels:
        if op == "<":
            prob = np.mean(x < mult * S0)
        elif op == ">":
            prob = np.mean(x > mult * S0)
        else:
            raise ValueError(f"Tail operator must be '<' or '>', got {op!r}.")
        out[f"P(S_T {op} {mult:g}·S0)"] = float(prob)
    return out


def zero_payoff_share(payoffs) -> float:
    """Share of paths whose payoff is exactly zero (the option expires worthless)."""
    x = _finite(payoffs)
    return float(np.mean(x == 0.0)) if x.size else float("nan")


# --- Monte Carlo vs benchmark --------------------------------------------------

BENCHMARK_COLUMNS = [
    "option",
    "mc_price",
    "std_error",
    "ci_low",
    "ci_high",
    "benchmark",
    "error",
    "z_score",
]


def benchmark_comparison(estimates: Mapping[str, tuple[MCEstimate, float]]) -> pd.DataFrame:
    """One row per option: MC price, SE, CI, benchmark, MC - benchmark, and
    (MC - benchmark) / SE. The z-score is NaN when the SE is zero.
    """
    rows = []
    for option, (est, bench) in estimates.items():
        err = est.price - bench
        rows.append(
            {
                "option": option,
                "mc_price": est.price,
                "std_error": est.std_error,
                "ci_low": est.ci_low,
                "ci_high": est.ci_high,
                "benchmark": float(bench),
                "error": err,
                "z_score": err / est.std_error if est.std_error > 0 else float("nan"),
            }
        )
    return pd.DataFrame(rows, columns=BENCHMARK_COLUMNS)


MARTINGALE_Z_MAX = 3.0  # parity and martingale checks pass when |z| <= 3
# Benchmark vs a zero-width CI, as a fraction of S0. When no path pays off, a
# closed form below ~1/N of resolution (e.g. $1e-5 on a $200 stock) is expected.
ZERO_VARIANCE_ABS_TOL = 1e-6
FORWARD_REL_TOL = 1e-10  # analytic E[S_T] vs S0 e^{rT}: equal up to rounding


@dataclass(frozen=True)
class MartingaleTest:
    """Is e^{-rT} mean(S_T) = S0 up to Monte Carlo noise?

    ``std_error`` is SE_M = std(e^{-rT} S_T, ddof=1) / sqrt(N) and
    ``z = (e^{-rT} mean(S_T) - S0) / SE_M``. The MC put-call parity gap equals
    ``error`` identically (C - P = e^{-rT}(mean S_T - K)), so the same z tests both.
    """

    discounted_mean: float
    S0: float
    std_error: float
    n: int
    z_max: float = MARTINGALE_Z_MAX

    @property
    def error(self) -> float:
        """e^{-rT} mean(S_T) - S0 (signed)."""
        return self.discounted_mean - self.S0

    @property
    def pct(self) -> float:
        """|error| as a fraction of S0."""
        return abs(self.error) / self.S0

    @property
    def z(self) -> float:
        """error / SE_M; 0 or +/-inf when SE_M is zero."""
        if self.std_error > 0:
            return self.error / self.std_error
        return 0.0 if self.error == 0 else math.copysign(math.inf, self.error)

    @property
    def passed(self) -> bool:
        return abs(self.z) <= self.z_max


def martingale_test(
    S_T, r: float, T: float, S0: float, z_max: float = MARTINGALE_Z_MAX
) -> MartingaleTest:
    """Sampling-noise test of the risk-neutral martingale condition E[e^{-rT} S_T] = S0."""
    x = math.exp(-r * T) * _as_payoff_array(S_T)
    return MartingaleTest(
        discounted_mean=float(x.mean()),
        S0=float(S0),
        std_error=float(x.std(ddof=1) / math.sqrt(x.size)),
        n=int(x.size),
        z_max=z_max,
    )


@dataclass(frozen=True)
class Check:
    """One pass/fail validation check with a human-readable detail line."""

    label: str
    passed: bool
    detail: str


def _signed_money(x: float) -> str:
    return f"{'-' if x < 0 else '+'}${abs(x):,.4f}"


def _ci_check(kind: str, est: MCEstimate, bench: float, name: str, S0: float) -> Check:
    label = f"{name} {kind} price inside the {est.conf:.0%} CI"
    if est.std_error == 0.0:
        gap = abs(bench - est.price)
        return Check(
            label,
            gap <= ZERO_VARIANCE_ABS_TOL * max(S0, 1.0),
            f"every simulated {kind} payoff is identical, so the CI has zero width at "
            f"${est.price:,.4f}; {name} gives ${bench:,.4f} (difference ${gap:.2g})",
        )
    return Check(
        label,
        est.contains(bench),
        f"${bench:,.4f} vs CI [${est.ci_low:,.4f}, ${est.ci_high:,.4f}]",
    )


def noise_verdict(test: MartingaleTest) -> str:
    """'error $x (y% of S0), z = z, within/outside Monte Carlo noise'."""
    where = "within" if test.passed else "outside"
    return (
        f"error {_signed_money(test.error)} ({test.pct:.3%} of S0), z = {test.z:+.2f}, "
        f"{where} Monte Carlo noise"
    )


def validation_checks(
    call: MCEstimate,
    put: MCEstimate,
    bench_call: float,
    bench_put: float,
    martingale: MartingaleTest,
    mc_parity_gap: float,
    benchmark_name: str = "Black-Scholes",
) -> list[Check]:
    """Benchmark inside each CI, put-call parity and the martingale condition.

    Parity and martingale are sampling-noise tests: each passes when
    |z| <= ``martingale.z_max`` with z = (e^{-rT} mean(S_T) - S0) / SE_M.
    The MC parity gap C - P - (S0 - K e^{-rT}) equals the martingale error
    identically, so both use the same z.
    """
    S0 = martingale.S0
    verdict = noise_verdict(martingale)
    rule = f"pass if |z| ≤ {martingale.z_max:g}, SE = ${martingale.std_error:,.4f}"
    return [
        _ci_check("call", call, bench_call, benchmark_name, S0),
        _ci_check("put", put, bench_put, benchmark_name, S0),
        Check(
            "Put-call parity",
            martingale.passed,
            f"C − P − (S0 − K·e^(−rT)) = {_signed_money(mc_parity_gap)}: {verdict} ({rule})",
        ),
        Check(
            "Martingale check",
            martingale.passed,
            f"e^(−rT)·mean(S_T) = ${martingale.discounted_mean:,.4f} vs S0 = ${S0:,.4f}: "
            f"{verdict} ({rule})",
        ),
    ]


PARITY_NOTE = (
    "The Monte Carlo parity gap equals the martingale error exactly, because "
    "C − P = e^(−rT)·(mean S_T − K), so both checks use the same z."
)


def analytic_forward_check(expected_st: float, S0: float, r: float, T: float) -> Check:
    """Exact check that the model's analytic E[S_T] equals the forward S0 e^{rT}."""
    fwd = forward_price(S0, r, T)
    rel = abs(expected_st - fwd) / fwd
    return Check(
        "Analytic forward (exact)",
        rel <= FORWARD_REL_TOL,
        f"model E[S_T] = ${expected_st:,.6f} vs S0·e^(rT) = ${fwd:,.6f} "
        f"(relative difference {rel:.1e}): the model is exactly risk-neutral, "
        "so only the Monte Carlo estimate above is noisy",
    )
