"""Component III: two-component normal mixture Monte Carlo pricer.

Method (see README, "Component III"):

1. **Fit.** A 2-component Gaussian mixture is fitted to the *daily* log returns
   of the selected window (``sklearn.mixture.GaussianMixture``, full covariance,
   ``n_init=10``, EM tolerance 1e-8). Components are ordered by std ascending: component 1 is the
   calm regime, component 2 the turbulent one. A 1-component fit is also made
   so the two BICs can be compared.
2. **Horizon scaling (regime-mixture assumption).** With D = 252 T trading
   days, the terminal log return X = ln(S_T / S0) is modelled as
   sum_i p_i N(m_i D, s_i^2 D): each simulated path stays in one regime for
   the whole horizon. This keeps the mixture shape (fat tails, skew) at the
   option horizon instead of letting it average out, as it would if a regime
   were redrawn every day.
3. **Risk-neutral drift** (``drift_method``). The historical regime means
   m_i are used only to *fit* the mixture, never to price it, just as GBM
   replaces the historical drift with r:

   * ``"equal"`` (default, "per-regime martingale"): mu_i = r T - v_i^2 / 2
     for each component, so every regime has forward S0 e^{rT} and the
     mixture is risk-neutral exactly. Only the weights and regime vols carry
     over from the fit: the terminal distribution is a variance mixture.
   * ``"shift"`` ("common shift"): both means are shifted by one constant
     c = r T - log(sum_i p_i exp(m_i D + s_i^2 D / 2)). The mixture is still
     risk-neutral, but the *historical* drift spread (m_2 - m_1) D survives,
     and it grows with T. For a stock whose turbulent regime had a large
     daily mean (TSLA 2023-24: +0.89%/day) the regimes end up far apart and
     the terminal distribution becomes two-humped, so a historical drift
     estimate, notoriously noisy, ends up driving the option price.
4. **Monte Carlo.** The standard normals Z are the *same* draws GBM uses
   (common random numbers). Regime labels come from an independent stream,
   ``default_rng(seed + 1)``: label = 2 if U > p_1 else 1. Then
   X = mu_label + v_label Z and S_T = S0 exp(X).
5. **Closed form.** A mixture of lognormals prices as the p-weighted sum of
   Black-Scholes-type terms, one per component (``mixture_closed_form``).
6. **Implied vol.** The BS implied vol of the closed-form prices shows how the
   mixture differs from a single-sigma GBM.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.special import logsumexp
from scipy.stats import norm
from sklearn.mixture import GaussianMixture

from src.analytics import (
    MartingaleTest,
    MCEstimate,
    implied_volatility,
    martingale_test,
    mc_estimate,
    parity_gap,
    tail_probabilities,
)
from src.data import DataSource, load_prices
from src.gbm import (
    DEFAULT_N_PATHS,
    DEFAULT_SEED,
    GBMResult,
    compute_payoffs,
    discount,
    generate_standard_normals,
)
from src.params import TRADING_DAYS, PricingInputs, log_returns

MIN_RETURNS = 10
MIN_WEIGHT = 0.02
REGIME_NAMES = ("Calm", "Turbulent")
N_INIT = 10
EM_TOL = 1e-8
EM_MAX_ITER = 2_000

PriceLoader = Callable[..., tuple[pd.DataFrame, DataSource]]


# --- step 1: fit -------------------------------------------------------------


@dataclass(frozen=True)
class MixtureFit:
    """Fitted daily-return mixture, components ordered calm (1) then turbulent (2).

    ``log_likelihood`` is the total log-likelihood of the 2-component fit;
    ``bic_1`` / ``bic_2`` are the BICs of the 1- and 2-component fits (lower is
    better). All are in the units of the raw daily log returns.
    """

    weights: tuple[float, float]
    means_daily: tuple[float, float]
    stds_daily: tuple[float, float]
    converged: bool
    log_likelihood: float
    bic_1: float
    bic_2: float
    n_obs: int

    @property
    def bic_prefers_mixture(self) -> bool:
        return self.bic_2 < self.bic_1

    @property
    def delta_bic(self) -> float:
        """BIC(1) - BIC(2): positive favours the mixture; > 10 is strong evidence."""
        return self.bic_1 - self.bic_2

    @property
    def annual_vols(self) -> tuple[float, float]:
        """Component daily stds annualised with sqrt(252)."""
        return tuple(s * math.sqrt(TRADING_DAYS) for s in self.stds_daily)

    def pdf(self, x) -> np.ndarray:
        """Fitted daily log-return density sum_i p_i phi(x; m_i, s_i)."""
        x = np.asarray(x, dtype=float)
        return sum(
            p * norm.pdf(x, loc=m, scale=s)
            for p, m, s in zip(self.weights, self.means_daily, self.stds_daily, strict=True)
        )

    def component_pdfs(self, x) -> list[np.ndarray]:
        """Weighted density of each component, p_i phi(x; m_i, s_i)."""
        x = np.asarray(x, dtype=float)
        return [
            p * norm.pdf(x, loc=m, scale=s)
            for p, m, s in zip(self.weights, self.means_daily, self.stds_daily, strict=True)
        ]


def fit_mixture(returns, seed: int | None = DEFAULT_SEED) -> MixtureFit:
    """Fit 1- and 2-component Gaussian mixtures to daily log returns.

    Returns are standardised before fitting and the parameters are mapped back
    afterwards. The model is identical, but sklearn's fixed ``reg_covar`` (1e-6,
    added to each variance) is then negligible instead of about 1% of a typical
    daily variance. Log-likelihood and BIC are converted back to the raw scale.

    EM runs to ``tol=1e-8`` (sklearn's default is 1e-3, on the change in mean
    log-likelihood per sample). With overlapping components, EM moves slowly
    along the weight direction, and the default tolerance stops it after about
    10 iterations, well short of the maximum: on 50,000 draws from
    0.8 N(0.0005, 0.01) + 0.2 N(-0.002, 0.03) it returned weights (0.71, 0.29).
    """
    x = np.asarray(returns, dtype=float).ravel()
    x = x[np.isfinite(x)]
    n = x.size
    if n < MIN_RETURNS:
        raise ValueError(f"Need at least {MIN_RETURNS} returns to fit a mixture, got {n}.")
    loc = float(x.mean())
    scale = float(x.std())
    if not scale > 0:
        raise ValueError("Returns have zero variance; cannot fit a mixture.")
    z = ((x - loc) / scale).reshape(-1, 1)

    common = {"covariance_type": "full", "tol": EM_TOL, "max_iter": EM_MAX_ITER}
    gm1 = GaussianMixture(n_components=1, random_state=seed, **common).fit(z)
    gm2 = GaussianMixture(n_components=2, n_init=N_INIT, random_state=seed, **common).fit(z)

    weights = gm2.weights_
    means = loc + scale * gm2.means_[:, 0]
    stds = scale * np.sqrt(gm2.covariances_[:, 0, 0])
    order = np.argsort(stds, kind="stable")

    # Change of variables x = loc + scale * z: log f_x = log f_z - log(scale).
    log_jac = n * math.log(scale)
    return MixtureFit(
        weights=tuple(float(v) for v in weights[order]),
        means_daily=tuple(float(v) for v in means[order]),
        stds_daily=tuple(float(v) for v in stds[order]),
        converged=bool(gm2.converged_),
        log_likelihood=float(gm2.score(z) * n - log_jac),
        bic_1=float(gm1.bic(z) + 2 * log_jac),
        bic_2=float(gm2.bic(z) + 2 * log_jac),
        n_obs=n,
    )


# --- steps 2-3: horizon scaling and risk-neutral drift -------------------------


DRIFT_METHODS: dict[str, str] = {
    "equal": "Per-regime martingale (recommended)",
    "shift": "Common shift (keeps historical regime drift spread)",
}
DEFAULT_DRIFT_METHOD = "equal"


def _check_drift_method(method: str) -> str:
    if method not in DRIFT_METHODS:
        raise ValueError(f"drift_method must be one of {list(DRIFT_METHODS)}, got {method!r}.")
    return method


@dataclass(frozen=True)
class RNMixture:
    """Risk-neutral mixture for X = ln(S_T / S0): sum_i weights_i N(means_i, stds_i^2).

    ``drift_adjustments`` are mu_i - m_i D, how far each historical horizon
    mean was moved to make the mixture risk-neutral (both equal ``shift_c``
    under ``"shift"``). ``shift_c`` is NaN under ``"equal"``, where there is
    no common shift.
    """

    weights: tuple[float, float]
    means: tuple[float, float]
    stds: tuple[float, float]
    shift_c: float
    D: float
    drift_method: str = DEFAULT_DRIFT_METHOD
    drift_adjustments: tuple[float, float] = (float("nan"), float("nan"))

    def forwards(self, S0: float) -> tuple[float, float]:
        """Each regime's forward S0 exp(mu_i + v_i^2 / 2)."""
        return tuple(
            float(S0 * math.exp(mu + 0.5 * v**2))
            for mu, v in zip(self.means, self.stds, strict=True)
        )

    @property
    def mean_spread(self) -> float:
        """|mu_1 - mu_2|, the gap between the regime log-means at the horizon."""
        return abs(self.means[0] - self.means[1])


def risk_neutral_params(
    fit: MixtureFit,
    r: float,
    T: float,
    trading_days: int = TRADING_DAYS,
    drift_method: str = DEFAULT_DRIFT_METHOD,
) -> RNMixture:
    """Scale the daily fit to horizon T and make it risk-neutral.

    D = trading_days * T,  v_i = s_i sqrt(D)

    * ``"equal"`` (default): mu_i = r T - v_i^2 / 2. Each regime is a
      risk-neutral lognormal on its own (forward S0 e^{rT}), so pricing does
      not depend on the historical means, which are poorly estimated and,
      scaled by D, can dominate the shape of the distribution.
    * ``"shift"``: c = r T - log(sum_i p_i exp(m_i D + s_i^2 D / 2)) (via
      logsumexp) and mu_i = m_i D + c, keeping the historical drift spread.

    Either way E[S_T] = S0 sum_i p_i exp(mu_i + v_i^2 / 2) = S0 exp(r T).
    """
    _check_drift_method(drift_method)
    if T <= 0:
        raise ValueError("T must be positive.")
    D = float(trading_days * T)
    p = np.asarray(fit.weights, dtype=float)
    m = np.asarray(fit.means_daily, dtype=float)
    s = np.asarray(fit.stds_daily, dtype=float)
    v = s * math.sqrt(D)
    if drift_method == "equal":
        c = float("nan")
        mu = r * T - 0.5 * v**2
    else:
        c = r * T - float(logsumexp(m * D + 0.5 * s**2 * D, b=p))
        mu = m * D + c
    return RNMixture(
        weights=tuple(float(w) for w in p),
        means=tuple(float(x) for x in mu),
        stds=tuple(float(x) for x in v),
        shift_c=c,
        D=D,
        drift_method=drift_method,
        drift_adjustments=tuple(float(x) for x in mu - m * D),
    )


def expected_terminal_price(S0: float, rn: RNMixture) -> float:
    """Analytic E[S_T] = S0 sum_i p_i exp(mu_i + v_i^2 / 2) (equals S0 e^{rT})."""
    p = np.asarray(rn.weights, dtype=float)
    mu = np.asarray(rn.means, dtype=float)
    v = np.asarray(rn.stds, dtype=float)
    return float(S0 * math.exp(logsumexp(mu + 0.5 * v**2, b=p)))


# --- step 5: closed form -----------------------------------------------------


def mixture_closed_form(
    S0: float, K: float, r: float, T: float, rn: RNMixture
) -> tuple[float, float]:
    """Exact European call/put under the lognormal-mixture terminal distribution.

    F_i  = S0 exp(mu_i + v_i^2 / 2)
    d1_i = (ln(F_i / K) + v_i^2 / 2) / v_i,  d2_i = d1_i - v_i
    C = e^{-rT} sum_i p_i [F_i N(d1_i) - K N(d2_i)]
    P = e^{-rT} sum_i p_i [K N(-d2_i) - F_i N(-d1_i)]
    """
    if S0 <= 0 or K <= 0:
        raise ValueError("S0 and K must be positive.")
    p = np.asarray(rn.weights, dtype=float)
    mu = np.asarray(rn.means, dtype=float)
    v = np.asarray(rn.stds, dtype=float)
    if (v <= 0).any():
        raise ValueError("Component standard deviations must be positive.")
    F = S0 * np.exp(mu + 0.5 * v**2)
    d1 = (np.log(F / K) + 0.5 * v**2) / v
    d2 = d1 - v
    df = math.exp(-r * T)
    call = df * float(np.sum(p * (F * norm.cdf(d1) - K * norm.cdf(d2))))
    put = df * float(np.sum(p * (K * norm.cdf(-d2) - F * norm.cdf(-d1))))
    return call, put


# --- step 4: simulation ------------------------------------------------------


def draw_regime_labels(n: int, p1: float, seed: int | None = DEFAULT_SEED) -> np.ndarray:
    """Regime label per path from ``default_rng(seed + 1)``: 2 if U > p_1 else 1."""
    rng = np.random.default_rng(None if seed is None else seed + 1)
    u = rng.random(int(n))
    return np.where(u > p1, 2, 1).astype(np.int8)


def simulate_mixture_terminal_prices(
    S0: float, rn: RNMixture, Z: np.ndarray, labels: np.ndarray
) -> np.ndarray:
    """S_T = S0 exp(mu_label + v_label Z), with labels in {1, 2}."""
    Z = np.asarray(Z, dtype=float)
    labels = np.asarray(labels)
    if Z.shape != labels.shape:
        raise ValueError("Z and labels must have the same shape.")
    if not np.isin(labels, (1, 2)).all():
        raise ValueError("Regime labels must be 1 or 2.")
    idx = labels.astype(np.intp) - 1
    mu = np.asarray(rn.means, dtype=float)[idx]
    v = np.asarray(rn.stds, dtype=float)[idx]
    return S0 * np.exp(mu + v * Z)


# --- full pricing run --------------------------------------------------------


@dataclass(frozen=True, eq=False)
class MixtureResult:
    """Output of a mixture Monte Carlo run with the closed-form benchmark.

    Errors are MC minus closed form (signed). As with GBM, the MC parity gap
    equals ``martingale_error`` identically, because C - P = e^{-rT}(mean S_T - K),
    and ``martingale`` tests it against Monte Carlo noise. ``expected_ST`` is the
    model's analytic E[S_T], equal to S0 e^{rT} under both drift methods.
    """

    fit: MixtureFit
    rn: RNMixture
    n: int
    seed: int | None
    Z: np.ndarray
    labels: np.ndarray
    S_T: np.ndarray
    call_payoff: np.ndarray
    put_payoff: np.ndarray
    discounted_call_payoffs: np.ndarray
    discounted_put_payoffs: np.ndarray
    call: MCEstimate
    put: MCEstimate
    cf_call: float
    cf_put: float
    call_error_vs_cf: float
    put_error_vs_cf: float
    mc_parity_gap: float
    discounted_mean_ST: float
    martingale_error: float
    martingale: MartingaleTest
    expected_ST: float
    regime_fraction: float
    implied_vol_call: float
    implied_vol_put: float
    drift_method: str = DEFAULT_DRIFT_METHOD
    warnings: list[str] = field(default_factory=list)


def _collect_warnings(
    fit: MixtureFit,
    rn: RNMixture,
    call_payoff: np.ndarray,
    put_payoff: np.ndarray,
    iv_call: float,
    iv_put: float,
) -> list[str]:
    out: list[str] = []
    if rn.drift_method == "shift" and rn.mean_spread > max(rn.stds):
        out.append(
            f"The regime log-means are {rn.mean_spread:.2f} apart at the horizon, more than "
            f"the larger regime log-std ({max(rn.stds):.2f}): the historical drift spread "
            "dominates the risk-neutral distribution (it may look two-humped). Consider the "
            f"per-regime martingale method (drift_method='equal', "
            f'"{DRIFT_METHODS["equal"]}").'
        )
    if not fit.converged:
        out.append("Gaussian mixture EM did not converge; fitted parameters may be unreliable.")
    if min(fit.weights) < MIN_WEIGHT:
        out.append(
            f"A mixture component has weight {min(fit.weights):.4f} (< {MIN_WEIGHT}); "
            "the fit is nearly degenerate (effectively a single normal)."
        )
    if fit.bic_2 >= fit.bic_1:
        out.append(
            f"2-component fit not preferred by BIC (BIC2 {fit.bic_2:.1f} >= BIC1 "
            f"{fit.bic_1:.1f}); results still computed as required."
        )
    for kind, payoff in (("call", call_payoff), ("put", put_payoff)):
        if np.ptp(payoff) == 0.0:
            value = float(payoff[0])
            out.append(
                f"Every simulated {kind} payoff equals {value:g}, so the {kind} payoffs "
                f"have zero variance: its standard error is 0 and its confidence "
                f"interval collapses to zero width."
            )
    for kind, iv in (("call", iv_call), ("put", iv_put)):
        if not math.isfinite(iv):
            out.append(
                f"Black-Scholes implied vol of the mixture {kind} could not be solved: its "
                "price has no measurable time value (the option is deep in or out of the "
                "money), so no single sigma is identified."
            )
    return out


def price_mixture(
    inputs: PricingInputs,
    returns=None,
    n: int = DEFAULT_N_PATHS,
    seed: int | None = DEFAULT_SEED,
    conf: float = 0.95,
    *,
    price_loader: PriceLoader = load_prices,
    drift_method: str = DEFAULT_DRIFT_METHOD,
) -> MixtureResult:
    """Price a European call and put under the risk-neutral normal mixture.

    ``drift_method`` chooses the risk-neutral adjustment (see
    ``risk_neutral_params``); the default ``"equal"`` gives every regime the
    risk-free forward.

    ``returns`` are the daily log returns to fit. When ``None`` they are
    computed from ``price_loader(inputs.ticker, inputs.start, inputs.end)``,
    the same loader and window ``build_inputs`` uses, so the fit matches the
    window that S0 and sigma come from.
    """
    if returns is None:
        df, _ = price_loader(inputs.ticker, inputs.start, inputs.end)
        returns = log_returns(df)
    S0, K, r, T = inputs.S0, inputs.K, inputs.r, inputs.T

    fit = fit_mixture(returns, seed=seed)
    rn = risk_neutral_params(fit, r, T, drift_method=_check_drift_method(drift_method))

    Z = generate_standard_normals(n, seed)
    labels = draw_regime_labels(n, rn.weights[0], seed)
    S_T = simulate_mixture_terminal_prices(S0, rn, Z, labels)
    call_payoff, put_payoff = compute_payoffs(S_T, K)
    disc_call = discount(call_payoff, r, T)
    disc_put = discount(put_payoff, r, T)
    call = mc_estimate(disc_call, conf=conf)
    put = mc_estimate(disc_put, conf=conf)

    cf_call, cf_put = mixture_closed_form(S0, K, r, T, rn)
    iv_call = implied_volatility(cf_call, S0, K, r, T, kind="call")
    iv_put = implied_volatility(cf_put, S0, K, r, T, kind="put")
    mart = martingale_test(S_T, r, T, S0)
    discounted_mean_st = mart.discounted_mean

    return MixtureResult(
        fit=fit,
        rn=rn,
        n=int(n),
        seed=seed,
        Z=Z,
        labels=labels,
        S_T=S_T,
        call_payoff=call_payoff,
        put_payoff=put_payoff,
        discounted_call_payoffs=disc_call,
        discounted_put_payoffs=disc_put,
        call=call,
        put=put,
        cf_call=cf_call,
        cf_put=cf_put,
        call_error_vs_cf=call.price - cf_call,
        put_error_vs_cf=put.price - cf_put,
        mc_parity_gap=parity_gap(call.price, put.price, S0, K, r, T),
        discounted_mean_ST=discounted_mean_st,
        martingale_error=discounted_mean_st - S0,
        martingale=mart,
        expected_ST=expected_terminal_price(S0, rn),
        regime_fraction=float(np.mean(labels == 1)),
        implied_vol_call=iv_call,
        implied_vol_put=iv_put,
        drift_method=drift_method,
        warnings=_collect_warnings(fit, rn, call_payoff, put_payoff, iv_call, iv_put),
    )


def paths_frame(result: MixtureResult, rows: int | None = None) -> pd.DataFrame:
    """Simulated mixture paths as a table, with each path's regime name."""
    k = result.n if rows is None else min(int(rows), result.n)
    labels = result.labels[:k]
    return pd.DataFrame(
        {
            "path": np.arange(1, k + 1),
            "regime": np.where(labels == 1, REGIME_NAMES[0], REGIME_NAMES[1]),
            "Z": result.Z[:k],
            "S_T": result.S_T[:k],
            "call_payoff": result.call_payoff[:k],
            "put_payoff": result.put_payoff[:k],
            "discounted_call": result.discounted_call_payoffs[:k],
            "discounted_put": result.discounted_put_payoffs[:k],
        }
    )


# --- implied-volatility smile ----------------------------------------------------

SMILE_MONEYNESS = np.linspace(0.6, 1.4, 41)


def implied_vol_smile(
    S0: float, r: float, T: float, rn: RNMixture, moneyness=SMILE_MONEYNESS
) -> pd.DataFrame:
    """Black-Scholes implied vol of the closed-form mixture price across strikes.

    For each K = m * S0 the out-of-the-money option is inverted (put below the
    forward S0 e^{rT}, call above): its price is mostly time value, so the
    inversion is well conditioned. Closed-form prices satisfy parity exactly,
    so the call and put give the same implied vol in theory.
    Columns: moneyness, strike, call, put, implied_vol (NaN where no root).
    """
    m = np.asarray(moneyness, dtype=float)
    if m.ndim != 1 or m.size == 0 or (m <= 0).any():
        raise ValueError("moneyness must be a non-empty 1-D array of positive values.")
    forward = S0 * math.exp(r * T)
    rows = []
    for k_over_s in m:
        K = float(k_over_s * S0)
        call, put = mixture_closed_form(S0, K, r, T, rn)
        kind, price = ("put", put) if K < forward else ("call", call)
        rows.append(
            {
                "moneyness": float(k_over_s),
                "strike": K,
                "call": call,
                "put": put,
                "implied_vol": implied_volatility(price, S0, K, r, T, kind=kind),
            }
        )
    return pd.DataFrame(rows, columns=["moneyness", "strike", "call", "put", "implied_vol"])


# --- comparison with GBM -------------------------------------------------------

COMPARISON_COLUMNS = [
    "option",
    "gbm_mc",
    "gbm_ci_low",
    "gbm_ci_high",
    "black_scholes",
    "mix_mc",
    "mix_ci_low",
    "mix_ci_high",
    "mix_closed_form",
    "diff",
    "diff_pct",
]
MIN_PRICE_FOR_PCT = 1e-6  # below this a % difference is meaningless


def model_comparison(gbm: GBMResult, mix: MixtureResult) -> pd.DataFrame:
    """Call and put under both models; diff = mixture MC - GBM MC (and as % of GBM)."""
    rows = []
    for option, g, bs, x, cf in (
        ("Call", gbm.call, gbm.bs_call, mix.call, mix.cf_call),
        ("Put", gbm.put, gbm.bs_put, mix.put, mix.cf_put),
    ):
        diff = x.price - g.price
        rows.append(
            {
                "option": option,
                "gbm_mc": g.price,
                "gbm_ci_low": g.ci_low,
                "gbm_ci_high": g.ci_high,
                "black_scholes": bs,
                "mix_mc": x.price,
                "mix_ci_low": x.ci_low,
                "mix_ci_high": x.ci_high,
                "mix_closed_form": cf,
                "diff": diff,
                "diff_pct": diff / g.price if g.price > MIN_PRICE_FOR_PCT else float("nan"),
            }
        )
    return pd.DataFrame(rows, columns=COMPARISON_COLUMNS)


def describe_tails(gbm: GBMResult, mix: MixtureResult, S0: float) -> str:
    """One or two sentences comparing the mixture and GBM tails, from the draws.

    Which tails are fatter depends on the fit: with a calm regime much
    narrower than GBM's sigma, the mixture can have *less* mass at moderate
    thresholds and more only far out, so the sentence is built from the
    tail probabilities and the extreme percentiles rather than assumed.
    """
    tails_g = tail_probabilities(gbm.S_T, S0)
    tails_m = tail_probabilities(mix.S_T, S0)
    fatter = [k for k in tails_g if tails_m[k] > tails_g[k]]
    thinner = [k for k in tails_g if tails_m[k] < tails_g[k]]
    lo_g, hi_g = np.quantile(gbm.S_T, [0.001, 0.999])
    lo_m, hi_m = np.quantile(mix.S_T, [0.001, 0.999])
    vol_calm, vol_turb = mix.fit.annual_vols
    extremes = (
        f"The 0.1th and 99.9th percentiles of S_T are ${lo_m:,.0f} and ${hi_m:,.0f} under "
        f"the mixture vs ${lo_g:,.0f} and ${hi_g:,.0f} under GBM."
    )
    if fatter and not thinner:
        head = (
            "The mixture has fatter tails at every threshold below: the turbulent regime "
            f"({vol_turb:.0%} vol) puts more paths far from S0."
        )
    elif fatter:
        head = (
            f"The mixture puts more mass in {', '.join(fatter)} and less in "
            f"{', '.join(thinner)}: its calm regime ({vol_calm:.0%} vol) concentrates paths "
            f"nearer S0, while the turbulent regime ({vol_turb:.0%} vol) reaches further out."
        )
    else:
        head = (
            "At these thresholds the mixture has less tail mass than GBM, because its calm "
            f"regime ({vol_calm:.0%} vol) is narrower than a single normal; the extra mass from "
            f"the turbulent regime ({vol_turb:.0%} vol) lies further out."
        )
    return f"{head} {extremes}"


def _max_abs_z(pairs) -> float:
    zs = [abs(est.price - bench) / est.std_error for est, bench in pairs if est.std_error > 0]
    return max(zs) if zs else float("nan")


def _mean_positive(x: np.ndarray) -> float:
    pos = x[x > 0]
    return float(pos.mean()) if pos.size else 0.0


def key_takeaways(inputs: PricingInputs, gbm: GBMResult, mix: MixtureResult) -> list[str]:
    """Three or four plain-English conclusions, built only from the results."""
    table = model_comparison(gbm, mix).set_index("option")
    w_turb = mix.fit.weights[1]
    vol_turb = mix.fit.annual_vols[1]
    regime = f"the turbulent regime ({w_turb:.0%} weight, {vol_turb:.0%} annualised vol)"
    deep = "P(S_T < 0.6·S0)"
    deep_g = tail_probabilities(gbm.S_T, inputs.S0)[deep]
    deep_m = tail_probabilities(mix.S_T, inputs.S0)[deep]
    itm_g = float(np.mean(gbm.S_T < inputs.K))
    itm_m = float(np.mean(mix.S_T < inputs.K))
    out: list[str] = []

    put = table.loc["Put"]
    if math.isnan(put["diff_pct"]):
        out.append(
            f"Both models price the put at essentially zero (GBM ${put['gbm_mc']:,.4f}, mixture "
            f"${put['mix_mc']:,.4f}) because the strike is far below spot "
            f"(S0/K = {inputs.moneyness:.2f}), so almost no path finishes below K."
        )
    elif put["diff"] > 0:
        pay_g, pay_m = _mean_positive(gbm.put_payoff), _mean_positive(mix.put_payoff)
        how = (
            f"puts that pay off pay ${pay_m:,.2f} on average vs ${pay_g:,.2f}, even though the "
            f"put finishes in the money less often ({itm_m:.1%} vs {itm_g:.1%})"
            if itm_m <= itm_g
            else f"the put also finishes in the money more often ({itm_m:.1%} vs {itm_g:.1%})"
        )
        out.append(
            f"The mixture prices the put {put['diff_pct']:.0%} higher than GBM "
            f"(${put['mix_mc']:,.2f} vs ${put['gbm_mc']:,.2f}) because {regime} fattens the "
            f"far left tail: {deep} is {deep_m:.1%} vs {deep_g:.1%} under GBM, so {how}."
        )
    else:
        out.append(
            f"The mixture prices the put {abs(put['diff_pct']):.0%} lower than GBM "
            f"(${put['mix_mc']:,.2f} vs ${put['gbm_mc']:,.2f}): its calm regime keeps more "
            f"paths near S0, so fewer finish below K ({itm_m:.1%} vs {itm_g:.1%}), and "
            f"{regime} does not make up the difference ({deep} is {deep_m:.1%} vs "
            f"{deep_g:.1%})."
        )

    call = table.loc["Call"]
    d_call = mix.cf_call - gbm.bs_call
    d_put = mix.cf_put - gbm.bs_put
    if math.isnan(call["diff_pct"]):
        out.append(
            f"Both models price the call at essentially zero (S0/K = {inputs.moneyness:.2f})."
        )
    else:
        out.append(
            "Put-call parity ties the two prices together: both models have the same forward "
            "S0·e^(rT), so the call must move by the same dollar amount as the put (exact "
            f"prices: call {d_call:+,.2f}, put {d_put:+,.2f}; Monte Carlo: call "
            f"{call['diff']:+,.2f}, put {put['diff']:+,.2f}). "
            + (
                f"That is {d_call / gbm.bs_call:+.1%} of the call's Black-Scholes value but "
                f"{d_put / gbm.bs_put:+.0%} of the put's, because most of the call's value is "
                "intrinsic."
                if gbm.bs_put > MIN_PRICE_FOR_PCT and inputs.moneyness > 1
                else f"That is {d_call / gbm.bs_call:+.1%} of the call's Black-Scholes value."
            )
        )

    iv = mix.implied_vol_call
    if math.isfinite(iv):
        gap = iv - inputs.sigma
        out.append(
            f"Inverting the mixture price at K gives a Black-Scholes implied vol of {iv:.1%} "
            f"against the historical σ of {inputs.sigma:.1%}: to reproduce the mixture price, "
            f"GBM would need σ {abs(gap) * 100:.1f} vol points "
            f"{'higher' if gap > 0 else 'lower'}."
        )

    max_z = _max_abs_z(
        [
            (gbm.call, gbm.bs_call),
            (gbm.put, gbm.bs_put),
            (mix.call, mix.cf_call),
            (mix.put, mix.cf_put),
        ]
    )
    if math.isfinite(max_z):
        verdict = (
            "inside their 95% confidence intervals"
            if max_z <= 1.96
            else "close to them, though at least one lies outside its 95% CI (expected "
            "about 1 time in 20 per price)"
        )
        out.append(
            f"With N = {gbm.n:,} paths every Monte Carlo price sits within {max_z:.1f} "
            f"standard errors of its closed-form benchmark, {verdict}."
        )
    return out


SUMMARY_COLUMNS = [
    "model",
    "option",
    "mc_price",
    "std_error",
    "ci_low",
    "ci_high",
    "conf",
    "benchmark_name",
    "benchmark",
    "mc_minus_benchmark",
    "implied_vol",
    "ticker",
    "start",
    "end",
    "S0",
    "K",
    "sigma",
    "r",
    "T",
    "strike_basis",
    "drift_method",
    "n",
    "seed",
]


def results_summary(inputs: PricingInputs, gbm: GBMResult, mix: MixtureResult) -> pd.DataFrame:
    """One row per model x option with prices, SEs, CIs, benchmarks, implied vols
    and the key inputs, for the downloadable results summary.

    The GBM benchmark is Black-Scholes at the historical sigma, so its implied
    vol is sigma itself; the mixture's is the BS inversion of its closed form.
    """
    common = {
        "ticker": inputs.ticker,
        "start": inputs.start,
        "end": inputs.end,
        "S0": inputs.S0,
        "K": inputs.K,
        "sigma": inputs.sigma,
        "r": inputs.r,
        "T": inputs.T,
        "strike_basis": inputs.strike_basis,
        "drift_method": mix.drift_method,
        "n": gbm.n,
        "seed": gbm.seed,
    }
    rows = []
    for model, option, est, bench_name, bench, iv in (
        ("GBM", "Call", gbm.call, "Black-Scholes", gbm.bs_call, inputs.sigma),
        ("GBM", "Put", gbm.put, "Black-Scholes", gbm.bs_put, inputs.sigma),
        ("Mixture", "Call", mix.call, "Closed form", mix.cf_call, mix.implied_vol_call),
        ("Mixture", "Put", mix.put, "Closed form", mix.cf_put, mix.implied_vol_put),
    ):
        rows.append(
            {
                "model": model,
                "option": option,
                "mc_price": est.price,
                "std_error": est.std_error,
                "ci_low": est.ci_low,
                "ci_high": est.ci_high,
                "conf": est.conf,
                "benchmark_name": bench_name,
                "benchmark": bench,
                "mc_minus_benchmark": est.price - bench,
                "implied_vol": iv,
                **common,
            }
        )
    return pd.DataFrame(rows, columns=SUMMARY_COLUMNS)
