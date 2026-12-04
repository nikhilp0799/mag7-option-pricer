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
3. **Risk-neutral shift.** Both component means are shifted by one constant
   c = r T - log(sum_i p_i exp(m_i D + s_i^2 D / 2)), so that
   E[S_T] = S0 exp(r T) exactly. Weights, the spread between regime means
   and the regime vols are unchanged.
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

from src.analytics import MCEstimate, implied_volatility, mc_estimate, parity_gap
from src.data import DataSource, load_prices
from src.gbm import (
    DEFAULT_N_PATHS,
    DEFAULT_SEED,
    compute_payoffs,
    discount,
    generate_standard_normals,
)
from src.params import TRADING_DAYS, PricingInputs, log_returns

MIN_RETURNS = 10
MIN_WEIGHT = 0.02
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


# --- steps 2-3: horizon scaling and risk-neutral shift -------------------------


@dataclass(frozen=True)
class RNMixture:
    """Risk-neutral mixture for X = ln(S_T / S0): sum_i weights_i N(means_i, stds_i^2)."""

    weights: tuple[float, float]
    means: tuple[float, float]
    stds: tuple[float, float]
    shift_c: float
    D: float


def risk_neutral_params(
    fit: MixtureFit, r: float, T: float, trading_days: int = TRADING_DAYS
) -> RNMixture:
    """Scale the daily fit to horizon T and shift it to the risk-neutral measure.

    D = trading_days * T
    c = r T - log(sum_i p_i exp(m_i D + s_i^2 D / 2))   (via logsumexp)
    mu_i = m_i D + c,  v_i = s_i sqrt(D)

    so that E[S_T] = S0 sum_i p_i exp(mu_i + v_i^2 / 2) = S0 exp(r T).
    """
    if T <= 0:
        raise ValueError("T must be positive.")
    D = float(trading_days * T)
    p = np.asarray(fit.weights, dtype=float)
    m = np.asarray(fit.means_daily, dtype=float)
    s = np.asarray(fit.stds_daily, dtype=float)
    c = r * T - float(logsumexp(m * D + 0.5 * s**2 * D, b=p))
    mu = m * D + c
    v = s * math.sqrt(D)
    return RNMixture(
        weights=tuple(float(w) for w in p),
        means=tuple(float(x) for x in mu),
        stds=tuple(float(x) for x in v),
        shift_c=c,
        D=D,
    )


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
    equals ``martingale_error`` identically, because C - P = e^{-rT}(mean S_T - K).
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
    regime_fraction: float
    implied_vol_call: float
    implied_vol_put: float
    warnings: list[str] = field(default_factory=list)


def _collect_warnings(
    fit: MixtureFit, call_payoff: np.ndarray, put_payoff: np.ndarray, iv_call: float, iv_put: float
) -> list[str]:
    out: list[str] = []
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
            out.append(f"Black-Scholes implied vol of the mixture {kind} could not be solved.")
    return out


def price_mixture(
    inputs: PricingInputs,
    returns=None,
    n: int = DEFAULT_N_PATHS,
    seed: int | None = DEFAULT_SEED,
    conf: float = 0.95,
    *,
    price_loader: PriceLoader = load_prices,
) -> MixtureResult:
    """Price a European call and put under the risk-neutral normal mixture.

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
    rn = risk_neutral_params(fit, r, T)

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
    discounted_mean_st = float(math.exp(-r * T) * S_T.mean())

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
        regime_fraction=float(np.mean(labels == 1)),
        implied_vol_call=iv_call,
        implied_vol_put=iv_put,
        warnings=_collect_warnings(fit, call_payoff, put_payoff, iv_call, iv_put),
    )
