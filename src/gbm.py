"""Component II: Geometric Brownian Motion Monte Carlo pricer.

Each assignment step is its own function so the code reads like the spec:

1. ``generate_standard_normals`` - draw 100,000 Z ~ N(0, 1).
2. ``simulate_terminal_prices``  - S_T = S0 exp((r - sigma^2/2) T + sigma sqrt(T) Z).
3. ``compute_payoffs``           - max(S_T - K, 0) and max(K - S_T, 0) per path.
4. ``discount``                  - multiply by e^{-rT}.
5. ``price_gbm``                 - average the discounted payoffs (``mc_estimate``)
                                   and compare with Black-Scholes.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.analytics import (
    MartingaleTest,
    MCEstimate,
    black_scholes,
    martingale_test,
    mc_estimate,
    parity_gap,
)
from src.params import PricingInputs

DEFAULT_N_PATHS = 100_000
DEFAULT_SEED = 42


def generate_standard_normals(
    n: int = DEFAULT_N_PATHS, seed: int | None = DEFAULT_SEED
) -> np.ndarray:
    """Step 1: ``n`` independent N(0, 1) draws from ``np.random.default_rng(seed)``."""
    if n < 2:
        raise ValueError(f"Need at least 2 simulations, got n={n}.")
    rng = np.random.default_rng(seed)
    return rng.standard_normal(int(n))


def simulate_terminal_prices(
    S0: float, r: float, sigma: float, T: float, Z: np.ndarray
) -> np.ndarray:
    """Step 2: risk-neutral GBM terminal prices.

    S_T = S0 * exp((r - 0.5 * sigma^2) * T + sigma * sqrt(T) * Z)
    """
    Z = np.asarray(Z, dtype=float)
    return S0 * np.exp((r - 0.5 * sigma**2) * T + sigma * math.sqrt(T) * Z)


def compute_payoffs(S_T: np.ndarray, K: float) -> tuple[np.ndarray, np.ndarray]:
    """Step 3: European payoffs per path, (max(S_T - K, 0), max(K - S_T, 0))."""
    S_T = np.asarray(S_T, dtype=float)
    return np.maximum(S_T - K, 0.0), np.maximum(K - S_T, 0.0)


def discount(payoffs: np.ndarray, r: float, T: float) -> np.ndarray:
    """Step 4: present value of payoffs, ``exp(-r T) * payoffs``."""
    return math.exp(-r * T) * np.asarray(payoffs, dtype=float)


@dataclass(frozen=True, eq=False)
class GBMResult:
    """Output of a GBM Monte Carlo run, with diagnostics and the BS benchmark.

    ``call_error_vs_bs`` and ``put_error_vs_bs`` are MC minus BS (signed).
    ``discounted_mean_ST`` should be close to S0 because the discounted price is
    a martingale under the risk-neutral measure; ``martingale`` tests that up to
    Monte Carlo noise (z-score). For GBM the MC parity gap equals
    ``martingale_error`` exactly, since C - P = e^{-rT}(mean S_T - K).
    """

    n: int
    seed: int | None
    Z: np.ndarray
    S_T: np.ndarray
    call_payoff: np.ndarray
    put_payoff: np.ndarray
    discount_factor: float
    call: MCEstimate
    put: MCEstimate
    bs_call: float
    bs_put: float
    call_error_vs_bs: float
    put_error_vs_bs: float
    mc_parity_gap: float
    z_mean: float
    z_std: float
    discounted_mean_ST: float
    martingale_error: float
    martingale: MartingaleTest

    @property
    def discounted_call_payoffs(self) -> np.ndarray:
        return self.discount_factor * self.call_payoff

    @property
    def discounted_put_payoffs(self) -> np.ndarray:
        return self.discount_factor * self.put_payoff


def price_gbm(
    inputs: PricingInputs,
    n: int = DEFAULT_N_PATHS,
    seed: int | None = DEFAULT_SEED,
    conf: float = 0.95,
) -> GBMResult:
    """Price a European call and put on ``inputs`` by GBM Monte Carlo (step 5)."""
    S0, K, r, sigma, T = inputs.S0, inputs.K, inputs.r, inputs.sigma, inputs.T

    Z = generate_standard_normals(n, seed)
    S_T = simulate_terminal_prices(S0, r, sigma, T, Z)
    call_payoff, put_payoff = compute_payoffs(S_T, K)
    call = mc_estimate(discount(call_payoff, r, T), conf=conf)
    put = mc_estimate(discount(put_payoff, r, T), conf=conf)

    bs_call, bs_put = black_scholes(S0, K, r, sigma, T)
    discount_factor = math.exp(-r * T)
    mart = martingale_test(S_T, r, T, S0)
    discounted_mean_st = mart.discounted_mean

    return GBMResult(
        n=int(n),
        seed=seed,
        Z=Z,
        S_T=S_T,
        call_payoff=call_payoff,
        put_payoff=put_payoff,
        discount_factor=discount_factor,
        call=call,
        put=put,
        bs_call=bs_call,
        bs_put=bs_put,
        call_error_vs_bs=call.price - bs_call,
        put_error_vs_bs=put.price - bs_put,
        mc_parity_gap=parity_gap(call.price, put.price, S0, K, r, T),
        z_mean=float(Z.mean()),
        z_std=float(Z.std(ddof=1)),
        discounted_mean_ST=discounted_mean_st,
        martingale_error=discounted_mean_st - S0,
        martingale=mart,
    )


PATH_COLUMNS = [
    "path",
    "Z",
    "S_T",
    "call_payoff",
    "put_payoff",
    "discounted_call",
    "discounted_put",
]


def paths_frame(result: GBMResult, rows: int | None = None) -> pd.DataFrame:
    """Simulated paths as a table (path number from 1), optionally the first ``rows``."""
    k = result.n if rows is None else min(int(rows), result.n)
    return pd.DataFrame(
        {
            "path": np.arange(1, k + 1),
            "Z": result.Z[:k],
            "S_T": result.S_T[:k],
            "call_payoff": result.call_payoff[:k],
            "put_payoff": result.put_payoff[:k],
            "discounted_call": result.discounted_call_payoffs[:k],
            "discounted_put": result.discounted_put_payoffs[:k],
        },
        columns=PATH_COLUMNS,
    )
