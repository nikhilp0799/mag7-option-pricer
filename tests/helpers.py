"""Shared test helpers."""

from __future__ import annotations

import math
from datetime import date

from src.params import PricingInputs


def make_inputs(
    S0: float, K: float, r: float, sigma: float, T: float, ticker: str = "TEST"
) -> PricingInputs:
    """PricingInputs with the given model parameters and placeholder provenance."""
    d = date(2024, 1, 2)
    return PricingInputs(
        ticker=ticker,
        start=d,
        end=d,
        S0=S0,
        K=K,
        sigma=sigma,
        r=r,
        T=T,
        strike_basis="window",
        strike_quantile=0.60,
        n_obs=252,
        price_source="snapshot",
        price_source_detail="synthetic",
        r_source="user override",
        mu_daily=0.0,
        sigma_daily=sigma / math.sqrt(252),
        first_obs=d,
        last_obs=d,
        k_first_obs=d,
        k_last_obs=d,
        k_n_obs=252,
    )
