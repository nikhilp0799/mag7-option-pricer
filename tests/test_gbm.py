"""Offline tests for the GBM Monte Carlo engine (Component II)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from src import data, gbm
from src.analytics import black_scholes, mc_estimate
from src.params import build_inputs
from tests.helpers import make_inputs

PARAM_SETS = {
    "ATM": make_inputs(S0=100.0, K=100.0, r=0.05, sigma=0.20, T=1.0),
    "ITM call": make_inputs(S0=120.0, K=100.0, r=0.04, sigma=0.30, T=0.5),
    "OTM call": make_inputs(S0=100.0, K=130.0, r=0.03, sigma=0.25, T=2.0),
}


# --- step 1: normals ---------------------------------------------------------


def test_standard_normals_shape_and_moments():
    Z = gbm.generate_standard_normals()
    assert Z.shape == (100_000,)
    assert abs(Z.mean()) < 0.02
    assert abs(Z.std(ddof=1) - 1.0) < 0.02


def test_standard_normals_reproducible_by_seed():
    a = gbm.generate_standard_normals(1_000, seed=7)
    b = gbm.generate_standard_normals(1_000, seed=7)
    c = gbm.generate_standard_normals(1_000, seed=8)
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, c)


@pytest.mark.parametrize("n", [1, 0, -5])
def test_standard_normals_reject_small_n(n):
    with pytest.raises(ValueError):
        gbm.generate_standard_normals(n)


# --- step 2: terminal prices -------------------------------------------------


def test_terminal_prices_formula_and_positive():
    Z = np.array([-2.0, 0.0, 1.5])
    S_T = gbm.simulate_terminal_prices(100.0, 0.05, 0.2, 1.0, Z)
    expected = 100.0 * np.exp((0.05 - 0.02) * 1.0 + 0.2 * Z)
    np.testing.assert_allclose(S_T, expected)
    assert (S_T > 0).all()


# --- step 3 / 4: payoffs and discounting --------------------------------------


def test_payoff_properties():
    S_T = gbm.simulate_terminal_prices(100.0, 0.05, 0.3, 1.0, gbm.generate_standard_normals(10_000))
    K = 100.0
    call, put = gbm.compute_payoffs(S_T, K)
    assert (call >= 0).all() and (put >= 0).all()
    assert (call[S_T <= K] == 0).all()
    assert (put[S_T >= K] == 0).all()
    np.testing.assert_allclose(call - put, S_T - K, atol=1e-12)


def test_discount():
    out = gbm.discount(np.array([0.0, 10.0]), 0.05, 2.0)
    np.testing.assert_allclose(out, [0.0, 10.0 * math.exp(-0.1)])


# --- step 5: pricing vs Black-Scholes ----------------------------------------


@pytest.mark.parametrize("name", list(PARAM_SETS))
def test_mc_close_to_black_scholes(name):
    inp = PARAM_SETS[name]
    res = gbm.price_gbm(inp)
    bs_call, bs_put = black_scholes(inp.S0, inp.K, inp.r, inp.sigma, inp.T)
    assert res.bs_call == bs_call and res.bs_put == bs_put

    for est, bs in ((res.call, bs_call), (res.put, bs_put)):
        assert abs(est.price - bs) < 4 * est.std_error
        wide = mc_estimate(
            res.discount_factor * (res.call_payoff if est is res.call else res.put_payoff),
            conf=0.999,
        )
        assert wide.contains(bs)

    assert res.call_error_vs_bs == pytest.approx(res.call.price - bs_call)
    assert res.put_error_vs_bs == pytest.approx(res.put.price - bs_put)


@pytest.mark.parametrize("name", list(PARAM_SETS))
def test_mc_parity_and_martingale(name):
    inp = PARAM_SETS[name]
    res = gbm.price_gbm(inp)
    assert abs(res.mc_parity_gap) < 0.01 * inp.S0
    assert abs(res.discounted_mean_ST - inp.S0) / inp.S0 < 0.01
    assert res.martingale_error == pytest.approx(res.discounted_mean_ST - inp.S0)
    # For GBM the MC parity gap is the martingale error, identically.
    assert res.mc_parity_gap == pytest.approx(res.martingale_error, abs=1e-9)
    # Sampling-noise test: z = error / SE_M with SE_M = std(e^{-rT} S_T) / sqrt(N).
    m = res.martingale
    x = res.discount_factor * res.S_T
    assert m.std_error == pytest.approx(x.std(ddof=1) / np.sqrt(res.n), rel=1e-12)
    assert m.error == pytest.approx(res.martingale_error, abs=1e-12)
    assert m.z == pytest.approx(res.martingale_error / m.std_error)
    assert m.passed and abs(m.z) <= 3


def test_price_gbm_result_fields():
    inp = PARAM_SETS["ATM"]
    res = gbm.price_gbm(inp, n=20_000, seed=3, conf=0.99)
    assert res.n == 20_000 and res.seed == 3
    assert res.Z.shape == res.S_T.shape == res.call_payoff.shape == (20_000,)
    assert res.call.n == res.put.n == 20_000
    assert res.call.conf == 0.99
    assert res.discount_factor == pytest.approx(math.exp(-inp.r * inp.T))
    assert res.z_mean == pytest.approx(res.Z.mean())
    np.testing.assert_allclose(res.discounted_call_payoffs, res.discount_factor * res.call_payoff)


# --- end to end on real snapshot ---------------------------------------------


@pytest.fixture
def offline(monkeypatch):
    def _fail(symbol):
        raise ConnectionError("network disabled in tests")

    monkeypatch.setattr(data, "_fetch_live", _fail)


def test_end_to_end_aapl_snapshot(offline):
    inp = build_inputs("AAPL", "2023-01-01", "2024-12-31")
    res = gbm.price_gbm(inp, seed=42)

    assert res.call.price > 0 and res.put.price > 0
    assert res.bs_call > 0 and res.bs_put > 0
    assert abs(res.call.price - res.bs_call) < 4 * res.call.std_error
    assert abs(res.put.price - res.bs_put) < 4 * res.put.std_error

    again = gbm.price_gbm(inp, seed=42)
    assert again.call == res.call
    assert again.put == res.put
    np.testing.assert_array_equal(again.S_T, res.S_T)


def test_paths_frame_columns_and_values():
    res = gbm.price_gbm(make_inputs(S0=100.0, K=100.0, r=0.03, sigma=0.2, T=1.0), n=1_000)
    frame = gbm.paths_frame(res, rows=10)
    assert list(frame.columns) == gbm.PATH_COLUMNS
    assert len(frame) == 10 and frame["path"].iloc[0] == 1
    np.testing.assert_array_equal(frame["Z"], res.Z[:10])
    np.testing.assert_allclose(frame["discounted_call"], res.discount_factor * res.call_payoff[:10])
    assert len(gbm.paths_frame(res)) == 1_000
