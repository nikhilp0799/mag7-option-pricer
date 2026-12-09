"""Offline tests for the two-component normal mixture engine (Component III)."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from src import analytics, data, gbm, mixture
from src.analytics import black_scholes, convergence_table, implied_volatility, mc_estimate
from src.data import DataSource
from src.mixture import MixtureFit
from src.params import build_inputs
from tests.helpers import make_inputs

TRUE_P = (0.8, 0.2)
TRUE_M = (0.0005, -0.002)
TRUE_S = (0.01, 0.03)


def synthetic_returns(n: int = 50_000, seed: int = 123) -> np.ndarray:
    rng = np.random.default_rng(seed)
    turbulent = rng.random(n) >= TRUE_P[0]
    calm = rng.normal(TRUE_M[0], TRUE_S[0], n)
    wild = rng.normal(TRUE_M[1], TRUE_S[1], n)
    return np.where(turbulent, wild, calm)


def make_fit(p1: float, m: tuple[float, float], s: tuple[float, float]) -> MixtureFit:
    return MixtureFit(
        weights=(p1, 1.0 - p1),
        means_daily=m,
        stds_daily=s,
        converged=True,
        log_likelihood=float("nan"),
        bic_1=0.0,
        bic_2=-1.0,
        n_obs=1_000,
    )


RETURNS = synthetic_returns()
INPUTS = make_inputs(S0=100.0, K=105.0, r=0.04, sigma=0.25, T=1.0)


@pytest.fixture(scope="module")
def synthetic_fit() -> MixtureFit:
    return mixture.fit_mixture(RETURNS)


@pytest.fixture(scope="module")
def synthetic_result() -> mixture.MixtureResult:
    return mixture.price_mixture(INPUTS, returns=RETURNS)


# --- step 1: fit -------------------------------------------------------------


def test_fit_recovers_parameters(synthetic_fit):
    fit = synthetic_fit
    assert fit.converged
    assert fit.n_obs == len(RETURNS)
    for got, want in zip(fit.weights, TRUE_P, strict=True):
        assert abs(got - want) < 0.03
    for got, want in zip(fit.stds_daily, TRUE_S, strict=True):
        assert abs(got - want) / want < 0.10
    assert fit.stds_daily[0] < fit.stds_daily[1]  # calm first
    assert sum(fit.weights) == pytest.approx(1.0)


def test_bic_prefers_two_components(synthetic_fit):
    assert synthetic_fit.bic_2 < synthetic_fit.bic_1
    assert synthetic_fit.bic_prefers_mixture


def test_bic_matches_sklearn_on_raw_scale():
    # Standardising before the fit must not change the reported BIC/log-lik scale.
    from sklearn.mixture import GaussianMixture

    x = RETURNS[:5_000]
    fit = mixture.fit_mixture(x)
    gm1 = GaussianMixture(1, covariance_type="full", random_state=42, reg_covar=1e-12)
    gm1.fit(x.reshape(-1, 1))
    assert fit.bic_1 == pytest.approx(gm1.bic(x.reshape(-1, 1)), rel=1e-6)
    assert fit.log_likelihood == pytest.approx(-0.5 * (fit.bic_2 - 5 * math.log(5_000)), rel=1e-9)


def test_pdf_integrates_to_one(synthetic_fit):
    x = np.linspace(-0.5, 0.5, 200_001)
    dens = synthetic_fit.pdf(x)
    assert np.trapezoid(dens, x) == pytest.approx(1.0, abs=1e-6)
    parts = synthetic_fit.component_pdfs(x)
    np.testing.assert_allclose(parts[0] + parts[1], dens)


def test_fit_rejects_tiny_or_constant_samples():
    with pytest.raises(ValueError):
        mixture.fit_mixture(np.arange(5, dtype=float))
    with pytest.raises(ValueError):
        mixture.fit_mixture(np.zeros(100))


# --- steps 2-3: risk-neutral params ------------------------------------------


METHODS = list(mixture.DRIFT_METHODS)


def test_default_drift_method_is_equal():
    assert mixture.DEFAULT_DRIFT_METHOD == "equal"
    rn = mixture.risk_neutral_params(make_fit(0.8, TRUE_M, TRUE_S), 0.04, 1.0)
    assert rn.drift_method == "equal"
    with pytest.raises(ValueError):
        mixture.risk_neutral_params(make_fit(0.8, TRUE_M, TRUE_S), 0.04, 1.0, drift_method="x")


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("r,T", [(0.04, 1.0), (0.0, 0.25), (0.08, 3.0), (-0.01, 0.5), (0.05, 10.0)])
def test_risk_neutral_martingale_exact(r, T, method):
    fit = make_fit(0.8, TRUE_M, TRUE_S)
    rn = mixture.risk_neutral_params(fit, r, T, drift_method=method)
    S0 = 123.0
    p, mu, v = map(np.asarray, (rn.weights, rn.means, rn.stds))
    expected_st = S0 * np.sum(p * np.exp(mu + 0.5 * v**2))
    assert expected_st == pytest.approx(S0 * math.exp(r * T), rel=1e-10)


def test_shift_preserves_spread_and_vols():
    fit = make_fit(0.8, TRUE_M, TRUE_S)
    rn = mixture.risk_neutral_params(fit, 0.04, 2.0, drift_method="shift")
    D = 252 * 2.0
    assert rn.D == D
    assert rn.means[1] - rn.means[0] == pytest.approx((TRUE_M[1] - TRUE_M[0]) * D, rel=1e-12)
    assert rn.stds == pytest.approx(tuple(s * math.sqrt(D) for s in TRUE_S), rel=1e-12)
    assert rn.weights == fit.weights
    assert rn.means[0] == pytest.approx(TRUE_M[0] * D + rn.shift_c)
    assert rn.drift_method == "shift"
    assert rn.drift_adjustments == pytest.approx((rn.shift_c, rn.shift_c))


# --- per-regime martingale ("equal", the default) -------------------------------


@pytest.mark.parametrize("r,T", [(0.04, 1.0), (0.0, 0.25), (0.08, 3.0), (0.05, 10.0)])
def test_equal_each_component_forward_is_risk_free(r, T):
    S0 = 123.0
    rn = mixture.risk_neutral_params(make_fit(0.8, TRUE_M, TRUE_S), r, T, drift_method="equal")
    for fwd in rn.forwards(S0):
        assert fwd == pytest.approx(S0 * math.exp(r * T), rel=1e-10, abs=1e-10)
    assert mixture.expected_terminal_price(S0, rn) == pytest.approx(S0 * math.exp(r * T), rel=1e-10)
    D = 252 * T
    assert rn.stds == pytest.approx(tuple(s * math.sqrt(D) for s in TRUE_S), rel=1e-12)
    assert math.isnan(rn.shift_c)
    for adj, m, mu in zip(rn.drift_adjustments, TRUE_M, rn.means, strict=True):
        assert adj == pytest.approx(mu - m * D)


def test_equal_ignores_historical_means():
    def rn(means, method):
        return mixture.risk_neutral_params(
            make_fit(0.8, means, TRUE_S), 0.04, 1.0, drift_method=method
        )

    assert rn((0.0, 0.0), "equal").means == rn((0.01, -0.02), "equal").means
    assert rn((0.01, -0.02), "shift").means != rn((0.01, -0.02), "equal").means


@pytest.mark.parametrize("K", [60.0, 100.0, 150.0])
def test_equal_closed_form_put_call_parity(K):
    S0, r, T = 100.0, 0.045, 1.5
    rn = mixture.risk_neutral_params(make_fit(0.75, TRUE_M, TRUE_S), r, T, drift_method="equal")
    call, put = mixture.mixture_closed_form(S0, K, r, T, rn)
    assert call - put == pytest.approx(S0 - K * math.exp(-r * T), abs=1e-8)


def test_equal_mc_matches_closed_form(synthetic_result):
    res = synthetic_result
    assert res.drift_method == "equal" and res.rn.drift_method == "equal"
    assert abs(res.call.price - res.cf_call) < 4 * res.call.std_error
    assert abs(res.put.price - res.cf_put) < 4 * res.put.std_error


def test_shift_mc_matches_closed_form():
    res = mixture.price_mixture(INPUTS, returns=RETURNS, drift_method="shift")
    assert res.drift_method == "shift"
    assert abs(res.call.price - res.cf_call) < 4 * res.call.std_error
    assert abs(res.put.price - res.cf_put) < 4 * res.put.std_error


def test_drift_spread_warning_only_under_shift():
    # Historical regime means far apart: 0.9% vs -0.3% a day, over D = 252 days.
    returns = np.where(
        np.random.default_rng(11).random(4_000) < 0.8,
        np.random.default_rng(12).normal(-0.003, 0.012, 4_000),
        np.random.default_rng(13).normal(0.009, 0.035, 4_000),
    )
    shift = mixture.price_mixture(INPUTS, returns=returns, n=5_000, drift_method="shift")
    assert shift.rn.mean_spread > max(shift.rn.stds)
    assert any("drift spread dominates" in w for w in shift.warnings)
    equal = mixture.price_mixture(INPUTS, returns=returns, n=5_000, drift_method="equal")
    assert not any("drift spread" in w for w in equal.warnings)


def test_bad_drift_method_rejected():
    with pytest.raises(ValueError):
        mixture.price_mixture(INPUTS, returns=RETURNS, n=1_000, drift_method="median")


# --- step 5: closed form -----------------------------------------------------


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("K", [70.0, 100.0, 140.0])
@pytest.mark.parametrize("T", [0.25, 1.0, 4.0])
def test_degenerate_mixture_equals_black_scholes(K, T, method):
    s, r, S0 = 0.012, 0.035, 100.0
    fit = make_fit(0.6, (0.0003, 0.0003), (s, s))
    rn = mixture.risk_neutral_params(fit, r, T, drift_method=method)
    cf_call, cf_put = mixture.mixture_closed_form(S0, K, r, T, rn)
    bs_call, bs_put = black_scholes(S0, K, r, s * math.sqrt(252), T)
    assert cf_call == pytest.approx(bs_call, abs=1e-8)
    assert cf_put == pytest.approx(bs_put, abs=1e-8)


@pytest.mark.parametrize("K", [60.0, 100.0, 150.0])
def test_closed_form_put_call_parity(K):
    S0, r, T = 100.0, 0.045, 1.5
    rn = mixture.risk_neutral_params(make_fit(0.75, TRUE_M, TRUE_S), r, T, drift_method="shift")
    call, put = mixture.mixture_closed_form(S0, K, r, T, rn)
    assert call - put == pytest.approx(S0 - K * math.exp(-r * T), abs=1e-8)


# --- step 6: implied vol -----------------------------------------------------


def test_implied_vol_degenerate_equals_component_vol():
    s, r, T, S0, K = 0.015, 0.03, 1.0, 100.0, 110.0
    rn = mixture.risk_neutral_params(make_fit(0.5, (0.0, 0.0), (s, s)), r, T)
    call, put = mixture.mixture_closed_form(S0, K, r, T, rn)
    assert implied_volatility(call, S0, K, r, T, "call") == pytest.approx(
        s * math.sqrt(252), abs=1e-6
    )
    assert implied_volatility(put, S0, K, r, T, "put") == pytest.approx(
        s * math.sqrt(252), abs=1e-6
    )


def test_implied_vol_nan_when_no_root():
    # A call price above S0 violates the no-arbitrage bound: no sigma fits.
    assert math.isnan(implied_volatility(150.0, 100.0, 100.0, 0.05, 1.0, "call"))
    with pytest.raises(ValueError):
        implied_volatility(1.0, 100.0, 100.0, 0.05, 1.0, "straddle")


# --- step 4: Monte Carlo ------------------------------------------------------


def test_simulated_prices_follow_labels():
    rn = mixture.RNMixture(
        weights=(0.5, 0.5), means=(0.0, 1.0), stds=(0.1, 0.2), shift_c=0.0, D=252.0
    )
    Z = np.array([0.0, 0.0, 1.0, 1.0])
    labels = np.array([1, 2, 1, 2])
    S_T = mixture.simulate_mixture_terminal_prices(100.0, rn, Z, labels)
    np.testing.assert_allclose(S_T, 100.0 * np.exp([0.0, 1.0, 0.1, 1.2]))
    with pytest.raises(ValueError):
        mixture.simulate_mixture_terminal_prices(100.0, rn, Z, np.array([1, 2, 3, 1]))


def test_mc_matches_closed_form(synthetic_result):
    res = synthetic_result
    for est, cf, payoffs in (
        (res.call, res.cf_call, res.discounted_call_payoffs),
        (res.put, res.cf_put, res.discounted_put_payoffs),
    ):
        assert abs(est.price - cf) < 4 * est.std_error
        assert mc_estimate(payoffs, conf=0.999).contains(cf)
    assert res.call_error_vs_cf == pytest.approx(res.call.price - res.cf_call)


def test_mc_martingale_and_regime_fraction(synthetic_result):
    res = synthetic_result
    assert abs(res.discounted_mean_ST - INPUTS.S0) / INPUTS.S0 < 0.01
    assert res.martingale_error == pytest.approx(res.discounted_mean_ST - INPUTS.S0)
    assert abs(res.regime_fraction - res.fit.weights[0]) < 0.01
    assert res.mc_parity_gap == pytest.approx(res.martingale_error, abs=1e-9)
    m = res.martingale
    x = math.exp(-INPUTS.r * INPUTS.T) * res.S_T
    assert m.std_error == pytest.approx(x.std(ddof=1) / math.sqrt(res.n), rel=1e-12)
    assert m.z == pytest.approx(res.martingale_error / m.std_error)
    assert m.passed
    # The model is exact: analytic E[S_T] equals the forward to rounding error.
    fwd = INPUTS.S0 * math.exp(INPUTS.r * INPUTS.T)
    assert res.expected_ST == pytest.approx(fwd, rel=1e-12)


def test_common_random_numbers_with_gbm(synthetic_result):
    g = gbm.price_gbm(INPUTS, seed=42)
    np.testing.assert_array_equal(synthetic_result.Z, g.Z)


def test_deterministic_for_fixed_seed(synthetic_result):
    again = mixture.price_mixture(INPUTS, returns=RETURNS, seed=42)
    assert again.call == synthetic_result.call
    assert again.put == synthetic_result.put
    assert again.cf_call == synthetic_result.cf_call
    np.testing.assert_array_equal(again.labels, synthetic_result.labels)


def test_synthetic_run_has_no_warnings(synthetic_result):
    assert synthetic_result.warnings == []


def test_zero_variance_put_warning():
    deep_itm = make_inputs(S0=100.0, K=1.0, r=0.04, sigma=0.25, T=1.0)
    res = mixture.price_mixture(deep_itm, returns=RETURNS, n=20_000)
    assert (res.put_payoff == 0).all()
    assert res.put.std_error == 0.0 and res.put.ci_width == 0.0
    assert any("put payoff" in w and "zero width" in w for w in res.warnings)


def test_bic_warning_for_single_normal_data():
    returns = np.random.default_rng(5).normal(0.0005, 0.012, 3_000)
    res = mixture.price_mixture(INPUTS, returns=returns, n=5_000)
    assert not res.fit.bic_prefers_mixture  # data really are a single normal
    assert any("not preferred by BIC" in w for w in res.warnings)


def test_injected_loader_used_when_returns_missing():
    idx = pd.bdate_range("2024-01-01", periods=400, name="Date")
    prices = 100.0 * np.exp(np.cumsum(RETURNS[:400]))
    calls = {}

    def loader(ticker, start=None, end=None):
        calls["args"] = (ticker, start, end)
        return pd.DataFrame({"Close": prices}, index=idx), DataSource("snapshot")

    res = mixture.price_mixture(INPUTS, n=5_000, price_loader=loader)
    assert calls["args"] == (INPUTS.ticker, INPUTS.start, INPUTS.end)
    assert res.fit.n_obs == 399


# --- end to end on real snapshot ---------------------------------------------


@pytest.fixture
def offline(monkeypatch):
    def _fail(symbol):
        raise ConnectionError("network disabled in tests")

    monkeypatch.setattr(data, "_fetch_live", _fail)


def test_end_to_end_aapl_snapshot(offline):
    inp = build_inputs("AAPL", "2023-01-01", "2024-12-31")
    res = mixture.price_mixture(inp)

    assert res.fit.n_obs == inp.n_obs - 1
    assert res.call.price > 0 and res.put.price > 0
    assert res.cf_call > 0 and res.cf_put > 0
    assert abs(res.call.price - res.cf_call) < 4 * res.call.std_error
    assert abs(res.put.price - res.cf_put) < 4 * res.put.std_error

    table = convergence_table(res.discounted_call_payoffs, benchmark=res.cf_call)
    assert table["n"].tolist() == [1_000, 5_000, 10_000, 50_000, 100_000]
    assert "abs_error_vs_benchmark" in table.columns
    assert table["estimate"].iloc[-1] == pytest.approx(res.call.price)


# --- step 6 helpers --------------------------------------------------------------


def test_delta_bic_and_annual_vols():
    fit = make_fit(0.7, (0.0, 0.0), (0.01, 0.03))
    assert fit.delta_bic == pytest.approx(1.0)
    assert fit.annual_vols == pytest.approx((0.01 * math.sqrt(252), 0.03 * math.sqrt(252)))


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("r,T", [(0.04, 1.0), (0.0, 0.5), (0.07, 5.0)])
def test_expected_terminal_price_equals_forward(r, T, method):
    fit = make_fit(0.85, (0.0006, -0.002), (0.011, 0.024))
    rn = mixture.risk_neutral_params(fit, r, T, drift_method=method)
    assert mixture.expected_terminal_price(100.0, rn) == pytest.approx(
        100.0 * math.exp(r * T), rel=1e-12
    )


def test_smile_flat_for_degenerate_mixture():
    s = 0.015
    rn = mixture.risk_neutral_params(make_fit(0.6, (0.0003, 0.0003), (s, s)), 0.04, 1.0)
    smile = mixture.implied_vol_smile(100.0, 0.04, 1.0, rn)
    assert len(smile) == len(mixture.SMILE_MONEYNESS) == 41
    assert smile["moneyness"].iloc[0] == pytest.approx(0.6)
    assert smile["moneyness"].iloc[-1] == pytest.approx(1.4)
    np.testing.assert_allclose(smile["implied_vol"], s * math.sqrt(252), rtol=1e-6)


def test_smile_curves_for_fat_tailed_mixture():
    rn = mixture.risk_neutral_params(make_fit(0.85, (0.0006, -0.002), (0.011, 0.03)), 0.04, 0.5)
    iv = mixture.implied_vol_smile(100.0, 0.04, 0.5, rn)["implied_vol"].to_numpy()
    assert np.isfinite(iv).all()
    atm = iv[np.argmin(np.abs(mixture.SMILE_MONEYNESS - 1.0))]
    assert iv[0] > atm  # downside wing above the money: a skew/smile, not flat
    assert np.ptp(iv) > 0.01


def test_smile_rejects_bad_moneyness():
    rn = mixture.risk_neutral_params(make_fit(0.6, (0.0, 0.0), (0.01, 0.02)), 0.04, 1.0)
    with pytest.raises(ValueError):
        mixture.implied_vol_smile(100.0, 0.04, 1.0, rn, moneyness=[0.0, 1.0])


def test_paths_frame_has_regimes(synthetic_result):
    res = synthetic_result
    frame = mixture.paths_frame(res, rows=10)
    assert len(frame) == 10
    assert list(frame["path"]) == list(range(1, 11))
    expected = np.where(res.labels[:10] == 1, "Calm", "Turbulent")
    assert list(frame["regime"]) == list(expected)
    np.testing.assert_array_equal(frame["S_T"], res.S_T[:10])
    np.testing.assert_allclose(frame["discounted_put"], res.discounted_put_payoffs[:10])
    assert len(mixture.paths_frame(res)) == res.n


def test_model_comparison_and_takeaways(synthetic_result):
    g = gbm.price_gbm(INPUTS)
    m = synthetic_result
    t = mixture.model_comparison(g, m)
    assert list(t["option"]) == ["Call", "Put"]
    assert list(t.columns) == mixture.COMPARISON_COLUMNS
    call = t.iloc[0]
    assert call["diff"] == pytest.approx(m.call.price - g.call.price)
    assert call["diff_pct"] == pytest.approx(call["diff"] / g.call.price)
    assert call["black_scholes"] == pytest.approx(g.bs_call)

    bullets = mixture.key_takeaways(INPUTS, g, m)
    assert 3 <= len(bullets) <= 4
    text = " ".join(bullets)
    assert "nan" not in text.lower()
    assert f"${m.put.price:,.2f}" in text and f"${g.put.price:,.2f}" in text
    assert "Put-call parity" in text


def test_takeaways_for_worthless_put():
    inputs = make_inputs(S0=250.0, K=3.0, r=0.04, sigma=0.2, T=1.0)
    g = gbm.price_gbm(inputs, n=20_000)
    m = mixture.price_mixture(inputs, returns=RETURNS, n=20_000)
    bullets = mixture.key_takeaways(inputs, g, m)
    assert any("essentially zero" in b for b in bullets)
    assert "nan" not in " ".join(bullets).lower()


def test_describe_tails_follows_the_numbers(synthetic_result):
    g = gbm.price_gbm(INPUTS)
    text = mixture.describe_tails(g, synthetic_result, INPUTS.S0)
    assert "99.9th percentiles" in text
    tails_g = analytics.tail_probabilities(g.S_T, INPUTS.S0)
    tails_m = analytics.tail_probabilities(synthetic_result.S_T, INPUTS.S0)
    fatter = [k for k in tails_g if tails_m[k] > tails_g[k]]
    if len(fatter) == len(tails_g):
        assert "fatter tails at every threshold" in text
    elif fatter:
        assert all(k in text for k in fatter)
    else:
        assert "less tail mass" in text


# --- results summary (tab 4 download) -----------------------------------------


def test_results_summary_has_one_row_per_model_and_option(synthetic_result):
    g = gbm.price_gbm(INPUTS, n=20_000, seed=7)
    m = synthetic_result
    out = mixture.results_summary(INPUTS, g, m)
    assert list(out.columns) == mixture.SUMMARY_COLUMNS
    assert list(zip(out["model"], out["option"], strict=True)) == [
        ("GBM", "Call"),
        ("GBM", "Put"),
        ("Mixture", "Call"),
        ("Mixture", "Put"),
    ]
    gbm_call, mix_put = out.iloc[0], out.iloc[3]
    assert gbm_call["mc_price"] == g.call.price
    assert gbm_call["benchmark"] == g.bs_call
    assert gbm_call["implied_vol"] == INPUTS.sigma
    assert mix_put["ci_low"] == m.put.ci_low and mix_put["ci_high"] == m.put.ci_high
    assert mix_put["benchmark"] == m.cf_put
    assert mix_put["implied_vol"] == m.implied_vol_put
    assert np.allclose(out["mc_minus_benchmark"], out["mc_price"] - out["benchmark"])
    assert (out["S0"] == INPUTS.S0).all() and (out["K"] == INPUTS.K).all()
    assert (out["drift_method"] == m.drift_method).all()
    assert (out["n"] == g.n).all()
