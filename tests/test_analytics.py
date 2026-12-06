"""Offline tests for model-agnostic pricing analytics."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from src import analytics
from src.analytics import MCEstimate

# --- Black-Scholes -----------------------------------------------------------


def test_black_scholes_reference_values():
    call, put = analytics.black_scholes(100, 100, 0.05, 0.2, 1)
    assert call == pytest.approx(10.4506, abs=1e-3)
    assert put == pytest.approx(5.5735, abs=1e-3)


@pytest.mark.parametrize(
    "S0,K,r,sigma,T",
    [
        (100, 100, 0.05, 0.2, 1),
        (120, 100, 0.03, 0.35, 0.5),
        (50, 80, 0.0, 0.6, 2),
        (10, 9, -0.01, 0.1, 5),
    ],
)
def test_black_scholes_exact_parity(S0, K, r, sigma, T):
    call, put = analytics.black_scholes(S0, K, r, sigma, T)
    assert analytics.parity_gap(call, put, S0, K, r, T) == pytest.approx(0.0, abs=1e-10)
    assert call >= max(S0 - K * math.exp(-r * T), 0.0) - 1e-12
    assert put >= 0.0


@pytest.mark.parametrize("bad", [{"S0": 0}, {"K": -1}, {"sigma": 0}, {"T": 0}])
def test_black_scholes_rejects_bad_inputs(bad):
    args = {"S0": 100, "K": 100, "r": 0.05, "sigma": 0.2, "T": 1, **bad}
    with pytest.raises(ValueError):
        analytics.black_scholes(**args)


def test_parity_gap_formula():
    gap = analytics.parity_gap(12.0, 3.0, 100.0, 95.0, 0.04, 1.0)
    assert gap == pytest.approx(12.0 - 3.0 - (100.0 - 95.0 * math.exp(-0.04)))


# --- mc_estimate -------------------------------------------------------------


def test_mc_estimate_known_array():
    x = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    est = analytics.mc_estimate(x, conf=0.95)
    se = np.std(x, ddof=1) / math.sqrt(5)  # sqrt(2.5) / sqrt(5)
    z = norm.ppf(0.975)
    assert isinstance(est, MCEstimate)
    assert est.price == 3.0
    assert est.std_error == pytest.approx(se)
    assert est.std_error == pytest.approx(math.sqrt(0.5))
    assert est.ci_low == pytest.approx(3.0 - z * se)
    assert est.ci_high == pytest.approx(3.0 + z * se)
    assert est.n == 5
    assert est.conf == 0.95
    assert est.contains(3.0)
    assert est.ci_width == pytest.approx(2 * z * se)


def test_mc_estimate_99_wider_than_95():
    x = np.random.default_rng(0).exponential(5.0, 10_000)
    e95 = analytics.mc_estimate(x, conf=0.95)
    e99 = analytics.mc_estimate(x, conf=0.99)
    assert e99.price == e95.price
    assert e99.std_error == e95.std_error
    assert e99.ci_width > e95.ci_width
    assert e99.ci_low < e95.ci_low and e99.ci_high > e95.ci_high


@pytest.mark.parametrize("conf", [0.0, 1.0, 1.5])
def test_mc_estimate_rejects_bad_conf(conf):
    with pytest.raises(ValueError, match="Confidence"):
        analytics.mc_estimate([1.0, 2.0], conf=conf)


def test_mc_estimate_rejects_too_few_or_nan():
    with pytest.raises(ValueError):
        analytics.mc_estimate([1.0])
    with pytest.raises(ValueError):
        analytics.mc_estimate([1.0, np.nan])


def test_mc_estimate_is_frozen():
    est = analytics.mc_estimate([1.0, 2.0, 3.0])
    with pytest.raises(AttributeError):
        est.price = 0.0


# --- convergence -------------------------------------------------------------

PAYOFFS = np.maximum(np.random.default_rng(1).lognormal(0.0, 0.3, 100_000) - 1.0, 0.0)


def test_convergence_path_shape_and_monotone_n():
    path = analytics.convergence_path(PAYOFFS)
    assert list(path.columns) == ["n", "estimate", "std_error", "ci_low", "ci_high"]
    assert path["n"].is_monotonic_increasing
    assert path["n"].is_unique
    assert path["n"].iloc[0] == 100
    assert path["n"].iloc[-1] == len(PAYOFFS)
    assert 150 <= len(path) <= 200
    assert (path["ci_low"] <= path["estimate"]).all()
    assert (path["estimate"] <= path["ci_high"]).all()


def test_convergence_path_last_point_matches_full_sample():
    path = analytics.convergence_path(PAYOFFS)
    full = analytics.mc_estimate(PAYOFFS)
    last = path.iloc[-1]
    assert last["estimate"] == pytest.approx(PAYOFFS.mean(), rel=1e-12)
    assert last["std_error"] == pytest.approx(full.std_error, rel=1e-9)


def test_convergence_path_matches_direct_computation():
    path = analytics.convergence_path(PAYOFFS, n_points=25)
    for _, row in path.iterrows():
        direct = analytics.mc_estimate(PAYOFFS[: int(row["n"])])
        assert row["estimate"] == pytest.approx(direct.price, rel=1e-10)
        assert row["std_error"] == pytest.approx(direct.std_error, rel=1e-8)


def test_convergence_path_se_scales_with_inverse_sqrt_n():
    path = analytics.convergence_path(PAYOFFS)
    se_1k = path.loc[(path["n"] - 1_000).abs().idxmin(), "std_error"]
    se_100k = path.loc[(path["n"] - 100_000).abs().idxmin(), "std_error"]
    assert 0.07 < se_100k / se_1k < 0.13


def test_convergence_path_small_sample():
    path = analytics.convergence_path(PAYOFFS[:50])
    assert path["n"].iloc[0] == 50
    assert path["n"].iloc[-1] == 50


def test_convergence_table_rows_and_first_n_draws():
    table = analytics.convergence_table(PAYOFFS)
    assert list(table.columns) == ["n", "estimate", "std_error", "ci_low", "ci_high", "ci_width"]
    assert table["n"].tolist() == [1_000, 5_000, 10_000, 50_000, 100_000]
    for _, row in table.iterrows():
        n = int(row["n"])
        assert row["estimate"] == pytest.approx(PAYOFFS[:n].mean())
        assert row["ci_width"] == pytest.approx(row["ci_high"] - row["ci_low"])


def test_convergence_table_skips_sizes_above_n():
    table = analytics.convergence_table(PAYOFFS[:20_000])
    assert table["n"].tolist() == [1_000, 5_000, 10_000]


def test_convergence_table_benchmark_column():
    assert "abs_error_vs_benchmark" not in analytics.convergence_table(PAYOFFS).columns
    bench = 0.1
    table = analytics.convergence_table(PAYOFFS, benchmark=bench)
    assert "abs_error_vs_benchmark" in table.columns
    expected = (table["estimate"] - bench).abs()
    pd.testing.assert_series_equal(table["abs_error_vs_benchmark"], expected, check_names=False)


def test_convergence_table_empty_when_all_sizes_too_large():
    table = analytics.convergence_table(PAYOFFS[:500], benchmark=1.0)
    assert table.empty
    assert "abs_error_vs_benchmark" in table.columns


# --- return summary ----------------------------------------------------------


def test_return_summary_values():
    from scipy.stats import kurtosis, skew

    x = np.random.default_rng(3).standard_t(df=4, size=5_000) * 0.01
    table = analytics.return_summary(x)
    assert table["Statistic"].tolist() == [
        "Count",
        "Mean",
        "Std dev",
        "Skewness",
        "Excess kurtosis",
        "Min",
        "Max",
    ]
    vals = dict(zip(table["Statistic"], table["Value"], strict=True))
    assert vals["Count"] == 5_000
    assert vals["Std dev"] == pytest.approx(np.std(x, ddof=1))
    assert vals["Skewness"] == pytest.approx(skew(x, bias=False))
    assert vals["Excess kurtosis"] == pytest.approx(kurtosis(x, bias=False))
    assert vals["Excess kurtosis"] > 0  # Student-t is fat-tailed
    assert vals["Min"] == x.min() and vals["Max"] == x.max()


def test_return_summary_rejects_tiny_sample():
    with pytest.raises(ValueError):
        analytics.return_summary([0.01, 0.02])


# --- binning -------------------------------------------------------------------

DRAWS = np.random.default_rng(7).standard_normal(100_000)


def test_binned_density_integrates_to_one():
    h = analytics.binned_histogram(DRAWS, bins=100)
    assert len(h.heights) == 100 and len(h.edges) == 101
    assert np.sum(h.heights * h.widths) == pytest.approx(1.0, abs=1e-12)
    assert h.coverage == pytest.approx(1.0)
    # The density matches the N(0, 1) pdf near the centre.
    centre = np.argmin(np.abs(h.centers))
    assert h.heights[centre] == pytest.approx(norm.pdf(0.0), rel=0.05)


def test_binned_density_with_clip_integrates_to_coverage():
    h = analytics.binned_histogram(DRAWS, bins=80, clip=(0.001, 0.999))
    area = np.sum(h.heights * h.widths)
    assert area == pytest.approx(h.coverage, abs=1e-12)
    assert 0.997 <= h.coverage <= 0.999


def test_binned_probability_and_count_norms():
    x = np.array([0.0, 0.1, 0.2, 0.9, 1.0])
    h = analytics.binned_histogram(x, edges=np.array([0.0, 0.5, 1.0]), norm="count")
    assert list(h.counts) == [3, 2] and list(h.heights) == [3.0, 2.0]
    p = analytics.binned_histogram(x, edges=np.array([0.0, 0.5, 1.0]), norm="probability")
    assert list(p.heights) == pytest.approx([0.6, 0.4])
    assert list(p.centers) == pytest.approx([0.25, 0.75])


def test_bin_edges_are_common_across_samples():
    a, b = DRAWS, 2.0 + 3.0 * DRAWS
    edges = analytics.bin_edges(a, b, bins=50)
    assert edges[0] == pytest.approx(min(a.min(), b.min()))
    assert edges[-1] == pytest.approx(max(a.max(), b.max()))
    ha = analytics.binned_histogram(a, edges=edges)
    hb = analytics.binned_histogram(b, edges=edges)
    np.testing.assert_array_equal(ha.edges, hb.edges)


def test_binning_constant_data_and_bad_arguments():
    h = analytics.binned_histogram(np.full(10, 5.0), bins=10)
    assert h.counts.sum() == 10
    with pytest.raises(ValueError):
        analytics.binned_histogram(DRAWS, bins=analytics.MAX_BINS + 1)
    with pytest.raises(ValueError):
        analytics.binned_histogram([np.nan, np.inf])
    with pytest.raises(ValueError):
        analytics.binned_histogram(DRAWS, norm="percent")
    with pytest.raises(ValueError):
        analytics.bin_edges(DRAWS, clip=(0.9, 0.1))


# --- terminal-price summaries --------------------------------------------------


def test_terminal_summary_values():
    s = np.arange(1.0, 101.0)  # 1..100
    out = analytics.terminal_summary(s, K=80.0)
    assert out["mean"] == pytest.approx(50.5)
    assert out["median"] == pytest.approx(50.5)
    assert out["p05"] == pytest.approx(np.quantile(s, 0.05))
    assert out["p95"] == pytest.approx(np.quantile(s, 0.95))
    assert out["prob_above_strike"] == pytest.approx(0.20)


def test_tail_probabilities():
    s = np.array([50.0, 70.0, 90.0, 100.0, 110.0, 150.0, 200.0, 95.0, 85.0, 79.0])
    out = analytics.tail_probabilities(s, S0=100.0)
    assert list(out) == ["P(S_T < 0.8·S0)", "P(S_T < 0.6·S0)", "P(S_T > 1.4·S0)"]
    assert out["P(S_T < 0.8·S0)"] == pytest.approx(0.3)  # 50, 70, 79
    assert out["P(S_T < 0.6·S0)"] == pytest.approx(0.1)  # 50
    assert out["P(S_T > 1.4·S0)"] == pytest.approx(0.2)  # 150, 200
    with pytest.raises(ValueError):
        analytics.tail_probabilities(s, 100.0, levels=[("=", 1.0)])


def test_zero_payoff_share_and_forward():
    assert analytics.zero_payoff_share([0.0, 0.0, 1.0, 2.0]) == pytest.approx(0.5)
    assert analytics.forward_price(100.0, 0.05, 2.0) == pytest.approx(100 * math.exp(0.1))


# --- benchmark comparison and validation ----------------------------------------


def _est(price: float, se: float) -> MCEstimate:
    return MCEstimate(price, se, price - 1.96 * se, price + 1.96 * se, 10_000, 0.95)


def test_benchmark_comparison_rows_and_zero_se():
    t = analytics.benchmark_comparison(
        {"Call": (_est(10.2, 0.1), 10.0), "Put": (_est(0.0, 0.0), 1e-12)}
    )
    assert list(t.columns) == analytics.BENCHMARK_COLUMNS
    call, put = t.iloc[0], t.iloc[1]
    assert call["error"] == pytest.approx(0.2)
    assert call["z_score"] == pytest.approx(2.0)
    assert math.isnan(put["z_score"])


def _mart(error: float, se: float, S0: float = 100.0) -> analytics.MartingaleTest:
    return analytics.MartingaleTest(discounted_mean=S0 + error, S0=S0, std_error=se, n=10_000)


def test_martingale_test_matches_definition():
    rng = np.random.default_rng(7)
    S_T = 100.0 * np.exp(0.03 - 0.02 + 0.2 * rng.standard_normal(20_000))
    r, T, S0 = 0.03, 1.0, 100.0
    m = analytics.martingale_test(S_T, r, T, S0)
    x = math.exp(-r * T) * S_T
    se = x.std(ddof=1) / math.sqrt(x.size)
    assert m.n == 20_000
    assert m.discounted_mean == pytest.approx(x.mean(), rel=1e-14)
    assert m.std_error == pytest.approx(se, rel=1e-14)
    assert m.z == pytest.approx((x.mean() - S0) / se, rel=1e-12)
    assert m.error == pytest.approx(x.mean() - S0)
    assert m.pct == pytest.approx(abs(x.mean() - S0) / S0)
    assert m.passed == (abs(m.z) <= 3.0)


def test_martingale_test_z_threshold_and_zero_se():
    assert _mart(0.30, 0.10).passed  # z = 3.0 exactly: passes (|z| <= 3)
    assert not _mart(0.31, 0.10).passed
    assert not _mart(-0.31, 0.10).passed
    assert _mart(0.0, 0.0).z == 0.0 and _mart(0.0, 0.0).passed
    assert math.isinf(_mart(0.1, 0.0).z) and not _mart(0.1, 0.0).passed


def test_validation_checks_pass_and_fail():
    # A 1% martingale error is fine when SE is large (z = 1), and a 0.1% one fails
    # when SE is tiny (z = 10): the test is about noise, not a fixed % of S0.
    ok = analytics.validation_checks(
        _est(10.0, 0.05), _est(5.0, 0.05), 10.02, 4.99, _mart(1.0, 1.0), 1.0
    )
    assert [c.passed for c in ok] == [True, True, True, True]
    assert "Black-Scholes call" in ok[0].label
    for check in ok[2:]:
        assert "error +$1.0000 (1.000% of S0), z = +1.00, within Monte Carlo noise" in check.detail

    bad = analytics.validation_checks(
        _est(10.0, 0.05), _est(5.0, 0.05), 11.0, 4.0, _mart(0.1, 0.01), 0.1, benchmark_name="CF"
    )
    assert [c.passed for c in bad] == [False, False, False, False]
    assert bad[0].label.startswith("CF call")
    assert "z = +10.00, outside Monte Carlo noise" in bad[3].detail
    assert [c.label for c in bad[2:]] == ["Put-call parity", "Martingale check"]


def test_validation_zero_variance_is_not_a_failure():
    checks = analytics.validation_checks(
        _est(90.0, 0.1), _est(0.0, 0.0), 90.05, 1e-30, _mart(0.0, 0.1), 0.0
    )
    put_check = checks[1]
    assert put_check.passed
    assert "zero width" in put_check.detail


def test_analytic_forward_check():
    S0, r, T = 100.0, 0.04, 2.0
    fwd = S0 * math.exp(r * T)
    good = analytics.analytic_forward_check(fwd * (1 + 1e-13), S0, r, T)
    assert good.passed and good.label == "Analytic forward (exact)"
    assert "exactly risk-neutral" in good.detail
    assert not analytics.analytic_forward_check(fwd * (1 + 1e-6), S0, r, T).passed


def test_implied_vol_nan_without_time_value():
    # A deep in-the-money call priced at its lowest-vol value: sigma is not identified.
    S0, K, r, T = 250.0, 3.0, 0.04, 1.0
    call, _ = analytics.black_scholes(S0, K, r, 1e-4, T)
    assert math.isnan(analytics.implied_volatility(call, S0, K, r, T, "call"))
