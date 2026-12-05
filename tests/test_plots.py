"""Tests for the Plotly figure builders."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pytest

from src import plots

IDX = pd.bdate_range("2024-01-01", periods=250, name="Date")
PRICES = pd.Series(
    100 * np.exp(np.cumsum(np.random.default_rng(0).normal(0, 0.01, 250))), index=IDX
)
RETURNS = np.log(PRICES / PRICES.shift(1)).dropna()
K = float(np.quantile(PRICES, 0.60))
S0 = float(PRICES.iloc[-1])


def _strike_shapes(fig: go.Figure, axis: str) -> list:
    """Shapes drawn exactly at K along the given axis ("x" vertical, "y" horizontal)."""
    return [s for s in fig.layout.shapes if getattr(s, f"{axis}0") == K == getattr(s, f"{axis}1")]


def _annotation_texts(fig: go.Figure) -> list[str]:
    return [a.text for a in fig.layout.annotations]


@pytest.mark.parametrize("dark", [False, True])
def test_price_history_fig(dark):
    fig = plots.price_history_fig(PRICES, S0, K, IDX[0], IDX[-1], dark=dark)
    assert isinstance(fig, go.Figure)
    assert len(fig.data) == 3
    close, strike, spot = fig.data
    assert strike.name.startswith("Strike K = 60th pct")
    assert list(strike.y) == [K, K] and strike.line.dash == "dash"
    assert spot.name.startswith("Spot S0") and list(spot.y) == [S0, S0]
    assert fig.layout.yaxis.title.text == "Adjusted close (USD)"
    assert close.line.color == plots.colors(dark)["primary"]
    assert strike.line.color == plots.colors(dark)["strike"]


def test_price_history_accepts_frame():
    fig = plots.price_history_fig(PRICES.to_frame("Close"), S0, K)
    assert len(fig.data[0].y) == len(PRICES)


def test_price_distribution_fig():
    fig = plots.price_distribution_fig(PRICES, K)
    assert isinstance(fig, go.Figure)
    assert len(fig.data) == 1
    assert isinstance(fig.data[0], go.Histogram)
    assert len(_strike_shapes(fig, "x")) == 1
    assert any("60% of closes ≤ K" in t for t in _annotation_texts(fig))
    assert fig.layout.xaxis.title.text == "Adjusted close (USD)"


def test_returns_distribution_fig_normal_overlay():
    fig = plots.returns_distribution_fig(RETURNS)
    assert isinstance(fig, go.Figure)
    assert len(fig.data) == 2
    hist, curve = fig.data
    assert hist.histnorm == "probability density"
    assert curve.name.startswith("Normal fit")
    # The normal curve is a density: it integrates to about 1 over the grid.
    assert np.trapezoid(curve.y, curve.x) == pytest.approx(1.0, abs=0.01)


def test_returns_distribution_fig_extra_density():
    pdf = lambda x: np.full_like(x, 1.0)  # noqa: E731
    fig = plots.returns_distribution_fig(RETURNS, extra_densities={"Two-component mixture": pdf})
    assert len(fig.data) == 3
    assert fig.data[2].name == "Two-component mixture"
    assert fig.data[2].line.color == plots.colors()["mixture"]
    with pytest.raises(ValueError):
        plots.returns_distribution_fig(RETURNS, extra_densities={str(i): pdf for i in range(4)})


def test_palette_roles_complete():
    assert set(plots.PALETTE["light"]) == set(plots.PALETTE["dark"])
    assert {"primary", "strike", "spot"} <= set(plots.PALETTE["light"])


# --- simulation and comparison figures -------------------------------------------

from src import analytics, gbm, mixture  # noqa: E402
from tests.helpers import make_inputs  # noqa: E402

SIM_INPUTS = make_inputs(S0=100.0, K=95.0, r=0.04, sigma=0.25, T=1.0)
GBM_RES = gbm.price_gbm(SIM_INPUTS, n=100_000)
MIX_RES = mixture.price_mixture(
    SIM_INPUTS,
    returns=np.where(
        np.random.default_rng(1).random(5_000) < 0.85,
        np.random.default_rng(2).normal(0.0005, 0.01, 5_000),
        np.random.default_rng(3).normal(-0.002, 0.03, 5_000),
    ),
    n=100_000,
)


def _bars(fig: go.Figure) -> list:
    return [t for t in fig.data if isinstance(t, go.Bar)]


def _assert_binned(fig: go.Figure) -> None:
    """Every bar trace is pre-binned: at most 200 bars, never the raw 100k draws."""
    bars = _bars(fig)
    assert bars
    for b in bars:
        assert len(b.x) <= 200
    assert not any(isinstance(t, go.Histogram) for t in fig.data)


def test_standard_normal_fig():
    fig = plots.standard_normal_fig(GBM_RES.Z)
    assert isinstance(fig, go.Figure)
    assert len(fig.data) == 2
    _assert_binned(fig)
    assert fig.data[1].name == "N(0, 1) pdf"


@pytest.mark.parametrize("dark", [False, True])
def test_terminal_price_fig(dark):
    fig = plots.terminal_price_fig(GBM_RES.S_T, SIM_INPUTS.S0, SIM_INPUTS.K, dark=dark)
    assert len(fig.data) == 3
    _assert_binned(fig)
    bar, strike, spot = fig.data
    assert bar.marker.color == plots.colors(dark)["normal"]
    assert list(strike.x) == [SIM_INPUTS.K, SIM_INPUTS.K]
    assert list(spot.x) == [SIM_INPUTS.S0, SIM_INPUTS.S0]


def test_payoff_fig_titles_report_zero_share():
    fig = plots.payoff_fig(GBM_RES.call_payoff, GBM_RES.put_payoff)
    assert len(fig.data) == 2
    _assert_binned(fig)
    titles = [a.text for a in fig.layout.annotations]
    call_zero = analytics.zero_payoff_share(GBM_RES.call_payoff)
    assert any(t.startswith("Call payoff") and f"{call_zero:.1%}" in t for t in titles)
    assert any(t.startswith("Put payoff") for t in titles)
    # Bar heights are shares of ALL paths, so they sum to the in-the-money share.
    assert np.sum(fig.data[0].y) == pytest.approx(1 - call_zero, abs=0.002)


def test_payoff_fig_all_zero_put():
    fig = plots.payoff_fig(np.ones(1_000), np.zeros(1_000))
    assert len(fig.data) == 2
    texts = [a.text for a in fig.layout.annotations]
    assert any("100.0% of paths pay 0" in t for t in texts)
    assert any("All 1,000 put payoffs are 0" in t for t in texts)


def test_terminal_comparison_fig_shares_bins():
    fig = plots.terminal_comparison_fig(MIX_RES.S_T, GBM_RES.S_T, 100.0, 95.0)
    assert len(fig.data) == 4
    _assert_binned(fig)
    g, m = _bars(fig)
    np.testing.assert_array_equal(g.x, m.x)
    assert fig.layout.barmode == "overlay"


def test_convergence_fig():
    path = analytics.convergence_path(GBM_RES.discounted_call_payoffs)
    fig = plots.convergence_fig(path, GBM_RES.bs_call, "Black-Scholes")
    assert len(fig.data) == 4
    assert len(fig.data[2].x) <= 250  # ~200 points, not 100k
    assert fig.layout.xaxis.type == "log"
    assert list(fig.data[3].y) == [GBM_RES.bs_call, GBM_RES.bs_call]


def test_se_loglog_fig_and_zero_variance_series():
    pc = analytics.convergence_path(GBM_RES.discounted_call_payoffs)
    zero = analytics.convergence_path(np.zeros(1_000))
    fig = plots.se_loglog_fig(
        [("GBM call", pc, "normal", "solid"), ("Worthless put", zero, "normal", "dash")]
    )
    assert len(fig.data) == 2  # zero-SE series skipped, plus the reference line
    assert fig.layout.xaxis.type == "log" and fig.layout.yaxis.type == "log"
    ref = fig.data[-1]
    slope = np.diff(np.log(ref.y)) / np.diff(np.log(ref.x))
    assert slope[0] == pytest.approx(-0.5)


def test_price_comparison_fig():
    comp = mixture.model_comparison(GBM_RES, MIX_RES)
    fig = plots.price_comparison_fig(comp)
    assert len(fig.data) == 8
    mc_bars = [t for t in fig.data if "Monte Carlo" in t.name]
    assert all(t.error_y.array is not None for t in mc_bars)
    assert sum(t.showlegend for t in fig.data) == 4


def test_smile_fig_has_flat_gbm_line():
    smile = mixture.implied_vol_smile(100.0, 0.04, 1.0, MIX_RES.rn)
    fig = plots.smile_fig(smile, 0.25, 0.95, MIX_RES.implied_vol_call)
    assert len(fig.data) == 3
    mix_line, flat, marker = fig.data
    assert len(mix_line.x) == len(smile)
    assert len(set(flat.y)) == 1 and flat.y[0] == 0.25
    assert list(marker.x) == [0.95]


def test_returns_distribution_styles():
    fig = plots.returns_distribution_fig(
        RETURNS,
        extra_densities={"Mixture": MIX_RES.fit.pdf, "Calm": lambda x: x * 0},
        styles={"Calm": {"dash": "dash"}},
    )
    assert len(fig.data) == 4
    assert fig.data[3].line.dash == "dash"
