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
