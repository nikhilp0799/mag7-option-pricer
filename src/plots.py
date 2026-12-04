"""Plotly figure builders for the Streamlit UI.

Colours are assigned by role and defined once here. Each role has a light and
a dark variant, chosen for the matching surface: pass ``dark=True`` when the
app runs in a dark theme. Both sets pass the categorical palette checks
(lightness band, chroma, colour-blind separation). In light mode the strike
and spot hues are below 3:1 contrast, so their lines always carry direct text
labels. Text uses the theme's ink, never a series colour.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from datetime import date

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from scipy.stats import norm

PALETTE: dict[str, dict[str, str]] = {
    "light": {
        "primary": "#257de0",  # price / return series
        "strike": "#f47230",  # strike K
        "spot": "#00b894",  # spot S0
        "normal": "#6a4ce2",  # fitted normal / GBM
        "mixture": "#ee7fac",  # fitted mixture (step 6)
    },
    "dark": {
        "primary": "#338ced",
        "strike": "#e76624",
        "spot": "#00a888",
        "normal": "#9887ef",
        "mixture": "#e24d8b",
    },
}

FIG_HEIGHT = 380
GRID_COLOR = "rgba(128, 128, 128, 0.18)"


def colors(dark: bool = False) -> dict[str, str]:
    """Role -> hex for the light or dark theme."""
    return PALETTE["dark" if dark else "light"]


def _close_series(prices: pd.Series | pd.DataFrame) -> pd.Series:
    if isinstance(prices, pd.DataFrame):
        prices = prices["Close"]
    return pd.Series(prices, dtype=float).dropna()


def _style(fig: go.Figure, x_title: str, y_title: str, show_legend: bool) -> go.Figure:
    """Shared, recessive chart chrome: thin grid, no zero line, compact margins."""
    fig.update_layout(
        height=FIG_HEIGHT,
        margin={"l": 10, "r": 10, "t": 30, "b": 10},
        showlegend=show_legend,
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "left", "x": 0},
        hoverlabel={"namelength": -1},
        bargap=0.04,
    )
    fig.update_xaxes(title_text=x_title, gridcolor=GRID_COLOR, zeroline=False)
    fig.update_yaxes(title_text=y_title, gridcolor=GRID_COLOR, zeroline=False)
    return fig


def price_history_fig(
    prices: pd.Series | pd.DataFrame,
    S0: float,
    K: float,
    start: date | str | None = None,
    end: date | str | None = None,
    q: float = 0.60,
    dark: bool = False,
) -> go.Figure:
    """Adjusted close over the window, with dashed horizontal lines at K and S0.

    Traces: [adjusted close, strike K, spot S0].
    """
    c = colors(dark)
    p = _close_series(prices)
    fig = go.Figure(
        go.Scatter(
            x=p.index,
            y=p.to_numpy(),
            mode="lines",
            name="Adjusted close",
            line={"color": c["primary"], "width": 2},
            hovertemplate="%{x|%Y-%m-%d}<br>Close $%{y:,.2f}<extra></extra>",
        )
    )
    # K and S0 are dashed traces labelled in the legend, so their labels can
    # never collide with the price line.
    x_span = [p.index[0], p.index[-1]]
    fig.add_trace(
        go.Scatter(
            x=x_span,
            y=[K, K],
            mode="lines",
            name=f"Strike K = {q * 100:g}th pct (${K:,.2f})",
            line={"color": c["strike"], "width": 2, "dash": "dash"},
            hovertemplate=f"Strike K ${K:,.2f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=x_span,
            y=[S0, S0],
            mode="lines",
            name=f"Spot S0 = ${S0:,.2f}",
            line={"color": c["spot"], "width": 2, "dash": "dot"},
            hovertemplate=f"Spot S0 ${S0:,.2f}<extra></extra>",
        )
    )
    if start is not None and end is not None:
        fig.update_xaxes(range=[pd.Timestamp(start), pd.Timestamp(end)])
    fig.update_xaxes(showspikes=True, spikemode="across", spikethickness=1, spikedash="solid")
    fig.update_layout(hovermode="x")
    return _style(fig, "Date", "Adjusted close (USD)", show_legend=True)


def price_distribution_fig(
    prices: pd.Series | pd.DataFrame, K: float, q: float = 0.60, dark: bool = False, nbins: int = 60
) -> go.Figure:
    """Histogram of price LEVELS with a vertical line at the strike quantile."""
    c = colors(dark)
    p = _close_series(prices)
    fig = go.Figure(
        go.Histogram(
            x=p.to_numpy(),
            nbinsx=nbins,
            name="Adjusted closes",
            marker={"color": c["primary"]},
            hovertemplate="$%{x}<br>%{y} days<extra></extra>",
        )
    )
    fig.add_vline(
        x=K,
        line={"color": c["strike"], "width": 2, "dash": "dash"},
        annotation_text=f"{q * 100:g}% of closes ≤ K (${K:,.2f})",
        annotation_position="top left",
        annotation_yshift=22,  # above the plot area, clear of the tallest bar
        name="Strike K",
    )
    fig = _style(fig, "Adjusted close (USD)", "Trading days (count)", show_legend=False)
    fig.update_layout(margin={"t": 50})
    return fig


DensityFn = Callable[[np.ndarray], np.ndarray]


def returns_distribution_fig(
    returns,
    extra_densities: Mapping[str, DensityFn] | None = None,
    dark: bool = False,
    nbins: int = 80,
) -> go.Figure:
    """Density histogram of daily log returns with a fitted normal curve.

    ``extra_densities`` maps a legend name to a callable ``pdf(x)``, each drawn
    as another curve, e.g. ``{"Two-component mixture": fit.pdf}`` in step 6.
    """
    c = colors(dark)
    x = np.asarray(returns, dtype=float)
    x = x[np.isfinite(x)]
    mu, sd = float(x.mean()), float(x.std(ddof=1))
    pad = 0.1 * (x.max() - x.min())
    grid = np.linspace(x.min() - pad, x.max() + pad, 400)

    fig = go.Figure(
        go.Histogram(
            x=x,
            nbinsx=nbins,
            histnorm="probability density",
            name="Daily log returns",
            marker={"color": c["primary"]},
            opacity=0.75,
            hovertemplate="Return %{x}<br>Density %{y:.2f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=grid,
            y=norm.pdf(grid, loc=mu, scale=sd),
            mode="lines",
            name=f"Normal fit (μ = {mu:.3%}, σ = {sd:.3%})",
            line={"color": c["normal"], "width": 2},
            hovertemplate="Return %{x:.2%}<br>Density %{y:.2f}<extra>Normal</extra>",
        )
    )
    extra = dict(extra_densities or {})
    extra_colors = [c["mixture"], c["spot"], c["strike"]]  # fixed order, never cycled
    if len(extra) > len(extra_colors):
        raise ValueError(f"At most {len(extra_colors)} extra densities are supported.")
    for i, (name, pdf) in enumerate(extra.items()):
        fig.add_trace(
            go.Scatter(
                x=grid,
                y=np.asarray(pdf(grid), dtype=float),
                mode="lines",
                name=name,
                line={"color": extra_colors[i], "width": 2},
                hovertemplate=f"Return %{{x:.2%}}<br>Density %{{y:.2f}}<extra>{name}</extra>",
            )
        )
    fig.update_xaxes(tickformat=".1%")
    return _style(fig, "Daily log return", "Probability density", show_legend=True)
