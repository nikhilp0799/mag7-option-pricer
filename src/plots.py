"""Plotly figure builders for the Streamlit UI.

Colours are assigned by role and defined once here. Each role has a light and
a dark variant, chosen for the matching surface: pass ``dark=True`` when the
app runs in a dark theme. Both sets pass the categorical palette checks
(lightness band, chroma, colour-blind separation). In light mode the strike
and spot hues are below 3:1 contrast, so their lines always carry direct text
labels. Text uses the theme's ink, never a series colour.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from datetime import date

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.stats import norm

from src.analytics import BinnedHistogram, bin_edges, binned_histogram, zero_payoff_share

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
BENCHMARK_COLOR = "rgba(128, 128, 128, 0.95)"  # neutral: a reference, not a series
HIST_BINS = 100
PRICE_CLIP = (0.001, 0.999)  # simulated prices: show the central 99.8% of paths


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
    styles: Mapping[str, Mapping] | None = None,
) -> go.Figure:
    """Density histogram of daily log returns with a fitted normal curve.

    ``extra_densities`` maps a legend name to a callable ``pdf(x)``, each drawn
    as another curve, e.g. ``{"Two-component mixture": fit.pdf}``. ``styles``
    optionally maps the same names to Plotly line overrides, e.g.
    ``{"dash": "dash"}``.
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
                line={"color": extra_colors[i], "width": 2, **dict((styles or {}).get(name, {}))},
                hovertemplate=f"Return %{{x:.2%}}<br>Density %{{y:.2f}}<extra>{name}</extra>",
            )
        )
    fig.update_xaxes(tickformat=".1%")
    return _style(fig, "Daily log return", "Probability density", show_legend=True)


# --- shared helpers for the simulation tabs --------------------------------------


def _rgba(hex_color: str, alpha: float) -> str:
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i : i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r}, {g}, {b}, {alpha})"


def _bar(
    hist: BinnedHistogram,
    name: str,
    color: str,
    *,
    heights: np.ndarray | None = None,
    opacity: float = 1.0,
    y_fmt: str = ".3g",
    x_fmt: str = ",.2f",
    showlegend: bool = True,
) -> go.Bar:
    """A pre-binned histogram as contiguous bars (never the raw draws)."""
    return go.Bar(
        x=hist.centers,
        y=hist.heights if heights is None else heights,
        width=hist.widths,
        name=name,
        marker={"color": color, "line": {"width": 0}},
        opacity=opacity,
        showlegend=showlegend,
        customdata=np.column_stack([hist.edges[:-1], hist.edges[1:]]),
        hovertemplate=(
            f"%{{customdata[0]:{x_fmt}}} to %{{customdata[1]:{x_fmt}}}"
            f"<br>%{{y:{y_fmt}}}<extra>{name}</extra>"
        ),
    )


def _vline(x: float, y_top: float, name: str, color: str, dash: str) -> go.Scatter:
    """A vertical reference line as a legend-labelled trace (no on-plot text)."""
    return go.Scatter(
        x=[x, x],
        y=[0.0, y_top],
        mode="lines",
        name=name,
        line={"color": color, "width": 2, "dash": dash},
        hovertemplate=f"{name}<extra></extra>",
    )


def _s0_k_lines(S0: float, K: float, y_top: float, c: dict[str, str]) -> list[go.Scatter]:
    return [
        _vline(K, y_top, f"Strike K = ${K:,.2f}", c["strike"], "dash"),
        _vline(S0, y_top, f"Spot S0 = ${S0:,.2f}", c["spot"], "dot"),
    ]


# --- tab 2/3 figures ---------------------------------------------------------------


def standard_normal_fig(Z, dark: bool = False, bins: int = HIST_BINS) -> go.Figure:
    """Binned density of the simulated Z with the exact N(0, 1) pdf.

    Traces: [Z histogram, N(0,1) pdf].
    """
    c = colors(dark)
    hist = binned_histogram(Z, bins=bins)
    grid = np.linspace(hist.edges[0], hist.edges[-1], 400)
    fig = go.Figure(_bar(hist, "Simulated Z (binned density)", c["primary"], x_fmt=".2f"))
    fig.add_trace(
        go.Scatter(
            x=grid,
            y=norm.pdf(grid),
            mode="lines",
            name="N(0, 1) pdf",
            line={"color": c["normal"], "width": 2},
            hovertemplate="z %{x:.2f}<br>pdf %{y:.3f}<extra>N(0, 1)</extra>",
        )
    )
    return _style(fig, "Z", "Probability density", show_legend=True)


def terminal_price_fig(
    S_T,
    S0: float,
    K: float,
    dark: bool = False,
    bins: int = HIST_BINS,
    name: str = "Simulated S_T (GBM)",
    role: str = "normal",
) -> go.Figure:
    """Binned density of simulated terminal prices with lines at K and S0.

    The central 99.8% of paths is binned, so a few extreme draws don't
    flatten the chart. Traces: [S_T histogram, strike K, spot S0].
    """
    c = colors(dark)
    hist = binned_histogram(S_T, bins=bins, clip=PRICE_CLIP)
    fig = go.Figure(_bar(hist, name, c[role]))
    for tr in _s0_k_lines(S0, K, float(hist.heights.max()) * 1.05, c):
        fig.add_trace(tr)
    fig.update_xaxes(tickprefix="$")
    return _style(fig, "Terminal price S_T (USD)", "Probability density", show_legend=True)


def payoff_fig(
    call_payoff, put_payoff, dark: bool = False, bins: int = HIST_BINS, role: str = "normal"
) -> go.Figure:
    """Call and put payoff histograms side by side.

    Only positive payoffs are binned (a zero payoff would be one huge spike);
    bar heights are shares of ALL paths, and each title states the share of
    paths that pay zero. Traces: [call histogram, put histogram].
    """
    c = colors(dark)
    panels = []
    for kind, payoff in (("Call", call_payoff), ("Put", put_payoff)):
        x = np.asarray(payoff, dtype=float)
        panels.append((kind, x, zero_payoff_share(x)))
    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=[f"{k} payoff: {z:.1%} of paths pay 0" for k, _, z in panels],
        horizontal_spacing=0.08,
    )
    for col, (kind, x, _) in enumerate(panels, start=1):
        pos = x[x > 0]
        if pos.size:
            hist = binned_histogram(pos, bins=bins, clip=(0.0, 0.999), norm="count")
            heights = hist.counts / x.size
        else:  # every path pays zero: keep a trace so the panel stays labelled
            hist = binned_histogram(np.zeros(1), bins=1, norm="count")
            heights = np.zeros(1)
            fig.add_annotation(
                text=f"All {x.size:,} {kind.lower()} payoffs are 0",
                xref=f"x{col} domain" if col > 1 else "x domain",
                yref=f"y{col} domain" if col > 1 else "y domain",
                x=0.5,
                y=0.5,
                showarrow=False,
            )
        fig.add_trace(
            _bar(hist, f"{kind} payoff > 0", c[role], heights=heights, y_fmt=".3%"),
            row=1,
            col=col,
        )
        fig.update_xaxes(title_text=f"{kind} payoff at T (USD)", row=1, col=col)
    fig = _style(fig, "", "", show_legend=False)
    fig.update_xaxes(tickprefix="$")
    fig.update_yaxes(tickformat=".2~%")  # e.g. 0.05%, 0.1%: no duplicated rounded ticks
    fig.update_yaxes(title_text="Share of all paths", row=1, col=1)
    fig.update_layout(margin={"t": 40})
    return fig


def terminal_comparison_fig(
    mix_S_T, gbm_S_T, S0: float, K: float, dark: bool = False, bins: int = HIST_BINS
) -> go.Figure:
    """Mixture vs GBM terminal-price densities on common bins, with K and S0.

    Traces: [GBM histogram, mixture histogram, strike K, spot S0].
    """
    c = colors(dark)
    edges = bin_edges(mix_S_T, gbm_S_T, bins=bins, clip=PRICE_CLIP)
    h_gbm = binned_histogram(gbm_S_T, edges=edges)
    h_mix = binned_histogram(mix_S_T, edges=edges)
    fig = go.Figure(
        [
            _bar(h_gbm, "GBM S_T", c["normal"], opacity=0.55),
            _bar(h_mix, "Mixture S_T", c["mixture"], opacity=0.55),
        ]
    )
    y_top = 1.05 * float(max(h_gbm.heights.max(), h_mix.heights.max()))
    for tr in _s0_k_lines(S0, K, y_top, c):
        fig.add_trace(tr)
    fig.update_layout(barmode="overlay")
    fig.update_xaxes(tickprefix="$")
    return _style(fig, "Terminal price S_T (USD)", "Probability density", show_legend=True)


# --- tab 4 figures ---------------------------------------------------------------


def convergence_fig(
    path: pd.DataFrame,
    benchmark: float,
    benchmark_label: str,
    role: str = "normal",
    dark: bool = False,
    conf: float = 0.95,
) -> go.Figure:
    """Running MC estimate vs n (log x) with its CI band and the benchmark.

    ``path`` is ``analytics.convergence_path`` output (about 200 rows).
    Traces: [CI upper (invisible), CI band, running estimate, benchmark].
    """
    c = colors(dark)
    color = c[role]
    n = path["n"].to_numpy()
    fig = go.Figure(
        [
            go.Scatter(
                x=n,
                y=path["ci_high"],
                mode="lines",
                line={"width": 0},
                showlegend=False,
                hoverinfo="skip",
            ),
            go.Scatter(
                x=n,
                y=path["ci_low"],
                mode="lines",
                line={"width": 0},
                fill="tonexty",
                fillcolor=_rgba(color, 0.22),
                name=f"{conf:.0%} CI",
                hoverinfo="skip",
            ),
            go.Scatter(
                x=n,
                y=path["estimate"],
                mode="lines",
                line={"color": color, "width": 2},
                name="Running MC estimate",
                customdata=path[["ci_low", "ci_high"]].to_numpy(),
                hovertemplate=(
                    "n = %{x:,}<br>Estimate $%{y:,.4f}"
                    "<br>CI [$%{customdata[0]:,.4f}, $%{customdata[1]:,.4f}]<extra></extra>"
                ),
            ),
            go.Scatter(
                x=[n[0], n[-1]],
                y=[benchmark, benchmark],
                mode="lines",
                line={"color": BENCHMARK_COLOR, "width": 2, "dash": "dash"},
                name=f"{benchmark_label} ${benchmark:,.4f}",
                hovertemplate=f"{benchmark_label} ${benchmark:,.4f}<extra></extra>",
            ),
        ]
    )
    fig.update_xaxes(type="log", dtick=1)  # one label per decade
    fig.update_yaxes(tickprefix="$")
    fig = _style(fig, "Number of simulations n (log scale)", "Option price", show_legend=True)
    fig.update_layout(height=330, hovermode="x")
    return fig


SESeries = tuple[str, pd.DataFrame, str, str]  # (name, convergence path, role, dash)


def se_loglog_fig(series: Sequence[SESeries], dark: bool = False) -> go.Figure:
    """Standard error vs n on log-log axes, plus a dashed slope -1/2 reference.

    Points with SE = 0 (zero-variance payoffs) can't be drawn on a log axis
    and are dropped; a series with no positive SE is skipped.
    Traces: one per series with any positive SE, then the reference line.
    """
    c = colors(dark)
    fig = go.Figure()
    anchor = None
    for name, path, role, dash in series:
        p = path[path["std_error"] > 0]
        if p.empty:
            continue
        fig.add_trace(
            go.Scatter(
                x=p["n"],
                y=p["std_error"],
                mode="lines",
                name=name,
                line={"color": c[role], "width": 2, "dash": dash},
                hovertemplate=f"n = %{{x:,}}<br>SE $%{{y:.4f}}<extra>{name}</extra>",
            )
        )
        if anchor is None:
            anchor = p
    if anchor is not None:
        n = anchor["n"].to_numpy(dtype=float)
        n_last, se_last = n[-1], float(anchor["std_error"].iloc[-1])
        ref_n = np.array([n[0], n_last])
        fig.add_trace(
            go.Scatter(
                x=ref_n,
                y=se_last * np.sqrt(n_last / ref_n) * 1.6,  # offset so it doesn't overlap
                mode="lines",
                name="Reference slope −½ (SE ∝ 1/√n)",
                line={"color": BENCHMARK_COLOR, "width": 2, "dash": "dash"},
                hoverinfo="skip",
            )
        )
    fig.update_xaxes(type="log", dtick=1)  # one label per decade
    fig.update_yaxes(type="log", dtick=1, tickprefix="$")
    return _style(fig, "Number of simulations n (log scale)", "Standard error (log scale)", True)


def price_comparison_fig(comparison: pd.DataFrame, dark: bool = False) -> go.Figure:
    """Grouped bars of the four prices, call and put in separate panels.

    Calls and puts can differ by orders of magnitude, so each gets its own
    y-axis (small multiples, not a dual axis). MC bars carry CI error bars;
    closed-form bars share their model's hue with a hatch pattern.
    ``comparison`` is ``mixture.model_comparison`` output.
    Traces: 4 per panel, 8 in total.
    """
    c = colors(dark)
    specs = [
        ("GBM Monte Carlo", "gbm_mc", ("gbm_ci_low", "gbm_ci_high"), c["normal"], ""),
        ("Black-Scholes", "black_scholes", None, c["normal"], "/"),
        ("Mixture Monte Carlo", "mix_mc", ("mix_ci_low", "mix_ci_high"), c["mixture"], ""),
        ("Mixture closed form", "mix_closed_form", None, c["mixture"], "/"),
    ]
    rows = comparison.set_index("option")
    fig = make_subplots(rows=1, cols=2, subplot_titles=["Call", "Put"], horizontal_spacing=0.1)
    for col, option in enumerate(("Call", "Put"), start=1):
        row = rows.loc[option]
        tops: list[float] = []
        for name, key, ci, color, pattern in specs:
            value = float(row[key])
            error_y = None
            if ci is not None:
                error_y = {
                    "type": "data",
                    "symmetric": False,
                    "array": [float(row[ci[1]]) - value],
                    "arrayminus": [value - float(row[ci[0]])],
                    "thickness": 1.5,
                    "width": 6,
                }
            fig.add_trace(
                go.Bar(
                    x=[name],
                    y=[value],
                    name=name,
                    legendgroup=name,
                    showlegend=col == 1,
                    marker={
                        "color": color if not pattern else _rgba(color, 0.35),
                        "line": {"color": color, "width": 1.5},
                        "pattern": {"shape": pattern, "fgcolor": color, "solidity": 0.35},
                    },
                    error_y=error_y,
                    hovertemplate=f"{option} · {name}<br>$%{{y:,.4f}}<extra></extra>",
                ),
                row=1,
                col=col,
            )
            # Value label above the bar AND its CI cap, so the two never collide.
            top = float(row[ci[1]]) if ci is not None else value
            tops.append(top)
            fig.add_annotation(
                x=name,
                y=top,
                text=f"${value:,.2f}",
                showarrow=False,
                yshift=12,
                xref="x" if col == 1 else f"x{col}",
                yref="y" if col == 1 else f"y{col}",
            )
        fig.update_yaxes(range=[0, max(tops) * 1.18], row=1, col=col)
    fig = _style(fig, "", "Option price (USD)", show_legend=True)
    fig.update_xaxes(showticklabels=False)
    fig.update_yaxes(tickprefix="$")
    fig.update_yaxes(title_text="", row=1, col=2)
    fig.update_layout(margin={"t": 70}, bargap=0.25, legend={"y": 1.12})
    return fig


def smile_fig(
    smile: pd.DataFrame,
    sigma_gbm: float,
    K_over_S0: float,
    iv_at_K: float,
    dark: bool = False,
) -> go.Figure:
    """Mixture implied-vol smile across K/S0, flat GBM sigma, marker at the actual K.

    ``smile`` is ``mixture.implied_vol_smile`` output. The x-range is fixed to
    the smile's strikes, so the marker is off-chart when K/S0 lies outside it.
    Traces: [mixture implied vol, GBM sigma, actual K].
    """
    c = colors(dark)
    m = smile["moneyness"].to_numpy()
    fig = go.Figure(
        [
            go.Scatter(
                x=m,
                y=smile["implied_vol"],
                mode="lines+markers",
                name="Mixture implied vol (Black-Scholes inversion)",
                line={"color": c["mixture"], "width": 2},
                marker={"size": 5},
                hovertemplate="K/S0 = %{x:.2f}<br>Implied vol %{y:.2%}<extra></extra>",
            ),
            go.Scatter(
                x=[m.min(), m.max()],
                y=[sigma_gbm, sigma_gbm],
                mode="lines",
                name=f"GBM σ = {sigma_gbm:.2%} (flat)",
                line={"color": c["normal"], "width": 2, "dash": "dash"},
                hovertemplate=f"GBM σ {sigma_gbm:.2%}<extra></extra>",
            ),
            go.Scatter(
                x=[K_over_S0],
                y=[iv_at_K],
                mode="markers",
                name=f"Actual strike (K/S0 = {K_over_S0:.2f})",
                marker={
                    "color": c["strike"],
                    "size": 12,
                    "symbol": "diamond",
                    "line": {"width": 2, "color": "white"},
                },
                hovertemplate="K/S0 = %{x:.3f}<br>Implied vol %{y:.2%}<extra>Actual K</extra>",
            ),
        ]
    )
    pad = 0.02 * (m.max() - m.min())
    fig.update_xaxes(range=[m.min() - pad, m.max() + pad], tickformat=".2f")
    fig.update_yaxes(tickformat=".1%")
    return _style(fig, "Moneyness K / S0", "Implied volatility", show_legend=True)
