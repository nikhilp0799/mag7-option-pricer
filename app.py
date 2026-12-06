"""Streamlit entry point for the Mag 7 Option Pricer.

The page is assembled from ``ui/`` (sidebar, cached compute wrappers, one
module per tab); all estimation and pricing logic lives in ``src/``.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.gbm import GBMResult
from src.mixture import MixtureResult
from ui import (
    compute,
    layout,
    sidebar,
    tab_convergence,
    tab_data,
    tab_gbm,
    tab_methodology,
    tab_mixture,
)
from ui.components import error_boundary, is_dark_theme, show_unexpected_error

TAB_LABELS = [
    "① Data & Parameters",
    "② GBM Monte Carlo",
    "③ Mixture Monte Carlo",
    "④ Convergence & Comparison",
    "⑤ Methodology",
]

st.set_page_config(page_title="Mag 7 Option Pricer", page_icon="📈", layout="wide")


def main() -> None:
    settings = sidebar.render()
    layout.render_header()
    layout.render_how_to()

    problem = sidebar.validate(settings)
    if problem:
        st.error(problem)
        st.stop()

    try:
        with st.spinner("Loading prices and estimating parameters…"):
            inputs, window = compute.load_inputs(settings)
    except ValueError as exc:
        st.error(str(exc))
        st.stop()
    except Exception:
        show_unexpected_error("Something went wrong while loading data or estimating parameters.")
        st.stop()

    layout.render_sources(inputs)
    layout.render_window_note(inputs)

    gbm_result: GBMResult | None = None
    mix_result: MixtureResult | None = None
    smile: pd.DataFrame | None = None
    try:
        with st.spinner(f"Running {settings.n:,} Monte Carlo simulations…"):
            gbm_result = compute.gbm_for(settings)
            mix_result = compute.mixture_for(settings)
            smile = compute.smile_for(settings)
    except ValueError as exc:
        st.error(f"Pricing failed: {exc}")
    except Exception:
        show_unexpected_error("Something went wrong while running the simulations.")

    dark = is_dark_theme()
    tabs = st.tabs(TAB_LABELS)
    renderers = (
        lambda: tab_data.render(inputs, window, dark),
        lambda: tab_gbm.render(inputs, gbm_result, settings, dark),
        lambda: tab_mixture.render(inputs, mix_result, gbm_result, window, settings, dark),
        lambda: tab_convergence.render(inputs, gbm_result, mix_result, smile, settings, dark),
        tab_methodology.render,
    )
    for tab, render in zip(tabs, renderers, strict=True):
        with tab, error_boundary():
            render()

    layout.render_footer()


main()
