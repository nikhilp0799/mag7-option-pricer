"""Page furniture around the tabs: header, how-to, data-source badges and footer."""

from __future__ import annotations

import streamlit as st

from src import data
from src.params import PricingInputs

APP_TITLE = "Magnificent 7 Option Pricer"
FOOTER = "INFO7374 Trading System Engineering · Final Project · Nikhil Pandey"
HOW_TO_STEPS = (
    "**Pick a stock and a date range** in the sidebar (Component I). The window sets S0, "
    "the 60th-percentile strike K, σ and r.",
    "**Optionally open *Model settings*** to change the maturity T, the strike basis, the "
    "risk-free rate, the mixture drift method, N or the seed.",
    "**Read the tabs in order:** ① the inputs, ② GBM Monte Carlo, ③ mixture Monte Carlo, "
    "④ convergence and the GBM-vs-mixture comparison.",
    "**Check the method** in ⑤ Methodology, and download paths or the results summary as "
    "CSV from tabs ①–④.",
)


def render_header() -> None:
    st.title(APP_TITLE)
    st.caption(
        "INFO7374 Trading System Engineering — Final Project · Monte Carlo pricing of "
        "European options under GBM and a two-component normal mixture"
    )


def render_how_to() -> None:
    with st.expander("How to use this app", expanded=False):
        st.markdown("\n".join(f"{i}. {s}" for i, s in enumerate(HOW_TO_STEPS, start=1)))


def render_sources(inputs: PricingInputs) -> None:
    why = (
        f"offline mode ({data.OFFLINE_ENV_VAR}=1)" if data.is_offline() else "live data unavailable"
    )
    col_p, col_r = st.columns(2)
    with col_p:
        if inputs.price_source == "live":
            st.caption("Prices: live (Yahoo Finance)")
        else:
            last = inputs.price_snapshot_last_date
            last_txt = last.isoformat() if last else "unknown"
            st.warning(f"Prices: bundled snapshot (last date {last_txt}) — {why}")
    with col_r:
        if inputs.r_source == "live":
            st.caption("Risk-free rate: live 13-week T-bill (^IRX, Yahoo Finance)")
        elif inputs.r_source == "user override":
            st.caption(f"Risk-free rate: user override ({inputs.r:.2%})")
        elif inputs.r_source == "snapshot":
            st.warning(f"Risk-free rate: bundled ^IRX snapshot — {why}")
        else:
            st.warning(f"Risk-free rate: default {inputs.r:.2%} — ^IRX unavailable")


def render_footer() -> None:
    st.divider()
    st.caption(FOOTER)
