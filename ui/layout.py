"""Page furniture around the tabs: header, how-to, data-source badges and footer."""

from __future__ import annotations

import streamlit as st

from src import data
from src.params import SHORT_WINDOW_OBSERVATIONS, PricingInputs

APP_TITLE = "Magnificent 7 Option Pricer"
FOOTER = "INFO7374 Trading System Engineering · Final Project"
HOW_TO_STEPS = (
    "**Pick a stock and a date range** in the sidebar (Component I). The window sets S0, "
    "the 60th-percentile strike K, σ and r.",
    "**Optionally open *Model settings*** to change the maturity T, the strike basis, the "
    "risk-free rate, the mixture drift method, N or the seed.",
    "**Read the tabs in order:** tab 1 the inputs, tab 2 GBM Monte Carlo, tab 3 mixture "
    "Monte Carlo, tab 4 convergence and the GBM-vs-mixture comparison.",
    "**Check the method** in tab 5 Methodology, and download paths or the results summary as "
    "CSV from tabs 1 to 4.",
)


def render_header() -> None:
    st.title(APP_TITLE)
    st.caption(
        "INFO7374 Trading System Engineering · Final Project · Monte Carlo pricing of "
        "European options under GBM and a two-component normal mixture"
    )


def render_how_to() -> None:
    with st.expander("How to use this app", expanded=False):
        st.markdown("\n".join(f"{i}. {s}" for i, s in enumerate(HOW_TO_STEPS, start=1)))


DATE_GAP_DAYS = 7  # longer than any weekend + holiday gap between trading days


def window_note(inputs: PricingInputs) -> str | None:
    """Explain the effective window when the data start later or end earlier than asked.

    A gap of a few days is just a weekend or holiday; more than ``DATE_GAP_DAYS``
    means the ticker has no prices that far back (or the data stop before the
    End Date), so the user should know which dates were actually used.
    """
    notes = []
    if (inputs.first_obs - inputs.start).days > DATE_GAP_DAYS:
        notes.append(
            f"{inputs.ticker}'s price history starts on {inputs.first_obs}, after the Start "
            f"Date you chose ({inputs.start})"
        )
    if (inputs.end - inputs.last_obs).days > DATE_GAP_DAYS:
        notes.append(
            f"the latest available close is {inputs.last_obs}, before the End Date you chose "
            f"({inputs.end})"
        )
    if not notes:
        return None
    text = "; ".join(notes)
    return (
        f"{text[0].upper()}{text[1:]}. The window used is {inputs.first_obs} to "
        f"{inputs.last_obs} ({inputs.n_obs:,} closes)."
    )


def render_window_note(inputs: PricingInputs) -> None:
    note = window_note(inputs)
    if note:
        st.info(note)
    if inputs.n_obs < SHORT_WINDOW_OBSERVATIONS:
        st.warning(
            f"Short window: {inputs.n_obs} closes ({inputs.n_obs - 1} daily returns). σ, and "
            "especially the two-component mixture fit (five parameters), are estimated from "
            "very few returns, so treat the prices as illustrative. About three months or "
            f"more ({SHORT_WINDOW_OBSERVATIONS}+ closes) gives steadier estimates."
        )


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
            st.warning(f"Prices: bundled snapshot (last date {last_txt}): {why}")
    with col_r:
        if inputs.r_source == "live":
            st.caption(
                "Risk-free rate: live 13-week T-bill (^IRX, Yahoo Finance), converted to "
                "continuous compounding"
            )
        elif inputs.r_source == "user override":
            st.caption(f"Risk-free rate: user override ({inputs.r:.2%}, continuously compounded)")
        elif inputs.r_source == "snapshot":
            st.warning(f"Risk-free rate: bundled ^IRX snapshot: {why}")
        else:
            st.warning(
                f"Risk-free rate: default {inputs.r:.2%} (continuously compounded): "
                "^IRX unavailable"
            )


def render_footer() -> None:
    st.divider()
    st.caption(FOOTER)
