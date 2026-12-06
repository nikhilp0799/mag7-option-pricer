"""Rendering building blocks shared by several tabs, and the per-tab error boundary."""

from __future__ import annotations

import traceback
from collections.abc import Callable, Iterator
from contextlib import contextmanager

import pandas as pd
import streamlit as st

from src.analytics import MCEstimate
from src.params import PricingInputs
from ui.format import fmt_ci, fmt_money, fmt_money4, fmt_num

FIRST_ROWS = 10
PATH_LABELS = {
    "path": "Path #",
    "regime": "Regime",
    "Z": "Z",
    "S_T": "S_T",
    "call_payoff": "Call payoff",
    "put_payoff": "Put payoff",
    "discounted_call": "Discounted call",
    "discounted_put": "Discounted put",
}
# client.showErrorDetails values that allow a traceback in the browser.
TRACEBACK_DETAIL_LEVELS = {"full", "stacktrace", True}


def is_dark_theme() -> bool:
    try:
        return st.context.theme.type == "dark"
    except Exception:  # theme info unavailable (e.g. bare or test runs)
        return False


def show_unexpected_error(message: str) -> None:
    """A friendly error; the traceback is shown only if the server config allows it."""
    st.error(f"{message} Try different inputs or reload the page.")
    if st.get_option("client.showErrorDetails") in TRACEBACK_DETAIL_LEVELS:
        with st.expander("Technical details", expanded=False):
            st.code(traceback.format_exc(), language="text")


@contextmanager
def error_boundary(message: str = "Something went wrong while drawing this tab.") -> Iterator[None]:
    """Contain an unexpected error to one tab so the others still render.

    Streamlit's st.stop() and reruns raise BaseException subclasses, so they pass through.
    """
    try:
        yield
    except Exception:
        show_unexpected_error(message)


def chart(fig) -> None:
    # width="stretch" is the non-deprecated form of use_container_width=True.
    st.plotly_chart(fig, width="stretch", theme="streamlit")


def step(number: int, title: str, caption: str) -> None:
    """Sub-section heading quoting the assignment step, plus a one-line caption."""
    st.subheader(f"Step {number} — {title}")
    st.caption(caption)


def first_paths_table(frame: pd.DataFrame) -> None:
    shown = frame.rename(columns=PATH_LABELS)
    formats = {c: "{:,.2f}" for c in shown.columns if c not in ("Path #", "Regime", "Z")}
    st.dataframe(
        shown.style.format({"Z": "{:.4f}", **formats}),
        hide_index=True,
        width="stretch",
    )


def csv_download(label: str, csv_fn: Callable[[], bytes], file_name: str, key: str) -> None:
    # A callable is only run when the button is clicked, so large CSVs are never
    # serialised on a normal rerun; the CSV itself is cached.
    st.download_button(
        label, data=csv_fn, file_name=file_name, mime="text/csv", on_click="ignore", key=key
    )


def price_cards(call: MCEstimate, put: MCEstimate, model: str) -> None:
    left, right = st.columns(2)
    for col, kind, est in ((left, "Call", call), (right, "Put", put)):
        col.metric(
            f"{kind} price ({model} Monte Carlo)",
            fmt_money(est.price),
            delta=f"{est.conf:.0%} CI {fmt_ci(est.ci_low, est.ci_high)}",
            delta_color="off",
            delta_arrow="off",
            help=f"Standard error {fmt_money4(est.std_error)} with N = {est.n:,} paths.",
            border=True,
        )


def results_table(rows: pd.DataFrame, bench: str, short: str, extra: dict | None = None) -> None:
    """Format ``analytics.benchmark_comparison`` output as the results table."""
    table = pd.DataFrame(
        {
            "Option": rows["option"],
            "MC price": rows["mc_price"].map(fmt_money),
            "Std error": rows["std_error"].map(fmt_money4),
            "95% CI": [fmt_ci(lo, hi) for lo, hi in zip(rows.ci_low, rows.ci_high, strict=True)],
            bench: rows["benchmark"].map(fmt_money4),
            f"MC − {short}": rows["error"].map(lambda v: f"{v:+,.4f}"),
            f"(MC − {short})/SE": rows["z_score"].map(lambda v: fmt_num(v, "+.2f")),
        }
    )
    for name, values in (extra or {}).items():
        table[name] = values
    st.dataframe(table, hide_index=True, width="stretch")


def zero_variance_info(inputs: PricingInputs, call: MCEstimate, put: MCEstimate) -> None:
    """Explain a zero-width CI instead of letting [$0.00, $0.00] look like a bug."""
    for kind, est, other in (("put", put, "call"), ("call", call, "put")):
        if est.std_error != 0.0:
            continue
        side = "S_T ≥ K" if kind == "put" else "S_T ≤ K"
        st.info(
            f"Every simulated {kind} finishes out of the money ({side} on all {est.n:,} paths), "
            f"so every {kind} payoff is 0 and the {kind} price is {fmt_money(est.price)} with "
            f"zero standard error: its 95% CI collapses to zero width. This is not an error. "
            f"With S0/K = {inputs.moneyness:.2f} the {other} finishes in the money on every "
            "path, which is typical of the full-history strike basis."
        )
