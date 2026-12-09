"""Shared formatters and the validation-check renderer used by every tab.

Keeping them here means a price, a CI or a percentage is written the same way
everywhere in the app.
"""

from __future__ import annotations

from collections.abc import Iterable

import pandas as pd
import streamlit as st

from src.analytics import Check


def fmt_money(x: float) -> str:
    """$1,234.57"""
    return f"${x:,.2f}"


def fmt_money4(x: float) -> str:
    """$1,234.5678, for standard errors and benchmarks."""
    return f"${x:,.4f}"


def fmt_ci(lo: float, hi: float) -> str:
    """[$1.00, $2.00]"""
    return f"[{fmt_money(lo)}, {fmt_money(hi)}]"


def fmt_num(x: float, spec: str) -> str:
    """``format(x, spec)``, or "n/a" for NaN / None."""
    return "n/a" if pd.isna(x) else format(x, spec)


def fmt_pct(x: float, digits: int = 2) -> str:
    """12.34%, or "n/a" for NaN."""
    return fmt_num(x, f".{digits}%")


PASS_MARK = ":green[**Pass**]"
WARN_MARK = ":orange[**Warning**]"


def check_lines(checks: Iterable[Check]) -> str:
    """Markdown bullet list, each check marked Pass or Warning."""
    return "\n".join(
        f"- {PASS_MARK if c.passed else WARN_MARK} **{c.label}**: {c.detail}" for c in checks
    )


def render_checks(checks: Iterable[Check], note: str | None = None) -> None:
    st.markdown("**Validation checks**")
    st.markdown(check_lines(checks))
    if note:
        st.caption(note)
