"""Shared UI formatters (ui/format.py)."""

from __future__ import annotations

import math

from src.analytics import Check
from ui import format as fmt


def test_money_formats():
    assert fmt.fmt_money(1234.567) == "$1,234.57"
    assert fmt.fmt_money(0) == "$0.00"
    assert fmt.fmt_money4(1.23456) == "$1.2346"


def test_ci_format():
    assert fmt.fmt_ci(68.96, 69.6) == "[$68.96, $69.60]"


def test_num_and_pct_handle_nan():
    assert fmt.fmt_num(0.1234, "+.2f") == "+0.12"
    assert fmt.fmt_num(math.nan, "+.2f") == "n/a"
    assert fmt.fmt_num(None, ".2f") == "n/a"
    assert fmt.fmt_pct(0.21148) == "21.15%"
    assert fmt.fmt_pct(0.0123456, 4) == "1.2346%"
    assert fmt.fmt_pct(math.nan) == "n/a"


def test_check_lines_marks_pass_and_fail():
    text = fmt.check_lines([Check("A", True, "fine"), Check("B", False, "off")])
    assert text.splitlines() == [
        f"- {fmt.PASS_MARK} **A**: fine",
        f"- {fmt.WARN_MARK} **B**: off",
    ]
