"""Headless UI tests with Streamlit's AppTest, fully offline (MAG7_OFFLINE=1)."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "app.py")
TIMEOUT = 120
TAB_LABELS = [
    "① Data & Parameters",
    "② GBM Monte Carlo",
    "③ Mixture Monte Carlo",
    "④ Convergence & Comparison",
    "⑤ Methodology",
]


@pytest.fixture
def app(monkeypatch) -> AppTest:
    monkeypatch.setenv("MAG7_OFFLINE", "1")
    at = AppTest.from_file(APP, default_timeout=TIMEOUT)
    at.run()
    return at


def _texts(elements) -> list[str]:
    return [e.value for e in elements]


def test_default_run_has_no_exceptions(app):
    assert not app.exception
    assert not app.error
    assert app.title[0].value == "Magnificent 7 Option Pricer"


def test_all_tabs_exist(app):
    assert [t.label for t in app.tabs] == TAB_LABELS


def test_six_metrics_render(app):
    labels = [m.label for m in app.tabs[0].metric]
    assert len(labels) == 6
    assert labels[0] == "Spot S0"
    assert labels[1] == "Strike K (60th pct)"
    assert labels[-1] == "Moneyness S0/K"


def test_offline_source_is_flagged(app):
    warnings = " ".join(_texts(app.warning))
    assert "Prices: bundled snapshot" in warnings
    assert "MAG7_OFFLINE=1" in warnings


def test_change_ticker_to_tsla(app):
    app.selectbox(key="ticker").select("TSLA").run()
    assert not app.exception
    assert not app.error
    assert len(app.tabs[0].metric) == 6


def test_start_after_end_shows_error(app):
    app.date_input(key="start").set_value(date(2024, 6, 1))
    app.date_input(key="end").set_value(date(2024, 1, 1)).run()
    assert not app.exception
    assert any("Start Date must be before End Date" in t for t in _texts(app.error))
    assert len(app.tabs) == 0


def test_short_range_asks_for_longer_range(app):
    app.date_input(key="start").set_value(date(2024, 6, 3))
    app.date_input(key="end").set_value(date(2024, 6, 13)).run()
    assert not app.exception
    assert any("choose a longer date range" in t for t in _texts(app.error))


def test_full_basis_shows_extreme_moneyness_warning(app):
    app.radio(key="strike_basis").set_value("Full history up to End Date").run()
    assert not app.exception
    assert any("is extreme" in t for t in _texts(app.warning))


def test_rate_override(app):
    app.checkbox(key="override_rate").check().run()
    app.number_input(key="r_pct").set_value(5.5).run()
    assert not app.exception
    r_metric = next(m for m in app.metric if m.label == "Risk-free r")
    assert r_metric.value == "5.50%"


def _headings(at) -> str:
    return " ".join(h.value for h in [*at.header, *at.subheader])


def test_simulation_tabs_render_with_key_headings(app):
    assert not app.exception
    assert not app.error
    heads = _headings(app)
    for phrase in (
        "Generate 100,000",
        "Geometric Brownian Motion",
        "two-component normal mixture",
        "Convergence",
        "GBM vs Mixture comparison",
    ):
        assert phrase in heads, phrase
    infos = " ".join(_texts(app.info))
    assert "Coming in step 6" not in infos
    labels = [m.label for m in app.metric]
    assert "Call price (GBM Monte Carlo)" in labels
    assert "Put price (mixture Monte Carlo)" in labels
    md = " ".join(_texts(app.markdown))
    assert "Validation checks" in md
    assert "Key takeaways" in md
    assert "⚠️" not in md  # every check passes on the default inputs


def test_full_basis_shows_zero_variance_info(app):
    app.radio(key="strike_basis").set_value("Full history up to End Date").run()
    assert not app.exception
    assert not app.error
    infos = _texts(app.info)
    assert any("collapses to zero width" in t for t in infos)


def test_n_10000_runs(app):
    app.selectbox(key="n").select(10_000).run()
    assert not app.exception
    assert not app.error
    n_metric = next(m for m in app.metric if m.label == "N (simulations)")
    assert n_metric.value == "10,000"


SHIFT_LABEL = "Common shift (keeps historical regime drift spread)"
EQUAL_LABEL = "Per-regime martingale (recommended)"


def _mixture_metric_labels(at) -> list[str]:
    return [m.label for m in at.tabs[2].metric]


def test_drift_method_radio_defaults_to_per_regime(app):
    assert app.radio(key="drift_method").value == EQUAL_LABEL
    assert "Shift c" not in _mixture_metric_labels(app)
    assert "Regime log-mean gap |μ₁ − μ₂|" in _mixture_metric_labels(app)


def test_switching_drift_method_reruns(app):
    equal_put = next(m.value for m in app.metric if m.label == "Put price (mixture Monte Carlo)")
    app.radio(key="drift_method").set_value(SHIFT_LABEL).run()
    assert not app.exception
    assert not app.error
    assert "Shift c" in _mixture_metric_labels(app)
    shift_put = next(m.value for m in app.metric if m.label == "Put price (mixture Monte Carlo)")
    assert shift_put != equal_put  # the cache key includes the drift method
    app.radio(key="drift_method").set_value(EQUAL_LABEL).run()
    assert not app.exception
    assert "Shift c" not in _mixture_metric_labels(app)


# --- step 7: layout, methodology, downloads, error handling, fallback ------------


def test_how_to_expander_is_collapsed_at_top(app):
    how_to = app.expander[0]
    assert how_to.label == "How to use this app"
    assert not how_to.proto.expanded
    steps = how_to.markdown[0].value.splitlines()
    assert len(steps) == 4 and steps[0].startswith("1. ")


def test_footer_caption(app):
    assert app.main.caption[-1].value == (
        "INFO7374 Trading System Engineering · Final Project · Nikhil Pandey"
    )


def test_results_summary_download_in_comparison_tab(app):
    buttons = app.tabs[3].get("download_button")
    labels = [b.proto.label for b in buttons]
    assert "Download results summary (CSV)" in labels
    summary = next(b for b in buttons if b.proto.label == "Download results summary (CSV)")
    assert summary.proto.ignore_rerun  # built only when clicked


def test_methodology_tab_renders_all_sections(app):
    tab = app.tabs[4]
    heads = [h.value for h in tab.subheader]
    assert heads == [
        "1. Overview",
        "2. Data",
        "3. Input parameters",
        "4. Component II: Geometric Brownian Motion",
        "5. Component III: two-component normal mixture",
        "6. Validation",
        "7. Assumptions & limitations",
        "8. Requirements checklist",
        "9. References",
    ]
    md = " ".join(_texts(tab.markdown))
    assert md.count("| ✅ |") == 11  # one checklist row per assignment bullet
    assert "Robustness sweep" in md
    assert len(tab.latex) >= 10
    assert not tab.error and not tab.exception


def test_no_placeholder_text_left(app):
    everything = " ".join(
        _texts(app.info) + _texts(app.markdown) + _texts(app.caption) + _texts(app.warning)
    )
    assert "Coming in step" not in everything


def test_tab_error_is_contained(monkeypatch):
    """An exception while drawing one tab shows an error there; the other tabs still render."""
    from ui import tab_gbm

    def boom(*args, **kwargs):
        raise RuntimeError("synthetic failure")

    monkeypatch.setenv("MAG7_OFFLINE", "1")
    monkeypatch.setattr(tab_gbm, "render", boom)
    at = AppTest.from_file(APP, default_timeout=TIMEOUT)
    at.run()
    assert not at.exception
    assert any("drawing this tab" in e.value for e in at.tabs[1].error)
    assert len(at.tabs[0].metric) == 6
    assert any("price (mixture" in m.label for m in at.tabs[2].metric)


def test_snapshot_fallback_when_yfinance_is_blocked(monkeypatch):
    import streamlit as st

    from src import data

    def blocked(symbol):
        raise ConnectionError("network blocked in test")

    monkeypatch.delenv("MAG7_OFFLINE", raising=False)
    monkeypatch.setattr(data, "_fetch_live", blocked)
    st.cache_data.clear()
    try:
        at = AppTest.from_file(APP, default_timeout=TIMEOUT)
        at.run()
    finally:
        st.cache_data.clear()  # don't leak the fallback results into other tests
    assert not at.exception
    assert not at.error
    warnings = " ".join(_texts(at.warning))
    assert "Prices: bundled snapshot" in warnings
    assert "live data unavailable" in warnings
    assert "MAG7_OFFLINE" not in warnings
    assert len(at.tabs[0].metric) == 6
