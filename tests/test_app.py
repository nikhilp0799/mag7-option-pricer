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
    labels = [m.label for m in app.metric]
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
    assert len(app.metric) == 6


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
