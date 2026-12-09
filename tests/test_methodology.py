"""Methodology tab content and the README requirements checklist."""

from __future__ import annotations

from pathlib import Path

from ui import tab_methodology

ROOT = Path(__file__).resolve().parents[1]

ASSIGNMENT_BULLETS = [
    "Ask user to choose one stock from the Magnificent 7.",
    "Allow user to specify Start Date and End Date.",
    "Define input parameters using historical data: Set stock price, strike price (60th "
    "quantile of the entire price history), volatility, interest rate and maturity.",
    "Generate random numbers: Generate 100,000 random observations from a standard normal "
    "distribution.",
    "Simulate future stock prices: Apply the Geometric Brownian Motion formula to generate "
    "possible stock prices at maturity.",
    "Calculate option payoffs: Calculate the call and put payoff for each simulated stock price.",
    "Discount expected payoffs: Calculate the average payoff and discount it at the "
    "risk-free interest rate.",
    "Use the Monte-Carlo experiment to generates stock prices from a two-component normal "
    "mixture. Then use mixture model as the underlying risk-neutral stock-price distribution "
    "for Monte Carlo option pricing.",
    "Simulate the mixture distribution of terminal stock prices.",
    "Calculate call and put payoffs for each simulated price.",
    "Estimate option prices, confidence intervals, and convergence.",
]


def test_requirements_quote_every_bullet_exactly_once():
    quoted = [text for _, text, _ in tab_methodology.REQUIREMENTS]
    assert quoted == ASSIGNMENT_BULLETS
    assert all(where for _, _, where in tab_methodology.REQUIREMENTS)


def test_requirements_markdown_has_a_row_per_bullet():
    rows = tab_methodology.requirements_markdown().splitlines()[2:]
    assert len(rows) == len(ASSIGNMENT_BULLETS)
    assert all(r.endswith("| Done |") for r in rows)


def test_readme_contains_the_checklist():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert tab_methodology.requirements_markdown() in readme


def test_test_counts_cover_every_test_file():
    counts = tab_methodology.count_tests()
    assert set(counts) == {p.name for p in (ROOT / "tests").glob("test_*.py")}
    assert counts["test_methodology.py"] >= 4
    assert set(counts) <= set(tab_methodology.TEST_AREAS)  # every file is described
