"""Component I: the sidebar inputs, returned as one immutable ``Settings``."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import streamlit as st

from src import data, mixture

DEFAULT_START = date(2023, 1, 1)
DEFAULT_END = date(2024, 12, 31)
MIN_DATE = date(1980, 1, 1)
N_CHOICES = [10_000, 50_000, 100_000, 250_000]
DEFAULT_N = 100_000
DEFAULT_SEED = 42
STRIKE_BASIS_OPTIONS = {
    "Selected window (default)": "window",
    "Full history up to End Date": "full",
}
DRIFT_OPTIONS = {label: method for method, label in mixture.DRIFT_METHODS.items()}


@dataclass(frozen=True)
class Settings:
    """Everything the user chose; primitive fields so they can key ``st.cache_data``."""

    ticker: str
    start: date
    end: date
    T: float
    strike_basis: str
    r_override: float | None
    n: int
    seed: int
    drift_method: str

    @property
    def input_key(self) -> tuple:
        """Arguments of ``compute.compute_inputs``: what the pricing inputs depend on."""
        return (self.ticker, self.start, self.end, self.T, self.strike_basis, self.r_override)

    @property
    def sim(self) -> tuple[int, int]:
        return (self.n, self.seed)


def validate(settings: Settings) -> str | None:
    """An error message for inputs that cannot be priced, else ``None``."""
    if settings.start >= settings.end:
        return "Start Date must be before End Date."
    return None


def render() -> Settings:
    sb = st.sidebar
    sb.title("Component I — Inputs")
    ticker = sb.selectbox(
        "Stock",
        list(data.MAG7),
        index=0,
        format_func=lambda t: f"{data.MAG7_SHORT.get(t, t)} ({t})",
        key="ticker",
    )
    today = date.today()
    start = sb.date_input(
        "Start Date", value=DEFAULT_START, min_value=MIN_DATE, max_value=today, key="start"
    )
    end = sb.date_input(
        "End Date", value=DEFAULT_END, min_value=MIN_DATE, max_value=today, key="end"
    )

    with sb.expander("Model settings"):
        T = st.number_input(
            "Maturity T (years)",
            min_value=0.05,
            max_value=10.0,
            value=1.0,
            step=0.25,
            format="%.2f",
            key="T",
        )
        basis_label = st.radio(
            "Strike basis", list(STRIKE_BASIS_OPTIONS), index=0, key="strike_basis"
        )
        st.caption(
            'The assignment sets K at the 60th percentile of the "entire price history". '
            "By default that is read as the whole selected window (Start to End Date). "
            "The alternative uses every close from the first available date up to the "
            "End Date. It never uses later prices, but split-adjusted prices from decades "
            "ago can make K far below S0."
        )
        st.caption(
            "Risk-free rate: by default the 13-week T-bill (^IRX) on the End Date, converted "
            "from its discount yield to a continuously compounded rate. An override is used "
            "as entered, as a continuously compounded rate."
        )
        override = st.checkbox("Override rate", value=False, key="override_rate")
        r_override = None
        if override:
            r_pct = st.number_input(
                "Risk-free rate (%, continuously compounded)",
                min_value=-5.0,
                max_value=25.0,
                value=4.0,
                step=0.25,
                format="%.2f",
                key="r_pct",
            )
            r_override = round(float(r_pct) / 100.0, 10)
        drift_label = st.radio(
            "Mixture risk-neutral drift",
            list(DRIFT_OPTIONS),
            index=list(DRIFT_OPTIONS.values()).index(mixture.DEFAULT_DRIFT_METHOD),
            key="drift_method",
        )
        st.caption(
            "Per-regime: every regime grows at r, so the historical regime means are used only "
            "for fitting. Common shift: keeps the historical gap between regime drifts."
        )
        n = st.selectbox(
            "Simulations N",
            N_CHOICES,
            index=N_CHOICES.index(DEFAULT_N),
            format_func=lambda v: f"{v:,}",
            key="n",
        )
        st.caption("Assignment specifies 100,000.")
        seed = st.number_input(
            "Random seed",
            min_value=0,
            max_value=2**32 - 1,
            value=DEFAULT_SEED,
            step=1,
            key="seed",
        )

    return Settings(
        ticker=ticker,
        start=start,
        end=end,
        T=float(T),
        strike_basis=STRIKE_BASIS_OPTIONS[basis_label],
        r_override=r_override,
        n=int(n),
        seed=int(seed),
        drift_method=DRIFT_OPTIONS[drift_label],
    )
