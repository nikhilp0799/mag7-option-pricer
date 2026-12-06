"""Data layer: Mag 7 price histories and the risk-free rate.

Every loader tries a live yfinance download first and falls back to the CSV
snapshots in ``data/snapshots/`` when the network call fails or returns
nothing. Callers are told which source was used so the UI can show it.

Set the environment variable ``MAG7_OFFLINE=1`` to skip the live download
entirely and use the snapshots (prices and ^IRX), e.g. for an offline demo.
"""

from __future__ import annotations

import logging
import math
import os
from collections import OrderedDict
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import pandas as pd
import yfinance as yf

logger = logging.getLogger(__name__)

MAG7: OrderedDict[str, str] = OrderedDict(
    [
        ("AAPL", "Apple Inc."),
        ("MSFT", "Microsoft Corporation"),
        ("NVDA", "NVIDIA Corporation"),
        ("GOOGL", "Alphabet Inc. (Class A)"),
        ("AMZN", "Amazon.com, Inc."),
        ("META", "Meta Platforms, Inc."),
        ("TSLA", "Tesla, Inc."),
    ]
)

MAG7_SHORT: dict[str, str] = {
    "AAPL": "Apple",
    "MSFT": "Microsoft",
    "NVDA": "NVIDIA",
    "GOOGL": "Alphabet",
    "AMZN": "Amazon",
    "META": "Meta",
    "TSLA": "Tesla",
}

OFFLINE_ENV_VAR = "MAG7_OFFLINE"
RISK_FREE_SYMBOL = "^IRX"  # 13-week US T-bill, quoted as a bank discount yield in percent
DEFAULT_RISK_FREE_RATE = 0.04  # continuously compounded
TBILL_DAYS = 91  # a 13-week bill

SNAPSHOT_DIR = Path(__file__).resolve().parent.parent / "data" / "snapshots"

DateLike = str | date | pd.Timestamp | None


@dataclass(frozen=True)
class DataSource:
    """Where a price series came from.

    ``source`` is ``"live"`` or ``"snapshot"``. ``snapshot_last_date`` is the
    last date in the snapshot file when the snapshot was used, else ``None``.
    """

    source: str
    snapshot_last_date: date | None = None


def snapshot_path(symbol: str) -> Path:
    """CSV path for a symbol's snapshot (``^IRX`` is stored as ``IRX.csv``)."""
    return SNAPSHOT_DIR / f"{symbol.lstrip('^')}.csv"


def _normalize(raw: pd.DataFrame) -> pd.DataFrame:
    """Reduce a yfinance or snapshot frame to a clean, sorted ``Close`` column."""
    if raw is None or raw.empty:
        return pd.DataFrame(columns=["Close"], index=pd.DatetimeIndex([], name="Date"))

    df = raw
    if isinstance(df.columns, pd.MultiIndex):
        # yfinance returns (Price, Ticker) columns; pick the "Close" level.
        level = next(
            (i for i in range(df.columns.nlevels) if "Close" in df.columns.get_level_values(i)),
            None,
        )
        if level is None:
            raise ValueError("Downloaded data has no 'Close' column.")
        df = df.xs("Close", axis=1, level=level)
        if isinstance(df, pd.DataFrame):
            df = df.iloc[:, 0]
        close = df
    else:
        if "Close" not in df.columns:
            raise ValueError("Data has no 'Close' column.")
        close = df["Close"]
        if isinstance(close, pd.DataFrame):  # duplicated column names
            close = close.iloc[:, 0]

    out = pd.DataFrame({"Close": pd.to_numeric(close, errors="coerce")})
    out.index = pd.DatetimeIndex(pd.to_datetime(out.index))
    if out.index.tz is not None:
        out.index = out.index.tz_localize(None)
    out.index = out.index.normalize()
    out.index.name = "Date"
    out = out.dropna()
    out = out[~out.index.duplicated(keep="last")].sort_index()
    return out


def _fetch_live(symbol: str) -> pd.DataFrame:
    """Download the full adjusted daily history for ``symbol`` from yfinance."""
    raw = yf.download(
        symbol,
        period="max",
        interval="1d",
        auto_adjust=True,
        progress=False,
        threads=False,
    )
    return _normalize(raw)


def _read_snapshot(symbol: str) -> pd.DataFrame:
    path = snapshot_path(symbol)
    if not path.exists():
        raise FileNotFoundError(f"No snapshot found for {symbol} at {path}.")
    raw = pd.read_csv(path, index_col=0, parse_dates=True)
    return _normalize(raw)


def is_offline() -> bool:
    """True when ``MAG7_OFFLINE`` is set to 1/true/yes: never call yfinance."""
    return os.environ.get(OFFLINE_ENV_VAR, "").strip().lower() in {"1", "true", "yes"}


def _load_symbol(symbol: str) -> tuple[pd.DataFrame, DataSource]:
    """Live download with snapshot fallback; returns the full history."""
    if is_offline():
        logger.info("%s=1: using the %s snapshot without a live download.", OFFLINE_ENV_VAR, symbol)
    else:
        try:
            df = _fetch_live(symbol)
            if not df.empty:
                return df, DataSource(source="live")
            logger.warning("Live download for %s returned no data; using snapshot.", symbol)
        except Exception as exc:  # network errors, rate limits, parsing issues
            logger.warning("Live download for %s failed (%s); using snapshot.", symbol, exc)

    df = _read_snapshot(symbol)
    if df.empty:
        raise ValueError(f"Snapshot for {symbol} is empty and live data is unavailable.")
    return df, DataSource(source="snapshot", snapshot_last_date=df.index[-1].date())


def _validate_ticker(ticker: str) -> str:
    symbol = str(ticker).strip().upper()
    if symbol not in MAG7:
        raise ValueError(f"Unknown ticker {ticker!r}. Choose one of: {', '.join(MAG7)}.")
    return symbol


def _to_timestamp(value: DateLike, name: str) -> pd.Timestamp | None:
    if value is None:
        return None
    try:
        ts = pd.Timestamp(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid {name} date: {value!r}.") from exc
    if ts.tz is not None:
        ts = ts.tz_localize(None)
    return ts.normalize()


def _validate_range(
    start: DateLike, end: DateLike
) -> tuple[pd.Timestamp | None, pd.Timestamp | None]:
    start_ts = _to_timestamp(start, "start")
    end_ts = _to_timestamp(end, "end")
    if start_ts is not None and end_ts is not None and start_ts >= end_ts:
        raise ValueError(
            f"Start date ({start_ts.date()}) must be before end date ({end_ts.date()})."
        )
    return start_ts, end_ts


def load_full_history(ticker: str) -> tuple[pd.DataFrame, DataSource]:
    """Full, unsliced adjusted close history for a Mag 7 ticker.

    Returns ``(df, source)`` where ``df`` is indexed by date with a single
    ``Close`` column, sorted ascending with NaNs removed.
    """
    return _load_symbol(_validate_ticker(ticker))


def load_snapshot_history(ticker: str) -> tuple[pd.DataFrame, DataSource]:
    """Full history from the bundled snapshot only, never the network.

    For reproducible offline runs (tests, the robustness sweep) that must not
    depend on the ``MAG7_OFFLINE`` environment variable.
    """
    symbol = _validate_ticker(ticker)
    df = _read_snapshot(symbol)
    if df.empty:
        raise ValueError(f"Snapshot for {symbol} is empty.")
    return df, DataSource(source="snapshot", snapshot_last_date=df.index[-1].date())


def load_snapshot_risk_free_history() -> tuple[pd.DataFrame | None, str]:
    """^IRX history from the bundled snapshot only: ``(df, "snapshot")`` or
    ``(None, "default")`` if the snapshot is missing or empty."""
    try:
        df = _read_snapshot(RISK_FREE_SYMBOL)
    except FileNotFoundError:
        return None, "default"
    return (df, "snapshot") if not df.empty else (None, "default")


def slice_window(
    full: pd.DataFrame, ticker: str, start: DateLike = None, end: DateLike = None
) -> pd.DataFrame:
    """Slice a full history to ``[start, end]`` inclusive, with the same checks as
    ``load_prices``. Lets callers cache one full history and slice it many times.
    """
    symbol = _validate_ticker(ticker)
    start_ts, end_ts = _validate_range(start, end)
    sliced = full.loc[start_ts:end_ts]
    if sliced.empty:
        lo = start_ts.date() if start_ts is not None else "the beginning"
        hi = end_ts.date() if end_ts is not None else "the latest date"
        raise ValueError(
            f"No {symbol} data between {lo} and {hi}. Available data spans "
            f"{full.index[0].date()} to {full.index[-1].date()}."
        )
    return sliced.copy()


def load_prices(
    ticker: str, start: DateLike = None, end: DateLike = None
) -> tuple[pd.DataFrame, DataSource]:
    """Adjusted close prices for a Mag 7 ticker within ``[start, end]`` inclusive.

    ``start``/``end`` may be ``None`` to leave that side open. Raises
    ``ValueError`` for an unknown ticker, ``start >= end``, or an empty range.
    """
    symbol = _validate_ticker(ticker)
    _validate_range(start, end)  # fail fast, before any download
    full, source = _load_symbol(symbol)
    return slice_window(full, symbol, start, end), source


def load_risk_free_history() -> tuple[pd.DataFrame | None, str]:
    """Full ^IRX history (in percent) and its source: "live", "snapshot", or
    ``(None, "default")`` when neither is available.
    """
    loaders = [("snapshot", _read_snapshot)]
    if not is_offline():
        loaders.insert(0, ("live", _fetch_live))
    for label, loader in loaders:
        try:
            df = loader(RISK_FREE_SYMBOL)
        except Exception as exc:
            logger.warning("Risk-free rate %s source failed (%s).", label, exc)
            continue
        if not df.empty:
            return df, label
        logger.warning("Risk-free rate %s source returned no data.", label)
    return None, "default"


def discount_yield_to_continuous(d: float, days: int = TBILL_DAYS) -> float:
    """Continuously compounded rate of a T-bill quoted at bank discount yield ``d``.

    ``d`` is a decimal (4.2% -> 0.042). The bill costs 1 - d * days / 360 per
    dollar of face value and pays 1 after ``days`` days, so
    r = -ln(1 - d * days / 360) * 365 / days.
    """
    price = 1.0 - d * days / 360.0
    if not price > 0.0:
        raise ValueError(f"Discount yield {d} implies a non-positive T-bill price.")
    return -math.log(price) * 365.0 / days + 0.0  # + 0.0 turns -0.0 into 0.0


def continuous_to_discount_yield(r: float, days: int = TBILL_DAYS) -> float:
    """Inverse of ``discount_yield_to_continuous``: d = (1 - e^{-r days/365}) * 360 / days."""
    return (1.0 - math.exp(-r * days / 365.0)) * 360.0 / days


def rate_on_or_before(
    history: pd.DataFrame | None, label: str, as_of_date: DateLike = None
) -> tuple[float, str]:
    """Last ^IRX close on or before ``as_of_date`` as a continuously compounded
    decimal rate, with its label.

    ^IRX is a discount yield in percent; it is converted with
    ``discount_yield_to_continuous``. Falls back to
    ``(DEFAULT_RISK_FREE_RATE, "default")`` when there is no history or no
    observation on or before the date.
    """
    as_of = _to_timestamp(as_of_date, "as_of")
    if history is not None:
        series = history["Close"] if as_of is None else history.loc[:as_of, "Close"]
        if not series.empty:
            return discount_yield_to_continuous(float(series.iloc[-1]) / 100.0), label
        logger.warning("Risk-free rate %s source has no data on/before %s.", label, as_of)
    return DEFAULT_RISK_FREE_RATE, "default"


def get_risk_free_rate(as_of_date: DateLike = None) -> tuple[float, str]:
    """Continuously compounded risk-free rate as a decimal, and where it came from.

    Uses the last ^IRX (13-week T-bill discount yield) close on or before
    ``as_of_date`` (latest available if ``None``), converted from a discount
    yield in percent to a continuously compounded rate. Falls back to
    ``data/snapshots/IRX.csv``, then to ``DEFAULT_RISK_FREE_RATE``.
    The label is ``"live"``, ``"snapshot"`` or ``"default"``.
    """
    history, label = load_risk_free_history()
    return rate_on_or_before(history, label, as_of_date)
