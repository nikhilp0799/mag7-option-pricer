"""Download full price histories and write the offline CSV snapshots.

Saves the adjusted daily close for each Mag 7 ticker plus ^IRX to
``data/snapshots/{TICKER}.csv`` (``^IRX`` is written as ``IRX.csv``). The app
falls back to these files whenever a live yfinance download fails.

Only completed sessions are written: when the script runs on a weekday before
the US close has settled, yfinance returns today's intraday price as the last
row, and that row is dropped.

Usage (from the repo root):
    python scripts/build_snapshot.py
"""

from __future__ import annotations

import sys
from datetime import datetime, time
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data import MAG7, RISK_FREE_SYMBOL, SNAPSHOT_DIR, _fetch_live, snapshot_path  # noqa: E402

MARKET_TZ = ZoneInfo("America/New_York")
SESSION_SETTLED = time(17, 0)  # an hour after the 16:00 ET close


def last_complete_session(now: datetime | None = None) -> pd.Timestamp:
    """Latest date whose daily close is final, as of ``now`` (default: the current time).

    Today counts only once the New York clock has passed ``SESSION_SETTLED``;
    before that, a row dated today is an intraday price.
    """
    now = (now or datetime.now(MARKET_TZ)).astimezone(MARKET_TZ)
    today = pd.Timestamp(now.date())
    return today if now.time() >= SESSION_SETTLED else today - pd.Timedelta(days=1)


def drop_incomplete_session(df: pd.DataFrame, now: datetime | None = None) -> pd.DataFrame:
    """Rows dated on or before ``last_complete_session(now)``."""
    return df.loc[: last_complete_session(now)]


def main() -> int:
    SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)
    failures: list[str] = []
    for symbol in [*MAG7, RISK_FREE_SYMBOL]:
        try:
            raw = _fetch_live(symbol)
        except Exception as exc:
            print(f"[FAIL] {symbol}: {exc}")
            failures.append(symbol)
            continue
        df = drop_incomplete_session(raw)
        if df.empty:
            print(f"[FAIL] {symbol}: download returned no completed sessions")
            failures.append(symbol)
            continue
        path = snapshot_path(symbol)
        df.to_csv(path, index_label="Date")
        first, last = df.index[0].date(), df.index[-1].date()
        dropped = len(raw) - len(df)
        note = f"  (dropped {dropped} intraday row)" if dropped else ""
        print(f"[OK]   {symbol:6s} {len(df):6d} rows  {first} -> {last}  -> {path.name}{note}")
    if failures:
        print(f"Failed: {', '.join(failures)} (existing snapshots left untouched)")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
