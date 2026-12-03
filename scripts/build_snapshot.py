"""Download full price histories and write the offline CSV snapshots.

Saves the adjusted daily close for each Mag 7 ticker plus ^IRX to
``data/snapshots/{TICKER}.csv`` (``^IRX`` is written as ``IRX.csv``). The app
falls back to these files whenever a live yfinance download fails.

Usage (from the repo root):
    python scripts/build_snapshot.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data import MAG7, RISK_FREE_SYMBOL, SNAPSHOT_DIR, _fetch_live, snapshot_path  # noqa: E402


def main() -> int:
    SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)
    failures: list[str] = []
    for symbol in [*MAG7, RISK_FREE_SYMBOL]:
        try:
            df = _fetch_live(symbol)
        except Exception as exc:
            print(f"[FAIL] {symbol}: {exc}")
            failures.append(symbol)
            continue
        if df.empty:
            print(f"[FAIL] {symbol}: download returned no data")
            failures.append(symbol)
            continue
        path = snapshot_path(symbol)
        df.to_csv(path, index_label="Date")
        first, last = df.index[0].date(), df.index[-1].date()
        print(f"[OK]   {symbol:6s} {len(df):6d} rows  {first} -> {last}  -> {path.name}")
    if failures:
        print(f"Failed: {', '.join(failures)} (existing snapshots left untouched)")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
