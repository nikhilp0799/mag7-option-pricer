"""The snapshot builder writes completed daily closes only (no intraday last row)."""

from __future__ import annotations

from datetime import datetime

import pandas as pd

from scripts import build_snapshot as bs

NY = bs.MARKET_TZ


def _frame(last_day: str) -> pd.DataFrame:
    idx = pd.bdate_range(end=last_day, periods=5, name="Date")
    return pd.DataFrame({"Close": range(5)}, index=idx, dtype=float)


def test_intraday_row_is_dropped_during_the_session():
    now = datetime(2026, 12, 3, 12, 30, tzinfo=NY)  # Thursday, market open
    out = bs.drop_incomplete_session(_frame("2026-12-03"), now)
    assert out.index[-1] == pd.Timestamp("2026-12-02")
    assert len(out) == 4


def test_todays_close_is_kept_after_it_settles():
    now = datetime(2026, 12, 3, 17, 30, tzinfo=NY)
    out = bs.drop_incomplete_session(_frame("2026-12-03"), now)
    assert out.index[-1] == pd.Timestamp("2026-12-03")


def test_weekend_keeps_fridays_close():
    now = datetime(2026, 12, 5, 9, 0, tzinfo=NY)  # Saturday morning
    out = bs.drop_incomplete_session(_frame("2026-12-04"), now)
    assert out.index[-1] == pd.Timestamp("2026-12-04") and len(out) == 5


def test_clock_is_read_in_new_york_time():
    # 21:00 UTC on a December weekday is 16:00 ET: the session has not settled yet.
    utc = datetime(2026, 12, 3, 21, 0, tzinfo=bs.ZoneInfo("UTC"))
    assert bs.last_complete_session(utc) == pd.Timestamp("2026-12-02")


def test_committed_snapshots_end_on_a_completed_session():
    for path in sorted(bs.SNAPSHOT_DIR.glob("*.csv")):
        last = pd.read_csv(path, index_col=0, parse_dates=True).index[-1]
        assert last.day_of_week < 5, f"{path.name} ends on a weekend ({last.date()})"
        assert last != pd.Timestamp("2026-12-03"), f"{path.name} still has the intraday row"
