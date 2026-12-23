"""Day trading rules, and one simulator for them (ADR 0015).

A rule is a pure function of the day's completed 5-minute bars. It returns
the position it wants (1 long, 0 flat, -1 short) while each bar trades, plus
one more value for the bar that is about to open. ``want[i]`` may use bars
``0 .. i-1`` only. The backtest reads the whole array; the paper runner calls
the same function with the bars so far and reads the last value, so what was
tested is what trades.

Orders fill at the open of the next bar. Everything is flat by the open of
the session's last bar (15:55 on a normal day), so nothing is held overnight.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Callable, Dict, List, Optional

import numpy as np
import pandas as pd

BARS_PER_DAY = 78  # 5-minute bars from 09:30 to 16:00 New York time
BARS_PER_HALF_HOUR = 6
NOISE_DAYS = 14
OPEN_MINUTE = 9 * 60 + 30
FIELDS = ["open", "high", "low", "close", "volume", "vwap"]


@dataclass(frozen=True)
class Day:
    """One symbol's session: completed bars, and what was known before the open."""

    date: pd.Timestamp
    open: np.ndarray
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray
    volume: np.ndarray
    vwap: np.ndarray
    prev_close: float
    noise: np.ndarray  # usual size of the move from the open, per bar, prior days only
    n_bars: int  # bars in the scheduled session: 78, or fewer on an early close

    def first(self, i: int) -> "Day":
        """The same day as it looked after ``i`` completed bars."""
        return replace(self, **{f: getattr(self, f)[:i] for f in FIELDS})


@dataclass(frozen=True)
class Trade:
    date: pd.Timestamp
    side: int
    entry_bar: int
    exit_bar: int
    entry: float
    exit: float
    ret: float  # after costs, on the money in this symbol


Rule = Callable[[Day], np.ndarray]


# --- the rules (fixed in ADR 0015, never tuned) ---------------------------------


def opening_range(day: Day) -> np.ndarray:
    """Follow the first 5-minute bar; leave for the day if price closes beyond its far end."""
    n = len(day.close)
    want = np.zeros(n + 1, dtype=int)
    if n == 0 or day.close[0] == day.open[0]:
        return want
    side = 1 if day.close[0] > day.open[0] else -1
    stopped = day.close < day.low[0] if side > 0 else day.close > day.high[0]
    hits = np.flatnonzero(stopped)
    want[1 : (hits[0] + 1 if len(hits) else n + 1)] = side
    return want


def noise_area(day: Day) -> np.ndarray:
    """Trade a move that is larger than usual for the time of day; check on each half hour.

    The band runs from the higher (lower) of today's open and yesterday's
    close, plus (minus) the average move from the open by this time over the
    last 14 days. A long leaves when price is back below the band's top or
    the day's average traded price; a short mirrors that.
    """
    n = len(day.close)
    want = np.zeros(n + 1, dtype=int)
    if n == 0:
        return want
    top, bottom = max(day.open[0], day.prev_close), min(day.open[0], day.prev_close)
    traded = np.cumsum(day.volume)
    vwap = np.cumsum(day.vwap * day.volume) / np.where(traded > 0, traded, 1)
    pos = 0
    for i in range(1, n + 1):
        if i % BARS_PER_HALF_HOUR == 0:
            price = day.close[i - 1]
            upper, lower = top * (1 + day.noise[i - 1]), bottom * (1 - day.noise[i - 1])
            if pos > 0 and price < max(upper, vwap[i - 1]):
                pos = 0
            elif pos < 0 and price > min(lower, vwap[i - 1]):
                pos = 0
            if pos == 0 and price > upper and price >= vwap[i - 1]:
                pos = 1
            elif pos == 0 and price < lower and price <= vwap[i - 1]:
                pos = -1
        want[i] = pos
    return want


def last_half_hour(day: Day) -> np.ndarray:
    """Hold the last half hour in the direction of the first (measured from yesterday's close)."""
    n = len(day.close)
    want = np.zeros(n + 1, dtype=int)
    start = BARS_PER_DAY - BARS_PER_HALF_HOUR
    if day.n_bars == BARS_PER_DAY and n >= start:
        want[start:] = int(np.sign(day.close[BARS_PER_HALF_HOUR - 1] - day.prev_close))
    return want


def hold_day(day: Day) -> np.ndarray:
    """No rule at all: long from the open until 15:55. The control the rules have to beat."""
    return np.ones(len(day.close) + 1, dtype=int)


RULES: Dict[str, Rule] = {
    "opening_range": opening_range,
    "noise_area": noise_area,
    "last_half_hour": last_half_hour,
}


# --- simulation -----------------------------------------------------------------


def simulate_day(day: Day, rule: Rule, cost_bps: float) -> List[Trade]:
    """Every round trip the rule makes in one symbol on one day."""
    want = rule(day)[: day.n_bars].copy()
    want[day.n_bars - 1 :] = 0
    trades = []
    pos, entry_bar = 0, 0
    for i in np.flatnonzero(np.diff(want, prepend=0)):
        if pos:
            entry, exit_ = float(day.open[entry_bar]), float(day.open[i])
            ret = pos * (exit_ / entry - 1) - 2 * cost_bps / 1e4
            trades.append(Trade(day.date, pos, entry_bar, int(i), entry, exit_, ret))
        pos, entry_bar = int(want[i]), int(i)
    return trades


def simulate(
    days: Dict[str, List[Day]], rule: Rule, cost_bps: float
) -> tuple[pd.Series, List[Trade]]:
    """Daily returns with equity split evenly across symbols each morning, no leverage."""
    trades: List[Trade] = []
    by_date: Dict[pd.Timestamp, float] = {}
    for symbol_days in days.values():
        for day in symbol_days:
            done = simulate_day(day, rule, cost_bps)
            trades += done
            by_date[day.date] = by_date.get(day.date, 0.0) + sum(t.ret for t in done) / len(days)
    return pd.Series(by_date, dtype=float).sort_index(), trades


def performance(daily: pd.Series) -> dict:
    equity = (1 + daily).cumprod()
    peak = equity.cummax().clip(lower=1.0)
    sd = float(daily.std())
    return {
        "total_return": float(equity.iloc[-1] - 1),
        "annual_return": float(equity.iloc[-1] ** (252 / len(daily)) - 1),
        "sharpe": float(daily.mean() / sd * math.sqrt(252)) if sd > 0 else 0.0,
        "max_drawdown": float((equity / peak - 1).min()),
    }


# --- bars to days ---------------------------------------------------------------


def build_days(
    bars: pd.DataFrame,
    sessions: Dict[str, str],
    *,
    skipped: Optional[List[str]] = None,
    in_progress: Optional[str] = None,
) -> List[Day]:
    """Split one symbol's 5-minute bars into sessions.

    ``sessions`` maps each trading date to its closing time in New York
    ("16:00", or "13:00" on an early close); bars outside 09:30 to the close
    are dropped. The first 14 days only warm up the noise band. A day with a
    missing bar is left out and named in ``skipped``, never filled in.
    ``in_progress`` names today, whose later bars do not exist yet.
    """
    local = bars.index.tz_convert("America/New_York")
    dates = np.datetime_as_string(local.tz_localize(None).to_numpy().astype("datetime64[D]"))
    slot = (local.hour * 60 + local.minute - OPEN_MINUTE) // 5
    days: List[Day] = []
    moves: List[np.ndarray] = []
    prev_close: Optional[float] = None
    groups = pd.Series(np.arange(len(bars)), index=dates).groupby(level=0).indices
    for date in sorted(sessions):
        hour, minute = map(int, sessions[date].split(":")[:2])
        n_bars = (hour * 60 + minute - OPEN_MINUTE) // 5
        rows = groups.get(date, np.array([], dtype=int))
        keep = rows[(slot[rows] >= 0) & (slot[rows] < n_bars)]
        today = date == in_progress
        expected = np.arange(len(keep) if today else n_bars)
        if not len(keep) or not np.array_equal(slot[keep], expected):
            if skipped is not None and (len(keep) or not today):
                skipped.append(date)
            if len(keep):
                prev_close = float(bars["close"].to_numpy()[keep[-1]])
            continue
        v = {f: bars[f].to_numpy(dtype=float)[keep] for f in FIELDS}
        if len(moves) >= NOISE_DAYS and prev_close is not None:
            noise = np.nanmean(np.vstack(moves[-NOISE_DAYS:]), axis=0)
            days.append(
                Day(pd.Timestamp(date), **v, prev_close=prev_close, noise=noise, n_bars=n_bars)
            )
        move = np.full(BARS_PER_DAY, np.nan)
        move[: len(keep)] = np.abs(v["close"] / v["open"][0] - 1)
        moves.append(move)
        prev_close = float(v["close"][-1])
    return days
