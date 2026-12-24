"""Judge a grid of settings by what you would have earned picking them as you went.

The best setting of a sweep is partly luck. Here each year is traded with the
setting that looked best on earlier years only, so no return counts that helped
choose its own setting (ADR 0016).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Sequence

import numpy as np
import pandas as pd


@dataclass
class Runs:
    """One strategy's settings over the same sessions; columns are settings, in order."""

    settings: List[dict]
    returns: pd.DataFrame  # daily, after costs
    exposure: pd.DataFrame  # gross, at each close
    round_trips: pd.DataFrame  # closed on each session


@dataclass
class WalkForward:
    daily: pd.Series
    exposure: pd.Series
    round_trips: int
    picks: dict[int, int]  # year -> column


def alpha(daily: np.ndarray, market: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return left after the market's own moves: a year's worth, and its t-statistic.

    ``daily`` is one column per setting. A setting that never moved scores zero.
    """
    x = np.column_stack([np.ones(len(market)), market])
    y = daily.reshape(len(market), -1)
    coef, *_ = np.linalg.lstsq(x, y, rcond=None)
    variance = (y - x @ coef).var(axis=0, ddof=2) * np.linalg.inv(x.T @ x)[0, 0]
    moved = variance > 1e-20
    t = np.where(moved, coef[0] / np.sqrt(np.where(moved, variance, 1.0)), 0.0)
    return coef[0] * 252, t


def walk_forward(
    runs: Runs, spy: pd.Series, years: Sequence[int], cost_bps: float = 0.0
) -> WalkForward:
    """Trade each year with the setting whose past alpha was the most certain.

    Changing settings is charged as selling the old book and buying the new one.
    """
    dates = runs.returns.index
    market = spy.loc[dates].to_numpy()  # a missing SPY day raises, never counts as zero
    picks: dict[int, int] = {}
    parts, exposures, closed = [], [], 0
    for year in years:
        past = np.asarray(dates.year < year)
        now = np.asarray(dates.year == year)
        _, t = alpha(runs.returns.to_numpy()[past], market[past])
        pick = int(np.argmax(t))
        daily = runs.returns.iloc[now, pick].copy()
        old = picks.get(year - 1)
        if old is not None and old != pick:
            last = runs.exposure.iloc[np.flatnonzero(past)[-1]]
            daily.iloc[0] -= (last.iloc[old] + last.iloc[pick]) * cost_bps / 1e4
        picks[year] = pick
        parts.append(daily)
        exposures.append(runs.exposure.iloc[now, pick])
        closed += int(runs.round_trips.iloc[now, pick].sum())
    return WalkForward(pd.concat(parts), pd.concat(exposures), closed, picks)


def stats(daily: pd.Series) -> dict:
    equity = (1 + daily).cumprod()
    sd = float(daily.std())
    return {
        "total_return": float(equity.iloc[-1] - 1),
        "annual_return": float(equity.iloc[-1] ** (252 / len(daily)) - 1),
        "sharpe": float(daily.mean() / sd * math.sqrt(252)) if sd > 0 else 0.0,
        "max_drawdown": float((equity / equity.cummax().clip(lower=1.0) - 1).min()),
    }


def judge(result: WalkForward, spy: pd.Series, *, min_t: float) -> dict:
    """Beat SPY at the same exposure, in both halves, by more than luck (ADR 0016)."""
    held = spy.loc[result.daily.index]
    exposure = float(result.exposure.mean())
    same = exposure * held
    half = len(held) // 2
    halves = [
        {
            "from": str(held.index[part][0].date()),
            "to": str(held.index[part][-1].date()),
            "strategy": stats(result.daily.iloc[part])["total_return"],
            "spy_same_exposure": stats(same.iloc[part])["total_return"],
        }
        for part in (slice(0, half), slice(half, None))
    ]
    own, level = stats(result.daily), stats(same)
    annual, t = alpha(result.daily.to_numpy(), held.to_numpy())
    checks = {
        "beats_spy_same_exposure": own["total_return"] > level["total_return"],
        "beats_in_both_halves": all(h["strategy"] > h["spy_same_exposure"] for h in halves),
        f"alpha_t_at_least_{min_t:g}": float(t[0]) >= min_t,
    }
    return {
        "strategy": own,
        "spy_same_exposure": level,
        "spy_buy_hold": stats(held),
        "avg_gross_exposure": exposure,
        "alpha_annual": float(annual[0]),
        "alpha_t": float(t[0]),
        "round_trips": result.round_trips,
        "halves": halves,
        "checks": checks,
        "verdict": "PASS" if all(checks.values()) else "FAIL",
    }
