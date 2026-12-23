"""Speeding the backtest loop up must not change what it trades.

The expected fills and equity were recorded with the loop as it was before the
speedup, on the same synthetic bars, so any drift in signals, sizing, prices or
costs fails here. Runs with naive dates (yfinance) and with UTC dates (Alpaca).
"""

import json
import random
from datetime import datetime
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pandas as pd
import pytest

from engine.backtest_engine import BacktestEngine
from engine.historical_bars import Bar
from strategies.swing_rsi_strategy import SwingRSIStrategy
from strategies.trend_following_strategy import TrendFollowingStrategy
from strategies.vol_managed_strategy import VolManagedStrategy

EXPECTED = json.loads(
    (Path(__file__).parents[2] / "fixtures" / "backtest_same_trades.json").read_text("utf-8")
)
SYMBOLS = ["AAA", "BBB", "CCC"]
START = datetime(2020, 1, 1)
STRATEGIES = {
    "swing": SwingRSIStrategy,
    "trend": TrendFollowingStrategy,
    "volmanaged": VolManagedStrategy,
}


def _bars(tz):
    """700 business days per symbol: a shared drift plus each symbol's own noise."""
    rng = random.Random(11)
    days = pd.bdate_range(START, periods=700, tz=tz)
    market = [rng.random() - 0.48 for _ in days]
    out = {}
    for symbol in SYMBOLS:
        close, bars = 100.0, []
        for day, shared in zip(days, market, strict=True):
            opened = close * (1 + (rng.random() - 0.5) * 0.01)
            close *= 1 + 0.02 * shared + 0.015 * (rng.random() - 0.49)
            high, low = max(opened, close) * 1.002, min(opened, close) * 0.998
            bars.append(
                Bar(day.to_pydatetime(), opened, high, low, close, 5e6 + 1e6 * rng.random())
            )
        out[symbol] = bars
    return out


async def _run(name, tz, cost_bps):
    bars = _bars(tz)
    broker = MagicMock()
    broker.get_bars = AsyncMock(side_effect=lambda symbol, **_: bars[symbol])
    return await BacktestEngine(broker=broker).run_backtest(
        strategy_class=STRATEGIES[name],
        symbols=SYMBOLS,
        start_date=START,
        end_date=bars["AAA"][-1].timestamp.replace(tzinfo=None),
        fixed_cost_bps=cost_bps,
    )


@pytest.mark.parametrize("tz", [None, "UTC"])
@pytest.mark.parametrize("cost_bps", [None, 50.0], ids=["engine-costs", "flat-costs"])
@pytest.mark.parametrize("name", list(STRATEGIES))
async def test_trades_and_equity_are_unchanged(name, cost_bps, tz):
    result = await _run(name, tz, cost_bps)
    expected = EXPECTED[f"{name}-{'engine' if cost_bps is None else 'flat'}"]

    fills = [
        [t["timestamp"].strftime("%Y-%m-%d"), t["symbol"], t["side"], t["quantity"]]
        for t in result["trades"]
    ]
    assert result["run_metadata"]["decision_errors"] == 0
    assert fills == expected["fills"]
    assert [t["price"] for t in result["trades"]] == pytest.approx(expected["prices"], rel=1e-9)
    assert result["equity_curve"][::50] == pytest.approx(expected["equity_every_50"], rel=1e-9)
    assert result["final_equity"] == pytest.approx(expected["final_equity"], rel=1e-9)
