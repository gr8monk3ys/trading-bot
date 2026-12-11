"""The production strategies run end to end through the backtest engine (#102).

Synthetic daily bars, no broker or market-data calls. Each test drives one
corner that no backtest had exercised: mean reversion standalone, momentum's
trailing stop under ``daily_exits``, and AdaptiveStrategy producing orders.
"""

import math
from datetime import datetime
from unittest.mock import AsyncMock, MagicMock

import pandas as pd

from engine.backtest_engine import BacktestEngine
from strategies.adaptive_strategy import AdaptiveStrategy
from strategies.mean_reversion_strategy import MeanReversionStrategy
from strategies.momentum_strategy import MomentumStrategy

START = datetime(2023, 1, 2)


class _Bar:
    def __init__(self, ts, close):
        self.timestamp = ts
        self.open = self.close = close
        self.high = close * 1.005
        self.low = close * 0.995
        self.volume = 2_000_000


def _bars(closes):
    days = pd.bdate_range(START, periods=len(closes))
    return [_Bar(ts, c) for ts, c in zip(days, closes, strict=True)]


async def _backtest(strategy_class, closes, params=None):
    bars = _bars(closes)
    data_broker = MagicMock()
    data_broker.get_bars = AsyncMock(return_value=bars)
    result = await BacktestEngine(broker=data_broker).run_backtest(
        strategy_class=strategy_class,
        symbols=["AAA"],
        start_date=START,
        end_date=bars[-1].timestamp.to_pydatetime(),
        initial_capital=100_000,
        strategy_params=params,
    )
    return result, bars


def _crash_then_recover():
    """Calm, a three-day 3% selloff into a weak close, then a slow return to 100."""
    closes = [100 + 0.3 * math.sin(i / 3) for i in range(80)]
    for _ in range(3):
        closes.append(closes[-1] * 0.97)
    closes.append(closes[-1] * 0.996)
    for _ in range(40):
        closes.append(closes[-1] + (100 - closes[-1]) * 0.1)
    return closes


ENTRY_BAR = 30


def _rally_then_give_back():
    """Flat, +10% over ten days, back down over ten, then flat."""
    flat = [100.0] * ENTRY_BAR
    up = [100 + i for i in range(1, 11)]
    down = [110 - i for i in range(1, 11)]
    return flat + up + down + [100.0] * 20


def _buy_once_at_entry_bar(monkeypatch):
    """Momentum signals 'buy' on one session only, so the exit has to come from elsewhere."""

    async def scripted(self):
        for symbol in self.symbols:
            seen = len(self.current_data.get(symbol, []))
            self.signals[symbol] = "buy" if seen == ENTRY_BAR else "neutral"

    monkeypatch.setattr(MomentumStrategy, "generate_signals", scripted)


async def test_mean_reversion_backtests_standalone_and_exits_on_its_own_rule():
    closes = _crash_then_recover()
    result, bars = await _backtest(MeanReversionStrategy, closes, {"daily_exits": True})

    assert result["run_metadata"]["decision_errors"] == 0
    buy, sell = result["trades"]
    assert (buy["side"], sell["side"]) == ("buy", "sell")
    # The exit is the strategy's mean-reversion target, weeks before the
    # end-of-run liquidation would have closed it.
    assert sell["timestamp"] < bars[-10].timestamp


async def test_momentum_trailing_stop_fires_in_a_daily_exits_backtest(monkeypatch):
    _buy_once_at_entry_bar(monkeypatch)
    result, bars = await _backtest(MomentumStrategy, _rally_then_give_back(), {"daily_exits": True})

    assert result["run_metadata"]["decision_errors"] == 0
    buy, sell = result["trades"]
    assert (buy["side"], sell["side"]) == ("buy", "sell")
    # Peak 110, 2% trail: out during the give-back, not at the end of the run.
    give_back = bars[ENTRY_BAR + 10 : ENTRY_BAR + 20]
    assert give_back[0].timestamp < sell["timestamp"] <= give_back[-1].timestamp
    assert sell["pnl"] > 0


async def test_adaptive_strategy_produces_orders_under_the_backtest_engine(monkeypatch):
    _buy_once_at_entry_bar(monkeypatch)
    result, bars = await _backtest(AdaptiveStrategy, _rally_then_give_back())

    assert result["run_metadata"]["decision_errors"] == 0
    assert [t["side"] for t in result["trades"]] == ["buy", "sell"]
    assert result["trades"][0]["timestamp"] == bars[ENTRY_BAR].timestamp
