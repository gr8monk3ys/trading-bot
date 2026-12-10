"""A backtest is reproducible by default: the fill simulator's RNG is seeded and recorded."""

from datetime import datetime
from unittest.mock import AsyncMock, MagicMock

import pandas as pd

from brokers.backtest import ExecutionProfile
from engine.backtest_engine import BacktestEngine
from engine.order_submission import OrderIntent
from tests.unit.engine.test_backtest_end_liquidation import _bars_by_symbol, _BuyAndHoldStrategy

COIN_FLIP = ExecutionProfile(name="coin_flip", reject_probability=0.5)


class _BuyEveryDay(_BuyAndHoldStrategy):
    async def decide(self, symbol, when, view):
        return [OrderIntent(symbol=symbol, side="buy", qty=1, reason="daily")]


async def _run(seed=None):
    symbols = ["AAA", "BBB"]
    start = datetime(2024, 1, 2)
    get_bars, _ = _bars_by_symbol(symbols, start, n=30)
    data_broker = MagicMock()
    data_broker.get_bars = AsyncMock(side_effect=get_bars)
    kwargs = {} if seed is None else {"random_seed": seed}
    return await BacktestEngine(broker=data_broker).run_backtest(
        strategy_class=_BuyEveryDay,
        symbols=symbols,
        start_date=start,
        end_date=start + pd.Timedelta(days=31),
        initial_capital=100_000,
        execution_profile=COIN_FLIP,
        **kwargs,
    )


async def test_default_runs_are_identical_and_record_the_seed():
    first, second = await _run(), await _run()

    assert first["run_metadata"]["random_seed"] == second["run_metadata"]["random_seed"]
    assert first["run_metadata"]["random_seed"] is not None
    assert first["equity_curve"] == second["equity_curve"]
    assert len(first["trades"]) == len(second["trades"])


async def test_seed_is_configurable_and_recorded():
    result = await _run(seed=7)
    assert result["run_metadata"]["random_seed"] == 7
