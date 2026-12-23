"""The Rust core trades exactly as ``run_backtest`` does (ADR 0014).

Both engines run the same made-up bars; every fill must match, and prices and
daily equity must agree to one part in a billion. The bars include a symbol
that starts late, missing sessions, a cheap thinly traded symbol (partial
fills) and a crash, so each branch of the fill model is reached.
"""

import os
import random
from datetime import datetime
from functools import lru_cache
from unittest.mock import AsyncMock, MagicMock

import pandas as pd
import pytest

from engine import backtest_core
from engine.backtest_engine import BacktestEngine
from engine.historical_bars import Bar, BarsResult, DataOutcome
from engine.sweep import grid
from strategies.momentum_strategy import MomentumStrategy
from strategies.momentum_strategy_backtest import MomentumStrategyBacktest
from strategies.simple_ma_strategy import SimpleMACrossoverStrategy
from strategies.swing_rsi_strategy import SwingRSIStrategy
from strategies.trend_following_strategy import TrendFollowingStrategy
from strategies.vol_managed_strategy import VolManagedStrategy

needs_core = pytest.mark.skipif(
    not backtest_core.available(), reason="Rust core not built (make core)"
)
START = datetime(2016, 1, 1)
SYMBOLS = ["AAA", "THIN", "LATE", "GAPS"]
STRATEGIES = [
    SwingRSIStrategy,
    TrendFollowingStrategy,
    VolManagedStrategy,
    MomentumStrategy,
    MomentumStrategyBacktest,
]


@lru_cache(maxsize=None)
def _bars(tz=None):
    rng = random.Random(3)
    days = pd.bdate_range(START, periods=520, tz=tz)
    price = {"AAA": 100.0, "THIN": 6.0, "LATE": 600.0, "GAPS": 45.0}
    volume = {"AAA": 2e7, "THIN": 4e4, "LATE": 7e5, "GAPS": 3e6}
    bars = {s: [] for s in SYMBOLS}
    for i, day in enumerate(days):
        # Calm and rising, a crash, then a choppy recovery.
        drift, spread = (0.0009, 0.007) if i < 300 else (-0.006, 0.03) if i < 340 else (0.001, 0.02)
        shared = rng.gauss(drift, spread)
        for symbol in SYMBOLS:
            opened = price[symbol] * (1 + rng.gauss(0, 0.004))
            price[symbol] = close = price[symbol] * (1 + shared + rng.gauss(0, 0.006))
            if (symbol == "LATE" and i < 150) or (symbol == "GAPS" and i % 11 == 4):
                continue
            high, low = max(opened, close) * 1.003, min(opened, close) * 0.997
            traded = volume[symbol] * rng.lognormvariate(0, 0.6)
            bars[symbol].append(Bar(day.to_pydatetime(), opened, high, low, close, traded))
    return bars


async def _reference(strategy_class, setting, tz, **run):
    broker = MagicMock()
    broker.get_bars = AsyncMock(side_effect=lambda symbol, **_: _bars(tz)[symbol])
    return await BacktestEngine(broker=broker).run_backtest(
        strategy_class=strategy_class,
        symbols=SYMBOLS,
        start_date=START,
        end_date=datetime(2017, 12, 31),
        strategy_params=setting,
        **run,
    )


def _core(strategy_class, setting, tz, **run):
    outcomes = {s: DataOutcome(s, "loaded", bars=b) for s, b in _bars(tz).items()}
    params = strategy_class.Params.defaults() | {"symbols": SYMBOLS} | setting
    assert backtest_core.supports(strategy_class, params, SYMBOLS)
    market = backtest_core.Market(BarsResult("test", outcomes), SYMBOLS)
    return market.simulate(strategy_class, params, **run)


def _assert_same(core, reference):
    def fills(result):
        return [(t["timestamp"], t["symbol"], t["side"], t["quantity"]) for t in result["trades"]]

    assert reference["run_metadata"]["decision_errors"] == 0
    assert fills(core) == fills(reference)
    prices = [t["price"] for t in reference["trades"]]
    assert [t["price"] for t in core["trades"]] == pytest.approx(prices, rel=1e-9)
    assert core["equity_curve"] == pytest.approx(reference["equity_curve"], rel=1e-9)


def _some_settings(strategy_class, count):
    # Seeded: the same settings every run, spread over the strategy's whole grid.
    settings = grid(strategy_class.Params.SWEEP)
    return random.Random(5).sample(settings, count)


@needs_core
@pytest.mark.parametrize("cost_bps", [None, 50.0], ids=["dynamic-costs", "flat-costs"])
@pytest.mark.parametrize("strategy_class", STRATEGIES, ids=lambda c: c.NAME)
async def test_same_trades_for_settings_across_the_grid(strategy_class, cost_bps):
    traded = 0
    for setting in [{}, *_some_settings(strategy_class, 4)]:
        reference = await _reference(strategy_class, setting, None, fixed_cost_bps=cost_bps)
        _assert_same(
            _core(strategy_class, setting, None, fixed_cost_bps=cost_bps),
            reference,
        )
        traded += len(reference["trades"])
    assert traded > 0


@needs_core
@pytest.mark.parametrize("profile", ["idealistic", "stressed"])
@pytest.mark.parametrize("strategy_class", STRATEGIES, ids=lambda c: c.NAME)
async def test_same_random_rejects_and_partial_fills(strategy_class, profile):
    # $5m so orders are a large share of the thin symbol's volume.
    run = {"execution_profile": profile, "initial_capital": 5_000_000, "random_seed": 9}
    _assert_same(
        _core(strategy_class, {}, "UTC", **run),
        await _reference(strategy_class, {}, "UTC", **run),
    )


@needs_core
@pytest.mark.parametrize(
    "setting",
    [
        {"sizing_basis": "cash", "position_size_pct": 0.4},
        {"use_bollinger_filter": False, "enable_short_selling": False},
        {"rsi_mode": "aggressive", "adx_threshold": 5, "volume_factor": 0.5},
        {"bb_period": 80, "slow_ma_period": 30},
        {"rsi_overbought": 40, "rsi_oversold": 60, "adx_threshold": 5, "volume_factor": 0.5},
    ],
    ids=["cash-sizing", "long-only-no-bands", "aggressive-rsi", "bands-ready-last", "rsi-overlap"],
)
async def test_same_trades_for_momentum_switches(setting):
    _assert_same(
        _core(MomentumStrategyBacktest, setting, None),
        await _reference(MomentumStrategyBacktest, setting, None),
    )


@pytest.mark.parametrize(
    "strategy_class, setting, symbols",
    [
        (MomentumStrategyBacktest, {"daily_exits": True}, SYMBOLS),
        (MomentumStrategyBacktest, {"use_multi_timeframe": True}, SYMBOLS),
        (MomentumStrategyBacktest, {}, ["BTC/USD"]),
        (MomentumStrategyBacktest, {"atr_period": 0}, SYMBOLS),
        (SwingRSIStrategy, {"trend_sma_days": 50.5}, SYMBOLS),
        (VolManagedStrategy, {"rebalance_band": -0.05}, SYMBOLS),
        (SimpleMACrossoverStrategy, {}, SYMBOLS),
    ],
)
def test_what_the_core_does_not_cover_is_refused(strategy_class, setting, symbols):
    params = strategy_class.Params.defaults() | setting
    assert not backtest_core.supports(strategy_class, params, symbols)


def test_a_library_older_than_its_source_is_not_used(monkeypatch, tmp_path):
    library = tmp_path / "library"
    library.touch()
    monkeypatch.setattr(backtest_core, "LIBRARY", library)
    assert backtest_core.available()
    os.utime(library, (0, 0))
    assert not backtest_core.available()
