"""A sweep gives each setting the metrics its own backtest would (ADR 0014)."""

from dataclasses import replace
from datetime import datetime

import pytest

from engine import backtest_core
from engine.historical_bars import BarsResult, DataOutcome
from engine.performance_metrics import PerformanceMetrics
from engine.sweep import grid, sweep
from strategies.mean_reversion_strategy import MeanReversionStrategy
from strategies.momentum_strategy_backtest import MomentumStrategyBacktest
from strategies.swing_rsi_strategy import SwingRSIStrategy
from strategies.trend_following_strategy import TrendFollowingStrategy
from strategies.vol_managed_strategy import VolManagedStrategy
from tests.unit.engine.test_backtest_core import _bars, _reference, needs_core

RUN = {"start": datetime(2016, 1, 1), "end": datetime(2017, 12, 31)}


@pytest.fixture
def bars():
    return BarsResult(
        "test", {s: DataOutcome(s, "loaded", bars=list(b)) for s, b in _bars().items()}
    )


def test_grid_is_every_combination():
    assert grid({"a": range(1, 3), "b": ("x", "y")}) == [
        {"a": 1, "b": "x"},
        {"a": 1, "b": "y"},
        {"a": 2, "b": "x"},
        {"a": 2, "b": "y"},
    ]


@needs_core
async def test_each_setting_gets_its_own_metrics_in_order(bars):
    settings = [{"entry_rsi": 10}, {"entry_rsi": 30}]
    outcomes = sweep(SwingRSIStrategy, settings, bars, fixed_cost_bps=50, workers=2, **RUN)
    assert [o.setting for o in outcomes] == settings
    for outcome in outcomes:
        alone = await _reference(SwingRSIStrategy, outcome.setting, None, fixed_cost_bps=50)
        assert outcome.metrics == pytest.approx(PerformanceMetrics().calculate_metrics(alone))
    assert outcomes[0].metrics != outcomes[1].metrics


async def test_without_the_core_a_sweep_runs_in_python(bars, monkeypatch, tmp_path):
    monkeypatch.setattr(backtest_core, "LIBRARY", tmp_path / "not-built")
    (outcome,) = sweep(TrendFollowingStrategy, [{"lookback_days": 60}], bars, workers=1, **RUN)
    alone = await _reference(TrendFollowingStrategy, {"lookback_days": 60}, None)
    assert outcome.metrics == PerformanceMetrics().calculate_metrics(alone)
    assert outcome.metrics["num_trades"] > 0


@needs_core
@pytest.mark.parametrize(
    "strategy_class, setting",
    [
        (TrendFollowingStrategy, {"target_gross": "all of it", "lookback_days": 60}),  # in Python
        (MomentumStrategyBacktest, {"bb_std": "wide"}),  # in the core
    ],
)
def test_a_setting_that_breaks_the_strategy_is_reported_not_scored(bars, strategy_class, setting):
    (outcome,) = sweep(strategy_class, [setting], bars, workers=1, **RUN)
    assert outcome.error and not outcome.metrics


@pytest.mark.parametrize("built", [pytest.param(True, marks=needs_core), False])
async def test_warm_up_bars_ready_the_signal_but_are_not_scored(bars, built, monkeypatch, tmp_path):
    if not built:
        monkeypatch.setattr(backtest_core, "LIBRARY", tmp_path / "not-built")
    start = datetime(2017, 1, 2)
    setting = {"lookback_days": 60}
    window = {"start": start, "end": RUN["end"]}
    (outcome,) = sweep(TrendFollowingStrategy, [setting], bars, workers=1, **window)

    whole = await _reference(TrendFollowingStrategy, setting, None)
    before = sum(when < start for when in whole["equity_curve_series"].index)
    opening = whole["equity_curve_series"].iloc[before - 1]
    late = [t for t in whole["trades"] if t["timestamp"] >= start]
    assert outcome.metrics["total_return"] == pytest.approx(whole["final_equity"] / opening - 1)
    assert 0 < outcome.metrics["num_trades"] == len(late) < len(whole["trades"])


@needs_core
def test_bars_the_core_cannot_take_go_through_python(bars, caplog):
    days = bars.outcomes["AAA"].bars
    days[100] = replace(days[100], volume=float("nan"))
    (outcome,) = sweep(TrendFollowingStrategy, [{"lookback_days": 60}], bars, workers=1, **RUN)
    assert "Not using the Rust core: AAA" in caplog.text
    assert outcome.metrics["num_trades"] > 0


def test_a_misspelt_parameter_stops_the_sweep(bars):
    with pytest.raises(ValueError, match="entry_rsj"):
        sweep(SwingRSIStrategy, [{"entry_rsj": 5}], bars, **RUN)


@pytest.mark.parametrize(
    "strategy_class", [SwingRSIStrategy, VolManagedStrategy, MeanReversionStrategy]
)
def test_the_built_in_grid_contains_the_default_setting(strategy_class):
    defaults = strategy_class.Params.defaults()
    settings = grid(strategy_class.Params.SWEEP)
    assert {name: defaults[name] for name in strategy_class.Params.SWEEP} in settings
