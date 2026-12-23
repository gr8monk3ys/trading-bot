"""Backtest one strategy at many settings (ADR 0014).

Bars are loaded once by the caller. Settings the Rust core covers run there, on
threads; the rest run through ``run_backtest``, on processes. Both give the
same trades and equity, and ``PerformanceMetrics`` scores both.
"""

from __future__ import annotations

import asyncio
import itertools
import logging
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime
from functools import partial
from typing import Any, Dict, List, Mapping, Optional, Sequence, Type

from engine import backtest_core
from engine.backtest_engine import BacktestEngine
from engine.historical_bars import BarsResult
from engine.performance_metrics import PerformanceMetrics

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Outcome:
    """One setting's metrics, or why it has none."""

    setting: Dict[str, Any]
    metrics: Dict[str, Any] = field(default_factory=dict)
    error: str = ""


def grid(ranges: Mapping[str, Sequence]) -> List[Dict[str, Any]]:
    """Every combination of the values listed for each parameter."""
    return [
        dict(zip(ranges, values, strict=True)) for values in itertools.product(*ranges.values())
    ]


@dataclass
class _Run:
    """What every setting in a sweep shares. Pickled once per worker process."""

    strategy_class: Type
    bars: BarsResult
    symbols: List[str]
    start: datetime
    end: datetime
    warmup: int  # sessions loaded before ``start``
    options: Dict[str, Any]  # initial_capital, execution_profile, fixed_cost_bps

    async def get_bars(self, symbol: str, **_) -> list:
        """Lets ``run_backtest`` read the loaded bars as it would a data broker."""
        return self.bars.outcomes[symbol].bars

    def python(self, setting: Dict[str, Any]) -> Outcome:
        result = asyncio.run(
            BacktestEngine(broker=self).run_backtest(
                strategy_class=self.strategy_class,
                symbols=self.symbols,
                start_date=self.start,
                end_date=self.end,
                strategy_params=setting,
                **self.options,
            )
        )
        errors = result["run_metadata"]["decision_errors"]
        if errors:
            return Outcome(setting, error=f"the strategy failed on {errors} decisions")
        return self.score(setting, result)

    def core(self, market: backtest_core.Market, setting: Dict[str, Any]) -> Outcome:
        result = market.simulate(self.strategy_class, self.params(setting), **self.options)
        result["trades"] = BacktestEngine()._calculate_trade_pnl(result["trades"])
        return self.score(setting, result)

    def score(self, setting: Dict[str, Any], result: Dict[str, Any]) -> Outcome:
        if min(result["equity_curve"]) <= 0:  # shorts have no margin limit here
            return Outcome(setting, error="lost all of its capital")
        window = {
            # Value i + 1 is the close of session i, so this opens on the close before the window.
            "equity_curve": result["equity_curve"][self.warmup :],
            "trades": [t for t in result["trades"] if t["timestamp"].date() >= self.start.date()],
            "start_date": self.start,
            "end_date": self.end,
        }
        return Outcome(setting, PerformanceMetrics().calculate_metrics(window))

    def params(self, setting: Dict[str, Any]) -> Dict[str, Any]:
        return self.strategy_class.Params.check({"symbols": self.symbols} | setting)


def _attempt(run, setting: Dict[str, Any]) -> Outcome:
    try:
        return run(setting)
    except Exception as exc:
        return Outcome(setting, error=f"{type(exc).__name__}: {exc}")


_worker_run: _Run


def _start_worker(run: _Run) -> None:
    global _worker_run
    _worker_run = run
    logging.disable(logging.WARNING)  # one line per session per setting otherwise


def _work(setting: Dict[str, Any]) -> Outcome:
    return _attempt(_worker_run.python, setting)


def sweep(
    strategy_class: Type,
    settings: List[Dict[str, Any]],
    bars: BarsResult,
    *,
    start: datetime,
    end: datetime,
    initial_capital: float = 100_000,
    execution_profile: str = "realistic",
    fixed_cost_bps: Optional[float] = None,
    workers: Optional[int] = None,
) -> List[Outcome]:
    """Backtest every setting on the same bars; one outcome each, in order.

    Bars from before ``start`` warm the indicators up. Settings trade on them
    too, but metrics count from ``start``, so a long lookback is not scored on
    fewer years than a short one.
    """
    symbols = list(bars.outcomes)
    options = {
        "initial_capital": initial_capital,
        "execution_profile": execution_profile,
        "fixed_cost_bps": fixed_cost_bps,
    }
    warmup = sum(session.date() < start.date() for session in bars.sessions())
    run = _Run(strategy_class, bars, symbols, start, end, warmup, options)
    # A misspelt parameter fails the sweep here, not once per setting.
    covered = [
        backtest_core.supports(strategy_class, run.params(setting), symbols) for setting in settings
    ]
    outcomes: Dict[int, Outcome] = {}
    workers = workers or os.cpu_count() or 1

    fast = [i for i, ok in enumerate(covered) if ok and backtest_core.available()]
    if fast:
        try:
            market = backtest_core.Market(bars, symbols)
        except ValueError as exc:
            logger.warning("Not using the Rust core: %s", exc)
            fast = []
    if fast:
        one = partial(_attempt, partial(run.core, market))
        with ThreadPoolExecutor(workers) as pool:
            for i, outcome in zip(fast, pool.map(one, [settings[i] for i in fast]), strict=True):
                outcomes[i] = outcome

    slow = [i for i in range(len(settings)) if i not in outcomes]
    if slow:
        with ProcessPoolExecutor(
            min(workers, len(slow)),
            mp_context=multiprocessing.get_context("spawn"),
            initializer=_start_worker,
            initargs=(run,),
        ) as pool:
            for i, outcome in zip(slow, pool.map(_work, [settings[i] for i in slow]), strict=True):
                outcomes[i] = outcome
    return [outcomes[i] for i in range(len(settings))]
