"""scripts/run_walk_forward.py on made-up prices (ADR 0016). No network, no keys."""

import json
import logging
from datetime import datetime

import numpy as np
import pandas as pd
import pytest

from config import WINDOWS
from engine.historical_bars import Bar, BarsResult, DataOutcome
from engine.sweep import grid
from scripts import run_walk_forward as wf

SYMBOLS = sorted({s for e in wf.ENTRIES.values() for s in e.symbols})


def made_up(end="2019-12-31", seed=0):
    """Random prices that share a market: nothing to find in them."""
    dates = pd.bdate_range(wf.LOAD_FROM, end)
    rng = np.random.default_rng(seed)
    market = rng.normal(0.0004, 0.01, len(dates))
    outcomes, spy = {}, None
    for symbol in SYMBOLS:
        own = 0.0 if symbol == "SPY" else rng.normal(0, 0.006, len(dates))
        close = 100 * np.cumprod(1 + market + own)
        if symbol == "SPY":
            spy = pd.Series(close, index=dates).pct_change().dropna()
        volume = rng.uniform(3e7, 9e7, len(dates))
        bars = [
            Bar(d.to_pydatetime(), c, c * 1.004, c * 0.996, c, v)
            for d, c, v in zip(dates, close, volume, strict=True)
        ]
        outcomes[symbol] = DataOutcome(symbol, "loaded", bars)
    dividends = {s: pd.Series(0.4, index=dates[60::63]) for s in SYMBOLS}
    return BarsResult("made up", outcomes), dividends, spy


@pytest.fixture(autouse=True)
def logging_back_on():
    """The worker set-up silences logging for its process; here that is every other test's too."""
    yield
    logging.disable(logging.NOTSET)


@pytest.fixture
def small(monkeypatch, tmp_path):
    entries = {
        "swing_index": wf.ENTRIES["swing_index"],
        "volmanaged": wf.ENTRIES["volmanaged"],
    }
    entries = {
        n: wf.Entry(e.label, e.strategy, e.symbols, {k: v[:1] for k, v in e.ranges.items()})
        for n, e in entries.items()
    }
    entries["swing_index"].ranges["entry_rsi"] = (10, 30)
    monkeypatch.setattr(wf, "ENTRIES", entries)
    monkeypatch.setattr(wf, "RESULTS", tmp_path)
    return tmp_path


def test_every_setting_is_one_its_strategy_accepts():
    counts = {}
    for name, entry in wf.ENTRIES.items():
        settings = grid(entry.ranges)
        for setting in settings:
            entry.strategy.Params.check(setting)
        counts[name] = len(settings)
    assert counts == {
        "swing_index": 48,
        "swing_wide": 48,
        "momentum": 24,
        "trend": 7,
        "volmanaged": 24,
    }


def test_one_setting_matches_the_reference_engine_and_pays_its_costs():
    bars, dividends, _ = made_up()
    wf._start_worker(bars, dividends)
    setting = {"rsi_period": 2, "entry_rsi": 30, "trend_sma_days": 100, "exit_sma_days": 5}
    free, cheap, dear = (wf._one("swing_index", setting, c) for c in (0.0, 2.0, 10.0))
    assert str(free.index[0].date()) == "2008-01-01" and str(free.index[-1].date()) == "2019-12-31"
    assert free["returns"].notna().all()
    total = [float((1 + f["returns"]).prod()) for f in (free, cheap, dear)]
    assert total[0] > total[1] > total[2]
    assert free["round_trips"].sum() > 100
    assert 0 < free["exposure"].mean() < 1


def test_prices_inside_the_holdout_are_refused(monkeypatch, small):
    monkeypatch.setattr(wf, "load", lambda: made_up(end="2020-01-03"))
    with pytest.raises(SystemExit, match="locked holdout"):
        wf.main()
    assert not list(small.iterdir())


def test_yahoo_is_asked_only_for_dates_before_the_holdout(monkeypatch):
    asked = []

    class Yahoo:
        name = "yfinance"

        async def get_bars(self, symbol, start, end):
            asked.append(end)
            return [Bar(datetime(2019, 12, 31), 1, 1, 1, 1, 1)]

    async def dividends(symbols):
        return {s: pd.Series(dtype=float) for s in symbols}

    def prices(symbol, start, end, adjusted):
        asked.append(end)
        return pd.Series([1.0, 2.0])

    monkeypatch.setattr(wf, "YFinanceBars", Yahoo)
    monkeypatch.setattr(wf, "load_dividends", dividends)
    monkeypatch.setattr(wf, "_prices", prices)
    wf.load()
    assert set(asked) == {WINDOWS["holdout"][0]}  # Yahoo leaves this date itself out


def test_a_full_run_writes_a_report_with_every_number_it_judged(monkeypatch, small, capsys):
    monkeypatch.setattr(wf, "load", lambda: made_up())
    # In this process: spawned workers would not see the smaller grid.
    monkeypatch.setattr(wf, "ProcessPoolExecutor", InProcess)
    assert wf.main() == 0
    saved = json.loads((small / "walk_forward_dev.json").read_text())
    assert saved["trade_years"] == [2011, 2019] and saved["cost_bps"] == [10.0, 2.0]
    swing = saved["entries"]["swing_index"]
    assert swing["settings"] == 2
    assert set(swing["by_cost"]["10"]["picks"]) == {str(y) for y in range(2011, 2020)}
    text = (small / "walk_forward_dev.md").read_text()
    assert text in capsys.readouterr().out
    assert "Swing, 4 US index funds" in text and "| **Hold SPY** |" in text
    assert (small / "walk_forward_dev.png").stat().st_size > 10_000


class InProcess:
    """ProcessPoolExecutor's surface, without processes."""

    def __init__(self, workers, mp_context, initializer, initargs):
        initializer(*initargs)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False

    def submit(self, fn, *args):
        from concurrent.futures import Future

        job = Future()
        job.set_result(fn(*args))
        return job
