"""The paper runner against a fake Alpaca that replays made-up days.

The point of the runner is that it trades what the backtest traded, so the
main test runs both on the same bars and compares every fill.
"""

import os
import signal
from datetime import timedelta
from types import SimpleNamespace as NS

import numpy as np
import pandas as pd
import pytest

import scripts.run_daytrade_paper as paper
from brokers.protocol import Position
from engine.intraday import RULES, build_days, simulate_day

DATES = [str(d.date()) for d in pd.bdate_range("2024-01-02", periods=16)]
TODAY = DATES[-1]


def market(seed, close="16:00"):
    rng = np.random.default_rng(seed)
    frames = {}
    for symbol in paper.SYMBOLS:
        idx = pd.DatetimeIndex(
            [
                t
                for d in DATES
                for t in pd.date_range(f"{d} 09:30", periods=78, freq="5min", tz="America/New_York")
            ]
        ).tz_convert("UTC")
        c = 400 * np.exp(np.cumsum(rng.normal(0, 0.0012, len(idx))))
        o = np.r_[400, c[:-1]]
        frames[symbol] = pd.DataFrame(
            {
                "open": o,
                "high": np.maximum(o, c),
                "low": np.minimum(o, c),
                "close": c,
                "volume": 1000.0,
                "vwap": (o + c) / 2,
            },
            index=idx,
        )
    sessions = {**dict.fromkeys(DATES, "16:00"), TODAY: close}
    return frames, sessions


class FakeAlpaca:
    """Fills market orders at the open of the bar in progress; time moves only by sleeping."""

    def __init__(self, frames, sessions, start="09:30"):
        self.frames, self.sessions = frames, sessions
        self.now = pd.Timestamp(f"{TODAY} {start}", tz="America/New_York")
        self.closes = pd.Timestamp(f"{TODAY} {sessions[TODAY]}", tz="America/New_York")
        self.qty, self.fills, self.equity = {}, [], 100_000.0
        self.fail_bars_at = None
        self.trading_client = NS(
            get_calendar=lambda _: [
                NS(date=d, close=pd.Timestamp(f"{d} {t}")) for d, t in sessions.items()
            ]
        )

    async def sleep(self, seconds):
        self.now += timedelta(seconds=seconds)

    async def get_clock(self):
        return NS(timestamp=self.now, next_close=self.closes, is_open=self.now < self.closes)

    async def get_account(self):
        return NS(equity=str(self.equity), cash=str(self.equity))

    async def get_positions(self):
        return [Position(s, q, 0.0, 0.0, 0.0, 0.0, 0.0) for s, q in self.qty.items() if q]

    async def get_bars(self, symbol, timeframe, start, end, feed):
        assert timeframe == "5Min"
        f = self.frames[symbol]
        done = f[(f.index >= start) & (f.index <= end)]
        if feed == "iex":
            if self.fail_bars_at == self.slot():
                raise ConnectionError("no route")
            # A bar exists once it has ended.
            done = done[done.index + pd.Timedelta(minutes=5) <= self.now]
        return [NS(timestamp=t, **row) for t, row in done.to_dict("index").items()]

    def slot(self):
        return int(
            (self.now - pd.Timestamp(f"{TODAY} 09:30", tz="America/New_York")).seconds // 300
        )

    async def get_last_price(self, symbol):
        f = self.frames[symbol]
        return float(f["open"].iloc[f.index.searchsorted(self.now, side="right") - 1])

    async def submit_order_advanced(self, request):
        price = await self.get_last_price(request.symbol)
        side = request.side.value
        sign = 1 if side == "buy" else -1
        before = self.qty.get(request.symbol, 0)
        self.qty[request.symbol] = before + sign * int(request.qty)
        assert before * self.qty[request.symbol] >= 0, "an order crossed through zero"
        self.fills.append((request.symbol, self.slot(), side, int(request.qty), price))
        return NS(
            id="1",
            status="filled",
            qty=request.qty,
            filled_qty=request.qty,
            filled_avg_price=price,
            side=request.side,
        )


@pytest.fixture(autouse=True)
def logs(tmp_path, monkeypatch):
    monkeypatch.setattr(paper, "LOG_DIR", tmp_path)
    return tmp_path


async def run_day(broker, rule):
    await paper.PaperDay(broker, rule, sleep=broker.sleep).run()


def backtest_fills(frames, sessions, rule):
    want = []
    for symbol, bars in frames.items():
        day = build_days(bars, sessions)[-1]
        for t in simulate_day(day, RULES[rule], 0):
            sides = ("buy", "sell") if t.side > 0 else ("sell", "buy")
            want += [
                (symbol, t.entry_bar, sides[0], t.entry),
                (symbol, t.exit_bar, sides[1], t.exit),
            ]
    return want


@pytest.mark.parametrize("rule", sorted(RULES))
@pytest.mark.parametrize("close", ["16:00", "13:00"])
@pytest.mark.parametrize("seed", range(2))
async def test_paper_trades_exactly_what_the_backtest_trades(rule, close, seed):
    frames, sessions = market(seed, close)
    broker = FakeAlpaca(frames, sessions)
    await run_day(broker, rule)
    got = [(s, i, side, price) for s, i, side, _, price in broker.fills]
    key = lambda f: (f[0], f[1], f[2])  # noqa: E731
    expected = sorted(backtest_fills(frames, sessions, rule), key=key)
    assert [key(f) for f in sorted(got, key=key)] == [key(f) for f in expected]
    assert [f[3] for f in sorted(got, key=key)] == pytest.approx([f[3] for f in expected])
    assert not any(broker.qty.values())


def day_with_trade(rule="opening_range"):
    frames, sessions = market(0)
    assert backtest_fills(frames, sessions, rule)
    return frames, sessions


async def test_each_symbol_gets_half_the_equity(logs):
    broker = FakeAlpaca(*day_with_trade())
    await run_day(broker, "opening_range")
    symbol, _, _, qty, price = broker.fills[0]
    assert qty == int(50_000 / price)
    rows = pd.read_csv(logs / paper.ORDERS)
    assert len(rows) == len(broker.fills)
    assert "opening_range: 1 days" in paper.report()


async def test_refuses_to_trade_against_a_position_it_did_not_open():
    broker = FakeAlpaca(*day_with_trade())
    broker.qty["SPY"] = 10
    with pytest.raises(SystemExit, match="already holds SPY"):
        await run_day(broker, "opening_range")
    assert broker.fills == []


async def test_a_late_start_does_not_join_a_trade_already_running():
    frames, sessions = day_with_trade()
    broker = FakeAlpaca(frames, sessions, start="09:41")
    await run_day(broker, "opening_range")
    assert broker.fills == []


async def test_a_restart_keeps_and_later_closes_its_own_position(logs):
    frames, sessions = day_with_trade()
    first = FakeAlpaca(frames, sessions)
    await run_day(first, "opening_range")
    symbol, _, side, qty, price = first.fills[0]
    broker = FakeAlpaca(frames, sessions, start="09:41")
    broker.qty[symbol] = qty if side == "buy" else -qty
    await run_day(broker, "opening_range")
    assert [f[0] for f in broker.fills] == [symbol]
    assert not any(broker.qty.values())


async def test_daily_loss_limit_flattens_and_stops_new_entries(monkeypatch):
    broker = FakeAlpaca(*day_with_trade())

    async def uncached(_):  # the breaker's 5-second cache runs on real time, this day does not
        return await broker.get_account()

    monkeypatch.setattr("utils.circuit_breaker.CircuitBreaker._get_account_cached", uncached)
    normal_sleep = broker.sleep

    async def crash_at_three(seconds):
        await normal_sleep(seconds)
        if broker.slot() >= 3:
            assert broker.equity == 96_000 or any(broker.qty.values())
            broker.equity = 96_000.0

    broker.sleep = crash_at_three
    await run_day(broker, "opening_range")
    assert not any(broker.qty.values())
    assert max(f[1] for f in broker.fills) == 3


async def test_a_failed_bar_download_does_not_end_the_day():
    frames, sessions = day_with_trade()
    broker = FakeAlpaca(frames, sessions)
    broker.fail_bars_at = 3
    await run_day(broker, "opening_range")
    assert not any(broker.qty.values())
    assert max(f[1] for f in broker.fills) > 3


async def test_stopping_the_program_closes_the_position():
    broker = FakeAlpaca(*day_with_trade())
    normal_sleep = broker.sleep

    async def stop(seconds):
        await normal_sleep(seconds)
        if broker.slot() == 3 and any(broker.qty.values()):
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        await paper.PaperDay(broker, "opening_range", sleep=stop).run()
    assert broker.fills and not any(broker.qty.values())


def test_a_kill_signal_closes_the_position_first(monkeypatch):
    """Two signals, because pkill reaches both `uv run` and the program it started."""
    broker = FakeAlpaca(*day_with_trade())
    normal_sleep = broker.sleep

    real_sleep = paper.asyncio.sleep

    async def killed_at_three(seconds):
        await normal_sleep(seconds)
        if broker.slot() == 3 and broker.sleep is normal_sleep:
            assert any(broker.qty.values())
            broker.sleep = None
            os.kill(os.getpid(), signal.SIGTERM)
            await real_sleep(1)  # cancelled here, as a real wait would be
        await real_sleep(0)

    submit = broker.submit_order_advanced

    async def second_signal_while_closing(request):
        if broker.sleep is None:
            os.kill(os.getpid(), signal.SIGTERM)
            await real_sleep(0.01)
        return await submit(request)

    broker.submit_order_advanced = second_signal_while_closing

    session = paper.PaperDay
    monkeypatch.setattr("brokers.alpaca_broker.AlpacaBroker", lambda paper: broker)
    monkeypatch.setattr(paper, "PaperDay", lambda b, r: session(b, r, sleep=killed_at_three))
    broker.sleep = normal_sleep
    assert paper.main(["--rule", "opening_range"]) == 1
    assert broker.fills and not any(broker.qty.values())
    assert broker.slot() == 3
