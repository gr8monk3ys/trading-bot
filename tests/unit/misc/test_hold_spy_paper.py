"""scripts/hold_spy_paper.py against a fake Alpaca. No network, no orders."""

import datetime as dt
from types import SimpleNamespace as NS

import pytest

import scripts.hold_spy_paper as hold
from brokers.protocol import Position

MONDAY = dt.datetime(2026, 12, 28, 14, 30, tzinfo=dt.timezone.utc)


class FakeAlpaca:
    def __init__(self, cash=100_000.0, shares=0, price=600.0, is_open=True, resting=(), other=()):
        self.cash, self.price, self.is_open = cash, price, is_open
        self.positions = list(other)
        if shares:
            self.positions.append(Position("SPY", shares, price, price, shares * price, 12.5, 0.0))
        self.resting = list(resting)
        self.sent = []

    async def get_account(self):
        equity = self.cash + sum(p.market_value for p in self.positions)
        return NS(cash=str(self.cash), equity=str(equity))

    async def get_positions(self):
        return self.positions

    async def get_orders(self):
        return self.resting

    async def get_clock(self):
        return NS(is_open=self.is_open, next_open=MONDAY)

    async def get_last_price(self, symbol):
        assert symbol == "SPY"
        return self.price

    async def submit_order_advanced(self, request):
        self.sent.append(request)
        filled = request.qty if self.is_open else 0
        return NS(
            id="1",
            status="filled" if filled else "accepted",
            qty=request.qty,
            filled_qty=filled,
            filled_avg_price=self.price if filled else None,
            side="buy",
        )


async def test_buys_whole_shares_with_cash_and_keeps_two_percent():
    broker = FakeAlpaca()
    text = await hold.run(broker)
    [order] = broker.sent
    assert (order.symbol, order.side.value, order.type.value) == ("SPY", "buy", "market")
    assert order.time_in_force.value == "day"
    assert order.qty == 163  # 98,000 / 600
    assert "Bought 163" in text


async def test_check_sends_nothing():
    broker = FakeAlpaca()
    text = await hold.run(broker, check=True)
    assert broker.sent == []
    assert "Would buy 163" in text


async def test_a_closed_market_queues_the_order_and_says_when():
    broker = FakeAlpaca(is_open=False)
    text = await hold.run(broker)
    assert len(broker.sent) == 1
    assert "Monday, December 28" in text and "Bought" not in text


async def test_running_it_twice_buys_once():
    held = FakeAlpaca(cash=2_200.0, shares=163)
    assert "Nothing to do" in await hold.run(held)
    waiting = FakeAlpaca(is_open=False, resting=[NS(symbol="SPY", side="buy", qty="163")])
    assert "already waiting" in await hold.run(waiting)
    assert held.sent == waiting.sent == []


async def test_other_holdings_are_left_alone_and_never_bought_on_margin():
    tesla = Position("TSLA", 100, 400.0, 400.0, 40_000.0, 0.0, 0.0)
    broker = FakeAlpaca(cash=60_000.0, other=[tesla])
    text = await hold.run(broker)
    [order] = broker.sent
    assert order.symbol == "SPY" and order.qty == 98  # from the 60,000 in cash only
    assert "TSLA" in text


async def test_cash_from_a_short_sale_is_not_spent():
    short = Position("TSLA", -100, 400.0, 400.0, -40_000.0, 0.0, 0.0)
    broker = FakeAlpaca(cash=140_000.0, other=[short])
    await hold.run(broker)
    assert broker.sent[0].qty == 163  # equity is 100,000


@pytest.mark.parametrize("change", [{"price": None}, {"cash": 500.0}, {"cash": -900.0}])
async def test_no_price_or_no_cash_buys_nothing(change):
    broker = FakeAlpaca(**change)
    with pytest.raises(SystemExit):
        await hold.run(broker)
    assert broker.sent == []


async def test_a_rejected_order_is_an_error_not_a_success():
    broker = FakeAlpaca()

    async def reject(request):
        raise RuntimeError("insufficient buying power")

    broker.submit_order_advanced = reject
    with pytest.raises(SystemExit, match="insufficient buying power"):
        await hold.run(broker)


def test_it_only_ever_asks_for_a_paper_account(monkeypatch, capsys):
    asked = []

    def broker(**kwargs):
        asked.append(kwargs)
        return FakeAlpaca()

    monkeypatch.setattr("brokers.alpaca_broker.AlpacaBroker", broker)
    assert hold.main(["--check"]) == 0
    assert asked == [{"paper": True}]
    assert "Would buy 163" in capsys.readouterr().out
