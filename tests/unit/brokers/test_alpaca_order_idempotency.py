"""Order submission is never repeated blindly (issue #99, items 3 and 9).

A connection drop or timeout can lose the response to an order Alpaca already
accepted. Every submission carries a client_order_id; after such a failure the
broker looks the order up by that id instead of sending it again.
"""

from unittest.mock import Mock, patch

import pytest
from alpaca.trading.enums import OrderSide, TimeInForce
from alpaca.trading.requests import MarketOrderRequest

from brokers.alpaca._retry import OrderError


def _request(**kw):
    return MarketOrderRequest(
        symbol="SPY", qty=1, side=OrderSide.BUY, time_in_force=TimeInForce.DAY, **kw
    )


def _accepted():
    order = Mock(id="order-1", symbol="SPY", qty="1", notional=None, type="market")
    order.order_class = "simple"
    order.side = "buy"
    return order


async def _submit(broker, path):
    if path == "internal":
        return await broker._internal_submit_order(_request(), gateway_token=None)
    if path == "advanced":
        return await broker.submit_order_advanced(_request(), check_impact=False)
    return await broker.submit_order({"symbol": "SPY", "quantity": 1, "side": "buy"})


@pytest.fixture
def broker():
    with (
        patch("brokers.alpaca_broker.StockDataStream"),
        patch("brokers.alpaca_broker.StockHistoricalDataClient"),
        patch("brokers.alpaca_broker.TradingClient") as trading,
    ):
        from brokers.alpaca_broker import AlpacaBroker

        b = AlpacaBroker(paper=True)
        b.trading_client = trading.return_value
        yield b


PATHS = ["internal", "advanced", "dict"]


@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("lost", [ConnectionError("reset by peer"), TimeoutError()])
async def test_lost_response_is_reconciled_not_resubmitted(broker, path, lost):
    accepted = _accepted()
    broker.trading_client.submit_order.side_effect = lost
    broker.trading_client.get_order_by_client_id.return_value = accepted

    result = await _submit(broker, path)

    assert result is accepted
    broker.trading_client.submit_order.assert_called_once()
    sent = broker.trading_client.submit_order.call_args.args[0]
    assert sent.client_order_id
    broker.trading_client.get_order_by_client_id.assert_called_once_with(sent.client_order_id)


@pytest.mark.parametrize("path", PATHS)
async def test_order_not_found_after_drop_raises_without_resubmitting(broker, path):
    broker.trading_client.submit_order.side_effect = ConnectionError("reset by peer")
    broker.trading_client.get_order_by_client_id.return_value = None

    with pytest.raises((ConnectionError, OrderError)):
        await _submit(broker, path)

    broker.trading_client.submit_order.assert_called_once()


async def test_caller_supplied_client_order_id_is_kept(broker):
    broker.trading_client.submit_order.return_value = _accepted()

    await broker._internal_submit_order(_request(client_order_id="mine-1"), gateway_token=None)

    assert broker.trading_client.submit_order.call_args.args[0].client_order_id == "mine-1"
