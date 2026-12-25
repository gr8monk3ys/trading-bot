"""The broker against the real alpaca-py classes: names, enums, paper-only.

Plain mocks accept any method name, which is how ``get_position`` called a
client method that does not exist while its tests passed.
"""

from unittest.mock import Mock, create_autospec, patch

import pytest
from alpaca.data.enums import Adjustment, DataFeed
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.trading.client import TradingClient

from brokers.alpaca_broker import AlpacaBroker
from main import _build_parser


@pytest.fixture
def broker():
    trading = create_autospec(TradingClient, instance=True)
    data = create_autospec(StockHistoricalDataClient, instance=True)
    with (
        patch("brokers.alpaca_broker.TradingClient", return_value=trading),
        patch("brokers.alpaca_broker.StockHistoricalDataClient", return_value=data),
        patch("brokers.alpaca_broker.StockDataStream"),
    ):
        yield AlpacaBroker(paper=True)


@pytest.mark.parametrize("paper", [False, "false", "False", None, 0, ""])
def test_broker_refuses_a_live_account_before_building_a_client(paper):
    with patch("brokers.alpaca_broker.TradingClient") as client:
        with pytest.raises(ValueError, match="[Pp]aper"):
            AlpacaBroker(paper=paper)
    client.assert_not_called()


def test_cli_has_no_real_money_switch():
    with pytest.raises(SystemExit):
        _build_parser().parse_args(["live", "--real"])


async def test_get_position_reads_an_open_position(broker):
    broker.trading_client.get_open_position.return_value = Mock(
        symbol="SPY", qty="10", side="long", avg_entry_price="500"
    )
    position = await broker.get_position("SPY")
    assert position is not None and position.qty == 10


@pytest.mark.parametrize(
    "name, value", [("1Min", "1Min"), ("5Min", "5Min"), ("15Min", "15Min"), ("1Day", "1Day")]
)
async def test_get_bars_sends_a_valid_timeframe(broker, name, value):
    broker.data_client.get_stock_bars.return_value = Mock(data={"SPY": []})
    await broker.get_bars("SPY", timeframe=name)
    request = broker.data_client.get_stock_bars.call_args.args[0]
    assert request.timeframe.value == value


async def test_get_bars_is_split_adjusted_and_can_pick_a_feed(broker):
    broker.data_client.get_stock_bars.return_value = Mock(data={"SPY": []})
    await broker.get_bars("SPY", timeframe="5Min", feed="iex")
    request = broker.data_client.get_stock_bars.call_args.args[0]
    assert request.adjustment == Adjustment.SPLIT
    assert request.feed == DataFeed.IEX
