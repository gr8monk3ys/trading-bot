"""The dashboard page and the API it reads have to agree, and the page stands alone.

The old page read `timestamp`, `qty` and `price` from trades and `ending_equity`
from daily metrics. The API sends none of them, so columns showed "--" and the
chart stayed flat without anything failing.
"""

import re
from datetime import datetime

import pytest
from fastapi.testclient import TestClient

import web.app as web_app
from engine.trade_history import MemoryStore, TradeHistory, TradeRecord

HEADERS = {"Authorization": "Bearer test-dashboard-token"}
SCRIPT = (web_app.STATIC_DIR / "dashboard.js").read_text(encoding="utf-8")
STYLE = (web_app.STATIC_DIR / "dashboard.css").read_text(encoding="utf-8")


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("DASHBOARD_TOKEN", "test-dashboard-token")
    closed = datetime.now().replace(microsecond=0)
    history = TradeHistory(MemoryStore())
    history.record(
        TradeRecord("SPY", "SwingRSI", "long", closed, closed, 600.0, 612.0, 10, 120.0, 0.02)
    )
    monkeypatch.setattr(web_app, "_broker", None)
    monkeypatch.setattr(web_app, "_history", history)
    # Without `with`, startup never runs, so no real broker or database is opened.
    return TestClient(web_app.app)


def _fields_read(function: str, variable: str) -> set:
    body = SCRIPT.split(f"function {function}(")[1].split("\n}\n")[0]
    return set(re.findall(rf"\b{variable}\.(\w+)", body))


def test_trades_table_reads_fields_the_api_sends(client):
    sent = client.get("/api/trades", headers=HEADERS).json()["trades"][0]
    read = _fields_read("showTrades", "t") | _fields_read("showTape", "t")
    assert {"exit_time", "exit_price", "quantity"} <= read <= sent.keys()


def test_chart_reads_fields_the_api_sends(client):
    sent = client.get("/api/daily-metrics", headers=HEADERS).json()["metrics"][0]
    assert {"date", "pnl", "trades"} == sent.keys()
    assert _fields_read("drawChart", "d") <= sent.keys() | {"toLocaleDateString"}


def test_track_record_reads_fields_the_api_sends(client):
    sent = client.get("/api/performance", headers=HEADERS).json()
    assert _fields_read("showRecord", "p") <= sent.keys()


def test_page_loads_nothing_from_other_sites(client):
    page = client.get("/", headers=HEADERS).text
    for text in (page, STYLE, SCRIPT.replace("http://www.w3.org/2000/svg", "")):
        assert not re.search(r"https?://", text)


def test_page_never_writes_markup_from_data():
    assert "innerHTML" not in SCRIPT


def test_static_files_need_the_token_too(client):
    assert client.get("/static/dashboard.css").status_code == 401
    for path in re.findall(
        r'(?:href|src)="(/static/[^"]+)"', client.get("/", headers=HEADERS).text
    ):
        assert client.get(path, headers=HEADERS).status_code == 200
    for font in re.findall(r"url\((fonts/[^)]+)\)", STYLE):
        assert client.get(f"/static/{font}", headers=HEADERS).status_code == 200


def test_live_account_is_named_as_real_money(client, monkeypatch):
    assert "Paper account" in client.get("/", headers=HEADERS).text
    monkeypatch.setattr(web_app, "_paper_mode", False)
    assert "real money" in client.get("/", headers=HEADERS).text
