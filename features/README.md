# Feature map

Offline checks, run from the repo root after `uv sync --group dev --group test`. No check
contacts a broker. A live session and a backtest need Alpaca paper keys, so they have no row.

| Feature | Check | Expect |
|---|---|---|
| CLI | `uv run python main.py --help` | `usage: main.py [-h] {live,backtest,optimize} ...` |
| Audit the committed backtest results | `uv run python scripts/audit_results.py` | `3 audited, 0 skipped, 0 unreadable.` and `No blocking findings.` |
| Order gate: every order goes through one submission path | `uv run pytest tests/unit/engine -k order_submission --no-cov -q` | `13 passed` |
| Web dashboard: health is public, data needs the token | `env -u ALPACA_API_KEY -u ALPACA_SECRET_KEY DASHBOARD_TOKEN=dummy TRADE_HISTORY_DB=$(mktemp -d)/th.db uv run python -c 'from fastapi.testclient import TestClient as C; from web.app import app; c=C(app).__enter__(); h={"Authorization":"Bearer dummy"}; print(c.get("/api/health").status_code, c.get("/api/trades").status_code, c.get("/api/trades",headers=h).status_code)'` | last line `200 401 200` (run it where no `.env` holds Alpaca keys, or the dashboard connects to the broker) |
