---
name: verify
description: Checks the trading-bot CLI starts, audits the committed backtest artifacts offline, and (with Alpaca paper keys) runs a one-year momentum backtest.
---

# Verify trading-bot

There is no server to boot. `main.py` is the only CLI (`live`, `backtest`, `optimize`). Paper only:
never pass `--real`, and never run `main.py live` as a check.

1. Install: `uv sync --frozen --group dev --group test`. The `ta-lib` wheel in `uv.lock` imported on
   Linux x86_64 without a system TA-Lib; if `import talib` fails, install the C library
   (`docs/setup.md`).
2. CLI wiring, no credentials needed:

   ```bash
   uv run python main.py --help
   ```

   Expected: `usage: main.py [-h] {live,backtest,optimize} ...`
3. Committed results still pass the audit, offline, under a second:

   ```bash
   uv run python scripts/audit_results.py
   ```

   Expected: exit 0, three `VERDICT: TRUSTWORTHY WITH CAVEATS  (0 blocking, ...)` lines, then
   `3 audited, 0 skipped, 0 unreadable.` and `No blocking findings.`
4. Backtest. Needs `ALPACA_API_KEY` and `ALPACA_SECRET_KEY` (paper) in `.env`; without them it stops
   with `Alpaca API credentials not found`:

   ```bash
   uv run python main.py backtest --strategy MomentumStrategyBacktest --start-date 2024-01-01 --end-date 2024-12-31
   ```

   Expected: exit 0 and a `--- MomentumStrategyBacktest Performance Summary ---` block ending in
   `Number of Trades:`. Do not use `scripts/run_etf_baseline.py` as a check: it rewrites `results/`.

Nothing to stop: every command exits by itself.
