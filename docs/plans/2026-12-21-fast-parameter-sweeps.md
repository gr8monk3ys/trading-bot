# Plan: test thousands of settings per strategy

Date: 2026-12-21. Decision record: ADR 0014.

## Goal

`main.py optimize` tests a real grid of settings for a strategy, thousands at
a time, in seconds to minutes, with the same trades and equity
`run_backtest` gives for each setting.

## What is wrong today

- With no `--param-ranges` the grid is empty: defaults of `False` or `0` give
  a range whose minimum is above its maximum.
- With ranges, the strategy's own `symbols` default replaces the requested
  symbols, so momentum (default `[]`) trades nothing.
- Bars are fetched again for every setting.
- The default window is the last 90 days: too short for a 200-day average,
  and inside the locked holdout (ADR 0011).
- One 13-year backtest takes 2 to 5 s, so 3,300 settings take hours.

## Shape

- `rust/`: a small library with no dependencies. It owns one loop: walk the
  sessions, ask the strategy, fill, value the book. Same seams as
  `engine/session.py`: signals from bars strictly before the session, then one
  decision per symbol, then fills in order.
- `engine/backtest_core.py`: turns loaded bars into arrays and calls the
  library through `ctypes`. Swing, trend and vol-managed signals are computed
  in Rust. Momentum's come from TA-Lib, once per distinct period, so TA-Lib
  stays the only copy of those formulas.
- `engine/sweep.py`: builds the grid, picks the fast core when it covers the
  strategy and settings, otherwise runs `run_backtest` across processes.
  Metrics always come from `PerformanceMetrics`.
- `strategies/params.py`: each strategy declares its sweep ranges next to its
  defaults (ADR 0010).
- `main.py optimize`: uses the above; defaults to the dev window, warms up on earlier bars and refuses
  dates inside the holdout.

## How we know it is right

- Parity tests run both engines on the same bars and compare every fill
  (date, symbol, side, quantity) exactly and every price and daily equity
  value to 1 part in a billion. They cover each strategy, random settings from
  its grid, flat and dynamic costs, all three execution profiles (seeded
  rejects and partial fills), naive and UTC dates, late-starting symbols and
  missing bars.
- `make check` builds the library when `cargo` is installed. Without it the
  sweep still works through Python processes, and the parity tests skip.

## Not in scope

Live or paper trading, dividends in sweeps (the gate keeps using
`run_backtest`), `daily_exits` and multi-timeframe settings (Python
path), and any claim that the best setting has an edge.
