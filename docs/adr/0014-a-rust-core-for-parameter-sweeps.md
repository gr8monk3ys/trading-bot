# 0014. A Rust core for parameter sweeps, checked against Python

Date: 2026-12-21. Status: accepted.

## Context

`main.py optimize` could not test settings. Without `--param-ranges` its grid
was empty (a default of `False` or `0` gave a range that ended before it
began). With ranges, momentum's own empty `symbols` default replaced the
requested symbols, so it traded nothing. It fetched bars again for every
setting, and its default window was the last 90 days, inside the locked
holdout (ADR 0011).

It was also too slow to matter. The owner wants thousands of settings per
strategy. A 2008-2019 backtest took 10 to 14 s, so 3,300 swing settings would
have taken about ten hours.

## Decision

1. `run_backtest` stays the reference. Baselines, the candidate gate and every
   quoted number keep using it.
2. `rust/` repeats its daily loop for sweeps: signals from bars strictly
   before the session, one decision per symbol, fills in order, the same cost
   model and the same seeded random stream. It has no dependencies.
   `engine/backtest_core.py` calls it through `ctypes`, so there is no new
   Python package and no build backend.
3. The core covers swing, trend, vol-managed and daily momentum.
   `backtest_core.supports` says which settings; the rest (`daily_exits`,
   multi-timeframe, crypto pairs, mean reversion, adaptive, SimpleMA) run
   `run_backtest` in parallel processes. Momentum's indicators still come from
   TA-Lib, computed once per period per sweep.
4. Metrics have one implementation: fills from either engine go through
   `_calculate_trade_pnl` and `PerformanceMetrics`.
5. Parity is a test, not a claim. `tests/unit/engine/test_backtest_core.py`
   compares every fill exactly, and every price and daily equity value to one
   part in a billion. A change to `run_backtest`, the cost model or a covered
   strategy must change `rust/` in the same commit or drop that strategy from
   `supports`. A library older than its source is not used.
6. `optimize` defaults to the dev window and refuses dates that overlap the
   holdout. Each strategy declares its ranges as `SWEEP`, next to its defaults
   (ADR 0010).
7. `optimize` loads about two years of bars before the window and scores only
   the window. Otherwise a 504-day lookback sits out 2008 and 2009 and ranks
   higher for having skipped the crash.

## Measured

2008-2019, 50 bps per fill, made-up prices, four CPU cores. The first two
columns are extrapolated from 4 and 32-40 settings, without the warm-up years;
the last is `optimize` running the full grid with them.

| Grid | Before, one at a time | Python, four processes | Rust core |
|---|---|---|---|
| Swing, 3,300 settings | about 9.6 hours | about 37 minutes | 9 seconds |
| Momentum, 2,880 settings | about 11.5 hours | about 62 minutes | 20 seconds |
| Vol-managed, 2,600 settings | not measured | not measured | 4 seconds |
| Trend, 484 settings | not measured | not measured | 1 second |

The prices were made up because the machine that ran this could not reach
Yahoo Finance. The timings carry over; no return from it means anything.

## Considered

- Python across processes only. It is enough for a few hundred settings and is
  the fallback. At half an hour to an hour per grid it is not enough to try
  several universes or cost levels in one sitting.
- PyO3 and maturin. A nicer binding, but it makes a Rust toolchain part of
  `uv sync` for everyone, including live trading, which never uses this.

## Consequences

- `make core` builds the library and needs `cargo`. `make check` builds it when
  `cargo` is installed; CI always does. Without it, sweeps are slow but right,
  and the parity tests skip.
- The daily loop now exists twice. The parity test is what makes that safe.
- Testing thousands of settings makes a good-looking winner by luck more
  likely, not less (ADR 0013, "Multiple testing"). `optimize` prints how many
  settings it tried and says that nothing checks the winner on other prices.
  There is still no walk-forward or train/test split on `main`; a winner is a
  new candidate for the gate, not a result.
