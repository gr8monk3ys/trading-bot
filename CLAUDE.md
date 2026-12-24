# CLAUDE.md

Alpaca paper-trading bot in async Python with a backtester. Verdict, from
`results/etf_baseline_2020-2024_exposure_sweep.md` (2020-2024, exits active):
momentum +17.6% / Sharpe 0.19 at rf=2% (0.42 at rf=0) / 26 trades vs SPY buy-and-hold +95.3% / 0.75 (rf=0).
Nothing here beats buy-and-hold. Paper only; never deploy real capital.
Cite only that file for numbers; older `results/*.md` carry SUPERSEDED banners.

## How we work

`.claude/settings.json` loads four plugins from the `lorenzos-claude-code`
marketplace (gr8monk3ys/skills), in every clone and every cloud session. Use
them every time, not only when one happens to trigger:

- **Matt Pocock's skills** (`mattpocock-skills`) for the engineering process:
  `grilling` before building something new, `tdd` for any behaviour change,
  `diagnosing-bugs` for bugs, `code-review` before calling work done and `pr`
  for the PR body. Prefer them over overlapping skills from other plugins.
- **Impeccable** for any UI, layout, styling or on-screen copy: run
  `/impeccable critique` or `/impeccable audit` on it before you're done.
- **Ponytail** is always on: the simplest code that works, no unrequested
  abstractions or dependencies. Run `ponytail-review` on the diff before
  opening a PR and cut what the task didn't need.
- **Plan first:** anything bigger than a quick fix starts as a one-page plan
  in `docs/plans/` (skill `plan-first`), then a fresh context builds from it.
- **Prove it:** a failing test first, `./scripts/verify` green, and the change
  seen running, with desktop and phone screenshots for UI (skill `prove-it`).
  Set up what is missing yourself; stop only for a credential, API key or device.
- **Merging:** a green PR merges itself through the merge gate once
  `./scripts/verify` is green and the Claude review passed its head. Register
  the repo in orchestrator's `repos.yml` with `allow_reviewed: true`.
- **Secrets:** `.claude/settings.json` denies reading `.env` files and keys
  (examples and templates stay readable). Ask for a value; never work around
  the rule with a shell command.
- **Personal notes** go in `CLAUDE.local.md` (gitignored).
- **Tests:** `./scripts/verify` is the one gate: `make check` (ruff, black,
  the strict-warning unit tests), the gates CI enforces; CI adds a coverage
  pass and a non-blocking mypy. Unit tests only, never a broker call. A hook
  runs it before a session can finish and won't let it end while it fails.
  Never skip, weaken or delete a test to get it green.

## Run / test

- Install: `uv sync --group dev --group test`; TA-Lib C library required.
- Tests: `uv run pytest tests/unit/` (CI also runs it with `-W error`).
  `asyncio_mode = auto`; never add `@pytest.mark.asyncio`.
- Lint: `uv run ruff check . && uv run black --check .` (line length 100).
- Everything CI runs locally: `make check` (ruff, black, strict-warning unit tests).
- Backtest: `uv run python main.py backtest --strategy MomentumStrategyBacktest --start-date 2024-01-01 --end-date 2024-12-31`
- Paper: `uv run python main.py live` (needs `.env`; `--force` outside market hours).
- Regenerate the canonical numbers: `uv run python scripts/run_etf_baseline.py`.
- Backtest costs: the broker runs a dynamic spread + impact model (a few bps) unless
  `fixed_cost_bps` is passed; `config.BASELINE`'s 40 + 10 bps is NOT applied by
  default (ADR 0013). The gate charges a flat 50 bps per fill (`--cost-bps`).
- Sweep settings: `make core` once (needs cargo), then
  `uv run python main.py optimize --strategy SwingRSI --cost-bps 50`. Dev window only; it
  refuses holdout dates. A winner is a new candidate for the gate, not a result.
- New candidates go through `scripts/run_candidate_gate.py --candidate <name> --window dev` first; the holdout
  window is locked (`results/holdout_lock.json`, ADR 0011). Never open it for a
  candidate that failed dev, and never tune against it.
- Day trading rules (ADR 0015): `scripts/run_daytrade_gate.py` tests them, `scripts/run_daytrade_paper.py`
  trades one on paper. Both call the same functions in `engine/intraday.py`.
- Audit the committed artifacts: `uv run python scripts/audit_results.py`
  (`--all` adds the superseded runs, which are NOT TRUSTWORTHY on purpose).

## Where things live

- `strategies/` momentum (+ `_backtest` daily variant), mean reversion, adaptive
  regime switcher, `risk_manager/`, `base_strategy.py`.
- `brokers/` Alpaca wrapper, backtest broker, `order_builder.py`.
- `engine/` backtest engine, performance metrics, strategy manager, order submission.
- `utils/` circuit breaker, market regime, websocket, audit log. Trade history is `engine/trade_history.py`.
- `main.py` the only CLI: `live`, `backtest`, `optimize`.
- `results/` committed backtest artifacts; `docs/architecture.md` for the data flow.
- Unvalidated quant code (factor models, pairs trading, walk-forward harness) is
  on branch `archive/research`, not on main.

## Gotchas

- Every broker call is async. `OrderBuilder` is imported inside methods (circular import).
- No strategy subscribes to bars: `LiveSession` is the only subscriber and drives
  `prepare()`/`decide()`; strategies never hold a broker for orders (ADR 0001).
- Both paths run through `engine/session.py`: strategies `prepare()`/`decide()`, the
  session submits. Backtests use the daily rules (opposite-signal exits, no trailing
  stops) unless `daily_exits=True`; live sessions use brackets and trailing stops.
- Strategy discovery is import-based; a strategy must be importable from `strategies/`.
- Do not add features without a >=50-trade out-of-sample backtest. Delete a module's
  tests and config in the same commit as the module.
- Every refactor step must reproduce the committed baseline JSON before merge; the
  baseline pins `data_source: yfinance` in `config.BASELINE` (ADR 0002, 0008).
- `rust/` repeats the daily loop for sweeps (ADR 0014). A change to `run_backtest`, the
  cost model or a covered strategy needs the same change there, then `make core`;
  `tests/unit/engine/test_backtest_core.py` fails otherwise.
- Strategy parameters are declared once in `strategies/params.py`; an unknown key
  raises. Kelly sizing is off by default until a >=50-trade backtest says otherwise
  (ADR 0006, 0010).

## Agent skills

### Issue tracker

GitHub Issues on `gr8monk3ys/trading-bot`, via the `gh` CLI. See `docs/agents/issue-tracker.md`.

### Triage labels

The five canonical roles, label string equal to role name. See `docs/agents/triage-labels.md`.

### Domain docs

Single-context: `GLOSSARY.md` + `docs/adr/` at the repo root. See `docs/agents/domain.md`.
