# trading-bot

An Alpaca paper-trading bot built to beat buying SPY and holding it. It has not.
Seven ideas went in and none of them won, so the paper account now has a script
that buys SPY and leaves it alone.

![Value of $100 from 2011 to 2019 after costs: five slower strategies all finish far below a dashed line that simply holds SPY](results/walk_forward_dev.png)

Each line picks its settings as it goes, using only the years before. The dashed
one does nothing.

**Paper only.** The broker class raises an error on a live account, and no flag or
environment variable turns that off
([ADR 0015](docs/adr/0015-paper-only-and-day-trading-candidates.md)).

## The number

| 2020 to 2024, SPY/QQQ/IWM/EFA | Total return | Sharpe (0% risk-free) | Trades |
|---|---|---|---|
| Momentum strategy, its best sizing | **+17.6%** | 0.42 | 26 |
| Buy SPY, do nothing | **+95.3%** | 0.75 | none |

26 trades is under the 50 this repo asks for before it believes a statistic, and
the strategy was only 54% invested on average. Neither caveat closes the gap.

Source: [the exposure sweep](results/etf_baseline_2020-2024_exposure_sweep.md). It
prints a Sharpe of 0.19 for the strategy because it subtracts a 2% risk-free rate
there and none for SPY. The table above puts both at 0%.

## Day trading went worse

![Value of $100 from 2016 to 2019 after costs: three day trading rules end below where they started while holding SPY climbs steadily](results/daytrade_dev.png)

Three published rules, each at one fixed setting, on SPY and QQQ. All three
lost money after costs, and none would have beaten SPY with free trading
([the full table](results/daytrade_dev.md)).

## Four flattering bugs

The first backtests said +646%, then +53%, then +42.9%. Each was a measurement
bug.

- **It could not sell.** The signal never said `sell`, and the engine never called
  the method that held the exit rules. Every early run bought once and held:
  market return with a strategy's name on it
  ([#84](https://github.com/gr8monk3ys/trading-bot/pull/84)).
- **It could not see its own positions**, its short sales booked no liability, and
  it sized off leftover cash, so the small drawdown was mostly money doing nothing
  ([#74](https://github.com/gr8monk3ys/trading-bot/pull/74)).
- **The adaptive strategy never switched.** Both halves traded at once, sometimes
  against each other
  ([#89](https://github.com/gr8monk3ys/trading-bot/pull/89)).
- **One filter carried the whole thing.** With the Bollinger filter off there were
  finally enough trades to judge, and the bare signal
  [loses money](results/bollinger_filter_ab_2020-2024.md)
  ([#88](https://github.com/gr8monk3ys/trading-bot/pull/88)).

The checks that would have caught the first two are now a separate tool,
[backtest-audit](https://github.com/gr8monk3ys/backtest-audit).
`scripts/audit_results.py` runs it on every current result. They come back
"trustworthy with caveats", and the caveats are the two under the table. The two
superseded runs still come back "not trustworthy".

## What keeps it honest

- Every new idea has to pass a gate on old data first, after costs, against SPY
  held at the same exposure.
- The years after that are a locked holdout. Nothing has passed, so it has never
  been opened.
- If a sweep of 151 settings finds nothing, the rule is to stop, not to add
  settings ([ADR 0016](docs/adr/0016-swing-settings-judged-without-hindsight.md)).
- Changes to the engine have to reproduce the committed baseline before they
  merge.

The long version, with every number that turned out to be wrong and why, is in
[`results/where_we_landed.md`](results/where_we_landed.md).

## Run it

Python 3.11.5 or newer, [`uv`](https://docs.astral.sh/uv/) and the TA-Lib C library
(`brew install ta-lib`; the Linux recipe is in [`docs/setup.md`](docs/setup.md)).

```bash
uv sync --group dev --group test

uv run python scripts/audit_results.py      # audit the committed results
uv run python scripts/run_etf_baseline.py   # regenerate the table above
uv run pytest tests/unit/
```

Those need no account. The rest needs free Alpaca paper keys in `.env`:

```bash
cp .env.example .env

uv run python -m scripts.hold_spy_paper --check   # show the account, order nothing
uv run python main.py backtest --strategy MomentumStrategyBacktest \
    --symbols SPY,QQQ --start-date 2024-01-01 --end-date 2024-12-31
uv run python main.py live                        # trade the paper account
```

Without `--check`, `hold_spy_paper` buys SPY with the paper account's cash.

<details>
<summary>The other scripts</summary>

```bash
make core                                           # once, needs cargo: the fast loop for sweeps
uv run python main.py optimize --strategy SwingRSI --cost-bps 50   # sweep settings, dev window only
uv run python scripts/run_candidate_gate.py --candidate trend --window dev   # judge one idea
uv run python -m scripts.run_daytrade_gate          # test the three day trading rules (paper keys)
uv run python -m scripts.run_daytrade_paper --rule noise_area --days 20      # run one on paper
uv run python scripts/audit_results.py --all        # the superseded runs too; exits 1 on purpose
```

</details>

## What is here

Seven strategies, a backtest engine with spread and market impact, a Rust copy of
its daily loop for sweeps, a risk manager, a daily-loss circuit breaker, the
Alpaca broker wrapper and a small [web dashboard](docs/DASHBOARD_GUIDE.md).
[`docs/architecture.md`](docs/architecture.md) has the data flow and
[`docs/strategy_guide.md`](docs/strategy_guide.md) the signals.

None of this is financial advice. The best thing it found was to buy the index.

## Licence

[GPL-3.0](LICENSE). Made by [Lorenzo Scaturchio](https://lscaturchio.xyz).
