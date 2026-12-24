"""Sweep the slower strategies' settings, and judge them without hindsight (ADR 0016).

Usage:
    uv run python scripts/run_walk_forward.py

Needs no keys and places no orders: daily prices come from Yahoo Finance. Every
setting runs through ``run_backtest`` on 2008-2019 with dividends. Each year
from 2011 is then traded with the setting that looked best on earlier years.
The locked holdout (2020 on) is never loaded.

Pass bar on 2011-2019, at COST_BPS per fill:
    1. More than SPY held at the same average exposure, dividends included.
    2. The same in both halves.
    3. Alpha t of at least 2.33: a 1 in 100 chance of being luck, for each of
       the five entries, so about 1 in 20 that any passes by luck. This stands
       in for ADR 0011's 100 round trips, which monthly rules cannot reach in
       nine years.
"""

from __future__ import annotations

import asyncio
import json
import logging
import multiprocessing
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import pandas as pd  # noqa: E402

from config import BASELINE, WINDOWS  # noqa: E402
from engine.backtest_engine import BacktestEngine  # noqa: E402
from engine.historical_bars import (  # noqa: E402
    BarsResult,
    DataUnavailableError,
    YFinanceBars,
    load_bars,
    load_dividends,
)
from engine.sweep import grid  # noqa: E402
from engine.walk_forward import Runs, alpha, judge, stats, walk_forward  # noqa: E402
from scripts.run_candidate_gate import _git_sha, _prices  # noqa: E402
from strategies.momentum_strategy_backtest import MomentumStrategyBacktest  # noqa: E402
from strategies.params import SWING_RSI_UNIVERSE, TREND_UNIVERSE, VOL_MANAGED_UNIVERSE  # noqa: E402
from strategies.swing_rsi_strategy import SwingRSIStrategy  # noqa: E402
from strategies.trend_following_strategy import TrendFollowingStrategy  # noqa: E402
from strategies.vol_managed_strategy import VolManagedStrategy  # noqa: E402

DEV = WINDOWS["dev"]
LOAD_FROM = "2006-06-01"  # DBC, the youngest ETF here, started that February
TRADE_YEARS = range(2011, 2020)
COST_BPS = 10.0  # ADR 0013's provisional cost
COSTS = [COST_BPS, 2.0]  # the second is about the real spread, to see if costs decide it
MIN_T = 2.33
RESULTS = REPO_ROOT / "results"

SWING = {
    "rsi_period": (2, 3, 4),
    "entry_rsi": (5, 10, 20, 30),
    "trend_sma_days": (100, 200),
    "exit_sma_days": (5, 10),
}


@dataclass(frozen=True)
class Entry:
    label: str
    strategy: type
    symbols: list[str]
    ranges: dict


ENTRIES = {
    "swing_index": Entry("Swing, 4 US index funds", SwingRSIStrategy, SWING_RSI_UNIVERSE, SWING),
    "swing_wide": Entry("Swing, 10 mixed funds", SwingRSIStrategy, TREND_UNIVERSE, SWING),
    "momentum": Entry(
        "Momentum, 4 stock funds",
        MomentumStrategyBacktest,
        BASELINE["symbols"],
        {
            "slow_ma_period": (50, 100, 200),
            "adx_threshold": (15, 25),
            "rsi_period": (7, 14),
            "volume_factor": (0.8, 1.2),
            "position_size_pct": (0.25,),  # a quarter each, as run_etf_baseline.py sizes it
        },
    ),
    "trend": Entry(
        "Trend, 10 mixed funds",
        TrendFollowingStrategy,
        TREND_UNIVERSE,
        {"lookback_days": (21, 63, 126, 189, 252, 315, 378)},
    ),
    "volmanaged": Entry(
        "Calm-market sizing, 5 stock funds",
        VolManagedStrategy,
        VOL_MANAGED_UNIVERSE,
        {
            "vol_lookback_days": (11, 21, 61),
            "target_vol": (0.10, 0.15, 0.20, 0.30),
            "rebalance_band": (0.10, 0.25),
        },
    ),
}


# --- running the settings ---------------------------------------------------------


class _Loaded:
    """Bars already in memory, read by ``run_backtest`` as it would a data broker."""

    def __init__(self, bars: BarsResult):
        self.bars = bars

    async def get_bars(self, symbol: str, **_) -> list:
        return self.bars.outcomes[symbol].bars


_worker: tuple


def _start_worker(bars: BarsResult, dividends: dict) -> None:
    global _worker
    _worker = (_Loaded(bars), dividends)
    logging.disable(logging.WARNING)  # one line per session per setting otherwise


def _one(name: str, setting: dict, cost_bps: float) -> pd.DataFrame:
    """Daily return, exposure and closed round trips of one setting, over the dev window."""
    entry = ENTRIES[name]
    source, dividends = _worker
    result = asyncio.run(
        BacktestEngine(broker=source).run_backtest(
            strategy_class=entry.strategy,
            symbols=entry.symbols,
            start_date=datetime.fromisoformat(LOAD_FROM),
            end_date=datetime.fromisoformat(DEV[1]),
            initial_capital=BASELINE["initial_capital"],
            strategy_params=setting,
            dividends={s: dividends[s] for s in entry.symbols},
            fixed_cost_bps=cost_bps,
        )
    )
    if result["run_metadata"]["decision_errors"]:
        raise RuntimeError(f"{name} {setting}: the strategy failed on some decisions")
    equity = result["equity_curve_series"]
    if equity.min() <= 0:
        raise RuntimeError(f"{name} {setting}: lost all of its capital")
    equity.index = _dates(equity.index)
    closed = [t["timestamp"] for t in result["trades"] if abs(float(t.get("pnl") or 0)) > 1e-9]
    trips = pd.Series(1, index=_dates(closed), dtype=int).groupby(level=0).sum()
    frame = pd.DataFrame(
        {
            "returns": equity.pct_change(),
            "exposure": pd.Series(result["exposure_curve"], index=equity.index, dtype=float),
            "round_trips": trips.reindex(equity.index, fill_value=0),
        }
    )
    return frame.loc[DEV[0] : DEV[1]]


def _dates(stamps) -> pd.DatetimeIndex:
    return pd.DatetimeIndex([pd.Timestamp(s).tz_localize(None).normalize() for s in stamps])


def run_settings(bars: BarsResult, dividends: dict, workers: int | None = None) -> dict:
    """{(entry, cost): Runs} for every setting of every entry."""
    settings = {name: grid(entry.ranges) for name, entry in ENTRIES.items()}
    tasks = [(n, i, c) for n, all_ in settings.items() for i in range(len(all_)) for c in COSTS]
    frames, started = {}, time.perf_counter()
    with ProcessPoolExecutor(
        workers or os.cpu_count() or 1,
        mp_context=multiprocessing.get_context("spawn"),
        initializer=_start_worker,
        initargs=(bars, dividends),
    ) as pool:
        jobs = {pool.submit(_one, n, settings[n][i], c): (n, i, c) for n, i, c in tasks}
        for done, job in enumerate(as_completed(jobs), 1):
            frames[jobs[job]] = job.result()
            if done % 20 == 0 or done == len(jobs):
                spent = time.perf_counter() - started
                print(f"  {done} of {len(jobs)} backtests, {spent:.0f}s", flush=True)
    out = {}
    for name in ENTRIES:
        for cost in COSTS:
            mine = {i: frames[name, i, cost] for i in range(len(settings[name]))}
            out[name, cost] = Runs(
                settings[name],
                *(
                    pd.DataFrame({i: f[column] for i, f in mine.items()})
                    for column in ("returns", "exposure", "round_trips")
                ),
            )
    return out


# --- the verdict ------------------------------------------------------------------


def evaluate(runs: dict, spy: pd.Series) -> tuple[dict, pd.DataFrame]:
    report, curves = {}, {}
    for name in ENTRIES:
        by_cost = {}
        for cost in COSTS:
            r = runs[name, cost]
            result = walk_forward(r, spy, TRADE_YEARS, cost)
            by_cost[f"{cost:g}"] = judge(result, spy, min_t=MIN_T) | {
                "picks": {str(y): r.settings[i] for y, i in result.picks.items()}
            }
            if cost == COST_BPS:
                curves[name] = (1 + result.daily).cumprod()
                curves["SPY"] = (1 + spy.loc[result.daily.index]).cumprod()
                # What picking the winner afterwards would have shown for the same years.
                same_years = r.returns.loc[result.daily.index]
                _, t = alpha(same_years.to_numpy(), spy.loc[same_years.index].to_numpy())
                best = int(t.argmax())
                hindsight = stats(same_years[best]) | {
                    "alpha_t": float(t[best]),
                    "setting": r.settings[best],
                }
        report[name] = {"settings": len(r.settings), "by_cost": by_cost, "hindsight": hindsight}
    return report, pd.DataFrame(curves)


def markdown(report: dict) -> str:
    main, low = (f"{c:g}" for c in COSTS)
    ranked = sorted(report, key=lambda n: report[n]["by_cost"][main]["alpha_t"], reverse=True)
    spy = report[ranked[0]]["by_cost"][main]["spy_buy_hold"]
    years = f"{TRADE_YEARS[0]} to {TRADE_YEARS[-1]}"
    tried = sum(r["settings"] for r in report.values())
    lines = [
        f"# Slower strategies, settings picked as you go, {years}",
        "",
        f"{tried} settings of 5 entries. Each year uses the setting that looked best on the years "
        f"before it. After {main} bps per fill (0.10%), dividends included.",
        "",
        "| Entry | Settings | Return a year | Total | SPY at same exposure | Exposure | "
        "Worst drop | Round trips | Alpha t | Verdict |",
        "|---|---|---|---|---|---|---|---|---|---|",
        f"| **Hold SPY** | | {spy['annual_return']:+.1%} | {spy['total_return']:+.1%} | | 100% | "
        f"{spy['max_drawdown']:.1%} | 1 | | |",
    ]
    for n in ranked:
        r = report[n]["by_cost"][main]
        s = r["strategy"]
        lines.append(
            f"| {ENTRIES[n].label} | {report[n]['settings']} | {s['annual_return']:+.1%} | "
            f"{s['total_return']:+.1%} | {r['spy_same_exposure']['total_return']:+.1%} | "
            f"{r['avg_gross_exposure']:.0%} | {s['max_drawdown']:.1%} | {r['round_trips']} | "
            f"{r['alpha_t']:.2f} | {r['verdict']} |"
        )
    lines += [
        "",
        f"## Does cost or hindsight decide it? Return a year, {years}",
        "",
        f"| Entry | Picked as you go, {main} bps | Picked as you go, {low} bps | "
        f"Verdict at {low} bps | Best setting picked afterwards, {main} bps |",
        "|---|---|---|---|---|",
    ]
    for n in ranked:
        a, b = report[n]["by_cost"][main], report[n]["by_cost"][low]
        h = report[n]["hindsight"]
        lines.append(
            f"| {ENTRIES[n].label} | {a['strategy']['annual_return']:+.1%} | "
            f"{b['strategy']['annual_return']:+.1%} | {b['verdict']} | "
            f"{h['annual_return']:+.1%} (alpha t {h['alpha_t']:.2f}) |"
        )
    beat = [
        ENTRIES[n].label
        for n in ranked
        if report[n]["by_cost"][main]["strategy"]["total_return"] > spy["total_return"]
    ]
    lines += [
        "",
        f"Entries that made more than holding SPY: {', '.join(beat) if beat else 'none'}.",
        "The last column cheats: it knows the answer. It shows what a plain sweep would claim.",
        f"Data: Yahoo Finance daily prices, {LOAD_FROM} to {DEV[1]}. Commit `{_git_sha()[:7]}`.",
        "",
    ]
    return "\n".join(lines)


def chart(curves: pd.DataFrame, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    palette = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac")
    colors = dict(zip(ENTRIES, palette, strict=False))
    fig, ax = plt.subplots(figsize=(9, 5), dpi=160)
    ax.plot(curves.index, curves["SPY"] * 100, color="#6b6b6b", lw=2, ls="--", label="Hold SPY")
    for name, color in colors.items():
        ax.plot(curves.index, curves[name] * 100, color=color, lw=2, label=ENTRIES[name].label)
    ax.axhline(100, color="#d9d9d9", lw=1, zorder=0)
    years = f"{TRADE_YEARS[0]} to {TRADE_YEARS[-1]}"
    ax.set_title(f"Slower strategies against holding SPY, {years}", loc="left", fontsize=13)
    ax.set_ylabel("Value of $100 (after costs)", color="#5c5c5c")
    ax.grid(axis="y", color="#ececec", lw=0.8)
    ax.tick_params(colors="#5c5c5c", length=0)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.legend(frameon=False, loc="upper left", labelcolor="#1a1a1a")
    ax.margins(x=0.01)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def load() -> tuple[BarsResult, dict, pd.Series]:
    """Daily bars, dividends and SPY's total return, all ending before the holdout."""
    symbols = sorted({s for entry in ENTRIES.values() for s in entry.symbols})
    end = WINDOWS["holdout"][0]  # Yahoo leaves the end date itself out
    print(f"Downloading daily prices for {len(symbols)} funds ...", flush=True)

    async def fetch():
        return await load_bars(YFinanceBars(), symbols, LOAD_FROM, end), await load_dividends(
            symbols
        )

    bars, dividends = asyncio.run(fetch())
    if not bars.ok:
        raise DataUnavailableError(bars)
    return bars, dividends, _prices("SPY", LOAD_FROM, end, adjusted=True).pct_change().dropna()


def main() -> int:
    bars, dividends, spy = load()
    last = bars.sessions()[-1].date()
    if str(last) > DEV[1]:
        raise SystemExit(f"Prices run to {last}, inside the locked holdout; nothing was tested.")
    report, curves = evaluate(run_settings(bars, dividends), spy)
    RESULTS.mkdir(exist_ok=True)
    stem = RESULTS / "walk_forward_dev"
    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "commit": _git_sha(),
        "data_source": bars.source,
        "trade_years": [TRADE_YEARS[0], TRADE_YEARS[-1]],
        "cost_bps": COSTS,
        "entries": report,
    }
    text = markdown(report)
    stem.with_suffix(".json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    stem.with_suffix(".md").write_text(text, encoding="utf-8")
    chart(curves, stem.with_suffix(".png"))
    print(text)
    print("Saved to results/walk_forward_dev.md, .json and .png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
