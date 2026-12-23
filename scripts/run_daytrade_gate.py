"""Test the day trading rules on Alpaca's past 5-minute bars (ADR 0015).

Usage:
    uv run python scripts/run_daytrade_gate.py            # needs paper keys in .env
    uv run python scripts/run_daytrade_gate.py --refresh  # download the bars again

Reads prices only; it places no orders. The dev window (2016-2019) runs for
every rule. The holdout (2020-01-01 .. 2026-10-30, shared with
run_candidate_gate.py) opens only for the rules that pass dev, and
results/holdout_lock.json records the look.

Pass bar, on the window, at COST_BPS per fill:
    1. Better Sharpe ratio than holding SPY over the same days.
    2. The same in both halves of the window.
    3. At least 100 round trips.
Day trading is in cash every night, so Sharpe (return for the risk taken) is
the fair comparison; the plain return next to SPY's is printed as well.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import date, datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from engine.intraday import RULES, build_days, hold_day, performance, simulate  # noqa: E402
from scripts.run_candidate_gate import LOCK, WINDOWS, _git_sha  # noqa: E402

SYMBOLS = ["SPY", "QQQ"]
FIRST_DATE = "2016-01-04"  # Alpaca's history starts in 2016
DEV = (FIRST_DATE, WINDOWS["dev"][1])
HOLDOUT = WINDOWS["holdout"]
COST_BPS = 2.0
COST_GRID = [0.0, 1.0, 2.0, 5.0]
MIN_ROUND_TRIPS = 100
CACHE = REPO_ROOT / "data" / "historical"
RESULTS = REPO_ROOT / "results"
LABELS = {
    "opening_range": "Opening range",
    "noise_area": "Noise area",
    "last_half_hour": "Last half hour",
    "hold_day": "Hold 9:30 to 3:55, no rule",
}


# --- data -----------------------------------------------------------------------


def _frame(rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows).rename(
        columns={"o": "open", "h": "high", "l": "low", "c": "close", "v": "volume", "vw": "vwap"}
    )
    df.index = pd.to_datetime(df.pop("t"), utc=True)
    return df[["open", "high", "low", "close", "volume", "vwap"]]


def download() -> None:
    """Fetch 5-minute bars, SPY's total-return closes and the calendar into CACHE."""
    from alpaca.data.enums import Adjustment, DataFeed
    from alpaca.data.historical import StockHistoricalDataClient
    from alpaca.data.requests import StockBarsRequest
    from alpaca.data.timeframe import TimeFrame, TimeFrameUnit
    from alpaca.trading.client import TradingClient
    from alpaca.trading.requests import GetCalendarRequest

    from config import require_alpaca_credentials

    creds = require_alpaca_credentials("the day trading test")
    keys = {"api_key": creds["API_KEY"], "secret_key": creds["API_SECRET"]}
    data = StockHistoricalDataClient(**keys, raw_data=True)
    start = datetime.fromisoformat(FIRST_DATE).replace(tzinfo=timezone.utc)
    end = datetime.fromisoformat(HOLDOUT[1] + "T23:59").replace(tzinfo=timezone.utc)
    CACHE.mkdir(parents=True, exist_ok=True)

    def fetch(symbol, timeframe, adjustment):
        request = StockBarsRequest(
            symbol_or_symbols=symbol,
            timeframe=timeframe,
            start=start,
            end=end,
            adjustment=adjustment,
            feed=DataFeed.SIP,
        )
        rows = data.get_stock_bars(request).get(symbol)
        if not rows:
            raise SystemExit(f"Alpaca returned no bars for {symbol}; nothing was tested.")
        return _frame(rows)

    for symbol in SYMBOLS:
        print(f"Downloading {symbol} 5-minute bars since 2016 ...", flush=True)
        bars = fetch(symbol, TimeFrame(5, TimeFrameUnit.Minute), Adjustment.SPLIT)
        bars.to_csv(CACHE / f"daytrade_{symbol}.csv.gz")
    fetch("SPY", TimeFrame.Day, Adjustment.ALL).to_csv(CACHE / "daytrade_spy_daily.csv.gz")
    calendar = TradingClient(**keys, paper=True).get_calendar(
        GetCalendarRequest(start=date.fromisoformat(FIRST_DATE), end=end.date())
    )
    sessions = {str(c.date): c.close.strftime("%H:%M") for c in calendar}
    # Written last: its presence means the download finished.
    (CACHE / "daytrade_calendar.json").write_text(json.dumps(sessions), encoding="utf-8")


def load() -> tuple[dict, pd.Series, list[str]]:
    sessions = json.loads((CACHE / "daytrade_calendar.json").read_text(encoding="utf-8"))
    skipped: list[str] = []
    days = {}
    for symbol in SYMBOLS:
        bars = pd.read_csv(CACHE / f"daytrade_{symbol}.csv.gz", index_col=0, parse_dates=True)
        days[symbol] = build_days(bars, sessions, skipped=skipped)
    # A date missing for one symbol is dropped for both, so sizing stays equal.
    common = set.intersection(*({d.date for d in v} for v in days.values()))
    days = {s: [d for d in v if d.date in common] for s, v in days.items()}
    spy = pd.read_csv(CACHE / "daytrade_spy_daily.csv.gz", index_col=0, parse_dates=True)["close"]
    spy.index = pd.DatetimeIndex(spy.index.tz_convert("America/New_York").strftime("%Y-%m-%d"))
    return days, spy.pct_change().dropna(), sorted(set(skipped))


# --- the test -------------------------------------------------------------------


def evaluate(days: dict, spy: pd.Series, window: tuple[str, str], cost_bps: float = COST_BPS):
    """Run every rule (and the no-rule control) on one window."""
    lo, hi = pd.Timestamp(window[0]), pd.Timestamp(window[1])
    cut = {s: [d for d in v if lo <= d.date <= hi] for s, v in days.items()}
    report, curves = {}, {}
    for name, rule in {**RULES, "hold_day": hold_day}.items():
        daily, trades = simulate(cut, rule, cost_bps)
        bench = spy.loc[daily.index]  # a missing SPY day raises, never counts as zero
        own, held = performance(daily), performance(bench)
        half = len(daily) // 2
        halves = [
            {
                "from": str(daily.index[part][0].date()),
                "to": str(daily.index[part][-1].date()),
                "sharpe": performance(daily.iloc[part])["sharpe"],
                "spy_sharpe": performance(bench.iloc[part])["sharpe"],
            }
            for part in (slice(0, half), slice(half, None))
        ]
        x = np.column_stack([np.ones(len(bench)), bench.to_numpy()])
        coef, *_ = np.linalg.lstsq(x, daily.to_numpy(), rcond=None)
        resid = daily.to_numpy() - x @ coef
        cov = resid.var(ddof=2) * np.linalg.inv(x.T @ x)
        gross = [t.ret * 1e4 + 2 * cost_bps for t in trades]
        checks = {
            "beats_spy_sharpe": own["sharpe"] > held["sharpe"],
            "in_both_halves": all(h["sharpe"] > h["spy_sharpe"] for h in halves),
            f"at_least_{MIN_ROUND_TRIPS}_round_trips": len(trades) >= MIN_ROUND_TRIPS,
        }
        report[name] = {
            "strategy": own,
            "spy_buy_hold": held,
            "halves": halves,
            "round_trips": len(trades),
            "win_rate": float(np.mean([t.ret > 0 for t in trades])) if trades else 0.0,
            "gross_bps_per_trade": float(np.mean(gross)) if gross else 0.0,
            "break_even_cost_bps": float(np.mean(gross)) / 2 if gross else 0.0,
            "alpha_annual": float(coef[0] * 252),
            "alpha_t": float(coef[0] / math.sqrt(cov[0, 0])) if cov[0, 0] > 0 else 0.0,
            "beta": float(coef[1]),
            "by_cost": {
                f"{c:g}": performance(simulate(cut, rule, c)[0])["annual_return"] for c in COST_GRID
            },
            "checks": checks,
            "verdict": "PASS" if all(checks.values()) else "FAIL",
        }
        curves[name] = (1 + daily).cumprod()
        curves["SPY"] = (1 + bench).cumprod()
    return report, pd.DataFrame(curves)


def open_holdout(passed: list[str], reopen: str | None) -> bool:
    """Record a look at the shared holdout; False when it was opened before without a reason."""
    entry = {
        "at": datetime.now(timezone.utc).isoformat(),
        "candidate": "daytrade:" + ",".join(passed),
        "commit": _git_sha(),
        "params": "fixed in engine/intraday.py (ADR 0015)",
        "cost_bps": COST_BPS,
    }
    lock = {"window": HOLDOUT, "openings": []}
    if LOCK.exists():
        lock = json.loads(LOCK.read_text(encoding="utf-8"))
        if not reopen:
            return False
        entry["reason"] = reopen
    lock["openings"].append(entry)
    LOCK.write_text(json.dumps(lock, indent=2) + "\n", encoding="utf-8")
    return True


# --- output ---------------------------------------------------------------------


def markdown(window: str, dates: tuple[str, str], report: dict, skipped: list[str]) -> str:
    ranked = sorted(report, key=lambda n: report[n]["strategy"]["sharpe"], reverse=True)
    spy = report[ranked[0]]["spy_buy_hold"]
    lines = [
        f"# Day trading rules, {window} window ({dates[0]} .. {dates[1]})",
        "",
        f"After {COST_BPS:g} bps per fill (0.02% each way), no leverage, half in SPY and half in "
        "QQQ. Ranked by Sharpe ratio.",
        "",
        "| Rule | Return a year | Total | Sharpe | Worst drop | Round trips | Wins | Alpha t | Verdict |",
        "|---|---|---|---|---|---|---|---|---|",
        f"| **Hold SPY** | {spy['annual_return']:+.1%} | {spy['total_return']:+.1%} | "
        f"{spy['sharpe']:.2f} | {spy['max_drawdown']:.1%} | 1 | | | |",
    ]
    for n in ranked:
        r = report[n]
        s = r["strategy"]
        verdict = "control" if n == "hold_day" else r["verdict"]
        lines.append(
            f"| {LABELS[n]} | {s['annual_return']:+.1%} | {s['total_return']:+.1%} | "
            f"{s['sharpe']:.2f} | {s['max_drawdown']:.1%} | {r['round_trips']} | "
            f"{r['win_rate']:.0%} | {r['alpha_t']:.2f} | {verdict} |"
        )
    lines += [
        "",
        "## Return a year at other costs per fill",
        "",
        "| Rule | " + " | ".join(f"{c:g} bps" for c in COST_GRID) + " | Breaks even at |",
        "|---" * (len(COST_GRID) + 2) + "|",
    ]
    for n in ranked:
        costs = " | ".join(f"{report[n]['by_cost'][f'{c:g}']:+.1%}" for c in COST_GRID)
        lines.append(f"| {LABELS[n]} | {costs} | {report[n]['break_even_cost_bps']:.1f} bps |")
    beat = [
        LABELS[n]
        for n in ranked
        if n != "hold_day" and report[n]["strategy"]["total_return"] > spy["total_return"]
    ]
    lines += [
        "",
        f"Rules that made more than holding SPY: {', '.join(beat) if beat else 'none'}.",
        f"Rules tried: {len(RULES)}, each with one fixed setting. Days left out for missing "
        f"bars: {len(skipped)}.",
        f"Data: Alpaca, all US exchanges, 5-minute bars. Commit `{_git_sha()[:7]}`.",
        "",
    ]
    return "\n".join(lines)


def chart(curves: pd.DataFrame, title: str, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"opening_range": "#f47230", "noise_area": "#257de0", "last_half_hour": "#00b894"}
    fig, ax = plt.subplots(figsize=(9, 5), dpi=160)
    ax.plot(curves.index, curves["SPY"] * 100, color="#6b6b6b", lw=2, ls="--", label="Hold SPY")
    for name, color in colors.items():
        ax.plot(curves.index, curves[name] * 100, color=color, lw=2, label=LABELS[name])
    ax.axhline(100, color="#d9d9d9", lw=1, zorder=0)
    ax.set_title(title, loc="left", fontsize=13, color="#1a1a1a")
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


def save(window: str, dates: tuple[str, str], report: dict, curves, skipped) -> None:
    stem = RESULTS / f"daytrade_{window}"
    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "window": dates,
        "commit": _git_sha(),
        "cost_bps": COST_BPS,
        "skipped_days": skipped,
        "rules": report,
    }
    text = markdown(window, dates, report, skipped)
    stem.with_suffix(".json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    stem.with_suffix(".md").write_text(text, encoding="utf-8")
    title = f"Day trading rules against holding SPY, {dates[0][:4]} to {dates[1][:4]}"
    chart(curves, title, stem.with_suffix(".png"))
    print(text)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--refresh", action="store_true", help="download the bars again")
    ap.add_argument("--reopen", help="reason for another look at the holdout")
    args = ap.parse_args(argv)
    if args.refresh or not (CACHE / "daytrade_calendar.json").exists():
        download()
    days, spy, skipped = load()

    report, curves = evaluate(days, spy, DEV)
    save("dev", DEV, report, curves, skipped)
    passed = [n for n in RULES if report[n]["verdict"] == "PASS"]
    if not passed:
        print("No rule passed the dev window, so the holdout stays closed (ADR 0011).")
    elif not open_holdout(passed, args.reopen):
        print(f'Passed dev: {passed}. The holdout was opened before; use --reopen "<reason>".')
    else:
        report, curves = evaluate(days, spy, HOLDOUT)
        save("holdout", HOLDOUT, report, curves, skipped)
        print(f"Only these passed dev and count in the holdout: {', '.join(passed)}.")
    print("Saved to results/daytrade_*.md, .json and .png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
