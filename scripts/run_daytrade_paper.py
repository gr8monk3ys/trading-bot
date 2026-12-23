"""Trade one day trading rule on the Alpaca PAPER account (ADR 0015).

Usage:
    uv run python scripts/run_daytrade_paper.py --rule noise_area            # one session
    uv run python scripts/run_daytrade_paper.py --rule noise_area --days 20  # keep going
    uv run python scripts/run_daytrade_paper.py --report                     # results so far

Leave it running: it waits for the open, looks at each finished 5-minute bar,
and is flat by 15:55 New York time (five minutes before an early close). It
always builds ``AlpacaBroker(paper=True)``, which refuses a live account.

The rule functions are the ones the backtest runs. Two things differ: today's
bars come from the IEX exchange alone, because Alpaca's free plan has no live
feed of all exchanges, and fills are Alpaca's simulation, which ignores the
delay and the effect of an order on the price.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import logging
import signal
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import pandas as pd  # noqa: E402

from engine.intraday import FIELDS, RULES, build_days  # noqa: E402
from engine.order_submission import OrderIntent, OrderSubmission  # noqa: E402
from scripts.trend_paper_report import COLUMNS, slippage_bps  # noqa: E402

logger = logging.getLogger("daytrade_paper")
SYMBOLS = ["SPY", "QQQ"]
LOG_DIR = REPO_ROOT / "logs"
ORDERS, DAYS = "daytrade_orders.csv", "daytrade_days.csv"
DAY_COLUMNS = ["date", "rule", "equity_start", "equity_end", "orders"]
BAR = timedelta(minutes=5)
BAR_DELAY = 4.0  # seconds after a bar ends before asking for it
MAX_DAILY_LOSS = 0.03


def append(name: str, columns: list[str], row: list) -> None:
    LOG_DIR.mkdir(exist_ok=True)
    path = LOG_DIR / name
    new = not path.exists()
    with path.open("a", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        if new:
            writer.writerow(columns)
        writer.writerow(row)


def bars_frame(bars) -> pd.DataFrame:
    rows = [[getattr(b, f) for f in FIELDS] for b in bars]
    return pd.DataFrame(
        rows, columns=FIELDS, index=pd.DatetimeIndex([b.timestamp for b in bars], tz="UTC")
    ).astype(float)


class PaperDay:
    """One session of one rule."""

    def __init__(self, broker, rule: str, *, sleep=asyncio.sleep):
        self.broker, self.rule, self.sleep = broker, rule, sleep
        self.orders = 0
        self.history: dict[str, pd.DataFrame] = {}

    async def run(self) -> None:
        from utils.circuit_breaker import CircuitBreaker

        clock = await self.broker.get_clock()
        now, close = clock.timestamp, clock.next_close
        self.today = str(pd.Timestamp(close).tz_convert("America/New_York").date())
        self.open = pd.Timestamp(f"{self.today} 09:30", tz="America/New_York")
        self.close = pd.Timestamp(close)
        self.n_bars = int((self.close - self.open) / BAR)
        await self.load_history()

        # No calendar blocking: the backtest trades every session, so must this.
        # This runner does the closing after a halt, so the breaker must not as well.
        self.breaker = CircuitBreaker(
            max_daily_loss=MAX_DAILY_LOSS, use_economic_calendar=False, auto_close_positions=False
        )
        await self.breaker.initialize(self.broker)
        self.submission = OrderSubmission(self.broker, circuit_breaker=self.breaker)
        equity = float((await self.broker.get_account()).equity)
        self.slot = equity / len(SYMBOLS)

        held = await self.held()
        ours = self.traded_today()
        foreign = [s for s, qty in held.items() if qty and s not in ours]
        if foreign:
            raise SystemExit(
                f"The paper account already holds {', '.join(foreign)} from something else. "
                "Close it first, or this would trade against it."
            )
        logger.info("Paper equity $%s. Rule %s until %s.", f"{equity:,.2f}", self.rule, self.close)
        first = max(1, int((pd.Timestamp(now) - self.open) / BAR) + 1)
        # Started late: skip a position the rule took earlier, wait for its next signal.
        self.missed = await self.wanted(first - 1) if first > 1 else {}
        self.missed = {s: w for s, w in self.missed.items() if w and not held[s]}
        try:
            for i in range(first, self.n_bars):
                await self.wait_until(self.open + i * BAR + timedelta(seconds=BAR_DELAY))
                try:
                    flat = i == self.n_bars - 1 or await self.breaker.check_and_halt()
                    await self.trade_to(dict.fromkeys(SYMBOLS, 0) if flat else await self.wanted(i))
                except Exception:  # one bad call must not end the day with a position open
                    logger.exception("Bar %d failed; trying again on the next one.", i)
        finally:
            await self.trade_to(dict.fromkeys(SYMBOLS, 0))
            left = [s for s, qty in (await self.held()).items() if qty]
            if left:
                logger.error("STILL HOLDING %s. Close it in the Alpaca paper dashboard.", left)
        end = float((await self.broker.get_account()).equity)
        append(DAYS, DAY_COLUMNS, [self.today, self.rule, equity, end, self.orders])
        logger.info("Day done: %+.2f%%, %d orders.", (end / equity - 1) * 100, self.orders)

    # -- data ------------------------------------------------------------------

    async def load_history(self) -> None:
        from alpaca.trading.requests import GetCalendarRequest

        end = pd.Timestamp(self.today).date()
        start = end - timedelta(days=35)
        calendar = await asyncio.to_thread(
            self.broker.trading_client.get_calendar, GetCalendarRequest(start=start, end=end)
        )
        self.sessions = {str(c.date): c.close.strftime("%H:%M") for c in calendar}
        for symbol in SYMBOLS:
            bars = await self.broker.get_bars(
                symbol,
                timeframe="5Min",
                start=datetime.combine(start, datetime.min.time(), timezone.utc),
                end=self.open.to_pydatetime() - timedelta(hours=8),
                feed="sip",
            )
            self.history[symbol] = bars_frame(bars)

    async def wanted(self, i: int) -> dict[str, int]:
        """The rule's position for bar ``i`` of each symbol, from the ``i`` finished bars."""
        want = {}
        for symbol in SYMBOLS:
            for _ in range(5):
                bars = await self.broker.get_bars(
                    symbol,
                    timeframe="5Min",
                    start=self.open.to_pydatetime(),
                    end=(self.open + i * BAR - timedelta(seconds=1)).to_pydatetime(),
                    feed="iex",
                )
                if len(bars) >= i:
                    break
                await self.sleep(3)
            if not bars:
                continue
            frame = pd.concat([self.history[symbol], bars_frame(bars)])
            days = build_days(frame, self.sessions, in_progress=self.today)
            if not days or str(days[-1].date.date()) != self.today or len(days[-1].close) != i:
                logger.warning("%s: bars incomplete, keeping the position as it is.", symbol)
                continue
            want[symbol] = int(RULES[self.rule](days[-1])[-1])
        return want

    async def held(self) -> dict[str, int]:
        positions = {p.symbol: int(p.qty) for p in await self.broker.get_positions()}
        return {s: positions.get(s, 0) for s in SYMBOLS}

    def traded_today(self) -> set[str]:
        path = LOG_DIR / ORDERS
        if not path.exists():
            return set()
        with path.open(encoding="utf-8", newline="") as f:
            return {r["symbol"] for r in csv.DictReader(f) if r["run_at"].startswith(self.today)}

    async def wait_until(self, when: pd.Timestamp) -> None:
        now = pd.Timestamp((await self.broker.get_clock()).timestamp)
        await self.sleep(max(0.0, (when - now).total_seconds()))

    # -- orders ----------------------------------------------------------------

    async def trade_to(self, want: dict[str, int]) -> None:
        held = await self.held()
        for symbol, side in want.items():
            if symbol in self.missed:
                if side == self.missed[symbol]:
                    continue
                del self.missed[symbol]
            qty = held[symbol]
            if qty and (side == 0 or (side > 0) != (qty > 0)):
                if not await self.order(symbol, "sell" if qty > 0 else "buy", abs(qty), True):
                    continue
                qty = 0
            if side and not qty:
                price = await self.broker.get_last_price(symbol)
                shares = int(self.slot / price) if price else 0
                if shares:
                    await self.order(symbol, "buy" if side > 0 else "sell", shares, False)

    async def order(self, symbol: str, side: str, qty: int, is_exit: bool) -> bool:
        """Send one market order and wait for it; True when it filled completely."""
        ref = await self.broker.get_last_price(symbol)
        outcome = await self.submission.submit(
            OrderIntent(symbol, side, qty, is_exit=is_exit, strategy_name=self.rule)
        )
        filled, price, status = outcome.qty_filled, outcome.fill_price, outcome.status.value
        for _ in range(20):
            if not outcome.ok or filled >= qty:
                break
            await self.sleep(1)
            reply = await self.broker.get_order_by_id(outcome.order_id)
            filled = float(getattr(reply, "filled_qty", 0) or 0)
            price = float(getattr(reply, "filled_avg_price", 0) or 0) or None
            state = getattr(reply, "status", status)
            status = str(getattr(state, "value", state))
        cost = slippage_bps(side, ref, price)
        self.orders += 1
        run_at = f"{self.today}T{datetime.now(timezone.utc):%H:%M:%SZ}"
        row = [run_at, symbol, side, qty, filled, price, status, outcome.reason, ref]
        append(ORDERS, COLUMNS, [*row, "" if cost is None else f"{cost:.2f}"])
        logger.info("%s %d %s at %s (%s) %s", side, qty, symbol, price, status, outcome.reason)
        return filled >= qty


def report() -> str:
    path = LOG_DIR / DAYS
    if not path.exists():
        return "No paper day finished yet."
    days = pd.read_csv(path)
    lines = []
    for rule, d in days.groupby("rule"):
        r = d["equity_end"] / d["equity_start"] - 1
        lines.append(
            f"{rule}: {len(d)} days, {(1 + r).prod() - 1:+.2%} in total, best day {r.max():+.2%}, "
            f"worst day {r.min():+.2%}, {int(d['orders'].sum())} orders"
        )
    costs = pd.read_csv(LOG_DIR / ORDERS)["slippage_bps"].dropna()
    if len(costs):
        lines.append(f"Cost per fill: {costs.mean():.2f} bps on average; the test charged 2.")
    lines.append("Under about 60 days this mostly shows luck, not skill.")
    return "\n".join(lines)


async def trade(rule: str, days: int) -> int:
    from brokers.alpaca_broker import AlpacaBroker

    # Ctrl-C and `kill` both cancel this task, which closes positions on the way
    # out. Only the first signal counts, so a second cannot interrupt the closing.
    loop, task = asyncio.get_running_loop(), asyncio.current_task()

    def stop() -> None:
        for sig in (signal.SIGINT, signal.SIGTERM):
            loop.add_signal_handler(sig, lambda: None)
        task.cancel()

    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, stop)
    broker = AlpacaBroker(paper=True)
    for n in range(days):
        clock = await broker.get_clock()
        if not clock.is_open:
            logger.info("Market closed. Waiting for %s.", clock.next_open)
            while not (clock := await broker.get_clock()).is_open:
                left = (clock.next_open - clock.timestamp).total_seconds()
                await asyncio.sleep(min(max(left, 1), 900))
        await PaperDay(broker, rule).run()
        if n + 1 < days:
            while (await broker.get_clock()).is_open:
                await asyncio.sleep(60)
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--rule", choices=sorted(RULES))
    ap.add_argument("--days", type=int, default=1, help="trading days to run (default 1)")
    ap.add_argument("--report", action="store_true", help="print the results so far and stop")
    args = ap.parse_args(argv)
    if args.report:
        print(report())
        return 0
    if not args.rule:
        ap.error("--rule is required to trade")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        return asyncio.run(trade(args.rule, args.days))
    except (KeyboardInterrupt, asyncio.CancelledError):
        logger.info("Stopped. Open positions were closed first unless a line above says otherwise.")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
