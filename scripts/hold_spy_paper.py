"""Hold SPY on the Alpaca PAPER account: the benchmark no strategy here has beaten.

Usage:
    uv run python -m scripts.hold_spy_paper --check   # show the account, order nothing
    uv run python -m scripts.hold_spy_paper           # buy SPY with the account's cash

Buys whole shares with cash, never margin, and leaves other holdings alone.
Running it again does nothing once SPY is held or an order is waiting. When the
market is closed the order waits at Alpaca for the next open. It always builds
``AlpacaBroker(paper=True)``, which refuses a live account; the keys come from
``.env``.
"""

from __future__ import annotations

import argparse
import asyncio
import logging

from engine.order_submission import OrderIntent, OrderSubmission

SYMBOL = "SPY"
SPEND = 0.98  # the rest covers a rise in price before a waiting order fills
HELD = 0.95  # of equity: a rerun should not chase the last few dollars


async def run(broker, *, check: bool = False) -> str:
    """Buy SPY unless it is already held; returns what to tell the person."""
    account = await broker.get_account()
    equity, cash = float(account.equity), float(account.cash)
    positions = {p.symbol: p for p in await broker.get_positions()}
    lines = [f"Paper account: ${equity:,.2f}, of which ${cash:,.2f} is cash."]
    own = positions.pop(SYMBOL, None)
    if own:
        lines.append(
            f"Holds {own.qty:g} {SYMBOL}, worth ${own.market_value:,.2f} "
            f"(gain or loss so far: ${own.unrealized_pl:+,.2f})."
        )
    if positions:
        lines.append(f"Also holds {', '.join(sorted(positions))}, left as they are.")

    waiting = await broker.get_orders()
    if waiting:
        names = ", ".join(sorted({o.symbol for o in waiting}))
        return "\n".join([*lines, f"Nothing sent: an order is already waiting ({names})."])
    if own and own.market_value >= HELD * equity:
        return "\n".join([*lines, f"Nothing to do: the account already holds {SYMBOL}."])

    price = await broker.get_last_price(SYMBOL)
    if not price:
        raise SystemExit("\n".join([*lines, f"No price for {SYMBOL}, so nothing was ordered."]))
    # Cash from a short sale is owed back, so never spend more than the account is worth.
    shares = int(min(cash, equity) * SPEND / price)
    if shares < 1:
        raise SystemExit("\n".join([*lines, f"Not enough cash for one share at ${price:,.2f}."]))
    clock = await broker.get_clock()
    if check:
        lines.append(f"Would buy {shares} {SYMBOL} at about ${price:,.2f}. Nothing was ordered.")
        return "\n".join(lines)

    outcome = await OrderSubmission(broker).submit(
        OrderIntent(SYMBOL, "buy", shares, strategy_name="hold_spy")
    )
    if not outcome.ok:
        raise SystemExit("\n".join([*lines, f"The order did not go through: {outcome.reason}"]))
    if outcome.qty_filled >= shares:
        lines.append(f"Bought {shares} {SYMBOL} at ${outcome.fill_price:,.2f}.")
    elif clock.is_open:
        lines.append(f"Sent an order for {shares} {SYMBOL}. Run this with --check to see it fill.")
    else:
        lines.append(
            f"Sent an order for {shares} {SYMBOL}. The market is closed, so it waits for the "
            f"open on {clock.next_open:%A, %B %d}."
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="show the account and order nothing")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")

    from brokers.alpaca_broker import AlpacaBroker

    print(asyncio.run(run(AlpacaBroker(paper=True), check=args.check)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
