# Paper-only bot, and a fair test of day trading

## Goal

The owner wants to test swing and day trading fast and run the best one on
the Alpaca paper account. Four slower ideas already failed the gate
(ADR 0011 to 0013). No day trading idea has been tested.

## Steps

1. Broker fixes, each with a failing test first:
   - `AlpacaBroker` refuses anything but paper; `main.py live --real` goes.
   - 5 and 15 minute bars crash (`TimeFrame(5, "Min")` takes an enum).
   - `get_position` calls a client method that does not exist and hides it.
   - Daily bars are not split-adjusted, so a split looks like a crash.
2. `engine/intraday.py`: three published day trading rules as pure
   functions of the day's completed 5-minute bars, and one simulator. The
   backtest and the paper runner call the same functions.
3. `scripts/run_daytrade_gate.py`: Alpaca bars since 2016, dev window
   first. The holdout opens only for a rule that passes dev.
4. `scripts/run_daytrade_paper.py`: one paper session, flat before the close.
5. ADR 0015 fixes the rules, costs and pass bar before the first run.

## Not in scope

No tuning, no leverage, no single stocks (today's winners would be picked
with hindsight), no change to the daily engine or its baseline. PR #171
rewrites `main.py optimize`; this branch stays out of that code.

## Limits

Market data hosts and Alpaca are blocked on the build machine, and it holds
no keys, so the owner runs step 3 on his own computer.
