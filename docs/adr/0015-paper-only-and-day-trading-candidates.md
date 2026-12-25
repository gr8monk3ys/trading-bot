# 0015. Paper accounts only, and three day trading candidates

Date: 2026-12-22. Status: accepted. Written before any of these rules ran on real prices.
(0014 is taken by the open PR #171.)

## Context

Four slower ideas failed the gate (ADR 0011 to 0013). The owner asked for
fast results from swing and day trading, with the best one on the Alpaca
paper account. No day trading rule had been tested, and the daily engine
advances one bar a day, so it cannot test one.

Two things changed at Alpaca. The pattern day trader rule is gone: no
$25,000 minimum and no count of day trades, and the account fields that
carried them left the API on 2026-07-06. This bot never read them. The free
data plan serves 5-minute bars from all US exchanges since 2016, once they
are 15 minutes old.

## Decision

1. **Paper only.** `AlpacaBroker` raises unless `paper` is true, and
   `main.py live --real` is gone. No environment variable turns it back on.
2. **Three rules, fixed now, never tuned.** SPY and QQQ, half the equity
   each, long and short, no leverage, flat by 15:55 New York time:
   - `opening_range`: follow the first 5-minute bar; leave if a bar closes
     beyond its far end (Zarattini and Aziz 2023). We drop their
     10-times-risk target, and check the stop on bar closes.
   - `noise_area`: on each half hour, follow a move larger than usual for
     that time of day; leave when it falls back inside the band or through
     the day's average traded price (Zarattini, Aziz and Barbon 2024, who
     report a 1.33 Sharpe for 2007 to early 2024). We skip their leverage
     of up to 4 times, and do not enter on the wrong side of the average
     price, where their own stop would close the trade at once.
   - `last_half_hour`: hold the last half hour in the direction of the
     first (Gao, Han, Li and Zhou 2018, sample 1993 to 2013).
   A control with no rule holds from the open until 15:55.
3. **ETFs, not stocks.** A list of today's big names is picked with
   hindsight.
4. **Fills** happen at the open of the bar after the decision. Backtest and
   paper runner call the same function on finished bars only.
5. **Cost: 2 bps per fill.** ADR 0011's 50 bps was set for monthly trading
   and would be about 250% a year here. SPY and QQQ usually trade a cent
   apart, well under 1 bp, so 2 bps leaves room for delay. The report also
   shows 0, 1 and 5 bps and the cost at which each rule breaks even.
6. **Windows.** Dev is 2016 to 2019, holdout is the shared 2020-01-01 to
   2026-10-30 of ADR 0011. The dev years sit inside the samples of the
   first two papers, so dev flatters those rules. The holdout includes the
   years after they were published, which is the real test.
7. **Pass bar.** A better Sharpe than holding SPY over the same days, in the
   window and in both halves, with at least 100 round trips. Sharpe and not
   return, because these rules hold cash overnight; the plain return is
   printed next to SPY's all the same.
8. The holdout opens only for rules that pass dev. For these rules this
   replaces ADR 0013's demand for measured fills first, since Alpaca's paper
   fills do not model delay and could not settle it.
9. A paper run checks execution. It is not evidence of an edge (ADR 0011).

## Multiple testing

These are ideas five, six and seven for this repo. With seven tries, one
pass by luck is not unlikely, so a dev pass earns a look at the holdout and
nothing more.

## Known limits

- Dividends are not added back to the previous close, so four mornings a
  year look like a gap of about 0.3% down.
- Alpaca's history starts in 2016, so 2008 is not covered.
- Live bars come from IEX alone on the free plan, a small share of volume,
  so the average traded price differs slightly from the test.
- One public replication of `opening_range` on index CFDs found that its
  edge is about equal to its costs.

## Result

Run on 2026-12-24 at commit `dca7512` (`results/daytrade_dev.md`). Dev window,
2 bps per fill:

| Rule | Return a year | Sharpe | At no cost | Breaks even at | Verdict |
|---|---|---|---|---|---|
| Hold SPY | +16.4% | 1.28 | | | |
| Noise area | -1.8% | -0.28 | +7.1% | 1.6 bps | FAIL |
| Opening range | -4.9% | -0.67 | +5.1% | 1.0 bps | FAIL |
| Last half hour | -10.0% | -3.73 | -0.6% | -0.1 bps | FAIL |

All three fail, so the holdout stays closed. The 2 bps is probably more than
SPY and QQQ really cost, but no cost would change the verdict: with free
trading the best rule makes less than half of what holding SPY made. The
control explains part of it: owning the same funds only from 9:30 to 3:55 made
+6.0% a year before costs, so most of those years' gains came overnight, when a
day trader is out.

Two days in the window were left out for missing bars (the report's count of
six covers the whole download, to 2026). No paper run is planned for these rules.
