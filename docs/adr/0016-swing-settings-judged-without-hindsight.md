# 0016. Sweep the slower strategies once, and judge them without hindsight

Date: 2026-12-24. Status: accepted. Written before this test ran on real prices.

## Context

Seven ideas have failed the gate: three slower candidates and the momentum
baseline at one setting each (ADR 0011 to 0013), and three day trading rules
(ADR 0015). The owner still wants a swing or day trading strategy that beats
holding SPY on the paper account. One question is open: were the published
settings the problem?

`main.py optimize` (ADR 0014) can try thousands of settings, but it ranks them
on the same prices it tried them on. The best of thousands always looks good.

## Decision

1. `scripts/run_walk_forward.py` runs 151 settings of five entries through
   `run_backtest` on 2008-2019, with dividends:
   - swing on SPY, QQQ, IWM and DIA (48), and on the ten mixed funds of
     ADR 0011, since ADR 0013 asked for an edge beyond US index funds (48);
   - momentum on SPY, QQQ, IWM and EFA (24);
   - trend (7) and volatility-managed (24) on their own lists.
   The grids are small on purpose. Neighbouring settings trade almost alike,
   and a small grid needs no Rust toolchain: about five minutes on four cores.
2. **Picked as you go.** Each year from 2011 to 2019 is traded with the setting
   whose alpha over SPY was the most certain (highest t) in the years before it.
   No return counts that helped choose its own setting. Changing settings pays
   for selling the old book and buying the new one.
3. **Pass bar**, fixed now, at 10 bps per fill (ADR 0013's provisional cost),
   on 2011-2019:
   - more than SPY held at the same average exposure, dividends included;
   - the same in both halves;
   - alpha t of at least 2.33, one-sided 1%. With five entries, about 1 in 20
     that any passes by luck. This replaces ADR 0011's 100 round trips, which
     monthly rules cannot reach in nine years.
   The report also shows 2 bps, plain SPY, and the setting that hindsight would
   have picked.
4. The holdout is never loaded. An entry that passes may open it once, with the
   setting picked on all of 2008-2019, through `run_candidate_gate.py`.
5. **If nothing passes, stop.** No more settings, universes or cost levels of
   these strategies. Another candidate needs a new reason for an edge and data
   this repo does not have yet.

## Checked before the run

On made-up prices, at full size:

- Random prices: all five entries FAIL, at both costs.
- Prices with a planted few-day bounce: swing on ten funds PASSES (t = 2.98);
  the strategies that do not trade bounces FAIL.
- 200 random sets of 50 settings: hindsight finds a "winner" (t above 1.645) in
  more than 180, this test passes 6 at most.

## Known limits

- These years were looked at before, at one setting each. The holdout is the
  only unseen data.
- A small edge can be missed: t = 2.33 over nine years needs about 0.8 of
  return per unit of risk on top of the market's own.
- Decisions use the day before's close and fill at the day's close, one day
  later than the published swing rule (ADR 0013).
- The ten funds were chosen in 2026 from funds that still exist. They are broad
  index funds, so the bias is small, but it is not zero.

## Result

Run on 2026-12-25 at commit `4f5f411` (`results/walk_forward_dev.md`). Traded
years 2011-2019, 10 bps per fill:

| Entry | Return a year | Total | SPY at same exposure | Alpha t | Verdict |
|---|---|---|---|---|---|
| Hold SPY | +13.3% | +206.6% | | | |
| Volatility-managed | +9.3% | +122.0% | +177.3% | -1.12 | FAIL |
| Trend | +2.9% | +29.5% | +106.3% | -0.35 | FAIL |
| Swing, 4 index funds | +2.0% | +20.0% | +15.7% | -0.10 | FAIL |
| Momentum | +1.0% | +9.4% | +164.5% | -1.47 | FAIL |
| Swing, 10 mixed funds | +0.4% | +3.3% | +10.5% | -0.82 | FAIL |

All five fail, at 2 bps as well, so cost is not the reason. None had an alpha
above zero at 10 bps. Swing on four funds beat SPY at the same 12% exposure
over the whole window, but only because of its first half (+18.8% against
+8.0%, then +1.0% against +7.1%), the fade ADR 0013 described.

By decision 5, work on these strategies stops and the holdout stays closed.
`scripts/hold_spy_paper.py` puts the paper account into the benchmark instead.
