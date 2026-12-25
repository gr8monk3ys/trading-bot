# Day trading rules, dev window (2016-01-04 .. 2019-12-31)

After 2 bps per fill (0.02% each way), no leverage, half in SPY and half in QQQ. Ranked by Sharpe ratio.

| Rule | Return a year | Total | Sharpe | Worst drop | Round trips | Wins | Alpha t | Verdict |
|---|---|---|---|---|---|---|---|---|
| **Hold SPY** | +16.4% | +81.6% | 1.28 | -19.3% | 1 | | | |
| Noise area | -1.8% | -7.0% | -0.28 | -16.1% | 1719 | 30% | -0.34 | FAIL |
| Hold 9:30 to 3:55, no rule | -4.2% | -15.5% | -0.31 | -28.5% | 1980 | 51% | -4.02 | control |
| Opening range | -4.9% | -17.8% | -0.67 | -22.4% | 1950 | 27% | -1.18 | FAIL |
| Last half hour | -10.0% | -34.0% | -3.73 | -34.4% | 1959 | 36% | -7.40 | FAIL |

## Return a year at other costs per fill

| Rule | 0 bps | 1 bps | 2 bps | 5 bps | Breaks even at |
|---|---|---|---|---|---|
| Noise area | +7.1% | +2.6% | -1.8% | -13.9% | 1.6 bps |
| Hold 9:30 to 3:55, no rule | +6.0% | +0.8% | -4.2% | -17.6% | 1.3 bps |
| Opening range | +5.1% | -0.0% | -4.9% | -18.0% | 1.0 bps |
| Last half hour | -0.6% | -5.4% | -10.0% | -22.5% | -0.1 bps |

Rules that made more than holding SPY: none.
Rules tried: 3, each with one fixed setting. Days left out for missing bars: 6.
Data: Alpaca, all US exchanges, 5-minute bars. Commit `dca7512`.
