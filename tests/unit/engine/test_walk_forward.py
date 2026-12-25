"""The walk-forward judge: no peeking, finds a real edge, rarely fooled by luck (ADR 0016)."""

import numpy as np
import pandas as pd
import pytest

from engine.walk_forward import Runs, WalkForward, alpha, judge, stats, walk_forward

DATES = pd.bdate_range("2008-01-01", "2019-12-31")
YEARS = range(2011, 2020)
MIN_T = 2.33


def _spy(rng):
    return pd.Series(rng.normal(0.0005, 0.01, len(DATES)), index=DATES)


def _runs(returns, exposure=0.5):
    frame = pd.DataFrame(returns, index=DATES)
    return Runs(
        settings=[{"n": i} for i in frame.columns],
        returns=frame,
        exposure=pd.DataFrame(exposure, index=DATES, columns=frame.columns),
        round_trips=pd.DataFrame(1, index=DATES, columns=frame.columns),
    )


def test_a_years_pick_uses_earlier_years_only():
    rng = np.random.default_rng(1)
    spy, returns = _spy(rng), rng.normal(0, 0.01, (len(DATES), 20))
    before = walk_forward(_runs(returns), spy, YEARS)
    later = np.asarray(DATES.year >= 2015)
    changed = returns.copy()
    changed[later] = rng.normal(0.001, 0.01, (later.sum(), 20))
    after = walk_forward(_runs(changed), spy, YEARS)
    assert [before.picks[y] for y in range(2011, 2016)] == [
        after.picks[y] for y in range(2011, 2016)
    ]
    assert before.picks != after.picks
    pd.testing.assert_series_equal(before.daily[:"2014-12-31"], after.daily[:"2014-12-31"])


def test_each_year_earns_what_its_pick_earned():
    rng = np.random.default_rng(2)
    runs = _runs(rng.normal(0, 0.01, (len(DATES), 5)))
    result = walk_forward(runs, _spy(rng), YEARS)
    for year, pick in result.picks.items():
        now = DATES.year == year
        np.testing.assert_array_equal(
            result.daily[result.daily.index.year == year], runs.returns.loc[now, pick]
        )
    assert result.daily.index[0].year == 2011 and result.daily.index[-1].year == 2019


def test_changing_settings_pays_to_sell_the_old_book_and_buy_the_new():
    returns = np.zeros((len(DATES), 2))
    wiggle = np.resize([0.001, -0.001], len(DATES))
    returns[:, 0] = wiggle + np.where(DATES.year < 2011, 0.001, -0.003)
    returns[:, 1] = wiggle * 1.5
    rng = np.random.default_rng(3)
    free = walk_forward(_runs(returns), _spy(rng), YEARS)
    paid = walk_forward(_runs(returns), _spy(np.random.default_rng(3)), YEARS, cost_bps=10)
    switches = sum(free.picks[y] != free.picks[y - 1] for y in range(2012, 2020))
    assert switches == 1
    # Half invested before and after: 10 bps on 100% of equity.
    assert (free.daily - paid.daily).sum() == pytest.approx(0.0010 * switches)


def test_a_missing_spy_day_raises():
    rng = np.random.default_rng(4)
    runs = _runs(rng.normal(0, 0.01, (len(DATES), 2)))
    with pytest.raises(KeyError):
        walk_forward(runs, _spy(rng).drop(DATES[500]), YEARS)


def test_a_setting_that_never_trades_scores_zero():
    rng = np.random.default_rng(5)
    market = rng.normal(0, 0.01, 500)
    _, t = alpha(np.column_stack([np.zeros(500), market * 0.5]), market)
    assert t[0] == 0 and abs(t[1]) < 5


def test_a_real_edge_passes():
    rng = np.random.default_rng(6)
    spy = _spy(rng)
    returns = 0.5 * spy.to_numpy()[:, None] + rng.normal(0, 0.005, (len(DATES), 30))
    returns[:, 7] += 0.0006  # about 15% a year on top of its market share
    result = walk_forward(_runs(returns), spy, YEARS)
    verdict = judge(result, spy, min_t=MIN_T)
    assert set(result.picks.values()) == {7}
    assert verdict["verdict"] == "PASS"


def test_luck_rarely_passes_although_hindsight_always_finds_a_winner():
    passes, hindsight = 0, 0
    for seed in range(200):
        rng = np.random.default_rng(seed)
        spy = _spy(rng)
        returns = 0.5 * spy.to_numpy()[:, None] + rng.normal(0, 0.005, (len(DATES), 50))
        passes += (
            judge(walk_forward(_runs(returns), spy, YEARS), spy, min_t=MIN_T)["verdict"] == "PASS"
        )
        hindsight += alpha(returns, spy.to_numpy())[1].max() > 1.645
    assert hindsight > 180
    assert passes <= 6  # 1% expected


def test_beating_spy_in_one_half_only_fails():
    rng = np.random.default_rng(8)
    spy = _spy(rng)
    daily = pd.Series(rng.normal(0, 0.001, len(DATES)), index=DATES)
    daily.iloc[: len(DATES) // 2] += 0.004
    daily.iloc[len(DATES) // 2 :] -= 0.0005
    result = WalkForward(daily, pd.Series(0.5, index=DATES), 500, {})
    verdict = judge(result, spy, min_t=MIN_T)
    assert verdict["checks"]["beats_spy_same_exposure"]
    assert not verdict["checks"]["beats_in_both_halves"]
    assert verdict["verdict"] == "FAIL"


def test_stats_counts_a_loss_on_the_first_day_as_a_drop():
    s = stats(pd.Series([-0.10, 0.05], index=DATES[:2]))
    assert s["max_drawdown"] == pytest.approx(-0.10)
