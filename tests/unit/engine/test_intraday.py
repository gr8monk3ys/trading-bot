"""Day trading rules and their simulator, on hand-made days."""

import numpy as np
import pandas as pd
import pytest

from engine.intraday import (
    BARS_PER_DAY,
    RULES,
    Day,
    build_days,
    last_half_hour,
    noise_area,
    opening_range,
    performance,
    simulate,
    simulate_day,
)


def make_day(closes, *, opens=None, spread=0.0, prev_close=100.0, noise=0.01, n_bars=None):
    c = np.asarray(closes, dtype=float)
    o = np.asarray(opens, dtype=float) if opens is not None else np.r_[c[0], c[:-1]]
    return Day(
        date=pd.Timestamp("2024-01-02"),
        open=o,
        high=np.maximum(o, c) + spread,
        low=np.minimum(o, c) - spread,
        close=c,
        volume=np.ones(len(c)),
        vwap=c.copy(),
        prev_close=prev_close,
        noise=np.full(BARS_PER_DAY, noise),
        n_bars=n_bars or BARS_PER_DAY,
    )


def random_day(seed, n=BARS_PER_DAY):
    rng = np.random.default_rng(seed)
    return make_day(100 * np.cumprod(1 + rng.normal(0, 0.002, n)), spread=0.05, noise=0.002)


# --- rules --------------------------------------------------------------------


@pytest.mark.parametrize("name", sorted(RULES))
@pytest.mark.parametrize("seed", range(8))
def test_rules_never_look_ahead(name, seed):
    """What a rule wants for bar i is the same when bars i and later are unknown."""
    day = random_day(seed)
    full = RULES[name](day)
    assert len(full) == BARS_PER_DAY + 1
    for i in range(BARS_PER_DAY):
        assert RULES[name](day.first(i))[-1] == full[i]


def test_opening_range_follows_first_bar_and_stays_out_after_stop():
    up = make_day([101] + [102] * 77, opens=[100] + [101] * 77, spread=0.0)
    assert list(opening_range(up)[:3]) == [0, 1, 1]
    # Closes below the first bar's low (100) at bar 10: out from bar 11 for good.
    closes = [101.0] * 10 + [99.0] + [103.0] * 67
    stopped = opening_range(make_day(closes, opens=[100] + [101] * 77))
    assert stopped[10] == 1
    assert not stopped[11:].any()


def test_opening_range_shorts_a_down_bar_and_skips_a_flat_one():
    assert opening_range(make_day([99] * 78, opens=[100] + [99] * 77))[1] == -1
    assert not opening_range(make_day([100] * 78, opens=[100] * 78)).any()


def test_noise_area_trades_only_on_half_hours_and_outside_the_band():
    # Band is 100 +/- 1%. Price jumps to 102 in bar 3; the first check is bar 6.
    day = make_day([100] * 3 + [102] * 75, opens=[100] * 4 + [102] * 74)
    want = noise_area(day)
    assert not want[:6].any()
    assert want[6] == 1
    inside = make_day([100.5] * 78, opens=[100] * 78)
    assert not noise_area(inside).any()


def test_noise_area_exits_when_price_falls_back_inside():
    closes = [102.0] * 12 + [100.2] * 66
    day = make_day(closes, opens=[100] + [102] * 77)
    want = noise_area(day)
    assert want[6] == 1 and want[12] == 1
    assert want[18] == 0


def test_last_half_hour_follows_the_first_and_needs_a_full_day():
    up = make_day([101] * 78, prev_close=100)
    want = last_half_hour(up)
    assert not want[:72].any() and want[72] == 1
    assert last_half_hour(make_day([99] * 78, prev_close=100))[72] == -1
    assert not last_half_hour(make_day([101] * 42, prev_close=100, n_bars=42)).any()


# --- simulator ----------------------------------------------------------------


def test_simulate_day_fills_at_the_next_open_and_is_flat_before_the_close():
    # Long from bar 1's open (101) to the last bar's open (110).
    opens = [100, 101] + [105] * 75 + [110]
    day = make_day([101] * 77 + [200], opens=opens)
    trades = simulate_day(day, opening_range, cost_bps=0)
    assert [(t.entry_bar, t.exit_bar, t.side) for t in trades] == [(1, 77, 1)]
    assert trades[0].ret == pytest.approx(110 / 101 - 1)


def test_costs_are_charged_on_both_fills():
    day = make_day([101] * 78, opens=[100] + [101] * 77)
    (trade,) = simulate_day(day, opening_range, cost_bps=5)
    assert trade.ret == pytest.approx(-0.0010)


def test_short_profits_when_price_falls():
    opens = [100, 99] + [95] * 75 + [90]
    (trade,) = simulate_day(make_day([99] * 78, opens=opens, spread=1.5), opening_range, 0)
    assert trade.side == -1
    assert trade.ret == pytest.approx(1 - 90 / 99)


def test_early_close_uses_the_scheduled_last_bar():
    day = make_day([101] * 42, opens=[100] + [101] * 41, n_bars=42)
    (trade,) = simulate_day(day, opening_range, 0)
    assert trade.exit_bar == 41


def test_portfolio_splits_equity_across_symbols():
    day = make_day([101] * 78, opens=[100, 100] + [105] * 75 + [110])
    flat = make_day([100] * 78, opens=[100] * 78)
    daily, trades = simulate({"SPY": [day], "QQQ": [flat]}, opening_range, 0)
    assert len(trades) == 1
    assert daily.iloc[0] == pytest.approx(0.10 / 2)


# --- bars to days -------------------------------------------------------------


def bars_frame(dates, n=BARS_PER_DAY, start="09:30", price=100.0):
    idx = pd.DatetimeIndex(
        [
            t
            for d in dates
            for t in pd.date_range(f"{d} {start}", periods=n, freq="5min", tz="America/New_York")
        ]
    ).tz_convert("UTC")
    x = np.full(len(idx), price)
    return pd.DataFrame(
        {"open": x, "high": x, "low": x, "close": x, "volume": 1.0, "vwap": x}, index=idx
    )


def test_build_days_uses_prior_days_only_for_the_noise_band():
    dates = [str(d.date()) for d in pd.bdate_range("2024-01-02", periods=16)]
    bars = bars_frame(dates)
    # Every close on day d sits (d+1) bps above the open.
    for k, d in enumerate(dates):
        mask = bars.index.tz_convert("America/New_York").strftime("%Y-%m-%d") == d
        bars.loc[mask, "close"] = 100 * (1 + (k + 1) / 1e4)
    days = build_days(bars, dict.fromkeys(dates, "16:00"))
    assert [str(d.date.date()) for d in days] == dates[14:]  # 14 days of warm-up
    assert days[0].noise[0] == pytest.approx(np.mean(range(1, 15)) / 1e4)
    assert days[0].prev_close == pytest.approx(100 * (1 + 14 / 1e4))


def test_build_days_drops_extended_hours_and_early_close_tail():
    dates = [str(d.date()) for d in pd.bdate_range("2024-01-02", periods=16)]
    bars = bars_frame(dates, n=192, start="04:00")
    sessions = dict.fromkeys(dates, "16:00")
    sessions[dates[-1]] = "13:00"
    days = build_days(bars, sessions)
    assert len(days[0].close) == 78 and days[0].n_bars == 78
    assert len(days[-1].close) == 42 and days[-1].n_bars == 42


def test_build_days_reports_a_day_with_missing_bars_instead_of_guessing():
    dates = [str(d.date()) for d in pd.bdate_range("2024-01-02", periods=17)]
    bars = bars_frame(dates)
    bars = bars.drop(bars.index[15 * BARS_PER_DAY + 10])
    skipped = []
    days = build_days(bars, dict.fromkeys(dates, "16:00"), skipped=skipped)
    assert skipped == [dates[15]]
    assert dates[15] not in [str(d.date.date()) for d in days]


def test_build_days_can_keep_a_day_in_progress():
    dates = [str(d.date()) for d in pd.bdate_range("2024-01-02", periods=15)]
    bars = bars_frame(dates).iloc[: 14 * BARS_PER_DAY + 7]
    sessions = dict.fromkeys(dates, "16:00")
    assert build_days(bars, sessions) == []
    (today,) = build_days(bars, sessions, in_progress=dates[-1])
    assert len(today.close) == 7 and today.n_bars == 78


# --- statistics ---------------------------------------------------------------


def test_performance_reports_drawdown_and_sharpe():
    r = pd.Series([0.10, -0.50, 0.10], index=pd.bdate_range("2024-01-02", periods=3))
    p = performance(r)
    assert p["total_return"] == pytest.approx(1.1 * 0.5 * 1.1 - 1)
    assert p["max_drawdown"] == pytest.approx(-0.5)
    assert p["sharpe"] == pytest.approx(r.mean() / r.std() * np.sqrt(252))


def test_performance_counts_a_loss_on_the_first_day_as_drawdown():
    r = pd.Series([-0.2, 0.1], index=pd.bdate_range("2024-01-02", periods=2))
    assert performance(r)["max_drawdown"] == pytest.approx(-0.2)
