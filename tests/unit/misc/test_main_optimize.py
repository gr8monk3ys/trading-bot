"""``main.py optimize`` runs a real grid on the asked-for symbols (ADR 0014).

Before 2026-12 it built an empty grid from the defaults, traded no symbols for
momentum when given ranges, refetched bars for every setting, and defaulted to
the last 90 days, inside the locked holdout.
"""

import json

import pytest

import main
from tests.unit.engine.test_backtest_core import _bars

FETCHED = []
STARTS = set()


class FakeYahoo:
    name = "fake"

    async def get_bars(self, symbol, start, end):
        FETCHED.append(symbol)
        STARTS.add(start)
        return _bars()["AAA"] if symbol != "GONE" else []


@pytest.fixture(autouse=True)
def offline(monkeypatch, tmp_path):
    FETCHED.clear()
    STARTS.clear()
    monkeypatch.setattr(main, "YFinanceBars", FakeYahoo)
    # StrategyManager finds strategies relative to the working directory.
    (tmp_path / "strategies").symlink_to(main.os.path.abspath("strategies"))
    monkeypatch.chdir(tmp_path)


async def _optimize(*argv):
    await main.optimize_parameters(main._build_parser().parse_args(["optimize", *argv]))


async def test_ranks_every_setting_on_the_requested_symbols(capsys, tmp_path):
    ranges = {
        "fast_ma_period": {"min": 5, "max": 10, "step": 5},
        "volume_factor": {"min": 0.5, "max": 0.7, "step": 0.1},
    }
    await _optimize(
        "--strategy=MomentumStrategyBacktest",
        "--symbols=x, Y",
        f"--param-ranges={json.dumps(ranges)}",
    )
    assert sorted(FETCHED) == ["X", "Y"]  # once each, not once per setting
    written = json.loads((tmp_path / "MomentumStrategyBacktest_optimized_params.json").read_text())
    assert written["settings_tested"] == 6
    assert written["symbols"] == ["X", "Y"]
    assert written["performance"]["num_trades"] > 0
    assert set(written["optimized_params"]) == set(ranges)
    printed = capsys.readouterr().out
    assert "6 settings tested" in printed
    assert "part of it is luck" in printed


async def test_without_ranges_uses_the_strategys_own_grid_and_universe(monkeypatch):
    seen = {}

    def record(strategy_class, settings, bars, **run):
        seen.update(settings=len(settings), symbols=list(bars.outcomes), **run)
        return []

    monkeypatch.setattr(main, "sweep", record)
    with pytest.raises(SystemExit, match="nothing to rank"):
        await _optimize("--strategy=SwingRSI")
    assert seen["settings"] == 3300
    assert seen["symbols"] == ["SPY", "QQQ", "IWM", "DIA"]
    assert (seen["start"].year, seen["end"].year) == (2008, 2019)
    assert STARTS == {"2005-12-02"}  # two years earlier, so long lookbacks start on time


@pytest.mark.parametrize("dates", [("2024-01-01", "2024-06-30"), ("2015-01-01", "2020-01-01")])
async def test_refuses_the_locked_holdout(dates):
    with pytest.raises(SystemExit, match="locked holdout"):
        await _optimize("--strategy=SwingRSI", f"--start-date={dates[0]}", f"--end-date={dates[1]}")
    assert not FETCHED


@pytest.mark.parametrize(
    "ranges, complaint",
    [
        ("{", "not valid JSON"),
        ("{}", "at least one"),
        ("[]", "JSON object"),
        ('{"entry_rsi": {"min": "5", "max": 10, "step": 1}}', "needs"),
        ('{"entry_rsj": {"min": 1, "max": 2, "step": 1}}', "entry_rsj"),
        ('{"entry_rsi": {"min": 5, "max": 10}}', "needs"),
        ('{"entry_rsi": {"min": 10, "max": 5, "step": 1}}', "empty range"),
    ],
)
async def test_bad_ranges_stop_before_any_download(ranges, complaint):
    with pytest.raises(SystemExit, match=complaint):
        await _optimize("--strategy=SwingRSI", f"--param-ranges={ranges}")
    assert not FETCHED


async def test_a_missing_symbol_fails_the_run():
    with pytest.raises(SystemExit) as stopped:
        await _optimize("--strategy=SwingRSI", "--symbols=SPY,GONE")
    assert stopped.value.code == 2
