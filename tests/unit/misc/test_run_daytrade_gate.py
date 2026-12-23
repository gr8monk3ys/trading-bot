"""The day trading test end to end on made-up bars: verdicts, holdout rule, files."""

import json

import numpy as np
import pandas as pd
import pytest

import scripts.run_daytrade_gate as gate


@pytest.fixture
def market(tmp_path, monkeypatch):
    """Two symbols, 2018-11 to 2020-02, with a planted or absent last-half-hour edge."""

    def build(edge: bool):
        dates = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2018-11-01", "2020-02-28")]
        rng = np.random.default_rng(7)
        idx = pd.DatetimeIndex(
            np.concatenate(
                [
                    pd.date_range(f"{d} 09:30", periods=78, freq="5min", tz="America/New_York")
                    .tz_convert("UTC")
                    .tz_localize(None)
                    for d in dates
                ]
            )
        ).tz_localize("UTC")
        for symbol in gate.SYMBOLS:
            r = rng.normal(0, 0.0007, (len(dates), 78))
            if edge:
                r[:, 72:] += 0.0005 * np.sign(r[:, :6].sum(axis=1))[:, None]
            close = 300 * np.exp(np.cumsum(r.ravel()))
            open_ = np.r_[300, close[:-1]]
            pd.DataFrame(
                {
                    "open": open_,
                    "high": np.maximum(open_, close),
                    "low": np.minimum(open_, close),
                    "close": close,
                    "volume": 1000.0,
                    "vwap": (open_ + close) / 2,
                },
                index=idx,
            ).to_csv(tmp_path / f"daytrade_{symbol}.csv.gz")
        spy = pd.DataFrame(
            {"close": close[77::78]},
            index=pd.DatetimeIndex([f"{d} 05:00" for d in dates], tz="UTC"),
        )
        spy.to_csv(tmp_path / "daytrade_spy_daily.csv.gz")
        (tmp_path / "daytrade_calendar.json").write_text(json.dumps(dict.fromkeys(dates, "16:00")))
        monkeypatch.setattr(gate, "CACHE", tmp_path)
        monkeypatch.setattr(gate, "RESULTS", tmp_path)
        monkeypatch.setattr(gate, "LOCK", tmp_path / "holdout_lock.json")
        return tmp_path

    return build


def test_holdout_stays_closed_when_nothing_passes(market, capsys):
    out = market(edge=False)
    assert gate.main([]) == 0
    assert (out / "daytrade_dev.md").exists() and (out / "daytrade_dev.png").exists()
    assert not (out / "holdout_lock.json").exists()
    assert not (out / "daytrade_holdout.md").exists()
    assert "Rules that made more than holding SPY" in capsys.readouterr().out


def test_a_pass_opens_the_holdout_once_and_records_it(market, capsys):
    out = market(edge=True)
    gate.main([])
    rules = json.loads((out / "daytrade_dev.json").read_text())["rules"]
    assert rules["last_half_hour"]["verdict"] == "PASS"
    assert rules["last_half_hour"]["round_trips"] > 400
    lock = json.loads((out / "holdout_lock.json").read_text())
    assert "last_half_hour" in lock["openings"][0]["candidate"]
    assert (out / "daytrade_holdout.md").exists()

    gate.main([])
    assert "--reopen" in capsys.readouterr().out
    assert len(json.loads((out / "holdout_lock.json").read_text())["openings"]) == 1


def test_dev_and_holdout_do_not_overlap():
    assert gate.DEV[1] < gate.HOLDOUT[0]
