"""The fast backtest loop, for sweeps over many settings of one strategy (ADR 0014).

``run_backtest`` stays the reference. This hands the same bars to a small Rust
library (``rust/``) that repeats its daily loop, and returns the same trades
and equity for the strategies and settings ``supports`` accepts. Build it with
``make core``; without it, ``engine/sweep.py`` uses ``run_backtest`` instead.
"""

from __future__ import annotations

import ctypes
import math
import re
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Type

import numpy as np
import pandas as pd
import talib

from brokers.backtest import EXECUTION_PROFILE_PRESETS
from brokers.order_builder import OrderBuilder
from engine.historical_bars import BarsResult
from strategies.momentum_strategy import MomentumStrategy
from strategies.momentum_strategy_backtest import MomentumStrategyBacktest
from strategies.swing_rsi_strategy import SwingRSIStrategy
from strategies.trend_following_strategy import TrendFollowingStrategy
from strategies.vol_managed_strategy import VolManagedStrategy

_NAME = {"darwin": "libbacktest_core.dylib", "win32": "backtest_core.dll"}.get(
    sys.platform, "libbacktest_core.so"
)
RUST = Path(__file__).resolve().parent.parent / "rust"
LIBRARY = RUST / "target" / "release" / _NAME

# Strategy -> its number in rust/src/lib.rs and the parameters passed, in order.
_NATIVE = {
    SwingRSIStrategy: (
        0,
        ("rsi_period", "entry_rsi", "trend_sma_days", "exit_sma_days", "target_gross"),
    ),
    TrendFollowingStrategy: (1, ("lookback_days", "target_gross")),
    VolManagedStrategy: (2, ("vol_lookback_days", "target_vol", "rebalance_band", "target_gross")),
}
_MOMENTUM = (MomentumStrategy, MomentumStrategyBacktest)
_SIGNALS = 3

_FILL = np.dtype(
    [("session", "u4"), ("symbol", "u4"), ("quantity", "f8"), ("price", "f8")], align=True
)


class _RawMarket(ctypes.Structure):
    _fields_ = [
        ("symbols", ctypes.c_size_t),
        ("sessions", ctypes.c_size_t),
        ("offsets", ctypes.c_void_p),
        ("closes", ctypes.c_void_p),
        ("volumes", ctypes.c_void_p),
        ("seen", ctypes.c_void_p),
        ("marks", ctypes.c_void_p),
        ("months", ctypes.c_void_p),
    ]


class _Costs(ctypes.Structure):
    _fields_ = [
        ("fixed_bps", ctypes.c_double),
        ("slippage_multiplier", ctypes.c_double),
        ("partial_fill_multiplier", ctypes.c_double),
        ("reject_probability", ctypes.c_double),
        ("min_latency_ms", ctypes.c_uint32),
        ("max_latency_ms", ctypes.c_uint32),
        ("max_quantity", ctypes.c_double),
        ("rng", ctypes.c_uint64 * 4),
    ]


@lru_cache(maxsize=1)
def _run():
    function = ctypes.CDLL(str(LIBRARY)).backtest_run
    function.restype = ctypes.c_ssize_t
    function.argtypes = [
        ctypes.POINTER(_RawMarket),
        ctypes.POINTER(_Costs),
        ctypes.c_double,
        ctypes.c_uint32,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
    ]
    return function


def available() -> bool:
    """Built, and not older than its source."""
    source = [RUST / "Cargo.toml", *(RUST / "src").glob("*.rs")]
    return LIBRARY.exists() and LIBRARY.stat().st_mtime >= max(f.stat().st_mtime for f in source)


def supports(strategy_class: Type, params: Mapping[str, Any], symbols: List[str]) -> bool:
    """Whether the core reproduces ``run_backtest`` for this strategy and setting."""
    # Crypto pairs take other paths through the order builder and momentum's signal.
    if any(MomentumStrategy._is_crypto_symbol(s) for s in symbols):
        return False
    if not all(re.fullmatch(r"[A-Z0-9.\-]{1,10}", s) for s in symbols):
        return False
    lengths = [value for name, value in params.items() if name.endswith(("_period", "_days"))]
    if not all(_number(value) and value == int(value) and value >= 1 for value in lengths):
        return False
    if strategy_class in _NATIVE:
        return all(
            _number(params[name]) and params[name] >= 0 for name in _NATIVE[strategy_class][1]
        )
    return (
        strategy_class in _MOMENTUM
        and not params["daily_exits"]
        and not params["use_multi_timeframe"]
    )


def _number(value: Any) -> bool:
    return isinstance(value, (int, float)) and math.isfinite(value)


class Market:
    """Bars for one set of symbols, laid out once and shared by every setting.

    Raises ``ValueError`` for bars the core does not reproduce ``run_backtest`` on.
    """

    def __init__(self, bars: BarsResult, symbols: List[str]):
        self.symbols = list(symbols)
        self.sessions = bars.sessions()
        frames = bars.frames()
        self._frames = [frames[s] for s in self.symbols]
        for symbol, frame in zip(self.symbols, self._frames, strict=True):
            dates = frame.index.normalize()
            if not (dates.is_monotonic_increasing and dates.is_unique):
                raise ValueError(f"{symbol} does not have one bar per day, in order")
            if not (frame["close"] > 0).all() or frame["volume"].isna().any():
                raise ValueError(f"{symbol} has a missing volume or a price that is not positive")
        days = pd.DatetimeIndex(self.sessions)
        self._closes = np.concatenate([f["close"].to_numpy() for f in self._frames])
        self._volumes = np.concatenate([f["volume"].to_numpy() for f in self._frames])
        self._offsets = np.cumsum([0] + [len(f) for f in self._frames], dtype=np.uintp)
        self._months = np.asarray(days.year * 12 + days.month, dtype=np.int32)

        shape = (len(self.symbols), len(days))
        self._seen = np.empty(shape, dtype=np.uint32)
        self._marks = np.full(shape, np.nan)
        for row, frame in enumerate(self._frames):
            when = days
            if frame.index.tz is None and days.tz is not None:
                when = days.tz_localize(None)
            elif frame.index.tz is not None and days.tz is None:
                when = days.tz_localize("UTC")
            self._seen[row] = frame.index.searchsorted(when, side="left")
            latest = frame.index.searchsorted(when, side="right")
            priced = latest > 0
            self._marks[row, priced] = frame["close"].to_numpy()[latest[priced] - 1]

        self._raw = _RawMarket(
            len(self.symbols),
            len(days),
            *(
                a.ctypes.data
                for a in (
                    self._offsets,
                    self._closes,
                    self._volumes,
                    self._seen,
                    self._marks,
                    self._months,
                )
            ),
        )
        self._indicators: Dict[tuple, List[np.ndarray]] = {}

    def simulate(
        self,
        strategy_class: Type,
        params: Mapping[str, Any],
        *,
        initial_capital: float = 100_000,
        execution_profile: str = "realistic",
        fixed_cost_bps: Optional[float] = None,
        random_seed: int = 42,
    ) -> Dict[str, Any]:
        """One backtest. ``params`` is the strategy's full parameter mapping.

        Returns ``equity_curve`` and raw ``trades`` as ``run_backtest`` builds them.
        """
        signals = None
        if strategy_class in _NATIVE:
            number, names = _NATIVE[strategy_class]
            values = np.array([params[n] for n in names], dtype=float)
        else:
            number = _SIGNALS
            signals = self._momentum_signals(params)
            values = np.array([params["position_size_pct"], params["sizing_basis"] == "cash"])
        values = values.astype(float)

        profile = EXECUTION_PROFILE_PRESETS[execution_profile]
        state = np.random.default_rng(random_seed).bit_generator.state["state"]
        words = [w for v in (state["state"], state["inc"]) for w in (v >> 64, v & (2**64 - 1))]
        costs = _Costs(
            float("nan") if fixed_cost_bps is None else fixed_cost_bps,
            profile.slippage_multiplier,
            profile.partial_fill_multiplier,
            profile.reject_probability,
            profile.min_latency_ms,
            profile.max_latency_ms,
            OrderBuilder.MAX_QUANTITY,
            (ctypes.c_uint64 * 4)(*words),
        )
        equity = np.empty(len(self.sessions))
        # At most a sell and a buy per symbol and session, plus the final liquidation.
        fills = np.empty(len(self.symbols) * (2 * len(self.sessions) + 1), dtype=_FILL)
        count = _run()(
            self._raw,
            costs,
            float(initial_capital),
            number,
            values.ctypes.data,
            len(values),
            None if signals is None else signals.ctypes.data,
            equity.ctypes.data,
            fills.ctypes.data,
            len(fills),
        )
        if count < 0:
            raise RuntimeError(f"backtest core failed for {strategy_class.__name__} {params}")
        return {
            "equity_curve": [initial_capital, *equity.tolist()],
            "trades": [
                {
                    "symbol": self.symbols[symbol],
                    "side": "buy" if quantity > 0 else "sell",
                    "quantity": abs(quantity),
                    "price": price,
                    "timestamp": self.sessions[session],
                }
                for session, symbol, quantity, price in fills[:count].tolist()
            ],
        }

    # -- momentum ---------------------------------------------------------------

    def _indicator(self, name: str, *args) -> List[np.ndarray]:
        """One TA-Lib output per symbol, kept so each period is computed once a sweep.

        TA-Lib only looks backwards, so the value at a bar is the one the strategy
        gets when it recomputes from the bars up to there.
        """
        key = (name, *args)
        if key not in self._indicators:
            compute = _INDICATORS[name]
            self._indicators[key] = [compute(f, *args) for f in self._frames]
        return self._indicators[key]

    def _momentum_signals(self, p: Mapping[str, Any]) -> np.ndarray:
        """``MomentumStrategy._generate_signal`` for every symbol and session at once."""
        period, high, low = p["rsi_period"], p["rsi_overbought"], p["rsi_oversold"]
        if p["rsi_mode"] == "aggressive":
            period, high, low = 2, 90, 10
        macd_periods = (p["macd_fast_period"], p["macd_slow_period"], p["macd_signal_period"])
        signals = np.zeros(self._seen.shape, dtype=np.int8)
        for row, frame in enumerate(self._frames):
            close, volume = frame["close"].to_numpy(), frame["volume"].to_numpy()
            rsi = self._indicator("rsi", period)[row]
            macd, macd_signal, macd_hist = self._indicator("macd", *macd_periods)[row]
            adx = self._indicator("adx", p["adx_period"])[row]
            fast = self._indicator("sma", p["fast_ma_period"])[row]
            medium = self._indicator("sma", p["medium_ma_period"])[row]
            slow = self._indicator("sma", p["slow_ma_period"])[row]
            volume_ma = self._indicator("volume_ma", p["volume_ma_period"])[row]

            # NaN (indicator not ready) compares false, so it never scores.
            score = np.where(rsi < low, 1.0, -1.0 * (rsi > high))
            score += 1.0 * ((macd > macd_signal) & (macd_hist > 0))
            score -= 1.0 * ((macd < macd_signal) & (macd_hist < 0))
            score += 1.0 * ((fast > medium) & (medium > slow))
            score -= 1.0 * ((fast < medium) & (medium < slow))
            ready = ~np.isnan([rsi, macd, macd_signal, macd_hist, fast, medium, slow]).any(axis=0)

            if p["use_bollinger_filter"]:
                upper, lower = self._indicator("bbands", p["bb_period"], p["bb_std"])[row]
                width = upper - lower
                ready &= ~np.isnan(width)
                with np.errstate(divide="ignore", invalid="ignore"):
                    position = (close - lower) / width
                usable = (width > 0.001) & (lower != 0) & (upper != 0)
                nudge = 0.5 * (usable & (position < p["bb_buy_threshold"]))
                nudge -= 0.5 * (usable & (position > p["bb_sell_threshold"]))
                score += np.where(score != 0, nudge, 0.0)

            confirmed = (volume_ma <= 0) | (volume > volume_ma * p["volume_factor"])
            tradeable = ready & (adx > p["adx_threshold"]) & confirmed
            bar_signal = np.zeros(len(close) + 1, dtype=np.int8)  # [0]: no bar seen yet
            bar_signal[1:][tradeable & (score >= 2)] = 1
            if p["enable_short_selling"]:
                bar_signal[1:][tradeable & (score <= -2)] = -1
            signals[row] = bar_signal[self._seen[row]]
        return signals


def _bbands(frame: pd.DataFrame, period: int, deviations: float):
    upper, _, lower = talib.BBANDS(
        frame["close"].to_numpy(), timeperiod=period, nbdevup=deviations, nbdevdn=deviations
    )
    return upper, lower


_INDICATORS = {
    "rsi": lambda f, n: talib.RSI(f["close"].to_numpy(), timeperiod=n),
    "macd": lambda f, fast, slow, signal: talib.MACD(
        f["close"].to_numpy(), fastperiod=fast, slowperiod=slow, signalperiod=signal
    ),
    "adx": lambda f, n: talib.ADX(
        f["high"].to_numpy(), f["low"].to_numpy(), f["close"].to_numpy(), timeperiod=n
    ),
    "sma": lambda f, n: talib.SMA(f["close"].to_numpy(), timeperiod=n),
    "volume_ma": lambda f, n: talib.SMA(f["volume"].to_numpy(), timeperiod=n),
    "bbands": _bbands,
}
