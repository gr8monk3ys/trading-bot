"""Every strategy parameter, declared once with its default (ADR 0010).

A strategy's ``Params`` dataclass is the single source of its defaults;
``default_parameters()`` returns ``Params.defaults()`` and constructing a
strategy with a key that is not declared here raises. The four risk knobs
default from the settings module, so ``MAX_CORRELATION`` in ``.env`` reaches
the strategies.

``SWEEP`` lists the values ``main.py optimize`` tries for a strategy when no
``--param-ranges`` are given (ADR 0014). They bracket the defaults; they are not
recommendations.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from typing import Any, ClassVar, Dict, Mapping, Sequence

from config import RISK_PARAMS


@dataclass
class BaseParams:
    SWEEP: ClassVar[Dict[str, Sequence]] = {}

    allocation: Any = None
    daily_exits: bool = False
    drawdown_threshold: float = 0.3
    enable_short_selling: bool = False
    es_threshold: float = 0.04
    interval: int = 60
    max_correlation: float = field(default_factory=lambda: float(RISK_PARAMS["MAX_CORRELATION"]))
    max_daily_loss: float = 0.03
    max_position_size: float = 0.05
    max_positions: int = 5
    portfolio_risk_limit: float = field(
        default_factory=lambda: float(RISK_PARAMS["MAX_PORTFOLIO_RISK"])
    )
    position_risk_limit: float = field(
        default_factory=lambda: float(RISK_PARAMS["MAX_POSITION_RISK"])
    )
    position_size: float = 0.1
    price_history_window: int = 30
    sentiment_threshold: float = 0.6
    short_position_size: float = 0.08
    short_stop_loss: float = 0.04
    stop_loss: float = 0.03
    stop_loss_pct: float = 0.02
    symbols: Any = field(default_factory=lambda: [])
    take_profit: float = 0.05
    take_profit_pct: float = 0.05
    use_kelly_criterion: bool = False
    var_confidence: float = field(default_factory=lambda: float(RISK_PARAMS["VAR_CONFIDENCE"]))
    var_threshold: float = 0.03
    volatility_threshold: float = 0.4

    kelly_fraction: float = 0.5
    kelly_lookback: int = 50
    kelly_min_trades: int = 100
    min_position_size: float = 0.01

    @classmethod
    def names(cls) -> set:
        return {f.name for f in fields(cls)}

    @classmethod
    def defaults(cls) -> Dict[str, Any]:
        return asdict(cls())

    @classmethod
    def check(cls, mapping: Mapping[str, Any]) -> Dict[str, Any]:
        """Reject keys this strategy does not declare; return defaults overlaid with mapping."""
        unknown = sorted(set(mapping) - cls.names())
        if unknown:
            raise ValueError(f"{cls.__name__}: unknown parameter(s) {unknown}")
        merged = cls.defaults()
        merged.update(mapping)
        return merged


@dataclass
class MomentumParams(BaseParams):
    SWEEP = {  # 2,880 settings
        "fast_ma_period": range(5, 20, 5),
        "medium_ma_period": range(20, 50, 10),
        "slow_ma_period": range(50, 250, 50),
        "adx_threshold": range(15, 35, 5),
        "rsi_period": (7, 14, 21, 28),
        "volume_factor": (0.8, 1.0, 1.2, 1.5, 2.0),
    }

    adx_period: int = 14
    adx_threshold: int = 25
    atr_multiplier: float = 2.0
    atr_period: int = 14
    bb_buy_threshold: float = 0.3
    bb_period: int = 20
    bb_sell_threshold: float = 0.7
    bb_std: float = 2.0
    crypto_long_only_buy_score_threshold: float = 1.0
    crypto_long_only_dip_buy_enabled: bool = True
    crypto_long_only_dip_min_macd_hist_delta: float = 0.02
    crypto_long_only_dip_min_rebound_pct: float = 0.001
    crypto_long_only_dip_rsi_max: float = 35.0
    crypto_long_only_relaxed_entry: bool = True
    fast_ma_period: int = 10
    macd_fast_period: int = 12
    macd_signal_period: int = 9
    macd_slow_period: int = 26
    max_portfolio_risk: float = 0.02
    max_position_risk: float = 0.01
    medium_ma_period: int = 20
    mtf_require_alignment: bool = True
    mtf_timeframes: Any = field(default_factory=lambda: ["5Min", "15Min", "1Hour"])
    position_size: float = 0.05
    position_size_pct: float = 0.1
    rsi_mode: str = "standard"
    rsi_overbought: int = 70
    rsi_oversold: int = 30
    rsi_period: int = 14
    sizing_basis: str = "equity"
    slow_ma_period: int = 50
    trailing_activation_pct: float = 0.02
    trailing_stop_pct: float = 0.02
    use_bollinger_filter: bool = False
    use_multi_timeframe: bool = False
    use_trailing_stop: bool = True
    volume_factor: float = 1.5
    volume_ma_period: int = 20


@dataclass
class MomentumBacktestParams(MomentumParams):
    """Daily-data overrides; every one explicit so nothing is inherited by accident."""

    adx_threshold: int = 20
    enable_short_selling: bool = True
    mtf_require_alignment: bool = False
    rsi_mode: str = "standard"
    rsi_overbought: int = 70
    rsi_oversold: int = 30
    rsi_period: int = 14
    use_bollinger_filter: bool = True
    use_kelly_criterion: bool = False
    use_multi_timeframe: bool = False
    volume_factor: float = 1.2


@dataclass
class MeanReversionParams(BaseParams):
    SWEEP = {  # 240 settings; run_backtest only, so a smaller grid
        "bb_period": (10, 15, 20, 30),
        "bb_std": (1.5, 2.0, 2.5),
        "rsi_period": (2, 7, 14, 21),
        "std_threshold": (1.0, 1.5, 2.0, 2.5, 3.0),
    }

    bb_period: int = 20
    bb_std: float = 2.0
    enable_short_selling: bool = True
    max_hold_days: int = 5
    max_portfolio_risk: float = 0.02
    max_position_risk: float = 0.01
    mean_lookback: int = 20
    mtf_require_alignment: bool = False
    mtf_timeframes: Any = field(default_factory=lambda: ["5Min", "15Min", "1Hour"])
    position_size_pct: float = 0.1
    profit_target_std: float = 0.5
    rsi_overbought: int = 70
    rsi_oversold: int = 30
    rsi_period: int = 14
    short_stop_loss: float = 0.03
    sizing_basis: str = "equity"
    sma_period: int = 50
    std_threshold: float = 1.5
    stop_loss: float = 0.02
    take_profit: float = 0.04
    trailing_stop: float = 0.015
    use_multi_timeframe: bool = True


@dataclass
class AdaptiveParams(BaseParams):
    bear_strategy: str = "momentum_short"
    bull_strategy: str = "momentum"
    max_portfolio_risk: float = 0.02
    mean_reversion_take_profit: float = 0.04
    min_regime_confidence: float = 0.55
    regime_check_interval_minutes: int = 30
    sideways_strategy: str = "mean_reversion"
    use_kelly_criterion: bool = True
    use_multi_timeframe: bool = True
    use_trailing_stop: bool = True


@dataclass
class SimpleMAParams(BaseParams):
    SWEEP = {  # 90 settings; run_backtest only
        "fast_period": range(5, 30, 5),
        "slow_period": range(30, 210, 10),
    }

    fast_period: int = 10
    slow_period: int = 30


TREND_UNIVERSE = ["SPY", "QQQ", "IWM", "EFA", "EEM", "TLT", "IEF", "GLD", "DBC", "VNQ"]


@dataclass
class TrendParams(BaseParams):
    """Time-series trend following (docs/adr/0011-trend-candidate-and-locked-holdout.md).

    Every value was fixed from the published literature before any backtest
    ran: 12-month lookback, monthly rebalance, long-only, equal slots. Do not
    tune these against the holdout; a change means a new candidate and a new
    holdout (see scripts/run_candidate_gate.py).
    """

    SWEEP = {"lookback_days": range(21, 505)}  # 484 settings: one month to two years

    lookback_days: int = 252  # ~12 months of sessions
    target_gross: float = 1.0  # all slots filled = 100% of equity, never margin
    symbols: Any = field(default_factory=lambda: list(TREND_UNIVERSE))


VOL_MANAGED_UNIVERSE = ["SPY", "QQQ", "IWM", "EFA", "EEM"]


@dataclass
class VolManagedParams(BaseParams):
    """Volatility-managed equity (ADR 0012). Fixed before any backtest, like TrendParams.

    ``target_vol`` only sets the average exposure; the pass bar compares
    against SPY at that same exposure, so it is not a lever for passing.
    """

    SWEEP = {  # 2,600 settings
        "vol_lookback_days": range(6, 132, 5),
        "target_vol": (0.08, 0.10, 0.12, 0.15, 0.18, 0.20, 0.25, 0.30, 0.35, 0.40),
        "rebalance_band": (0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50),
    }

    vol_lookback_days: int = 21  # last month's realised volatility (Moreira and Muir 2017)
    target_vol: float = 0.15  # annualised; weight = min(1, target_vol / realised vol)
    rebalance_band: float = 0.25  # trade only when the target moves >25% of a full slot
    target_gross: float = 1.0
    symbols: Any = field(default_factory=lambda: list(VOL_MANAGED_UNIVERSE))


SWING_RSI_UNIVERSE = ["SPY", "QQQ", "IWM", "DIA"]


@dataclass
class SwingRSIParams(BaseParams):
    """Swing mean reversion (ADR 0013). Connors and Alvarez (2008) values, never tuned.

    Buy when the close is above its ``trend_sma_days`` average and the
    ``rsi_period``-day RSI is below ``entry_rsi``; sell when the close is above
    its ``exit_sma_days`` average. Each position is ``target_gross / len(symbols)``
    of equity.
    """

    SWEEP = {  # 3,300 settings
        "rsi_period": range(2, 7),
        "entry_rsi": range(5, 35, 5),
        "trend_sma_days": range(50, 325, 25),
        "exit_sma_days": range(3, 13),
    }

    rsi_period: int = 2
    entry_rsi: float = 10.0
    trend_sma_days: int = 200
    exit_sma_days: int = 5
    target_gross: float = 1.0
    symbols: Any = field(default_factory=lambda: list(SWING_RSI_UNIVERSE))
