#!/usr/bin/env python3
"""
Alpaca Trading Bot - Main Entry Point

Single canonical CLI with three subcommands:
- live:     start live (paper-by-default) trading
- backtest: run historical backtest
- optimize: grid-search strategy parameters

This is an experimental paper-trading sandbox. Real-money use is strongly
discouraged. See CLAUDE.md and README.md for the honest status.
"""

import argparse
import asyncio
import json
import logging
import math
import os
import sys
import time
from datetime import datetime, timedelta
from typing import Any

import pandas as pd

# Add project root to path to allow imports from project modules
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from brokers.alpaca_broker import AlpacaBroker
from config import SYMBOLS, WINDOWS
from engine import backtest_core
from engine.historical_bars import DataUnavailableError, YFinanceBars, load_bars
from engine.performance_metrics import verdict
from engine.strategy_manager import StrategyManager
from engine.sweep import grid, sweep
from utils.audit_log import AuditEventType, AuditLog
from utils.circuit_breaker import CircuitBreaker

logger = logging.getLogger(__name__)

_LOGGING_CONFIGURED = False


# Risk profile presets (migrated from live_trader.py).
RISK_PROFILE_DEFAULTS: dict[str, dict[str, float]] = {
    "custom": {},
    "conservative": {"max_daily_loss": 0.025},
    "balanced": {"max_daily_loss": 0.03},
    "aggressive": {"max_daily_loss": 0.04},
}


# Convenience aliases that map shorthand --strategy values to the class
# NAME attributes auto-discovered by StrategyManager.
STRATEGY_ALIASES: dict[str, str] = {
    "momentum": "MomentumStrategy",
    "mean_reversion": "MeanReversionStrategy",
    "adaptive": "AdaptiveStrategy",
}


def configure_logging() -> None:
    """Configure application logging exactly once per process."""
    global _LOGGING_CONFIGURED
    if _LOGGING_CONFIGURED:
        return

    root_logger = logging.getLogger()
    if root_logger.handlers:
        _LOGGING_CONFIGURED = True
        return

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(f"trading_bot_{datetime.now().strftime('%Y%m%d')}.log"),
        ],
    )
    _LOGGING_CONFIGURED = True


def _resolve_strategy_name(requested: str, available: list[str]) -> str | None:
    """Map CLI strategy name (alias or class NAME) to a discovered name."""
    if requested in available:
        return requested
    alias_target = STRATEGY_ALIASES.get(requested.lower())
    if alias_target and alias_target in available:
        return alias_target
    return None


async def scan_for_opportunities(
    top_n: int = 15,
    use_sector_rotation: bool = True,
    broker: AlpacaBroker | None = None,
) -> list[str]:
    """
    Scan the market for the best trading opportunities.

    Uses the sector rotation pipeline (when enabled) to pick liquid stocks
    weighted by economic phase, truncated to top_n. Falls back to a small
    default basket when no opportunities are found.

    Migrated from run_adaptive.py. (A former min_score parameter and the
    "criteria" banner it printed were removed 2026-08: neither it nor the
    printed price/volume filters were ever applied to the selection.)
    """
    print("\n" + "=" * 60)
    print("OPPORTUNITY SCANNER")
    print("=" * 60)
    print("Scanning market for best trading opportunities...")
    if use_sector_rotation:
        print("Sector Rotation: ENABLED (weighting by economic phase)")
    print("=" * 60 + "\n")

    symbols: list[str] = []

    if use_sector_rotation:
        try:
            from utils.sector_rotation import SectorRotator

            if broker is None:
                broker = AlpacaBroker(paper=True)
            rotator = SectorRotator(broker)
            report = await rotator.get_sector_report()

            print(
                f"Economic Phase: {report['phase'].upper()} "
                f"({report['phase_confidence']:.0%} confidence)"
            )
            print(f"Overweight Sectors: {', '.join(report['overweight_sectors'])}")
            sector_stocks = report["recommended_stocks"]
            print(f"Sector picks: {', '.join(sector_stocks[:10])}...")
            symbols = sector_stocks
        except Exception as exc:
            logger.warning(f"Sector rotation failed: {exc}. Using default basket.")

    if not symbols:
        print("No opportunities found matching criteria. Using defaults.")
        symbols = ["AAPL", "MSFT", "GOOGL", "AMZN", "NVDA"]
    else:
        symbols = symbols[:top_n]
        print(f"\nSelected {len(symbols)} opportunities:")
        print(", ".join(symbols))

    return symbols


async def check_market_regime(broker: AlpacaBroker) -> dict[str, Any]:
    """
    Check and display current market regime.

    Migrated from run_adaptive.py.
    """
    from utils.market_regime import MarketRegimeDetector

    print("\n" + "=" * 60)
    print("MARKET REGIME ANALYSIS")
    print("=" * 60)

    detector = MarketRegimeDetector(broker)
    regime = await detector.detect_regime()

    print(f"\nCurrent Regime: {regime['type'].upper()}")
    print(f"Confidence: {regime['confidence']:.0%}")
    print(f"\nTrend Direction: {regime['trend_direction']}")
    print(f"Trend Strength (ADX): {regime['trend_strength']:.1f}")
    print(f"  - Trending: {'Yes' if regime['is_trending'] else 'No'}")
    print(f"  - Ranging: {'Yes' if regime['is_ranging'] else 'No'}")
    print(f"\nVolatility: {regime['volatility_regime']} ({regime['volatility_pct']:.1f}%)")
    print(f"\nRecommended Strategy: {regime['recommended_strategy']}")
    print(f"Position Multiplier: {regime['position_multiplier']:.1f}x")

    if regime.get("sma_50") and regime.get("sma_200"):
        print(f"\nSMA50: ${regime['sma_50']:.2f}")
        print(f"SMA200: ${regime['sma_200']:.2f}")
        spread = (regime["sma_50"] / regime["sma_200"] - 1) * 100
        print(f"Spread: {spread:+.1f}%")

    print("\n" + "=" * 60)
    return regime


def _plot_equity_curves(results: dict[str, Any], path: str = "backtest_equity_curves.png") -> None:
    """Plot each strategy's equity curve to a PNG. Works for one or many."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.figure(figsize=(12, 6))
    for name, result in results.items():
        curve = result.get("equity_curve") or result.get("portfolio_value")
        if curve is None:
            continue
        plt.plot(curve, label=name)
    plt.title("Equity Curves")
    plt.xlabel("Date")
    plt.ylabel("Portfolio Value")
    plt.legend()
    plt.grid(True)
    plt.savefig(path)
    plt.close()


def _apply_risk_profile(args: argparse.Namespace) -> dict[str, Any]:
    """Resolve the risk profile to the settings that are actually wired.

    Only max_daily_loss reaches anything (the circuit breaker). The old
    presets also carried position_size/stop_loss/take_profit values that
    were computed and then dropped — those knobs were removed 2026-08
    rather than silently accepted.
    """
    profile_name = getattr(args, "risk_profile", "custom") or "custom"
    profile = RISK_PROFILE_DEFAULTS.get(profile_name, {}).copy()

    max_daily_loss = getattr(args, "max_daily_loss", None)
    if max_daily_loss is not None:
        profile["max_daily_loss"] = float(max_daily_loss)

    return profile


async def run_backtest(args) -> None:
    """Run backtest mode for one or more strategies."""
    strategy_manager = None
    try:
        logger.info(f"Starting backtest from {args.start_date} to {args.end_date}")

        broker = AlpacaBroker(paper=True)
        strategy_manager = StrategyManager(broker=broker)

        available_strategies = strategy_manager.get_available_strategy_names()
        logger.info(f"Available strategies: {available_strategies}")

        if args.strategy == "all":
            strategies_to_test = available_strategies
        else:
            resolved = _resolve_strategy_name(args.strategy, available_strategies)
            if resolved is None:
                logger.error(f"Strategy '{args.strategy}' not found")
                return
            strategies_to_test = [resolved]

        start_date = datetime.strptime(args.start_date, "%Y-%m-%d").date()
        end_date = datetime.strptime(args.end_date, "%Y-%m-%d").date()
        symbols = args.symbols.split(",") if args.symbols else SYMBOLS

        results: dict = {}
        metrics: dict = {}

        for strategy_name in strategies_to_test:
            try:
                logger.info(f"Backtesting strategy: {strategy_name}")
                strategy_class = strategy_manager.available_strategies[strategy_name]

                result = await strategy_manager.backtest_engine.run_backtest(
                    strategy_class=strategy_class,
                    symbols=symbols,
                    start_date=start_date,
                    end_date=end_date,
                    initial_capital=args.capital,
                    execution_profile=args.execution_profile,
                )

                strategy_metrics = strategy_manager.perf_metrics.calculate_metrics(result)
                results[strategy_name] = result
                metrics[strategy_name] = strategy_metrics

                print(f"\n--- {strategy_name} Performance Summary ---")
                print(f"Total Return:      {strategy_metrics['total_return']:.2%}")
                print(f"Annualized Return: {strategy_metrics['annualized_return']:.2%}")
                print(f"Sharpe Ratio:      {strategy_metrics['sharpe_ratio']:.2f}")
                print(f"Max Drawdown:      {strategy_metrics['max_drawdown']:.2%}")
                print(f"Win Rate:          {strategy_metrics['win_rate']:.2%}")
                print(f"Average Win:       {strategy_metrics['avg_win']:.2%}")
                print(f"Average Loss:      {strategy_metrics['avg_loss']:.2%}")
                print(f"Profit Factor:     {strategy_metrics['profit_factor']:.2f}")
                print(f"Number of Trades:  {strategy_metrics['num_trades']}")

            except Exception as e:
                logger.error(f"Error backtesting {strategy_name}: {e}", exc_info=True)

        if len(metrics) > 1:
            print("\n--- Strategy Comparison ---")
            comparison = pd.DataFrame(
                {
                    k: {
                        "Total Return": v["total_return"],
                        "Annualized Return": v["annualized_return"],
                        "Sharpe Ratio": v["sharpe_ratio"],
                        "Max Drawdown": v["max_drawdown"],
                        "Win Rate": v["win_rate"],
                        "Profit Factor": v["profit_factor"],
                        "Number of Trades": v["num_trades"],
                    }
                    for k, v in metrics.items()
                }
            ).T

            pd.set_option("display.float_format", "{:.2%}".format)
            for col in ["Sharpe Ratio", "Profit Factor", "Number of Trades"]:
                comparison[col] = pd.to_numeric(comparison[col])
                pd.set_option("display.float_format", "{:.2f}".format)
            print(comparison)

        if args.plot and results:
            try:
                _plot_equity_curves(results)
                logger.info("Wrote backtest_equity_curves.png")
            except Exception as e:
                logger.error(f"Error generating plots: {e}")

        logger.info("Backtest completed")

    except DataUnavailableError as e:
        logger.error(f"Backtest aborted, data unavailable: {e}")
        raise SystemExit(2) from e
    except Exception as e:
        logger.error(f"Error in backtest mode: {e}", exc_info=True)
    finally:
        if strategy_manager is not None:
            strategy_manager.close()


async def run_live(args) -> None:
    """Run live (or paper) trading mode."""
    strategy_manager = None
    audit_log: AuditLog | None = None
    broker: AlpacaBroker | None = None
    try:
        paper = not args.real

        if not paper:
            print("=" * 60)
            print("WARNING: LIVE TRADING WITH REAL MONEY")
            print("=" * 60)
            print("\nYou are about to start trading with REAL MONEY.")
            print("This will execute actual trades on your Alpaca account.")
            print("This bot has no proven edge and is not recommended for live capital.")
            confirmation = input("\nType 'CONFIRM LIVE TRADING' to proceed: ")
            if confirmation != "CONFIRM LIVE TRADING":
                print("\nLive trading cancelled.")
                return
            logger.warning("LIVE TRADING MODE ACTIVATED - REAL MONEY AT RISK")
        else:
            logger.info("Paper trading mode - no real money at risk")

        broker = AlpacaBroker(paper=paper)

        # --regime-only and --scan-only short-circuit before doing any heavy
        # setup. They are useful for inspecting the runtime without trading.
        if getattr(args, "regime_only", False):
            await check_market_regime(broker)
            return

        # Resolve symbols: explicit --symbols wins, else auto-scan.
        if args.symbols:
            symbols_to_use = [s.strip().upper() for s in args.symbols.split(",")]
            logger.info(f"Using explicit symbols: {symbols_to_use}")
        else:
            symbols_to_use = await scan_for_opportunities(
                top_n=args.top_n,
                use_sector_rotation=not args.no_sector_rotation,
                broker=broker,
            )

        if getattr(args, "scan_only", False):
            print("\n" + "=" * 60)
            print("SCAN COMPLETE - Use these symbols for trading:")
            print("=" * 60)
            print(f"python main.py live --symbols {','.join(symbols_to_use)}")
            return

        # Apply risk-profile presets / overrides.
        risk_overrides = _apply_risk_profile(args)
        max_daily_loss = float(risk_overrides.get("max_daily_loss", 0.03))

        # Audit log for trade-event traceability.
        audit_log = AuditLog(log_dir="./audit_logs", auto_verify=True)
        audit_log.log(
            AuditEventType.SYSTEM_START,
            {
                "component": "main.py",
                "mode": "live",
                "strategy": args.strategy,
                "risk_profile": getattr(args, "risk_profile", "custom"),
                "paper": paper,
            },
        )
        if hasattr(broker, "set_audit_log"):
            broker.set_audit_log(audit_log)

        await broker.start_websocket(symbols_to_use)
        logger.info("Websocket started")

        circuit_breaker = CircuitBreaker(
            max_daily_loss=max_daily_loss,
            auto_close_positions=True,
        )
        await circuit_breaker.initialize(broker)
        logger.info("Circuit breaker armed (%.2f%% daily loss limit)", max_daily_loss * 100)

        market_status = await broker.get_market_status()
        logger.info(f"Market status: {market_status}")
        if not market_status.get("is_open", False) and not args.force:
            logger.warning("Market is closed. Use --force to run anyway.")
            print("Market is closed. Use --force to run anyway.")
            return

        strategy_manager = StrategyManager(
            broker=broker,
            max_strategies=args.max_strategies,
            max_allocation=args.max_allocation,
            circuit_breaker=circuit_breaker,
            audit_log=audit_log,
        )

        available_strategies = strategy_manager.get_available_strategy_names()
        logger.info(f"Available strategies: {available_strategies}")

        if args.strategy == "auto":
            await strategy_manager.evaluate_all_strategies()
            strategies_to_run = await strategy_manager.select_top_strategies(
                n=args.max_strategies, min_score=args.min_score
            )
        elif args.strategy == "all":
            strategies_to_run = available_strategies
        else:
            resolved = _resolve_strategy_name(args.strategy, available_strategies)
            if resolved is None:
                logger.error(f"Strategy '{args.strategy}' not found")
                return
            strategies_to_run = [resolved]

        logger.info(f"Selected strategies: {strategies_to_run}")

        if args.auto_allocate:
            allocations = await strategy_manager.optimize_allocations(strategies_to_run)
        else:
            equal_alloc = args.max_allocation / max(1, len(strategies_to_run))
            allocations = dict.fromkeys(strategies_to_run, equal_alloc)
        logger.info(f"Allocations: {allocations}")

        started = []
        for strategy_name in strategies_to_run:
            allocation = allocations.get(strategy_name, 0.1)
            success = await strategy_manager.start_strategy(
                strategy_name=strategy_name, allocation=allocation, symbols=symbols_to_use
            )
            if success:
                started.append(strategy_name)

        if not started:
            logger.error("Failed to start any strategies")
            return

        logger.info(f"Started {len(started)} strategies: {started}")

        try:
            logger.info("Trading bot running. Press Ctrl+C to stop.")
            check_counter = 0
            last_rebalance_hour = datetime.now().hour

            while True:
                await asyncio.sleep(1)
                check_counter += 1
                if check_counter >= 60:
                    check_counter = 0
                    if await circuit_breaker.check_and_halt():
                        logger.critical("CIRCUIT BREAKER TRIGGERED - daily loss limit hit")
                        await strategy_manager.stop_all_strategies(liquidate=True)
                        break

                current_hour = datetime.now().hour
                if (
                    len(started) > 1
                    and current_hour % 4 == 0
                    and current_hour != last_rebalance_hour
                ):
                    last_rebalance_hour = current_hour
                    try:
                        logger.info("Running portfolio rebalancing")
                        await strategy_manager.rebalance_strategies()
                    except Exception as e:
                        logger.error(f"Rebalance error: {e}")

        except KeyboardInterrupt:
            logger.info("Received interrupt, shutting down...")
        finally:
            await strategy_manager.stop_all_strategies(liquidate=args.liquidate_on_exit)
            try:
                await broker.stop_websocket()
            except Exception as e:
                logger.warning(f"Error stopping websocket: {e}")

    except Exception as e:
        logger.error(f"Error in live mode: {e}", exc_info=True)
    finally:
        if strategy_manager is not None:
            strategy_manager.close()
        if audit_log is not None:
            try:
                audit_log.log(
                    AuditEventType.SYSTEM_STOP,
                    {"component": "main.py", "mode": "live"},
                )
                audit_log.close()
            except Exception as exc:
                logger.warning(f"Error closing audit log: {exc}")


def _range_values(name: str, spec: dict[str, float]) -> list:
    """The values a ``{"min", "max", "step"}`` range stands for, both ends included."""
    try:
        low, high, step = spec["min"], spec["max"], spec["step"]
        valid = all(math.isfinite(value) for value in (low, high, step))
    except (KeyError, TypeError):
        valid = False
    if not valid:
        raise SystemExit(f'--param-ranges: {name} needs numbers for "min", "max" and "step"')
    if step <= 0 or low > high:
        raise SystemExit(f"--param-ranges: {name} is an empty range")
    count = int((high - low) / step + 1e-9) + 1
    return [round(low + i * step, 10) for i in range(count)]


# Calendar days of bars loaded before the window, so the longest built-in lookback
# (504 sessions) is ready on day one and every setting is scored on the same years.
_OPTIMIZE_WARMUP_DAYS = 760

# --optimize-for -> (metric, best is highest)
_OBJECTIVES = {
    "sharpe": ("sharpe_ratio", True),
    "return": ("total_return", True),
    "drawdown": ("max_drawdown", False),
}


async def optimize_parameters(args) -> None:
    """Backtest a grid of settings for one strategy and report the best (ADR 0014)."""
    start, end = (datetime.strptime(d, "%Y-%m-%d") for d in (args.start_date, args.end_date))
    locked_from, locked_to = (datetime.strptime(d, "%Y-%m-%d") for d in WINDOWS["holdout"])
    if end >= locked_from and start <= locked_to:
        raise SystemExit(
            f"{start:%Y-%m-%d} to {end:%Y-%m-%d} overlaps the locked holdout "
            f"({locked_from:%Y-%m-%d} to {locked_to:%Y-%m-%d}). Settings picked on it leave nothing to "
            "check them against (ADR 0011). End before it, for example --end-date "
            f"{WINDOWS['dev'][1]}."
        )

    if args.cost_bps is not None and not 0 <= args.cost_bps < 10_000:
        raise SystemExit("--cost-bps must be between 0 and 10000")

    source = YFinanceBars()
    strategy_manager = StrategyManager(broker=source)
    try:
        available = strategy_manager.get_available_strategy_names()
        resolved = _resolve_strategy_name(args.strategy, available)
        if resolved is None:
            raise SystemExit(f"Strategy '{args.strategy}' not found. Available: {available}")
        strategy_class = strategy_manager.available_strategies[resolved]
    finally:
        strategy_manager.close()

    ranges = strategy_class.Params.SWEEP
    if args.param_ranges:
        try:
            given = json.loads(args.param_ranges)
        except json.JSONDecodeError as e:
            raise SystemExit(f"--param-ranges is not valid JSON: {e}") from e
        if not isinstance(given, dict) or not given:
            raise SystemExit("--param-ranges must be a JSON object naming at least one parameter")
        ranges = {name: _range_values(name, spec) for name, spec in given.items()}
    try:
        strategy_class.Params.check(ranges)
    except ValueError as e:
        raise SystemExit(f"--param-ranges: {e}") from e
    if not ranges:
        raise SystemExit(f"{resolved} has no built-in ranges; pass --param-ranges")
    settings = grid(ranges)

    symbols = strategy_class.Params.defaults()["symbols"] or SYMBOLS
    if args.symbols:
        symbols = [s.strip().upper() for s in args.symbols.split(",") if s.strip()]
    load_from = start - timedelta(days=_OPTIMIZE_WARMUP_DAYS)
    bars = await load_bars(source, symbols, f"{load_from:%Y-%m-%d}", f"{end:%Y-%m-%d}")
    if not bars.ok:
        logger.error(f"Optimize aborted: {DataUnavailableError(bars)}")
        raise SystemExit(2)

    print(f"Testing {len(settings):,} settings of {resolved} on {', '.join(symbols)}...")
    if not backtest_core.available():
        print(
            "The Rust core is not built or is out of date, so this can take hours. `make core` builds it."
        )
    started = time.perf_counter()
    outcomes = sweep(
        strategy_class,
        settings,
        bars,
        start=start,
        end=end,
        initial_capital=args.capital,
        execution_profile=args.execution_profile,
        fixed_cost_bps=args.cost_bps,
    )
    elapsed = time.perf_counter() - started

    failed = [o for o in outcomes if o.error]
    traded = [o for o in outcomes if o.metrics.get("num_trades")]
    metric, highest = _OBJECTIVES[args.optimize_for]
    ranked = sorted(traded, key=lambda o: o.metrics[metric], reverse=highest)

    print("\n--- Parameter Optimization Results ---")
    print(
        f"{len(settings):,} settings tested in {elapsed:.1f}s, "
        f"{args.start_date} to {args.end_date}: {len(traded):,} traded, "
        f"{len(outcomes) - len(traded) - len(failed):,} never traded, {len(failed):,} failed"
    )
    if failed:
        print(f"First failure: {failed[0].setting}: {failed[0].error}")
    if not ranked:
        raise SystemExit("No setting made a trade, so there is nothing to rank.")

    print(f"\nBest by {args.optimize_for}:")
    print(f"  {'Sharpe':>6} {'Return':>9} {'Drawdown':>9} {'Trades':>6}  Setting")
    for o in ranked[:5]:
        m = o.metrics
        chosen = ", ".join(f"{name}={value}" for name, value in o.setting.items())
        print(
            f"  {m['sharpe_ratio']:>6.2f} {m['total_return']:>9.2%} "
            f"{m['max_drawdown']:>9.2%} {m['num_trades']:>6}  {chosen}"
        )
    best = ranked[0]
    judged = verdict(best.metrics, best.metrics["num_trades"])
    print(f"\nVerdict on the first: {'; '.join((judged.status, *judged.reasons))}")
    print(
        f"It is the best of {len(traded):,} tries on the same prices, so part of it is luck.\n"
        "Nothing here checks it on prices it was not chosen on."
    )

    output_file = f"{resolved}_optimized_params.json"
    with open(output_file, "w") as f:
        json.dump(
            {
                "optimized_params": best.setting,
                "performance": best.metrics,
                "optimized_for": args.optimize_for,
                "settings_tested": len(settings),
                "symbols": symbols,
                "start_date": args.start_date,
                "end_date": args.end_date,
                "cost_bps": args.cost_bps,
            },
            f,
            indent=4,
            default=str,
        )
    print(f"\nWrote {output_file}")


def _build_parser() -> argparse.ArgumentParser:
    """Build the subcommand-style argument parser."""
    parser = argparse.ArgumentParser(
        description="Alpaca Trading Bot (paper-by-default; --real for real money).",
    )
    subparsers = parser.add_subparsers(dest="mode", required=True, help="Operation mode")

    # --- live ---
    p_live = subparsers.add_parser("live", help="Start live (or paper) trading")
    p_live.add_argument(
        "--strategy",
        default="MomentumStrategy",
        help=(
            "Strategy: class NAME, alias (momentum, mean_reversion, adaptive), "
            'or "all"/"auto". Default: MomentumStrategy — the only live '
            "strategy with a measured baseline (it underperforms SPY; see "
            "results/etf_baseline_2020-2024_exposure_sweep.md). "
            '"adaptive" routes by market regime, but its sideways arm '
            "(MeanReversionStrategy) has never been backtested. "
            '"auto" scores strategies on a 30-day backtest and rarely clears '
            "--min-score on a window that short, so expect it to start nothing."
        ),
    )
    p_live.add_argument(
        "--symbols",
        default=None,
        help="Comma-separated symbols. Omit to auto-scan via sector rotation.",
    )
    p_live.add_argument("--real", action="store_true", help="Use real trading (NOT recommended)")
    p_live.add_argument("--force", action="store_true", help="Run even if market is closed")
    p_live.add_argument("--max-strategies", type=int, default=3)
    p_live.add_argument("--max-allocation", type=float, default=0.9)
    p_live.add_argument("--min-score", type=float, default=0.5)
    p_live.add_argument("--auto-allocate", action="store_true")
    p_live.add_argument("--liquidate-on-exit", action="store_true")

    # Auto-scan controls (migrated from run_adaptive.py).
    p_live.add_argument(
        "--top-n",
        type=int,
        default=15,
        help="Number of opportunities to keep from the auto-scan (default 15)",
    )
    p_live.add_argument(
        "--no-sector-rotation",
        action="store_true",
        help="Disable sector rotation in the auto-scan",
    )
    p_live.add_argument(
        "--scan-only",
        action="store_true",
        help="Print what the auto-scanner would select, then exit",
    )
    p_live.add_argument(
        "--regime-only",
        action="store_true",
        help="Print the current market regime, then exit",
    )

    # Risk profile (migrated from live_trader.py).
    p_live.add_argument(
        "--risk-profile",
        choices=["custom", "conservative", "balanced", "aggressive"],
        default="custom",
        help=(
            "Risk preset. Sets the circuit breaker's daily-loss cap "
            "(conservative 2.5%%, balanced 3%%, aggressive 4%%) — nothing else; "
            "position sizing and stops come from each strategy's parameters."
        ),
    )
    p_live.add_argument("--max-daily-loss", type=float, default=None)

    # --- backtest ---
    p_bt = subparsers.add_parser("backtest", help="Run a historical backtest")
    p_bt.add_argument(
        "--strategy",
        default="MomentumStrategyBacktest",
        help=(
            'Strategy: class NAME, alias (momentum/mean_reversion/adaptive), or "all". '
            "Default: MomentumStrategyBacktest (the daily-bar variant; the live "
            "MomentumStrategy places no orders under the backtest engine)."
        ),
    )
    p_bt.add_argument("--symbols", default=None, help="Comma-separated symbols")
    p_bt.add_argument(
        "--start-date",
        default=(datetime.now() - timedelta(days=90)).strftime("%Y-%m-%d"),
        help="Start date (YYYY-MM-DD)",
    )
    p_bt.add_argument(
        "--end-date",
        default=datetime.now().strftime("%Y-%m-%d"),
        help="End date (YYYY-MM-DD)",
    )
    p_bt.add_argument("--capital", type=float, default=100000)
    p_bt.add_argument("--plot", action="store_true")
    p_bt.add_argument(
        "--execution-profile",
        choices=["idealistic", "realistic", "stressed"],
        default="realistic",
    )

    # --- optimize ---
    p_opt = subparsers.add_parser("optimize", help="Grid-search strategy parameters")
    p_opt.add_argument(
        "--strategy",
        required=True,
        help="Strategy to optimize (class NAME or alias)",
    )
    p_opt.add_argument("--symbols", default=None, help="Comma-separated symbols")
    p_opt.add_argument(
        "--start-date", default=WINDOWS["dev"][0], help="Default: start of the dev window"
    )
    p_opt.add_argument(
        "--end-date",
        default=WINDOWS["dev"][1],
        help="Default: end of the dev window. Dates in the locked holdout are refused.",
    )
    p_opt.add_argument("--capital", type=float, default=100000)
    p_opt.add_argument(
        "--execution-profile",
        choices=["idealistic", "realistic", "stressed"],
        default="realistic",
    )
    p_opt.add_argument(
        "--param-ranges",
        default=None,
        help=(
            'JSON object, e.g. \'{"rsi_period": {"min": 2, "max": 6, "step": 1}}\'. '
            "Default: the strategy's SWEEP in strategies/params.py"
        ),
    )
    p_opt.add_argument(
        "--cost-bps",
        type=float,
        default=None,
        help=(
            "Flat cost per fill in basis points; scripts/run_candidate_gate.py charges 50. "
            "Default: the broker's spread and impact model"
        ),
    )
    p_opt.add_argument(
        "--optimize-for",
        choices=list(_OBJECTIVES),
        default="sharpe",
    )

    return parser


def main() -> None:
    """Entry point for the trading bot."""
    configure_logging()
    parser = _build_parser()
    args = parser.parse_args()

    try:
        if args.mode == "live":
            asyncio.run(run_live(args))
        elif args.mode == "backtest":
            asyncio.run(run_backtest(args))
        elif args.mode == "optimize":
            asyncio.run(optimize_parameters(args))
    except Exception as e:
        logger.error(f"Error running {args.mode} mode: {e}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
