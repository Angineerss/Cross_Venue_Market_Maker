"""
main.py — Cross-Venue Optimal Execution System entry point.

Orchestrates all three layers:
  1. Market Data Synchronizer
  2. Alpha Engine + RL/AC Routing
  3. Execution & OMS

Usage:
    python main.py --mode paper          # Paper trading (default)
    python main.py --mode live           # Live execution (requires API keys)
    python main.py --mode backtest       # Offline backtest with trained models
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
from pathlib import Path

import numpy as np
from loguru import logger
from stable_baselines3 import PPO

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.config import ensure_dirs, load_config, load_env, setup_safe_logging
from src.alpha import AlphaEngine
from src.sync import BinanceFeed, HyperliquidFeed, MarketDataSynchronizer
from src.execution import AlmgrenChrissScheduler
from src.oms import BinanceOMS, ExecutionManager, HyperliquidOMS
from src.secrets import get_wallet_address
from src.types import AlignedMarketState, Side


class CrossVenueSystem:
    """Top-level orchestrator for the full quant execution stack."""

    def __init__(self, config: dict, paper_trading: bool = True):
        self.config = config
        self.paper_trading = paper_trading
        exec_cfg = config["execution"]
        ac_cfg = config["almgren_chriss"]

        # Layer 1: Data Sync
        self.binance_feed = BinanceFeed(
            symbol=config["symbol"]["binance"],
            testnet=os.getenv("BINANCE_TESTNET", "false").lower() == "true",
        )
        self.hyperliquid_feed = HyperliquidFeed(
            coin=config["symbol"]["hyperliquid"],
            wallet_address=get_wallet_address(),
            testnet=os.getenv("HYPERLIQUID_TESTNET", "false").lower() == "true",
        )
        self.synchronizer = MarketDataSynchronizer(
            self.binance_feed,
            self.hyperliquid_feed,
            align_interval_ms=exec_cfg["tick_interval_ms"],
        )

        # Layer 2: Alpha + AC
        self.alpha_engine = self._load_alpha_model()
        self.ac_scheduler = AlmgrenChrissScheduler(
            total_qty=exec_cfg["target_qty"],
            horizon_sec=exec_cfg["horizon_sec"],
            risk_aversion=ac_cfg["risk_aversion"],
            permanent_impact=ac_cfg["permanent_impact"],
            temporary_impact=ac_cfg["temporary_impact"],
            volatility=ac_cfg["volatility"],
            n_slices=int(exec_cfg["horizon_sec"] * 1000 / exec_cfg["tick_interval_ms"]),
        )
        self.rl_model = self._load_rl_model()

        # Layer 3: OMS
        self.binance_oms = BinanceOMS(testnet=os.getenv("BINANCE_TESTNET", "false").lower() == "true")
        self.hyperliquid_oms = HyperliquidOMS(
            testnet=os.getenv("HYPERLIQUID_TESTNET", "false").lower() == "true"
        )
        side_str = str(exec_cfg.get("side", "SELL")).upper()
        side = Side.SELL if side_str == "SELL" else Side.BUY
        self.execution_manager = ExecutionManager(
            binance_oms=self.binance_oms,
            hyperliquid_oms=self.hyperliquid_oms,
            ac_scheduler=self.ac_scheduler,
            binance_symbol=config["symbol"]["binance"],
            hyperliquid_coin=config["symbol"]["hyperliquid"],
            side=side,
            rl_model=self.rl_model,
            paper_trading=paper_trading,
            residual_bound=config["rl"]["residual_bound"],
        )

        self._latest_state: AlignedMarketState | None = None

    def _load_alpha_model(self) -> AlphaEngine | None:
        path = ROOT / self.config["paths"]["models_dir"] / "alpha_xgb.joblib"
        if path.exists():
            engine = AlphaEngine()
            engine.load(path)
            logger.info("Alpha model loaded")
            return engine
        logger.warning("No alpha model found — running without alpha signals")
        return None

    def _load_rl_model(self):
        path = ROOT / self.config["paths"]["models_dir"] / "rl_ppo_execution"
        zip_path = path.with_suffix(".zip")
        if zip_path.exists():
            model = PPO.load(str(zip_path))
            logger.info("RL model loaded")
            return model
        logger.warning("No RL model found — running AC-only schedule")
        return None

    async def _on_aligned_state(self, state: AlignedMarketState) -> None:
        self._latest_state = state

        if self.alpha_engine:
            import pandas as pd
            from src.alpha.features import enrich_features
            row = pd.DataFrame([{
                "binance_mid": state.binance_mid,
                "hyperliquid_mid": state.hyperliquid_mid,
                "cross_venue_spread_bps": state.cross_venue_spread_bps,
                "binance_bid_depth": state.binance_bid_depth,
                "binance_ask_depth": state.binance_ask_depth,
                "hl_bid_depth": state.hl_bid_depth,
                "hl_ask_depth": state.hl_ask_depth,
                "binance_trade_imbalance": state.binance_trade_imbalance,
                "hl_fill_imbalance": state.hl_fill_imbalance,
                "binance_spread_bps": state.binance_spread_bps,
                "hl_spread_bps": state.hl_spread_bps,
                "latency_ms": state.latency_ms,
            }])
            row = enrich_features(row)
            signal = self.alpha_engine.predict_signal(row)
            logger.debug(f"Alpha signal: {signal:.4f}")

        if not self.execution_manager.is_complete():
            schedule = await self.execution_manager.execute_slice(state)
            logger.info(
                f"Progress {self.execution_manager.progress:.1%} | "
                f"BN={schedule.binance_exec_qty:.6f} HL={schedule.hyperliquid_exec_qty:.6f}"
            )

    async def run(self, duration_sec: float | None = None) -> None:
        self.synchronizer.on_state(
            lambda s: asyncio.create_task(self._on_aligned_state(s))
        )
        logger.info(
            f"Cross-Venue System started ({'PAPER' if self.paper_trading else 'LIVE'}) | "
            f"Target: {self.config['execution']['target_qty']} "
            f"{self.config['symbol']['hyperliquid']} over "
            f"{self.config['execution']['horizon_sec']}s"
            + (f" | duration={duration_sec}s" if duration_sec else "")
        )
        sync_task = asyncio.create_task(self.synchronizer.run())
        try:
            if duration_sec:
                await asyncio.sleep(duration_sec)
            else:
                await sync_task
        finally:
            sync_task.cancel()
            try:
                await sync_task
            except asyncio.CancelledError:
                pass
            await self.execution_manager.close()

    async def run_backtest(self) -> dict:
        """Offline backtest using saved market data (processed = real recorded/merged)."""
        from train import evaluate_rl
        data_path = ROOT / self.config["paths"]["data_dir"] / "processed" / "market_states.parquet"
        if not data_path.exists():
            raise SystemExit(
                f"Backtest dataset not found: {data_path}\n"
                "Build it via download_history.py or create_dataset.py, or use backtest.py --data."
            )
        model_path = str(ROOT / self.config["paths"]["models_dir"] / "rl_ppo_execution")
        return evaluate_rl(self.config, data_path, model_path)


async def main_async(mode: str, config: dict, duration_sec: float | None = None) -> None:
    if mode == "backtest":
        system = CrossVenueSystem(config, paper_trading=True)
        results = await system.run_backtest()
        logger.info(f"Backtest results: {results}")
        return

    paper = mode != "live"
    system = CrossVenueSystem(config, paper_trading=paper)
    await system.run(duration_sec=duration_sec)


def main() -> None:
    parser = argparse.ArgumentParser(description="Cross-Venue Optimal Execution System")
    parser.add_argument("--mode", choices=["paper", "live", "backtest"], default="paper")
    parser.add_argument(
        "--duration",
        type=float,
        default=None,
        help="Run paper/live for N seconds then stop (default: run until horizon complete)",
    )
    args = parser.parse_args()

    load_env()
    setup_safe_logging()
    config = load_config()
    ensure_dirs(config)

    logger.add(
        ROOT / config["paths"]["logs_dir"] / "system_{time}.log",
        rotation="100 MB",
    )

    asyncio.run(main_async(args.mode, config, duration_sec=args.duration))


if __name__ == "__main__":
    main()
