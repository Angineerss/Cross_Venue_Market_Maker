"""
create_dataset.py — Collect / process market data for training.

Plan A (budget=0): long-running dual-venue recorder.
  python create_dataset.py --mode record                  # run until Ctrl+C
  python create_dataset.py --mode record --duration 3600  # 1 hour smoke test
  python create_dataset.py --mode merge                   # merge aligned shards → train parquet
  python create_dataset.py --mode process --input ...
  python create_dataset.py --mode verify-feeds
  python create_dataset.py --mode synthetic --rows 50000  # unit-test / CI only (NOT for train.py)
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from loguru import logger

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.config import ensure_dirs, load_config
from src.alpha.features import enrich_features
from src.sync import BinanceFeed, HyperliquidFeed, LongRunningRecorder, MarketDataSynchronizer
from src.types import AlignedMarketState


def generate_synthetic_dataset(n_rows: int = 50_000, seed: int = 42) -> pd.DataFrame:
    """Synthetic data for unit tests / offline plumbing only. Do NOT use for train.py."""
    rng = np.random.default_rng(seed)
    base_price = 65_000.0
    prices = base_price + np.cumsum(rng.normal(0, 5, n_rows))

    df = pd.DataFrame({
        "binance_mid": prices,
        "hyperliquid_mid": prices + rng.normal(0, 2, n_rows),
        "cross_venue_spread_bps": rng.normal(1.5, 0.8, n_rows),
        "binance_bid_depth": rng.uniform(5, 50, n_rows),
        "binance_ask_depth": rng.uniform(5, 50, n_rows),
        "hl_bid_depth": rng.uniform(2, 30, n_rows),
        "hl_ask_depth": rng.uniform(2, 30, n_rows),
        "binance_trade_imbalance": rng.uniform(-1, 1, n_rows),
        "hl_fill_imbalance": rng.uniform(-1, 1, n_rows),
        "binance_spread_bps": rng.uniform(0.5, 3, n_rows),
        "hl_spread_bps": rng.uniform(1, 5, n_rows),
        "latency_ms": rng.uniform(50, 300, n_rows),
    })
    return enrich_features(df)


def add_labels(df: pd.DataFrame, horizon: int = 5) -> pd.DataFrame:
    df = df.copy()
    future_ret = df["binance_mid"].shift(-horizon) / df["binance_mid"] - 1.0
    df["label_direction"] = (future_ret > 0).astype(int)
    df["label_return"] = future_ret
    return df.dropna()


def merge_aligned_shards(aligned_dir: Path, output_path: Path, horizon: int) -> pd.DataFrame:
    """Merge hourly aligned parquet shards into a single labeled training set."""
    files = sorted(aligned_dir.glob("aligned_*.parquet"))
    if not files:
        raise FileNotFoundError(
            f"No aligned shards in {aligned_dir}. "
            f"Start recording: python create_dataset.py --mode record"
        )
    frames = [pd.read_parquet(f) for f in files]
    df = pd.concat(frames, ignore_index=True)
    if "timestamp_ms" in df.columns:
        df = df.sort_values("timestamp_ms").drop_duplicates(subset=["timestamp_ms"], keep="last")
    df = enrich_features(df)
    df = add_labels(df, horizon=horizon)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(output_path, index=False)
    logger.info(f"Merged {len(files)} shards → {len(df)} labeled rows → {output_path}")
    return df


async def record_live(config: dict, data_dir: Path, duration_sec: int) -> dict:
    import os
    from src.config import load_env
    from src.secrets import get_wallet_address

    load_env()
    testnet = os.getenv("BINANCE_TESTNET", "false").lower() == "true"
    # Recording for research must use mainnet books; warn if testnet flags are on
    if testnet or os.getenv("HYPERLIQUID_TESTNET", "false").lower() == "true":
        logger.warning(
            "TESTNET flags are set — recorded books are testnet liquidity, not research-grade. "
            "Unset BINANCE_TESTNET / HYPERLIQUID_TESTNET for Plan A recording."
        )

    recorder = LongRunningRecorder(
        config=config,
        data_dir=data_dir,
        duration_sec=duration_sec,
        wallet_address=get_wallet_address() or "",
        testnet=False,  # force mainnet for research recording
    )
    return await recorder.run()


async def verify_feeds(config: dict, duration: int = 15) -> dict:
    """Verify Binance + Hyperliquid WebSocket feeds (partial depth OK for smoke test)."""
    from src.secrets import get_wallet_address

    logger.info("=== Verifying WebSocket Feeds ===")
    bn = BinanceFeed(
        symbol=config["symbol"]["binance"],
        depth_mode="partial20",
    )
    hl = HyperliquidFeed(
        coin=config["symbol"]["hyperliquid"],
        wallet_address=get_wallet_address() or "",
        subscribe_trades=True,
    )
    sync = MarketDataSynchronizer(
        bn, hl,
        align_interval_ms=config["execution"]["tick_interval_ms"],
        depth_levels=config.get("recording", {}).get("depth_levels_for_features", 20),
    )

    states: list[AlignedMarketState] = []
    sync.on_state(lambda s: states.append(s))

    task = asyncio.create_task(sync.run())
    await asyncio.sleep(duration)
    sync.stop()
    task.cancel()
    try:
        await task
    except (asyncio.CancelledError, Exception):
        pass

    result = {
        "duration_sec": duration,
        "states_collected": len(states),
        "binance_book_ok": bn.latest_book is not None,
        "hyperliquid_book_ok": hl.latest_book is not None,
        "binance_trades": len(bn.recent_trades),
        "hl_trades": len(hl.recent_trades),
        "hl_book_updates": hl.book_update_count,
    }
    if states:
        s = states[-1]
        result.update({
            "binance_mid": round(s.binance_mid, 2),
            "hyperliquid_mid": round(s.hyperliquid_mid, 2),
            "cross_spread_bps": round(s.cross_venue_spread_bps, 2),
            "latency_ms": round(s.latency_ms, 1),
        })
    logger.info(f"Feed verification: {json.dumps(result, indent=2)}")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Create / record training datasets")
    parser.add_argument(
        "--mode",
        choices=["record", "collect", "merge", "synthetic", "process", "verify-feeds"],
        default="record",
        help="record=long-running Plan A recorder (default); collect=alias of record; "
             "synthetic=unit-test data only",
    )
    parser.add_argument(
        "--duration",
        type=int,
        default=0,
        help="Seconds to record (0 = until Ctrl+C). Smoke test e.g. 60.",
    )
    parser.add_argument("--rows", type=int, default=50_000, help="Synthetic row count")
    parser.add_argument("--input", type=str, default="", help="Input parquet for process mode")
    parser.add_argument("--output", type=str, default="", help="Output path")
    args = parser.parse_args()

    config = load_config()
    ensure_dirs(config)
    data_dir = ROOT / config["paths"]["data_dir"]
    (data_dir / "raw").mkdir(parents=True, exist_ok=True)
    (data_dir / "aligned").mkdir(parents=True, exist_ok=True)
    (data_dir / "processed").mkdir(parents=True, exist_ok=True)

    if args.mode == "synthetic":
        logger.warning(
            "Synthetic mode is for unit tests / plumbing only. "
            "train.py will REFUSE this path unless you pass it explicitly and understand the risk."
        )
        df = generate_synthetic_dataset(args.rows)
        df = add_labels(df, horizon=config["alpha"]["horizon_bars"])
        out = Path(args.output) if args.output else data_dir / "synthetic" / "market_states.parquet"
        out.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(out, index=False)
        logger.info(f"Synthetic dataset: {len(df)} rows → {out}")

    elif args.mode == "verify-feeds":
        asyncio.run(verify_feeds(config, duration=args.duration or 15))

    elif args.mode in ("record", "collect"):
        asyncio.run(record_live(config, data_dir, args.duration))

    elif args.mode == "merge":
        aligned_dir = data_dir / "aligned"
        out = Path(args.output) if args.output else data_dir / "processed" / "market_states.parquet"
        merge_aligned_shards(aligned_dir, out, horizon=config["alpha"]["horizon_bars"])

    elif args.mode == "process":
        if not args.input:
            raise SystemExit("--input is required for process mode")
        inp = Path(args.input)
        df = pd.read_parquet(inp)
        df = enrich_features(df)
        df = add_labels(df, horizon=config["alpha"]["horizon_bars"])
        out = Path(args.output) if args.output else inp.with_name(inp.stem + "_labeled.parquet")
        df.to_parquet(out, index=False)
        logger.info(f"Processed {len(df)} rows → {out}")


if __name__ == "__main__":
    main()
