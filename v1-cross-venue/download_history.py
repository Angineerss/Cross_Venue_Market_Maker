"""
download_history.py — Free historical data path (no continuous recording).

  Binance aggTrades (data.binance.vision) + HL L2 (hyperliquid-archive S3)
  → block-level event study dataset

Usage:
  # 1–2 day smoke (Binance only works without AWS; HL needs free AWS account)
  python download_history.py --start 2025-03-01 --end 2025-03-01

  # Download only
  python download_history.py --start 2025-03-01 --end 2025-03-03 --skip-study

  # Build study from already-downloaded files
  python download_history.py --start 2025-03-01 --end 2025-03-03 --skip-download
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from loguru import logger

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.config import ensure_dirs, load_config, load_env
from src.data.binance_aggtrades import (
    download_binance_aggtrades,
    load_binance_aggtrades,
    parse_date,
)
from src.data.block_study import (
    build_block_event_study,
    save_block_study,
    summarize_block_study,
)
from src.data.hl_l2_archive import download_hl_l2_range, load_hl_l2_snapshots
from src.data.train_states import build_training_states, save_training_states


def main() -> None:
    load_env()
    parser = argparse.ArgumentParser(
        description="Download free historical data and build block-level event study"
    )
    parser.add_argument("--start", required=True, help="YYYY-MM-DD")
    parser.add_argument("--end", required=True, help="YYYY-MM-DD (inclusive)")
    parser.add_argument(
        "--market",
        choices=["futures_um", "spot"],
        default="",
        help="Binance market (default: config historical.binance_market)",
    )
    parser.add_argument("--large-trade-btc", type=float, default=0.0)
    parser.add_argument("--max-events", type=int, default=0, help="0 = no cap")
    parser.add_argument("--skip-download", action="store_true")
    parser.add_argument("--skip-study", action="store_true")
    parser.add_argument("--skip-train-states", action="store_true")
    parser.add_argument("--binance-only", action="store_true", help="Skip HL S3 download")
    parser.add_argument("--hl-only", action="store_true", help="Skip Binance download")
    args = parser.parse_args()

    config = load_config()
    ensure_dirs(config)
    hist = config.get("historical", {})
    data_dir = ROOT / config["paths"]["data_dir"]

    start = parse_date(args.start)
    end = parse_date(args.end)
    if end < start:
        raise SystemExit("--end must be >= --start")

    symbol = config["symbol"]["binance"]
    coin = config["symbol"]["hyperliquid"]
    market = args.market or hist.get("binance_market", "futures_um")
    large_btc = args.large_trade_btc or float(hist.get("large_trade_btc", 5.0))
    depth_levels = int(hist.get("depth_levels", 20))
    max_events = args.max_events or None

    bn_dir = data_dir / "historical" / "binance_aggtrades" / market
    hl_dir = data_dir / "historical" / "hl_l2" / coin
    out_dir = data_dir / "historical" / "block_study"
    train_path = data_dir / "processed" / "market_states.parquet"

    if not args.skip_download:
        if not args.hl_only:
            logger.info(f"=== Binance aggTrades ({market}) {start}→{end} ===")
            download_binance_aggtrades(symbol, start, end, bn_dir, market=market)
        if not args.binance_only:
            logger.info(f"=== Hyperliquid L2 archive {coin} {start}→{end} ===")
            logger.info(
                "S3 is requester-pays: needs a free AWS account (`aws configure`). "
                "Transfer cost is usually cents for a few days of BTC L2."
            )
            download_hl_l2_range(coin, start, end, hl_dir)

    if args.binance_only:
        logger.warning("--binance-only set: cannot build cross-venue artifacts")
        return

    logger.info("=== Loading BN + HL ===")
    bn = load_binance_aggtrades(bn_dir)
    start_ms = int(pd_timestamp_ms(start))
    end_ms = int(pd_timestamp_ms(end, end_of_day=True))
    bn = bn[(bn["timestamp_ms"] >= start_ms) & (bn["timestamp_ms"] <= end_ms)]

    hl = load_hl_l2_snapshots(hl_dir, depth_levels=depth_levels)
    hl = hl[(hl["timestamp_ms"] >= start_ms) & (hl["timestamp_ms"] <= end_ms)]

    if not args.skip_study:
        logger.info("=== Building block-level event study ===")
        events = build_block_event_study(
            bn, hl, large_trade_btc=large_btc, max_events=max_events
        )
        summary = summarize_block_study(events)
        save_block_study(events, summary, out_dir)
        print(json.dumps(summary, indent=2))

    if not args.skip_train_states:
        logger.info("=== Building PPO/alpha training states ===")
        states = build_training_states(
            bn,
            hl,
            large_trade_btc=large_btc,
            label_horizon=int(config["alpha"]["horizon_bars"]),
        )
        save_training_states(states, train_path)
        logger.info(
            f"Ready for training:\n"
            f"  python train.py --mode all --data {train_path}"
        )


def pd_timestamp_ms(d, end_of_day: bool = False) -> int:
    from datetime import datetime, timezone

    if end_of_day:
        dt = datetime(d.year, d.month, d.day, 23, 59, 59, tzinfo=timezone.utc)
    else:
        dt = datetime(d.year, d.month, d.day, 0, 0, 0, tzinfo=timezone.utc)
    return int(dt.timestamp() * 1000)


if __name__ == "__main__":
    main()
