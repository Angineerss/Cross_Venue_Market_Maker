"""
smoke_simulator.py — Multi-start fill-simulator smoke on historical HL L2 + BN trades.

Usage:
  python smoke_simulator.py --qty 20 --horizon-sec 300 --side SELL --n-starts 12
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from loguru import logger

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.config import load_config
from src.execution import CrossVenueExecutionEnv, MarketReplay
from src.execution.fill_simulator import VenueFees


def run_episode(env: CrossVenueExecutionEnv, start_ts_ms: int) -> dict:
    obs, _ = env.reset(options={"start_ts_ms": start_ts_ms})
    done = False
    info: dict = {}
    while not done:
        action = np.zeros(2, dtype=np.float32)
        obs, _, terminated, truncated, info = env.step(action)
        done = terminated or truncated

    arrival = float(info.get("arrival_mid", 0.0) or 0.0)
    executed = float(info.get("executed_qty", 0.0))
    total_cost = float(info.get("total_cost", 0.0))
    fees = float(info.get("total_fees", 0.0))
    shortfall = float(info.get("total_shortfall", 0.0))
    notional = arrival * executed if arrival > 0 else 0.0
    return {
        "start_ts_ms": start_ts_ms,
        "executed_qty": executed,
        "remaining_qty": float(info.get("remaining_qty", 0.0)),
        "total_cost": total_cost,
        "total_fees": fees,
        "total_shortfall": shortfall,
        "levels_touched": int(info.get("levels_touched", 0)),
        "unfilled_qty": float(info.get("unfilled_qty", 0.0)),
        "arrival_mid": arrival,
        "is_bps": (total_cost / notional * 10_000) if notional > 0 else 0.0,
        "fee_bps": (fees / notional * 10_000) if notional > 0 else 0.0,
        "shortfall_bps": (shortfall / notional * 10_000) if notional > 0 else 0.0,
        "bn_synthetic": bool(info.get("bn_synthetic", False)),
        "hl_synthetic": bool(info.get("hl_synthetic", False)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Honest fill simulator smoke test")
    parser.add_argument("--qty", type=float, default=20.0, help="Target qty BTC")
    parser.add_argument("--horizon-sec", type=float, default=300.0)
    parser.add_argument("--side", choices=["BUY", "SELL"], default="SELL")
    parser.add_argument("--n-starts", type=int, default=12)
    parser.add_argument("--zero-fees", action="store_true", help="Set all fees to 0")
    args = parser.parse_args()

    config = load_config()
    data_dir = ROOT / config["paths"]["data_dir"]
    hist = config.get("historical", {})
    sim = config.get("simulator", {})
    fees_cfg = config.get("fees", {})
    market = hist.get("binance_market", "futures_um")
    coin = config["symbol"]["hyperliquid"]

    hl_dir = data_dir / "historical" / "hl_l2" / coin
    bn_dir = data_dir / "historical" / "binance_aggtrades" / market
    if not hl_dir.exists():
        raise SystemExit(f"HL L2 dir missing: {hl_dir}\nRun download_history.py first.")
    if not bn_dir.exists():
        raise SystemExit(f"Binance aggTrades dir missing: {bn_dir}")

    replay = MarketReplay.from_historical_dirs(
        hl_dir=hl_dir,
        bn_dir=bn_dir,
        binance_half_spread_bps=float(sim.get("binance_half_spread_bps", 0.5)),
        binance_top_depth_btc=float(sim.get("binance_top_depth_btc", 5.0)),
        max_levels=int(sim.get("max_levels", 20)),
    )

    fees = VenueFees(
        binance_taker_bps=0.0 if args.zero_fees else float(fees_cfg.get("binance_taker_bps", 10.0)),
        hyperliquid_taker_bps=0.0
        if args.zero_fees
        else float(fees_cfg.get("hyperliquid_taker_bps", 3.5)),
    )

    span = replay.end_ts_ms - replay.start_ts_ms
    horizon_ms = int(args.horizon_sec * 1000)
    usable = max(span - horizon_ms, 0)
    if usable <= 0:
        starts = [replay.start_ts_ms]
    else:
        starts = [
            int(replay.start_ts_ms + usable * i / max(args.n_starts - 1, 1))
            for i in range(args.n_starts)
        ]

    logger.info(
        f"Smoke | qty={args.qty} side={args.side} horizon={args.horizon_sec}s "
        f"starts={len(starts)} fees={'OFF' if args.zero_fees else 'ON'} | "
        f"BN books=SYNTHETIC, HL books=REAL L2"
    )

    results = []
    for ts in starts:
        env = CrossVenueExecutionEnv(
            replay=replay,
            total_qty=args.qty,
            horizon_sec=args.horizon_sec,
            tick_interval_ms=int(config["execution"]["tick_interval_ms"]),
            residual_bound=float(config["rl"]["residual_bound"]),
            obs_dim=int(config["rl"]["state_dim"]),
            ac_params=config["almgren_chriss"],
            side=args.side,
            fees=fees,
            sim_cfg=sim,
            start_ts_ms=ts,
        )
        ep = run_episode(env, ts)
        results.append(ep)
        logger.info(
            f"start={ts} exec={ep['executed_qty']:.4f} IS={ep['is_bps']:.2f}bps "
            f"fee={ep['fee_bps']:.2f}bps levels={ep['levels_touched']} "
            f"unfilled={ep['unfilled_qty']:.4f}"
        )

    is_arr = np.array([r["is_bps"] for r in results], dtype=float)
    fee_arr = np.array([r["fee_bps"] for r in results], dtype=float)
    levels = np.array([r["levels_touched"] for r in results], dtype=float)
    summary = {
        "n_starts": len(results),
        "qty": args.qty,
        "side": args.side,
        "horizon_sec": args.horizon_sec,
        "zero_fees": args.zero_fees,
        "is_bps_mean": float(is_arr.mean()),
        "is_bps_std": float(is_arr.std(ddof=0)),
        "fee_bps_mean": float(fee_arr.mean()),
        "levels_touched_mean": float(levels.mean()),
        "levels_touched_max": int(levels.max()) if len(levels) else 0,
        "bn_synthetic": True,
        "hl_synthetic": False,
        "episodes": results,
    }
    logger.info(
        f"SUMMARY IS={summary['is_bps_mean']:.2f}±{summary['is_bps_std']:.2f} bps | "
        f"fee={summary['fee_bps_mean']:.2f} bps | "
        f"levels mean/max={summary['levels_touched_mean']:.1f}/{summary['levels_touched_max']}"
    )

    out = ROOT / config["paths"]["logs_dir"] / "smoke_simulator.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    logger.info(f"Saved: {out}")

    if summary["levels_touched_max"] <= 1 and args.qty >= 10:
        logger.warning(
            "levels_touched_max <= 1 at qty>=10 — impact may be too weak "
            "(check HL ladder load / top depth)."
        )


if __name__ == "__main__":
    main()
