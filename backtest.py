"""
backtest.py — Compare AC-only vs AC+RL execution performance.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from loguru import logger
from stable_baselines3 import PPO

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.config import load_config
from src.execution import CrossVenueExecutionEnv
from src.execution.fill_simulator import VenueFees


def _env_kwargs(config: dict, df: pd.DataFrame) -> dict:
    exec_cfg = config["execution"]
    rl_cfg = config["rl"]
    fees_cfg = config.get("fees", {})
    return {
        "market_data": df,
        "total_qty": exec_cfg["target_qty"],
        "horizon_sec": exec_cfg["horizon_sec"],
        "tick_interval_ms": exec_cfg["tick_interval_ms"],
        "residual_bound": rl_cfg["residual_bound"],
        "obs_dim": rl_cfg["state_dim"],
        "ac_params": config["almgren_chriss"],
        "side": str(exec_cfg.get("side", "SELL")),
        "fees": VenueFees(
            binance_taker_bps=float(fees_cfg.get("binance_taker_bps", 10.0)),
            hyperliquid_taker_bps=float(fees_cfg.get("hyperliquid_taker_bps", 3.5)),
        ),
        "sim_cfg": config.get("simulator", {}),
    }

def run_episode(env: CrossVenueExecutionEnv, model=None) -> dict:
    obs, _ = env.reset()
    total_reward = 0.0
    done = False
    while not done:
        if model is None:
            action = np.zeros(2, dtype=np.float32)
        else:
            action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        done = terminated or truncated
    return {
        "total_reward": float(total_reward),
        "total_cost": float(info.get("total_cost", 0)),
        "executed_qty": float(info.get("executed_qty", 0)),
        "remaining_qty": float(info.get("remaining_qty", 0)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Backtest AC-only vs AC+RL")
    parser.add_argument("--data", type=str, default="")
    parser.add_argument("--rl-model", type=str, default="")
    args = parser.parse_args()

    config = load_config()
    data_dir = ROOT / config["paths"]["data_dir"]
    data_path = Path(args.data) if args.data else data_dir / "processed" / "market_states.parquet"
    if not data_path.exists():
        raise SystemExit(
            f"Backtest dataset not found: {data_path}\n"
            "Run: python create_dataset.py --mode record  then  --mode merge"
        )
    if "synthetic" in data_path.parts and not args.data:
        raise SystemExit(
            f"Refusing default synthetic backtest path: {data_path}\n"
            "Pass --data explicitly for plumbing tests."
        )
    df = pd.read_parquet(data_path)
    logger.info(f"Backtest dataset: {data_path} ({len(df)} rows)")

    def make_env():
        return CrossVenueExecutionEnv(**_env_kwargs(config, df))

    ac_only = run_episode(make_env(), model=None)
    logger.info(f"AC-only: {json.dumps(ac_only, indent=2)}")

    model_path = args.rl_model or str(ROOT / config["paths"]["models_dir"] / "rl_ppo_execution")
    rl_path = Path(model_path)
    if not rl_path.with_suffix(".zip").exists() and not rl_path.exists():
        logger.warning("RL model not found — skipping AC+RL comparison")
        return

    model = PPO.load(str(rl_path))
    ac_rl = run_episode(make_env(), model=model)
    logger.info(f"AC+RL: {json.dumps(ac_rl, indent=2)}")

    improvement = {
        "cost_reduction_pct": (ac_only["total_cost"] - ac_rl["total_cost"]) / max(ac_only["total_cost"], 1e-9) * 100,
        "reward_gain": ac_rl["total_reward"] - ac_only["total_reward"],
    }
    logger.info(f"Improvement: {json.dumps(improvement, indent=2)}")

    out = ROOT / config["paths"]["logs_dir"] / "backtest_comparison.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"ac_only": ac_only, "ac_rl": ac_rl, "improvement": improvement}, f, indent=2)
    logger.info(f"Saved: {out}")


if __name__ == "__main__":
    main()
