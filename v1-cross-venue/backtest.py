"""backtest.py — benchmark execution strategies on a held-out dataset.

Benchmarks (all measured as Implementation Shortfall in bps of arrival notional):

  * TWAP        : risk-neutral AC (lambda=0) -> equal slices, zero RL action.
  * AC-optimal  : configured Almgren-Chriss baseline, zero RL action.
  * AC+RL       : AC baseline + trained PPO residual (speed + venue routing).

Beating TWAP is table stakes; the real bar is AC+RL beating AC-optimal.
"""

from __future__ import annotations

import argparse
import copy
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


def _env_kwargs(config: dict, df: pd.DataFrame, ac_override: dict | None = None) -> dict:
    exec_cfg = config["execution"]
    rl_cfg = config["rl"]
    fees_cfg = config.get("fees", {})
    ac_params = copy.deepcopy(config["almgren_chriss"])
    if ac_override:
        ac_params.update(ac_override)
    return {
        "market_data": df,
        "total_qty": exec_cfg["target_qty"],
        "horizon_sec": exec_cfg["horizon_sec"],
        "tick_interval_ms": exec_cfg["tick_interval_ms"],
        "residual_bound": rl_cfg["residual_bound"],
        "obs_dim": rl_cfg["state_dim"],
        "ac_params": ac_params,
        "side": str(exec_cfg.get("side", "SELL")),
        "fees": VenueFees(
            binance_taker_bps=float(fees_cfg.get("binance_taker_bps", 10.0)),
            hyperliquid_taker_bps=float(fees_cfg.get("hyperliquid_taker_bps", 3.5)),
        ),
        "sim_cfg": config.get("simulator", {}),
    }


def run_episode(env: CrossVenueExecutionEnv, model=None, seed: int = 0) -> dict:
    obs, _ = env.reset(seed=seed)
    total_reward = 0.0
    done = False
    info: dict = {}
    while not done:
        if model is None:
            action = np.zeros(2, dtype=np.float32)
        else:
            action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        done = terminated or truncated
    arrival = float(info.get("arrival_mid", 0.0) or 0.0)
    executed = float(info.get("executed_qty", 0.0))
    notional = arrival * env.total_qty if arrival > 0 else 0.0
    total_cost = float(info.get("total_cost", 0.0))
    return {
        "total_reward": float(total_reward),
        "total_cost": total_cost,
        "total_fees": float(info.get("total_fees", 0.0)),
        "total_shortfall": float(info.get("total_shortfall", 0.0)),
        "executed_qty": executed,
        "remaining_qty": float(info.get("remaining_qty", 0.0)),
        "is_bps": (total_cost / notional * 1e4) if notional > 0 else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Backtest TWAP / AC / AC+RL")
    parser.add_argument("--data", type=str, default="")
    parser.add_argument("--rl-model", type=str, default="")
    parser.add_argument("--seeds", type=int, default=5, help="Averaging seeds")
    args = parser.parse_args()

    config = load_config()
    data_dir = ROOT / config["paths"]["data_dir"]
    data_path = Path(args.data) if args.data else data_dir / "processed" / "market_states.parquet"
    if not data_path.exists():
        raise SystemExit(
            f"Backtest dataset not found: {data_path}\n"
            "Run: python download_history.py ...  or  create_dataset.py --mode record/merge"
        )
    if "synthetic" in data_path.parts and not args.data:
        raise SystemExit(f"Refusing default synthetic backtest path: {data_path} (pass --data)")
    df = pd.read_parquet(data_path)
    logger.info(f"Backtest dataset: {data_path} ({len(df)} rows)")

    def avg(strategy_fn) -> dict:
        runs = [strategy_fn(s) for s in range(args.seeds)]
        keys = runs[0].keys()
        return {k: float(np.mean([r[k] for r in runs])) for k in keys}

    twap = avg(lambda s: run_episode(
        CrossVenueExecutionEnv(**_env_kwargs(config, df, ac_override={"risk_aversion": 0.0})), seed=s))
    ac = avg(lambda s: run_episode(
        CrossVenueExecutionEnv(**_env_kwargs(config, df)), seed=s))
    logger.info(f"TWAP  IS={twap['is_bps']:.2f}bps  cost={twap['total_cost']:.2f}")
    logger.info(f"AC    IS={ac['is_bps']:.2f}bps  cost={ac['total_cost']:.2f}")

    results = {"twap": twap, "ac_optimal": ac}

    model_path = args.rl_model or str(ROOT / config["paths"]["models_dir"] / "rl_ppo_execution")
    rl_path = Path(model_path)
    if rl_path.with_suffix(".zip").exists() or rl_path.exists():
        model = PPO.load(str(rl_path))
        ac_rl = avg(lambda s: run_episode(
            CrossVenueExecutionEnv(**_env_kwargs(config, df)), model=model, seed=s))
        logger.info(f"AC+RL IS={ac_rl['is_bps']:.2f}bps  cost={ac_rl['total_cost']:.2f}")
        results["ac_rl"] = ac_rl
        results["improvement"] = {
            "acrl_vs_twap_bps": twap["is_bps"] - ac_rl["is_bps"],
            "acrl_vs_ac_bps": ac["is_bps"] - ac_rl["is_bps"],
            "acrl_vs_ac_cost_reduction_pct": (ac["total_cost"] - ac_rl["total_cost"])
            / max(ac["total_cost"], 1e-9) * 100,
        }
        logger.info(f"Improvement: {json.dumps(results['improvement'], indent=2)}")
    else:
        logger.warning("RL model not found — reporting TWAP vs AC only")

    out = ROOT / config["paths"]["logs_dir"] / "backtest_comparison.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    logger.info(f"Saved: {out}")


if __name__ == "__main__":
    main()
