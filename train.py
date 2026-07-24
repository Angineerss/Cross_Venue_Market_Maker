"""
train.py — Train Alpha (XGBoost) and Execution (RL) models.

Usage:
    python train.py --mode alpha
    python train.py --mode rl
    python train.py --mode all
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
from stable_baselines3.common.vec_env import DummyVecEnv

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.config import ensure_dirs, load_config
from src.alpha import AlphaEngine
from src.execution import CrossVenueExecutionEnv
from src.execution.fill_simulator import VenueFees


def _env_kwargs(config: dict, df: pd.DataFrame, alpha_signals=None, residual_bound=None) -> dict:
    exec_cfg = config["execution"]
    rl_cfg = config["rl"]
    fees_cfg = config.get("fees", {})
    return {
        "market_data": df,
        "total_qty": exec_cfg["target_qty"],
        "horizon_sec": exec_cfg["horizon_sec"],
        "tick_interval_ms": exec_cfg["tick_interval_ms"],
        "residual_bound": residual_bound if residual_bound is not None else rl_cfg["residual_bound"],
        "obs_dim": rl_cfg["state_dim"],
        "ac_params": config["almgren_chriss"],
        "alpha_signals": alpha_signals,
        "side": str(exec_cfg.get("side", "SELL")),
        "fees": VenueFees(
            binance_taker_bps=float(fees_cfg.get("binance_taker_bps", 10.0)),
            hyperliquid_taker_bps=float(fees_cfg.get("hyperliquid_taker_bps", 3.5)),
        ),
        "sim_cfg": config.get("simulator", {}),
    }

def resolve_training_data(data_dir: Path, explicit: str = "") -> Path:
    """
    Require a real recorded/merged dataset. Never auto-generate synthetic data.
    Default: data/processed/market_states.parquet (from --mode merge).
    """
    if explicit:
        path = Path(explicit)
    else:
        path = data_dir / "processed" / "market_states.parquet"

    if not path.exists():
        raise SystemExit(
            f"Training dataset not found: {path}\n\n"
            "Plan A workflow:\n"
            "  1) python create_dataset.py --mode record          # Ctrl+C to stop (weeks)\n"
            "  2) python create_dataset.py --mode merge           # → data/processed/...\n"
            "  3) python train.py --data data/processed/market_states.parquet\n\n"
            "Synthetic data is for unit tests only "
            "(create_dataset.py --mode synthetic) and is NOT used by default."
        )

    # Soft guard: refuse obvious synthetic default path unless --data points there on purpose
    if "synthetic" in path.parts and not explicit:
        raise SystemExit(
            f"Refusing to train on synthetic path without --data: {path}\n"
            "Pass --data explicitly if you really want synthetic plumbing tests."
        )

    logger.info(f"Using training dataset: {path}")
    return path


def train_alpha(config: dict, data_path: Path) -> dict:
    logger.info("=== Training Alpha Engine (XGBoost) ===")
    df = pd.read_parquet(data_path)
    engine = AlphaEngine(params=config["alpha"].get("xgb_params"))
    metrics = engine.train(
        df,
        horizon=config["alpha"]["horizon_bars"],
        test_size=1 - config["alpha"]["train_test_split"],
    )

    models_dir = ROOT / config["paths"]["models_dir"]
    model_path = models_dir / "alpha_xgb.joblib"
    engine.save(model_path)

    metrics_path = models_dir / "alpha_metrics.json"
    engine.save_metrics(metrics, metrics_path)

    importance = engine.feature_importance()
    logger.info(f"Top features: {list(importance.items())[:5]}")
    return metrics


def train_rl(
    config: dict,
    data_path: Path,
    alpha_model_path: Path | None = None,
    total_timesteps: int | None = None,
) -> str:
    logger.info("=== Training Execution Engine (RL/PPO) ===")
    df = pd.read_parquet(data_path)

    alpha_signals = None
    if alpha_model_path and alpha_model_path.exists():
        engine = AlphaEngine()
        engine.load(alpha_model_path)
        from src.alpha.features import enrich_features

        feature_df = enrich_features(df)
        alpha_signals = engine.predict_signals(feature_df)
        logger.info("Alpha signals injected into RL environment")

    rl_cfg = config["rl"]
    base_bound = rl_cfg["residual_bound"]

    def make_env(bound):
        return lambda: CrossVenueExecutionEnv(
            **_env_kwargs(config, df, alpha_signals, residual_bound=bound)
        )

    curr = rl_cfg.get("curriculum", {})
    use_curriculum = bool(curr.get("enabled", False)) and total_timesteps is None
    models_dir = ROOT / config["paths"]["models_dir"]
    model_path = models_dir / "rl_ppo_execution"

    # tensorboard is optional — only enable logging if it's installed
    tb_log = None
    try:
        import tensorboard  # noqa: F401

        tb_log = str(ROOT / config["paths"]["logs_dir"] / "tensorboard")
    except ImportError:
        logger.info("tensorboard not installed — skipping TB logging")

    env = DummyVecEnv([make_env(base_bound)])
    model = PPO(
        "MlpPolicy",
        env,
        learning_rate=rl_cfg["learning_rate"],
        gamma=rl_cfg["gamma"],
        verbose=1,
        tensorboard_log=tb_log,
    )

    if use_curriculum:
        # Curriculum Learning + Relative Deviation Mapping:
        # widen the residual (deviation from AC) stage by stage, reusing weights.
        stages = curr.get("stages", [0.25, 0.5, 0.75, 1.0])
        per_stage = int(curr.get("timesteps_per_stage", 125_000))
        for i, scale in enumerate(stages, 1):
            bound = base_bound * float(scale)
            logger.info(f"=== Curriculum Stage {i}/{len(stages)} | residual_bound={bound:.4f} ===")
            model.set_env(DummyVecEnv([make_env(bound)]))
            model.learn(total_timesteps=per_stage, reset_num_timesteps=(i == 1))
            model.save(str(models_dir / f"rl_ppo_stage{i}"))
    else:
        steps = total_timesteps or rl_cfg["total_timesteps"]
        model.learn(total_timesteps=steps)

    model.save(str(model_path))
    logger.info(f"RL model saved: {model_path}.zip")
    return str(model_path)


def _resolve_rl_model_path(model_path: str) -> str:
    path = Path(model_path)
    if path.with_suffix(".zip").exists():
        return str(path.with_suffix(".zip"))
    if path.exists():
        return str(path)
    raise FileNotFoundError(f"RL model not found: {model_path}")


def evaluate_rl(config: dict, data_path: Path, model_path: str) -> dict:
    logger.info("=== Evaluating RL Model ===")
    df = pd.read_parquet(data_path)

    env = CrossVenueExecutionEnv(**_env_kwargs(config, df))

    model = PPO.load(_resolve_rl_model_path(model_path))
    obs, _ = env.reset()
    total_reward = 0.0
    done = False
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        done = terminated or truncated

    results = {
        "total_reward": float(total_reward),
        "total_cost": float(info.get("total_cost", 0)),
        "executed_qty": float(info.get("executed_qty", 0)),
    }
    logger.info(f"Evaluation: {json.dumps(results, indent=2)}")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Train alpha and/or RL models")
    parser.add_argument("--mode", choices=["alpha", "rl", "all", "eval"], default="all")
    parser.add_argument("--data", type=str, default="", help="Dataset parquet path")
    parser.add_argument("--rl-model", type=str, default="", help="RL model path for eval")
    parser.add_argument("--timesteps", type=int, default=0, help="Override RL training timesteps")
    args = parser.parse_args()

    config = load_config()
    ensure_dirs(config)
    data_dir = ROOT / config["paths"]["data_dir"]
    data_path = resolve_training_data(data_dir, args.data)

    alpha_model_path = ROOT / config["paths"]["models_dir"] / "alpha_xgb.joblib"

    if args.mode in ("alpha", "all"):
        train_alpha(config, data_path)

    if args.mode in ("rl", "all"):
        timesteps = args.timesteps if args.timesteps > 0 else None
        train_rl(
            config,
            data_path,
            alpha_model_path if alpha_model_path.exists() else None,
            total_timesteps=timesteps,
        )

    if args.mode == "eval":
        model_path = args.rl_model or str(ROOT / config["paths"]["models_dir"] / "rl_ppo_execution")
        evaluate_rl(config, data_path, model_path)


if __name__ == "__main__":
    main()
