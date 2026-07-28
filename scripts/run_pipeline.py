"""End-to-end 파이프라인 데모 (합성 데이터).

실행:
    python scripts/run_pipeline.py            # 기본
    python scripts/run_pipeline.py --quick    # 짧게 (배선 확인용)

흐름:
  1. 데이터        : 합성 cross-venue 시계열 (실데이터로 교체 가능한 지점)
  2. feature       : microstructure feature
  3. AC baseline   : 데이터에서 파라미터 캘리브레이션 -> open-loop 궤적
  4. XGBoost 신호  : walk-forward 로 단기 예측 (RL state feature)
  5. RL 학습       : curriculum stage 1->4, PPO(SB3) 또는 CEM
  6. 평가          : TWAP / AC / RL 을 같은 simulator 로 집행해 비용 비교
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config as cfgmod
from src.ac.calibrate import calibrate_from_frame
from src.data.synthetic import generate_cross_venue
from src.evaluation.benchmarks import run_ac, run_policy, run_twap
from src.evaluation.report import build_report
from src.features.microstructure import build_features
from src.rl.curriculum import stages_from_config
from src.rl.env import CrossVenueExecutionEnv, EnvConfig
from src.rl.simulator import ImpactParams
from src.signals.xgb_model import make_target, train_signal
from src.rl.train_ppo import train


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="짧게 실행(배선 확인)")
    args = ap.parse_args()

    config = cfgmod.load_config()
    seed = cfgmod.get(config, "project.seed", 42)
    np.random.seed(seed)

    dt = 1.0
    n_steps = 1500 if args.quick else 4000

    # 1) 데이터 ------------------------------------------------------------
    print("== 1) 데이터 (합성 cross-venue) ==")
    market = generate_cross_venue(n_steps=n_steps, dt_seconds=dt, seed=seed)
    print(f"   rows={len(market)}  mid_cex[0]={market['mid_cex'].iloc[0]:.1f}")

    # 2) feature -----------------------------------------------------------
    print("== 2) microstructure feature ==")
    feats = build_features(market)

    # 3) AC baseline -------------------------------------------------------
    print("== 3) AC 캘리브레이션 + baseline 궤적 ==")
    total_qty = 20.0        # 청산할 블록 수량 (예: 20 BTC)
    horizon = 60.0
    n_slices = 12
    lam = 5e-8              # risk aversion (합성 스케일에 맞춘 값)
    params = calibrate_from_frame(
        market, total_quantity=total_qty, horizon_seconds=horizon,
        n_slices=n_slices, lam=lam, dt_seconds=dt,
    )
    print(f"   sigma={params.sigma:.4f}  eta={params.eta:.6g}  epsilon={params.epsilon:.4f}  lam={params.lam:g}")

    # 4) XGBoost 신호 (walk-forward) --------------------------------------
    print("== 4) XGBoost 단기 신호 (walk-forward) ==")
    horizon_steps = 5
    target = make_target(market, horizon_steps=horizon_steps, kind="next_return")
    train_end = int(len(market) * 0.6)      # 앞 60% 로만 학습
    sigmodel = train_signal(feats, target, train_end_idx=train_end, params=config.get("xgboost", {}).get("params", {}))
    signal = sigmodel.predict(feats)
    print(f"   backend={sigmodel.backend}  signal[std]={np.std(signal):.3e}")

    # 5) RL 학습 (curriculum) ---------------------------------------------
    print("== 5) RL 학습 (curriculum stage 1->4) ==")
    impact = ImpactParams()
    stages = stages_from_config(config)

    # 학습은 앞 60% 구간(train), 평가는 뒤 40%(test) 로 분리한다.
    m_train = market.iloc[:train_end].reset_index(drop=True)
    f_train = feats.iloc[:train_end].reset_index(drop=True)
    s_train = signal[:train_end]
    m_test = market.iloc[train_end:].reset_index(drop=True)
    f_test = feats.iloc[train_end:].reset_index(drop=True)
    s_test = signal[train_end:]

    if args.quick:
        config.setdefault("rl", {}).setdefault("train", {})["total_timesteps"] = 2000
        stages = stages[-1:]   # quick 은 마지막 stage 만

    policy = None
    for stage in stages:
        def make_env(stage=stage):
            return CrossVenueExecutionEnv(
                m_train, f_train, s_train,
                EnvConfig(ac_params=params, impact=impact, stage=stage,
                          reward_mode=cfgmod.get(config, "rl.reward.mode", "relative_to_twap")),
                seed=seed,
            )
        print(f"   -- stage={stage.name} max_dev={stage.max_deviation} venue_free={stage.venue_free}")
        # curriculum warm-start: 이전 stage 정책을 이어받아 더 넓은 범위에서 계속 학습.
        policy = train(make_env, config, seed=seed, log=lambda m: print("      " + m), warm_start=policy)

    # 6) 평가 --------------------------------------------------------------
    print("== 6) 평가: TWAP / AC / RL (test 구간, 같은 simulator) ==")
    span = n_slices
    starts = list(range(0, len(m_test) - span - 1, max(1, (len(m_test) - span) // 40)))[:40]

    twap_bps = [run_twap(m_test, s, params, impact)["cost_bps"] for s in starts]
    ac_bps = [run_ac(m_test, s, params, impact)["cost_bps"] for s in starts]

    rl_bps = []
    eval_env = CrossVenueExecutionEnv(
        m_test, f_test, s_test,
        EnvConfig(ac_params=params, impact=impact, stage=stages[-1],
                  reward_mode=cfgmod.get(config, "rl.reward.mode", "relative_to_twap")),
        seed=seed,
    )
    for i in range(len(starts)):
        rl_bps.append(run_policy(eval_env, policy, seed=seed + i)["cost_bps"])

    report = build_report(twap_bps, ac_bps, rl_bps)
    print("\n=== 집행비용 리포트 (bps of arrival notional, 낮을수록 좋음) ===")
    with pd.option_context(
        "display.float_format", lambda v: f"{v:,.3f}",
        "display.width", 200, "display.max_columns", None,
    ):
        print(report)
    print("\n주의: 합성 데이터 + 축약 simulator 결과다. 절대 수치가 아니라 '전략 간 상대비교'로만 읽어라.")
    print("실검증은 testnet A/B 집행으로만 가능하다 (README '한계와 검증' 참고).")


if __name__ == "__main__":
    main()
