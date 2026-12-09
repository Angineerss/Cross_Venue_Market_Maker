"""벤치마크 집행 전략.

핵심 원칙: 모든 전략(TWAP / AC / RL)을 '같은 simulator, 같은 시장 구간'에서
집행해 실현 비용을 비교한다. 서로 다른 잣대로 재면 비교가 무의미하다.

TWAP  : 매 슬라이스 total/N, 유동성 비례로 CEX/DEX 분할.
AC    : AC 최적 궤적의 슬라이스 수량, 유동성 비례 분할 (venue 는 AC 가 못 정하므로).
RL    : 학습된 policy 가 env 안에서 결정.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..ac.model import ACParams, ACTrajectory, optimal_trajectory, twap_trajectory
from ..rl.simulator import ImpactParams, MarketState, execute_step


def _state(market: pd.DataFrame, idx: int, perm_cex: float, perm_dex: float) -> MarketState:
    r = market.iloc[idx]
    return MarketState(
        mid_cex=float(r["mid_cex"]) - perm_cex,
        mid_dex=float(r["mid_dex"]) - perm_dex,
        bid_depth_cex=float(r["bid_depth_cex"]),
        bid_depth_dex=float(r["bid_depth_dex"]),
        spread_cex=float(r["spread_cex"]),
        spread_dex=float(r["spread_dex"]),
    )


def run_schedule(
    market: pd.DataFrame,
    start: int,
    traj: ACTrajectory,
    impact: ImpactParams,
    total_quantity: float,
    stride: int = 1,
) -> dict:
    """정해진 수량 궤적(traj.trades)을 유동성 비례 venue 분할로 집행한다."""
    N = len(traj.trades)
    arrival = float(market.iloc[start]["mid_cex"])
    perm_cex = perm_dex = 0.0
    inventory = total_quantity
    total_cost = 0.0

    for k in range(N):
        idx = start + k * stride
        q = float(traj.trades[k])
        if k == N - 1:
            q = inventory     # 잔량 청산
        q = min(q, inventory)
        r = market.iloc[idx]
        b_cex, b_dex = float(r["bid_depth_cex"]), float(r["bid_depth_dex"])
        ratio = 0.5 if (b_cex + b_dex) <= 0 else b_cex / (b_cex + b_dex)
        state = _state(market, idx, perm_cex, perm_dex)
        res = execute_step(state, q * ratio, q * (1 - ratio), impact)
        total_cost += res.cost_vs_arrival
        perm_cex += res.perm_shift_cex
        perm_dex += res.perm_shift_dex
        inventory -= q

    cost_bps = total_cost / (arrival * total_quantity) * 1e4
    return {"cost_price_qty": total_cost, "cost_bps": cost_bps, "residual": inventory}


def run_twap(market, start, params: ACParams, impact, stride=1) -> dict:
    return run_schedule(market, start, twap_trajectory(params), impact, params.total_quantity, stride)


def run_ac(market, start, params: ACParams, impact, stride=1) -> dict:
    return run_schedule(market, start, optimal_trajectory(params), impact, params.total_quantity, stride)


def run_policy(env, policy, seed: int = 0) -> dict:
    """학습된 policy 를 env 에서 한 에피소드 집행하고 비용을 뽑는다."""
    obs, _ = env.reset(seed=seed)
    done = False
    info = {}
    while not done:
        action, _ = policy.predict(obs, deterministic=True)
        obs, r, term, trunc, info = env.step(action)
        done = term or trunc
    return {"cost_bps": info.get("rl_cost_bps_cum", np.nan), "residual": info.get("inventory", np.nan)}
