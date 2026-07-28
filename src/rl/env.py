"""Cross-venue 집행 RL 환경 (Gymnasium).

한 스텝 = AC 궤적의 한 슬라이스. 에이전트는 매 슬라이스에서
  1) 이번에 얼마나 팔지 (AC 대비 상대 편차, = execution speed)
  2) CEX vs DEX 배분 (venue routing ratio)
를 정한다. 실현 비용은 simulator 가 만들고, 보상은 TWAP 대비 개선분이다.

state 에는 microstructure feature 와 XGBoost 단기 신호가 들어간다.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

try:
    import gymnasium as gym
    from gymnasium import spaces
    _HAS_GYM = True
except Exception:  # pragma: no cover
    _HAS_GYM = False
    gym = object  # type: ignore

from ..ac.model import ACParams, optimal_trajectory
from .curriculum import CurriculumStage, map_action
from .reward import cost_to_bps, terminal_penalty_bps
from .simulator import ImpactParams, MarketState, execute_step


_OBS_KEYS = [
    "time_remaining_frac",
    "inventory_frac",
    "ac_planned_frac",
    "spread_bps_cex",
    "spread_bps_dex",
    "imb_cex",
    "imb_dex",
    "basis_bps",
    "cex_bid_depth_share",
    "rv_cex_bps",
    "rv_dex_bps",
    "xgb_signal",
]
OBS_DIM = len(_OBS_KEYS)


@dataclass
class EnvConfig:
    ac_params: ACParams
    impact: ImpactParams
    stage: CurriculumStage
    reward_mode: str = "relative_to_twap"     # relative_to_twap | cost_only
    terminal_penalty_bps: float = 50.0
    stride: int = 1                           # 슬라이스당 소비할 데이터 행 수


class CrossVenueExecutionEnv(gym.Env if _HAS_GYM else object):  # type: ignore
    """gymnasium.Env. market/feature/signal 시계열 위에서 에피소드를 굴린다."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        market: pd.DataFrame,
        features: pd.DataFrame,
        signal: np.ndarray,
        cfg: EnvConfig,
        seed: int | None = None,
    ):
        if not _HAS_GYM:
            raise ImportError("gymnasium 이 필요하다: pip install gymnasium")
        super().__init__()
        self.market = market.reset_index(drop=True)
        self.features = features.reset_index(drop=True)
        self.signal = np.asarray(signal, dtype=float)
        self.cfg = cfg
        self._rng = np.random.default_rng(seed)

        self.N = cfg.ac_params.n_slices
        self.traj = optimal_trajectory(cfg.ac_params)   # AC baseline (open-loop)
        self._span = self.N * cfg.stride

        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(OBS_DIM,), dtype=np.float32
        )

    # ------------------------------------------------------------------ #
    def _row_state(self, idx: int, perm_cex: float, perm_dex: float) -> MarketState:
        r = self.market.iloc[idx]
        return MarketState(
            mid_cex=float(r["mid_cex"]) - perm_cex,
            mid_dex=float(r["mid_dex"]) - perm_dex,
            bid_depth_cex=float(r["bid_depth_cex"]),
            bid_depth_dex=float(r["bid_depth_dex"]),
            spread_cex=float(r["spread_cex"]),
            spread_dex=float(r["spread_dex"]),
        )

    def _liquidity_cex_ratio(self, idx: int) -> float:
        r = self.market.iloc[idx]
        b_cex, b_dex = float(r["bid_depth_cex"]), float(r["bid_depth_dex"])
        denom = b_cex + b_dex
        return 0.5 if denom <= 0 else b_cex / denom

    def _obs(self, idx: int) -> np.ndarray:
        f = self.features.iloc[idx]
        time_remaining = (self.N - self._k) / self.N
        inv_frac = self._inventory / self.cfg.ac_params.total_quantity
        ac_planned = self.traj.trades[self._k] if self._k < self.N else 0.0
        ac_planned_frac = ac_planned / self.cfg.ac_params.total_quantity
        vals = {
            "time_remaining_frac": time_remaining,
            "inventory_frac": inv_frac,
            "ac_planned_frac": ac_planned_frac,
            "spread_bps_cex": f.get("spread_bps_cex", 0.0),
            "spread_bps_dex": f.get("spread_bps_dex", 0.0),
            "imb_cex": f.get("imb_cex", 0.0),
            "imb_dex": f.get("imb_dex", 0.0),
            "basis_bps": f.get("basis_bps", 0.0),
            "cex_bid_depth_share": f.get("cex_bid_depth_share", 0.5),
            "rv_cex_bps": f.get("rv_cex_bps", 0.0),
            "rv_dex_bps": f.get("rv_dex_bps", 0.0),
            "xgb_signal": float(self.signal[idx]) if idx < len(self.signal) else 0.0,
        }
        return np.array([vals[k] for k in _OBS_KEYS], dtype=np.float32)

    # ------------------------------------------------------------------ #
    def reset(self, *, seed: int | None = None, options: dict | None = None):
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        hi = len(self.market) - self._span - 1
        if hi <= 1:
            raise ValueError("데이터가 에피소드 한 판보다 짧다. n_steps 를 늘려라.")
        self._start = int(self._rng.integers(0, hi))
        self._k = 0
        self._inventory = float(self.cfg.ac_params.total_quantity)
        self._perm_cex = 0.0
        self._perm_dex = 0.0
        self._arrival = float(self.market.iloc[self._start]["mid_cex"])
        self._rl_cost = 0.0        # 누적 실현비용(price*qty)
        self._twap_cost = 0.0
        return self._obs(self._start), {}

    def _twap_slice_cost(self, idx: int, state: MarketState) -> float:
        """같은 시장 상태에서 TWAP 가 이 슬라이스를 집행했을 때의 비용(bps).

        TWAP = 매 슬라이스 total/N 을 유동성 비례로 CEX/DEX 분할.
        """
        q = self.cfg.ac_params.total_quantity / self.N
        q = min(q, max(self._inventory, 0.0)) if self._k == self.N - 1 else q
        ratio = self._liquidity_cex_ratio(idx)
        res = execute_step(state, q * ratio, q * (1 - ratio), self.cfg.impact)
        return cost_to_bps(res.cost_vs_arrival, self._arrival, self.cfg.ac_params.total_quantity)

    def step(self, action):
        idx = self._start + self._k * self.cfg.stride
        ac_qty = float(self.traj.trades[self._k])

        # 마지막 슬라이스는 잔량을 강제 청산한다.
        last = self._k == self.N - 1

        liq_ratio = self._liquidity_cex_ratio(idx)
        qty, cex_ratio = map_action(
            float(action[0]), float(action[1]),
            ac_qty=ac_qty, remaining=self._inventory,
            stage=self.cfg.stage, liquidity_cex_ratio=liq_ratio,
        )
        if last:
            qty = self._inventory   # 남기지 않는다

        state = self._row_state(idx, self._perm_cex, self._perm_dex)

        # TWAP counterfactual (상대 보상용) — RL 집행 전에 같은 상태에서 측정.
        twap_bps = self._twap_slice_cost(idx, state)

        res = execute_step(state, qty * cex_ratio, qty * (1 - cex_ratio), self.cfg.impact)
        rl_bps = cost_to_bps(res.cost_vs_arrival, self._arrival, self.cfg.ac_params.total_quantity)

        # permanent impact 이월
        self._perm_cex += res.perm_shift_cex
        self._perm_dex += res.perm_shift_dex
        self._inventory = max(0.0, self._inventory - qty)

        self._rl_cost += res.cost_vs_arrival
        self._twap_cost += twap_bps * self._arrival * self.cfg.ac_params.total_quantity / 1e4

        # --- 보상 ---
        if self.cfg.reward_mode == "relative_to_twap":
            reward = twap_bps - rl_bps         # TWAP 보다 싸게 집행하면 +
        else:
            reward = -rl_bps

        self._k += 1
        terminated = self._k >= self.N
        truncated = False

        if terminated and self._inventory > 1e-9:
            pen = terminal_penalty_bps(
                self._inventory, self.cfg.ac_params.total_quantity, self.cfg.terminal_penalty_bps
            )
            reward -= pen

        next_idx = min(self._start + self._k * self.cfg.stride, len(self.market) - 1)
        obs = self._obs(next_idx)
        info = {
            "rl_cost_bps_cum": cost_to_bps(self._rl_cost, self._arrival, self.cfg.ac_params.total_quantity),
            "twap_cost_bps_cum": cost_to_bps(self._twap_cost, self._arrival, self.cfg.ac_params.total_quantity),
            "inventory": self._inventory,
            "cex_ratio": cex_ratio,
            "qty": qty,
        }
        return obs, float(reward), terminated, truncated, info
