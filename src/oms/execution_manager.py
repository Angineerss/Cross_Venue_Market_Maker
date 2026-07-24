"""ExecutionManager — drives AC baseline + RL residual against live/paper OMS.

Per aligned state it:
  1. reads the AC baseline slice qty for the current step,
  2. asks the RL model (if any) for a bounded residual [speed, routing],
  3. splits the child order across venues,
  4. places orders (live) or simulates them (paper).

NOTE: the observation vector built here mirrors CrossVenueExecutionEnv._obs
in layout. Keep the two in sync — if you change the env's features, change
this builder too (a shared feature builder is the natural refactor).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from loguru import logger

from src.types import AlignedMarketState, Side


@dataclass
class SliceExecution:
    binance_exec_qty: float = 0.0
    hyperliquid_exec_qty: float = 0.0
    step: int = 0


class ExecutionManager:
    def __init__(
        self,
        binance_oms,
        hyperliquid_oms,
        ac_scheduler,
        binance_symbol: str,
        hyperliquid_coin: str,
        side: Side,
        rl_model=None,
        paper_trading: bool = True,
        residual_bound: float = 0.15,
    ) -> None:
        self.bn = binance_oms
        self.hl = hyperliquid_oms
        self.ac = ac_scheduler
        self.binance_symbol = binance_symbol
        self.hyperliquid_coin = hyperliquid_coin
        self.side = side
        self.rl_model = rl_model
        self.paper_trading = paper_trading
        self.residual_bound = residual_bound

        self.total_qty = ac_scheduler.X
        self.remaining = ac_scheduler.X
        self.k = 0

    @property
    def progress(self) -> float:
        return 1.0 - self.remaining / self.total_qty if self.total_qty > 0 else 1.0

    def is_complete(self) -> bool:
        return self.remaining <= 1e-9 or self.k >= self.ac.N

    def _residual(self, state: AlignedMarketState) -> tuple[float, float]:
        if self.rl_model is None:
            return 0.0, 0.0
        try:
            dim = int(self.rl_model.observation_space.shape[0])
        except Exception:
            dim = 32
        obs = np.zeros(dim, dtype=np.float32)
        feats = [
            1.0 - self.k / self.ac.N,
            self.remaining / self.total_qty,
            self.ac.slice_fraction(self.k),
            self.ac.sigma,
            state.cross_venue_spread_bps / 10.0,
            state.hl_spread_bps / 10.0,
            np.tanh(state.hl_bid_depth / 20.0),
            np.tanh(state.binance_bid_depth / 20.0),
            np.tanh(state.binance_large_print_btc / 5.0),
        ]
        obs[: min(len(feats), dim)] = np.asarray(feats[: dim], dtype=np.float32)
        action, _ = self.rl_model.predict(obs, deterministic=True)
        return float(action[0]), float(action[1])

    async def execute_slice(self, state: AlignedMarketState) -> SliceExecution:
        ac_qty = self.ac.slice_qty(self.k)
        speed_res, route_res = self._residual(state)
        child_qty = max(ac_qty * (1.0 + self.residual_bound * speed_res), 0.0)
        if self.k >= self.ac.N - 1:
            child_qty = self.remaining
        child_qty = min(child_qty, self.remaining)

        total_depth = state.hl_bid_depth + state.binance_bid_depth
        base_hl = float(np.clip(state.hl_bid_depth / total_depth, 0.1, 0.9)) if total_depth > 0 else 0.5
        hl_frac = float(np.clip(base_hl + self.residual_bound * route_res, 0.0, 1.0))
        hl_qty = child_qty * hl_frac
        bn_qty = child_qty - hl_qty

        if not self.paper_trading and child_qty > 1e-9:
            await self._place_live(bn_qty, hl_qty)
        else:
            logger.debug(f"[paper] step {self.k}: BN={bn_qty:.6f} HL={hl_qty:.6f}")

        self.remaining = max(self.remaining - child_qty, 0.0)
        self.k += 1
        return SliceExecution(binance_exec_qty=bn_qty, hyperliquid_exec_qty=hl_qty, step=self.k - 1)

    async def _place_live(self, bn_qty: float, hl_qty: float) -> None:
        if bn_qty > 1e-6 and self.bn.is_configured:
            try:
                await self.bn.place_market_order(self.binance_symbol, self.side, bn_qty)
            except Exception as e:  # pragma: no cover
                logger.error(f"Binance order failed: {e}")
        if hl_qty > 1e-6 and self.hl.is_configured:
            try:
                await self.hl.place_market_order(self.hyperliquid_coin, self.side, hl_qty)
            except Exception as e:  # pragma: no cover
                logger.error(f"Hyperliquid order failed: {e}")

    async def close(self) -> None:
        await self.bn.close()
        await self.hl.close()
