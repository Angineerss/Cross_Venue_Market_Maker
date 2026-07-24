"""CrossVenueExecutionEnv — gymnasium env for closed-loop residual control.

Open-loop / closed-loop split (matches the research design):
  * AC scheduler gives the open-loop baseline trajectory.
  * The PPO agent outputs a bounded RESIDUAL on top of it:
        action[0] = execution-speed residual   (trade faster/slower than AC)
        action[1] = venue-routing tilt          (shift Binance <-> Hyperliquid)
    Both are scaled by `residual_bound` (e.g. +-15%), so the agent can only
    fine-tune the AC anchor, never run away from it. This resolves the earlier
    ambiguity: the config's action_dim=2 IS [speed, routing], expressed as a
    residual.

Two data backends:
  * `market_data` (DataFrame of aligned states)  -> parametric depth fills.
  * `replay` (MarketReplay)                       -> real HL ladder fills.

Reward = negative execution cost in bps of arrival notional
         - AC-style variance penalty on remaining inventory.
Cost = adverse slippage (impact + adverse selection) + fees, vs arrival mid.
"""

from __future__ import annotations

import gymnasium as gym
import numpy as np
import pandas as pd
from gymnasium import spaces

from src.execution.almgren_chriss import AlmgrenChrissScheduler
from src.execution.fill_simulator import (
    FillSimulator,
    VenueFees,
    simulate_depth_fill,
    simulate_ladder_fill,
)
from src.execution.replay import MarketReplay
from src.types import Side


class CrossVenueExecutionEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(
        self,
        market_data: pd.DataFrame | None = None,
        replay: MarketReplay | None = None,
        total_qty: float = 1.0,
        horizon_sec: float = 300.0,
        tick_interval_ms: int = 100,
        residual_bound: float = 0.15,
        obs_dim: int = 32,
        ac_params: dict | None = None,
        alpha_signals=None,
        side: str = "SELL",
        fees: VenueFees | None = None,
        sim_cfg: dict | None = None,
        start_ts_ms: int | None = None,
    ) -> None:
        super().__init__()
        if market_data is None and replay is None:
            raise ValueError("Provide either market_data or replay")

        self.df = market_data.reset_index(drop=True) if market_data is not None else None
        self.replay = replay
        self.total_qty = float(total_qty)
        self.horizon_sec = float(horizon_sec)
        self.tick_ms = int(tick_interval_ms)
        self.residual_bound = float(residual_bound)
        self.obs_dim = int(obs_dim)
        self.side = Side.parse(side)
        self.fees = fees or VenueFees()
        self.sim_cfg = sim_cfg or {}
        self.sim = FillSimulator(self.fees, self.sim_cfg)
        self.alpha_signals = np.asarray(alpha_signals) if alpha_signals is not None else None
        self.start_ts_ms = start_ts_ms

        ac = ac_params or {}
        self.ac_cfg = ac
        self.sigma = float(ac.get("volatility", 0.02))

        self.n_slices = max(int(self.horizon_sec * 1000 / self.tick_ms), 1)
        self.adverse_window_ms = int(self.sim_cfg.get("adverse_window_ms", 1000))
        self.binance_half_spread_bps = float(self.sim_cfg.get("binance_half_spread_bps", 0.5))
        self.binance_top_depth_btc = float(self.sim_cfg.get("binance_top_depth_btc", 5.0))
        # stochastic latency: static latency cannot generate adverse selection.
        self.hl_latency_ms = float(self.sim_cfg.get("hl_latency_ms", 200.0))
        self.hl_latency_sigma = float(self.sim_cfg.get("hl_latency_sigma", 0.3))

        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(self.obs_dim,), dtype=np.float32
        )

        self._build_ac()
        self.reset()

    # ------------------------------------------------------------------
    def _build_ac(self) -> None:
        self.ac = AlmgrenChrissScheduler(
            total_qty=self.total_qty,
            horizon_sec=self.horizon_sec,
            risk_aversion=float(self.ac_cfg.get("risk_aversion", 0.1)),
            permanent_impact=float(self.ac_cfg.get("permanent_impact", 1e-4)),
            temporary_impact=float(self.ac_cfg.get("temporary_impact", 5e-4)),
            volatility=self.sigma,
            n_slices=self.n_slices,
        )

    # ------------------------------------------------------------------
    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        options = options or {}
        start_ts = options.get("start_ts_ms", self.start_ts_ms)

        self.k = 0
        self.remaining = self.total_qty
        self.total_cost = 0.0
        self.total_fees = 0.0
        self.total_shortfall = 0.0
        self.executed_qty = 0.0
        self.levels_touched = 0
        self.unfilled_qty = 0.0

        if self.replay is not None:
            self._ts0 = int(start_ts if start_ts is not None else self.replay.start_ts_ms)
            self.arrival_mid = self.replay.mid_at(self._ts0)
            self.bn_synthetic, self.hl_synthetic = True, False
        else:
            n = len(self.df)
            self._row0 = 0
            if start_ts is not None and "timestamp_ms" in self.df:
                idx = int(np.searchsorted(self.df["timestamp_ms"].to_numpy(), start_ts))
                self._row0 = min(max(idx, 0), max(n - self.n_slices - 1, 0))
            self.arrival_mid = float(self.df.iloc[self._row0]["binance_mid"])
            self.bn_synthetic = bool("bid_px_0" not in self.df.columns)
            self.hl_synthetic = self.bn_synthetic

        self.arrival_notional = max(self.arrival_mid * self.total_qty, 1e-9)
        return self._obs(), self._info()

    # ------------------------------------------------------------------
    def _current_ts(self) -> int:
        return self._ts0 + self.k * self.tick_ms

    def _hl_effective_ts(self, ts: int) -> int:
        """Order lands after a stochastic latency -> we fill on a staler book.

        This is the mechanism behind cross-venue adverse selection: by the time
        our HL order arrives, makers may have cancelled after the CEX print.
        """
        if self.hl_latency_ms <= 0:
            return ts
        draw = float(self.np_random.lognormal(mean=0.0, sigma=self.hl_latency_sigma))
        return int(ts + self.hl_latency_ms * draw)

    def _market_context(self) -> dict:
        """Return per-step market context for obs + fills."""
        if self.replay is not None:
            ts = self._current_ts()
            eff_ts = self._hl_effective_ts(ts)
            hl_book = self.replay.hl_book_at(eff_ts)
            bn_mid, bn_depth = self.replay.binance_book_at(ts, self.side)
            large = self.replay.recent_large_print_btc(eff_ts, self.adverse_window_ms, self.side)
            return {
                "ts": ts,
                "hl_book": hl_book,
                "hl_mid": hl_book.mid,
                "bn_mid": bn_mid or hl_book.mid,
                "hl_depth": hl_book.depth(self.side),
                "bn_depth": bn_depth,
                "cross_spread_bps": 0.0,
                "large_print_btc": large,
                "spread_bps": hl_book.spread_bps,
            }
        row = self.df.iloc[min(self._row0 + self.k, len(self.df) - 1)]
        depth_col = "binance_bid_depth" if self.side is Side.SELL else "binance_ask_depth"
        hl_depth_col = "hl_bid_depth" if self.side is Side.SELL else "hl_ask_depth"
        return {
            "ts": int(row.get("timestamp_ms", self.k)),
            "hl_book": None,
            "hl_mid": float(row["hyperliquid_mid"]),
            "bn_mid": float(row["binance_mid"]),
            "hl_depth": float(row.get(hl_depth_col, 10.0)),
            "bn_depth": float(row.get(depth_col, 20.0)),
            "cross_spread_bps": float(row.get("cross_venue_spread_bps", 0.0)),
            "large_print_btc": float(row.get("binance_large_print_btc", 0.0)),
            "spread_bps": float(row.get("hl_spread_bps", 1.0)),
        }

    # ------------------------------------------------------------------
    def step(self, action):
        action = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        ctx = self._market_context()

        # --- 1. execution speed residual on AC baseline ---
        ac_qty = self.ac.slice_qty(self.k)
        speed_mult = 1.0 + self.residual_bound * float(action[0])
        child_qty = max(ac_qty * speed_mult, 0.0)

        is_last = self.k >= self.n_slices - 1
        if is_last:
            child_qty = self.remaining  # force completion
        child_qty = min(child_qty, self.remaining)

        # --- 2. venue routing tilt around a liquidity-weighted base ---
        base_hl_frac = self._base_hl_fraction(ctx)
        hl_frac = np.clip(base_hl_frac + self.residual_bound * float(action[1]), 0.0, 1.0)
        hl_qty = child_qty * hl_frac
        bn_qty = child_qty - hl_qty

        # --- 3. simulate fills ---
        step_slip = 0.0
        step_fee = 0.0
        # Binance leg (synthetic depth fill)
        if bn_qty > 1e-12:
            bn_fill = simulate_depth_fill(
                top_depth_btc=ctx["bn_depth"],
                ref_mid=ctx["bn_mid"],
                qty=bn_qty,
                venue="binance",
                fee_bps=self.fees.fee_bps("binance"),
                side=self.side,
                half_spread_bps=self.binance_half_spread_bps,
                impact_coef=self.sim.impact_coef,
                impact_exponent=self.sim.impact_exponent,
                depth_multiplier=1.0,
            )
            step_slip += bn_fill.slippage_cost
            step_fee += bn_fill.fee
            self.executed_qty += bn_fill.filled_qty
            self.unfilled_qty += bn_fill.unfilled_qty
            self.levels_touched += bn_fill.levels_touched

        # Hyperliquid leg (real ladder if available) + adverse selection
        if hl_qty > 1e-12:
            depth_mult = self.sim.depth_multiplier("hyperliquid", ctx["hl_depth"], ctx["large_print_btc"])
            if ctx["hl_book"] is not None:
                ladder = ctx["hl_book"].bids if self.side is Side.SELL else ctx["hl_book"].asks
                hl_fill = simulate_ladder_fill(
                    ladder=ladder,
                    qty=hl_qty,
                    ref_mid=ctx["hl_mid"],
                    venue="hyperliquid",
                    fee_bps=self.fees.fee_bps("hyperliquid"),
                    side=self.side,
                    depth_multiplier=depth_mult,
                )
            else:
                hl_fill = simulate_depth_fill(
                    top_depth_btc=ctx["hl_depth"],
                    ref_mid=ctx["hl_mid"],
                    qty=hl_qty,
                    venue="hyperliquid",
                    fee_bps=self.fees.fee_bps("hyperliquid"),
                    side=self.side,
                    half_spread_bps=ctx["spread_bps"] * 0.5,
                    impact_coef=self.sim.impact_coef,
                    impact_exponent=self.sim.impact_exponent,
                    depth_multiplier=depth_mult,
                )
            step_slip += hl_fill.slippage_cost
            step_fee += hl_fill.fee
            self.executed_qty += hl_fill.filled_qty
            self.unfilled_qty += hl_fill.unfilled_qty
            self.levels_touched += hl_fill.levels_touched

        filled = min(child_qty, self.remaining)
        self.remaining = max(self.remaining - filled, 0.0)
        self.total_shortfall += step_slip
        self.total_fees += step_fee
        self.total_cost += step_slip + step_fee

        # --- 4. reward: negative cost in bps + AC variance penalty ---
        step_cost_bps = (step_slip + step_fee) / self.arrival_notional * 1e4
        # variance penalty ~ lambda * sigma^2 * remaining^2 * tau  (AC risk term)
        tau = self.tick_ms / 1000.0
        risk = (
            float(self.ac_cfg.get("risk_aversion", 0.1))
            * self.sigma**2
            * (self.remaining / self.total_qty) ** 2
            * tau
        )
        reward = -step_cost_bps - risk * 1e2

        self.k += 1
        terminated = self.remaining <= 1e-9 or self.k >= self.n_slices
        truncated = False
        return self._obs(), float(reward), bool(terminated), bool(truncated), self._info()

    # ------------------------------------------------------------------
    def _base_hl_fraction(self, ctx: dict) -> float:
        """Liquidity-weighted baseline split (before RL tilt)."""
        total = ctx["hl_depth"] + ctx["bn_depth"]
        if total <= 0:
            return 0.5
        return float(np.clip(ctx["hl_depth"] / total, 0.1, 0.9))

    def _obs(self) -> np.ndarray:
        ctx = self._market_context()
        alpha = 0.0
        if self.alpha_signals is not None:
            idx = min(self._row0 + self.k, len(self.alpha_signals) - 1) if self.df is not None else 0
            if 0 <= idx < len(self.alpha_signals):
                alpha = float(self.alpha_signals[idx])
        feats = [
            1.0 - self.k / self.n_slices,               # time remaining frac
            self.remaining / self.total_qty,            # inventory remaining frac
            self.ac.slice_fraction(self.k),             # AC baseline this slice
            self.sigma,
            ctx["cross_spread_bps"] / 10.0,
            ctx["spread_bps"] / 10.0,
            np.tanh(ctx["hl_depth"] / 20.0),
            np.tanh(ctx["bn_depth"] / 20.0),
            np.tanh(ctx["large_print_btc"] / 5.0),      # adverse-selection intensity
            self._base_hl_fraction(ctx),
            alpha,
            self.total_cost / self.arrival_notional * 1e4,
        ]
        obs = np.zeros(self.obs_dim, dtype=np.float32)
        n = min(len(feats), self.obs_dim)
        obs[:n] = np.asarray(feats[:n], dtype=np.float32)
        return obs

    def _info(self) -> dict:
        return {
            "total_cost": self.total_cost,
            "total_fees": self.total_fees,
            "total_shortfall": self.total_shortfall,
            "executed_qty": self.executed_qty,
            "remaining_qty": self.remaining,
            "unfilled_qty": self.unfilled_qty,
            "levels_touched": self.levels_touched,
            "arrival_mid": self.arrival_mid,
            "bn_synthetic": self.bn_synthetic,
            "hl_synthetic": self.hl_synthetic,
        }
