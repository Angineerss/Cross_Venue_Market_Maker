"""Almgren-Chriss optimal execution baseline (open-loop control).

This is the *baseline trajectory* the RL agent tilts around. It solves the
classic AC linear-impact problem in discrete time and returns the number of
units to trade in each slice.

Design notes (matching the research write-up):

  * Permanent impact is LINEAR here (gamma). For a fixed total X the total
    permanent-impact cost is (1/2) * gamma * X^2 — independent of the
    trajectory — so it is a constant and does NOT affect the optimal path.
    We therefore optimise temporary impact + variance only. (When the RL
    layer introduces NON-linear impact via the fill simulator, permanent
    impact is no longer path-independent; that non-linearity lives in the
    simulator/reward, never in this closed-form baseline. Keep the layers
    separate.)

  * Temporary impact is linear in the trade rate (eta).

  * risk_aversion (lambda) = 0  ->  kappa -> 0  ->  linear inventory  ->  TWAP.
  * risk_aversion large        ->  front-loaded (fast early) liquidation.
  * Variance of shortfall ~ sum_k ( x_k^2 * sigma^2 * tau ), i.e. proportional
    to remaining-inventory^2 * volatility^2 * time-step.
"""

from __future__ import annotations

import numpy as np


class AlmgrenChrissScheduler:
    def __init__(
        self,
        total_qty: float,
        horizon_sec: float,
        risk_aversion: float,
        permanent_impact: float,
        temporary_impact: float,
        volatility: float,
        n_slices: int,
    ) -> None:
        self.X = float(total_qty)
        self.T = float(horizon_sec)
        self.lam = float(risk_aversion)
        self.gamma = float(permanent_impact)
        self.eta = float(temporary_impact)
        self.sigma = float(volatility)
        self.N = max(int(n_slices), 1)
        self.tau = self.T / self.N

        self._holdings = self._solve_holdings()      # x_0 .. x_N  (x_0 = X, x_N = 0)
        self.trajectory = self._holdings_to_trades()  # n_1 .. n_N  (sum = X)

    # ------------------------------------------------------------------
    def _kappa(self) -> float:
        """Discrete AC decay rate kappa. Returns 0 for the risk-neutral case."""
        if self.lam <= 0 or self.eta <= 0 or self.sigma <= 0:
            return 0.0
        # adjusted temporary impact (Almgren-Chriss 2000, eq. for eta_tilde)
        eta_tilde = self.eta * (1.0 - (self.gamma * self.tau) / (2.0 * self.eta))
        eta_tilde = max(eta_tilde, 1e-12)
        kappa_tilde_sq = (self.lam * self.sigma**2) / eta_tilde
        # cosh(kappa * tau) = 1 + kappa_tilde^2 * tau^2 / 2
        cosh_arg = 1.0 + 0.5 * kappa_tilde_sq * self.tau**2
        cosh_arg = min(cosh_arg, 1e6)
        kappa = np.arccosh(cosh_arg) / self.tau
        return float(kappa)

    def _solve_holdings(self) -> np.ndarray:
        kappa = self._kappa()
        j = np.arange(self.N + 1)          # 0 .. N
        t = j * self.tau
        if kappa <= 1e-12:
            # risk-neutral -> linear inventory -> TWAP
            x = self.X * (1.0 - t / self.T)
        else:
            x = self.X * np.sinh(kappa * (self.T - t)) / np.sinh(kappa * self.T)
        x[0] = self.X
        x[-1] = 0.0
        return x

    def _holdings_to_trades(self) -> np.ndarray:
        # n_k = x_{k-1} - x_k  (units sold in slice k)
        trades = -np.diff(self._holdings)
        trades = np.clip(trades, 0.0, None)
        # renormalise to hit X exactly despite float error
        s = trades.sum()
        if s > 0:
            trades *= self.X / s
        return trades

    # ------------------------------------------------------------------
    @property
    def holdings(self) -> np.ndarray:
        return self._holdings

    def slice_qty(self, k: int) -> float:
        """Baseline units to execute in slice k (0-indexed)."""
        if 0 <= k < self.N:
            return float(self.trajectory[k])
        return 0.0

    def slice_fraction(self, k: int) -> float:
        """Baseline fraction of the total order for slice k."""
        return self.slice_qty(k) / self.X if self.X > 0 else 0.0

    def expected_permanent_cost(self) -> float:
        """Path-independent permanent-impact cost = 1/2 * gamma * X^2."""
        return 0.5 * self.gamma * self.X**2

    def is_twap(self) -> bool:
        return self._kappa() <= 1e-12
