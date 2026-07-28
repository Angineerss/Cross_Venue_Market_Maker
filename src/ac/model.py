"""Almgren-Chriss (2000) 이산 최적 청산 궤적 (open-loop baseline).

이 모듈이 담당하는 것과 담당하지 않는 것을 분명히 한다.

담당한다:
  - "총 수량 X 를 구간 T, N 스텝으로 어떤 속도로 쪼갤지" = 집행 속도 궤적.
  - risk_aversion(lambda) 이 0 이면 TWAP(등속), 커질수록 초반 집중.

담당하지 않는다:
  - venue 배분 (CEX vs DEX). AC 는 단일 venue 모델이라 이 축의 closed-form 이 없다.
    venue 배분은 RL 이 담당한다 (configs: ac.scope = speed_only).
  - 비선형 market impact. AC 의 closed-form 은 impact 가 선형일 때만 성립한다.
    현실의 멱함수 impact 는 simulator/reward 에서 다룬다.

즉 이 궤적은 "기준점"일 뿐이며, RL 은 여기서의 상대 편차를 학습한다.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ACParams:
    """Almgren-Chriss 파라미터.

    단위 규약(중요):
      - price 단위는 '호가 단위'(예: USDT). return 단위가 아니다.
      - sigma: 1초당 가격 변동성 (price/sqrt(sec)). calibrate 에서 추정한다.
      - eta: temporary impact 계수. 단위체결속도(수량/초)당 불리한 가격 이동(price).
      - gamma: permanent impact 계수. 단위수량당 영구 가격 이동(price).
      - epsilon: 스프레드성 고정비용(price/수량). half-spread + 수수료.
      - lam(lambda): 위험회피계수. 0 이면 TWAP.
    """

    total_quantity: float          # X, 청산할 총 수량 (>0)
    horizon_seconds: float         # T, 총 집행 구간
    n_slices: int                  # N, 스텝 수
    sigma: float                   # 가격 변동성 (price / sqrt(sec))
    eta: float                     # temporary impact
    gamma: float = 0.0             # permanent impact (기본 0: 비교에서 제외)
    epsilon: float = 0.0           # 고정 스프레드성 비용
    lam: float = 0.0               # risk aversion

    @property
    def tau(self) -> float:
        return self.horizon_seconds / self.n_slices

    def validate(self) -> None:
        if self.total_quantity <= 0:
            raise ValueError("total_quantity must be > 0")
        if self.horizon_seconds <= 0 or self.n_slices < 1:
            raise ValueError("horizon_seconds>0, n_slices>=1 required")
        if self.eta <= 0:
            raise ValueError("eta(temporary impact) must be > 0")
        if self.sigma < 0 or self.lam < 0:
            raise ValueError("sigma, lam must be >= 0")


@dataclass(frozen=True)
class ACTrajectory:
    """AC 최적 궤적 결과.

    holdings[k]  : 스텝 k 시작 시점의 잔여 보유량 (holdings[0]=X, holdings[N]=0)
    trades[k]    : 스텝 k 에서 매도한 수량 (n_k = holdings[k-1]-holdings[k]), 길이 N
    times[k]     : 각 스텝 경계 시각, 길이 N+1
    kappa        : 궤적의 곡률 (0 이면 TWAP)
    """

    holdings: np.ndarray
    trades: np.ndarray
    times: np.ndarray
    kappa: float


def _kappa(params: ACParams) -> float:
    """이산 AC 곡률 kappa 계산.

    eta_tilde = eta - 0.5*gamma*tau  (permanent impact 의 이산 보정항)
    cosh(kappa*tau) = 1 + 0.5 * (lam * sigma^2 / eta_tilde) * tau^2
    lam=0 이면 kappa=0 (TWAP).
    """
    tau = params.tau
    eta_tilde = params.eta - 0.5 * params.gamma * tau
    if eta_tilde <= 0:
        # permanent impact 이 과도하게 크면 이산 모델이 깨진다. 안전하게 eta 로 되돌린다.
        eta_tilde = params.eta
    if params.lam == 0.0 or params.sigma == 0.0:
        return 0.0
    kappa_tilde_sq = params.lam * params.sigma**2 / eta_tilde
    cosh_arg = 1.0 + 0.5 * kappa_tilde_sq * tau**2
    # arccosh 는 x>=1 에서 정의. 수치적으로 1 미만이면 0 으로 처리.
    if cosh_arg <= 1.0:
        return 0.0
    return float(np.arccosh(cosh_arg) / tau)


def optimal_trajectory(params: ACParams) -> ACTrajectory:
    """AC 최적 청산 궤적을 계산한다.

    lam=0 : x_j = X (1 - t_j/T)  등속(TWAP)
    lam>0 : x_j = X * sinh(kappa (T - t_j)) / sinh(kappa T)  초반 집중
    """
    params.validate()
    X, T, N = params.total_quantity, params.horizon_seconds, params.n_slices
    tau = params.tau
    times = np.arange(N + 1) * tau
    kappa = _kappa(params)

    if kappa == 0.0:
        holdings = X * (1.0 - times / T)
    else:
        holdings = X * np.sinh(kappa * (T - times)) / np.sinh(kappa * T)

    holdings[0] = X
    holdings[-1] = 0.0
    trades = -np.diff(holdings)          # n_k = x_{k-1} - x_k >= 0
    trades = np.clip(trades, 0.0, None)  # 수치 오차로 음수가 되는 것 방지
    return ACTrajectory(holdings=holdings, trades=trades, times=times, kappa=kappa)


def twap_trajectory(params: ACParams) -> ACTrajectory:
    """명시적 TWAP(등속) 궤적. lam=0 인 AC 와 같지만 벤치마크로 따로 노출한다."""
    twap = ACParams(
        total_quantity=params.total_quantity,
        horizon_seconds=params.horizon_seconds,
        n_slices=params.n_slices,
        sigma=params.sigma,
        eta=params.eta,
        gamma=params.gamma,
        epsilon=params.epsilon,
        lam=0.0,
    )
    return optimal_trajectory(twap)


def expected_cost(params: ACParams, traj: ACTrajectory) -> float:
    """궤적의 기대 집행비용 E[cost] (arrival price 대비, price*수량 단위).

    E = gamma/2 * X^2                         (permanent, 궤적 무관 상수)
        + epsilon * sum |n_k|                 (스프레드성 고정비용)
        + (eta_tilde/tau) * sum n_k^2         (temporary, 궤적 의존)
    permanent 항이 상수라는 사실이 'include_permanent_impact=false' 의 근거다.
    단, 이 논리는 impact 가 선형일 때만 성립한다.
    """
    tau = params.tau
    eta_tilde = params.eta - 0.5 * params.gamma * tau
    n = traj.trades
    perm = 0.5 * params.gamma * params.total_quantity**2
    fixed = params.epsilon * float(np.sum(np.abs(n)))
    temp = (eta_tilde / tau) * float(np.sum(n**2))
    return perm + fixed + temp


def cost_variance(params: ACParams, traj: ACTrajectory) -> float:
    """집행비용의 분산 V = sigma^2 * tau * sum x_k^2  (미집행 잔량의 변동성 노출).

    잔량(holdings[1:N]) 이 많을수록, sigma 가 클수록, tau 가 클수록 커진다.
    '천천히 팔수록 변동성에 더 노출된다'는 직관이 이 식에 들어 있다.
    """
    tau = params.tau
    # x_0 은 arrival 시점(아직 비용 미발생), x_N=0. 내부 잔량만 변동성에 노출된다.
    inner = traj.holdings[1:-1]
    return params.sigma**2 * tau * float(np.sum(inner**2))


def objective(params: ACParams, traj: ACTrajectory) -> float:
    """AC 목적함수 E + lam * V. RL 보상의 '이론적' 기준이 아니라 baseline 진단용이다."""
    return expected_cost(params, traj) + params.lam * cost_variance(params, traj)
