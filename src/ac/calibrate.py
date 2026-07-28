"""AC 파라미터를 데이터에서 추정한다.

주의: 여기 추정치는 AC baseline 을 그릴 '눈금'일 뿐이다. 실제 집행비용은
simulator 의 비선형 impact 로 측정한다. 두 개를 섞지 않는다.

- sigma  : mid 로그수익률의 초당 표준편차를 price 단위로 환산.
- eta    : 단위 체결속도당 가격충격. trade size 와 즉시 mid 이동의 선형회귀 기울기.
- gamma  : 영구 충격. 여기서는 0(비교에서 제외)이 기본. 필요 시 별도 추정.
- epsilon: half-spread + taker fee 근사.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .model import ACParams


def estimate_sigma(mid: pd.Series, dt_seconds: float) -> float:
    """mid 시계열에서 초당 가격 변동성(price/sqrt(sec))을 추정한다."""
    mid = pd.Series(mid).astype(float).dropna()
    if len(mid) < 3:
        raise ValueError("need >=3 mid points to estimate sigma")
    log_ret = np.diff(np.log(mid.to_numpy()))
    sigma_ret_per_step = float(np.std(log_ret, ddof=1))
    sigma_ret_per_sec = sigma_ret_per_step / np.sqrt(dt_seconds)
    # return 변동성 -> price 변동성: 최근 가격 수준을 곱한다.
    return sigma_ret_per_sec * float(mid.iloc[-1])


def estimate_eta(trade_size: pd.Series, mid_impact: pd.Series, tau: float) -> float:
    """temporary impact eta 를 선형회귀로 추정한다.

    mid_impact ~ eta * (trade_size / tau) 를 원점통과 최소제곱으로 적합.
    데이터가 부족하면 작은 양수를 돌려준다(파이프라인이 멈추지 않게).
    """
    v = (pd.Series(trade_size).astype(float) / tau).to_numpy()
    y = pd.Series(mid_impact).astype(float).to_numpy()
    mask = np.isfinite(v) & np.isfinite(y) & (v > 0)
    if mask.sum() < 5:
        return 1e-6
    v, y = v[mask], y[mask]
    eta = float(np.sum(v * y) / np.sum(v * v))
    return max(eta, 1e-9)


def calibrate_from_frame(
    df: pd.DataFrame,
    *,
    total_quantity: float,
    horizon_seconds: float,
    n_slices: int,
    lam: float,
    dt_seconds: float,
    mid_col: str = "mid_cex",
    trade_size_col: str | None = None,
    impact_col: str | None = None,
    fee_bps: float = 1.0,
) -> ACParams:
    """정규화된 시계열 프레임에서 ACParams 를 만든다.

    trade_size_col/impact_col 이 없으면 eta 는 스프레드 기반 보수값으로 대체한다.
    """
    tau = horizon_seconds / n_slices
    sigma = estimate_sigma(df[mid_col], dt_seconds)

    if trade_size_col and impact_col and trade_size_col in df and impact_col in df:
        eta = estimate_eta(df[trade_size_col], df[impact_col], tau)
    else:
        # fallback: half-spread 를 단위체결(총량/N)에 대한 충격으로 근사.
        mid = float(pd.Series(df[mid_col]).astype(float).iloc[-1])
        half_spread = 0.5 * mid * (fee_bps / 1e4)
        unit_v = (total_quantity / n_slices) / tau
        eta = half_spread / max(unit_v, 1e-9)

    epsilon = float(pd.Series(df[mid_col]).astype(float).iloc[-1]) * (fee_bps / 1e4)

    return ACParams(
        total_quantity=total_quantity,
        horizon_seconds=horizon_seconds,
        n_slices=n_slices,
        sigma=sigma,
        eta=eta,
        gamma=0.0,
        epsilon=epsilon,
        lam=lam,
    )
