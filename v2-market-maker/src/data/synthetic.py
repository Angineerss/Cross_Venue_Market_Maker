"""합성 cross-venue 데이터 생성기.

실데이터 수집(Binance/Hyperliquid) 연결 전에 파이프라인 전체를 돌려보기 위한
'현실을 흉내낸' 데이터다. 실데이터로 교체해도 나머지 코드는 그대로 동작하도록
schema.CANONICAL_COLUMNS 를 따른다.

이 생성기가 일부러 심는 구조(= 연구 가설):
  1. DEX(Hyperliquid) mid 는 CEX(Binance) mid 를 lag 를 두고 따라간다 (latency mismatch).
  2. DEX 는 CEX 대비 spread 가 넓고 depth 가 얕다 (얇은 유동성).
  3. 변동성 regime 이 시간에 따라 바뀐다 (AC 의 '고정 sigma' 가정이 깨지는 지점).

주의: 이 데이터에는 '내 주문에 대한 시장의 반응'이 들어있지 않다. adverse selection
반응은 simulator 가 주문 시점에 별도로 생성한다. 합성 데이터는 배경 시장일 뿐이다.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .schema import CANONICAL_COLUMNS


def generate_cross_venue(
    n_steps: int = 3000,
    dt_seconds: float = 1.0,
    start_price: float = 60_000.0,
    *,
    base_vol_bps: float = 3.0,        # 스텝당 기본 변동성(bps)
    dex_lag_steps: int = 2,           # DEX 가 CEX 를 따라가는 지연
    dex_spread_mult: float = 3.0,     # DEX spread 는 CEX 의 몇 배
    cex_depth: float = 50.0,          # CEX top-5 누적 depth (수량)
    dex_depth: float = 8.0,           # DEX top-5 누적 depth (수량)
    seed: int = 42,
) -> pd.DataFrame:
    """합성 cross-venue 시계열을 CANONICAL_COLUMNS 프레임으로 만든다."""
    rng = np.random.default_rng(seed)

    # --- 변동성 regime: 저변동 -> 고변동 -> 저변동 이 반복되게 만든다 ---
    regime = 1.0 + 0.8 * np.sin(np.linspace(0, 6 * np.pi, n_steps)) ** 2
    step_sigma = base_vol_bps / 1e4 * regime          # 스텝별 return 변동성
    shocks = rng.standard_normal(n_steps) * step_sigma
    log_mid_cex = np.log(start_price) + np.cumsum(shocks)
    mid_cex = np.exp(log_mid_cex)

    # --- DEX mid: CEX 를 lag 만큼 지연 추종 + 자체 노이즈(basis) ---
    lag = np.empty_like(mid_cex)
    lag[:dex_lag_steps] = mid_cex[0]
    lag[dex_lag_steps:] = mid_cex[:-dex_lag_steps]
    basis_noise = rng.standard_normal(n_steps) * (base_vol_bps / 1e4) * 0.5
    mid_dex = lag * (1.0 + basis_noise)

    # --- spread / depth ---
    spread_cex = mid_cex * (0.5 / 1e4) * (0.7 + 0.6 * regime)     # ~0.5bps 기준
    spread_dex = spread_cex * dex_spread_mult
    # depth 는 변동성이 높을 때 얕아진다 (regime 과 음의 상관)
    bid_depth_cex = cex_depth * (1.3 - 0.3 * regime) * (0.8 + 0.4 * rng.random(n_steps))
    ask_depth_cex = cex_depth * (1.3 - 0.3 * regime) * (0.8 + 0.4 * rng.random(n_steps))
    bid_depth_dex = dex_depth * (1.3 - 0.4 * regime) * (0.8 + 0.4 * rng.random(n_steps))
    ask_depth_dex = dex_depth * (1.3 - 0.4 * regime) * (0.8 + 0.4 * rng.random(n_steps))

    # --- 체결량 ---
    trade_vol_cex = np.abs(rng.standard_normal(n_steps)) * cex_depth * 0.1
    trade_vol_dex = np.abs(rng.standard_normal(n_steps)) * dex_depth * 0.1

    ts_ms = (np.arange(n_steps) * dt_seconds * 1000).astype(np.int64)

    df = pd.DataFrame(
        {
            "ts_ms": ts_ms,
            "mid_cex": mid_cex,
            "best_bid_cex": mid_cex - 0.5 * spread_cex,
            "best_ask_cex": mid_cex + 0.5 * spread_cex,
            "spread_cex": spread_cex,
            "bid_depth_cex": bid_depth_cex,
            "ask_depth_cex": ask_depth_cex,
            "trade_vol_cex": trade_vol_cex,
            "mid_dex": mid_dex,
            "best_bid_dex": mid_dex - 0.5 * spread_dex,
            "best_ask_dex": mid_dex + 0.5 * spread_dex,
            "spread_dex": spread_dex,
            "bid_depth_dex": bid_depth_dex,
            "ask_depth_dex": ask_depth_dex,
            "trade_vol_dex": trade_vol_dex,
        }
    )
    return df[CANONICAL_COLUMNS]
