"""Cross-venue 집행 simulator.

여기가 이 프로젝트에서 가장 중요하고, 가장 틀리기 쉬운 부분이다.
보상은 전부 이 simulator 가 만든 '실현 비용'에서 나온다. AC 의 이론 비용 공식이
아니다. (그걸 보상으로 쓰면 RL 은 AC 를 재현할 뿐 이길 수 없다.)

모델링하는 효과 세 가지:
  1. 비선형 temporary impact: 한 venue 에서 q 를 팔면 실현가는
     mid * (1 - k * (q/depth)^alpha). alpha<1 이면 멱함수(오더북 현실에 가깝다).
  2. permanent impact: 체결은 mid 를 영구히 소폭 끌어내린다(다음 스텝으로 이월).
  3. cross-venue adverse selection (이 연구의 가설):
     CEX 에 큰 매도를 던지면, latency 후 DEX 의 bid depth 가 취소되어 얇아지고
     DEX mid 가 끌려 내려간다. Hyperliquid 의 cancel-우선 구조 + toxic flow 를 흉내낸다.
     -> CEX 에 몰아넣을수록 곧이어 DEX 집행이 불리해지는 trade-off 를 만든다.

★ 정직한 한계(리뷰에서 반드시 인지할 것):
  이건 '반응을 심어 넣은' 축약 모델이다. 과거 데이터 재생만으로는 내 주문에 대한
  MM 의 실제 반응을 재현할 수 없다(counterfactual 문제). adverse_gamma 등 반응
  계수는 반드시 testnet/실측으로 캘리브레이션해야 하며, 그 전의 절대 수치는 신뢰하지 않는다.
  simulator 는 '정책의 상대 비교'용이지 '실집행비용 예측'용이 아니다.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class MarketState:
    """한 스텝의 배경 시장 상태 (합성 또는 실데이터에서 읽어온다)."""

    mid_cex: float
    mid_dex: float
    bid_depth_cex: float      # 매도자가 부딪히는 반대편(bid) 누적 depth
    bid_depth_dex: float
    spread_cex: float
    spread_dex: float


@dataclass(frozen=True)
class ImpactParams:
    """simulator 의 impact / adverse-selection 계수.

    전부 캘리브레이션 대상이다. 아래 기본값은 '그럴듯한 시작점'일 뿐 검증값이 아니다.
    """

    k_temp: float = 0.03          # temporary impact 스케일 (realistic bps 로 튜닝)
    alpha: float = 0.5            # 비선형 지수 (0.5 = 제곱근 법칙)
    perm_frac: float = 0.3        # temporary 중 permanent 로 남는 비율
    # cross-venue adverse selection: CEX 체결이 DEX depth 를 얼마나 취소시키는가
    adverse_gamma: float = 0.6    # DEX bid depth 감소 강도
    adverse_price: float = 8.0    # DEX mid 하락 강도 (bps per unit ratio)
    fee_bps_cex: float = 1.0
    fee_bps_dex: float = 2.5


@dataclass
class FillResult:
    """한 스텝 집행 결과."""

    filled_cex: float
    filled_dex: float
    avg_price_cex: float
    avg_price_dex: float
    perm_shift_cex: float         # 다음 스텝으로 이월할 permanent 하락(price)
    perm_shift_dex: float
    cost_vs_arrival: float        # (arrival_mid - exec_price)*qty 합, 클수록 나쁨(매도)


def _sell_price(mid: float, qty: float, depth: float, p: ImpactParams, fee_bps: float) -> tuple[float, float]:
    """매도 시 평균 체결가와 permanent 하락을 계산한다.

    실현가 = mid * (1 - k*(qty/depth)^alpha) - fee.
    depth 대비 주문이 클수록 비선형으로 나빠진다.
    """
    if qty <= 0:
        return mid, 0.0
    depth = max(depth, 1e-9)
    util = qty / depth
    temp_impact = p.k_temp * (util ** p.alpha)          # 상대 하락폭
    exec_price = mid * (1.0 - temp_impact) * (1.0 - fee_bps / 1e4)
    perm_shift = mid * temp_impact * p.perm_frac        # 영구 하락(price)
    return exec_price, perm_shift


def execute_step(
    state: MarketState,
    qty_cex: float,
    qty_dex: float,
    p: ImpactParams,
) -> FillResult:
    """한 스텝에서 CEX/DEX 에 동시 매도한다. adverse selection 을 반영한다.

    실행 순서(latency 가정): CEX 가 먼저 체결되고, 그 신호가 DEX 에 도달해 DEX 유동성을
    악화시킨 뒤 DEX 가 체결된다. 그래서 같은 스텝이라도 CEX 물량이 DEX 실현가를 깎는다.
    """
    arrival = state.mid_cex  # arrival price 는 CEX mid 로 통일(같은 exposure 가정)

    # --- 1) CEX 체결 ---
    px_cex, perm_cex = _sell_price(
        state.mid_cex, qty_cex, state.bid_depth_cex, p, p.fee_bps_cex
    )

    # --- 2) cross-venue adverse selection: CEX 체결이 DEX 를 악화 ---
    # CEX 매도가 DEX bid depth 대비 얼마나 컸는지로 반응 크기를 정한다.
    cex_pressure = qty_cex / max(state.bid_depth_dex, 1e-9)
    depth_dex_eff = state.bid_depth_dex * max(0.0, 1.0 - p.adverse_gamma * np.tanh(cex_pressure))
    mid_dex_eff = state.mid_dex * (1.0 - p.adverse_price / 1e4 * np.tanh(cex_pressure))

    # --- 3) DEX 체결 (악화된 상태에서) ---
    px_dex, perm_dex = _sell_price(
        mid_dex_eff, qty_dex, depth_dex_eff, p, p.fee_bps_dex
    )

    # --- 비용: arrival 대비 얼마나 못 받았나 (매도라 arrival - exec_price) ---
    cost = 0.0
    if qty_cex > 0:
        cost += (arrival - px_cex) * qty_cex
    if qty_dex > 0:
        cost += (arrival - px_dex) * qty_dex

    return FillResult(
        filled_cex=qty_cex,
        filled_dex=qty_dex,
        avg_price_cex=px_cex,
        avg_price_dex=px_dex,
        perm_shift_cex=perm_cex,
        perm_shift_dex=perm_dex + state.mid_dex - mid_dex_eff,  # adverse 로 인한 하락도 이월
        cost_vs_arrival=cost,
    )
