"""보상 함수.

원칙(리뷰의 핵심 교정 사항):
  - 보상은 simulator 의 '실현 비용'에서 나온다. AC 이론 비용 공식이 아니다.
  - 기본 학습 신호는 TWAP 대비 상대 개선분이다 (configs: rl.reward.mode=relative_to_twap).
    "TWAP 보다 execution cost 가 낮을 때까지 학습"이라는 목표를 그대로 신호로 만든다.
  - 미집행 잔량은 종료 시 시장가 청산 + 페널티로 강하게 처벌한다.
    (안 팔고 버텨서 비용을 숨기는 정책을 막는다.)

단위: 전부 bps of arrival notional. 서로 다른 에피소드/수량을 비교 가능하게 한다.
"""

from __future__ import annotations


def cost_to_bps(cost_price_qty: float, arrival_mid: float, total_qty: float) -> float:
    """(price*수량) 비용을 arrival notional 대비 bps 로 정규화한다."""
    notional = arrival_mid * total_qty
    if notional <= 0:
        return 0.0
    return cost_price_qty / notional * 1e4


def terminal_penalty_bps(remaining_qty: float, total_qty: float, penalty_bps: float) -> float:
    """미집행 잔량 비율에 비례한 종료 페널티(bps). remaining/total 이 클수록 크다."""
    if total_qty <= 0:
        return 0.0
    return penalty_bps * (remaining_qty / total_qty)
