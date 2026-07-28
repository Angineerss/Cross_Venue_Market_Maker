"""Curriculum + Relative Deviation Mapping.

용어 정리(리뷰): 여기서 하는 것은 학계 용어로 residual policy learning 이다.
RL 이 절대 수량을 처음부터 배우는 게 아니라, AC baseline 궤적에서의 '상대 편차'만
배운다. 그래서 최악의 경우에도 AC 근처에 머문다.

Curriculum: 허용 편차를 좁게 시작해서 단계적으로 넓힌다.
  stage1: AC 에 거의 붙어서(±5%) venue 배분 고정 -> 환경/보상 배선 검증
  stage2: 편차 ±20%, 아직 venue 고정
  stage3: 편차 ±40%, venue 자유 -> cross-venue routing 학습 시작
  stage4: 편차 최대, venue 자유 -> 완전 탐색

action 규약: PPO 는 [-1,1]^2 를 낸다.
  a[0] -> 이번 스텝 수량 = ac_qty * (1 + max_deviation * a0)   (0..remaining 로 clip)
  a[1] -> cex_ratio = (a1+1)/2  (venue_free 일 때만; 아니면 liquidity 비례 고정)
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class CurriculumStage:
    name: str
    max_deviation: float      # AC 대비 허용 상대 편차 (0.05 = ±5%)
    venue_free: bool          # True 면 RL 이 cex_ratio 를 직접 정한다


def stages_from_config(config: dict) -> list[CurriculumStage]:
    raw = config.get("rl", {}).get("curriculum", {}).get("stages", [])
    if not raw:
        # config 가 비면 안전한 기본 커리큘럼.
        return [
            CurriculumStage("stage1", 0.05, False),
            CurriculumStage("stage2", 0.20, False),
            CurriculumStage("stage3", 0.40, True),
            CurriculumStage("stage4", 1.00, True),
        ]
    return [
        CurriculumStage(s["name"], float(s["max_deviation"]), bool(s["venue_free"]))
        for s in raw
    ]


def map_action(
    a0: float,
    a1: float,
    ac_qty: float,
    remaining: float,
    stage: CurriculumStage,
    liquidity_cex_ratio: float,
) -> tuple[float, float]:
    """raw action -> (이번 스텝 매도수량, cex_ratio).

    liquidity_cex_ratio: venue 를 고정할 때 쓰는 '유동성 비례' 기준 배분.
    (venue routing 의 자연스러운 baseline. AC 는 이 축을 정해주지 못한다.)
    """
    a0 = max(-1.0, min(1.0, a0))
    a1 = max(-1.0, min(1.0, a1))

    qty = ac_qty * (1.0 + stage.max_deviation * a0)
    qty = max(0.0, min(qty, remaining))

    if stage.venue_free:
        cex_ratio = 0.5 * (a1 + 1.0)
    else:
        cex_ratio = liquidity_cex_ratio

    return qty, cex_ratio
