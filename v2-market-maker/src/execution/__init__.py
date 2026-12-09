"""주문 집행 어댑터.

Latency / toxic flow 방어 원칙:
  - market 주문 없음
  - Maker 지정가(post-only)만 허용
  - 의사결정 시점 대비 슬리피지 캡 초과 시 제출 자체를 스킵
"""

from .guard import ExecutionGuard, GuardConfig
from .mock import MockAdapter
from .pricing import adverse_slippage_bps, maker_limit_price
from .types import OrderDecision, OrderIntent, Quote, Side

__all__ = [
    "ExecutionGuard",
    "GuardConfig",
    "MockAdapter",
    "OrderDecision",
    "OrderIntent",
    "Quote",
    "Side",
    "adverse_slippage_bps",
    "maker_limit_price",
]
