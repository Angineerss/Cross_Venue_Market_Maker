"""집행 레이어의 공통 타입.

거래소 SDK 에 의존하지 않는다. mock / Binance / Hyperliquid 어댑터가
같은 타입을 받아서 각자 프로토콜로 번역한다.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Optional


class Side(str, Enum):
    BUY = "buy"
    SELL = "sell"


class RejectReason(str, Enum):
    """주문을 내지 않기로 한 이유. 나중에 로그/리포트에서 집계한다."""

    SLIPPAGE_CAP = "slippage_cap"
    INVALID_QUOTE = "invalid_quote"
    MARKET_ORDER_FORBIDDEN = "market_order_forbidden"
    NON_POSITIVE_SIZE = "non_positive_size"


@dataclass(frozen=True)
class Quote:
    """한 시점의 top-of-book.

    mid 는 파생값이라 저장하지 않고 property 로 계산한다.
    호가가 교차(crossed)하거나 비어 있으면 mid 는 None.
    """

    best_bid: float
    best_ask: float
    tick_size: float
    ts_ms: Optional[int] = None

    @property
    def mid(self) -> Optional[float]:
        if self.best_bid <= 0 or self.best_ask <= 0:
            return None
        if self.best_bid >= self.best_ask:
            return None
        return 0.5 * (self.best_bid + self.best_ask)

    @property
    def spread(self) -> Optional[float]:
        mid = self.mid
        if mid is None:
            return None
        return self.best_ask - self.best_bid


@dataclass(frozen=True)
class OrderIntent:
    """RL/전략이 '이만큼 팔고 싶다'고 낸 의도.

    가격은 여기 넣지 않는다. 가격은 Guard 가 Quote 를 보고 Maker 지정가로 붙인다.
    """

    venue: str
    symbol: str
    side: Side
    size: float
    # 의사결정 시점의 기준가. 슬리피지 캡 비교의 출발점.
    # 보통 그 순간의 mid. 없으면 Guard 가 현재 Quote.mid 로 채운다.
    reference_price: Optional[float] = None


@dataclass(frozen=True)
class PreparedOrder:
    """Guard 를 통과한, 실제로 제출 가능한 지정가 주문."""

    venue: str
    symbol: str
    side: Side
    size: float
    limit_price: float
    post_only: bool
    reference_price: float
    adverse_slippage_bps: float


@dataclass(frozen=True)
class OrderDecision:
    """제출 / 거절 결과. accepted=False 이면 prepared 는 None."""

    accepted: bool
    prepared: Optional[PreparedOrder]
    reject_reason: Optional[RejectReason]
    detail: str = ""
