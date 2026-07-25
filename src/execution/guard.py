"""주문 제출 직전 안전장치.

역할:
  1) market 주문 자체를 타입 수준에서 받지 않는다 (OrderIntent 에 가격 타입이 없음).
  2) 현재 Quote 로 Maker 지정가를 붙인다.
  3) reference_price 대비 adverse slippage 가 캡을 넘으면 제출하지 않는다.

이 모듈은 네트워크를 치지 않는다. '낼지 말지'와 '얼마에 낼지'만 결정한다.
"""

from __future__ import annotations

from dataclasses import dataclass

from .pricing import adverse_slippage_bps, maker_limit_price, within_slippage_cap
from .types import (
    OrderDecision,
    OrderIntent,
    PreparedOrder,
    Quote,
    RejectReason,
)


@dataclass(frozen=True)
class GuardConfig:
    """configs/default.yaml 의 execution.* 에서 읽어 채운다."""

    slippage_cap_bps: float = 5.0
    maker_offset_ticks: int = 0
    post_only: bool = True
    # order_style 은 현재 maker_limit 만 허용. 다른 값이 오면 거부한다.
    order_style: str = "maker_limit"

    @classmethod
    def from_config(cls, config: dict) -> "GuardConfig":
        exe = config.get("execution", {})
        return cls(
            slippage_cap_bps=float(exe.get("slippage_cap_bps", 5.0)),
            maker_offset_ticks=int(exe.get("maker_offset_ticks", 0)),
            post_only=bool(exe.get("post_only", True)),
            order_style=str(exe.get("order_style", "maker_limit")),
        )


class ExecutionGuard:
    def __init__(self, config: GuardConfig):
        self.config = config

    def prepare(self, intent: OrderIntent, quote: Quote) -> OrderDecision:
        if self.config.order_style != "maker_limit":
            return OrderDecision(
                accepted=False,
                prepared=None,
                reject_reason=RejectReason.MARKET_ORDER_FORBIDDEN,
                detail=f"order_style={self.config.order_style!r} is not allowed",
            )

        if intent.size <= 0:
            return OrderDecision(
                accepted=False,
                prepared=None,
                reject_reason=RejectReason.NON_POSITIVE_SIZE,
                detail=f"size={intent.size}",
            )

        mid = quote.mid
        if mid is None:
            return OrderDecision(
                accepted=False,
                prepared=None,
                reject_reason=RejectReason.INVALID_QUOTE,
                detail="quote mid is None (empty or crossed book)",
            )

        reference = intent.reference_price if intent.reference_price is not None else mid

        try:
            adverse = adverse_slippage_bps(reference, mid, intent.side)
        except ValueError as e:
            return OrderDecision(
                accepted=False,
                prepared=None,
                reject_reason=RejectReason.INVALID_QUOTE,
                detail=str(e),
            )

        if not within_slippage_cap(adverse, self.config.slippage_cap_bps):
            return OrderDecision(
                accepted=False,
                prepared=None,
                reject_reason=RejectReason.SLIPPAGE_CAP,
                detail=(
                    f"adverse={adverse:.3f}bps > cap={self.config.slippage_cap_bps}bps "
                    f"(ref={reference}, mid={mid})"
                ),
            )

        try:
            limit_price = maker_limit_price(
                quote, intent.side, offset_ticks=self.config.maker_offset_ticks
            )
        except ValueError as e:
            return OrderDecision(
                accepted=False,
                prepared=None,
                reject_reason=RejectReason.INVALID_QUOTE,
                detail=str(e),
            )

        prepared = PreparedOrder(
            venue=intent.venue,
            symbol=intent.symbol,
            side=intent.side,
            size=intent.size,
            limit_price=limit_price,
            post_only=self.config.post_only,
            reference_price=reference,
            adverse_slippage_bps=adverse,
        )
        return OrderDecision(
            accepted=True,
            prepared=prepared,
            reject_reason=None,
            detail="ok",
        )
