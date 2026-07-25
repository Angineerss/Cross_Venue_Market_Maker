"""Maker 지정가 계산과 슬리피지(불리한 가격 이동) 측정.

매도(SELL) 기준 직관:
  - Maker 가 되려면 ask 쪽에 주문을 건다 (호가창에 liquidity 를 공급).
  - best_ask 에 붙이거나, offset_ticks 만큼 더 위로 올린다.
  - best_bid 이하로 내려가면 즉시 체결(taker)이 되므로 post-only 가 거부한다.

  - 슬리피지(adverse): 의사결정 시점 reference 보다 현재 mid 가 얼마나 떨어졌는지.
    매도는 가격 하락이 불리하다.
"""

from __future__ import annotations

import math

from .types import Quote, Side


def _tick_index(price: float, tick_size: float, *, toward: str) -> int:
    """가격을 틱 인덱스로 변환. toward 는 'up'(ceil) 또는 'down'(floor)."""
    if tick_size <= 0:
        raise ValueError(f"tick_size must be positive, got {tick_size}")
    # 부동소수 오차로 floor/ceil 이 한 틱 빗나가지 않게 epsilon 을 둔다.
    ratio = price / tick_size
    if toward == "up":
        return math.ceil(ratio - 1e-12)
    if toward == "down":
        return math.floor(ratio + 1e-12)
    raise ValueError(f"toward must be 'up' or 'down', got {toward!r}")


def round_to_tick(price: float, tick_size: float, side: Side) -> float:
    """틱 단위로 반올림. 매도는 올림, 매수는 내림."""
    toward = "up" if side is Side.SELL else "down"
    return _tick_index(price, tick_size, toward=toward) * tick_size


def maker_limit_price(quote: Quote, side: Side, offset_ticks: int = 0) -> float:
    """현재 호가 기준으로 Maker 지정가를 만든다.

    offset_ticks=0 : 매도면 best_ask, 매수면 best_bid 에 붙는다.
    offset_ticks>0 : 더 안쪽(수동적)으로 들어가 fill 확률은 줄고 안전은 늘어난다.
    """
    if quote.mid is None:
        raise ValueError("quote is invalid or crossed; cannot price maker order")
    if offset_ticks < 0:
        raise ValueError("offset_ticks must be >= 0")

    if side is Side.SELL:
        base = _tick_index(quote.best_ask, quote.tick_size, toward="up")
        idx = base + offset_ticks
    else:
        base = _tick_index(quote.best_bid, quote.tick_size, toward="down")
        idx = base - offset_ticks

    # 틱 인덱스 * tick_size 를 그대로 쓰면 100.3 이 100.30000000000001 이 된다.
    # tick_size 의 소수점 자리수만큼 반올림해서 비교/로그가 깔끔하게 보이게 한다.
    decimals = max(0, -int(math.floor(math.log10(quote.tick_size))))
    price = round(idx * quote.tick_size, decimals)

    # post-only 불변조건: 매도 지정가는 best_bid 보다 커야 한다.
    if side is Side.SELL and price <= quote.best_bid:
        raise ValueError(
            f"maker sell price {price} would cross bid {quote.best_bid}"
        )
    if side is Side.BUY and price >= quote.best_ask:
        raise ValueError(
            f"maker buy price {price} would cross ask {quote.best_ask}"
        )
    return price


def adverse_slippage_bps(reference_price: float, current_mid: float, side: Side) -> float:
    """의사결정 시점 대비 현재 mid 의 불리한 이동폭(bps).

    유리한 방향으로 움직였으면 0을 반환한다 (캡 계산에서 음수 슬리피지는 쓰지 않음).
    """
    if reference_price <= 0 or current_mid <= 0:
        raise ValueError("prices must be positive")

    if side is Side.SELL:
        # 매도: 가격이 떨어지면 불리
        raw = (reference_price - current_mid) / reference_price
    else:
        # 매수: 가격이 오르면 불리
        raw = (current_mid - reference_price) / reference_price

    return max(0.0, raw * 10_000.0)


def within_slippage_cap(adverse_bps: float, cap_bps: float) -> bool:
    if cap_bps < 0:
        raise ValueError("cap_bps must be >= 0")
    return adverse_bps <= cap_bps
