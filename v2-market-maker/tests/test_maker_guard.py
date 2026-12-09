"""Guard / pricing 단위 테스트. 네트워크 없음."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.execution.guard import ExecutionGuard, GuardConfig
from src.execution.pricing import adverse_slippage_bps, maker_limit_price
from src.execution.types import OrderIntent, Quote, RejectReason, Side


def test_maker_sell_price_at_ask():
    q = Quote(best_bid=100.0, best_ask=100.2, tick_size=0.1)
    assert maker_limit_price(q, Side.SELL, offset_ticks=0) == 100.2
    assert maker_limit_price(q, Side.SELL, offset_ticks=1) == 100.3


def test_adverse_sell_only_counts_down_moves():
    down = adverse_slippage_bps(100.0, 99.9, Side.SELL)
    assert abs(down - 10.0) < 1e-9  # 10 bps down
    assert adverse_slippage_bps(100.0, 100.1, Side.SELL) == 0.0  # up is not adverse


def test_guard_rejects_when_cap_breached():
    guard = ExecutionGuard(GuardConfig(slippage_cap_bps=5.0))
    intent = OrderIntent(
        venue="binance",
        symbol="BTCUSDT",
        side=Side.SELL,
        size=1.0,
        reference_price=100_000.0,
    )
    # mid = 99940 -> 6 bps adverse > 5
    quote = Quote(best_bid=99_935.0, best_ask=99_945.0, tick_size=0.1)
    decision = guard.prepare(intent, quote)
    assert decision.accepted is False
    assert decision.reject_reason is RejectReason.SLIPPAGE_CAP


def test_guard_accepts_inside_cap():
    guard = ExecutionGuard(GuardConfig(slippage_cap_bps=5.0, maker_offset_ticks=0))
    intent = OrderIntent(
        venue="binance",
        symbol="BTCUSDT",
        side=Side.SELL,
        size=1.0,
        reference_price=100_000.0,
    )
    # mid = 99980 -> 2 bps adverse
    quote = Quote(best_bid=99_975.0, best_ask=99_985.0, tick_size=0.1)
    decision = guard.prepare(intent, quote)
    assert decision.accepted is True
    assert decision.prepared is not None
    assert decision.prepared.limit_price == 99_985.0
    assert decision.prepared.post_only is True


if __name__ == "__main__":
    test_maker_sell_price_at_ask()
    test_adverse_sell_only_counts_down_moves()
    test_guard_rejects_when_cap_breached()
    test_guard_accepts_inside_cap()
    print("all tests passed")
