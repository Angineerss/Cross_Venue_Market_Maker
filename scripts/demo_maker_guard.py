"""Maker 지정가 + 슬리피지 캡 Guard 를 손으로 돌려보는 데모.

실행:  python scripts/demo_maker_guard.py

시나리오:
  1) 정상: 가격이 거의 안 움직임 -> Maker 지정가 준비
  2) 캡 초과: CEX 체결 후 DEX mid 가 급락 -> 주문 스킵
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import load_config
from src.execution import (
    ExecutionGuard,
    GuardConfig,
    MockAdapter,
    OrderIntent,
    Quote,
    Side,
)


def show(title: str, decision) -> None:
    print("=" * 70)
    print(title)
    print("=" * 70)
    print(f"  accepted : {decision.accepted}")
    print(f"  reason   : {decision.reject_reason}")
    print(f"  detail   : {decision.detail}")
    if decision.prepared is not None:
        p = decision.prepared
        print(f"  limit    : {p.limit_price}")
        print(f"  post_only: {p.post_only}")
        print(f"  adverse  : {p.adverse_slippage_bps:.3f} bps")
        print(f"  ref      : {p.reference_price}")
    print()


def main() -> None:
    conf = load_config()
    guard = ExecutionGuard(GuardConfig.from_config(conf))
    adapter = MockAdapter(guard=guard, dry_run=True)

    # 의사결정 시점 mid = 100_000
    reference = 100_000.0

    # 시나리오 1: 거의 그대로
    q_ok = Quote(best_bid=99_995.0, best_ask=100_005.0, tick_size=0.1)
    intent = OrderIntent(
        venue="hyperliquid",
        symbol="BTC",
        side=Side.SELL,
        size=0.5,
        reference_price=reference,
    )
    show("시나리오 1) 정상: Maker ask 에 지정가", adapter.submit(intent, q_ok))

    # 시나리오 2: mid 가 캡(5bps) 이상으로 하락
    # 5bps of 100000 = 50. mid <= 99950 이면 거부.
    q_toxic = Quote(best_bid=99_900.0, best_ask=99_910.0, tick_size=0.1)
    show(
        "시나리오 2) toxic move: 슬리피지 캡 초과로 스킵",
        adapter.submit(intent, q_toxic),
    )

    print(f"history entries: {len(adapter.history)}")
    print(f"app_env={conf['app_env']}, adapter={conf['execution']['adapter']}")


if __name__ == "__main__":
    main()
