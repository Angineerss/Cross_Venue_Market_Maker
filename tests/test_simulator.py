"""simulator 의 핵심 성질 검증: 비선형성, cross-venue adverse selection."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.rl.simulator import ImpactParams, MarketState, execute_step


def _state():
    return MarketState(mid_cex=100.0, mid_dex=100.0, bid_depth_cex=50.0,
                       bid_depth_dex=10.0, spread_cex=0.01, spread_dex=0.03)


def test_larger_order_costs_more_per_unit():
    p = ImpactParams()
    small = execute_step(_state(), 1.0, 0.0, p)
    big = execute_step(_state(), 10.0, 0.0, p)
    # 비선형 impact: 물량이 크면 단위당 실현가가 더 나쁘다(낮다).
    assert big.avg_price_cex < small.avg_price_cex


def test_cross_venue_adverse_selection():
    p = ImpactParams()
    s = _state()
    # 같은 DEX 매도량이라도, 동시에 CEX 에 크게 던지면 DEX 실현가가 나빠져야 한다.
    dex_only = execute_step(s, 0.0, 3.0, p)
    with_cex = execute_step(s, 20.0, 3.0, p)
    assert with_cex.avg_price_dex < dex_only.avg_price_dex, \
        "CEX 대량 체결이 DEX 집행을 악화시켜야 한다(toxic flow 가설)"


def test_zero_order_no_cost():
    r = execute_step(_state(), 0.0, 0.0, ImpactParams())
    assert r.cost_vs_arrival == 0.0


if __name__ == "__main__":
    test_larger_order_costs_more_per_unit()
    test_cross_venue_adverse_selection()
    test_zero_order_no_cost()
    print("test_simulator: OK")
