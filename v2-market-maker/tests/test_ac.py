"""AC 궤적의 불변식 검증."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.ac.model import ACParams, optimal_trajectory, cost_variance


def _params(lam):
    return ACParams(total_quantity=100, horizon_seconds=60, n_slices=12,
                    sigma=2.0, eta=0.01, lam=lam)


def test_trades_sum_to_total():
    t = optimal_trajectory(_params(0.0))
    assert abs(t.trades.sum() - 100) < 1e-6
    assert abs(t.holdings[0] - 100) < 1e-9
    assert abs(t.holdings[-1]) < 1e-9


def test_lambda_zero_is_twap():
    t = optimal_trajectory(_params(0.0))
    assert np.allclose(t.trades, t.trades[0]), "lam=0 이면 등속(TWAP) 이어야 한다"
    assert t.kappa == 0.0


def test_positive_lambda_front_loaded():
    t = optimal_trajectory(_params(1e-4))
    assert t.trades[0] > t.trades[-1], "risk aversion 이 크면 초반 집중이어야 한다"
    assert t.kappa > 0.0


def test_variance_decreases_with_risk_aversion():
    v0 = cost_variance(_params(0.0), optimal_trajectory(_params(0.0)))
    v1 = cost_variance(_params(1e-4), optimal_trajectory(_params(1e-4)))
    assert v1 < v0, "risk aversion 이 크면 잔여 변동성 노출이 줄어야 한다"


if __name__ == "__main__":
    test_trades_sum_to_total()
    test_lambda_zero_is_twap()
    test_positive_lambda_front_loaded()
    test_variance_decreases_with_risk_aversion()
    print("test_ac: OK")
