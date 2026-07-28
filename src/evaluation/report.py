"""전략 비교 리포트.

TWAP / AC / RL 을 여러 에피소드(여러 시장 구간)에서 돌려 표로 요약한다.
walk-forward: 학습 구간과 평가 구간을 시간으로 분리한다 (누수 방지).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..ac.model import ACParams
from ..rl.simulator import ImpactParams
from .benchmarks import run_ac, run_twap
from .metrics import improvement_vs_benchmark, summarize_costs


def evaluate_baselines(
    market: pd.DataFrame,
    params: ACParams,
    impact: ImpactParams,
    starts: list[int],
    stride: int = 1,
) -> dict:
    """여러 시작점에서 TWAP / AC 를 집행해 비용 분포를 요약한다."""
    twap = [run_twap(market, s, params, impact, stride)["cost_bps"] for s in starts]
    ac = [run_ac(market, s, params, impact, stride)["cost_bps"] for s in starts]
    return {
        "twap_bps": twap,
        "ac_bps": ac,
        "twap_summary": summarize_costs(twap),
        "ac_summary": summarize_costs(ac),
    }


def build_report(twap_bps, ac_bps, rl_bps) -> pd.DataFrame:
    """세 전략의 요약 지표를 한 표로."""
    rows = []
    for name, series in [("TWAP", twap_bps), ("AC", ac_bps), ("RL", rl_bps)]:
        s = summarize_costs(list(series))
        rows.append({"strategy": name, **s})
    df = pd.DataFrame(rows).set_index("strategy")

    imp_twap = improvement_vs_benchmark(rl_bps, twap_bps)
    imp_ac = improvement_vs_benchmark(rl_bps, ac_bps)
    df.loc["RL", "impr_vs_TWAP_bps"] = imp_twap["mean_improvement_bps"]
    df.loc["RL", "winrate_vs_TWAP"] = imp_twap["win_rate"]
    df.loc["RL", "impr_vs_AC_bps"] = imp_ac["mean_improvement_bps"]
    return df
