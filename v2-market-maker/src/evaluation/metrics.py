"""집행 성과 지표.

단일 평균만 보지 않는다. 크립토는 regime 따라 결과 분포가 넓어서, 평균이 좋아도
꼬리(worst-case)가 나쁘면 실사용 불가다. 분포/분위수를 같이 본다.
"""

from __future__ import annotations

import numpy as np


def summarize_costs(cost_bps_samples: list[float]) -> dict:
    """여러 에피소드의 cost_bps 표본을 요약한다."""
    a = np.asarray([c for c in cost_bps_samples if np.isfinite(c)], dtype=float)
    if len(a) == 0:
        return {"n": 0}
    return {
        "n": int(len(a)),
        "mean_bps": float(np.mean(a)),
        "median_bps": float(np.median(a)),
        "std_bps": float(np.std(a, ddof=1)) if len(a) > 1 else 0.0,
        "p95_bps": float(np.percentile(a, 95)),   # worst 5% (매도 비용이라 높을수록 나쁨)
    }


def improvement_vs_benchmark(rl_bps: list[float], bench_bps: list[float]) -> dict:
    """RL 이 벤치마크 대비 몇 bps 아꼈는지 (양수 = 개선)."""
    rl = np.asarray(rl_bps, dtype=float)
    bm = np.asarray(bench_bps, dtype=float)
    n = min(len(rl), len(bm))
    diff = bm[:n] - rl[:n]   # 벤치마크가 더 비쌌으면 +
    return {
        "mean_improvement_bps": float(np.mean(diff)) if n else 0.0,
        "win_rate": float(np.mean(diff > 0)) if n else 0.0,
    }
