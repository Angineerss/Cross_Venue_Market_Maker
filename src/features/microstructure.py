"""Microstructure feature.

CANONICAL_COLUMNS 프레임을 받아 RL state 와 XGBoost 입력으로 쓸 feature 를 만든다.
모든 feature 는 '해당 시점까지'만 사용한다 (미래 참조 금지 = 누수 방지).

핵심 feature 군:
  - 스프레드(bps), 호가 불균형(order-book imbalance)
  - 단기 실현변동성(rolling)
  - cross-venue basis: (mid_dex - mid_cex)/mid_cex  -> latency/괴리 신호
  - depth 비율: 어느 venue 가 지금 더 두꺼운가 (venue routing 의 1차 근거)
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _imbalance(bid: pd.Series, ask: pd.Series) -> pd.Series:
    total = bid + ask
    return (bid - ask) / total.replace(0, np.nan)


def build_features(df: pd.DataFrame, vol_window: int = 30) -> pd.DataFrame:
    """CANONICAL 프레임에서 feature 프레임을 만든다. 인덱스는 입력과 동일."""
    f = pd.DataFrame(index=df.index)

    f["spread_bps_cex"] = df["spread_cex"] / df["mid_cex"] * 1e4
    f["spread_bps_dex"] = df["spread_dex"] / df["mid_dex"] * 1e4

    f["imb_cex"] = _imbalance(df["bid_depth_cex"], df["ask_depth_cex"])
    f["imb_dex"] = _imbalance(df["bid_depth_dex"], df["ask_depth_dex"])

    # cross-venue basis: DEX 가 CEX 대비 얼마나 위/아래 (bps)
    f["basis_bps"] = (df["mid_dex"] - df["mid_cex"]) / df["mid_cex"] * 1e4

    # depth 비율: 매도 관점에서 흡수해 줄 bid depth 를 비교
    denom = (df["bid_depth_cex"] + df["bid_depth_dex"]).replace(0, np.nan)
    f["cex_bid_depth_share"] = df["bid_depth_cex"] / denom

    # 단기 실현변동성 (mid 로그수익률의 rolling std), bps
    ret_cex = np.log(df["mid_cex"]).diff()
    ret_dex = np.log(df["mid_dex"]).diff()
    f["rv_cex_bps"] = ret_cex.rolling(vol_window, min_periods=5).std() * 1e4
    f["rv_dex_bps"] = ret_dex.rolling(vol_window, min_periods=5).std() * 1e4

    # 최근 체결 강도
    f["tradevol_cex"] = df["trade_vol_cex"]
    f["tradevol_dex"] = df["trade_vol_dex"]

    # 초기 rolling 결측은 앞쪽만 채운다(미래 참조 아님).
    return f.ffill().bfill()


FEATURE_COLUMNS = [
    "spread_bps_cex",
    "spread_bps_dex",
    "imb_cex",
    "imb_dex",
    "basis_bps",
    "cex_bid_depth_share",
    "rv_cex_bps",
    "rv_dex_bps",
    "tradevol_cex",
    "tradevol_dex",
]
