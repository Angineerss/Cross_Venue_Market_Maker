"""XGBoost 단기 예측 신호.

역할(configs: xgboost.role = state_feature):
  XGBoost 는 '다음 스텝의 단기 방향/불리이동'을 예측해서 RL state 에 넣는 feature 다.
  별도 action head 가 아니다. 의사결정 주체는 PPO 하나로 유지한다.

왜 이렇게 나눴나:
  - action head 를 따로 두면 두 모델(예측기+집행기)이 서로 다른 목표로 충돌한다.
  - 예측은 지도학습이 잘 하고, 순차적 집행 최적화는 RL 이 잘 한다. 역할을 분리한다.

누수 방지(치명적):
  - target 은 '미래' 값이라 반드시 walk-forward 로 학습/평가한다.
  - feature 는 시점 t 까지만, target 은 t+h. train 구간과 test 구간을 시간으로 자른다.

의존성 없는 fallback:
  - xgboost 가 없으면 sklearn GBReg -> 그것도 없으면 '항상 0' 예측기로 떨어진다.
    파이프라인이 멈추지 않게 하려는 것이지, 성능을 보장하려는 게 아니다.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..features.microstructure import FEATURE_COLUMNS


def make_target(df: pd.DataFrame, horizon_steps: int, kind: str = "next_return") -> pd.Series:
    """예측 대상 라벨을 만든다 (시점 t 에서 t+h 를 본다).

    next_return  : CEX mid 의 h스텝 후 로그수익률 (부호가 '지금 팔면 유리한가')
    adverse_move : 매도자 관점의 불리 이동 크기(가격 하락분, bps, 하락시 양수)
    """
    mid = df["mid_cex"].astype(float)
    fwd_ret = np.log(mid.shift(-horizon_steps)) - np.log(mid)
    if kind == "next_return":
        return fwd_ret
    if kind == "adverse_move":
        return (-fwd_ret).clip(lower=0.0) * 1e4
    raise ValueError(f"unknown target kind: {kind}")


def _make_regressor(params: dict):
    """xgboost -> sklearn -> zero 순으로 사용 가능한 회귀기를 고른다."""
    try:
        import xgboost as xgb

        return ("xgboost", xgb.XGBRegressor(
            n_estimators=params.get("n_estimators", 400),
            max_depth=params.get("max_depth", 5),
            learning_rate=params.get("learning_rate", 0.05),
            subsample=params.get("subsample", 0.8),
            colsample_bytree=params.get("colsample_bytree", 0.8),
            objective="reg:squarederror",
            n_jobs=0,
        ))
    except Exception:
        pass
    try:
        from sklearn.ensemble import GradientBoostingRegressor

        return ("sklearn", GradientBoostingRegressor(
            n_estimators=params.get("n_estimators", 200),
            max_depth=params.get("max_depth", 3),
            learning_rate=params.get("learning_rate", 0.05),
        ))
    except Exception:
        return ("zero", None)


@dataclass
class SignalModel:
    """학습된 예측기 래퍼. predict 는 항상 1차원 배열을 돌려준다."""

    backend: str
    model: object
    feature_cols: list

    def predict(self, feats: pd.DataFrame) -> np.ndarray:
        if self.backend == "zero" or self.model is None:
            return np.zeros(len(feats), dtype=float)
        X = feats[self.feature_cols].to_numpy()
        return np.asarray(self.model.predict(X), dtype=float)


def train_signal(
    feats: pd.DataFrame,
    target: pd.Series,
    train_end_idx: int,
    params: dict | None = None,
) -> SignalModel:
    """walk-forward 학습: train_end_idx 이전 구간만으로 적합한다."""
    params = params or {}
    cols = [c for c in FEATURE_COLUMNS if c in feats.columns]
    df = feats[cols].copy()
    df["_y"] = target.values
    train = df.iloc[:train_end_idx].dropna()

    backend, model = _make_regressor(params)
    if backend == "zero" or len(train) < 50:
        return SignalModel(backend="zero", model=None, feature_cols=cols)

    model.fit(train[cols].to_numpy(), train["_y"].to_numpy())
    return SignalModel(backend=backend, model=model, feature_cols=cols)
