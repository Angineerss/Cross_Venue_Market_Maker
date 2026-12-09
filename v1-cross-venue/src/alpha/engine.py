"""AlphaEngine — XGBoost short-horizon predictor.

Scope (intentionally narrow): predict the sign/probability of the next
`horizon`-step Binance mid move. Its output is a FEATURE for the PPO agent
(and can bias venue routing), NOT a standalone trading signal. Keeping it
narrow avoids turning an *execution* system into a directional bet.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from loguru import logger

from src.alpha.features import enrich_features, feature_columns

DEFAULT_PARAMS = {
    "max_depth": 6,
    "n_estimators": 300,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "objective": "binary:logistic",
    "eval_metric": "logloss",
}


class AlphaEngine:
    def __init__(self, params: dict | None = None) -> None:
        self.params = {**DEFAULT_PARAMS, **(params or {})}
        self.model = None
        self.feature_names_: list[str] = []

    # ------------------------------------------------------------------
    def _build_label(self, df: pd.DataFrame, horizon: int) -> pd.Series:
        if "label_direction" in df:
            return df["label_direction"]
        future_ret = df["binance_mid"].shift(-horizon) / df["binance_mid"] - 1.0
        return (future_ret > 0).astype(int)

    def train(self, df: pd.DataFrame, horizon: int = 5, test_size: float = 0.2) -> dict:
        import xgboost as xgb

        df = enrich_features(df)
        y = self._build_label(df, horizon)
        valid = y.notna()
        df, y = df[valid], y[valid]

        self.feature_names_ = feature_columns(df)
        X = df[self.feature_names_].to_numpy(dtype=np.float32)
        y = y.to_numpy(dtype=np.int32)

        # time-ordered split (no shuffling — avoids leakage)
        split = int(len(X) * (1.0 - test_size))
        X_tr, X_te = X[:split], X[split:]
        y_tr, y_te = y[:split], y[split:]

        self.model = xgb.XGBClassifier(**self.params)
        self.model.fit(X_tr, y_tr)

        metrics = {"n_train": int(len(X_tr)), "n_test": int(len(X_te)), "horizon": horizon}
        if len(X_te) > 0:
            from sklearn.metrics import accuracy_score, roc_auc_score

            proba = self.model.predict_proba(X_te)[:, 1]
            pred = (proba > 0.5).astype(int)
            metrics["accuracy"] = float(accuracy_score(y_te, pred))
            try:
                metrics["auc"] = float(roc_auc_score(y_te, proba))
            except ValueError:
                metrics["auc"] = float("nan")
        logger.info(f"Alpha trained: {metrics}")
        return metrics

    # ------------------------------------------------------------------
    def _prepare(self, df: pd.DataFrame) -> np.ndarray:
        if not set(self.feature_names_).issubset(df.columns):
            df = enrich_features(df)
        X = np.zeros((len(df), len(self.feature_names_)), dtype=np.float32)
        for i, col in enumerate(self.feature_names_):
            if col in df:
                X[:, i] = df[col].to_numpy(dtype=np.float32)
        return X

    def predict_signals(self, df: pd.DataFrame) -> np.ndarray:
        """Return signal in [-1, 1] per row (2*P(up) - 1)."""
        if self.model is None:
            return np.zeros(len(df), dtype=np.float32)
        proba = self.model.predict_proba(self._prepare(df))[:, 1]
        return (2.0 * proba - 1.0).astype(np.float32)

    def predict_signal(self, row_df: pd.DataFrame) -> float:
        sig = self.predict_signals(row_df)
        return float(sig[-1]) if len(sig) else 0.0

    def feature_importance(self) -> dict:
        if self.model is None:
            return {}
        imp = self.model.feature_importances_
        pairs = sorted(zip(self.feature_names_, imp), key=lambda x: -x[1])
        return {k: float(v) for k, v in pairs}

    # ------------------------------------------------------------------
    def save(self, path: str | Path) -> None:
        import joblib

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"model": self.model, "features": self.feature_names_, "params": self.params}, path)
        logger.info(f"Alpha model saved: {path}")

    def load(self, path: str | Path) -> None:
        import joblib

        blob = joblib.load(Path(path))
        self.model = blob["model"]
        self.feature_names_ = blob["features"]
        self.params = blob.get("params", self.params)

    @staticmethod
    def save_metrics(metrics: dict, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2)
