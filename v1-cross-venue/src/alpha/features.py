"""Feature engineering for the short-horizon alpha model.

enrich_features must be causal (no look-ahead): every feature uses only
information available at or before the current row. Labels are added
separately (create_dataset.add_labels / engine label builder).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

NON_FEATURE_COLS = {"label_direction", "label_return", "timestamp_ms"}


def enrich_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    if "binance_mid" in df:
        df["bn_ret_1"] = df["binance_mid"].pct_change().fillna(0.0)
        df["bn_vol_20"] = df["bn_ret_1"].rolling(20, min_periods=1).std().fillna(0.0)
        df["bn_ret_5"] = df["binance_mid"].pct_change(5).fillna(0.0)

    if "hyperliquid_mid" in df and "binance_mid" in df:
        df["hl_bn_basis_bps"] = (
            (df["hyperliquid_mid"] - df["binance_mid"]) / df["binance_mid"].replace(0, np.nan) * 1e4
        ).fillna(0.0)

    if "binance_bid_depth" in df and "binance_ask_depth" in df:
        tot = (df["binance_bid_depth"] + df["binance_ask_depth"]).replace(0, np.nan)
        df["bn_depth_imb"] = ((df["binance_bid_depth"] - df["binance_ask_depth"]) / tot).fillna(0.0)

    if "hl_bid_depth" in df and "hl_ask_depth" in df:
        tot = (df["hl_bid_depth"] + df["hl_ask_depth"]).replace(0, np.nan)
        df["hl_depth_imb"] = ((df["hl_bid_depth"] - df["hl_ask_depth"]) / tot).fillna(0.0)

    if "binance_large_print_btc" in df:
        df["adverse_intensity"] = np.tanh(df["binance_large_print_btc"] / 5.0)

    # clean up
    df = df.replace([np.inf, -np.inf], 0.0)
    return df


def feature_columns(df: pd.DataFrame) -> list[str]:
    cols = [
        c
        for c in df.columns
        if c not in NON_FEATURE_COLS and pd.api.types.is_numeric_dtype(df[c])
    ]
    return cols
