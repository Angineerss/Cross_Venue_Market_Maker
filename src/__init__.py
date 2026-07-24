"""Cross-Venue Optimal Execution — research stack.

Package layout:
    config / types / secrets   : foundation
    data/                      : free historical data + block-level event study
    sync/                      : live feeds + long-running recorder
    alpha/                     : XGBoost short-horizon predictor (feature for RL)
    execution/                 : Almgren-Chriss baseline + reactive fill simulator + PPO env
    oms/                       : Binance / Hyperliquid order management + execution manager
"""

__all__ = ["config", "types", "secrets"]
