"""정규화 스키마.

수집기(Binance / Hyperliquid)마다 원본 포맷이 다르다. 나머지 파이프라인은
아래 표준 컬럼만 본다. 새 venue 를 붙이려면 이 스키마로 번역하는 loader 만 쓰면 된다.

시계 정렬 원칙(configs: data.clock):
  - exchange_ts_ms : 거래소가 찍은 시각
  - local_recv_ts_ms : 내 수집기가 패킷을 받은 시각
  두 컬럼을 항상 같이 저장한다. latency mismatch 가 연구 핵심이라 나중에 둘 다 필요하다.
"""

from __future__ import annotations

# 공통 시간축으로 리샘플된 cross-venue 프레임의 표준 컬럼.
CANONICAL_COLUMNS = [
    "ts_ms",           # 공통 시간축(정렬 기준). data.clock.reference 로 무엇을 쓸지 결정.
    # --- CEX (Binance) ---
    "mid_cex",
    "best_bid_cex",
    "best_ask_cex",
    "spread_cex",
    "bid_depth_cex",   # best N레벨 누적 수량 (bid)
    "ask_depth_cex",
    "trade_vol_cex",   # 직전 구간 체결량
    # --- DEX (Hyperliquid) ---
    "mid_dex",
    "best_bid_dex",
    "best_ask_dex",
    "spread_dex",
    "bid_depth_dex",
    "ask_depth_dex",
    "trade_vol_dex",
]

# venue 별 depth 를 몇 레벨까지 누적할지의 기본값(L2).
DEFAULT_DEPTH_LEVELS = 5
