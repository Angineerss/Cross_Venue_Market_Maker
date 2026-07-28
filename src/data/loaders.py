"""실거래소 데이터 loader 인터페이스 (Binance / Hyperliquid).

구현체는 아직 stub 이다. 실데이터 연결 시 여기만 채우면 나머지 파이프라인은
그대로 돌아간다. 반드시 지켜야 할 계약:

  1. 반환 프레임은 schema.CANONICAL_COLUMNS 를 따른다.
  2. exchange_ts 와 local_recv_ts 를 원본 단계에서 둘 다 보존한다
     (정렬 방식은 configs.data.clock.reference 로 나중에 고른다).
  3. 어떤 값도 임의로 채우지 않는다. 결측이면 결측으로 둔다.

실데이터 소스 메모(구현 시 참고):
  - Binance: websocket depth@100ms + aggTrade, 또는 data.binance.vision 히스토리 덤프.
  - Hyperliquid: info API 의 l2Book 스냅샷 + fills. L3(주문단위)는 제한적.
"""

from __future__ import annotations

import pandas as pd


class MarketDataLoader:
    """venue loader 공통 인터페이스."""

    def load(self, symbol: str, start: str, end: str) -> pd.DataFrame:
        raise NotImplementedError


class BinanceLoader(MarketDataLoader):
    def __init__(self, market_type: str = "usdm_futures"):
        self.market_type = market_type

    def load(self, symbol: str, start: str, end: str) -> pd.DataFrame:
        raise NotImplementedError(
            "BinanceLoader 미구현. websocket/히스토리 덤프를 CANONICAL_COLUMNS 로 정규화할 것. "
            "지금은 src.data.synthetic.generate_cross_venue 로 파이프라인을 검증한다."
        )


class HyperliquidLoader(MarketDataLoader):
    def __init__(self, market_type: str = "perp"):
        self.market_type = market_type

    def load(self, symbol: str, start: str, end: str) -> pd.DataFrame:
        raise NotImplementedError(
            "HyperliquidLoader 미구현. info API l2Book/fills 를 CANONICAL_COLUMNS 로 정규화할 것."
        )


def align_cross_venue(
    cex: pd.DataFrame,
    dex: pd.DataFrame,
    reference: str = "exchange_ts",
    bar_interval_ms: int = 1000,
) -> pd.DataFrame:
    """두 venue 프레임을 공통 시간축으로 정렬한다.

    latency mismatch 연구의 핵심이라, 정렬 기준(reference)을 명시적으로 받는다.
    실구현: 각 venue 를 bar_interval_ms 로 리샘플 후 ts 기준 outer-join, 그다음 ffill.
    지금은 인터페이스만 둔다.
    """
    raise NotImplementedError(
        "align_cross_venue 미구현. 실데이터 연결 시 리샘플+조인으로 채운다."
    )
