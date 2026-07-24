"""Binance live feed — top-N depth + aggTrade stream.

depth_mode:
  * "partial20": @depth20@100ms (top-20 levels) — smoke tests / features.
  * "full":      @depth20@100ms here too; TRUE full-book reconstruction needs
                 the @depth diff stream + a REST snapshot merge. That hook is
                 marked below; top-20 is sufficient for the aligned features.
"""

from __future__ import annotations

import json
import time
from collections import deque

from loguru import logger

from src.types import OrderBook

WS_MAINNET = "wss://stream.binance.com:9443/stream"
WS_TESTNET = "wss://testnet.binance.vision/stream"


class BinanceFeed:
    def __init__(
        self,
        symbol: str,
        testnet: bool = False,
        depth_mode: str = "full",
        trade_buffer: int = 500,
    ) -> None:
        self.symbol = symbol.upper()
        self.testnet = testnet
        self.depth_mode = depth_mode
        self.latest_book: OrderBook | None = None
        self.recent_trades: deque = deque(maxlen=trade_buffer)
        self.book_update_count = 0
        self._running = False

    def _streams(self) -> str:
        s = self.symbol.lower()
        return f"{s}@depth20@100ms/{s}@aggTrade"

    async def run(self) -> None:
        import websockets

        url = (WS_TESTNET if self.testnet else WS_MAINNET) + "?streams=" + self._streams()
        self._running = True
        while self._running:
            try:
                async with websockets.connect(url, ping_interval=20) as ws:
                    logger.info(f"Binance WS connected: {self.symbol} ({self.depth_mode})")
                    async for raw in ws:
                        if not self._running:
                            break
                        self._handle(json.loads(raw))
            except Exception as e:  # pragma: no cover - network
                logger.warning(f"Binance WS reconnect after error: {e}")
                if not self._running:
                    break
                await _sleep(2.0)

    def _handle(self, msg: dict) -> None:
        stream = msg.get("stream", "")
        data = msg.get("data", msg)
        if "depth" in stream:
            bids = [(float(p), float(q)) for p, q in data.get("bids", [])]
            asks = [(float(p), float(q)) for p, q in data.get("asks", [])]
            self.latest_book = OrderBook(ts_ms=int(time.time() * 1000), bids=bids, asks=asks)
            self.book_update_count += 1
        elif "aggTrade" in stream:
            self.recent_trades.append(
                {
                    "ts_ms": int(data.get("T", time.time() * 1000)),
                    "price": float(data.get("p", 0)),
                    "qty": float(data.get("q", 0)),
                    "is_sell": bool(data.get("m", False)),  # buyer is maker => aggressive sell
                }
            )

    def stop(self) -> None:
        self._running = False


async def _sleep(sec: float) -> None:
    import asyncio

    await asyncio.sleep(sec)
