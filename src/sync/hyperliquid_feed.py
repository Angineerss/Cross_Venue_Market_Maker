"""Hyperliquid live feed — l2Book (block snapshots) + trades stream."""

from __future__ import annotations

import json
import time
from collections import deque

from loguru import logger

from src.types import OrderBook

WS_MAINNET = "wss://api.hyperliquid.xyz/ws"
WS_TESTNET = "wss://api.hyperliquid-testnet.xyz/ws"


class HyperliquidFeed:
    def __init__(
        self,
        coin: str,
        wallet_address: str | None = None,
        testnet: bool = False,
        subscribe_trades: bool = True,
        trade_buffer: int = 500,
    ) -> None:
        self.coin = coin.upper()
        self.wallet_address = wallet_address
        self.testnet = testnet
        self.subscribe_trades = subscribe_trades
        self.latest_book: OrderBook | None = None
        self.recent_trades: deque = deque(maxlen=trade_buffer)
        self.book_update_count = 0
        self._running = False

    async def run(self) -> None:
        import websockets

        url = WS_TESTNET if self.testnet else WS_MAINNET
        self._running = True
        while self._running:
            try:
                async with websockets.connect(url, ping_interval=20) as ws:
                    await ws.send(json.dumps({
                        "method": "subscribe",
                        "subscription": {"type": "l2Book", "coin": self.coin},
                    }))
                    if self.subscribe_trades:
                        await ws.send(json.dumps({
                            "method": "subscribe",
                            "subscription": {"type": "trades", "coin": self.coin},
                        }))
                    logger.info(f"Hyperliquid WS connected: {self.coin}")
                    async for raw in ws:
                        if not self._running:
                            break
                        self._handle(json.loads(raw))
            except Exception as e:  # pragma: no cover - network
                logger.warning(f"Hyperliquid WS reconnect after error: {e}")
                if not self._running:
                    break
                await _sleep(2.0)

    def _handle(self, msg: dict) -> None:
        channel = msg.get("channel")
        data = msg.get("data", {})
        if channel == "l2Book":
            levels = data.get("levels", [[], []])
            bids = [(float(l["px"]), float(l["sz"])) for l in levels[0]]
            asks = [(float(l["px"]), float(l["sz"])) for l in levels[1]]
            ts = int(data.get("time", time.time() * 1000))
            self.latest_book = OrderBook(ts_ms=ts, bids=bids, asks=asks)
            self.book_update_count += 1
        elif channel == "trades":
            for t in data if isinstance(data, list) else []:
                self.recent_trades.append(
                    {
                        "ts_ms": int(t.get("time", time.time() * 1000)),
                        "price": float(t.get("px", 0)),
                        "qty": float(t.get("sz", 0)),
                        "is_sell": str(t.get("side", "")).upper() in ("A", "SELL", "S"),
                    }
                )

    def stop(self) -> None:
        self._running = False


async def _sleep(sec: float) -> None:
    import asyncio

    await asyncio.sleep(sec)
