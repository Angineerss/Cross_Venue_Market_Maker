"""BinanceOMS — thin async wrapper over python-binance for orders/state."""

from __future__ import annotations

import os

from loguru import logger

from src.types import Fill, Side


class BinanceOMS:
    def __init__(self, testnet: bool = True) -> None:
        self.testnet = testnet
        self.api_key = os.getenv("BINANCE_API_KEY", "").strip()
        self.api_secret = os.getenv("BINANCE_API_SECRET", "").strip()
        self._client = None

    @property
    def is_configured(self) -> bool:
        return bool(self.api_key and self.api_secret)

    async def _get_client(self):
        if self._client is None:
            from binance import AsyncClient

            self._client = await AsyncClient.create(
                self.api_key, self.api_secret, testnet=self.testnet
            )
        return self._client

    async def ping(self) -> bool:
        try:
            client = await self._get_client()
            await client.ping()
            return True
        except Exception as e:  # pragma: no cover - network
            logger.warning(f"Binance ping failed: {e}")
            return False

    async def get_price(self, symbol: str) -> float:
        client = await self._get_client()
        t = await client.get_symbol_ticker(symbol=symbol)
        return float(t["price"])

    async def get_account(self) -> dict:
        client = await self._get_client()
        return await client.get_account()

    async def place_market_order(self, symbol: str, side: Side, qty: float) -> dict:
        client = await self._get_client()
        return await client.create_order(
            symbol=symbol,
            side="BUY" if side is Side.BUY else "SELL",
            type="MARKET",
            quantity=qty,
        )

    def parse_fill(self, order: dict) -> Fill:
        fills = order.get("fills", [])
        if fills:
            qty = sum(float(f["qty"]) for f in fills)
            notional = sum(float(f["qty"]) * float(f["price"]) for f in fills)
            fee = sum(float(f.get("commission", 0)) for f in fills)
            price = notional / qty if qty > 0 else 0.0
        else:
            qty = float(order.get("executedQty", 0) or 0)
            price = float(order.get("price", 0) or 0)
            fee = 0.0
        side = Side.BUY if str(order.get("side", "BUY")).upper() == "BUY" else Side.SELL
        return Fill(venue="binance", side=side, qty=qty, price=price, fee=fee)

    async def close(self) -> None:
        if self._client is not None:
            try:
                await self._client.close_connection()
            except Exception:  # pragma: no cover
                pass
            self._client = None
