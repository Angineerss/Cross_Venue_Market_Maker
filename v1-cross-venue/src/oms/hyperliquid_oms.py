"""HyperliquidOMS — async wrapper over hyperliquid-python-sdk.

Auth model:
  * HYPERLIQUID_PRIVATE_KEY  -> API wallet (signs orders)
  * HYPERLIQUID_MASTER_ADDRESS -> funded master account (queried for state)
"""

from __future__ import annotations

import asyncio
import os

from loguru import logger

from src.secrets import get_wallet_address
from src.types import Side

MAINNET = "https://api.hyperliquid.xyz"
TESTNET = "https://api.hyperliquid-testnet.xyz"


class HyperliquidOMS:
    def __init__(self, testnet: bool = True) -> None:
        self.testnet = testnet
        self.private_key = os.getenv("HYPERLIQUID_PRIVATE_KEY", "").strip()
        self.wallet_address = get_wallet_address()
        self._info = None
        self._exchange = None

    @property
    def is_configured(self) -> bool:
        return bool(self.private_key)

    @property
    def base_url(self) -> str:
        return TESTNET if self.testnet else MAINNET

    def _ensure(self):
        if self._info is None:
            from hyperliquid.info import Info

            self._info = Info(self.base_url, skip_ws=True)
        if self._exchange is None and self.private_key:
            from eth_account import Account
            from hyperliquid.exchange import Exchange

            wallet = Account.from_key(self.private_key)
            self._exchange = Exchange(
                wallet, self.base_url, account_address=self.wallet_address
            )

    async def ping(self) -> bool:
        try:
            await self.get_mid_price("BTC")
            return True
        except Exception as e:  # pragma: no cover
            logger.warning(f"Hyperliquid ping failed: {e}")
            return False

    async def get_mid_price(self, coin: str) -> float:
        self._ensure()
        mids = await asyncio.to_thread(self._info.all_mids)
        return float(mids.get(coin.upper(), mids.get(coin, 0.0)))

    async def get_balance(self) -> dict:
        self._ensure()
        addr = self.wallet_address
        result = {"spot_usdc": 0.0, "account_value": 0.0, "total_usdc": 0.0}
        if not addr:
            return result
        try:
            perp = await asyncio.to_thread(self._info.user_state, addr)
            result["account_value"] = float(perp.get("marginSummary", {}).get("accountValue", 0))
        except Exception as e:  # pragma: no cover
            logger.warning(f"HL perp state error: {e}")
        try:
            spot = await asyncio.to_thread(self._info.spot_user_state, addr)
            for bal in spot.get("balances", []):
                if bal.get("coin") == "USDC":
                    result["spot_usdc"] = float(bal.get("total", 0))
        except Exception as e:  # pragma: no cover
            logger.warning(f"HL spot state error: {e}")
        result["total_usdc"] = result["spot_usdc"] + result["account_value"]
        return result

    async def place_market_order(self, coin: str, side: Side, qty: float) -> dict:
        """Open/increase a position: BUY = long, SELL = short."""
        self._ensure()
        if self._exchange is None:
            raise RuntimeError("Hyperliquid exchange not configured (no private key)")
        is_buy = side is Side.BUY
        return await asyncio.to_thread(
            self._exchange.market_open, coin.upper(), is_buy, float(qty)
        )

    async def close_position(self, coin: str, qty: float | None = None) -> dict:
        """Reduce-only close of an existing perp position (partial if qty set)."""
        self._ensure()
        if self._exchange is None:
            raise RuntimeError("Hyperliquid exchange not configured (no private key)")
        kwargs: dict = {}
        if qty is not None:
            kwargs["sz"] = float(qty)
        return await asyncio.to_thread(self._exchange.market_close, coin.upper(), **kwargs)

    async def fund_perp_from_spot(self, amount: float) -> dict:
        self._ensure()
        if self._exchange is None:
            return {"error": "not configured"}
        try:
            res = await asyncio.to_thread(self._exchange.usd_class_transfer, amount, True)
            logger.info(f"Funded perp from spot: ${amount}")
            return {"status": "ok", "amount": amount, "result": res}
        except Exception as e:  # pragma: no cover
            return {"error": str(e)}

    async def close(self) -> None:
        self._info = None
        self._exchange = None
