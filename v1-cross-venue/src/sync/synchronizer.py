"""MarketDataSynchronizer — time-align both venues into AlignedMarketState.

Runs both feeds concurrently and, every `align_interval_ms`, snapshots the
latest book from each venue plus recent-trade aggregates into one row and
pushes it to registered callbacks.
"""

from __future__ import annotations

import asyncio
import time

from loguru import logger

from src.types import AlignedMarketState, Side


class MarketDataSynchronizer:
    def __init__(
        self,
        binance_feed,
        hyperliquid_feed,
        align_interval_ms: int = 100,
        depth_levels: int = 20,
        large_print_btc: float = 5.0,
        adverse_window_ms: int = 1000,
    ) -> None:
        self.bn = binance_feed
        self.hl = hyperliquid_feed
        self.interval = align_interval_ms / 1000.0
        self.depth_levels = depth_levels
        self.large_print_btc = large_print_btc
        self.adverse_window_ms = adverse_window_ms
        self._callbacks = []
        self._running = False

    def on_state(self, cb) -> None:
        self._callbacks.append(cb)

    def stop(self) -> None:
        self._running = False
        self.bn.stop()
        self.hl.stop()

    async def run(self) -> None:
        self._running = True
        bn_task = asyncio.create_task(self.bn.run())
        hl_task = asyncio.create_task(self.hl.run())
        try:
            while self._running:
                await asyncio.sleep(self.interval)
                state = self._build_state()
                if state is not None:
                    for cb in self._callbacks:
                        cb(state)
        finally:
            self.bn.stop()
            self.hl.stop()
            for t in (bn_task, hl_task):
                t.cancel()
            for t in (bn_task, hl_task):
                try:
                    await t
                except (asyncio.CancelledError, Exception):
                    pass

    def _trade_imbalance(self, trades) -> float:
        buy = sum(t["qty"] for t in trades if not t["is_sell"])
        sell = sum(t["qty"] for t in trades if t["is_sell"])
        tot = buy + sell
        return (buy - sell) / tot if tot > 0 else 0.0

    def _large_sell_btc(self, trades, now_ms: int) -> float:
        lo = now_ms - self.adverse_window_ms
        return sum(
            t["qty"] for t in trades
            if t["is_sell"] and t["qty"] >= self.large_print_btc and t["ts_ms"] >= lo
        )

    def _build_state(self) -> AlignedMarketState | None:
        bn_book, hl_book = self.bn.latest_book, self.hl.latest_book
        if bn_book is None or hl_book is None:
            return None
        now_ms = int(time.time() * 1000)
        bn_mid, hl_mid = bn_book.mid, hl_book.mid
        if bn_mid <= 0 or hl_mid <= 0:
            return None
        return AlignedMarketState(
            timestamp_ms=now_ms,
            binance_mid=bn_mid,
            hyperliquid_mid=hl_mid,
            cross_venue_spread_bps=(hl_mid - bn_mid) / bn_mid * 1e4,
            binance_bid_depth=bn_book.depth(Side.SELL, self.depth_levels),
            binance_ask_depth=bn_book.depth(Side.BUY, self.depth_levels),
            hl_bid_depth=hl_book.depth(Side.SELL, self.depth_levels),
            hl_ask_depth=hl_book.depth(Side.BUY, self.depth_levels),
            binance_trade_imbalance=self._trade_imbalance(self.bn.recent_trades),
            hl_fill_imbalance=self._trade_imbalance(self.hl.recent_trades),
            binance_spread_bps=bn_book.spread_bps,
            hl_spread_bps=hl_book.spread_bps,
            latency_ms=abs(bn_book.ts_ms - hl_book.ts_ms),
            binance_large_print_btc=self._large_sell_btc(self.bn.recent_trades, now_ms),
        )
