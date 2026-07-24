"""LongRunningRecorder — Plan A dual-venue recorder (budget=0).

Streams both venues via the synchronizer and flushes aligned rows to
hourly parquet shards under data/aligned/. Designed to run for days/weeks
(Ctrl+C to stop) or a bounded duration for a smoke test.
"""

from __future__ import annotations

import asyncio
import time
from pathlib import Path

import pandas as pd
from loguru import logger

from src.sync.binance_feed import BinanceFeed
from src.sync.hyperliquid_feed import HyperliquidFeed
from src.sync.synchronizer import MarketDataSynchronizer


class LongRunningRecorder:
    def __init__(
        self,
        config: dict,
        data_dir: Path,
        duration_sec: int = 0,
        wallet_address: str = "",
        testnet: bool = False,
    ) -> None:
        self.config = config
        self.data_dir = Path(data_dir)
        self.duration_sec = duration_sec
        self.testnet = testnet
        rec = config.get("recording", {})
        self.flush_rows = int(rec.get("aligned_flush_rows", 1000))
        self.status_every = int(rec.get("status_every_sec", 60))
        self.depth_levels = int(rec.get("depth_levels_for_features", 20))

        self.bn = BinanceFeed(
            symbol=config["symbol"]["binance"],
            testnet=testnet,
            depth_mode=rec.get("binance_depth_mode", "full"),
        )
        self.hl = HyperliquidFeed(
            coin=config["symbol"]["hyperliquid"],
            wallet_address=wallet_address,
            testnet=testnet,
            subscribe_trades=True,
        )
        self.sync = MarketDataSynchronizer(
            self.bn, self.hl,
            align_interval_ms=config["execution"]["tick_interval_ms"],
            depth_levels=self.depth_levels,
            large_print_btc=float(config.get("historical", {}).get("large_trade_btc", 5.0)),
        )
        self._buffer: list[dict] = []
        self._total = 0
        self._aligned_dir = self.data_dir / "aligned"
        self._aligned_dir.mkdir(parents=True, exist_ok=True)

    def _on_state(self, state) -> None:
        self._buffer.append(state.as_dict())
        if len(self._buffer) >= self.flush_rows:
            self._flush()

    def _flush(self) -> None:
        if not self._buffer:
            return
        df = pd.DataFrame(self._buffer)
        ts = int(time.time())
        out = self._aligned_dir / f"aligned_{ts}.parquet"
        df.to_parquet(out, index=False)
        self._total += len(self._buffer)
        logger.info(f"Flushed {len(self._buffer)} rows → {out} (total {self._total})")
        self._buffer.clear()

    async def run(self) -> dict:
        self.sync.on_state(self._on_state)
        start = time.time()
        sync_task = asyncio.create_task(self.sync.run())
        status_task = asyncio.create_task(self._status_loop(start))
        try:
            if self.duration_sec > 0:
                await asyncio.sleep(self.duration_sec)
            else:
                await sync_task
        except (KeyboardInterrupt, asyncio.CancelledError):
            logger.info("Recorder stopping…")
        finally:
            self.sync.stop()
            for t in (sync_task, status_task):
                t.cancel()
            for t in (sync_task, status_task):
                try:
                    await t
                except (asyncio.CancelledError, Exception):
                    pass
            self._flush()
        elapsed = time.time() - start
        summary = {"rows": self._total, "elapsed_sec": round(elapsed, 1)}
        logger.info(f"Recording complete: {summary}")
        return summary

    async def _status_loop(self, start: float) -> None:
        while True:
            await asyncio.sleep(self.status_every)
            logger.info(
                f"[rec] {int(time.time()-start)}s | buffered={len(self._buffer)} "
                f"total={self._total} bn_book={self.bn.book_update_count} "
                f"hl_book={self.hl.book_update_count}"
            )
