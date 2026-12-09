"""MarketReplay — replay real Hyperliquid L2 ladders + Binance prints.

Fidelity note (important for honest backtesting):
  * Hyperliquid books are REAL block-snapshot L2 ladders.
  * Binance books here are SYNTHETIC (mid + half-spread + flat top depth),
    because the free Binance historical feed is aggTrades, not full depth.
    The Binance *prints* (aggTrades) are real and drive the adverse-selection
    signal on the HL side.

This asymmetry is surfaced via `bn_synthetic=True` / `hl_synthetic=False` in
episode info so results are never over-claimed.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.types import OrderBook, Side


class MarketReplay:
    def __init__(
        self,
        hl_snapshots: pd.DataFrame,
        bn_trades: pd.DataFrame,
        binance_half_spread_bps: float = 0.5,
        binance_top_depth_btc: float = 5.0,
        max_levels: int = 20,
    ) -> None:
        self.hl = hl_snapshots.sort_values("timestamp_ms").reset_index(drop=True)
        self.bn = bn_trades.sort_values("timestamp_ms").reset_index(drop=True)
        self.binance_half_spread_bps = binance_half_spread_bps
        self.binance_top_depth_btc = binance_top_depth_btc
        self.max_levels = max_levels

        self._ts = self.hl["timestamp_ms"].to_numpy()
        self._bn_ts = self.bn["timestamp_ms"].to_numpy()
        self._bn_qty = self.bn["qty"].to_numpy() if "qty" in self.bn else np.zeros(len(self.bn))
        # is_buyer_maker True => aggressive SELL hit the bid
        if "is_buyer_maker" in self.bn:
            self._bn_sell = self.bn["is_buyer_maker"].to_numpy().astype(bool)
        else:
            self._bn_sell = np.zeros(len(self.bn), dtype=bool)

        self.start_ts_ms = int(self._ts[0]) if len(self._ts) else 0
        self.end_ts_ms = int(self._ts[-1]) if len(self._ts) else 0

    # ------------------------------------------------------------------
    @classmethod
    def from_historical_dirs(
        cls,
        hl_dir: Path,
        bn_dir: Path,
        binance_half_spread_bps: float = 0.5,
        binance_top_depth_btc: float = 5.0,
        max_levels: int = 20,
    ) -> "MarketReplay":
        from src.data.binance_aggtrades import load_binance_aggtrades
        from src.data.hl_l2_archive import load_hl_l2_snapshots

        hl = load_hl_l2_snapshots(Path(hl_dir), depth_levels=max_levels)
        bn = load_binance_aggtrades(Path(bn_dir))
        return cls(hl, bn, binance_half_spread_bps, binance_top_depth_btc, max_levels)

    # ------------------------------------------------------------------
    def index_at(self, ts_ms: int) -> int:
        return int(np.searchsorted(self._ts, ts_ms, side="right") - 1)

    def hl_book_at(self, ts_ms: int) -> OrderBook:
        i = max(self.index_at(ts_ms), 0)
        row = self.hl.iloc[i]
        bids = self._parse_ladder(row, "bid")
        asks = self._parse_ladder(row, "ask")
        return OrderBook(ts_ms=int(row["timestamp_ms"]), bids=bids, asks=asks)

    def _parse_ladder(self, row, side_prefix: str) -> list[tuple[float, float]]:
        ladder = []
        for lv in range(self.max_levels):
            p = row.get(f"{side_prefix}_px_{lv}")
            s = row.get(f"{side_prefix}_sz_{lv}")
            if p is None or s is None or pd.isna(p) or pd.isna(s) or s <= 0:
                continue
            ladder.append((float(p), float(s)))
        return ladder

    def binance_book_at(self, ts_ms: int, side: Side) -> tuple[float, float]:
        """Return (mid, top_depth_btc) synthetic Binance book anchored to HL mid."""
        hl_book = self.hl_book_at(ts_ms)
        mid = hl_book.mid
        return mid, self.binance_top_depth_btc

    def recent_large_print_btc(self, ts_ms: int, window_ms: int, side: Side) -> float:
        """Same-direction aggressive CEX volume in the last `window_ms`.

        For our SELL execution, adverse selection comes from CEX SELLs (which
        push price down and make DEX makers pull bids).
        """
        lo = ts_ms - window_ms
        mask = (self._bn_ts >= lo) & (self._bn_ts <= ts_ms)
        if side is Side.SELL:
            mask &= self._bn_sell
        else:
            mask &= ~self._bn_sell
        return float(self._bn_qty[mask].sum())

    def mid_at(self, ts_ms: int) -> float:
        return self.hl_book_at(ts_ms).mid
