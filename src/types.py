"""Shared datatypes for the cross-venue execution stack."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class Side(str, Enum):
    BUY = "BUY"
    SELL = "SELL"

    @property
    def sign(self) -> int:
        """+1 for BUY, -1 for SELL (inventory change direction)."""
        return 1 if self is Side.BUY else -1

    @classmethod
    def parse(cls, value: str) -> "Side":
        return cls.SELL if str(value).upper() == "SELL" else cls.BUY


@dataclass
class Fill:
    """A single execution fill on one venue."""

    venue: str
    side: Side
    qty: float
    price: float
    fee: float = 0.0
    ts_ms: int = 0

    @property
    def notional(self) -> float:
        return self.qty * self.price


@dataclass
class OrderBook:
    """Top-N order book snapshot.

    bids / asks are lists of (price, size) sorted best-first
    (bids descending price, asks ascending price).
    """

    ts_ms: int
    bids: list[tuple[float, float]] = field(default_factory=list)
    asks: list[tuple[float, float]] = field(default_factory=list)

    @property
    def best_bid(self) -> float:
        return self.bids[0][0] if self.bids else 0.0

    @property
    def best_ask(self) -> float:
        return self.asks[0][0] if self.asks else 0.0

    @property
    def mid(self) -> float:
        if self.bids and self.asks:
            return 0.5 * (self.best_bid + self.best_ask)
        return self.best_bid or self.best_ask

    @property
    def spread_bps(self) -> float:
        m = self.mid
        if m <= 0 or not self.bids or not self.asks:
            return 0.0
        return (self.best_ask - self.best_bid) / m * 1e4

    def depth(self, side: Side, levels: int | None = None) -> float:
        """Total resting size on the side we would consume when trading `side`.

        A SELL consumes bids; a BUY consumes asks.
        """
        book_side = self.bids if side is Side.SELL else self.asks
        if levels is not None:
            book_side = book_side[:levels]
        return sum(sz for _, sz in book_side)


@dataclass
class AlignedMarketState:
    """A single time-aligned snapshot across both venues.

    This is the row schema the synchronizer emits and the training
    parquet stores. Attribute names must match the feature columns
    used by alpha/features.enrich_features and the RL environment.
    """

    timestamp_ms: int = 0

    binance_mid: float = 0.0
    hyperliquid_mid: float = 0.0
    cross_venue_spread_bps: float = 0.0

    binance_bid_depth: float = 0.0
    binance_ask_depth: float = 0.0
    hl_bid_depth: float = 0.0
    hl_ask_depth: float = 0.0

    binance_trade_imbalance: float = 0.0
    hl_fill_imbalance: float = 0.0

    binance_spread_bps: float = 0.0
    hl_spread_bps: float = 0.0

    latency_ms: float = 0.0

    # Block-level adverse-selection signal:
    # notional of large same-direction CEX prints in the last block window.
    binance_large_print_btc: float = 0.0

    def as_dict(self) -> dict:
        return {
            "timestamp_ms": self.timestamp_ms,
            "binance_mid": self.binance_mid,
            "hyperliquid_mid": self.hyperliquid_mid,
            "cross_venue_spread_bps": self.cross_venue_spread_bps,
            "binance_bid_depth": self.binance_bid_depth,
            "binance_ask_depth": self.binance_ask_depth,
            "hl_bid_depth": self.hl_bid_depth,
            "hl_ask_depth": self.hl_ask_depth,
            "binance_trade_imbalance": self.binance_trade_imbalance,
            "hl_fill_imbalance": self.hl_fill_imbalance,
            "binance_spread_bps": self.binance_spread_bps,
            "hl_spread_bps": self.hl_spread_bps,
            "latency_ms": self.latency_ms,
            "binance_large_print_btc": self.binance_large_print_btc,
        }
