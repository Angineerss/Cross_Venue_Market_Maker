"""Fill simulator: converts a desired child order into a realistic fill.

Two fidelity levels, unified behind `simulate_fill`:

  1. LADDER fill  — walk a real order-book ladder [(price, size), ...] level
     by level. Used with MarketReplay (real Hyperliquid L2).

  2. DEPTH fill   — parametric power-law impact from a top-of-book depth
     summary (bid/ask depth in BTC). Used with aggregated market-state rows
     (synthetic / merged parquet) where we do not have the full ladder.

The simulator also models the phenomenon the whole project exists to study:

  * Non-linear temporary impact (power law ~ qty^alpha), NOT linear. The AC
    baseline is linear; the simulator is where reality's convex cost lives.

  * Cross-venue ADVERSE SELECTION. When a large same-direction CEX print has
    just happened, DEX makers cancel / HFTs skim liquidity, so the effective
    DEX depth shrinks and the price we get is worse. This is applied as a
    depletion multiplier calibrated from the block-level event study.
"""

from __future__ import annotations

from dataclasses import dataclass

from src.types import Side


@dataclass
class VenueFees:
    binance_taker_bps: float = 10.0
    hyperliquid_taker_bps: float = 3.5

    def fee_bps(self, venue: str) -> float:
        return self.binance_taker_bps if venue == "binance" else self.hyperliquid_taker_bps


@dataclass
class FillResult:
    venue: str
    filled_qty: float
    unfilled_qty: float
    avg_price: float
    slippage_cost: float   # signed cost vs reference mid, in quote currency (>=0 = adverse)
    fee: float
    levels_touched: int

    @property
    def notional(self) -> float:
        return self.filled_qty * self.avg_price


def _adverse_depletion(
    base_depth: float,
    large_print_btc: float,
    depletion_coef: float,
    max_depletion: float,
) -> float:
    """Fraction of resting depth that survives after a large CEX print.

    large_print_btc: size of recent same-direction CEX trade(s).
    Returns a multiplier in (1 - max_depletion, 1].
    """
    if large_print_btc <= 0 or base_depth <= 0:
        return 1.0
    intensity = large_print_btc / base_depth
    depletion = min(depletion_coef * intensity, max_depletion)
    return max(1.0 - depletion, 1e-6)


def simulate_ladder_fill(
    ladder: list[tuple[float, float]],
    qty: float,
    ref_mid: float,
    venue: str,
    fee_bps: float,
    side: Side,
    depth_multiplier: float = 1.0,
) -> FillResult:
    """Walk a real ladder. `ladder` is best-first (price, size).

    depth_multiplier < 1 shrinks each level's available size (adverse
    selection / cancels). Slippage cost is measured vs ref_mid.
    """
    remaining = qty
    notional = 0.0
    filled = 0.0
    levels = 0
    for price, size in ladder:
        if remaining <= 1e-12:
            break
        avail = size * depth_multiplier
        take = min(remaining, avail)
        if take <= 0:
            continue
        notional += take * price
        filled += take
        remaining -= take
        levels += 1

    if filled <= 0:
        return FillResult(venue, 0.0, qty, ref_mid, 0.0, 0.0, 0)

    avg_price = notional / filled
    # adverse slippage: for SELL we receive below mid; for BUY we pay above mid
    if side is Side.SELL:
        slippage_cost = (ref_mid - avg_price) * filled
    else:
        slippage_cost = (avg_price - ref_mid) * filled
    fee = abs(notional) * fee_bps / 1e4
    return FillResult(venue, filled, remaining, avg_price, max(slippage_cost, 0.0), fee, levels)


def simulate_depth_fill(
    top_depth_btc: float,
    ref_mid: float,
    qty: float,
    venue: str,
    fee_bps: float,
    side: Side,
    half_spread_bps: float,
    impact_coef: float,
    impact_exponent: float,
    depth_multiplier: float = 1.0,
) -> FillResult:
    """Parametric fill when only a depth summary is available.

    Non-linear temporary impact (power law):
        impact_bps = half_spread + impact_coef * (qty / eff_depth) ** exponent
    eff_depth is shrunk by depth_multiplier (adverse selection).
    """
    eff_depth = max(top_depth_btc * depth_multiplier, 1e-9)
    participation = qty / eff_depth
    impact_bps = half_spread_bps + impact_coef * (participation ** impact_exponent)
    # you never fill "beyond the book" here, but deep participation implies
    # partial fill risk; cap fill at ~ a few multiples of visible depth.
    fillable = min(qty, eff_depth * 5.0)
    unfilled = qty - fillable

    if side is Side.SELL:
        avg_price = ref_mid * (1.0 - impact_bps / 1e4)
        slippage_cost = (ref_mid - avg_price) * fillable
    else:
        avg_price = ref_mid * (1.0 + impact_bps / 1e4)
        slippage_cost = (avg_price - ref_mid) * fillable

    fee = abs(avg_price * fillable) * fee_bps / 1e4
    levels = int(min(participation, 20)) + 1
    return FillResult(venue, fillable, unfilled, avg_price, max(slippage_cost, 0.0), fee, levels)


class FillSimulator:
    """Stateless helper bundling fees + sim-config knobs."""

    def __init__(self, fees: VenueFees, sim_cfg: dict | None = None) -> None:
        self.fees = fees
        cfg = sim_cfg or {}
        self.half_spread_bps = float(cfg.get("binance_half_spread_bps", 0.5))
        self.impact_coef = float(cfg.get("impact_coef", 8.0))
        self.impact_exponent = float(cfg.get("impact_exponent", 0.6))
        # adverse-selection calibration (from block study; overridable)
        self.depletion_coef = float(cfg.get("adverse_depletion_coef", 0.4))
        self.max_depletion = float(cfg.get("adverse_max_depletion", 0.8))

    def depth_multiplier(self, venue: str, base_depth: float, large_print_btc: float) -> float:
        # adverse selection modelled on the DEX (Hyperliquid) side
        if venue != "hyperliquid":
            return 1.0
        return _adverse_depletion(
            base_depth, large_print_btc, self.depletion_coef, self.max_depletion
        )
