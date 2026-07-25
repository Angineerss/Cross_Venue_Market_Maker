"""
testnet_order.py — Testnet account check, funding, and order placement.

    python testnet_order.py                         # account balance check
    python testnet_order.py --fund                  # spot USDC → perp transfer
    python testnet_order.py --place                 # BUY test orders (default)
    python testnet_order.py --place --side SELL     # SELL test orders
    python testnet_order.py --place --sell          # same as --side SELL
    python testnet_order.py --place --side SELL --close  # HL: close position (reduce-only)
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from datetime import datetime
from pathlib import Path

from loguru import logger

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.config import load_config, load_env, setup_safe_logging
from src.oms import BinanceOMS, HyperliquidOMS
from src.secrets import credentials_status, is_secret_configured, mask_wallet, redact_dict, redact_text
from src.types import Side


def check_env() -> dict:
    """Validate .env without exposing secrets."""
    load_env()
    status = credentials_status()
    checks = {
        "binance_key": status["BINANCE_API_KEY"],
        "binance_secret": status["BINANCE_API_SECRET"],
        "hl_private_key": status["HYPERLIQUID_PRIVATE_KEY"],
        "hl_master": is_secret_configured("HYPERLIQUID_MASTER_ADDRESS") or is_secret_configured("HYPERLIQUID_WALLET_ADDRESS"),
        "binance_testnet": os.getenv("BINANCE_TESTNET", "true").lower() == "true",
        "hl_testnet": os.getenv("HYPERLIQUID_TESTNET", "true").lower() == "true",
    }
    checks["ready"] = checks["binance_key"] and checks["binance_secret"] and checks["hl_private_key"]
    return checks


async def check_accounts() -> dict:
    bn_testnet = os.getenv("BINANCE_TESTNET", "true").lower() == "true"
    hl_testnet = os.getenv("HYPERLIQUID_TESTNET", "true").lower() == "true"
    results: dict = {}

    bn = BinanceOMS(testnet=bn_testnet)
    if bn.is_configured:
        ping = await bn.ping()
        price = await bn.get_price("BTCUSDT")
        account = await bn.get_account()
        balances = {b["asset"]: float(b["free"]) for b in account.get("balances", []) if float(b["free"]) > 0}
        results["binance"] = {"testnet": bn_testnet, "ping": ping, "btc_price": price, "balances": balances}
        logger.info(f"Binance ({'testnet' if bn_testnet else 'mainnet'}): BTC=${price:,.2f}, balances={balances}")
    else:
        results["binance"] = {"error": "API keys not configured in .env"}
        logger.warning("Binance: API keys not configured")
    await bn.close()

    hl = HyperliquidOMS(testnet=hl_testnet)
    try:
        if hl.is_configured:
            ping = await hl.ping()
            mid = await hl.get_mid_price("BTC")
            balance = await hl.get_balance()
            results["hyperliquid"] = {
                "testnet": hl_testnet,
                "ping": ping,
                "btc_mid": mid,
                "balance": balance,
                "wallet": mask_wallet(hl.wallet_address),
            }
            logger.info(
                f"Hyperliquid ({'testnet' if hl_testnet else 'mainnet'}): "
                f"BTC=${mid:,.2f}, wallet={mask_wallet(hl.wallet_address)}, balance={balance}"
            )
        else:
            results["hyperliquid"] = {"error": "Private key not configured in .env"}
            logger.warning("Hyperliquid: private key not configured")
    finally:
        await hl.close()

    return results


async def place_test_orders(
    bn_qty: float = 0.001,
    hl_qty: float = 0.001,
    side: Side = Side.BUY,
    close: bool = False,
) -> dict:
    if os.getenv("BINANCE_TESTNET", "true").lower() != "true" or os.getenv("HYPERLIQUID_TESTNET", "true").lower() != "true":
        logger.error("SAFETY: Both BINANCE_TESTNET and HYPERLIQUID_TESTNET must be true")
        return {"error": "testnet flags must be true"}

    results: dict = {"side": side.value, "close": close}

    bn = BinanceOMS(testnet=True)
    if bn.is_configured:
        logger.info(f"Binance testnet: MARKET {side.value} {bn_qty} BTCUSDT")
        try:
            order = await bn.place_market_order("BTCUSDT", side, bn_qty)
            fill = bn.parse_fill(order)
            results["binance_order"] = {
                "side": side.value,
                "order_id": order.get("orderId"),
                "status": order.get("status"),
                "executed_qty": order.get("executedQty"),
                "fill_price": fill.price,
                "fill_qty": fill.qty,
            }
            logger.info(f"Binance order OK: {results['binance_order']}")
        except Exception as e:
            results["binance_order"] = {"error": redact_text(str(e))}
            logger.error(f"Binance order failed: {redact_text(str(e))}")
    else:
        results["binance_order"] = {"skipped": "not configured"}
    await bn.close()

    hl = HyperliquidOMS(testnet=True)
    if hl.is_configured:
        action = "CLOSE" if close else f"MARKET {side.value}"
        logger.info(f"Hyperliquid testnet: {action} {hl_qty} BTC")
        try:
            if close:
                order = await hl.close_position("BTC", hl_qty)
            else:
                order = await hl.place_market_order("BTC", side, hl_qty)
            results["hyperliquid_order"] = redact_dict(order)
            logger.info("Hyperliquid order OK")
        except Exception as e:
            results["hyperliquid_order"] = {"error": redact_text(str(e))}
            logger.error(f"Hyperliquid order failed: {redact_text(str(e))}")
    else:
        results["hyperliquid_order"] = {"skipped": "not configured"}
    await hl.close()

    return results


async def fund_hyperliquid_perp(hl_testnet: bool, config: dict) -> dict:
    """Transfer spot USDC to perp margin if needed."""
    hl = HyperliquidOMS(testnet=hl_testnet)
    try:
        if not hl.is_configured:
            return {"skipped": "not configured"}
        balance = await hl.get_balance()
        spot_usdc = balance.get("spot_usdc", 0.0)
        perp_value = balance.get("account_value", 0.0)
        min_perp = config.get("testnet", {}).get("hl_min_perp_usdc", 100.0)
        fund_amount = config.get("testnet", {}).get("hl_fund_amount_usdc", 200.0)

        logger.info(
            f"HL balance — spot USDC: ${spot_usdc:,.2f}, perp: ${perp_value:,.2f}, "
            f"total: ${balance.get('total_usdc', 0):,.2f}"
        )

        if spot_usdc > 0 and perp_value < min_perp:
            return await hl.fund_perp_from_spot(amount=fund_amount)
        return {"status": "skipped", "spot_usdc": spot_usdc, "perp_value": perp_value}
    finally:
        await hl.close()


async def main_async(args: argparse.Namespace) -> None:
    setup_safe_logging()
    env_check = check_env()
    logger.info(f"Environment check: {json.dumps({k: v for k, v in env_check.items()}, indent=2)}")

    if not env_check["ready"]:
        logger.error(
            "API keys not configured. Edit .env:\n"
            "  BINANCE_API_KEY=<testnet key>\n"
            "  BINANCE_API_SECRET=<testnet secret>\n"
            "  HYPERLIQUID_MASTER_ADDRESS=0x<MetaMask wallet with USDC>\n"
            "  HYPERLIQUID_PRIVATE_KEY=0x<API wallet private key>\n"
            "  BINANCE_TESTNET=true\n"
            "  HYPERLIQUID_TESTNET=true"
        )
        if not args.place:
            return

    results: dict = {"env": {k: v for k, v in env_check.items()}}
    config = load_config()

    if args.fund or config.get("testnet", {}).get("hl_auto_fund_perp", False):
        hl_testnet = os.getenv("HYPERLIQUID_TESTNET", "true").lower() == "true"
        results["hl_fund"] = await fund_hyperliquid_perp(hl_testnet, config)

    results["accounts"] = await check_accounts()

    if args.place:
        if not env_check["ready"]:
            logger.error("Cannot place orders — API keys not configured")
            return
        if not env_check["binance_testnet"] or not env_check["hl_testnet"]:
            logger.error("Refusing to place orders — testnet flags must be true")
            return
        side = Side.SELL if args.sell else Side.parse(args.side)
        logger.info(f"=== Placing testnet {side.value} orders ===")
        qty = args.hl_qty or config.get("testnet", {}).get("default_order_qty", 0.001)
        results["orders"] = await place_test_orders(
            args.bn_qty, qty, side=side, close=args.close
        )

    log_path = ROOT / config["paths"]["logs_dir"] / f"testnet_order_{datetime.now():%Y%m%d_%H%M%S}.json"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "w", encoding="utf-8") as f:
        json.dump(redact_dict(results), f, indent=2, default=str)
    logger.info(f"Results saved: {log_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Testnet order testing")
    parser.add_argument("--place", action="store_true", help="Place small testnet orders")
    parser.add_argument("--fund", action="store_true", help="Transfer HL spot USDC to perp margin")
    parser.add_argument("--side", choices=["BUY", "SELL"], default="BUY", help="Order side (default: BUY)")
    parser.add_argument("--sell", action="store_true", help="Shortcut for --side SELL")
    parser.add_argument(
        "--close",
        action="store_true",
        help="Hyperliquid: close existing position (reduce-only) instead of opening a short",
    )
    parser.add_argument("--bn-qty", type=float, default=0.001, help="Binance test order qty (BTC)")
    parser.add_argument("--hl-qty", type=float, default=0.001, help="Hyperliquid test order qty (BTC)")
    args = parser.parse_args()
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
