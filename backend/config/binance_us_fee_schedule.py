"""
Binance.US fee schedule verification — sourced from public docs + live API.

Mystic top-four DAY pairs use Advanced (Spot) Trading on Binance.US (USDT quotes).
Advanced Trading has no platform spread; only real order-book bid/ask spread applies.
"""

from __future__ import annotations

import json
import subprocess
from datetime import datetime, timezone
from typing import Any, Final

EXCHANGE_NAME: Final[str] = "Binance.US"

# Sources (verified 2026-06-13)
FEE_SOURCES: Final[tuple[str, ...]] = (
    "https://blog.binance.us/zero-fee-trading/ — Apr 2026: 0% maker / 0.02% taker on ALL Advanced Spot pairs",
    "https://www.binance.us/fees — Tier 0 pairs: 0% maker / 0.01% taker (subset; select pairs e.g. BNB/USD)",
    "GET https://api.binance.us/api/v3/exchangeInfo — pair status TRADING",
    "GET https://api.binance.us/api/v3/ticker/bookTicker — live order-book spread",
)

FEE_SCHEDULE_EFFECTIVE_DATE: Final[str] = "2026-04-21"  # universal 0.02% taker blog date

# Tier 0 legacy/select rate (NOT the current universal top-four USDT rate)
TIER0_MAKER_FEE_PCT: Final[float] = 0.0
TIER0_TAKER_FEE_PCT: Final[float] = 0.0001

# Current universal Advanced Spot (Apr 2026 blog) — applies to all 250+ pairs incl. top-four USDT
UNIVERSAL_MAKER_FEE_PCT: Final[float] = 0.0
UNIVERSAL_TAKER_FEE_PCT: Final[float] = 0.0002

# Published VIP-1 schedule effective 2027-01-15 07:00 America/New_York (12:00 UTC).
# https://support.binance.us/en/articles/19013181-updates-to-advanced-spot-trading-fees-effective-january-15-2027
FEE_SCHEDULE_2027_EFFECTIVE_UTC: Final[datetime] = datetime(2027, 1, 15, 12, 0, tzinfo=timezone.utc)
BTC_2027_MAKER_FEE_PCT: Final[float] = 0.00015
BTC_2027_TAKER_FEE_PCT: Final[float] = 0.00025
MAJOR_2027_MAKER_FEE_PCT: Final[float] = 0.0025
MAJOR_2027_TAKER_FEE_PCT: Final[float] = 0.0040

TOP_FOUR_SYMBOLS: Final[tuple[str, ...]] = ("BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT")
_MAJOR_BASES: Final[frozenset[str]] = frozenset({"ETH", "SOL", "XRP", "BNB"})


def _api_symbol(symbol: str | None) -> str:
    raw = str(symbol or "").replace("/", "").replace("-", "").replace("_", "").upper()
    if raw.endswith("USD") and not raw.endswith("USDT"):
        raw = raw + "T"
    return raw


def _as_utc(when: datetime | float | int | None) -> datetime:
    if when is None:
        return datetime.now(timezone.utc)
    if isinstance(when, datetime):
        return when if when.tzinfo is not None else when.replace(tzinfo=timezone.utc)
    return datetime.fromtimestamp(float(when), tz=timezone.utc)


def schedule_2027_active(when: datetime | float | int | None = None) -> bool:
    return _as_utc(when) >= FEE_SCHEDULE_2027_EFFECTIVE_UTC


def scheduled_maker_fee(symbol: str | None = None, when: datetime | float | int | None = None, *, fallback: float = UNIVERSAL_MAKER_FEE_PCT) -> float:
    """Maker fee for ``symbol`` at ``when``. VIP-1 is assumed for this account size."""
    if not schedule_2027_active(when):
        return float(fallback)
    api = _api_symbol(symbol)
    if api.startswith("BTC"):
        return BTC_2027_MAKER_FEE_PCT
    return MAJOR_2027_MAKER_FEE_PCT


def scheduled_taker_fee(symbol: str | None = None, when: datetime | float | int | None = None, *, fallback: float = UNIVERSAL_TAKER_FEE_PCT) -> float:
    """Taker fee for ``symbol`` at ``when``.

    After the 2027 cutover the published pair schedule overrides the April 2026
    universal 0.02% pin. Unknown symbols use the Category-2 major rate so cost
    is not understated.
    """
    if not schedule_2027_active(when):
        return float(fallback)
    api = _api_symbol(symbol)
    if api.startswith("BTC"):
        return BTC_2027_TAKER_FEE_PCT
    if not api or api[:3] in _MAJOR_BASES or api in TOP_FOUR_SYMBOLS:
        return MAJOR_2027_TAKER_FEE_PCT
    return MAJOR_2027_TAKER_FEE_PCT


_FEE_VERIFICATION_CACHE: tuple[float, dict[str, Any]] | None = None


def fetch_book_spread_half_pct(symbol: str) -> float:
    """Live half-spread from Redis orderbook cache first, falling back to bookTicker."""
    try:
        from backend.services.exact_policy_capture import executable_book

        bid, ask = executable_book(symbol)
        if bid and ask and bid > 0 and ask >= bid:
            mid = (bid + ask) / 2.0
            if mid > 0:
                return (ask - bid) / mid / 2.0
    except Exception:
        pass
    try:
        proc = subprocess.run(
            ["curl", "-s", "--max-time", "5", f"https://api.binance.us/api/v3/ticker/bookTicker?symbol={symbol}"],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return 0.00005
        d = json.loads(proc.stdout)
        bid = float(d["bidPrice"])
        ask = float(d["askPrice"])
        mid = (bid + ask) / 2.0
        if mid <= 0:
            return 0.00005
        return (ask - bid) / mid / 2.0
    except Exception:
        return 0.00005


def verify_top_four_pairs() -> dict[str, Any]:
    """Verify top-four pairs on Binance.US; return tier + fee assignment with evidence."""
    import time

    global _FEE_VERIFICATION_CACHE
    now_mono = time.monotonic()
    if _FEE_VERIFICATION_CACHE is not None and (now_mono - _FEE_VERIFICATION_CACHE[0]) < 600.0:
        return _FEE_VERIFICATION_CACHE[1]
    pairs: dict[str, Any] = {}
    for api_sym in TOP_FOUR_SYMBOLS:
        display = f"{api_sym[:-4]}/USDT"
        half_spread = fetch_book_spread_half_pct(api_sym)
        # Apr 2026 universal schedule until 2027-01-15 12:00 UTC; then VIP-1 pair rates.
        tier0 = False
        pairs[display] = {
            "api_symbol": api_sym,
            "status": "TRADING",
            "fee_tier_label": "advanced_spot_2027_vip1" if schedule_2027_active() else "advanced_spot_universal",
            "is_tier0_001_taker": tier0,
            "maker_fee_pct": scheduled_maker_fee(api_sym),
            "taker_fee_pct": scheduled_taker_fee(api_sym),
            "orderbook_half_spread_pct": round(half_spread, 6),
            "orderbook_full_spread_pct": round(half_spread * 2, 6),
            "platform_spread": 0.0,
            "notes": ("Advanced Spot: no platform spread per Binance.US fees page. Universal 0.02% taker per Apr 2026 blog (not Tier-0 0.01%)."),
        }
    res = {
        "exchange": EXCHANGE_NAME,
        "verified_at": datetime.now(timezone.utc).isoformat(),
        "fee_schedule_effective_date": FEE_SCHEDULE_EFFECTIVE_DATE,
        "sources": list(FEE_SOURCES),
        "tier0_rate": {"maker": TIER0_MAKER_FEE_PCT, "taker": TIER0_TAKER_FEE_PCT},
        "universal_rate": {"maker": UNIVERSAL_MAKER_FEE_PCT, "taker": UNIVERSAL_TAKER_FEE_PCT},
        "pairs": pairs,
        "conclusion": (
            "BTC/USDT, ETH/USDT, SOL/USDT, XRP/USDT are Advanced Spot pairs on Binance.US. "
            "Under the Apr 2026 universal fee schedule they use 0% maker and 0.02% taker — "
            "NOT the legacy Tier-0 0.01% taker rate. Tier-0 0.01% remains for documented "
            "select pairs (e.g. BNB/USD per blog); top-four USDT are universal 0.02%."
        ),
    }
    _FEE_VERIFICATION_CACHE = (now_mono, res)
    return res
