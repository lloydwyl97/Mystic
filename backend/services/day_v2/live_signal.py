"""DAY V2 live signal evaluation.

Deterministic setup detection, originally ported from the event-driven
replay (scripts/research/day_v2_replay.py @ a88479a). BREAKOUT_CONTINUATION
breaks the prior 20 closed bars' high; EXHAUSTION_MR is a long reversal after
a downside momentum spike.

Only closed OHLCV bars are consumed — no look-ahead. Returns DayV2Signal
or None. The caller is responsible for ensuring the bar list is ordered
oldest-first and the last element is the most recently *closed* 15m bar.

No shadow checks here. This module is part of the live engine.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from backend.services.day_v2.winner_contract import atr_from_bars, move_potential, structural_objective

# ---------------------------------------------------------------------------
# Setup family constants (must match replay and config)
# ---------------------------------------------------------------------------

SETUP_HTF_TREND_PULLBACK = "HTF_TREND_PULLBACK"
SETUP_BREAKOUT_CONTINUATION = "BREAKOUT_CONTINUATION"
SETUP_RANGE_BOUNCE = "RANGE_BOUNCE"
SETUP_VWAP_REVERSION = "VWAP_REVERSION"
SETUP_EXHAUSTION_MR = "EXHAUSTION_MR"

SETUP_REVERSAL_BREAKOUT = "REVERSAL_BREAKOUT"

ENABLED_SETUPS: frozenset[str] = frozenset(
    {
        SETUP_HTF_TREND_PULLBACK,
        SETUP_BREAKOUT_CONTINUATION,
        SETUP_RANGE_BOUNCE,
        SETUP_VWAP_REVERSION,
        SETUP_EXHAUSTION_MR,
        SETUP_REVERSAL_BREAKOUT,
    }
)

BREAKOUT_LOOKBACK_BARS = 20
BREAKOUT_BUFFER = 1.001
EXHAUSTION_SPIKE_PCT = 0.02


def prior_structure_high(highs: list[float], lookback: int = BREAKOUT_LOOKBACK_BARS) -> float | None:
    """Highest high of the ``lookback`` closed bars before the last (signal) bar."""
    if len(highs) < lookback + 1:
        return None
    return max(highs[-(lookback + 1) : -1])


def prior_structure_low(lows: list[float], lookback: int = BREAKOUT_LOOKBACK_BARS) -> float | None:
    if len(lows) < lookback + 1:
        return None
    return min(lows[-(lookback + 1) : -1])


@dataclass(frozen=True)
class DayV2Signal:
    """Entry signal produced by DAY V2 deterministic setup detection."""

    symbol: str  # normalized, e.g. "BTCUSDT"
    setup: str  # e.g. "HTF_TREND_PULLBACK"
    regime: str  # "bull" | "bear" | "neutral"
    structural_anchor: float  # price below which thesis is invalid
    target_price: float  # objective completion price
    atr: float  # 14-period ATR of the signal bar
    signal_bar_ts: int  # timestamp of the closed 15m bar that fired
    h1_bullish: bool
    opportunity_id: str  # deterministic 16-char hex ID for this opportunity
    atr_1h: float = 0.0  # 14-period ATR of closed 1h bars (runner distance unit)
    objective_structural: float = 0.0  # setup-specific structural objective level
    move_potential: float = 0.0  # objective distance in 1h-ATR units (ranking telemetry)


def _signal_bar_ts(bar: dict[str, Any]) -> int:
    """Resolve the completed signal-bar timestamp to epoch seconds (never 0 when known).

    ``load_closed_bars`` returns the raw DB datetime string in ``ts`` and the
    parsed epoch in ``ts_epoch``. Earlier code read ``ts`` as a number and
    silently persisted ``signal_bar_ts = 0`` on every live intent. Prefer the
    epoch field, then a numeric ``ts``, then a datetime-string parse.
    """
    for key in ("ts_epoch", "ts"):
        value = bar.get(key)
        if isinstance(value, bool):
            continue
        if isinstance(value, (int, float)) and float(value) > 0:
            return int(value)
        if isinstance(value, str) and value.strip():
            text = value.strip()
            try:
                num = float(text)
                if num > 0:
                    return int(num)
            except (TypeError, ValueError):
                pass
            for fmt in ("%Y-%m-%d %H:%M:%S.%f", "%Y-%m-%d %H:%M:%S"):
                try:
                    return int(datetime.strptime(text, fmt).replace(tzinfo=timezone.utc).timestamp())
                except ValueError:
                    continue
    return 0


def _compare_ts(bar: dict[str, Any]) -> float:
    """Epoch seconds for bar-ordering comparisons (mixed-format safe).

    Production bars carry the raw DB string in ``ts``; synthetic/test bars
    may carry numeric epochs. Comparing them directly raises TypeError and
    kills the whole evaluation cycle, so normalize through ``_signal_bar_ts``.
    """
    try:
        return float(_signal_bar_ts(bar))
    except (TypeError, ValueError):
        return 0.0


def _opportunity_id(symbol: str, setup: str, anchor: float) -> str:
    """Deterministic opportunity ID from symbol + setup + rounded anchor.

    Two repeated signals with the same setup family and structural anchor
    level (±0.001%) receive the same opportunity ID. This implements the
    continuity requirement: one continuous move cannot be repeatedly
    scalped under different IDs.
    """
    # Round anchor to 4 sig figs to tolerate minor float drift
    anchor_key = f"{anchor:.4g}"
    raw = f"DAY_V2:{symbol}:{setup}:{anchor_key}"
    return hashlib.sha1(raw.encode()).hexdigest()[:16].upper()


# ---------------------------------------------------------------------------
# Indicator helpers (identical to qualifying replay — no look-ahead)
# ---------------------------------------------------------------------------


def _sma(closes: list[float], n: int) -> float | None:
    if len(closes) < n:
        return None
    return sum(closes[-n:]) / n


def _rsi(closes: list[float], n: int = 14) -> float | None:
    if len(closes) < n + 1:
        return None
    diffs = [closes[i] - closes[i - 1] for i in range(len(closes) - n, len(closes))]
    gains = [max(0.0, d) for d in diffs]
    losses = [max(0.0, -d) for d in diffs]
    avg_gain = sum(gains) / n
    avg_loss = sum(losses) / n
    if avg_loss == 0:
        return 100.0
    rs = avg_gain / avg_loss
    return 100.0 - 100.0 / (1.0 + rs)


def _atr(highs: list[float], lows: list[float], closes: list[float], n: int = 14) -> float | None:
    if len(highs) < n + 1:
        return None
    trs = []
    for i in range(len(highs) - n, len(highs)):
        prev_c = closes[i - 1]
        tr = max(highs[i] - lows[i], abs(highs[i] - prev_c), abs(lows[i] - prev_c))
        trs.append(tr)
    return sum(trs) / n


def _bb_pct(closes: list[float], n: int = 20, k: float = 2.0) -> float | None:
    """Bollinger Band percent-B: 0 = lower band, 1 = upper band."""
    if len(closes) < n:
        return None
    window = closes[-n:]
    mean = sum(window) / n
    std = math.sqrt(sum((c - mean) ** 2 for c in window) / n)
    if std == 0:
        return 0.5
    lower = mean - k * std
    upper = mean + k * std
    return (closes[-1] - lower) / (upper - lower)


# ---------------------------------------------------------------------------
# Setup detection — no look-ahead, only bars[0..idx] visible
# ---------------------------------------------------------------------------


def _detect_all_setups(
    *,
    bars_15m: list[dict[str, Any]],
    bars_1h: list[dict[str, Any]],
    bars_4h: list[dict[str, Any]],
    idx: int,
) -> list[tuple[str, float, float, str, bool]]:
    """Evaluate all matching setup families at closed bar idx (causal: bars[0..idx] only)."""
    if idx < 30:
        return []

    b0 = bars_15m[idx]  # the just-closed signal bar
    b1 = bars_15m[idx - 1]
    b2 = bars_15m[idx - 2]

    c0 = float(b0["close"])
    l0 = float(b0["low"])

    window_start = max(0, idx - 50)
    closes_15m = [float(b["close"]) for b in bars_15m[window_start : idx + 1]]
    highs_15m = [float(b["high"]) for b in bars_15m[window_start : idx + 1]]
    lows_15m = [float(b["low"]) for b in bars_15m[window_start : idx + 1]]

    rsi = _rsi(closes_15m, 14)
    atr = _atr(highs_15m, lows_15m, closes_15m, 14)
    bb = _bb_pct(closes_15m, 20, 2.0)
    sma20 = _sma(closes_15m, 20)
    low20 = min(lows_15m[-20:]) if len(lows_15m) >= 20 else None
    prior_high = prior_structure_high(highs_15m)

    if rsi is None or atr is None or bb is None or sma20 is None:
        return []

    # 4H regime: last 4H bar relative to 10-bar SMA
    regime = "neutral"
    ts0 = _compare_ts(b0)
    if bars_4h:
        h4_past = [b for b in bars_4h if _compare_ts(b) <= ts0]
        if len(h4_past) >= 10:
            h4_closes = [float(b["close"]) for b in h4_past[-11:]]
            h4_sma10 = _sma(h4_closes, 10)
            last_4h = h4_closes[-1]
            if h4_sma10:
                if last_4h > h4_sma10 * 1.005:
                    regime = "bull"
                elif last_4h < h4_sma10 * 0.995:
                    regime = "bear"

    # 1H context: last 1H close vs 5 bars ago
    h1_bullish = False
    if bars_1h:
        h1_past = [b for b in bars_1h if _compare_ts(b) <= ts0]
        if len(h1_past) >= 5:
            h1_closes = [float(b["close"]) for b in h1_past[-6:]]
            h1_bullish = h1_closes[-1] > h1_closes[-5]

    b1c = float(b1["close"])
    b2c = float(b2["close"])
    matched: list[tuple[str, float, float, str, bool]] = []

    # 1. HTF_TREND_PULLBACK
    # Bull 4H + 1H bullish + first green bar + near SMA20 + RSI recovering
    if regime == "bull" and h1_bullish and c0 > b1c and c0 < sma20 * 1.005 and 30 < rsi < 55 and SETUP_HTF_TREND_PULLBACK in ENABLED_SETUPS:
        anchor = c0 - 1.5 * atr
        target = c0 + 2.5 * atr
        matched.append((SETUP_HTF_TREND_PULLBACK, anchor, target, regime, h1_bullish))

    # 2. RANGE_BOUNCE
    # Near-range-low + low BB + oversold RSI + first green bar
    if regime in ("neutral", "bear") and low20 is not None and c0 > b1c and c0 < low20 * 1.005 and bb < 0.30 and rsi < 45 and SETUP_RANGE_BOUNCE in ENABLED_SETUPS:
        anchor = low20 * 0.995
        target = c0 + 2.0 * atr
        matched.append((SETUP_RANGE_BOUNCE, anchor, target, regime, h1_bullish))

    # 3. BREAKOUT_CONTINUATION
    # Decisive close above the high of the 20 closed bars BEFORE the signal bar,
    # two consecutive up bars OR a >=1.0x ATR expansion breakout candle; allows
    # rebound breakouts out of bear 4H when 1H structure has already turned bullish,
    # and bounds structural extension above prior_high rather than penalizing low-loss consolidation RSI.
    breakout_regime_ok = regime in ("bull", "neutral") or h1_bullish
    breakout_impulse_ok = c0 > b1c and (b1c > b2c or (c0 - b1c) >= 1.0 * atr)
    max_breakout_ext = (prior_high * max(1.035, 1.0 + 4.0 * (atr / max(prior_high, 1e-9)))) if prior_high is not None else 0.0
    if breakout_regime_ok and prior_high is not None and (prior_high * BREAKOUT_BUFFER) < c0 <= max_breakout_ext and breakout_impulse_ok and SETUP_BREAKOUT_CONTINUATION in ENABLED_SETUPS:
        anchor = prior_high * 0.995
        target = c0 + 2.5 * atr
        matched.append((SETUP_BREAKOUT_CONTINUATION, anchor, target, regime, h1_bullish))

    # 4. VWAP_REVERSION
    # Oversold bounce after a decline, target SMA20
    if regime in ("bull", "neutral") and c0 > b1c and b1c < b2c and 20 < rsi < 40 and SETUP_VWAP_REVERSION in ENABLED_SETUPS:
        anchor = l0 * 0.998
        target = sma20
        if target > c0 * 1.003:
            matched.append((SETUP_VWAP_REVERSION, anchor, target, regime, h1_bullish))

    # 5. EXHAUSTION_MR — long mean reversion after a downside momentum spike.
    # The prior bar closed >= 2% below the bar before it with RSI already weak
    # (capitulation); the signal bar reverses up. Target is the SMA20 mean above.
    closes_prior = closes_15m[:-1]
    rsi_prior = _rsi(closes_prior, 14) if len(closes_prior) >= 15 else None
    if rsi_prior is not None and rsi_prior < 45 and b1c < b2c * (1.0 - EXHAUSTION_SPIKE_PCT) and c0 > b1c and rsi < 50 and SETUP_EXHAUSTION_MR in ENABLED_SETUPS:
        anchor = l0 * 0.997
        target = sma20
        if target > c0 * 1.002:
            matched.append((SETUP_EXHAUSTION_MR, anchor, target, regime, h1_bullish))

    # 6. REVERSAL_BREAKOUT — the prior bar closed down, and this bar closes
    # through that bar's high without already being a 20-bar continuation break.
    prior_bar_high = float(b1["high"])
    already_breakout = any(item[0] == SETUP_BREAKOUT_CONTINUATION for item in matched)
    if not already_breakout and b1c < b2c and c0 > prior_bar_high and prior_high is not None and c0 <= prior_high * BREAKOUT_BUFFER and SETUP_REVERSAL_BREAKOUT in ENABLED_SETUPS:
        anchor = l0
        target = c0 + 2.0 * atr
        matched.append((SETUP_REVERSAL_BREAKOUT, anchor, target, regime, h1_bullish))

    return matched


def _detect_setup(
    *,
    bars_15m: list[dict[str, Any]],
    bars_1h: list[dict[str, Any]],
    bars_4h: list[dict[str, Any]],
    idx: int,
) -> tuple[str, float, float, str, bool] | None:
    """Evaluate setup families at the closed bar at position idx.

    Returns (setup_name, structural_anchor, target_price, regime, h1_bullish)
    or None.

    Uses ONLY bars[0..idx]. Caller must not pass future bars.
     Note: EXHAUSTION_MR is a long mean reversion after a downside momentum spike:
    b1c < b2c * (1.0 - EXHAUSTION_SPIKE_PCT) and c0 > b1c.
    """
    hits = _detect_all_setups(bars_15m=bars_15m, bars_1h=bars_1h, bars_4h=bars_4h, idx=idx)
    return hits[0] if hits else None


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def evaluate_entry_signal(
    symbol: str,
    bars_15m: list[dict[str, Any]],
    bars_1h: list[dict[str, Any]],
    bars_4h: list[dict[str, Any]],
) -> DayV2Signal | None:
    """Evaluate the most recent closed 15m bar for a DAY V2 entry signal.

    Args:
        symbol: Normalised symbol string, e.g. "BTCUSDT".
        bars_15m: Closed 15m bars, oldest-first. Last element = most recently closed.
        bars_1h:  Closed 1H bars, oldest-first.
        bars_4h:  Closed 4H bars, oldest-first.

    Returns:
        DayV2Signal if a setup fires on the last closed bar, else None.
    """
    if len(bars_15m) < 32:
        return None

    idx = len(bars_15m) - 1  # evaluate the most recently closed bar

    # Compute ATR for the signal bar (same window used by detect_setup)
    window_start = max(0, idx - 50)
    highs = [float(b["high"]) for b in bars_15m[window_start : idx + 1]]
    lows = [float(b["low"]) for b in bars_15m[window_start : idx + 1]]
    closes = [float(b["close"]) for b in bars_15m[window_start : idx + 1]]
    atr = _atr(highs, lows, closes, 14)
    if not atr or atr <= 0:
        return None

    result = _detect_setup(
        bars_15m=bars_15m,
        bars_1h=bars_1h,
        bars_4h=bars_4h,
        idx=idx,
    )
    if result is None:
        return None

    setup_name, anchor, target, regime, h1_bullish = result
    return _pack_signal(symbol, setup_name, regime, anchor, target, atr, int(_signal_bar_ts(bars_15m[idx])), h1_bullish, bars_15m, bars_1h, bars_4h)


def evaluate_all_entry_signals(
    symbol: str,
    bars_15m: list[dict[str, Any]],
    bars_1h: list[dict[str, Any]],
    bars_4h: list[dict[str, Any]],
) -> list[DayV2Signal]:
    """Return every setup family whose detector fired on the last closed 15m bar."""
    if len(bars_15m) < 32:
        return []
    try:
        idx = len(bars_15m) - 1
        window_start = max(0, idx - 50)
        highs = [float(b["high"]) for b in bars_15m[window_start : idx + 1]]
        lows = [float(b["low"]) for b in bars_15m[window_start : idx + 1]]
        closes = [float(b["close"]) for b in bars_15m[window_start : idx + 1]]
    except (KeyError, TypeError, ValueError):
        return []
    atr = _atr(highs, lows, closes, 14)
    if not atr or atr <= 0:
        return []
    hits = _detect_all_setups(bars_15m=bars_15m, bars_1h=bars_1h, bars_4h=bars_4h, idx=idx)
    bar_ts = int(_signal_bar_ts(bars_15m[idx]))
    return [_pack_signal(symbol, setup_name, regime, anchor, target, atr, bar_ts, h1_bullish, bars_15m, bars_1h, bars_4h) for setup_name, anchor, target, regime, h1_bullish in hits]


def _pack_signal(
    symbol: str,
    setup_name: str,
    regime: str,
    anchor: float,
    target: float,
    atr: float,
    bar_ts: int,
    h1_bullish: bool,
    bars_15m: list[dict[str, Any]],
    bars_1h: list[dict[str, Any]],
    bars_4h: list[dict[str, Any]],
) -> DayV2Signal:
    atr_1h = atr_from_bars(bars_1h)
    objective_struct = structural_objective(setup_name, bars_15m, bars_1h, bars_4h)
    ref_price = float(bars_15m[-1]["close"])
    opp_anchor = anchor
    if setup_name in (SETUP_VWAP_REVERSION, SETUP_EXHAUSTION_MR, SETUP_HTF_TREND_PULLBACK) and len(bars_15m) >= 20:
        try:
            opp_anchor = min(float(b["low"]) for b in bars_15m[-20:])
        except (KeyError, TypeError, ValueError):
            opp_anchor = anchor
    return DayV2Signal(
        symbol=symbol,
        setup=setup_name,
        regime=regime,
        structural_anchor=anchor,
        target_price=target,
        atr=atr,
        signal_bar_ts=bar_ts,
        h1_bullish=h1_bullish,
        opportunity_id=_opportunity_id(symbol, setup_name, opp_anchor),
        atr_1h=atr_1h,
        objective_structural=objective_struct,
        move_potential=move_potential(setup_name, ref_price, atr_1h, objective_struct),
    )


def context_entry_signals(
    symbol: str,
    bars_15m: list[dict[str, Any]],
    bars_1h: list[dict[str, Any]],
    bars_4h: list[dict[str, Any]],
) -> list[DayV2Signal]:
    """One structural candidate per setup family.

    RSI, candle color, regime and trend are stored as the candidate's context.
    They do not decide whether the candidate exists. A family is omitted only
    when its structural objective cannot be formed from the closed bars.
    """
    if len(bars_15m) < 32:
        return []
    try:
        idx = len(bars_15m) - 1
        b0 = bars_15m[idx]
        c0 = float(b0["close"])
        l0 = float(b0["low"])
        window_start = max(0, idx - 50)
        closes = [float(b["close"]) for b in bars_15m[window_start : idx + 1]]
        highs = [float(b["high"]) for b in bars_15m[window_start : idx + 1]]
        lows = [float(b["low"]) for b in bars_15m[window_start : idx + 1]]
    except (KeyError, TypeError, ValueError):
        return []
    atr = _atr(highs, lows, closes, 14)
    sma20 = _sma(closes, 20)
    if not atr or atr <= 0 or c0 <= 0 or sma20 is None:
        return []
    ts0 = _compare_ts(b0)
    regime = "neutral"
    if bars_4h:
        h4_past = [b for b in bars_4h if _compare_ts(b) <= ts0]
        if len(h4_past) >= 10:
            h4_closes = [float(b["close"]) for b in h4_past[-11:]]
            h4_sma10 = _sma(h4_closes, 10)
            if h4_sma10:
                if h4_closes[-1] > h4_sma10 * 1.005:
                    regime = "bull"
                elif h4_closes[-1] < h4_sma10 * 0.995:
                    regime = "bear"
    h1_bullish = False
    if bars_1h:
        h1_past = [b for b in bars_1h if _compare_ts(b) <= ts0]
        if len(h1_past) >= 5:
            h1_closes = [float(b["close"]) for b in h1_past[-6:]]
            h1_bullish = h1_closes[-1] > h1_closes[-5]
    low20 = min(lows[-20:]) if len(lows) >= 20 else None
    prior_high = prior_structure_high(highs)
    bar_ts = int(_signal_bar_ts(b0))
    specs: list[tuple[str, float, float]] = []
    if SETUP_HTF_TREND_PULLBACK in ENABLED_SETUPS:
        specs.append((SETUP_HTF_TREND_PULLBACK, c0 - 1.5 * atr, c0 + 2.5 * atr))
    if low20 is not None and SETUP_RANGE_BOUNCE in ENABLED_SETUPS:
        specs.append((SETUP_RANGE_BOUNCE, low20 * 0.995, c0 + 2.0 * atr))
    if prior_high is not None and SETUP_BREAKOUT_CONTINUATION in ENABLED_SETUPS:
        specs.append((SETUP_BREAKOUT_CONTINUATION, prior_high * 0.995, c0 + 2.0 * atr))
    if sma20 > c0 * 1.003 and SETUP_VWAP_REVERSION in ENABLED_SETUPS:
        specs.append((SETUP_VWAP_REVERSION, l0 * 0.998, sma20))
    if sma20 > c0 * 1.002 and SETUP_EXHAUSTION_MR in ENABLED_SETUPS:
        specs.append((SETUP_EXHAUSTION_MR, l0 * 0.997, sma20))
    return [_pack_signal(symbol, name, regime, anchor, target, atr, bar_ts, h1_bullish, bars_15m, bars_1h, bars_4h) for name, anchor, target in specs]


def explain_no_signal(
    symbol: str,
    bars_15m: list[dict[str, Any]],
    bars_1h: list[dict[str, Any]],
    bars_4h: list[dict[str, Any]],
) -> dict[str, Any]:
    """Closest setup and the exact unmet conditions. Thresholds are unchanged."""
    _ = symbol
    if len(bars_15m) < 32:
        return {"closest": "no_setup", "unmet": [f"bars_15m={len(bars_15m)}<32"], "checks": []}
    idx = len(bars_15m) - 1
    b0 = bars_15m[idx]
    b1 = bars_15m[idx - 1]
    b2 = bars_15m[idx - 2]
    c0 = float(b0["close"])
    l0 = float(b0["low"])
    b1c = float(b1["close"])
    b2c = float(b2["close"])
    window_start = max(0, idx - 50)
    closes = [float(b["close"]) for b in bars_15m[window_start : idx + 1]]
    highs = [float(b["high"]) for b in bars_15m[window_start : idx + 1]]
    lows = [float(b["low"]) for b in bars_15m[window_start : idx + 1]]
    rsi = _rsi(closes, 14)
    atr = _atr(highs, lows, closes, 14)
    bb = _bb_pct(closes, 20, 2.0)
    sma20 = _sma(closes, 20)
    if rsi is None or atr is None or bb is None or sma20 is None:
        return {"closest": "missing_stale_data", "unmet": ["indicator_unavailable"], "checks": []}
    low20 = min(lows[-20:]) if len(lows) >= 20 else None
    prior_high = prior_structure_high(highs)
    ts0 = _compare_ts(b0)
    regime = "neutral"
    if bars_4h:
        h4_past = [b for b in bars_4h if _compare_ts(b) <= ts0]
        if len(h4_past) >= 10:
            h4_closes = [float(b["close"]) for b in h4_past[-11:]]
            h4_sma10 = _sma(h4_closes, 10)
            if h4_sma10:
                if h4_closes[-1] > h4_sma10 * 1.005:
                    regime = "bull"
                elif h4_closes[-1] < h4_sma10 * 0.995:
                    regime = "bear"
    h1_bullish = False
    if bars_1h:
        h1_past = [b for b in bars_1h if _compare_ts(b) <= ts0]
        if len(h1_past) >= 5:
            h1_closes = [float(b["close"]) for b in h1_past[-6:]]
            h1_bullish = h1_closes[-1] > h1_closes[-5]
    checks = [
        {
            "setup": SETUP_HTF_TREND_PULLBACK,
            "unmet": [
                item
                for item, ok in (
                    ("regime!=bull", regime == "bull"),
                    ("1h_not_bullish", h1_bullish),
                    ("not_green", c0 > b1c),
                    ("not_near_sma20", c0 < sma20 * 1.005),
                    ("rsi_not_30_55", 30 < rsi < 55),
                )
                if not ok
            ],
        },
        {
            "setup": SETUP_RANGE_BOUNCE,
            "unmet": [
                item
                for item, ok in (
                    ("regime_not_neutral_or_bear", regime in ("neutral", "bear")),
                    ("no_low20", low20 is not None),
                    ("not_green", c0 > b1c),
                    ("not_near_range_low", low20 is not None and c0 < low20 * 1.005),
                    ("bb_not_below_0.30", bb < 0.30),
                    ("rsi_not_below_45", rsi < 45),
                )
                if not ok
            ],
        },
        {
            "setup": SETUP_BREAKOUT_CONTINUATION,
            "unmet": [
                item
                for item, ok in (
                    ("regime_not_bull_neutral_or_1h_bullish", regime in ("bull", "neutral") or h1_bullish),
                    ("no_prior_high20", prior_high is not None),
                    ("close_not_above_prior_20bar_high", prior_high is not None and c0 > prior_high * BREAKOUT_BUFFER),
                    (
                        "breakout_overextended",
                        prior_high is not None and c0 <= prior_high * max(1.035, 1.0 + 4.0 * (atr / max(prior_high, 1e-9))),
                    ),
                    ("not_breakout_impulse", c0 > b1c and (b1c > b2c or (c0 - b1c) >= 1.0 * atr)),
                )
                if not ok
            ],
        },
        {
            "setup": SETUP_VWAP_REVERSION,
            "unmet": [
                item
                for item, ok in (
                    ("regime_not_bull_or_neutral", regime in ("bull", "neutral")),
                    ("not_green", c0 > b1c),
                    ("prior_not_red", b1c < b2c),
                    ("rsi_not_20_40", 20 < rsi < 40),
                    ("target_not_above_close", sma20 > c0 * 1.003),
                )
                if not ok
            ],
        },
        {
            "setup": SETUP_EXHAUSTION_MR,
            "unmet": [
                item
                for item, ok in (
                    ("prior_rsi_unavailable_or_not_below_45", (_rsi(closes[:-1], 14) or 100) < 45),
                    ("prior_bar_not_downside_spike", b1c < b2c * (1.0 - EXHAUSTION_SPIKE_PCT)),
                    ("not_reversing_up", c0 > b1c),
                    ("rsi_not_below_50", rsi < 50),
                    ("target_not_above_close", sma20 > c0 * 1.002),
                )
                if not ok
            ],
        },
    ]
    ranked = sorted(checks, key=lambda item: len(item["unmet"]))
    closest = ranked[0]
    return {
        "closest": closest["setup"] if closest["unmet"] else "signaled",
        "unmet": closest["unmet"],
        "regime": regime,
        "rsi": rsi,
        "h1_bullish": h1_bullish,
        "checks": checks,
        "anchor_low": l0,
    }


def day_state_features(bars_15m: list[dict[str, Any]], bars_1h: list[dict[str, Any]], setup: str) -> dict[str, float]:
    """Causal state of the last closed bar. Setup is one feature, not an edge.

    Every input is known at the decision. An unavailable indicator yields an
    empty dict, and an empty dict adds nothing to the learned net.
    """
    if len(bars_15m) < 32:
        return {}
    try:
        closes = [float(b["close"]) for b in bars_15m[-51:]]
    except (KeyError, TypeError, ValueError):
        return {}
    try:
        highs = [float(b["high"]) for b in bars_15m[-51:]]
        lows = [float(b["low"]) for b in bars_15m[-51:]]
    except (KeyError, TypeError, ValueError):
        return {}
    price = closes[-1]
    if price <= 0:
        return {}
    rsi = _rsi(closes, 14)
    atr = _atr(highs, lows, closes, 14)
    bb = _bb_pct(closes, 20, 2.0)
    sma20 = _sma(closes, 20)
    if rsi is None or atr is None or bb is None or sma20 is None:
        return {}
    h1_ret = 0.0
    atr_1h = 0.0
    if len(bars_1h) >= 6:
        h1 = [float(b["close"]) for b in bars_1h[-6:]]
        if h1[0] > 0:
            h1_ret = (h1[-1] - h1[0]) / h1[0]
        h1_atr = _atr([float(b["high"]) for b in bars_1h[-16:]], [float(b["low"]) for b in bars_1h[-16:]], [float(b["close"]) for b in bars_1h[-16:]], 14)
        if h1_atr and price > 0:
            atr_1h = h1_atr / price
    low20 = min(lows[-20:])
    high20 = max(highs[-20:])
    span = high20 - low20
    sma20_dist = (price - sma20) / price
    vwap20_dist = sma20_dist
    try:
        vols20 = [max(0.0, float(b.get("volume") or 0.0)) for b in bars_15m[-20:]]
        vol_sum = sum(vols20)
        if vol_sum > 0.0:
            tp_vol = sum(((highs[-20 + i] + lows[-20 + i] + closes[-20 + i]) / 3.0) * vols20[i] for i in range(20))
            vwap20_dist = (price - (tp_vol / vol_sum)) / price
    except (TypeError, ValueError):
        vwap20_dist = sma20_dist
    ret4_15m = (price - closes[-5]) / price if len(closes) >= 5 and closes[-5] > 0 else (price - closes[-2]) / price
    atr15_pct = atr / price
    vol_expansion = (atr15_pct / max(0.5 * atr_1h, 1e-5)) - 1.0 if atr_1h > 0.0 else 0.0
    name = str(setup or "").upper()
    return {
        "atr15_pct": atr15_pct,
        "atr1h_pct": atr_1h,
        "vol_expansion": vol_expansion,
        "rsi": rsi / 100.0,
        "bb_pct": bb,
        "sma20_dist": sma20_dist,
        "vwap20_dist": vwap20_dist,
        "h1_ret": h1_ret,
        "ret4_15m": ret4_15m,
        "bar_return": (price - closes[-2]) / price,
        "range_location": (price - low20) / span if span > 0 else 0.5,
        "setup_htf": 1.0 if name == SETUP_HTF_TREND_PULLBACK else 0.0,
        "setup_range": 1.0 if name == SETUP_RANGE_BOUNCE else 0.0,
        "setup_breakout": 1.0 if name == SETUP_BREAKOUT_CONTINUATION else 0.0,
        "setup_vwap": 1.0 if name == SETUP_VWAP_REVERSION else 0.0,
        "setup_exhaustion": 1.0 if name == SETUP_EXHAUSTION_MR else 0.0,
    }
