"""DAY open-position high-water fidelity.

Exit marks stay on the executable book mid. High-water / MFE / trail
activation may also fold the 1m candle high already fetched on that same
live path so a brief post-entry print is not lost between 45s mid samples.

High-water is monotonic: never lowered.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any


def fold_high_water(previous: float, *candidates: float | None) -> float:
    """Return max of previous and all positive candidates. Never lowers."""
    best = float(previous or 0.0)
    for raw in candidates:
        if raw is None:
            continue
        try:
            px = float(raw)
        except (TypeError, ValueError):
            continue
        best = max(best, px)
    return best


def first_full_minute_epoch(entry_epoch: float) -> float:
    """First 1m open strictly after entry — avoids pre-entry prints on the entry minute."""
    if entry_epoch <= 0:
        return 0.0
    return float((int(entry_epoch) // 60 + 1) * 60)


def last_full_minute_open_before_exit(exit_epoch: float) -> float:
    """Latest 1m candle open whose full `[open, open + 60)` bar closed `<= exit_epoch`.

    Excludes the exit candle `[floor_60(exit_epoch), floor_60(exit_epoch) + 60)` so
    post-exit intraminute prints can never contaminate closed-trade MFE.
    """
    if exit_epoch <= 0:
        return 0.0
    return float((int(exit_epoch) // 60) * 60 - 60)


def kline_open_is_post_entry(
    entry_epoch: float,
    kline_open_epoch: float | None,
    exit_epoch: float | None = None,
) -> bool:
    """True only when the 1m candle is strictly post-entry (and pre-exit if `exit_epoch` given).

    The current forming candle high has no trade timestamp. If that candle
    opened before entry, its high can include pre-entry prints; if `exit_epoch`
    is set and the candle closes after `exit_epoch`, its high can include
    post-exit prints. Without intraminute stamps we must not use that full high.
    """
    if entry_epoch <= 0:
        return False
    if kline_open_epoch is None:
        return False
    try:
        opened = float(kline_open_epoch)
    except (TypeError, ValueError):
        return False
    if opened <= 0:
        return False
    if opened > 1e12:
        opened = opened / 1000.0
    if opened + 1e-9 < first_full_minute_epoch(entry_epoch):
        return False
    if exit_epoch is not None and float(exit_epoch) > 0:
        if opened + 60.0 > float(exit_epoch) + 1e-9:
            return False
    return True


def usable_kline_high(
    entry_epoch: float,
    kline_open_epoch: float | None,
    kline_high: float | None,
    exit_epoch: float | None = None,
) -> float | None:
    """Return 1m high only when the candle is proven post-entry (and pre-exit when closed)."""
    if kline_high is None:
        return None
    try:
        high = float(kline_high)
    except (TypeError, ValueError):
        return None
    if high <= 0:
        return None
    if not kline_open_is_post_entry(entry_epoch, kline_open_epoch, exit_epoch=exit_epoch):
        return None
    return high


def _candle_open_epoch(candle: dict[str, Any]) -> float:
    raw = candle.get("open_time", candle.get("ts", candle.get("timestamp")))
    if raw is None:
        return 0.0
    if isinstance(raw, (int, float)):
        val = float(raw)
        return val / 1000.0 if val > 1e12 else val
    text = str(raw).replace("Z", "+00:00")
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return 0.0
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.timestamp()


def max_post_entry_1m_high_with_ts(
    entry_epoch: float,
    candles: list[dict[str, Any]] | None,
    exit_epoch: float | None = None,
) -> tuple[float, float]:
    """Return ``(max_high, earliest_peak_candle_epoch)`` from strictly interior 1m candles.

    Excludes the entry candle (`open < first_full_minute_epoch(entry_epoch)`) and, when
    `exit_epoch` is supplied, excludes the exit candle and all post-exit candles so
    neither pre-entry nor post-exit intraminute wicks can contaminate excursion metrics.
    """
    full_min = first_full_minute_epoch(entry_epoch)
    persist_cutoff = full_min + 60.0 if full_min > 0 else 0.0
    exit_lim = float(exit_epoch) if (exit_epoch is not None and float(exit_epoch) > 0) else None
    best = 0.0
    best_ts = 0.0
    for candle in candles or []:
        if not isinstance(candle, dict):
            continue
        has_open = candle.get("open_time") is not None
        if has_open:
            ts = _candle_open_epoch({"open_time": candle.get("open_time")})
            cutoff = full_min
            bar_close_ts = ts + 60.0
            bar_ref_ts = ts
        else:
            ts = _candle_open_epoch(candle)
            cutoff = persist_cutoff
            is_minute_aligned = ts > 0 and abs(ts - round(ts / 60.0) * 60.0) < 1e-6
            bar_close_ts = (ts + 60.0) if is_minute_aligned else float((int(ts) // 60) * 60)
            bar_ref_ts = ts if is_minute_aligned else (max(entry_epoch, ts - 60.0) if ts > 0 else 0.0)
        if cutoff > 0 and ts + 1e-9 < cutoff:
            continue
        if exit_lim is not None and bar_close_ts > exit_lim + 1e-9:
            continue
        try:
            high = float(candle.get("high") or 0.0)
        except (TypeError, ValueError):
            continue
        if high > best + 1e-12:
            best = high
            best_ts = bar_ref_ts
        elif best > 0 and abs(high - best) <= 1e-12 and bar_ref_ts > 0 and (best_ts <= 0 or bar_ref_ts < best_ts):
            best_ts = bar_ref_ts
    return best, best_ts


def max_post_entry_1m_high(
    entry_epoch: float,
    candles: list[dict[str, Any]] | None,
    exit_epoch: float | None = None,
) -> float:
    """Max 1m high from candles proven free of pre-entry (and, if closed, post-exit) prints."""
    best, _ = max_post_entry_1m_high_with_ts(entry_epoch, candles, exit_epoch=exit_epoch)
    return best


def fold_low_water(previous: float, *candidates: float | None) -> float:
    """Return min of previous and all positive candidates. Never raises a stored low."""
    best = float(previous or 0.0)
    for raw in candidates:
        if raw is None:
            continue
        try:
            px = float(raw)
        except (TypeError, ValueError):
            continue
        if px <= 0:
            continue
        best = px if best <= 0 else min(best, px)
    return best


def min_post_entry_1m_low(
    entry_epoch: float,
    candles: list[dict[str, Any]] | None,
    exit_epoch: float | None = None,
) -> float:
    """Min 1m low from candles proven free of pre-entry (and, if closed, post-exit) prints."""
    full_min = first_full_minute_epoch(entry_epoch)
    persist_cutoff = full_min + 60.0 if full_min > 0 else 0.0
    exit_lim = float(exit_epoch) if (exit_epoch is not None and float(exit_epoch) > 0) else None
    best = 0.0
    for candle in candles or []:
        if not isinstance(candle, dict):
            continue
        has_open = candle.get("open_time") is not None
        if has_open:
            ts = _candle_open_epoch({"open_time": candle.get("open_time")})
            cutoff = full_min
            bar_close_ts = ts + 60.0
        else:
            ts = _candle_open_epoch(candle)
            cutoff = persist_cutoff
            is_minute_aligned = ts > 0 and abs(ts - round(ts / 60.0) * 60.0) < 1e-6
            bar_close_ts = (ts + 60.0) if is_minute_aligned else float((int(ts) // 60) * 60)
        if cutoff > 0 and ts + 1e-9 < cutoff:
            continue
        if exit_lim is not None and bar_close_ts > exit_lim + 1e-9:
            continue
        try:
            low = float(candle.get("low") or 0.0)
        except (TypeError, ValueError):
            continue
        if low > 0 and (best <= 0 or low < best):
            best = low
    return best


def load_feature_1m_candles(symbol: str, start_epoch: float, end_epoch: float | None = None) -> list[dict[str, Any]]:
    """Read persisted live 1m bars (feature_ohlcv) if present. Never raises to caller."""
    try:
        from backend.services.feature_store import get_ohlcv
        from backend.utils.symbols import to_ccxt_symbol, to_exchange_symbol
    except Exception:
        return []

    try:
        ccxt_sym = to_ccxt_symbol(symbol)
        bus = to_exchange_symbol(ccxt_sym).replace("/", "").upper()
        hyphen = str(ccxt_sym).replace("/", "-")
    except Exception:
        ccxt_sym = str(symbol)
        bus = str(symbol).replace("/", "").upper()
        hyphen = str(symbol).replace("/", "-")

    start = datetime.fromtimestamp(float(start_epoch), tz=timezone.utc) if start_epoch > 0 else None
    end = datetime.fromtimestamp(float(end_epoch), tz=timezone.utc) if end_epoch else None
    for form in (hyphen, ccxt_sym, bus, str(symbol)):
        try:
            rows = get_ohlcv(form, "1m", start=start, end=end, limit=2000)
        except Exception:
            continue
        if rows:
            return rows
    return []
