"""Verified causal alpha signal detectors for DAY_V2 and SCALP_V2.

Both engines share strict closed-1m-bar causality, exchange-halt protection,
and active-volume verification so stale Binance.US altcoin prints cannot create
phantom signals.

Lead-lag entries require a BTC impulse, a remaining raw lag, an altcoin that
has started to respond, and remaining catch-up above the honest round-trip
cost. Same-window underperformance alone is not treated as a lag. Beta is
recorded for diagnosis. It does not shrink the executable lag: Binance.US alt
beta is typically below 1, and that made the 25 bp SCALP lag gate unreachable.
"""

from __future__ import annotations

import hashlib
import logging
import math
import os
import sqlite3
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from itertools import pairwise
from typing import Any

logger = logging.getLogger(__name__)

# Canonical verified setup identifiers
DAY_VERIFIED_LEAD_LAG_SETUP = "BTC_LEAD_LAG_CATCHUP"
SCALP_VERIFIED_CAPITULATION_SETUP = "CAPITULATION_FLUSH_REBOUND"
SCALP_VERIFIED_LEAD_LAG_SETUP = "BTC_LEAD_LAG_SCALP"

# These identifiers are deliberately outside the live verified allowlists.
DAY_PAPER_BTC_SETUP = "PAPER_BTC_15M_IMPULSE"
SCALP_PAPER_BTC_SETUP = "PAPER_BTC_60M_CAPITULATION"

DAY_VERIFIED_SETUPS: frozenset[str] = frozenset({DAY_VERIFIED_LEAD_LAG_SETUP})
SCALP_VERIFIED_SETUPS: frozenset[str] = frozenset(
    {
        SCALP_VERIFIED_CAPITULATION_SETUP,
        SCALP_VERIFIED_LEAD_LAG_SETUP,
    }
)
ALL_VERIFIED_SETUPS: frozenset[str] = DAY_VERIFIED_SETUPS | SCALP_VERIFIED_SETUPS

# Verified exit contracts
DAY_LEAD_LAG_MAX_HOLD_MIN = 60.0
DAY_LEAD_LAG_CATASTROPHIC_PCT = 0.025

SCALP_VERIFIED_MAX_HOLD_MIN = 30.0
SCALP_VERIFIED_CATASTROPHIC_PCT = 0.030
# Validated 113-day SCALP net expectancy (+14.1 bps net / +20.7 bps gross at 6.6 bps cost)
SCALP_VERIFIED_EXPECTED_NET_PCT = 0.00141
SCALP_VERIFIED_BASELINE_COST_PCT = 0.00066

# Verified entry thresholds
DAY_BTC_15M_MIN_RET = 0.0060
DAY_ALT_15M_MIN_LAG = 0.0030
DAY_LEAD_LAG_RESPONSE_MIN = 5

SCALP_CRASH_60M_MAX_RET = -0.0300
# Scalp-scale BTC impulse. 50 bp sat above the Binance.US 5m p99 and left SCALP idle.
# The remaining lag still has to clear SCALP_ALT_5M_MIN_LAG and the honest round-trip cost.
SCALP_BTC_5M_MIN_RET = 0.0025
SCALP_ALT_5M_MIN_LAG = 0.0025
SCALP_RECENT_VOLUME_BARS = 5
DAY_RECENT_VOLUME_BARS = 15
SCALP_LEAD_LAG_RESPONSE_MIN = 2
LEAD_LAG_BETA_WINDOW = 60
LEAD_LAG_BETA_MIN_PAIRS = 20
LEAD_LAG_BETA_CAP = 3.0
LEAD_LAG_BETA_MIN_BTC_STDEV = 0.00005

# Market hygiene & cooldown parameters
ALT_UNIVERSE: tuple[str, ...] = ("ETHUSDT", "SOLUSDT", "XRPUSDT")
MIN_BTC_ACTIVE_BARS_30M = 5
MAX_BAR_CLOSE_STALE_SEC = 180.0
VERIFIED_SIGNAL_COOLDOWN_SEC = 1800.0
# Paper uses the same per-engine slot count as the portfolio engine
# (DAY_MAX_OPEN_POSITIONS and SCALP_MAX_OPEN_POSITIONS). A separate value of 2
# was introduced on 2026-11-26 by the verified-alpha commit and blocked entries
# while cash was still available.
VERIFIED_MAX_CONCURRENT_PER_ENGINE = 4


@dataclass(frozen=True)
class VerifiedAlphaSignal:
    """Causal signal emitted by a verified alpha detector."""

    engine_id: str
    symbol: str  # normalized e.g. "ETHUSDT"
    setup: str
    score: float
    bar_open_ts: int
    bar_close_ts: int
    close_price: float
    atr_15m: float
    detail: str
    opportunity_id: str
    frozen_features: dict[str, float] | None = None


def _parse_ts_epoch(raw: Any) -> float:
    if isinstance(raw, (int, float)):
        val = float(raw)
        return val / 1000.0 if val > 1e12 else val
    text = str(raw or "").strip()
    if not text:
        return 0.0
    try:
        val = float(text)
        return val / 1000.0 if val > 1e12 else val
    except ValueError:
        pass
    try:
        dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.timestamp()
    except ValueError:
        return 0.0


def _symbol_variants(symbol: str) -> tuple[str, ...]:
    norm = str(symbol or "").strip().upper().replace("-", "").replace("/", "")
    if norm.endswith("USDT") and len(norm) > 4:
        base = norm[:-4]
        return (f"{base}-USDT", f"{base}/USDT", norm)
    return (norm,)


def _load_closed_1m_bars(db_path: str, symbol: str, *, limit: int = 80, as_of: float) -> list[tuple[float, float, float, float, float, float]]:
    """Return strictly closed 1m bars ``(open_ts, open, high, low, close, volume)`` ascending."""
    variants = _symbol_variants(symbol)
    placeholders = ",".join("?" for _ in variants)
    try:
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=10.0)
    except sqlite3.Error:
        return []
    try:
        probe = conn.execute(
            f"""
            SELECT ts
            FROM feature_ohlcv
            WHERE symbol IN ({placeholders}) AND interval = '1m'
            ORDER BY ts DESC
            LIMIT 1
            """,
            variants,
        ).fetchone()
        if probe is None:
            return []
        sample_ts = probe[0]
        if isinstance(sample_ts, (int, float)):
            as_of_bound: Any = float(as_of) * 1000.0 if float(sample_ts) > 1e12 else float(as_of)
        elif "T" in str(sample_ts)[:13]:
            as_of_bound = datetime.fromtimestamp(float(as_of), tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.999999Z")
        else:
            as_of_bound = datetime.fromtimestamp(float(as_of), tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S.999999")
        rows = conn.execute(
            f"""
            SELECT ts, open, high, low, close, volume
            FROM feature_ohlcv
            WHERE symbol IN ({placeholders}) AND interval = '1m' AND ts <= ?
            ORDER BY ts DESC
            LIMIT ?
            """,
            (*variants, as_of_bound, int(limit) + 5),
        ).fetchall()
    except sqlite3.Error:
        return []
    finally:
        conn.close()

    by_ts: dict[int, tuple[float, float, float, float, float, float]] = {}
    for raw_ts, op, hi, lo, cl, vol in rows:
        t_open = _parse_ts_epoch(raw_ts)
        if t_open <= 0.0:
            continue
        # Strictly closed: bar close (open + 60s) must be <= as_of
        if t_open + 60.0 > float(as_of):
            continue
        try:
            of, hf, lf, cf, vf = float(op), float(hi), float(lo), float(cl), float(vol or 0.0)
        except (TypeError, ValueError):
            continue
        if not (math.isfinite(cf) and cf > 0.0 and math.isfinite(vf) and vf >= 0.0):
            continue
        by_ts[round(t_open)] = (t_open, of, hf, lf, cf, vf)

    ordered = [by_ts[k] for k in sorted(by_ts.keys())]
    return ordered[-limit:]


def _estimate_atr_15m(bars_1m: list[tuple[float, float, float, float, float, float]]) -> float:
    if len(bars_1m) < 16:
        return 0.0
    ranges = [max(0.0, b[2] - b[3]) for b in bars_1m[-15:]]
    avg_1m = sum(ranges) / len(ranges)
    return avg_1m * math.sqrt(15.0)


def _load_closed_interval_bars(
    db_path: str,
    symbol: str,
    *,
    interval: str,
    bar_sec: int,
    limit: int,
    as_of: float,
) -> list[tuple[float, float, float, float, float, float]]:
    """Return strictly closed ``interval`` bars ``(open_ts, open, high, low, close, volume)`` ascending."""
    variants = _symbol_variants(symbol)
    placeholders = ",".join("?" for _ in variants)
    try:
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=10.0)
    except sqlite3.Error:
        return []
    try:
        probe = conn.execute(
            f"""
            SELECT ts
            FROM feature_ohlcv
            WHERE symbol IN ({placeholders}) AND interval = ?
            ORDER BY ts DESC
            LIMIT 1
            """,
            (*variants, interval),
        ).fetchone()
        if probe is None:
            return []
        sample_ts = probe[0]
        if isinstance(sample_ts, (int, float)):
            as_of_bound: Any = float(as_of) * 1000.0 if float(sample_ts) > 1e12 else float(as_of)
        elif "T" in str(sample_ts)[:13]:
            as_of_bound = datetime.fromtimestamp(float(as_of), tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.999999Z")
        else:
            as_of_bound = datetime.fromtimestamp(float(as_of), tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S.999999")
        rows = conn.execute(
            f"""
            SELECT ts, open, high, low, close, volume
            FROM feature_ohlcv
            WHERE symbol IN ({placeholders}) AND interval = ? AND ts <= ?
            ORDER BY ts DESC
            LIMIT ?
            """,
            (*variants, interval, as_of_bound, int(limit) + 5),
        ).fetchall()
    except sqlite3.Error:
        return []
    finally:
        conn.close()

    by_ts: dict[int, tuple[float, float, float, float, float, float]] = {}
    for raw_ts, op, hi, lo, cl, vol in rows:
        t_open = _parse_ts_epoch(raw_ts)
        if t_open <= 0.0:
            continue
        if t_open + float(bar_sec) > float(as_of):
            continue
        try:
            of, hf, lf, cf, vf = float(op), float(hi), float(lo), float(cl), float(vol or 0.0)
        except (TypeError, ValueError):
            continue
        if not (math.isfinite(cf) and cf > 0.0 and math.isfinite(vf) and vf >= 0.0):
            continue
        by_ts[round(t_open)] = (t_open, of, hf, lf, cf, vf)
    ordered = [by_ts[k] for k in sorted(by_ts.keys())]
    return ordered[-limit:]


def _resample_closed_1m_tuples(
    bars_1m: list[tuple[float, float, float, float, float, float]],
    *,
    bar_sec: int,
    as_of: float,
) -> list[tuple[float, float, float, float, float, float]]:
    """Build completed higher-timeframe bars from closed 1m prints."""
    buckets: dict[int, list[float]] = {}
    for t_open, op, hi, lo, cl, vol in bars_1m:
        opened = int(t_open)
        if opened <= 0:
            continue
        bucket = opened - (opened % int(bar_sec))
        if bucket + int(bar_sec) > float(as_of):
            continue
        current = buckets.get(bucket)
        if current is None:
            buckets[bucket] = [float(bucket), float(op), float(hi), float(lo), float(cl), float(vol or 0.0)]
            continue
        current[2] = max(current[2], float(hi))
        current[3] = min(current[3], float(lo))
        current[4] = float(cl)
        current[5] += float(vol or 0.0)
    return [tuple(buckets[key]) for key in sorted(buckets)]  # type: ignore[misc]


def expected_last_closed_open(as_of: float, bar_sec: int) -> int:
    return int(float(as_of) // int(bar_sec)) * int(bar_sec) - int(bar_sec)


def htf_series_is_current(last_open: float, as_of: float, bar_sec: int) -> bool:
    return int(last_open) == expected_last_closed_open(as_of, bar_sec)


def _load_closed_htf_bars(
    db_path: str,
    symbol: str,
    *,
    interval: str,
    bar_sec: int,
    limit: int,
    as_of: float,
) -> list[tuple[float, float, float, float, float, float]]:
    """Return closed HTF bars, resampling 1m when the stored series lags the close."""
    stored = _load_closed_interval_bars(db_path, symbol, interval=interval, bar_sec=bar_sec, limit=limit, as_of=as_of)
    if len(stored) >= 2 and htf_series_is_current(stored[-1][0], as_of, bar_sec):
        return stored
    source = _load_closed_1m_bars(
        db_path,
        symbol,
        limit=max(int(limit) * max(int(bar_sec) // 60, 1) + 5, 80),
        as_of=as_of,
    )
    resampled = _resample_closed_1m_tuples(source, bar_sec=bar_sec, as_of=as_of)
    if resampled and htf_series_is_current(resampled[-1][0], as_of, bar_sec):
        return resampled[-limit:]
    return stored


def _day_closed_15m_bars(
    db_path: str,
    symbol: str,
    *,
    as_of: float,
    bars_1m: list[tuple[float, float, float, float, float, float]] | None = None,
    limit: int = 40,
) -> list[tuple[float, float, float, float, float, float]]:
    """DAY clock bars: stored 15m candles, resampled from 1m when 15m is absent or stale."""
    _ = bars_1m
    return _load_closed_htf_bars(db_path, symbol, interval="15m", bar_sec=900, limit=limit, as_of=as_of)


def _estimate_atr_from_closed_bars(bars: list[tuple[float, float, float, float, float, float]], *, period: int = 14) -> float:
    if len(bars) < period + 1:
        return 0.0
    trs: list[float] = []
    for idx in range(len(bars) - period, len(bars)):
        high, low, prev_close = float(bars[idx][2]), float(bars[idx][3]), float(bars[idx - 1][4])
        trs.append(max(high - low, abs(high - prev_close), abs(low - prev_close)))
    value = sum(trs) / float(period)
    return value if math.isfinite(value) and value > 0.0 else 0.0


def _closed_bar_response_held(bars: list[tuple[float, float, float, float, float, float]]) -> bool:
    """Last closed bar must still be responding: not red, and above the prior close."""
    if len(bars) < 2:
        return False
    last, prev = bars[-1], bars[-2]
    return float(last[4]) >= float(last[1]) and float(last[4]) > float(prev[4])


def _minute_completes_15m(bar_open_ts: float) -> bool:
    return int(float(bar_open_ts) + 60.0) % 900 == 0


def _make_opportunity_id(engine_id: str, symbol: str, setup: str, bar_open_ts: int) -> str:
    # SCALP is a minute-scale engine. A 15-minute identity hid later same-setup
    # opportunities inside the same bucket after the first evaluation.
    bucket_sec = 60 if str(engine_id or "").upper() == "SCALP_V2" else 900
    bucket = int(bar_open_ts // bucket_sec)
    raw = f"{engine_id}:{symbol}:{setup}:{bucket}"
    return hashlib.sha1(raw.encode()).hexdigest()[:16].upper()


def _btc_market_healthy(btc_bars: list[tuple[float, float, float, float, float, float]], now_ts: float) -> bool:
    if len(btc_bars) < 30:
        return False
    latest_close_ts = btc_bars[-1][0] + 60.0
    if (now_ts - latest_close_ts) > MAX_BAR_CLOSE_STALE_SEC:
        return False
    active_30m = sum(1 for b in btc_bars[-30:] if b[5] > 0.0)
    return active_30m >= MIN_BTC_ACTIVE_BARS_30M


def _rolling_btc_beta(
    btc_bars: list[tuple[float, float, float, float, float, float]],
    alt_bars: list[tuple[float, float, float, float, float, float]],
    *,
    window: int = LEAD_LAG_BETA_WINDOW,
    exclude_recent_min: int = 0,
) -> float | None:
    """Causal beta of alt 1m returns on BTC 1m returns.

    The current impulse window is excluded so the lag episode itself cannot
    collapse the sensitivity estimate.
    """
    btc_map = {round(bar[0]): float(bar[4]) for bar in btc_bars}
    alt_map = {round(bar[0]): float(bar[4]) for bar in alt_bars}
    stamps = sorted(set(btc_map) & set(alt_map))
    if exclude_recent_min > 0 and stamps:
        cutoff = stamps[-1] - int(exclude_recent_min) * 60
        stamps = [stamp for stamp in stamps if stamp <= cutoff]
    if len(stamps) < LEAD_LAG_BETA_MIN_PAIRS + 1:
        return None
    stamps = stamps[-(int(window) + 1) :]
    btc_rets: list[float] = []
    alt_rets: list[float] = []
    for prev, cur in pairwise(stamps):
        if cur - prev > 120:
            continue
        btc_prev, btc_cur = btc_map[prev], btc_map[cur]
        alt_prev, alt_cur = alt_map[prev], alt_map[cur]
        if btc_prev <= 0.0 or alt_prev <= 0.0:
            continue
        btc_rets.append(btc_cur / btc_prev - 1.0)
        alt_rets.append(alt_cur / alt_prev - 1.0)
    if len(btc_rets) < LEAD_LAG_BETA_MIN_PAIRS:
        return None
    btc_mean = sum(btc_rets) / len(btc_rets)
    alt_mean = sum(alt_rets) / len(alt_rets)
    variance = sum((ret - btc_mean) ** 2 for ret in btc_rets)
    if variance <= 1e-16:
        return None
    stdev = math.sqrt(variance / len(btc_rets))
    if stdev < LEAD_LAG_BETA_MIN_BTC_STDEV:
        return None
    covariance = sum((btc - btc_mean) * (alt - alt_mean) for btc, alt in zip(btc_rets, alt_rets, strict=True))
    return covariance / variance


def _lead_lag_catchup(
    btc_bars: list[tuple[float, float, float, float, float, float]],
    alt_bars: list[tuple[float, float, float, float, float, float]],
    *,
    symbol: str,
    lookback_min: int,
    response_min: int,
    min_btc_ret: float,
    min_lag: float,
    fill_response: str = "1m",
    response_bars: list[tuple[float, float, float, float, float, float]] | None = None,
) -> dict[str, float] | None:
    """Return a delayed-response catch-up snapshot, or None when the lag is not executable."""
    from backend.config.execution_cost_model import honest_all_in_rt_pct

    btc_ret = _aligned_return(btc_bars, lookback_min)
    alt_ret = _aligned_return(alt_bars, lookback_min)
    if btc_ret is None or alt_ret is None or btc_ret < min_btc_ret:
        return None
    # Independent weakness: the alt fell while BTC rose.
    if alt_ret < 0.0:
        return None
    btc_recent = _aligned_return(btc_bars, response_min)
    alt_recent = _aligned_return(alt_bars, response_min)
    # BTC must still be leading, and the alt must already have started to respond.
    if btc_recent is None or alt_recent is None or btc_recent < 0.0 or alt_recent <= 0.0:
        return None
    beta = _rolling_btc_beta(btc_bars, alt_bars, exclude_recent_min=lookback_min)
    if beta is None:
        beta = 1.0
    if beta <= 0.0:
        return None
    beta = min(float(beta), LEAD_LAG_BETA_CAP)
    # Raw catch-up still left. Tests and the 25 bp / 30 bp lag floors are raw.
    lag = float(btc_ret) - float(alt_ret)
    cost = float(honest_all_in_rt_pct(symbol))
    if lag < min_lag or lag <= cost:
        return None
    # SCALP fills on the 1m response. DAY fills on the completed 15m response.
    if str(fill_response or "1m") == "15m":
        if not _closed_bar_response_held(response_bars or []):
            return None
    elif not _minute_response_held(alt_bars):
        return None
    return {
        "btc_ret": float(btc_ret),
        "alt_ret": float(alt_ret),
        "btc_recent": float(btc_recent),
        "alt_recent": float(alt_recent),
        "beta": float(beta),
        "lag": float(lag),
        "cost": float(cost),
    }


def _minute_response_held(bars: list[tuple[float, float, float, float, float, float]]) -> bool:
    """Last closed 1m bar must still be responding: not red, and above the prior close."""
    if len(bars) < 2:
        return False
    last, prev = bars[-1], bars[-2]
    return float(last[4]) >= float(last[1]) and float(last[4]) > float(prev[4])


def _aligned_return(bars: list[tuple[float, float, float, float, float, float]], lookback_min: int) -> float | None:
    if len(bars) <= lookback_min:
        return None
    latest = bars[-1]
    target_open = latest[0] - float(lookback_min) * 60.0
    # Find the closed bar at or immediately preceding target_open (within 2m tolerance)
    prior = None
    for b in reversed(bars[:-1]):
        if b[0] <= target_open + 1.0:
            if (target_open - b[0]) <= 120.0:
                prior = b
            break
    if prior is None or prior[4] <= 0.0:
        return None
    return (latest[4] / prior[4]) - 1.0


def _compute_frozen_spec_features(
    btc_bars: list[tuple[float, float, float, float, float, float]],
    alt_bars: list[tuple[float, float, float, float, float, float]],
    bar_open_ts: int,
) -> dict[str, float] | None:
    """Compute the exact 13 closed-bar primitives required to reproduce ``research_ridge_continuous_v1``.

    Uses only already-loaded closed 1m bars in memory (zero I/O, zero model inference, zero live authority).
    """
    btc_map = {round(b[0]): (b[1], b[2], b[3], b[4], b[5]) for b in btc_bars}
    alt_map = {round(b[0]): (b[1], b[2], b[3], b[4], b[5]) for b in alt_bars}
    bar = alt_map.get(bar_open_ts)
    if bar is None or bar_open_ts not in btc_map:
        return None

    def _ret_map(book: dict[int, tuple[float, float, float, float, float]], mins: int) -> float | None:
        a = book.get(bar_open_ts)
        b = book.get(bar_open_ts - mins * 60)
        if not a or not b or b[3] <= 0.0:
            return None
        return a[3] / b[3] - 1.0

    b5, b15, b60 = _ret_map(btc_map, 5), _ret_map(btc_map, 15), _ret_map(btc_map, 60)
    a5, a15, a60 = _ret_map(alt_map, 5), _ret_map(alt_map, 15), _ret_map(alt_map, 60)
    if None in (b5, b15, b60, a5, a15, a60):
        return None
    vols = [alt_map[bar_open_ts - k * 60][4] for k in range(30) if (bar_open_ts - k * 60) in alt_map]
    rel = bar[4] / (sum(vols) / len(vols)) if vols and sum(vols) > 0.0 else 1.0
    closes = [alt_map[bar_open_ts - k * 60][3] for k in range(31) if (bar_open_ts - k * 60) in alt_map]
    rets = [closes[i] / closes[i + 1] - 1.0 for i in range(len(closes) - 1) if closes[i + 1] > 0.0]
    vol30 = math.sqrt(sum(x * x for x in rets) / len(rets)) if rets else 0.0
    rng = (bar[1] - bar[2]) / bar[3] if bar[3] > 0.0 else 0.0
    assert b5 is not None and b15 is not None and b60 is not None
    assert a5 is not None and a15 is not None and a60 is not None
    return {
        "b5": float(b5),
        "b15": float(b15),
        "b60": float(b60),
        "a5": float(a5),
        "a15": float(a15),
        "a60": float(a60),
        "accel": float(b5 - b15),
        "persist": float(b5 * b15),
        "relvol": float(rel),
        "vol30": float(vol30),
        "range": float(rng),
        "rs5": float(a5 - b5),
        "rs15": float(a15 - b15),
    }


def latest_synchronized_closed_1m_bar_open(db_path: str, *, now_ts: float | None = None) -> int | None:
    """Return the latest closed 1m ``bar_open_ts`` present across BTC and all 3 follower symbols (`< 1ms`)."""
    moment = float(now_ts if now_ts is not None else time.time())
    try:
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=3.0)
        conn.execute("PRAGMA busy_timeout=3000")
    except sqlite3.Error:
        return None
    try:
        latest_by_sym: dict[str, int] = {}
        for sym in ("BTCUSDT", *ALT_UNIVERSE):
            variants = _symbol_variants(sym)
            placeholders = ",".join("?" for _ in variants)
            # Catch-up evaluates a bar that is no longer among the newest prints.
            # Three rows only works for the live edge; older as-of times need the
            # closed bar that was current at ``moment``.
            rows = conn.execute(
                f"SELECT ts FROM feature_ohlcv WHERE symbol IN ({placeholders}) AND interval = '1m' ORDER BY ts DESC LIMIT 30",
                variants,
            ).fetchall()
            closed_open: int | None = None
            for (raw_ts,) in rows:
                t_open = _parse_ts_epoch(raw_ts)
                if t_open > 0.0 and (t_open + 60.0) <= moment:
                    closed_open = round(t_open)
                    break
            if closed_open is None:
                return None
            latest_by_sym[sym] = closed_open
    except sqlite3.Error:
        return None
    finally:
        conn.close()

    min_open = min(latest_by_sym.values())
    max_open = max(latest_by_sym.values())
    if (max_open - min_open) > 120:
        return None
    if (moment - (min_open + 60.0)) > MAX_BAR_CLOSE_STALE_SEC:
        return None
    return min_open


def synchronized_bar_ready(db_path: str, bar_open: int) -> bool | None:
    """Whether this closed bar is present for every coin.

    ``None`` means the database has no 1m candle store. ``False`` means the
    store exists and this bar is not synchronized, so the caller must not
    advance past it.
    """
    from pathlib import Path

    if not Path(db_path).is_file():
        return None
    try:
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=5.0)
    except sqlite3.Error:
        return False
    try:
        exists = conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='feature_ohlcv'").fetchone()
    except sqlite3.Error:
        return False
    finally:
        conn.close()
    if exists is None:
        return None
    ready = latest_synchronized_closed_1m_bar_open(db_path, now_ts=float(bar_open) + 60.0)
    if ready is None:
        return False
    return int(ready) >= int(bar_open)


def next_verified_bar(last_done: int, latest: int, *, max_gap: int = 180) -> int:
    """Return the next closed bar to evaluate.

    A skipped minute is caught up. A gap longer than ``max_gap`` seconds starts
    at the recent edge so an outage is not replayed as a burst of new orders.
    """
    latest_i = int(latest)
    last_i = int(last_done or 0)
    if last_i <= 0 or latest_i <= last_i:
        return latest_i
    catch_up = last_i + 60
    if latest_i - catch_up > int(max_gap):
        catch_up = latest_i - (int(max_gap) // 60) * 60
    return catch_up


def evaluate_day_verified_signals(db_path: str, *, now_ts: float | None = None) -> list[VerifiedAlphaSignal]:
    """Evaluate verified DAY_V2 BTC lead-lag catch-up on the completed 15m clock.

    Closed 1m bars remain the source tape for sync, halt checks, beta and the
    frozen ridge. The impulse, response and ATR come from completed 15m bars.
    """
    moment = float(now_ts if now_ts is not None else time.time())
    btc_bars = _load_closed_1m_bars(db_path, "BTCUSDT", limit=80, as_of=moment)
    if not _btc_market_healthy(btc_bars, moment):
        return []
    btc_15 = _day_closed_15m_bars(db_path, "BTCUSDT", as_of=moment, bars_1m=btc_bars, limit=40)
    on_15m_close = _minute_completes_15m(btc_bars[-1][0])
    if on_15m_close and len(btc_15) >= 2 and btc_15[-2][4] > 0.0:
        btc_ret15 = float(btc_15[-1][4]) / float(btc_15[-2][4]) - 1.0
    else:
        btc_ret15 = _aligned_return(btc_bars, 15)
    if btc_ret15 is None or btc_ret15 < DAY_BTC_15M_MIN_RET:
        return []

    btc_open_ts = round(btc_bars[-1][0])
    signals: list[VerifiedAlphaSignal] = []
    for sym in ALT_UNIVERSE:
        alt_bars = _load_closed_1m_bars(db_path, sym, limit=80, as_of=moment)
        if len(alt_bars) < 20:
            continue
        latest = alt_bars[-1]
        if abs(latest[0] - btc_open_ts) > 120.0:
            continue
        if (moment - (latest[0] + 60.0)) > MAX_BAR_CLOSE_STALE_SEC:
            continue
        # Day setups stay live if the last 15 minutes traded. One empty Binance.US minute is not a halt.
        if sum(float(bar[5] or 0.0) for bar in alt_bars[-DAY_RECENT_VOLUME_BARS:]) <= 0.0:
            continue
        alt_15 = _day_closed_15m_bars(db_path, sym, as_of=moment, bars_1m=alt_bars, limit=40)
        snap = _lead_lag_catchup(
            btc_bars,
            alt_bars,
            symbol=sym,
            lookback_min=15,
            response_min=15 if on_15m_close else DAY_LEAD_LAG_RESPONSE_MIN,
            min_btc_ret=DAY_BTC_15M_MIN_RET,
            min_lag=DAY_ALT_15M_MIN_LAG,
            fill_response="15m" if on_15m_close else "1m",
            response_bars=alt_15,
        )
        if snap is None:
            continue
        bar_open = round(latest[0])
        frozen_feats = _compute_frozen_spec_features(btc_bars, alt_bars, bar_open)
        atr_15 = _estimate_atr_from_closed_bars(alt_15) or _estimate_atr_15m(alt_bars)
        signals.append(
            VerifiedAlphaSignal(
                engine_id="DAY_V2",
                symbol=sym,
                setup=DAY_VERIFIED_LEAD_LAG_SETUP,
                score=float(snap["lag"]),
                bar_open_ts=bar_open,
                bar_close_ts=bar_open + 60,
                close_price=float(latest[4]),
                atr_15m=atr_15,
                detail=(
                    f"btc15m={snap['btc_ret'] * 1e4:+.1f}bp alt15m={snap['alt_ret'] * 1e4:+.1f}bp "
                    f"lag={snap['lag'] * 1e4:+.1f}bp beta={snap['beta']:.2f} "
                    f"resp15m={snap['alt_recent'] * 1e4:+.1f}bp cost={snap['cost'] * 1e4:.1f}bp"
                ),
                opportunity_id=_make_opportunity_id("DAY_V2", sym, DAY_VERIFIED_LEAD_LAG_SETUP, bar_open),
                frozen_features=frozen_feats,
            )
        )
    signals.sort(key=lambda s: s.score, reverse=True)
    return signals


def evaluate_scalp_scan(db_path: str, *, now_ts: float | None = None) -> dict[str, Any]:
    """Evaluate SCALP and return both qualifying signals and the reject evidence."""
    moment = float(now_ts if now_ts is not None else time.time())
    evidence: dict[str, Any] = {
        "engine_id": "SCALP_V2",
        "evaluated_at": moment,
        "btc_healthy": False,
        "btc_5m_ret": None,
        "symbols": {},
        "qualified": [],
        "reason": "NO_QUALIFYING_OPPORTUNITY",
    }
    btc_bars = _load_closed_1m_bars(db_path, "BTCUSDT", limit=80, as_of=moment)
    if not _btc_market_healthy(btc_bars, moment):
        evidence["reason"] = "BTC_MARKET_UNHEALTHY_OR_STALE"
        evidence["btc_bars"] = len(btc_bars)
        return {"signals": [], "evidence": evidence}
    evidence["btc_healthy"] = True
    evidence["btc_5m_ret"] = _aligned_return(btc_bars, 5)
    btc_open_ts = round(btc_bars[-1][0])
    evidence["bar_open_ts"] = btc_open_ts

    signals: list[VerifiedAlphaSignal] = []
    for sym in ALT_UNIVERSE:
        row: dict[str, Any] = {"symbol": sym, "qualified": False, "reason": "NO_SETUP"}
        alt_bars = _load_closed_1m_bars(db_path, sym, limit=80, as_of=moment)
        if len(alt_bars) < 20:
            row["reason"] = "INSUFFICIENT_BARS"
            evidence["symbols"][sym] = row
            continue
        latest = alt_bars[-1]
        if abs(latest[0] - btc_open_ts) > 120.0:
            row["reason"] = "BAR_NOT_SYNCHRONIZED"
            evidence["symbols"][sym] = row
            continue
        if (moment - (latest[0] + 60.0)) > MAX_BAR_CLOSE_STALE_SEC:
            row["reason"] = "STALE_CLOSED_BAR"
            evidence["symbols"][sym] = row
            continue
        recent_volume = sum(float(bar[5] or 0.0) for bar in alt_bars[-SCALP_RECENT_VOLUME_BARS:])
        row["recent_volume_5m"] = recent_volume
        row["last_1m_volume"] = float(latest[5] or 0.0)
        # Binance.US often prints an empty minute. A scalper stays live if the last 5 minutes traded.
        if recent_volume <= 0.0:
            row["reason"] = "ZERO_VOLUME"
            evidence["symbols"][sym] = row
            continue

        bar_open = round(latest[0])
        atr_val = _estimate_atr_15m(alt_bars)
        frozen_feats = _compute_frozen_spec_features(btc_bars, alt_bars, bar_open)
        cand_list: list[VerifiedAlphaSignal] = []
        alt_ret60 = _aligned_return(alt_bars, 60)
        alt_ret5 = _aligned_return(alt_bars, 5)
        alt_ret1 = _aligned_return(alt_bars, 1)
        row["alt_60m_ret"] = alt_ret60
        row["alt_5m_ret"] = alt_ret5
        row["alt_1m_ret"] = alt_ret1
        row["btc_5m_ret"] = evidence["btc_5m_ret"]
        row["btc_1m_ret"] = _aligned_return(btc_bars, 1)
        if isinstance(frozen_feats, dict):
            row["volume_ratio"] = frozen_feats.get("relvol")
            row["realized_vol_30m"] = frozen_feats.get("vol30")
        micro = _scalp_scan_microstructure(db_path, sym, alt_bars, moment)
        row.update(micro)
        if micro.get("spread_consumes_edge"):
            row["reason"] = "SPREAD_CONSUMES_EDGE"
            evidence["symbols"][sym] = row
            continue

        if alt_ret60 is not None and alt_ret60 <= SCALP_CRASH_60M_MAX_RET:
            cand_list.append(
                VerifiedAlphaSignal(
                    engine_id="SCALP_V2",
                    symbol=sym,
                    setup=SCALP_VERIFIED_CAPITULATION_SETUP,
                    score=float(-alt_ret60),
                    bar_open_ts=bar_open,
                    bar_close_ts=bar_open + 60,
                    close_price=float(latest[4]),
                    atr_15m=atr_val,
                    detail=f"alt60m={alt_ret60 * 1e4:+.1f}bp",
                    opportunity_id=_make_opportunity_id("SCALP_V2", sym, SCALP_VERIFIED_CAPITULATION_SETUP, bar_open),
                    frozen_features=frozen_feats,
                )
            )
        elif alt_ret60 is None:
            row["reason"] = "MISSING_60M_RETURN"
        else:
            row["reason"] = "NO_60M_CAPITULATION"

        snap = _lead_lag_catchup(
            btc_bars,
            alt_bars,
            symbol=sym,
            lookback_min=5,
            response_min=SCALP_LEAD_LAG_RESPONSE_MIN,
            min_btc_ret=SCALP_BTC_5M_MIN_RET,
            min_lag=SCALP_ALT_5M_MIN_LAG,
        )
        if snap is not None:
            cand_list.append(
                VerifiedAlphaSignal(
                    engine_id="SCALP_V2",
                    symbol=sym,
                    setup=SCALP_VERIFIED_LEAD_LAG_SETUP,
                    score=float(snap["lag"]),
                    bar_open_ts=bar_open,
                    bar_close_ts=bar_open + 60,
                    close_price=float(latest[4]),
                    atr_15m=atr_val,
                    detail=(
                        f"btc5m={snap['btc_ret'] * 1e4:+.1f}bp alt5m={snap['alt_ret'] * 1e4:+.1f}bp "
                        f"lag={snap['lag'] * 1e4:+.1f}bp beta={snap['beta']:.2f} "
                        f"resp2m={snap['alt_recent'] * 1e4:+.1f}bp cost={snap['cost'] * 1e4:.1f}bp"
                    ),
                    opportunity_id=_make_opportunity_id("SCALP_V2", sym, SCALP_VERIFIED_LEAD_LAG_SETUP, bar_open),
                    frozen_features=frozen_feats,
                )
            )
            row["lag"] = snap["lag"]
        elif evidence["btc_5m_ret"] is None or float(evidence["btc_5m_ret"]) < SCALP_BTC_5M_MIN_RET:
            if row["reason"] == "NO_60M_CAPITULATION":
                row["reason"] = "NO_BTC_5M_IMPULSE"
        elif row["reason"] == "NO_60M_CAPITULATION":
            row["reason"] = "LEAD_LAG_NOT_EXECUTABLE"

        if cand_list:
            cand_list.sort(key=lambda s: s.score, reverse=True)
            signals.append(cand_list[0])
            row["qualified"] = True
            row["reason"] = cand_list[0].setup
            evidence["qualified"].append(sym)
        evidence["symbols"][sym] = row

    signals.sort(key=lambda s: s.score, reverse=True)
    if signals:
        evidence["reason"] = "QUALIFIED"
    return {"signals": signals, "evidence": evidence}


def _scalp_scan_microstructure(
    db_path: str,
    symbol: str,
    alt_bars: list[tuple[float, float, float, float, float, float]],
    as_of: float,
) -> dict[str, Any]:
    """SCALP scan inputs: 1m kline features plus live spread and tape when present."""
    from backend.services.scalp_feature_contract import _kline_features

    bars = [{"open": b[1], "high": b[2], "low": b[3], "close": b[4], "volume": b[5]} for b in alt_bars]
    try:
        out: dict[str, Any] = dict(_kline_features(bars))
    except Exception:
        logger.warning("SCALP_SCAN_KLINE_FEATURES_FAILED symbol=%s", symbol, exc_info=True)
        out = {
            "kline_return_1m": 0.0,
            "kline_return_3m": 0.0,
            "kline_volume_ratio": 1.0,
            "kline_rsi_proxy": 50.0,
            "kline_vwap_distance": 0.0,
            "kline_ema9_distance": 0.0,
            "kline_atr_pct": 0.0,
            "kline_range_position": 0.5,
        }
    out["tape_trades_60s"] = 0
    out["tape_imbalance_60s"] = None
    out["spread_pct"] = None
    out["best_bid"] = None
    out["best_ask"] = None
    out["spread_consumes_edge"] = False
    try:
        from backend.services.day_order_flow_tape import read_tape

        prints = read_tape(symbol, since_ts=float(as_of) - 60.0, until_ts=float(as_of))
        out["tape_trades_60s"] = len(prints)
        if prints:
            buy = sum(float(p.qty) for p in prints if not p.is_buyer_maker)
            sell = sum(float(p.qty) for p in prints if p.is_buyer_maker)
            total = buy + sell
            out["tape_imbalance_60s"] = ((buy - sell) / total) if total > 0.0 else 0.0
    except Exception:
        logger.debug("SCALP_SCAN_TAPE_UNAVAILABLE symbol=%s", symbol, exc_info=True)
    try:
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=3.0)
    except sqlite3.Error:
        return out
    try:
        exists = conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='decision_book_tape'").fetchone()
        if exists is None:
            return out
        stamp = datetime.fromtimestamp(float(as_of), tz=timezone.utc).isoformat()
        floor = datetime.fromtimestamp(float(as_of) - 180.0, tz=timezone.utc).isoformat()
        from backend.config.protected_execution import ORDERBOOK_MAX_AGE_SEC

        try:
            row = conn.execute(
                """
                SELECT best_bid, best_ask, spread_pct FROM decision_book_tape
                WHERE symbol=? AND book_source='paper_executable_quote'
                  AND best_bid>0 AND best_ask>0 AND ts_utc<=? AND ts_utc>=?
                  AND (book_age_sec IS NULL OR book_age_sec <= ?)
                ORDER BY ts_utc DESC LIMIT 1
                """,
                (
                    str(symbol or "").replace("/", "").replace("-", "").upper(),
                    stamp,
                    floor,
                    float(ORDERBOOK_MAX_AGE_SEC),
                ),
            ).fetchone()
        except sqlite3.OperationalError:
            return out
    except sqlite3.Error:
        return out
    finally:
        conn.close()
    if not row:
        return out
    try:
        bid, ask = float(row[0]), float(row[1])
        spread = float(row[2]) if row[2] is not None else ((ask - bid) / ((ask + bid) / 2.0) if bid > 0 and ask > bid else None)
    except (TypeError, ValueError):
        return out
    out["best_bid"] = bid
    out["best_ask"] = ask
    out["spread_pct"] = spread
    if spread is not None and spread >= SCALP_VERIFIED_EXPECTED_NET_PCT + SCALP_VERIFIED_BASELINE_COST_PCT:
        out["spread_consumes_edge"] = True
    return out


def evaluate_scalp_verified_signals(db_path: str, *, now_ts: float | None = None) -> list[VerifiedAlphaSignal]:
    """Evaluate verified SCALP_V2 capitulation-flush and BTC 5m lead-lag signals."""
    return list(evaluate_scalp_scan(db_path, now_ts=now_ts)["signals"])


def evaluate_paper_btc_signals(db_path: str, bar_open: int, *, now_ts: float | None = None) -> dict[str, VerifiedAlphaSignal]:
    """Standalone BTC paper trials using the existing impulse/flush thresholds.

    Never compare BTC with itself for lead-lag and never emit a live setup ID.
    A signal is tied to the exact synchronized closed minute, as with the alts.
    """
    moment = float(now_ts if now_ts is not None else time.time())
    symbol = "BTCUSDT"
    bars = _load_closed_1m_bars(db_path, symbol, limit=75, as_of=min(moment, bar_open + 60))
    if not _btc_market_healthy(bars, moment) or round(bars[-1][0]) != bar_open:
        return {}
    recent_day_volume = sum(float(bar[5] or 0.0) for bar in bars[-DAY_RECENT_VOLUME_BARS:])
    recent_scalp_volume = sum(float(bar[5] or 0.0) for bar in bars[-SCALP_RECENT_VOLUME_BARS:])
    frozen_btc = _compute_frozen_spec_features(bars, bars, bar_open)
    if isinstance(frozen_btc, dict):
        alt_r5: list[float] = []
        alt_r15: list[float] = []
        for asym in ALT_UNIVERSE:
            abars = _load_closed_1m_bars(db_path, asym, limit=20, as_of=min(moment, bar_open + 60))
            if len(abars) >= 16 and round(abars[-1][0]) == bar_open:
                r5 = _aligned_return(abars, 5)
                r15 = _aligned_return(abars, 15)
                if r5 is not None:
                    alt_r5.append(r5)
                if r15 is not None:
                    alt_r15.append(r15)
        if alt_r5:
            frozen_btc["rs5"] = float(frozen_btc["b5"] - sum(alt_r5) / len(alt_r5))
        if alt_r15:
            frozen_btc["rs15"] = float(frozen_btc["b15"] - sum(alt_r15) / len(alt_r15))
    signals = {}
    for engine, setup, lookback, direction, threshold in (
        ("DAY_V2", DAY_PAPER_BTC_SETUP, 15, 1, DAY_BTC_15M_MIN_RET),
        ("SCALP_V2", SCALP_PAPER_BTC_SETUP, 60, -1, -SCALP_CRASH_60M_MAX_RET),
    ):
        if engine == "DAY_V2" and recent_day_volume <= 0.0:
            continue
        if engine == "SCALP_V2" and recent_scalp_volume <= 0.0:
            continue
        move = _aligned_return(bars, lookback)
        if move is None or direction * move < threshold:
            continue
        atr_val = _estimate_atr_15m(bars)
        if engine == "DAY_V2":
            atr_val = _estimate_atr_from_closed_bars(_day_closed_15m_bars(db_path, symbol, as_of=moment, bars_1m=bars)) or atr_val
        signals[engine] = VerifiedAlphaSignal(
            engine_id=engine,
            symbol=symbol,
            setup=setup,
            score=direction * move,
            bar_open_ts=bar_open,
            bar_close_ts=bar_open + 60,
            close_price=float(bars[-1][4]),
            atr_15m=atr_val,
            detail=f"btc{lookback}m={move * 1e4:+.1f}bp paper_only",
            opportunity_id=_make_opportunity_id(engine, symbol, setup, bar_open),
            frozen_features=dict(frozen_btc) if frozen_btc is not None else None,
        )
    return signals


def is_symbol_on_verified_cooldown(
    db_path: str,
    engine_id: str,
    symbol: str,
    *,
    now_ts: float | None = None,
    cooldown_sec: float = VERIFIED_SIGNAL_COOLDOWN_SEC,
    mode: str | None = None,
) -> bool:
    """True when ``engine_id`` traded ``symbol`` within ``cooldown_sec`` at ``now_ts`` (restart-safe).

    Applies the exact numeric UTC epoch upper bound ``mystic_ts_epoch(timestamp) <= moment``
    *before* ``ORDER BY ... DESC LIMIT 1`` so future trades never conceal an earlier trade
    whose cooldown was active at a historical ``now_ts``, regardless of ISO/epoch string format.
    """
    moment = float(now_ts if now_ts is not None else time.time())
    if float(cooldown_sec) <= 0.0:
        return False
    variants = _symbol_variants(symbol)
    placeholders = ",".join("?" for _ in variants)
    try:
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=10.0)
    except sqlite3.Error:
        return False
    try:
        conn.create_function("mystic_ts_epoch", 1, _parse_ts_epoch, deterministic=True)
        cols = {str(r[1]) for r in conn.execute("PRAGMA table_info(paper_trades)")}
        mode_clause = ""
        eff_mode = str(mode if mode is not None else (os.getenv("TRADING_MODE", "") or "")).strip().lower()
        if "mode" in cols:
            if eff_mode == "live":
                mode_clause = " AND UPPER(COALESCE(NULLIF(TRIM(mode), ''), 'LIVE')) = 'LIVE'"
            elif eff_mode == "paper":
                mode_clause = " AND UPPER(COALESCE(NULLIF(TRIM(mode), ''), 'PAPER')) = 'PAPER'"
        row = conn.execute(
            f"""
            SELECT mystic_ts_epoch(timestamp) AS ts_ep
            FROM paper_trades
            WHERE UPPER(COALESCE(engine_id, '')) = ?
              AND symbol IN ({placeholders}){mode_clause}
              AND mystic_ts_epoch(timestamp) > 0.0
              AND mystic_ts_epoch(timestamp) <= ?
            ORDER BY ts_ep DESC, rowid DESC
            LIMIT 1
            """,
            (str(engine_id or "").upper(), *variants, moment),
        ).fetchone()
    except sqlite3.Error:
        return False
    finally:
        conn.close()
    if not row or row[0] is None:
        return False
    last_ts = float(row[0])
    return last_ts > 0.0 and 0.0 <= (moment - last_ts) < float(cooldown_sec)


def verified_alpha_only_enabled() -> bool:
    """True when legacy (non-verified) DAY_V2/SCALP_V2 entries are disabled (default on)."""
    raw = str(os.getenv("MYSTIC_VERIFIED_ALPHA_ONLY", "true") or "true").strip().lower()
    return raw not in {"0", "false", "no", "off"}


def verified_scalp_executable_edge() -> dict[str, float]:
    """Canonical executable_edge payload for verified SCALP_V2 order-boundary checks.

    Uses the 113-day validated net expectancy (+14.1 bps at 6.6 bps baseline cost)
    so ``edge_at_order_boundary`` permits normal fills while still rejecting
    entries if live spread/impact or ask drift consumes the validated edge.
    """
    return {
        "final_executable_edge_pct": SCALP_VERIFIED_EXPECTED_NET_PCT,
        "live_cost_pct": SCALP_VERIFIED_BASELINE_COST_PCT,
        "expected_move_pct": SCALP_VERIFIED_EXPECTED_NET_PCT + SCALP_VERIFIED_BASELINE_COST_PCT,
    }


__all__ = [
    "ALL_VERIFIED_SETUPS",
    "ALT_UNIVERSE",
    "DAY_ALT_15M_MIN_LAG",
    "DAY_BTC_15M_MIN_RET",
    "DAY_LEAD_LAG_CATASTROPHIC_PCT",
    "DAY_LEAD_LAG_MAX_HOLD_MIN",
    "DAY_LEAD_LAG_RESPONSE_MIN",
    "DAY_VERIFIED_LEAD_LAG_SETUP",
    "DAY_VERIFIED_SETUPS",
    "SCALP_ALT_5M_MIN_LAG",
    "SCALP_BTC_5M_MIN_RET",
    "SCALP_CRASH_60M_MAX_RET",
    "SCALP_VERIFIED_BASELINE_COST_PCT",
    "SCALP_VERIFIED_CAPITULATION_SETUP",
    "SCALP_VERIFIED_CATASTROPHIC_PCT",
    "SCALP_VERIFIED_EXPECTED_NET_PCT",
    "SCALP_VERIFIED_LEAD_LAG_SETUP",
    "SCALP_VERIFIED_MAX_HOLD_MIN",
    "SCALP_VERIFIED_SETUPS",
    "VERIFIED_MAX_CONCURRENT_PER_ENGINE",
    "VERIFIED_SIGNAL_COOLDOWN_SEC",
    "VerifiedAlphaSignal",
    "evaluate_day_verified_signals",
    "evaluate_scalp_scan",
    "evaluate_scalp_verified_signals",
    "is_symbol_on_verified_cooldown",
    "latest_synchronized_closed_1m_bar_open",
    "verified_alpha_only_enabled",
    "verified_scalp_executable_edge",
]
