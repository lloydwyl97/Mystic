"""Causal multi-hour DAY context from closed candles only.

DAY entries still refine on the 15-minute clock. Ranking, hold and sell read
1h, 4h, 12h and 24h development so short-term noise does not dominate the
intraday thesis. Missing history stays missing; it is never filled from a
future bar.
"""

from __future__ import annotations

import math
import sqlite3
from typing import Any

HORIZONS_MIN: tuple[tuple[str, int], ...] = (
    ("15m", 15),
    ("1h", 60),
    ("2h", 120),
    ("4h", 240),
    ("6h", 360),
    ("12h", 720),
    ("24h", 1440),
)
UNIVERSE: tuple[str, ...] = ("BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT")


def _finite(value: Any) -> float | None:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _closed_1m(db_path: str, symbol: str, *, as_of: float, limit: int) -> list[tuple[float, float, float]]:
    from backend.services.verified_alpha_signals import _load_closed_1m_bars

    bars = _load_closed_1m_bars(db_path, symbol, limit=limit, as_of=as_of)
    return [(float(bar[0]), float(bar[4]), float(bar[5])) for bar in bars]


def _closed_interval(db_path: str, symbol: str, *, interval: str, bar_sec: int, as_of: float, limit: int) -> list[tuple[float, float, float, float]]:
    from backend.services.verified_alpha_signals import _load_closed_interval_bars

    bars = _load_closed_interval_bars(db_path, symbol, interval=interval, bar_sec=bar_sec, limit=limit, as_of=as_of)
    return [(float(bar[0]), float(bar[4]), float(bar[5]), float(bar[2])) for bar in bars]


def _expected_last_closed_open(as_of: float, bar_sec: int) -> int:
    return int(float(as_of) // int(bar_sec)) * int(bar_sec) - int(bar_sec)


def _htf_return(
    bars: list[tuple[float, float, float, float]],
    bars_back: int,
    *,
    bar_sec: int,
    as_of: float,
) -> float | None:
    if len(bars) <= bars_back:
        return None
    last_open = int(bars[-1][0])
    first_open = int(bars[-1 - bars_back][0])
    if last_open != _expected_last_closed_open(as_of, bar_sec):
        return None
    if last_open - first_open != int(bars_back) * int(bar_sec):
        return None
    last = _finite(bars[-1][1])
    first = _finite(bars[-1 - bars_back][1])
    if last and last > 0 and first and first > 0:
        return (last - first) / first
    return None


def _window_returns(bars, end):
    # Match both markets on the same closed UTC minute. Missing endpoints
    # cannot be replaced with older prices just because a row is available.
    prices = {int(t): _finite(price) for t, price, _ in bars}
    last = prices.get(end)
    out = {}
    for name, minutes in HORIZONS_MIN:
        first = prices.get(end - minutes * 60)
        out[name] = (last - first) / first if last and last > 0 and first and first > 0 else None
    return out


def _htf_window_returns(
    bars_15: list[tuple[float, float, float, float]],
    bars_1h: list[tuple[float, float, float, float]],
    bars_4h: list[tuple[float, float, float, float]],
    *,
    as_of: float,
) -> dict[str, float | None]:
    ret_4h = _htf_return(bars_4h, 1, bar_sec=14400, as_of=as_of)
    if ret_4h is None:
        ret_4h = _htf_return(bars_1h, 4, bar_sec=3600, as_of=as_of)
    ret_12h = _htf_return(bars_4h, 3, bar_sec=14400, as_of=as_of)
    if ret_12h is None:
        ret_12h = _htf_return(bars_1h, 12, bar_sec=3600, as_of=as_of)
    ret_24h = _htf_return(bars_1h, 24, bar_sec=3600, as_of=as_of)
    if ret_24h is None:
        ret_24h = _htf_return(bars_4h, 6, bar_sec=14400, as_of=as_of)
    return {
        "15m": _htf_return(bars_15, 1, bar_sec=900, as_of=as_of),
        "1h": _htf_return(bars_1h, 1, bar_sec=3600, as_of=as_of),
        "2h": _htf_return(bars_1h, 2, bar_sec=3600, as_of=as_of),
        "4h": ret_4h,
        "6h": _htf_return(bars_1h, 6, bar_sec=3600, as_of=as_of),
        "12h": ret_12h,
        "24h": ret_24h,
    }


def read_day_intraday_context(db_path: str, symbol: str, *, as_of: float) -> dict[str, Any]:
    """Return closed-bar multi-hour context for one DAY symbol."""
    bars_15 = _closed_interval(db_path, symbol, interval="15m", bar_sec=900, as_of=as_of, limit=100)
    bars_1h = _closed_interval(db_path, symbol, interval="1h", bar_sec=3600, as_of=as_of, limit=30)
    bars_4h = _closed_interval(db_path, symbol, interval="4h", bar_sec=14400, as_of=as_of, limit=12)
    leader = symbol.upper().replace("/", "").replace("-", "") in ("BTC", "BTCUSDT")
    bars = _closed_1m(db_path, symbol, as_of=as_of, limit=1500)
    btc = bars if leader else _closed_1m(db_path, "BTCUSDT", as_of=as_of, limit=1500)
    end = int(as_of // 60) * 60 - 60
    if len(bars_1h) >= 5 and len(bars_15) >= 2:
        horizons = _htf_window_returns(bars_15, bars_1h, bars_4h, as_of=as_of)
        if leader:
            btc_horizons = horizons.copy()
        else:
            btc_horizons = _htf_window_returns(
                _closed_interval(db_path, "BTCUSDT", interval="15m", bar_sec=900, as_of=as_of, limit=100),
                _closed_interval(db_path, "BTCUSDT", interval="1h", bar_sec=3600, as_of=as_of, limit=30),
                _closed_interval(db_path, "BTCUSDT", interval="4h", bar_sec=14400, as_of=as_of, limit=12),
                as_of=as_of,
            )
        hour_vols = [_finite(v) for _t, _c, v, _h in bars_1h[-24:]]
        participation = None
        hours_contiguous = len(bars_1h) >= 24 and int(bars_1h[-1][0]) == _expected_last_closed_open(as_of, 3600) and int(bars_1h[-1][0]) - int(bars_1h[-24][0]) == 23 * 3600
        if hours_contiguous and len(hour_vols) == 24 and all(v is not None and v >= 0 for v in hour_vols):
            total = sum(hour_vols)
            if total:
                participation = 24 * hour_vols[-1] / total
    else:
        horizons = _window_returns(bars, end)
        btc_horizons = horizons.copy() if leader else _window_returns(btc, end)
        volumes = {int(t): _finite(v) for t, _, v in bars if end - 86400 < t <= end and t % 60 == 0}
        participation = None
        if len(volumes) == 1440 and all(v is not None and v >= 0 for v in volumes.values()):
            total = sum(volumes.values())
            if total:
                participation = 24 * sum(v for t, v in volumes.items() if t > end - 3600) / total
    rel = {}
    for name, _minutes in HORIZONS_MIN:
        if horizons[name] is None or btc_horizons[name] is None:
            rel[name] = None
        else:
            rel[name] = float(horizons[name]) - float(btc_horizons[name])
    ret_1h = horizons["1h"]
    ret_4h = horizons["4h"]
    ret_12h = horizons["12h"]
    developing = bool(ret_1h is not None and ret_4h is not None and ret_1h > 0 and ret_4h > 0)
    established = bool(developing and ret_12h is not None and ret_12h > 0)
    exhausted = bool(ret_1h is not None and ret_4h is not None and ret_4h > 0 and ret_1h < 0)
    reversal = bool(ret_4h is not None and ret_12h is not None and ret_4h < 0 and ret_12h < 0 and (ret_1h or 0) < 0)
    return {
        "symbol": symbol,
        "as_of": float(as_of),
        "bars": len(bars),
        "horizons": horizons,
        "btc_horizons": btc_horizons,
        "relative_strength": rel,
        "volume_participation": participation,
        "developing_trend": developing,
        "established_trend": established,
        "trend_exhaustion": exhausted,
        "reversal": reversal,
        "btc_leadership": bool(not leader and (btc_horizons.get("1h") or 0) > 0 and (rel.get("1h") or 0) < 0),
    }


def day_context_rank_tilt(context: dict[str, Any] | None) -> float:
    """Bounded ranking tilt from multi-hour context. Never a fill veto."""
    if not context:
        return 0.0
    tilt = 0.0
    horizons = context.get("horizons") or {}
    rel = context.get("relative_strength") or {}
    for name, weight in (("1h", 0.15), ("4h", 0.25), ("12h", 0.30), ("24h", 0.30)):
        value = _finite(horizons.get(name))
        if value is not None:
            tilt += weight * max(-0.02, min(0.02, value))
        rs = _finite(rel.get(name))
        if rs is not None:
            tilt += 0.10 * weight * max(-0.02, min(0.02, rs))
    if context.get("established_trend"):
        tilt += 0.0004
    if context.get("trend_exhaustion") or context.get("reversal"):
        tilt -= 0.0004
    part = _finite(context.get("volume_participation"))
    if part is not None:
        tilt += 0.0002 * max(-1.0, min(1.0, part - 1.0))
    return max(-0.003, min(0.003, tilt))


def day_multihour_hold_terminal(
    context: dict[str, Any] | None,
    *,
    unrealized_net: float,
    terminal: float | None,
    mfe: float = 0.0,
    roundtrip_cost: float = 0.00066,
) -> float | None:
    """Keep a developed DAY hold through noise and intact multi-hour pullbacks.

    A failed entry that never cleared costs is not extended. A missing terminal
    still holds. Catastrophic and structural exits stay outside this function.
    """
    if terminal is None:
        return terminal
    cost = max(0.0, float(roundtrip_cost or 0.0))
    net = float(unrealized_net)
    developed = float(mfe or 0.0) > cost
    if net <= 0.0 and not developed:
        return terminal
    intact = bool(context) and not context.get("reversal") and not context.get("trend_exhaustion") and bool(context.get("established_trend") or context.get("developing_trend"))
    if intact and (net > 0.0 or (developed and net > -cost)):
        return max(float(terminal), net)
    return terminal


def forecast_calibration_adjustment(paper_path: str, setup: str, *, before: float, limit: int = 20) -> float:
    """Mean matured forecast error for this setup, bounded and causal."""
    try:
        conn = sqlite3.connect(f"file:{paper_path}?mode=ro", uri=True, timeout=5.0)
    except sqlite3.Error:
        return 0.0
    try:
        rows = conn.execute(
            """
            SELECT forecast_error FROM paper_forecast_error_log
            WHERE engine_id='DAY_V2' AND setup=? AND closed_at<? AND forecast_error IS NOT NULL
              AND outcome_source='PAPER_BROKER_CONFIRMED' AND forecast_lineage='paired_decision_time'
              AND predicted_net IS NOT NULL
            ORDER BY closed_at DESC, opportunity DESC LIMIT ?
            """,
            (str(setup), float(before), int(limit)),
        ).fetchall()
    except sqlite3.Error:
        return 0.0
    finally:
        conn.close()
    vals = [_finite(row[0]) for row in rows]
    nums = [v for v in vals if v is not None]
    if len(nums) < 5:
        return 0.0
    mean = sum(nums) / len(nums)
    return max(-0.002, min(0.002, mean))
