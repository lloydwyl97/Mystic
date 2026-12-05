"""
Market-Role & Multi-Timeframe Market Intelligence — per-symbol causal context for BTC, ETH, SOL, XRP.

Design rules (all must hold):
  - No permanent directional points awarded for role labels alone.
  - Ranking adjustments come only from live measured data and learned outcomes.
  - BTC self-comparison forces correlation=1.0, beta=1.0, rs=0.0.
  - Candle arrays are timestamp-aligned before computing returns/RS.
  - Missing, duplicate, or insufficient data returns null — never fabricated.
  - Learned adjustments require MIN_OUTCOME_SAMPLES before activation.
  - Total influence of live + learned context on ranking is capped at ±0.08.
  - Nothing here blocks a trade or introduces bearish-market restrictions.
"""

from __future__ import annotations

import contextlib
import logging
import math
import time
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Role assignments — descriptive metadata only, no ranking points
# ---------------------------------------------------------------------------

MARKET_ROLES: dict[str, str] = {
    "BTCUSDT": "market_leader",
    "ETHUSDT": "infrastructure_leader",
    "SOLUSDT": "high_beta_momentum",
    "XRPUSDT": "catalyst_driven",
}

ROLE_CODES: dict[str, int] = {
    "market_leader": 0,
    "infrastructure_leader": 1,
    "high_beta_momentum": 2,
    "catalyst_driven": 3,
}

MTF_STATES: tuple[str, ...] = (
    "sustained_uptrend",
    "sustained_downtrend",
    "countertrend_rebound",
    "genuine_recovery",
    "capitulation",
    "consolidation",
)

RELATIVE_STATES: tuple[str, ...] = (
    "relative_strength",
    "relative_weakness",
    "inline",
)

CONTINUATION_STATES: tuple[str, ...] = (
    "trend_continuation",
    "trend_exhaustion",
    "neutral",
)

# Lookback bars for correlation/beta on 1h timeframe
_CORR_LOOKBACK_BARS = 48  # 48h rolling window on 1h bars

# Minimum feature weight to avoid noise amplification
_RS_MIN_SIGNAL = 0.003  # 0.3% slope difference before RS contributes
_MOM_NEUTRAL = 0.5  # momentum score == neutral
_VOL_NEUTRAL = 0.35  # volatility normalised mid-point
_VA_NEUTRAL = 1.0  # volume acceleration == flat
_CORR_NEUTRAL = 0.5  # correlation normalised mid-point (raw 0.0 = neutral)

# Higher timeframes carry larger structural weight so 1m/5m dead-cat bounces
# do not disguise persistent 4h/1d selling pressure.
_TF_WEIGHTS: dict[str, float] = {
    "1m": 0.06,
    "5m": 0.10,
    "15m": 0.16,
    "1h": 0.24,
    "4h": 0.24,
    "1d": 0.20,
}


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


@dataclass
class MarketRoleContext:
    """Live structured multi-timeframe & market-role context for one symbol."""

    symbol: str
    market_role: str  # descriptive label only — no ranking points from label alone
    role_code: int  # 0-3 numeric for feature encoding

    # BTC relative strength (short = 1h slope diff, medium = 4h slope diff)
    rs_short_1h: float | None  # range approx ±0.20 (clipped)
    rs_medium_4h: float | None  # range approx ±0.20 (clipped)

    # Cross-asset metrics (computed from timestamp-aligned 1h OHLCV, 48-bar window)
    btc_correlation: float | None  # Pearson [-1, +1]
    btc_beta: float | None  # regression beta

    # Composite scores
    momentum_score: float | None  # weighted MTF ema_align + slope composite [0,1]
    volatility_score: float | None  # normalized ATR [0=low, 1=high]
    volume_accel: float | None  # recent_vol / historic_vol (1.0 = flat)

    # Catalyst / news (from pluggable provider)
    catalyst_score: float | None  # [0, 1]
    catalyst_source: str  # provider name or "unavailable"
    catalyst_category: str | None
    catalyst_freshness_sec: int | None

    # Market regime context (1h compatibility fields)
    market_regime: str  # "trending_up" / "chop" / "trending_down"
    risk_regime: str  # "risk_on" / "neutral" / "risk_off"

    # Live context adjustment (data-driven, no static role points)
    live_context_adjustment: float = 0.0

    # Source and quality metadata
    source_status: str = "unavailable"
    freshness_sec: float = 0.0
    computed_at: float = field(default_factory=time.time)

    # Integrated multi-timeframe intelligence (append-only defaults preserve compatibility)
    mtf_state: str = "consolidation"
    relative_state: str = "inline"
    continuation_state: str = "neutral"
    rs_long_24h: float | None = None
    htf_trend_score: float | None = None  # [-1, +1] across 1h, 4h, 1d
    broad_selling_pressure: float | None = None  # [0, 1] persistent multi-day drawdown/breadth deficit
    rebound_quality_score: float | None = None  # [-1, +1] genuine recovery (+) vs dead-cat rebound (-)
    capitulation_score: float | None = None  # [0, 1] flush intensity + volume surge
    consolidation_score: float | None = None  # [0, 1] range compression & low directional efficiency
    continuation_score: float | None = None  # [-1, +1] continuation (+) vs exhaustion (-)
    trend_efficiency_4h: float | None = None  # [-1, +1] net 4h displacement / path length
    wick_absorption_15m: float | None = None  # [-0.5, +0.5] intrabar buyer recovery off lows
    volatility_compression: float | None = None  # [-1, +1] short-vs-4h range expansion
    universe_breadth_4h: float | None = None  # [0, 1] share of universe above 4h structure
    order_flow_imbalance: float | None = None  # [-1, +1] signed aggressor/book pressure
    sentiment_score: float | None = None  # [-1, +1] normalized Fear/Greed context

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["freshness_sec"] = round(time.time() - self.computed_at, 1)
        return d

    def live_ranking_delta(self) -> float:
        """
        Live data-driven ranking adjustment.
        All components come from measured values — no points for role labels.
        Range: ±0.06.  Never a gate.
        """
        delta = 0.0

        # BTC-relative strength: symbol outperforming BTC → mild boost
        rs = self.rs_short_1h
        if rs is not None and abs(rs) >= _RS_MIN_SIGNAL:
            delta += max(-0.015, min(0.015, rs * 1.5))

        # Medium-term RS confirmation (strongest cross-sectional predictor on DAY catch-up)
        rs4 = self.rs_medium_4h
        if rs4 is not None and abs(rs4) >= _RS_MIN_SIGNAL:
            delta += max(-0.012, min(0.012, rs4 * 0.9))

        # Momentum: above-neutral is constructive, below-neutral is cautionary
        mom = self.momentum_score
        if mom is not None:
            mom_deviation = mom - _MOM_NEUTRAL
            delta += max(-0.012, min(0.012, mom_deviation * 0.12))

        # Higher-timeframe structure & rebound quality (distinguishes genuine recovery from dead-cat bounce)
        if self.rebound_quality_score is not None:
            delta += max(-0.010, min(0.010, self.rebound_quality_score * 0.012))

        # 4h directional efficiency & continuation vs exhaustion
        if self.continuation_score is not None:
            delta += max(-0.008, min(0.008, self.continuation_score * 0.010))

        # Volume acceleration & signed order-flow confirmation
        va = self.volume_accel
        if va is not None:
            va_deviation = va - _VA_NEUTRAL
            delta += max(-0.008, min(0.008, va_deviation * 0.008))
        if self.order_flow_imbalance is not None:
            delta += max(-0.006, min(0.006, self.order_flow_imbalance * 0.008))

        # Catalyst: positive score → small constructive lift
        cat = self.catalyst_score
        if cat is not None and cat > 0.55:
            delta += min(0.012, (cat - 0.55) * 0.025)

        return round(max(-0.06, min(0.06, delta)), 4)

    def full_ranking_delta(self, learned_adjustment: float = 0.0) -> float:
        """
        live_ranking_delta() + learned_adjustment, total capped ±0.08.
        learned_adjustment comes from market_role_outcome_learner.
        """
        total = self.live_ranking_delta() + learned_adjustment
        return round(max(-0.08, min(0.08, total)), 4)


# ---------------------------------------------------------------------------
# Timestamp alignment & math helpers
# ---------------------------------------------------------------------------


def _ts(row: list | tuple) -> int:
    """Extract integer timestamp from OHLCV row."""
    try:
        return int(row[0])
    except (TypeError, IndexError, ValueError):
        return 0


def _align_candles(
    sym_rows: list | None,
    btc_rows: list | None,
) -> tuple[list, list]:
    """
    Return two lists of rows sharing the same timestamps, in ascending order.
    Drops rows present in only one series (gaps, exchange outages, etc.).
    Handles duplicates by keeping the last row per timestamp.
    Returns ([], []) when either input is None or empty.
    """
    if not sym_rows or not btc_rows:
        return [], []

    sym_by_ts: dict[int, list] = {}
    for r in sym_rows:
        t = _ts(r)
        if t:
            sym_by_ts[t] = r

    btc_by_ts: dict[int, list] = {}
    for r in btc_rows:
        t = _ts(r)
        if t:
            btc_by_ts[t] = r

    common = sorted(sym_by_ts.keys() & btc_by_ts.keys())
    if not common:
        return [], []

    return [sym_by_ts[t] for t in common], [btc_by_ts[t] for t in common]


def _returns(closes: np.ndarray) -> np.ndarray:
    """Log returns, safe for zero/near-zero prices."""
    if len(closes) < 2:
        return np.array([], dtype=np.float64)
    safe = np.where(closes > 0, closes, np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.diff(np.log(safe))
    return r[~np.isnan(r)]


def _pearson_correlation(a: np.ndarray, b: np.ndarray) -> float | None:
    n = min(len(a), len(b))
    if n < 10:
        return None
    a, b = a[-n:], b[-n:]
    std_a, std_b = float(np.std(a)), float(np.std(b))
    if std_a < 1e-10 or std_b < 1e-10:
        return None
    corr = float(np.corrcoef(a, b)[0, 1])
    if not np.isfinite(corr):
        return None
    return round(max(-1.0, min(1.0, corr)), 4)


def _beta(sym_returns: np.ndarray, btc_returns: np.ndarray) -> float | None:
    n = min(len(sym_returns), len(btc_returns))
    if n < 10:
        return None
    s, b = sym_returns[-n:], btc_returns[-n:]
    var_b = float(np.var(b))
    if var_b < 1e-12:
        return None
    cov = float(np.cov(s, b)[0, 1])
    return round(cov / var_b, 4)


def _slope_diff_pct(
    sym_rows: list | None,
    btc_rows: list | None,
    lookback: int,
) -> float | None:
    """
    Slope difference (sym - btc) as fraction of price, timestamp-aligned.
    Range ≈ ±0.20.
    """
    sym_aligned, btc_aligned = _align_candles(sym_rows, btc_rows)
    if len(sym_aligned) < lookback + 1 or len(btc_aligned) < lookback + 1:
        return None

    def _slope(rows: list) -> float | None:
        ref = float(rows[-(lookback + 1)][4])
        if ref == 0:
            return None
        return (float(rows[-1][4]) - ref) / ref

    s = _slope(sym_aligned)
    b = _slope(btc_aligned)
    if s is None or b is None:
        return None
    return round(max(-0.20, min(0.20, s - b)), 6)


def _ema_scalar(closes: np.ndarray, period: int) -> float:
    if len(closes) == 0:
        return 0.0
    k = 2.0 / (period + 1.0)
    val = float(closes[0])
    for v in closes[1:]:
        val = float(v) * k + val * (1.0 - k)
    return val


def _rsi_scalar(closes: np.ndarray, period: int = 14) -> float:
    if len(closes) <= period:
        return 50.0
    diff = np.diff(closes)
    gains = np.where(diff > 0, diff, 0.0)
    losses = np.where(diff < 0, -diff, 0.0)
    avg_g = float(np.mean(gains[:period]))
    avg_l = float(np.mean(losses[:period]))
    for i in range(period, len(diff)):
        avg_g = (avg_g * (period - 1) + float(gains[i])) / period
        avg_l = (avg_l * (period - 1) + float(losses[i])) / period
    if avg_l <= 1e-12:
        return 100.0
    rs = avg_g / avg_l
    return float(100.0 - (100.0 / (1.0 + rs)))


def _momentum_score(mtf_data: dict[str, Any] | None) -> float | None:
    """
    Higher-timeframe-weighted composite momentum [0, 1] from MTF ema_align and slope.
    0.5 = neutral, >0.5 = bullish momentum, <0.5 = bearish.
    Weighting 1h/4h/1d above 1m/5m prevents brief countertrend bounces from masking
    persistent multi-timeframe selling pressure.
    """
    if not mtf_data:
        return None
    weighted_sum = 0.0
    total_weight = 0.0
    for tf, w in _TF_WEIGHTS.items():
        snap = mtf_data.get(tf)
        if isinstance(snap, dict) and snap.get("bars", 0) > 3:
            align = float(snap.get("ema_align", 0.5))
            slope = float(snap.get("slope", 0.0))
            slope_norm = 0.5 + max(-0.5, min(0.5, slope * 25.0))
            weighted_sum += w * (0.55 * align + 0.45 * slope_norm)
            total_weight += w
    if total_weight <= 0.0:
        return None
    return round(max(0.0, min(1.0, weighted_sum / total_weight)), 4)


def _volatility_score(sym_rows_1h: list | None) -> float | None:
    """
    Normalized volatility [0, 1].
    0.5% 1h ATR ≈ 0.25; 2%+ 1h ATR ≈ 1.0.
    """
    if not sym_rows_1h or len(sym_rows_1h) < 14:
        return None
    highs = np.array([float(r[2]) for r in sym_rows_1h], dtype=np.float64)
    lows = np.array([float(r[3]) for r in sym_rows_1h], dtype=np.float64)
    closes = np.array([float(r[4]) for r in sym_rows_1h], dtype=np.float64)
    tr = np.maximum.reduce(
        [
            highs[1:] - lows[1:],
            np.abs(highs[1:] - closes[:-1]),
            np.abs(lows[1:] - closes[:-1]),
        ]
    )
    atr14 = float(np.mean(tr[-14:]))
    ref = float(closes[-1]) or 1.0
    atr_pct = atr14 / ref
    return round(min(1.0, atr_pct / 0.02), 4)


def _volume_acceleration(recent_vol: float, hist_vol: float) -> float | None:
    if hist_vol <= 0:
        return None
    return round(min(5.0, recent_vol / hist_vol), 4)


def classify_integrated_market_intelligence(
    *,
    is_btc: bool,
    sym_rows_15m: list | None = None,
    sym_rows_1h: list | None = None,
    sym_rows_4h: list | None = None,
    sym_rows_1d: list | None = None,
    btc_rows_1h: list | None = None,
    btc_rows_4h: list | None = None,
    btc_rows_1d: list | None = None,
    mtf_data: dict[str, Any] | None = None,
    rs_short_1h: float | None = None,
    rs_medium_4h: float | None = None,
    volume_accel: float | None = None,
    universe_breadth_4h: float | None = None,
    broad_24h_change_pct: float | None = None,
    order_flow_imbalance: float | None = None,
    sentiment_score: float | None = None,
) -> dict[str, Any]:
    """Synthesize multi-timeframe structure, momentum, breadth, volatility, flow & sentiment.

    Explicitly distinguishes:
      - sustained_uptrend / sustained_downtrend
      - countertrend_rebound vs genuine_recovery
      - capitulation
      - consolidation
      - relative_strength / relative_weakness / inline
      - trend_continuation / trend_exhaustion / neutral

    Purely analytical/ranking intelligence: never blocks an entry.
    """
    rows_1h = btc_rows_1h if (is_btc and not sym_rows_1h) else sym_rows_1h
    rows_4h = btc_rows_4h if (is_btc and not sym_rows_4h) else sym_rows_4h
    rows_1d = btc_rows_1d if (is_btc and not sym_rows_1d) else sym_rows_1d

    # 24h relative strength vs BTC
    rs_24h: float | None = 0.0 if is_btc else None
    if not is_btc:
        if sym_rows_1h and btc_rows_1h:
            rs_24h = _slope_diff_pct(sym_rows_1h, btc_rows_1h, lookback=24)
        if rs_24h is None and sym_rows_1d and btc_rows_1d:
            rs_24h = _slope_diff_pct(sym_rows_1d, btc_rows_1d, lookback=1)

    if not rows_1h or len(rows_1h) < 6:
        return {
            "mtf_state": "consolidation",
            "relative_state": "inline",
            "continuation_state": "neutral",
            "rs_long_24h": rs_24h,
            "htf_trend_score": None,
            "broad_selling_pressure": None,
            "rebound_quality_score": None,
            "capitulation_score": None,
            "consolidation_score": None,
            "continuation_score": None,
            "trend_efficiency_4h": None,
            "wick_absorption_15m": None,
            "volatility_compression": None,
        }

    c1 = np.array([float(r[4]) for r in rows_1h], dtype=np.float64)
    h1 = np.array([float(r[2]) for r in rows_1h], dtype=np.float64)
    l1 = np.array([float(r[3]) for r in rows_1h], dtype=np.float64)
    last_c = float(c1[-1])
    if last_c <= 0.0 or not math.isfinite(last_c):
        return {
            "mtf_state": "consolidation",
            "relative_state": "inline",
            "continuation_state": "neutral",
            "rs_long_24h": rs_24h,
            "htf_trend_score": None,
            "broad_selling_pressure": None,
            "rebound_quality_score": None,
            "capitulation_score": None,
            "consolidation_score": None,
            "continuation_score": None,
            "trend_efficiency_4h": None,
            "wick_absorption_15m": None,
            "volatility_compression": None,
        }

    ret_1h = float(c1[-1] / c1[-2] - 1.0) if len(c1) >= 2 and c1[-2] > 0 else 0.0
    ret_4h = float(c1[-1] / c1[-5] - 1.0) if len(c1) >= 5 and c1[-5] > 0 else 0.0
    ret_24h = float(c1[-1] / c1[-25] - 1.0) if len(c1) >= 25 and c1[-25] > 0 else (float(c1[-1] / c1[0] - 1.0) if c1[0] > 0 else 0.0)
    hi_72h = float(np.max(h1[-min(len(h1), 72) :]))
    dd_72h = float(last_c / hi_72h - 1.0) if hi_72h > 0 else 0.0

    e1_9 = _ema_scalar(c1, 9)
    e1_21 = _ema_scalar(c1, 21)
    rsi_1h = _rsi_scalar(c1, 14)

    # 4h structure (native 4h candles if present, else 4h stride on 1h candles)
    if rows_4h and len(rows_4h) >= 10:
        c4 = np.array([float(r[4]) for r in rows_4h], dtype=np.float64)
        e4_9 = _ema_scalar(c4, 9)
        e4_21 = _ema_scalar(c4, 21)
    else:
        c4_sub = c1[::4] if len(c1) >= 16 else c1
        e4_9 = _ema_scalar(c4_sub, min(9, len(c4_sub)))
        e4_21 = _ema_scalar(c4_sub, min(21, len(c4_sub)))

    # 1d broader trend slope/structure
    d1_struct = 0.0
    if rows_1d and len(rows_1d) >= 5:
        cd = np.array([float(r[4]) for r in rows_1d], dtype=np.float64)
        ed_7 = _ema_scalar(cd, min(7, len(cd)))
        ed_21 = _ema_scalar(cd, min(21, len(cd)))
        if ed_21 > 0:
            d1_struct = math.tanh(((cd[-1] / ed_21 - 1.0) * 12.0) + ((ed_7 / ed_21 - 1.0) * 15.0))
    elif isinstance(mtf_data, dict) and isinstance(mtf_data.get("1d"), dict) and mtf_data["1d"].get("bars", 0) >= 3:
        d1_struct = math.tanh(float(mtf_data["1d"].get("slope", 0.0)) * 12.0)
    else:
        d1_struct = math.tanh(dd_72h * 10.0)

    s1_term = math.tanh(((last_c / e1_21 - 1.0) if e1_21 > 0 else 0.0) * 35.0)
    s4_term = math.tanh(((e4_9 / e4_21 - 1.0) if e4_21 > 0 else 0.0) * 28.0)
    htf_trend_score = round(max(-1.0, min(1.0, 0.35 * s1_term + 0.40 * s4_term + 0.25 * d1_struct)), 4)

    # 15m short-horizon impulse, wick absorption, and 4h directional path efficiency
    ret_15m = 0.0
    if sym_rows_15m and len(sym_rows_15m) >= 17:
        c15 = np.array([float(r[4]) for r in sym_rows_15m[-17:]], dtype=np.float64)
        h15 = np.array([float(r[2]) for r in sym_rows_15m[-17:]], dtype=np.float64)
        l15 = np.array([float(r[3]) for r in sym_rows_15m[-17:]], dtype=np.float64)
        ret_15m = float(c15[-1] / c15[-2] - 1.0) if c15[-2] > 0 else 0.0
        path_4h = float(np.sum(np.abs(np.diff(c15))))
        eff_4h = float((c15[-1] - c15[0]) / path_4h) if path_4h > 1e-12 else 0.0
        bar_rng = max(float(h15[-1] - l15[-1]), last_c * 1e-4)
        wick_abs = float((c15[-1] - l15[-1]) / bar_rng - 0.5)
        r_recent = float(np.mean(h15[-4:] - l15[-4:]))
        r_base = float(np.mean(h15 - l15))
        vol_comp = math.tanh((r_recent / max(r_base, 1e-9)) - 1.0)
    else:
        win = min(len(c1), 5)
        path_4h = float(np.sum(np.abs(np.diff(c1[-win:])))) if win >= 2 else 0.0
        eff_4h = float((c1[-1] - c1[-win]) / path_4h) if path_4h > 1e-12 else 0.0
        bar_rng = max(float(h1[-1] - l1[-1]), last_c * 1e-4)
        wick_abs = float((c1[-1] - l1[-1]) / bar_rng - 0.5)
        r_recent = float(h1[-1] - l1[-1])
        r_base = float(np.mean(h1[-min(len(h1), 12) :] - l1[-min(len(l1), 12) :]))
        vol_comp = math.tanh((r_recent / max(r_base, 1e-9)) - 1.0)
        if isinstance(mtf_data, dict) and isinstance(mtf_data.get("15m"), dict):
            ret_15m = float(mtf_data["15m"].get("slope", 0.0)) * 0.25

    eff_4h = round(max(-1.0, min(1.0, eff_4h)), 4)
    wick_abs = round(max(-0.5, min(0.5, wick_abs)), 4)
    vol_comp = round(max(-1.0, min(1.0, vol_comp)), 4)

    # Persistent broader selling pressure [0, 1]
    breadth = float(universe_breadth_4h) if universe_breadth_4h is not None else (1.0 if last_c >= e4_21 else 0.0)
    breadth = max(0.0, min(1.0, breadth))
    macro_24h = float(broad_24h_change_pct) if broad_24h_change_pct is not None else ret_24h
    sent_bear = max(0.0, -float(sentiment_score)) if sentiment_score is not None else 0.0
    broad_sell = 0.32 * max(0.0, min(1.0, -macro_24h / 0.08)) + 0.33 * max(0.0, min(1.0, -dd_72h / 0.12)) + 0.25 * (1.0 - breadth) + 0.10 * sent_bear
    broad_sell = round(max(0.0, min(1.0, broad_sell)), 4)

    va = float(volume_accel) if volume_accel is not None and volume_accel > 0 else 1.0
    ofi = float(order_flow_imbalance) if order_flow_imbalance is not None else 0.0

    # Capitulation score [0, 1]: sharp multi-bar flush + volume climax
    flush_mag = max(0.0, -ret_1h / 0.035, -ret_4h / 0.065)
    vol_climax = max(0.0, min(1.0, (va - 1.0) / 1.5))
    cap_score = round(max(0.0, min(1.0, 0.65 * min(1.0, flush_mag) + 0.35 * vol_climax)), 4)

    # Consolidation score [0, 1]: low path efficiency & compressed range
    consol_score = round(max(0.0, min(1.0, (1.0 - min(1.0, abs(eff_4h) / 0.45)) * (0.65 + 0.35 * max(0.0, -vol_comp)))), 4)

    # Rebound quality [-1, +1]: genuine structural recovery (+) vs countertrend bounce under broad selling (-)
    rebound_active = ret_15m > 0.002 or ret_1h > 0.004
    reclaimed_1h = last_c >= e1_21 and e1_9 >= e1_21 * 0.999
    reclaimed_4h = last_c >= e4_21
    rebound_quality = 0.35 * (1.0 if reclaimed_1h else -0.6) + 0.30 * (1.0 if reclaimed_4h else -0.6) + 0.20 * (2.0 * breadth - 1.0) + 0.15 * max(-1.0, min(1.0, ofi + wick_abs)) - 0.35 * broad_sell
    rebound_quality = round(max(-1.0, min(1.0, rebound_quality)), 4)

    # Continuation vs exhaustion [-1, +1]
    overextended = (rsi_1h >= 72.0 and ret_15m <= 0.0) or (rsi_1h <= 28.0 and ret_15m >= 0.0) or (abs(ret_4h) >= 0.035 and vol_comp > 0.35 and abs(eff_4h) < 0.35)
    flow_div = (htf_trend_score > 0.2 and (ofi < -0.25 or wick_abs < -0.2)) or (htf_trend_score < -0.2 and (ofi > 0.25 or wick_abs > 0.2))
    if overextended or flow_div:
        cont_state = "trend_exhaustion"
        cont_score = round(max(-1.0, min(0.0, -0.45 - 0.35 * max(0.0, vol_comp) - 0.20 * (1.0 - abs(eff_4h)))), 4)
    elif abs(eff_4h) >= 0.30 and abs(htf_trend_score) >= 0.22 and (eff_4h * htf_trend_score) > 0:
        cont_state = "trend_continuation"
        cont_score = round(max(0.0, min(1.0, 0.50 * abs(eff_4h) + 0.50 * abs(htf_trend_score))), 4)
    else:
        cont_state = "neutral"
        cont_score = round(0.25 * eff_4h * max(0.0, 1.0 - consol_score), 4)

    # Primary structural MTF state
    if (ret_1h <= -0.025 or ret_4h <= -0.045) and (va >= 1.4 or cap_score >= 0.62):
        mtf_state = "capitulation"
    elif rebound_active and broad_sell >= 0.50 and not reclaimed_4h:
        mtf_state = "countertrend_rebound"
    elif dd_72h <= -0.04 and reclaimed_1h and ret_4h > 0.0 and (breadth >= 0.50 or rebound_quality >= 0.15):
        mtf_state = "genuine_recovery"
    elif abs(eff_4h) < 0.22 and abs(htf_trend_score) < 0.32:
        mtf_state = "consolidation"
    elif htf_trend_score <= -0.22 and broad_sell >= 0.42:
        mtf_state = "sustained_downtrend"
    elif htf_trend_score >= 0.22 and broad_sell < 0.45 and breadth >= 0.50:
        mtf_state = "sustained_uptrend"
    else:
        mtf_state = "consolidation"

    # Relative strength / weakness classification
    if is_btc:
        rel_state = "inline"
    else:
        r1 = float(rs_short_1h or 0.0)
        r4 = float(rs_medium_4h or 0.0)
        r24 = float(rs_24h or 0.0)
        rs_comp = 0.35 * r1 + 0.45 * r4 + 0.20 * r24
        if rs_comp >= 0.004:
            rel_state = "relative_strength"
        elif rs_comp <= -0.004:
            rel_state = "relative_weakness"
        else:
            rel_state = "inline"

    return {
        "mtf_state": mtf_state,
        "relative_state": rel_state,
        "continuation_state": cont_state,
        "rs_long_24h": rs_24h,
        "htf_trend_score": htf_trend_score,
        "broad_selling_pressure": broad_sell,
        "rebound_quality_score": rebound_quality,
        "capitulation_score": cap_score,
        "consolidation_score": consol_score,
        "continuation_score": cont_score,
        "trend_efficiency_4h": eff_4h,
        "wick_absorption_15m": wick_abs,
        "volatility_compression": vol_comp,
    }


# ---------------------------------------------------------------------------
# Main compute function
# ---------------------------------------------------------------------------


async def compute_market_role_context(
    symbol: str,
    *,
    btc_rows_1h: list | None,
    sym_rows_1h: list | None,
    btc_rows_4h: list | None = None,
    sym_rows_4h: list | None = None,
    sym_rows_15m: list | None = None,
    sym_rows_1d: list | None = None,
    btc_rows_1d: list | None = None,
    mtf_data: dict[str, Any] | None = None,
    market_regime: str = "chop",
    volume_24h_usd: float = 0.0,
    volume_2h_usd: float = 0.0,
    universe_breadth_4h: float | None = None,
    broad_24h_change_pct: float | None = None,
    order_flow_imbalance: float | None = None,
    sentiment_score: float | None = None,
    catalyst_provider: Any | None = None,
) -> MarketRoleContext:
    """
    Compute a MarketRoleContext (with integrated multi-timeframe intelligence) for `symbol`.

    BTC self-comparison:
      When symbol == BTCUSDT, correlation and beta are forced to 1.0 and rs to 0.0.
    """
    sym_upper = symbol.upper().replace("/", "").replace("-", "")
    role = MARKET_ROLES.get(sym_upper, "unknown")
    role_code = ROLE_CODES.get(role, -1)

    if market_regime == "trending_up":
        risk_regime = "risk_on"
    elif market_regime == "trending_down":
        risk_regime = "risk_off"
    else:
        risk_regime = "neutral"

    is_btc = sym_upper == "BTCUSDT"

    if is_btc:
        btc_corr: float | None = 1.0
        btc_beta_val: float | None = 1.0
        rs_1h: float | None = 0.0
        rs_4h: float | None = 0.0
    else:
        sym_1h_al, btc_1h_al = _align_candles(sym_rows_1h, btc_rows_1h)
        n = min(len(sym_1h_al), len(btc_1h_al), _CORR_LOOKBACK_BARS)

        if n >= 10:
            sym_closes = np.array([float(r[4]) for r in sym_1h_al[-n:]], dtype=np.float64)
            btc_closes = np.array([float(r[4]) for r in btc_1h_al[-n:]], dtype=np.float64)
            sym_ret = _returns(sym_closes)
            btc_ret = _returns(btc_closes)
            nr = min(len(sym_ret), len(btc_ret))
            btc_corr = _pearson_correlation(sym_ret[-nr:], btc_ret[-nr:]) if nr >= 10 else None
            btc_beta_val = _beta(sym_ret[-nr:], btc_ret[-nr:]) if nr >= 10 else None
        else:
            btc_corr = None
            btc_beta_val = None

        rs_1h = _slope_diff_pct(sym_rows_1h, btc_rows_1h, lookback=1)
        rs_4h = _slope_diff_pct(sym_rows_4h, btc_rows_4h, lookback=1)
        if rs_4h is None and sym_rows_1h and btc_rows_1h:
            rs_4h = _slope_diff_pct(sym_rows_1h, btc_rows_1h, lookback=4)

    mom_score = _momentum_score(mtf_data)
    vol_score = _volatility_score(sym_rows_1h if not is_btc else btc_rows_1h)

    hist_per_2h = (volume_24h_usd / 12.0) if volume_24h_usd > 0 else 0.0
    vol_accel = _volume_acceleration(volume_2h_usd, hist_per_2h)

    cat_score: float | None = None
    cat_source = "unavailable"
    cat_category: str | None = None
    cat_freshness: int | None = None
    if catalyst_provider is not None:
        with contextlib.suppress(Exception):
            cat_result = await catalyst_provider.get_catalyst_score(sym_upper)
            if cat_result is not None:
                cat_score = cat_result.score
                cat_source = cat_result.source
                cat_category = cat_result.category
                cat_freshness = cat_result.freshness_sec

    mtf_intel = classify_integrated_market_intelligence(
        is_btc=is_btc,
        sym_rows_15m=sym_rows_15m,
        sym_rows_1h=sym_rows_1h,
        sym_rows_4h=sym_rows_4h,
        sym_rows_1d=sym_rows_1d,
        btc_rows_1h=btc_rows_1h,
        btc_rows_4h=btc_rows_4h,
        btc_rows_1d=btc_rows_1d,
        mtf_data=mtf_data,
        rs_short_1h=rs_1h,
        rs_medium_4h=rs_4h,
        volume_accel=vol_accel,
        universe_breadth_4h=universe_breadth_4h,
        broad_24h_change_pct=broad_24h_change_pct,
        order_flow_imbalance=order_flow_imbalance,
        sentiment_score=sentiment_score,
    )

    # Align risk_regime display metadata with broader MTF selling pressure when 1h alone says chop
    if risk_regime == "neutral" and mtf_intel["mtf_state"] in {"sustained_downtrend", "countertrend_rebound", "capitulation"}:
        risk_regime = "risk_off"
    elif risk_regime == "neutral" and mtf_intel["mtf_state"] in {"sustained_uptrend", "genuine_recovery"}:
        risk_regime = "risk_on"

    has_live = (is_btc and btc_rows_1h) or (not is_btc and sym_rows_1h and btc_rows_1h)
    source_status = "live" if has_live else ("partial" if (mtf_data or volume_24h_usd > 0) else "unavailable")

    ctx = MarketRoleContext(
        symbol=sym_upper,
        market_role=role,
        role_code=role_code,
        rs_short_1h=rs_1h,
        rs_medium_4h=rs_4h,
        btc_correlation=btc_corr,
        btc_beta=btc_beta_val,
        momentum_score=mom_score,
        volatility_score=vol_score,
        volume_accel=vol_accel,
        catalyst_score=cat_score,
        catalyst_source=cat_source,
        catalyst_category=cat_category,
        catalyst_freshness_sec=cat_freshness,
        market_regime=market_regime,
        risk_regime=risk_regime,
        source_status=source_status,
        freshness_sec=0.0,
        mtf_state=mtf_intel["mtf_state"],
        relative_state=mtf_intel["relative_state"],
        continuation_state=mtf_intel["continuation_state"],
        rs_long_24h=mtf_intel["rs_long_24h"],
        htf_trend_score=mtf_intel["htf_trend_score"],
        broad_selling_pressure=mtf_intel["broad_selling_pressure"],
        rebound_quality_score=mtf_intel["rebound_quality_score"],
        capitulation_score=mtf_intel["capitulation_score"],
        consolidation_score=mtf_intel["consolidation_score"],
        continuation_score=mtf_intel["continuation_score"],
        trend_efficiency_4h=mtf_intel["trend_efficiency_4h"],
        wick_absorption_15m=mtf_intel["wick_absorption_15m"],
        volatility_compression=mtf_intel["volatility_compression"],
        universe_breadth_4h=round(float(universe_breadth_4h), 4) if universe_breadth_4h is not None else None,
        order_flow_imbalance=round(float(order_flow_imbalance), 4) if order_flow_imbalance is not None else None,
        sentiment_score=round(float(sentiment_score), 4) if sentiment_score is not None else None,
    )
    ctx.live_context_adjustment = ctx.live_ranking_delta()
    return ctx


# ---------------------------------------------------------------------------
# In-process cache + Redis cross-process read
# ---------------------------------------------------------------------------

_role_cache: dict[str, MarketRoleContext] = {}
_role_cache_ts: dict[str, float] = {}
_ROLE_CACHE_STALE_SEC = 120.0


def cache_role_context(ctx: MarketRoleContext) -> None:
    _role_cache[ctx.symbol] = ctx
    _role_cache_ts[ctx.symbol] = time.time()


def get_cached_role_context(symbol: str) -> MarketRoleContext | None:
    """In-process cache only (same process as ai_market_context writer)."""
    sym = symbol.upper().replace("/", "").replace("-", "")
    ctx = _role_cache.get(sym)
    if ctx is None:
        return None
    age = time.time() - _role_cache_ts.get(sym, 0.0)
    if age > _ROLE_CACHE_STALE_SEC:
        return None
    return ctx


def fetch_role_context_dict_from_redis(symbol: str) -> dict[str, Any] | None:
    """
    Cross-process safe: read ctx_role_intel_json from Redis ai_context:{symbol}.
    Used by portfolio BUY snapshots and SCALP ranking (separate processes).
    Never raises.
    """
    import json as _json

    try:
        from backend.config.redis_config import get_shared_redis_sync
        from backend.services.ai_decision_contract import REDIS_KEY_AI_CONTEXT

        sym = symbol.upper().replace("/", "").replace("-", "")
        r = get_shared_redis_sync()
        raw = r.hget(REDIS_KEY_AI_CONTEXT.format(symbol=sym), "ctx_role_intel_json")
        if raw is None:
            return None
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8", errors="replace")
        if not raw or raw == "{}":
            return None
        data = _json.loads(raw)
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def fetch_role_ranking_delta_from_redis(symbol: str) -> float:
    """
    Read live ranking delta from Redis. Prefers top-level ctx_role_ranking_delta,
    falls back to live_context_adjustment inside ctx_role_intel_json.
    Never raises; returns 0.0 on miss.
    """
    try:
        from backend.config.redis_config import get_shared_redis_sync
        from backend.services.ai_decision_contract import REDIS_KEY_AI_CONTEXT

        sym = symbol.upper().replace("/", "").replace("-", "")
        r = get_shared_redis_sync()
        key = REDIS_KEY_AI_CONTEXT.format(symbol=sym)
        top = r.hget(key, "ctx_role_ranking_delta")
        if top is not None:
            if isinstance(top, bytes):
                top = top.decode("utf-8", errors="replace")
            try:
                v = float(top)
                if abs(v) > 1e-12:
                    return max(-0.06, min(0.06, v))
            except (TypeError, ValueError):
                pass
        intel = fetch_role_context_dict_from_redis(sym)
        if intel:
            try:
                v = float(intel.get("live_context_adjustment") or 0.0)
                return max(-0.06, min(0.06, v))
            except (TypeError, ValueError):
                pass
        return 0.0
    except Exception:
        return 0.0


def get_role_context_snapshot_json(symbol: str) -> str:
    """
    Entry-time snapshot for BUY attribution.
    Prefer Redis (cross-process), then in-process cache. Returns "{}" if unavailable.
    """
    import json as _json

    try:
        data = fetch_role_context_dict_from_redis(symbol)
        if data:
            return _json.dumps(data, separators=(",", ":"), default=str)
        ctx = get_cached_role_context(symbol)
        if ctx is not None:
            return _json.dumps(ctx.to_dict(), separators=(",", ":"), default=str)
    except Exception:
        pass
    return "{}"


def get_role_ranking_delta(symbol: str, learned_adjustment: float = 0.0) -> float:
    """
    Safe accessor for ranking code — Redis first, then in-process cache.
    Optionally applies a learned_adjustment on top. Never raises.
    """
    try:
        live = fetch_role_ranking_delta_from_redis(symbol)
        if abs(live) < 1e-12:
            ctx = get_cached_role_context(symbol)
            if ctx is not None:
                live = ctx.live_ranking_delta()
        total = live + float(learned_adjustment or 0.0)
        return round(max(-0.08, min(0.08, total)), 4)
    except Exception:
        return 0.0


__all__ = [
    "CONTINUATION_STATES",
    "MARKET_ROLES",
    "MTF_STATES",
    "RELATIVE_STATES",
    "ROLE_CODES",
    "MarketRoleContext",
    "_align_candles",
    "cache_role_context",
    "classify_integrated_market_intelligence",
    "compute_market_role_context",
    "fetch_role_context_dict_from_redis",
    "fetch_role_ranking_delta_from_redis",
    "get_cached_role_context",
    "get_role_context_snapshot_json",
    "get_role_ranking_delta",
]
