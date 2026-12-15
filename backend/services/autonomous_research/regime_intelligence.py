"""Pure-Math Causal Crypto Market Regime & Microstructure Intelligence.

Extracts and upgrades the statistical Quant Analyst / Market Scout concepts from
`ai-trading-strategy-agents` and `grok-bot-trader` with TWO mandatory corrections:
  1. Strict causality: research briefs use ONLY `bars[:train_end]` (never OOS/holdout),
     and live/paper runtime classification uses ONLY closed bars (`close_ts <= as_of_epoch`)
     and observed orderbook quotes (`observed_at <= as_of_epoch`).
  2. Full 10-dimension crypto regime taxonomy tailored for BTC/ETH/SOL/XRP across DAY_V2 & SCALP_V2:
       - Bullish and bearish trends
       - Sideways and choppy markets
       - Volatility expansion and contraction
       - Market-wide selloffs
       - Capitulation and recovery
       - BTC leadership and altcoin response
       - Liquidity deterioration
       - Correlation changes
       - Trend exhaustion
       - False breakouts

Provides deterministic, bounded forecast/continuation adjustments for active BUY, HOLD, and SELL
decisions without introducing any opinion-based hard runtime trade vetoes.
"""

from __future__ import annotations

import math
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

import numpy as np

from backend.services.autonomous_research.dsl import (
    causal_adx,
    causal_ema,
    causal_fv_gap,
    causal_linreg,
    causal_rolling_std,
    causal_rsi,
    causal_sma,
    causal_vwap,
)
from backend.services.verified_alpha_signals import _parse_ts_epoch, _symbol_variants


def hurst_exponent(log_prices: np.ndarray, max_lag: int = 32) -> float:
    x = np.asarray(log_prices, dtype=np.float64)
    x = x[np.isfinite(x)]
    upper = min(max_lag, len(x) // 4)
    if upper < 6:
        return 0.5
    lags = np.arange(2, upper)
    tau = np.array([np.std(x[lag:] - x[:-lag]) for lag in lags], dtype=np.float64)
    ok = tau > 1e-12
    if int(ok.sum()) < 4:
        return 0.5
    slope = float(np.polyfit(np.log(lags[ok]), np.log(tau[ok]), 1)[0])
    return float(np.clip(slope, 0.05, 0.95))


def variance_ratio(returns: np.ndarray, q: int = 5) -> float:
    r = np.asarray(returns, dtype=np.float64)
    r = r[np.isfinite(r)]
    if len(r) < q * 8:
        return 1.0
    v1 = float(np.var(r, ddof=1))
    if v1 <= 1e-15:
        return 1.0
    rq = np.convolve(r, np.ones(q, dtype=np.float64), mode="valid")
    vq = float(np.var(rq, ddof=1))
    return float(np.clip(vq / (q * v1), 0.1, 4.0))


def ou_half_life_bars(log_prices: np.ndarray) -> float:
    x = np.asarray(log_prices, dtype=np.float64)
    x = x[np.isfinite(x)]
    if len(x) < 25:
        return 60.0
    y = np.diff(x)
    xl = x[:-1] - float(np.mean(x[:-1]))
    denom = float(np.dot(xl, xl))
    if denom <= 1e-15:
        return 60.0
    beta = float(np.dot(xl, y) / denom)
    if beta >= -1e-6:
        return 200.0
    return float(np.clip(-math.log(2.0) / beta, 1.0, 200.0))


@dataclass(frozen=True)
class RegimeSnapshot:
    symbol: str
    as_of_epoch: float
    trend_regime: str  # bullish_trend | bearish_trend | sideways_chop
    volatility_regime: str  # vol_expansion | vol_compression | vol_normal
    macro_stress_regime: str  # market_wide_selloff | capitulation_flush | post_capitulation_recovery | normal
    leadership_regime: str  # btc_leader_impulse | alt_catchup_lag | alt_outperformance | decoupled
    liquidity_regime: str  # healthy_liquidity | liquidity_deterioration | wide_spread_stressed
    correlation_regime: str  # tight_beta_lock | normal_dispersion | correlation_breakdown
    structural_quality: str  # clean_impulse | trend_exhaustion | false_breakout | mean_reverting_range
    hurst: float
    variance_ratio_5: float
    half_life_bars: float
    fv_gap_z: float
    rsi_14: float
    adx_14: float
    vol_ratio: float
    btc_corr_24: float
    btc_lag_15m: float
    breadth_up: float
    spread_bps: float
    depth_top5_usd: float

    @property
    def primary_label(self) -> str:
        if self.macro_stress_regime in {"capitulation_flush", "post_capitulation_recovery", "market_wide_selloff"}:
            return self.macro_stress_regime
        if self.structural_quality in {"false_breakout", "trend_exhaustion"}:
            return self.structural_quality
        if self.liquidity_regime == "liquidity_deterioration":
            return "liquidity_deterioration"
        return f"{self.trend_regime}:{self.volatility_regime}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "symbol": self.symbol,
            "as_of_epoch": self.as_of_epoch,
            "primary_label": self.primary_label,
            "trend_regime": self.trend_regime,
            "volatility_regime": self.volatility_regime,
            "macro_stress_regime": self.macro_stress_regime,
            "leadership_regime": self.leadership_regime,
            "liquidity_regime": self.liquidity_regime,
            "correlation_regime": self.correlation_regime,
            "structural_quality": self.structural_quality,
            "hurst": round(self.hurst, 4),
            "variance_ratio_5": round(self.variance_ratio_5, 4),
            "half_life_bars": round(self.half_life_bars, 2),
            "fv_gap_z": round(self.fv_gap_z, 3),
            "rsi_14": round(self.rsi_14, 2),
            "adx_14": round(self.adx_14, 2),
            "vol_ratio": round(self.vol_ratio, 3),
            "btc_corr_24": round(self.btc_corr_24, 3),
            "btc_lag_15m": round(self.btc_lag_15m, 5),
            "breadth_up": round(self.breadth_up, 3),
            "spread_bps": round(self.spread_bps, 2),
            "depth_top5_usd": round(self.depth_top5_usd, 2),
        }


def analyze_research_brief_causal(
    *,
    symbol: str,
    interval: str,
    ts_sec: np.ndarray,
    open_: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    volume: np.ndarray,
    btc_close: np.ndarray | None = None,
) -> dict[str, Any]:
    """Build a strictly training-slice-only statistical brief for strategy discovery.

    MUST ONLY be called on the training partition (`bars[:train_end]`), never full history!
    """
    n = len(close)
    if n < 60:
        return {"symbol": symbol, "interval": interval, "bars": n, "sufficient": False}
    logp = np.log(np.maximum(close, 1e-12))
    rets = np.zeros(n, dtype=np.float64)
    rets[1:] = close[1:] / np.maximum(close[:-1], 1e-12) - 1.0

    h_exp = hurst_exponent(logp[-min(n, 600) :])
    vr5 = variance_ratio(rets[-min(n, 600) :], 5)
    hl = ou_half_life_bars(logp[-min(n, 300) :])
    fv_reg = causal_linreg(close, min(80, n // 2), False)
    fv_vwap = causal_vwap(high, low, close, volume, min(40, n // 2))
    gap_z = causal_fv_gap(close, min(60, n // 2))
    rsi14 = causal_rsi(close, 14)
    adx14 = causal_adx(high, low, close, 14)
    sd_short = causal_rolling_std(rets, 16)
    sd_long = causal_rolling_std(rets, min(80, n // 2))

    # Event study on training slice ONLY (shock down-bars & BTC lead-lag impulses)
    z_ret = (rets - causal_sma(rets, 20)) / np.maximum(causal_rolling_std(rets, 20), 1e-12)
    shock_idx = np.flatnonzero(z_ret < -1.8)
    shock_idx = shock_idx[shock_idx + 5 < n]
    shock_bps = 0.0
    shock_t = 0.0
    if len(shock_idx) >= 8:
        fwd = close[shock_idx + 4] / np.maximum(open_[shock_idx + 1], 1e-12) - 1.0
        sd_f = float(np.std(fwd, ddof=1))
        shock_bps = float(np.mean(fwd) * 1e4)
        shock_t = float(np.mean(fwd) / (sd_f / math.sqrt(len(fwd)))) if sd_f > 1e-12 else 0.0

    # Lead-lag event study on training slice ONLY
    lag_bps = 0.0
    lag_t = 0.0
    if btc_close is not None and len(btc_close) == n and symbol != "BTCUSDT":
        btc_r3 = np.zeros(n, dtype=np.float64)
        alt_r3 = np.zeros(n, dtype=np.float64)
        btc_r3[3:] = btc_close[3:] / np.maximum(btc_close[:-3], 1e-12) - 1.0
        alt_r3[3:] = close[3:] / np.maximum(close[:-3], 1e-12) - 1.0
        ll_idx = np.flatnonzero((btc_r3 > 0.004) & ((btc_r3 - alt_r3) > 0.002))
        ll_idx = ll_idx[ll_idx + 5 < n]
        if len(ll_idx) >= 6:
            fwd_ll = close[ll_idx + 4] / np.maximum(open_[ll_idx + 1], 1e-12) - 1.0
            sd_ll = float(np.std(fwd_ll, ddof=1))
            lag_bps = float(np.mean(fwd_ll) * 1e4)
            lag_t = float(np.mean(fwd_ll) / (sd_ll / math.sqrt(len(fwd_ll)))) if sd_ll > 1e-12 else 0.0

    # Intraday UTC hour seasonality on training slice ONLY
    hrs = (np.floor(ts_sec / 3600.0).astype(np.int64)) % 24
    best_hour = 0
    best_hour_t = 0.0
    best_hour_bps = 0.0
    for hr in range(24):
        m = (hrs == hr) & np.isfinite(rets)
        m[0] = False
        if int(m.sum()) >= 15:
            rh = rets[m]
            sd_h = float(np.std(rh, ddof=1))
            if sd_h > 1e-12:
                th = float(np.mean(rh) / (sd_h / math.sqrt(len(rh))))
                if th > best_hour_t:
                    best_hour_t = th
                    best_hour = hr
                    best_hour_bps = float(np.mean(rh) * 1e4)

    vol_ratio = float(sd_short[-1] / sd_long[-1]) if (np.isfinite(sd_short[-1]) and np.isfinite(sd_long[-1]) and sd_long[-1] > 1e-12) else 1.0
    return {
        "symbol": symbol,
        "interval": interval,
        "bars": n,
        "sufficient": True,
        "hurst": round(h_exp, 4),
        "variance_ratio_5": round(vr5, 4),
        "half_life_bars": round(hl, 1),
        "fv_gap_z": round(float(gap_z[-1]) if np.isfinite(gap_z[-1]) else 0.0, 3),
        "fv_regression": float(fv_reg[-1]) if np.isfinite(fv_reg[-1]) else float(close[-1]),
        "fv_vwap": float(fv_vwap[-1]) if np.isfinite(fv_vwap[-1]) else float(close[-1]),
        "rsi_14": round(float(rsi14[-1]) if np.isfinite(rsi14[-1]) else 50.0, 2),
        "adx_14": round(float(adx14[-1]) if np.isfinite(adx14[-1]) else 20.0, 2),
        "vol_ratio": round(vol_ratio, 3),
        "shock_down_fwd_bps": round(shock_bps, 2),
        "shock_down_t_stat": round(shock_t, 2),
        "btc_lead_lag_fwd_bps": round(lag_bps, 2),
        "btc_lead_lag_t_stat": round(lag_t, 2),
        "best_utc_hour": int(best_hour),
        "best_utc_hour_bps": round(best_hour_bps, 2),
        "best_utc_hour_t_stat": round(best_hour_t, 2),
    }


def _fetch_closed_bars_ro(conn: sqlite3.Connection, symbol: str, interval: str, bar_sec: int, as_of_epoch: float, limit: int) -> list[tuple[float, float, float, float, float, float]]:
    variants = _symbol_variants(symbol)
    ph = ",".join("?" for _ in variants)
    probe = conn.execute(
        f"SELECT ts FROM feature_ohlcv WHERE symbol IN ({ph}) AND interval=? ORDER BY ts DESC LIMIT 1",
        (*variants, interval),
    ).fetchone()
    if probe is None:
        return []
    sample = probe[0]
    if isinstance(sample, (int, float)):
        bound: Any = float(as_of_epoch) * 1000.0 if float(sample) > 1e12 else float(as_of_epoch)
    elif "T" in str(sample)[:13]:
        bound = datetime.fromtimestamp(float(as_of_epoch), tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.999999Z")
    else:
        bound = datetime.fromtimestamp(float(as_of_epoch), tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S.999999")
    rows = conn.execute(
        f"SELECT ts, open, high, low, close, volume FROM feature_ohlcv WHERE symbol IN ({ph}) AND interval=? AND ts<=? ORDER BY ts DESC LIMIT ?",
        (*variants, interval, bound, int(limit) + 6),
    ).fetchall()
    by_ts: dict[int, tuple[float, float, float, float, float, float]] = {}
    for raw_ts, op, hi, lo, cl, vol in rows:
        t_open = _parse_ts_epoch(raw_ts)
        if t_open <= 0.0 or (t_open + bar_sec) > float(as_of_epoch) + 1e-6:
            continue
        try:
            of, hf, lf, cf, vf = float(op), float(hi), float(lo), float(cl), float(vol or 0.0)
        except (TypeError, ValueError):
            continue
        if math.isfinite(cf) and cf > 0.0 and math.isfinite(vf) and vf >= 0.0:
            by_ts[round(t_open)] = (t_open, of, hf, lf, cf, vf)
    return [by_ts[k] for k in sorted(by_ts)][-limit:]


def _fetch_book_liquidity_ro(conn: sqlite3.Connection, symbol: str, as_of_epoch: float) -> tuple[float, float]:
    """Return `(spread_bps, depth_top5_usd)` causally from `decision_book_tape` if available."""
    try:
        has_tbl = conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='decision_book_tape'").fetchone()
        if not has_tbl:
            return 4.0, 2500.0
        cols = {str(r[1]) for r in conn.execute("PRAGMA table_info(decision_book_tape)")}
        if not {"symbol", "spread_pct", "best_bid", "bid_qty_top5"} <= cols:
            return 4.0, 2500.0
        iso_bound = datetime.fromtimestamp(float(as_of_epoch), tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.999999Z")
        norm = str(symbol or "").strip().upper().replace("-", "").replace("/", "")
        row = conn.execute(
            "SELECT spread_pct, best_bid, bid_qty_top5, ask_qty_top5 FROM decision_book_tape WHERE symbol=? AND ts_utc<=? ORDER BY id DESC LIMIT 1",
            (norm, iso_bound),
        ).fetchone()
        if row is None:
            return 4.0, 2500.0
        sp_bps = max(0.2, float(row[0] or 0.0) * 1e4) if float(row[0] or 0.0) < 0.05 else max(0.2, float(row[0] or 0.0) * 100.0)
        mid = float(row[1] or 0.0)
        depth_qty = float(row[2] or 0.0) + float(row[3] or 0.0)
        depth_usd = mid * depth_qty * 0.5 if mid > 0 and depth_qty > 0 else 2500.0
        return sp_bps, depth_usd
    except sqlite3.Error:
        return 4.0, 2500.0


def classify_causal_regime(market_db_path: str, symbol: str, as_of_epoch: float) -> RegimeSnapshot | None:
    """Classify all 10 required crypto market regime dimensions strictly causally at `as_of_epoch`."""
    norm = str(symbol or "").strip().upper().replace("-", "").replace("/", "")
    if not norm.endswith("USDT"):
        norm = f"{norm}USDT"
    try:
        conn = sqlite3.connect(f"file:{market_db_path}?mode=ro", uri=True, timeout=5.0)
    except sqlite3.Error:
        return None
    try:
        has_ohlcv = conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='feature_ohlcv'").fetchone()
        if not has_ohlcv:
            return None
        bars_15m = _fetch_closed_bars_ro(conn, norm, "15m", 900, as_of_epoch, 96)
        if len(bars_15m) < 28:
            # Fallback to aggregating closed 1m bars if 15m rows are sparse in synthetic/unit DBs
            bars_1m = _fetch_closed_bars_ro(conn, norm, "1m", 60, as_of_epoch, 180)
            if len(bars_1m) < 40:
                return None
            bars = bars_1m
        else:
            bars = bars_15m

        btc_bars = bars if norm == "BTCUSDT" else _fetch_closed_bars_ro(conn, "BTCUSDT", "15m" if len(bars_15m) >= 28 else "1m", 900 if len(bars_15m) >= 28 else 60, as_of_epoch, len(bars))
        univ_up = 0
        univ_cnt = 0
        univ_dd: list[float] = []
        for usym in ("BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT"):
            ub = _fetch_closed_bars_ro(conn, usym, "15m" if len(bars_15m) >= 28 else "1m", 900 if len(bars_15m) >= 28 else 60, as_of_epoch, 20)
            if len(ub) >= 5:
                univ_cnt += 1
                if ub[-1][4] > ub[-5][4]:
                    univ_up += 1
                pk = max(x[2] for x in ub)
                univ_dd.append((ub[-1][4] / pk - 1.0) if pk > 0 else 0.0)
        spread_bps, depth_usd = _fetch_book_liquidity_ro(conn, norm, as_of_epoch)
    finally:
        conn.close()

    op = np.array([b[1] for b in bars], dtype=np.float64)
    hi = np.array([b[2] for b in bars], dtype=np.float64)
    lo = np.array([b[3] for b in bars], dtype=np.float64)
    cl = np.array([b[4] for b in bars], dtype=np.float64)
    vol = np.array([b[5] for b in bars], dtype=np.float64)
    n = len(cl)
    logp = np.log(np.maximum(cl, 1e-12))
    rets = np.zeros(n, dtype=np.float64)
    rets[1:] = cl[1:] / np.maximum(cl[:-1], 1e-12) - 1.0

    h_exp = hurst_exponent(logp)
    vr5 = variance_ratio(rets, 5)
    hl = ou_half_life_bars(logp)
    ema20 = causal_ema(cl, min(20, n // 2))
    ema50 = causal_ema(cl, min(50, max(10, n - 2)))
    rsi14 = causal_rsi(cl, min(14, max(5, n // 3)))
    adx14 = causal_adx(hi, lo, cl, min(14, max(5, n // 4)))
    fv_z = causal_fv_gap(cl, min(40, max(12, n // 2)))
    sd_fast = causal_rolling_std(rets, min(10, max(4, n // 4)))
    sd_slow = causal_rolling_std(rets, min(40, max(12, n - 2)))

    adx_now = float(adx14[-1]) if np.isfinite(adx14[-1]) else 18.0
    rsi_now = float(rsi14[-1]) if np.isfinite(rsi14[-1]) else 50.0
    fv_now = float(fv_z[-1]) if np.isfinite(fv_z[-1]) else 0.0
    vol_ratio = float(sd_fast[-1] / sd_slow[-1]) if (np.isfinite(sd_fast[-1]) and np.isfinite(sd_slow[-1]) and sd_slow[-1] > 1e-12) else 1.0

    # 1. Bullish / bearish / sideways-choppy trend
    e20 = float(ema20[-1]) if np.isfinite(ema20[-1]) else float(cl[-1])
    e50 = float(ema50[-1]) if np.isfinite(ema50[-1]) else float(cl[-1])
    if cl[-1] > e20 > e50 and (adx_now >= 20.0 or h_exp >= 0.54):
        trend_regime = "bullish_trend"
    elif cl[-1] < e20 < e50 and (adx_now >= 20.0 or h_exp >= 0.54):
        trend_regime = "bearish_trend"
    else:
        trend_regime = "sideways_chop"

    # 2. Volatility expansion vs compression
    if vol_ratio >= 1.32:
        vol_regime = "vol_expansion"
    elif vol_ratio <= 0.74:
        vol_regime = "vol_compression"
    else:
        vol_regime = "vol_normal"

    # 3. Market-wide selloffs, capitulation & recovery
    breadth_up = float(univ_up / univ_cnt) if univ_cnt > 0 else 0.5
    mean_dd = float(np.mean(univ_dd)) if univ_dd else 0.0
    ret_recent = (cl[-1] / cl[-min(n, 5)] - 1.0) if cl[-min(n, 5)] > 0 else 0.0
    vol_avg = float(np.mean(vol[:-1])) if n > 2 else 0.0
    vol_spike = (vol[-1] / vol_avg) if vol_avg > 1e-12 else 1.0
    if ret_recent <= -0.028 and vol_spike >= 1.5:
        macro_stress = "capitulation_flush"
    elif mean_dd <= -0.025 and cl[-1] > cl[-2] and cl[-2] > cl[-3] and rsi_now < 52.0:
        macro_stress = "post_capitulation_recovery"
    elif breadth_up <= 0.25 and mean_dd <= -0.020:
        macro_stress = "market_wide_selloff"
    else:
        macro_stress = "normal"

    # 4. BTC leadership & altcoin response + correlation changes
    btc_corr = 1.0
    btc_lag = 0.0
    if len(btc_bars) >= 25 and norm != "BTCUSDT":
        m_len = min(len(btc_bars), n)
        bc = np.array([b[4] for b in btc_bars[-m_len:]], dtype=np.float64)
        ac = cl[-m_len:]
        br = bc[1:] / np.maximum(bc[:-1], 1e-12) - 1.0
        ar = ac[1:] / np.maximum(ac[:-1], 1e-12) - 1.0
        if len(br) >= 12 and float(np.std(br)) > 1e-12 and float(np.std(ar)) > 1e-12:
            btc_corr = float(np.corrcoef(br[-min(24, len(br)) :], ar[-min(24, len(ar)) :])[0, 1])
        btc_r = (bc[-1] / bc[-min(4, m_len)] - 1.0) if bc[-min(4, m_len)] > 0 else 0.0
        alt_r = (ac[-1] / ac[-min(4, m_len)] - 1.0) if ac[-min(4, m_len)] > 0 else 0.0
        btc_lag = float(btc_r - alt_r)
        if btc_r >= 0.0045 and btc_lag >= 0.0025:
            leadership = "alt_catchup_lag"
        elif alt_r - btc_r >= 0.0035:
            leadership = "alt_outperformance"
        elif abs(btc_corr) < 0.35:
            leadership = "decoupled"
        else:
            leadership = "btc_leader_impulse" if btc_r >= 0.004 else "normal_follow"
    else:
        btc_r = ret_recent
        leadership = "btc_leader_impulse" if btc_r >= 0.0045 else "normal_follow"

    if btc_corr >= 0.78:
        corr_regime = "tight_beta_lock"
    elif btc_corr <= 0.35:
        corr_regime = "correlation_breakdown"
    else:
        corr_regime = "normal_dispersion"

    # 5. Liquidity deterioration
    if spread_bps >= 10.0 or depth_usd < 350.0:
        liq_regime = "wide_spread_stressed" if spread_bps >= 11.5 else "liquidity_deterioration"
    else:
        liq_regime = "healthy_liquidity"

    # 6. Trend exhaustion & false breakouts
    prior_hi = float(np.max(hi[-min(n, 16) : -1])) if n >= 4 else float(hi[-1])
    span_last = max(float(hi[-1] - lo[-1]), float(cl[-1]) * 1e-5)
    upper_wick = (float(hi[-1]) - max(float(op[-1]), float(cl[-1]))) / span_last
    if float(hi[-1]) > prior_hi and float(cl[-1]) < prior_hi and float(cl[-1]) < float(op[-1]) and upper_wick >= 0.40:
        struct_quality = "false_breakout"
    elif fv_now >= 2.2 and rsi_now >= 72.0 and upper_wick >= 0.35:
        struct_quality = "trend_exhaustion"
    elif h_exp < 0.46 or vr5 < 0.88:
        struct_quality = "mean_reverting_range"
    else:
        struct_quality = "clean_impulse"

    return RegimeSnapshot(
        symbol=norm,
        as_of_epoch=float(as_of_epoch),
        trend_regime=trend_regime,
        volatility_regime=vol_regime,
        macro_stress_regime=macro_stress,
        leadership_regime=leadership,
        liquidity_regime=liq_regime,
        correlation_regime=corr_regime,
        structural_quality=struct_quality,
        hurst=h_exp,
        variance_ratio_5=vr5,
        half_life_bars=hl,
        fv_gap_z=fv_now,
        rsi_14=rsi_now,
        adx_14=adx_now,
        vol_ratio=vol_ratio,
        btc_corr_24=btc_corr,
        btc_lag_15m=btc_lag,
        breadth_up=breadth_up,
        spread_bps=spread_bps,
        depth_top5_usd=depth_usd,
    )


def compute_regime_entry_adjustment(snap: RegimeSnapshot | None, *, setup: str, engine_id: str) -> float:
    """Bounded expected-net adjustment (in return units, capped to `[-4.5, +4.5]` bps) for `_paper_priority`.

    Uses regime intelligence to adaptively rank setup-regime fit without imposing any hard trade gate.
    """
    if snap is None:
        return 0.0
    st = str(setup or "").upper()
    adj = 0.0

    # Liquidity deterioration & false breakout / exhaustion drag across all long entries
    if snap.liquidity_regime == "wide_spread_stressed":
        adj -= 0.00025
    elif snap.liquidity_regime == "liquidity_deterioration":
        adj -= 0.00015

    if snap.structural_quality == "false_breakout" and ("BREAKOUT" in st or "TREND" in st or "IMPULSE" in st):
        adj -= 0.00028
    elif snap.structural_quality == "trend_exhaustion" and ("BREAKOUT" in st or "CONTINUATION" in st):
        adj -= 0.00022

    # Strategy-specific regime alignment
    if "LEAD_LAG" in st:
        if snap.leadership_regime == "alt_catchup_lag" and snap.correlation_regime != "correlation_breakdown":
            adj += 0.00024
        elif snap.correlation_regime == "correlation_breakdown":
            adj -= 0.00020
    elif "CAPITULATION" in st or "REVERSION" in st or "BOUNCE" in st or "MR" in st or "FAIR_VALUE" in st:
        if snap.macro_stress_regime in {"capitulation_flush", "post_capitulation_recovery"} or snap.structural_quality == "mean_reverting_range":
            adj += 0.00025
        elif snap.macro_stress_regime == "market_wide_selloff" and snap.volatility_regime == "vol_expansion" and "CAPITULATION" not in st:
            adj -= 0.00020
    elif "TREND" in st or "BREAKOUT" in st or "MOMENTUM" in st or "VOL_BREAKOUT" in st:
        if snap.trend_regime == "bullish_trend" and snap.hurst >= 0.52:
            adj += 0.00022
        elif snap.trend_regime == "sideways_chop" and snap.hurst < 0.46:
            adj -= 0.00022

    if str(engine_id or "").upper() == "SCALP_V2" and snap.volatility_regime == "vol_compression" and "CAPITULATION" in st:
        adj -= 0.00010

    return float(max(-0.00045, min(0.00045, adj)))


def compute_regime_continuation_adjustment(snap: RegimeSnapshot | None, *, unrealized_net: float, age_sec: float) -> float:
    """Bounded continuation-advantage adjustment (`[-3.5, +3.0]` bps) for active HOLD vs SELL management."""
    if snap is None or age_sec < 30.0:
        return 0.0
    adj = 0.0
    # Protect realized gains faster when false breakout, trend exhaustion, or market-wide selloff develops
    if unrealized_net > 0.0004:
        if snap.structural_quality in {"false_breakout", "trend_exhaustion"}:
            adj -= 0.00025
        if snap.macro_stress_regime == "market_wide_selloff":
            adj -= 0.00020
        if snap.liquidity_regime == "wide_spread_stressed":
            adj -= 0.00015
    # Support holding runners in clean bullish impulses or post-capitulation recoveries
    if snap.trend_regime == "bullish_trend" and snap.structural_quality == "clean_impulse" and snap.liquidity_regime == "healthy_liquidity":
        adj += 0.00020
    elif snap.macro_stress_regime == "post_capitulation_recovery" and unrealized_net > -0.002:
        adj += 0.00015
    return float(max(-0.00035, min(0.00030, adj)))
