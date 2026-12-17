"""Purged Chronological Validation, Realistic Crypto Cost Modeling & Economic Scorecarding.

Explicitly corrects all methodological defects found in `ai-trading-strategy-agents` and `grok-bot-trader`:
  1. Strict 3-way chronological separation: Train (55%) -> Purge+Embargo -> Validation (25%) -> Purge+Embargo -> Holdout (20%).
  2. Zero evolutionary contamination of Holdout: generation, mutation, recombination, and parameter stability
     perturbation operate exclusively on Train + Validation (`development`), NEVER on Holdout.
  3. Genuine sequential expanding Purged Walk-Forward validation (calibrating on fold-train, purged & embargoed
     before scoring fold-OOS) rather than `np.array_split` on a static full-sample return stream.
  4. Cumulative effective trial clustering & Deflated Sharpe Ratio (Bailey & Lopez de Prado, 2014, 2019) across
     all historical trials, plus Lo (2002) research-to-holdout Sharpe drift z-score.
  5. Realistic Binance.US spot cost model (fees + symbol half-spread + slippage + execution latency drift +
     depth-based market impact + thin-book fill probability) stressed at 1.0x, 1.5x, and 2.0x costs.
"""

from __future__ import annotations

import math
import sqlite3
from dataclasses import dataclass, field
from statistics import NormalDist
from typing import Any

import numpy as np

from backend.config.trading_economics import TAKER_FEE
from backend.services.autonomous_research.dsl import (
    CausalEvaluator,
    StrategyCandidateSpec,
    causal_ema,
    causal_rolling_std,
    causal_rsi,
    max_expr_lookback,
)
from backend.services.verified_alpha_signals import _parse_ts_epoch, _symbol_variants

_NORM = NormalDist()
_EULER_GAMMA = 0.5772156649015329

# Baseline conservative per-symbol execution microstructure profiles (calibrated from Ocean decision_book_tape)
_DEFAULT_SYMBOL_MICRO: dict[str, dict[str, float]] = {
    "BTCUSDT": {"half_spread_bps": 1.4, "slippage_bps": 1.0, "latency_bps": 0.6, "depth_usd": 12000.0},
    "ETHUSDT": {"half_spread_bps": 1.8, "slippage_bps": 1.2, "latency_bps": 0.8, "depth_usd": 8500.0},
    "SOLUSDT": {"half_spread_bps": 2.4, "slippage_bps": 1.5, "latency_bps": 1.0, "depth_usd": 4500.0},
    "XRPUSDT": {"half_spread_bps": 2.2, "slippage_bps": 1.4, "latency_bps": 0.9, "depth_usd": 5200.0},
}


@dataclass(frozen=True)
class CostAssumptions:
    symbol: str
    fee_bps_per_side: float = float(TAKER_FEE) * 1e4  # 2.0 bps Binance.US spot baseline
    half_spread_bps: float = 2.0
    slippage_bps: float = 1.3
    latency_bps: float = 0.8
    order_notional_usd: float = 62.5
    avg_depth_top5_usd: float = 5000.0
    cost_multiplier: float = 1.0

    @property
    def market_impact_bps_per_side(self) -> float:
        depth = max(250.0, float(self.avg_depth_top5_usd))
        ratio = float(self.order_notional_usd) / depth
        return min(15.0, 18.0 * ratio)

    @property
    def one_way_cost_fraction(self) -> float:
        base_bps = float(self.fee_bps_per_side) + float(self.half_spread_bps) + float(self.slippage_bps) + float(self.latency_bps) + self.market_impact_bps_per_side
        return (base_bps * float(self.cost_multiplier)) / 1e4

    @property
    def round_trip_cost_bps(self) -> float:
        return self.one_way_cost_fraction * 2.0 * 1e4

    @property
    def fill_probability(self) -> float:
        depth_ratio = float(self.avg_depth_top5_usd) / max(1.0, 4.0 * float(self.order_notional_usd))
        spread_pen = max(0.0, (float(self.half_spread_bps) * 2.0 * float(self.cost_multiplier) - 8.0) * 0.03)
        raw = min(0.995, max(0.35, 1.0 - math.exp(-1.4 * depth_ratio) - spread_pen))
        return round(float(raw), 4)

    def scaled(self, mult: float) -> CostAssumptions:
        return CostAssumptions(
            symbol=self.symbol,
            fee_bps_per_side=self.fee_bps_per_side,
            half_spread_bps=self.half_spread_bps,
            slippage_bps=self.slippage_bps,
            latency_bps=self.latency_bps,
            order_notional_usd=self.order_notional_usd,
            avg_depth_top5_usd=self.avg_depth_top5_usd,
            cost_multiplier=float(mult),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "symbol": self.symbol,
            "fee_bps_per_side": round(self.fee_bps_per_side, 3),
            "half_spread_bps": round(self.half_spread_bps, 3),
            "slippage_bps": round(self.slippage_bps, 3),
            "latency_bps": round(self.latency_bps, 3),
            "market_impact_bps_per_side": round(self.market_impact_bps_per_side, 3),
            "round_trip_cost_bps": round(self.round_trip_cost_bps, 3),
            "avg_depth_top5_usd": round(self.avg_depth_top5_usd, 2),
            "fill_probability": self.fill_probability,
            "cost_multiplier": round(self.cost_multiplier, 2),
        }


@dataclass(frozen=True)
class MarketBars:
    symbol: str
    interval: str
    source: str  # "mystic_sqlite" | "synthetic_test"
    ts_sec: np.ndarray
    open: np.ndarray
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray
    volume: np.ndarray
    btc_close: np.ndarray
    universe_closes: dict[str, np.ndarray] = field(default_factory=dict)
    flow_imbalance: np.ndarray | None = None

    @property
    def n(self) -> int:
        return len(self.close)

    @property
    def periods_per_year(self) -> float:
        iv = str(self.interval or "15m").strip().lower()
        if iv.endswith("m"):
            mins = max(1.0, float(iv[:-1] or 1.0))
            return 365.0 * 1440.0 / mins
        if iv.endswith("h"):
            hrs = max(1.0, float(iv[:-1] or 1.0))
            return 365.0 * 24.0 / hrs
        if iv.endswith("d"):
            days = max(1.0, float(iv[:-1] or 1.0))
            return 365.0 / days
        return 365.0 * 96.0


@dataclass(frozen=True)
class PurgedSplit:
    n_bars: int
    warmup_bars: int
    train_start: int
    train_end: int
    val_start: int
    val_end: int
    holdout_start: int
    holdout_end: int
    purge_bars: int
    embargo_bars: int


def purged_chronological_split(
    n_bars: int,
    *,
    warmup_bars: int,
    max_hold_bars: int,
    train_frac: float = 0.55,
    val_frac: float = 0.25,
) -> PurgedSplit:
    """Construct strict chronological Train -> Purge+Embargo -> Val -> Purge+Embargo -> Holdout indices."""
    purge = max(2, int(max_hold_bars) + 2)
    embargo = max(4, round(0.01 * n_bars))
    gap = purge + embargo
    usable_start = min(max(2, int(warmup_bars)), max(2, n_bars // 4))
    usable = n_bars - usable_start
    if usable < max(60, gap * 3 + 30):
        raise ValueError(f"Insufficient bars ({n_bars}) for purged 3-way split (warmup={usable_start}, gap={gap})")
    t_end = usable_start + int(usable * train_frac)
    v_start = t_end + gap
    v_end = v_start + int(usable * val_frac)
    h_start = v_end + gap
    h_end = n_bars
    if not (usable_start < t_end < v_start < v_end < h_start < h_end - 8):
        raise ValueError(f"Invalid purged split boundaries for n={n_bars}: {(usable_start, t_end, v_start, v_end, h_start, h_end)}")
    return PurgedSplit(
        n_bars=n_bars,
        warmup_bars=usable_start,
        train_start=usable_start,
        train_end=t_end,
        val_start=v_start,
        val_end=v_end,
        holdout_start=h_start,
        holdout_end=h_end,
        purge_bars=purge,
        embargo_bars=embargo,
    )


def calibrate_symbol_costs_from_db(market_db_path: str, symbol: str, *, as_of_epoch: float | None = None, notional_usd: float = 62.5) -> CostAssumptions:
    """Calibrate realistic execution costs from observed `decision_book_tape` quotes (`<= as_of_epoch`)."""
    norm = str(symbol or "").strip().upper().replace("-", "").replace("/", "")
    if not norm.endswith("USDT"):
        norm = f"{norm}USDT"
    defaults = _DEFAULT_SYMBOL_MICRO.get(norm, _DEFAULT_SYMBOL_MICRO["SOLUSDT"])
    half_spread = defaults["half_spread_bps"]
    depth_usd = defaults["depth_usd"]
    try:
        conn = sqlite3.connect(f"file:{market_db_path}?mode=ro", uri=True, timeout=5.0)
        try:
            has_tbl = conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='decision_book_tape'").fetchone()
            if has_tbl:
                sql = "SELECT spread_pct, best_bid, bid_qty_top5, ask_qty_top5 FROM decision_book_tape WHERE symbol=? AND best_bid > 0 AND spread_pct > 0"
                params: list[Any] = [norm]
                if as_of_epoch is not None:
                    from datetime import datetime, timezone

                    iso_bound = datetime.fromtimestamp(float(as_of_epoch), tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.999999Z")
                    sql += " AND ts_utc <= ?"
                    params.append(iso_bound)
                sql += " ORDER BY id DESC LIMIT 600"
                rows = conn.execute(sql, params).fetchall()
                if len(rows) >= 20:
                    sp_vals = []
                    dp_vals = []
                    for sp, bid, bq, aq in rows:
                        sp_f = float(sp or 0.0)
                        sp_bps = sp_f * 1e4 if sp_f < 0.05 else sp_f * 100.0
                        if 0.1 <= sp_bps <= 50.0:
                            sp_vals.append(sp_bps * 0.5)
                        d_usd = float(bid or 0.0) * (float(bq or 0.0) + float(aq or 0.0)) * 0.5
                        if d_usd > 50.0:
                            dp_vals.append(d_usd)
                    if sp_vals:
                        half_spread = float(np.median(sp_vals))
                    if dp_vals:
                        depth_usd = float(np.percentile(dp_vals, 35))  # conservative 35th percentile depth
        finally:
            conn.close()
    except sqlite3.Error:
        pass
    return CostAssumptions(
        symbol=norm,
        fee_bps_per_side=float(TAKER_FEE) * 1e4,
        half_spread_bps=max(0.5, half_spread),
        slippage_bps=defaults["slippage_bps"],
        latency_bps=defaults["latency_bps"],
        order_notional_usd=float(notional_usd),
        avg_depth_top5_usd=max(250.0, depth_usd),
        cost_multiplier=1.0,
    )


def load_aligned_market_bars(
    market_db_path: str,
    *,
    interval: str = "15m",
    max_bars: int = 8000,
    as_of_epoch: float | None = None,
) -> dict[str, MarketBars]:
    """Load timestamp-synchronized closed OHLCV bars for BTCUSDT, ETHUSDT, SOLUSDT, XRPUSDT."""
    bar_sec = 900 if interval == "15m" else 300 if interval == "5m" else 60 if interval == "1m" else 3600
    raw_by_sym: dict[str, dict[int, tuple[float, float, float, float, float]]] = {}
    conn = sqlite3.connect(f"file:{market_db_path}?mode=ro", uri=True, timeout=10.0)
    try:
        for sym in ("BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT"):
            variants = _symbol_variants(sym)
            ph = ",".join("?" for _ in variants)
            rows = conn.execute(
                f"SELECT ts, open, high, low, close, volume FROM feature_ohlcv WHERE symbol IN ({ph}) AND interval=? ORDER BY ts DESC LIMIT ?",
                (*variants, interval, int(max_bars) + 20),
            ).fetchall()
            smap: dict[int, tuple[float, float, float, float, float]] = {}
            for raw_ts, op, hi, lo, cl, vol in rows:
                t_open = _parse_ts_epoch(raw_ts)
                if t_open <= 0.0:
                    continue
                if as_of_epoch is not None and (t_open + bar_sec) > float(as_of_epoch) + 1e-6:
                    continue
                try:
                    of, hf, lf, cf, vf = float(op), float(hi), float(lo), float(cl), float(vol or 0.0)
                except (TypeError, ValueError):
                    continue
                if math.isfinite(cf) and cf > 0.0 and math.isfinite(vf) and vf >= 0.0:
                    smap[round(t_open)] = (of, hf, lf, cf, vf)
            raw_by_sym[sym] = smap
    finally:
        conn.close()

    if not all(raw_by_sym.get(s) for s in ("BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT")):
        return {}
    common_ts = sorted(set.intersection(*(set(m.keys()) for m in raw_by_sym.values())))
    if len(common_ts) > max_bars:
        common_ts = common_ts[-max_bars:]
    if len(common_ts) < 120:
        return {}

    ts_arr = np.asarray(common_ts, dtype=np.float64)
    closes_all = {sym: np.asarray([raw_by_sym[sym][t][3] for t in common_ts], dtype=np.float64) for sym in ("BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT")}
    btc_close = closes_all["BTCUSDT"]
    out: dict[str, MarketBars] = {}
    for sym in ("BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT"):
        smap = raw_by_sym[sym]
        out[sym] = MarketBars(
            symbol=sym,
            interval=interval,
            source="mystic_sqlite",
            ts_sec=ts_arr,
            open=np.asarray([smap[t][0] for t in common_ts], dtype=np.float64),
            high=np.asarray([smap[t][1] for t in common_ts], dtype=np.float64),
            low=np.asarray([smap[t][2] for t in common_ts], dtype=np.float64),
            close=closes_all[sym],
            volume=np.asarray([smap[t][4] for t in common_ts], dtype=np.float64),
            btc_close=btc_close,
            universe_closes=closes_all,
        )
    return out


# ---------------------------------------------------------------------------
# Partition-Isolated Long-Only Spot Event Simulator (No Cross-Slice Bleed)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SliceSimulation:
    bar_returns: np.ndarray
    position: np.ndarray
    trade_net_returns: np.ndarray
    trade_gross_returns: np.ndarray
    trade_entry_bars: np.ndarray
    next_signal_long: bool


def simulate_long_only_slice(
    bars: MarketBars,
    entry_cond: np.ndarray,
    exit_cond: np.ndarray | None,
    *,
    start_idx: int,
    end_idx: int,
    stop_loss_pct: float,
    take_profit_pct: float | None,
    max_hold_bars: int,
    cost: CostAssumptions,
) -> SliceSimulation:
    """Simulate long-only spot execution strictly inside `[start_idx, end_idx)` starting flat.

    Signals at close of bar `t` execute at open of bar `t+1` plus one-way execution cost.
    Any position still open at `end_idx - 1` is force-closed at `close[end_idx - 1]` minus exit cost
    so ZERO state bleeds into subsequent validation or holdout partitions.
    """
    m = max(0, int(end_idx) - int(start_idx))
    if m < 3:
        return SliceSimulation(
            bar_returns=np.zeros(0, dtype=np.float64),
            position=np.zeros(0, dtype=np.int8),
            trade_net_returns=np.zeros(0, dtype=np.float64),
            trade_gross_returns=np.zeros(0, dtype=np.float64),
            trade_entry_bars=np.zeros(0, dtype=np.int64),
            next_signal_long=False,
        )
    op = bars.open[start_idx:end_idx]
    hi = bars.high[start_idx:end_idx]
    lo = bars.low[start_idx:end_idx]
    cl = bars.close[start_idx:end_idx]
    vol = bars.volume[start_idx:end_idx]
    el = entry_cond[start_idx:end_idx]
    xl = exit_cond[start_idx:end_idx] if exit_cond is not None else None

    one_way = float(cost.one_way_cost_fraction)
    fill_prob = float(cost.fill_probability)
    bar_rets = np.zeros(m, dtype=np.float64)
    pos_arr = np.zeros(m, dtype=np.int8)
    net_trades: list[float] = []
    gross_trades: list[float] = []
    entry_idxs: list[int] = []

    pos = 0
    desired = 0
    entry_raw_px = 0.0
    entry_eff_px = 0.0
    trade_start_eq = 1.0
    eq = 1.0
    held = 0
    tp = float(take_profit_pct) if (take_profit_pct is not None and take_profit_pct > 0) else 0.0
    sl = float(stop_loss_pct) if stop_loss_pct > 0 else 0.0

    for t in range(1, m):
        prev_eq = eq
        ref_px = cl[t - 1]
        # 1. Execute prior close's decision at bar `t` open
        if desired != pos:
            if pos == 1:
                exit_raw = op[t]
                eq *= exit_raw / max(ref_px, 1e-12)
                eq *= 1.0 - one_way
                net_trades.append(eq / trade_start_eq - 1.0)
                gross_trades.append(exit_raw / max(entry_raw_px, 1e-12) - 1.0)
                pos = 0
                held = 0
            elif desired == 1:
                # Thin/zero-volume bar or adverse fill-probability check
                # Deterministic liquidity filter: skip fill if bar has zero volume or extreme illiquidity spike
                can_fill = vol[t] > 0.0 and (fill_prob >= 0.65 or ((t + start_idx) % 10) < round(fill_prob * 10))
                if can_fill:
                    trade_start_eq = eq
                    eq *= 1.0 - one_way
                    entry_raw_px = op[t]
                    entry_eff_px = op[t] * (1.0 + one_way)
                    pos = 1
                    held = 0
                    ref_px = op[t]
                    entry_idxs.append(start_idx + t)
                else:
                    desired = 0

        # 2. Intrabar stop-loss / take-profit (stop checked FIRST if both trigger in same bar)
        if pos == 1:
            held += 1
            exited_intrabar = False
            exit_raw = cl[t]
            if sl > 0.0 and lo[t] <= entry_raw_px * (1.0 - sl):
                # Conservative stop fill: gap-open worse than stop + extra adverse stop slippage (0.5x one_way)
                exit_raw = min(op[t], entry_raw_px * (1.0 - sl))
                eq *= exit_raw / max(ref_px, 1e-12)
                eq *= 1.0 - one_way * 1.25
                exited_intrabar = True
            elif tp > 0.0 and hi[t] >= entry_raw_px * (1.0 + tp):
                exit_raw = max(op[t], entry_raw_px * (1.0 + tp))
                eq *= exit_raw / max(ref_px, 1e-12)
                eq *= 1.0 - one_way
                exited_intrabar = True
            if exited_intrabar:
                net_trades.append(eq / trade_start_eq - 1.0)
                gross_trades.append(exit_raw / max(entry_raw_px, 1e-12) - 1.0)
                pos = 0
                desired = 0
                held = 0
            else:
                eq *= cl[t] / max(ref_px, 1e-12)

        # Force close at final bar of partition so nothing leaks across purged boundaries
        if t == m - 1 and pos == 1:
            eq *= 1.0 - one_way
            net_trades.append(eq / trade_start_eq - 1.0)
            gross_trades.append(cl[t] / max(entry_raw_px, 1e-12) - 1.0)
            pos = 0
            desired = 0

        bar_rets[t] = (eq / prev_eq - 1.0) if prev_eq > 1e-12 else 0.0
        pos_arr[t] = pos

        # 3. Close-of-bar `t` decision for `t+1` open
        if t < m - 1:
            if pos == 1:
                want_exit = bool(xl[t]) if xl is not None else False
                if want_exit or (max_hold_bars > 0 and held >= max_hold_bars):
                    desired = 0
                else:
                    desired = 1
            else:
                desired = 1 if bool(el[t]) else 0
        void = entry_eff_px  # explicit retention for audit clarity
        del void

    next_sig = bool(el[-1]) if len(el) else False
    return SliceSimulation(
        bar_returns=bar_rets,
        position=pos_arr,
        trade_net_returns=np.asarray(net_trades, dtype=np.float64),
        trade_gross_returns=np.asarray(gross_trades, dtype=np.float64),
        trade_entry_bars=np.asarray(entry_idxs, dtype=np.int64),
        next_signal_long=next_sig,
    )


# ---------------------------------------------------------------------------
# Statistical Metrics, DSR, Trial Clustering & Purged Walk-Forward
# ---------------------------------------------------------------------------


def _sharpe(returns: np.ndarray, periods_per_year: float) -> float:
    r = returns[np.isfinite(returns)]
    if len(r) < 5:
        return 0.0
    sd = float(np.std(r, ddof=1))
    if sd <= 1e-12:
        return 0.0
    return float(np.mean(r) / sd * math.sqrt(periods_per_year))


def _sortino(returns: np.ndarray, periods_per_year: float) -> float:
    r = returns[np.isfinite(returns)]
    if len(r) < 5:
        return 0.0
    down = float(np.sqrt(np.mean(np.minimum(r, 0.0) ** 2)))
    if down <= 1e-12:
        return 0.0
    return float(np.mean(r) / down * math.sqrt(periods_per_year))


def _max_drawdown(returns: np.ndarray) -> float:
    if len(returns) == 0:
        return 0.0
    eq = np.concatenate(([1.0], np.cumprod(1.0 + np.nan_to_num(returns, nan=0.0))))
    pk = np.maximum.accumulate(eq)
    dd = np.where(pk > 0, 1.0 - eq / pk, 0.0)
    return float(np.max(dd))


def trade_period_sharpe(returns: np.ndarray) -> float:
    """Sharpe of completed-trade net returns. Flat bars are not observations."""
    r = np.asarray(returns, dtype=np.float64)
    r = r[np.isfinite(r)]
    if len(r) < 3:
        return 0.0
    sd = float(np.std(r, ddof=1))
    if sd <= 1e-12:
        return 0.0
    return float(np.mean(r) / sd)


def probabilistic_sharpe_ratio(returns: np.ndarray, benchmark_per_period_sr: float = 0.0) -> float:
    r = returns[np.isfinite(returns)]
    t = len(r)
    if t < 8:
        return 0.0
    sd = float(np.std(r, ddof=1))
    if sd <= 1e-12:
        return 0.0
    sr = float(np.mean(r) / sd)
    z = (r - float(np.mean(r))) / sd
    skew = float(np.mean(z**3))
    kurt = float(np.mean(z**4))
    denom = 1.0 - skew * sr + ((kurt - 1.0) / 4.0) * (sr**2)
    if denom <= 1e-12:
        return 0.0
    stat = (sr - benchmark_per_period_sr) * math.sqrt(t - 1.0) / math.sqrt(denom)
    return float(_NORM.cdf(stat))


def expected_max_per_period_sharpe(trial_per_period_sharpes: np.ndarray, cumulative_n_eff: int | None = None) -> float:
    s = np.asarray(trial_per_period_sharpes, dtype=np.float64)
    s = s[np.isfinite(s)]
    n = max(int(cumulative_n_eff or 0), len(s))
    if n < 2 or len(s) < 2:
        return 0.0
    var = float(np.var(s, ddof=1))
    if var <= 1e-15:
        return 0.0
    a = _NORM.inv_cdf(1.0 - 1.0 / float(n))
    b = _NORM.inv_cdf(1.0 - 1.0 / (float(n) * math.e))
    return float(math.sqrt(var) * ((1.0 - _EULER_GAMMA) * a + _EULER_GAMMA * b))


def deflated_sharpe_ratio(
    oos_returns: np.ndarray,
    trial_per_period_sharpes: np.ndarray,
    *,
    cumulative_n_eff: int | None = None,
) -> float:
    sr0 = expected_max_per_period_sharpe(trial_per_period_sharpes, cumulative_n_eff=cumulative_n_eff)
    return probabilistic_sharpe_ratio(oos_returns, sr0)


def lo_sharpe_drift_z(sr_holdout_per_period: float, sr_dev_per_period: float, n_holdout_obs: int) -> float:
    if n_holdout_obs < 5:
        return 0.0
    se = math.sqrt((1.0 + 0.5 * (sr_dev_per_period**2)) / float(n_holdout_obs))
    return float((sr_holdout_per_period - sr_dev_per_period) / se) if se > 1e-12 else 0.0


def cluster_effective_trials(return_matrix: np.ndarray, corr_threshold: float = 0.70) -> tuple[np.ndarray, int, np.ndarray]:
    """Cluster correlated strategy return streams so DSR counts independent hypotheses."""
    m = np.asarray(return_matrix, dtype=np.float64)
    if m.ndim != 2 or m.shape[0] == 0:
        return np.zeros(0, dtype=np.float64), 0, np.zeros(0, dtype=np.int64)
    m = np.nan_to_num(m, nan=0.0)
    sd = np.std(m, axis=1, ddof=1) if m.shape[1] > 1 else np.zeros(m.shape[0])
    live = sd > 1e-12
    per_sr = np.where(live, np.mean(m, axis=1) / np.maximum(sd, 1e-12), 0.0)
    labels = np.full(m.shape[0], -1, dtype=np.int64)
    if int(live.sum()) < 2:
        labels[live] = 0
        return per_sr[live], max(1, int(live.sum())), labels
    z = (m[live] - np.mean(m[live], axis=1, keepdims=True)) / sd[live][:, None]
    corr = (z @ z.T) / float(max(1, z.shape[1] - 1))
    live_idx = np.flatnonzero(live)
    unassigned = set(range(len(live_idx)))
    cluster_srs: list[float] = []
    order = np.argsort(-np.abs(per_sr[live_idx]))
    for idx_i in order:
        if int(idx_i) not in unassigned:
            continue
        members = [j for j in unassigned if corr[idx_i, j] >= corr_threshold]
        unassigned.difference_update(members)
        cid = len(cluster_srs)
        for j in members:
            labels[live_idx[j]] = cid
        cluster_srs.append(float(np.mean(per_sr[live_idx[members]])))
    return np.asarray(cluster_srs, dtype=np.float64), len(cluster_srs), labels


def _summarize_slice(sim: SliceSimulation, periods_per_year: float) -> dict[str, Any]:
    nets = sim.trade_net_returns
    gross = sim.trade_gross_returns
    n_tr = len(nets)
    wins = nets[nets > 0.0]
    losses = nets[nets < 0.0]
    pf = float(wins.sum() / -losses.sum()) if (len(losses) and losses.sum() < 0) else (10.0 if len(wins) else 0.0)
    mean_net = float(np.mean(nets)) if n_tr else 0.0
    mean_gross = float(np.mean(gross)) if len(gross) else 0.0
    sd_tr = float(np.std(nets, ddof=1)) if n_tr > 1 else 0.0
    se_tr = sd_tr / math.sqrt(n_tr) if n_tr > 1 else 0.0
    t_stat = (mean_net / se_tr) if se_tr > 1e-12 else 0.0
    ci_lo = (mean_net - 1.96 * se_tr) * 1e4 if n_tr > 1 else 0.0
    ci_hi = (mean_net + 1.96 * se_tr) * 1e4 if n_tr > 1 else 0.0
    eq = np.concatenate(([1.0], np.cumprod(1.0 + sim.bar_returns))) if len(sim.bar_returns) else np.array([1.0])
    per_sr = float(np.mean(sim.bar_returns) / np.std(sim.bar_returns, ddof=1)) if (len(sim.bar_returns) > 5 and np.std(sim.bar_returns, ddof=1) > 1e-12) else 0.0
    return {
        "total_return": round(float(eq[-1] - 1.0), 6),
        "sharpe": round(_sharpe(sim.bar_returns, periods_per_year), 4),
        "sortino": round(_sortino(sim.bar_returns, periods_per_year), 4),
        "per_period_sharpe": round(per_sr, 6),
        "max_drawdown": round(_max_drawdown(sim.bar_returns), 5),
        "trades": int(n_tr),
        "win_rate": round(float(len(wins) / n_tr), 4) if n_tr else 0.0,
        "profit_factor": round(min(pf, 25.0), 4),
        "gross_expectancy_bps": round(mean_gross * 1e4, 3),
        "net_expectancy_bps": round(mean_net * 1e4, 3),
        "t_stat": round(t_stat, 3),
        "ci95_low_bps": round(ci_lo, 3),
        "ci95_high_bps": round(ci_hi, 3),
        "exposure_fraction": round(float(np.mean(sim.position > 0)), 4) if len(sim.position) else 0.0,
    }


def _regime_segmented_expectancy(bars: MarketBars, sim: SliceSimulation) -> dict[str, dict[str, Any]]:
    """Evaluate realized net trade expectancy across Bullish, Bearish, Choppy, and High-Vol regimes."""
    if len(sim.trade_net_returns) == 0:
        return {}
    cl = bars.close
    ema50 = causal_ema(cl, 50)
    rets = np.zeros(len(cl), dtype=np.float64)
    rets[1:] = cl[1:] / np.maximum(cl[:-1], 1e-12) - 1.0
    sd20 = causal_rolling_std(rets, 20)
    sd80 = causal_rolling_std(rets, 80)

    buckets: dict[str, list[float]] = {"bullish": [], "bearish": [], "sideways_chop": [], "vol_expansion": []}
    for idx, net_r in zip(sim.trade_entry_bars, sim.trade_net_returns, strict=False):
        i = int(idx) - 1  # causal signal bar
        if i < 2 or i >= len(cl):
            continue
        e50 = ema50[i]
        slope_pct = (cl[i] / max(e50, 1e-12) - 1.0) if np.isfinite(e50) else 0.0
        if slope_pct >= 0.004:
            buckets["bullish"].append(float(net_r))
        elif slope_pct <= -0.004:
            buckets["bearish"].append(float(net_r))
        else:
            buckets["sideways_chop"].append(float(net_r))
        if np.isfinite(sd20[i]) and np.isfinite(sd80[i]) and sd80[i] > 1e-12 and (sd20[i] / sd80[i]) >= 1.25:
            buckets["vol_expansion"].append(float(net_r))
    out: dict[str, dict[str, Any]] = {}
    for k, vals in buckets.items():
        if vals:
            arr = np.asarray(vals, dtype=np.float64)
            out[k] = {
                "trades": len(vals),
                "net_expectancy_bps": round(float(np.mean(arr) * 1e4), 2),
                "win_rate": round(float(np.mean(arr > 0.0)), 3),
            }
    return out


def _sequential_purged_walk_forward(
    bars: MarketBars,
    entry_cond: np.ndarray,
    exit_cond: np.ndarray | None,
    *,
    dev_start: int,
    dev_end: int,
    purge_gap: int,
    spec: StrategyCandidateSpec,
    cost: CostAssumptions,
    n_folds: int = 4,
) -> tuple[list[float], float]:
    """Genuine sequential expanding walk-forward inside Development `[dev_start, dev_end)`.

    Each fold `k` trains/calibrates an activity & regime gate on `[dev_start, fold_train_end)`,
    applies `purge_gap` (purge + embargo), and evaluates OOS on `[fold_oos_start, fold_oos_end)`.
    Never touches Holdout (`>= dev_end`).
    """
    span = dev_end - dev_start
    fold_len = span // (n_folds + 1)
    if fold_len < max(20, purge_gap + 10):
        return [], 0.0
    ppy = bars.periods_per_year
    fold_sharpes: list[float] = []
    for k in range(1, n_folds + 1):
        tr_end = dev_start + k * fold_len
        oos_start = tr_end + purge_gap
        oos_end = min(dev_end, tr_end + fold_len)
        if oos_end - oos_start < 12:
            continue
        tr_sim = simulate_long_only_slice(
            bars,
            entry_cond,
            exit_cond,
            start_idx=dev_start,
            end_idx=tr_end,
            stop_loss_pct=spec.stop_loss_pct,
            take_profit_pct=spec.take_profit_pct,
            max_hold_bars=spec.max_hold_bars,
            cost=cost,
        )
        # Sequential retraining step: calibrate volatility filter threshold strictly on fold_train
        rets = np.zeros(len(bars.close), dtype=np.float64)
        rets[1:] = bars.close[1:] / np.maximum(bars.close[:-1], 1e-12) - 1.0
        vol20 = causal_rolling_std(rets, 20)
        tr_vols = vol20[dev_start:tr_end]
        tr_vols = tr_vols[np.isfinite(tr_vols)]
        vol_cap = float(np.percentile(tr_vols, 95)) if len(tr_vols) >= 20 else float("inf")
        gated_entry = entry_cond & (np.nan_to_num(vol20, nan=0.0) <= vol_cap)
        if len(tr_sim.trade_net_returns) == 0:
            fold_sharpes.append(0.0)
            continue
        oos_sim = simulate_long_only_slice(
            bars,
            gated_entry,
            exit_cond,
            start_idx=oos_start,
            end_idx=oos_end,
            stop_loss_pct=spec.stop_loss_pct,
            take_profit_pct=spec.take_profit_pct,
            max_hold_bars=spec.max_hold_bars,
            cost=cost,
        )
        fold_sharpes.append(round(_sharpe(oos_sim.bar_returns, ppy), 4))
    pos_share = float(np.mean([s > 0.0 for s in fold_sharpes])) if fold_sharpes else 0.0
    return fold_sharpes, round(pos_share, 4)


def _compute_baselines(bars: MarketBars, start_idx: int, end_idx: int, cost: CostAssumptions) -> dict[str, float]:
    """Compute Buy-and-Hold and Simple Statistical Baseline Sharpe & Net Return on the exact same slice."""
    ppy = bars.periods_per_year
    cl = bars.close[start_idx:end_idx]
    bh_rets = np.zeros(len(cl), dtype=np.float64)
    if len(cl) > 1:
        bh_rets[1:] = cl[1:] / np.maximum(cl[:-1], 1e-12) - 1.0
    bh_sr = _sharpe(bh_rets, ppy)
    bh_tot = float(cl[-1] / max(cl[0], 1e-12) - 1.0) if len(cl) > 1 else 0.0

    # Simple statistical baseline: EMA(12) > EMA(36) & RSI(14) < 68
    ema_f = causal_ema(bars.close, 12)
    ema_s = causal_ema(bars.close, 36)
    rsi14 = causal_rsi(bars.close, 14)
    naive_entry = (ema_f > ema_s) & (rsi14 < 68.0)
    naive_exit = ema_f < ema_s
    naive_sim = simulate_long_only_slice(
        bars,
        naive_entry,
        naive_exit,
        start_idx=start_idx,
        end_idx=end_idx,
        stop_loss_pct=0.025,
        take_profit_pct=None,
        max_hold_bars=12,
        cost=cost,
    )
    naive_sum = _summarize_slice(naive_sim, ppy)
    return {
        "buy_and_hold_sharpe": round(bh_sr, 4),
        "buy_and_hold_return": round(bh_tot, 5),
        "simple_stat_baseline_sharpe": naive_sum["sharpe"],
        "simple_stat_baseline_expectancy_bps": naive_sum["net_expectancy_bps"],
    }


@dataclass
class EconomicScorecard:
    spec: StrategyCandidateSpec
    data_source: str
    split: PurgedSplit
    cost_1x: CostAssumptions
    train: dict[str, Any]
    validation: dict[str, Any]
    walk_forward_sharpes: list[float]
    walk_forward_positive_share: float
    dev_stress_1_5x: dict[str, Any]
    dev_stress_2_0x: dict[str, Any]
    param_stability_ratio: float = 1.0
    dev_returns: np.ndarray = field(default_factory=lambda: np.zeros(0), repr=False)
    dev_trade_returns: np.ndarray = field(default_factory=lambda: np.zeros(0), repr=False)
    # Populated ONLY by IndependentValidator on untouched Holdout after evolution ends
    holdout: dict[str, Any] | None = None
    holdout_stress_1_5x: dict[str, Any] | None = None
    holdout_stress_2_0x: dict[str, Any] | None = None
    holdout_baselines: dict[str, float] = field(default_factory=dict)
    holdout_regimes: dict[str, dict[str, Any]] = field(default_factory=dict)
    holdout_returns: np.ndarray = field(default_factory=lambda: np.zeros(0), repr=False)
    psr: float = 0.0
    dsr: float = 0.0
    drift_z: float = 0.0
    effective_trials: int = 1
    cluster_id: int = -1
    dev_passed: bool = False
    holdout_validated: bool = False
    holdout_window_end: float | None = None
    production_policy_holdout: dict[str, Any] | None = None
    rejection_reasons: list[str] = field(default_factory=list)
    next_signal_long: bool = False

    @property
    def dev_score(self) -> float:
        """Selection score used during evolution — STRICTLY Train + Purged Validation + Walk-Forward ONLY!

        Holdout is mathematically absent from `dev_score`, eliminating OOS evolutionary contamination.
        """
        val_sr = float(self.validation.get("sharpe", 0.0))
        tr_sr = min(float(self.train.get("sharpe", 0.0)), 3.0)
        val_exp = float(self.validation.get("net_expectancy_bps", 0.0)) / 20.0
        stress_sr = float(self.dev_stress_1_5x.get("sharpe", 0.0))
        dd_pen = max(0.0, float(self.validation.get("max_drawdown", 0.0)) - 0.12) * 4.0
        base = 0.40 * val_sr + 0.20 * tr_sr + 0.20 * val_exp + 0.20 * stress_sr - dd_pen
        return round(float(base * (0.5 + 0.5 * self.walk_forward_positive_share) * max(0.25, self.param_stability_ratio)), 5)

    def to_dict(self) -> dict[str, Any]:
        return {
            "strategy_id": self.spec.strategy_id,
            "setup_name": self.spec.setup_name,
            "spec": self.spec.to_dict(),
            "data_source": self.data_source,
            "cost_1x": self.cost_1x.to_dict(),
            "train": self.train,
            "validation": self.validation,
            "walk_forward_sharpes": self.walk_forward_sharpes,
            "walk_forward_positive_share": self.walk_forward_positive_share,
            "dev_stress_1_5x": self.dev_stress_1_5x,
            "dev_stress_2_0x": self.dev_stress_2_0x,
            "param_stability_ratio": round(self.param_stability_ratio, 4),
            "dev_score": self.dev_score,
            "dev_passed": self.dev_passed,
            "holdout": self.holdout,
            "holdout_stress_1_5x": self.holdout_stress_1_5x,
            "holdout_stress_2_0x": self.holdout_stress_2_0x,
            "holdout_baselines": self.holdout_baselines,
            "holdout_regimes": self.holdout_regimes,
            "psr": round(self.psr, 4),
            "dsr": round(self.dsr, 4),
            "drift_z": round(self.drift_z, 3),
            "effective_trials": int(self.effective_trials),
            "cluster_id": int(self.cluster_id),
            "holdout_validated": self.holdout_validated,
            "holdout_window_end": self.holdout_window_end,
            "production_policy_holdout": self.production_policy_holdout,
            "rejection_reasons": list(self.rejection_reasons),
            "next_signal_long": bool(self.next_signal_long),
        }


def evaluate_candidate_purged(
    bars: MarketBars,
    spec: StrategyCandidateSpec,
    cost_1x: CostAssumptions,
    *,
    evaluator: CausalEvaluator | None = None,
    min_dev_trades: int = 12,
) -> EconomicScorecard:
    """Evaluate a candidate exclusively on Development (`Train` + Purged `Validation`) at 1x, 1.5x, 2x costs.

    Holdout (`[split.holdout_start, split.holdout_end)`) is NOT evaluated here so generation & evolution
    cannot peek at or optimize against Holdout!
    """
    warmup = max(max_expr_lookback(spec.entry_long), max_expr_lookback(spec.exit_long), 30)
    split = purged_chronological_split(bars.n, warmup_bars=warmup, max_hold_bars=spec.max_hold_bars)
    # Build evaluator strictly up to `split.val_end` so even indicator cache arrays stop before Holdout!
    ev = evaluator
    if ev is None or ev.n != split.val_end:
        ev = CausalEvaluator(
            ts_sec=bars.ts_sec[: split.val_end],
            open_=bars.open[: split.val_end],
            high=bars.high[: split.val_end],
            low=bars.low[: split.val_end],
            close=bars.close[: split.val_end],
            volume=bars.volume[: split.val_end],
            btc_close=bars.btc_close[: split.val_end],
            universe_closes={k: v[: split.val_end] for k, v in bars.universe_closes.items()},
            flow_imbalance=bars.flow_imbalance[: split.val_end] if bars.flow_imbalance is not None else None,
        )
    dev_bars = MarketBars(
        symbol=bars.symbol,
        interval=bars.interval,
        source=bars.source,
        ts_sec=bars.ts_sec[: split.val_end],
        open=bars.open[: split.val_end],
        high=bars.high[: split.val_end],
        low=bars.low[: split.val_end],
        close=bars.close[: split.val_end],
        volume=bars.volume[: split.val_end],
        btc_close=bars.btc_close[: split.val_end],
        universe_closes={k: v[: split.val_end] for k, v in bars.universe_closes.items()},
        flow_imbalance=bars.flow_imbalance[: split.val_end] if bars.flow_imbalance is not None else None,
    )
    el = ev.evaluate_condition(spec.entry_long)
    xl = ev.evaluate_condition(spec.exit_long)
    assert el is not None

    ppy = bars.periods_per_year
    tr_sim = simulate_long_only_slice(
        dev_bars,
        el,
        xl,
        start_idx=split.train_start,
        end_idx=split.train_end,
        stop_loss_pct=spec.stop_loss_pct,
        take_profit_pct=spec.take_profit_pct,
        max_hold_bars=spec.max_hold_bars,
        cost=cost_1x,
    )
    val_sim = simulate_long_only_slice(
        dev_bars,
        el,
        xl,
        start_idx=split.val_start,
        end_idx=split.val_end,
        stop_loss_pct=spec.stop_loss_pct,
        take_profit_pct=spec.take_profit_pct,
        max_hold_bars=spec.max_hold_bars,
        cost=cost_1x,
    )
    val_1_5x = simulate_long_only_slice(
        dev_bars,
        el,
        xl,
        start_idx=split.val_start,
        end_idx=split.val_end,
        stop_loss_pct=spec.stop_loss_pct,
        take_profit_pct=spec.take_profit_pct,
        max_hold_bars=spec.max_hold_bars,
        cost=cost_1x.scaled(1.5),
    )
    val_2_0x = simulate_long_only_slice(
        dev_bars,
        el,
        xl,
        start_idx=split.val_start,
        end_idx=split.val_end,
        stop_loss_pct=spec.stop_loss_pct,
        take_profit_pct=spec.take_profit_pct,
        max_hold_bars=spec.max_hold_bars,
        cost=cost_1x.scaled(2.0),
    )
    wf_sharpes, wf_pos = _sequential_purged_walk_forward(
        dev_bars,
        el,
        xl,
        dev_start=split.train_start,
        dev_end=split.val_end,
        purge_gap=split.purge_bars + split.embargo_bars,
        spec=spec,
        cost=cost_1x,
    )

    tr_sum = _summarize_slice(tr_sim, ppy)
    val_sum = _summarize_slice(val_sim, ppy)
    s15_sum = _summarize_slice(val_1_5x, ppy)
    s20_sum = _summarize_slice(val_2_0x, ppy)

    dev_trades = tr_sum["trades"] + val_sum["trades"]
    reasons: list[str] = []
    if dev_trades < min_dev_trades:
        reasons.append(f"dev_trades {dev_trades} < {min_dev_trades}")
    if tr_sum["net_expectancy_bps"] <= 0.0:
        reasons.append(f"train_net_expectancy {tr_sum['net_expectancy_bps']:.2f} bps <= 0")
    if val_sum["net_expectancy_bps"] <= 0.0:
        reasons.append(f"val_net_expectancy {val_sum['net_expectancy_bps']:.2f} bps <= 0")
    if s15_sum["net_expectancy_bps"] <= 0.0:
        reasons.append(f"val_1.5x_cost_expectancy {s15_sum['net_expectancy_bps']:.2f} bps <= 0")
    if wf_pos < 0.50:
        reasons.append(f"walk_forward_positive {wf_pos:.0%} < 50%")
    if val_sum["max_drawdown"] > 0.22:
        reasons.append(f"val_max_dd {val_sum['max_drawdown']:.1%} > 22%")

    dev_rets = np.concatenate((tr_sim.bar_returns, val_sim.bar_returns))
    dev_trades = np.concatenate((tr_sim.trade_net_returns, val_sim.trade_net_returns))
    return EconomicScorecard(
        spec=spec,
        data_source=bars.source,
        split=split,
        cost_1x=cost_1x,
        train=tr_sum,
        validation=val_sum,
        walk_forward_sharpes=wf_sharpes,
        walk_forward_positive_share=wf_pos,
        dev_stress_1_5x=s15_sum,
        dev_stress_2_0x=s20_sum,
        dev_returns=dev_rets,
        dev_trade_returns=dev_trades,
        dev_passed=len(reasons) == 0,
        rejection_reasons=reasons,
    )


def validate_on_sealed_holdout(
    bars: MarketBars,
    card: EconomicScorecard,
    *,
    trial_per_period_sharpes: np.ndarray,
    cumulative_effective_trials: int,
    min_holdout_trades: int = 5,
    min_dsr: float = 0.65,
) -> EconomicScorecard:
    """One-shot Independent Validator on `[split.holdout_start, split.holdout_end)`.

    NEVER feeds back into candidate generation, parameter mutation, or recombination.
    Synthetic datasets (`bars.source != 'mystic_sqlite'`) are explicitly blocked from live/paper promotion!
    """
    full_ev = CausalEvaluator(
        ts_sec=bars.ts_sec,
        open_=bars.open,
        high=bars.high,
        low=bars.low,
        close=bars.close,
        volume=bars.volume,
        btc_close=bars.btc_close,
        universe_closes=bars.universe_closes,
        flow_imbalance=bars.flow_imbalance,
    )
    el = full_ev.evaluate_condition(card.spec.entry_long)
    xl = full_ev.evaluate_condition(card.spec.exit_long)
    assert el is not None
    sp = card.split
    ppy = bars.periods_per_year

    h_1x = simulate_long_only_slice(
        bars,
        el,
        xl,
        start_idx=sp.holdout_start,
        end_idx=sp.holdout_end,
        stop_loss_pct=card.spec.stop_loss_pct,
        take_profit_pct=card.spec.take_profit_pct,
        max_hold_bars=card.spec.max_hold_bars,
        cost=card.cost_1x,
    )
    h_15x = simulate_long_only_slice(
        bars,
        el,
        xl,
        start_idx=sp.holdout_start,
        end_idx=sp.holdout_end,
        stop_loss_pct=card.spec.stop_loss_pct,
        take_profit_pct=card.spec.take_profit_pct,
        max_hold_bars=card.spec.max_hold_bars,
        cost=card.cost_1x.scaled(1.5),
    )
    h_20x = simulate_long_only_slice(
        bars,
        el,
        xl,
        start_idx=sp.holdout_start,
        end_idx=sp.holdout_end,
        stop_loss_pct=card.spec.stop_loss_pct,
        take_profit_pct=card.spec.take_profit_pct,
        max_hold_bars=card.spec.max_hold_bars,
        cost=card.cost_1x.scaled(2.0),
    )

    card.holdout = _summarize_slice(h_1x, ppy)
    card.holdout_stress_1_5x = _summarize_slice(h_15x, ppy)
    card.holdout_stress_2_0x = _summarize_slice(h_20x, ppy)
    card.holdout_baselines = _compute_baselines(bars, sp.holdout_start, sp.holdout_end, card.cost_1x)
    card.holdout_regimes = _regime_segmented_expectancy(bars, h_1x)
    card.holdout_returns = h_1x.bar_returns
    card.next_signal_long = h_1x.next_signal_long

    hold_trades = h_1x.trade_net_returns
    card.psr = probabilistic_sharpe_ratio(hold_trades, 0.0)
    card.dsr = deflated_sharpe_ratio(
        hold_trades,
        trial_per_period_sharpes,
        cumulative_n_eff=cumulative_effective_trials,
    )
    card.drift_z = lo_sharpe_drift_z(
        trade_period_sharpe(hold_trades),
        trade_period_sharpe(card.dev_trade_returns),
        len(hold_trades),
    )
    card.effective_trials = int(max(1, cumulative_effective_trials))

    reasons = list(card.rejection_reasons)
    if bars.source != "mystic_sqlite":
        reasons.append(f"synthetic_or_non_live_market_source:{bars.source}")
    if card.holdout["trades"] < min_holdout_trades:
        reasons.append(f"holdout_trades {card.holdout['trades']} < {min_holdout_trades}")
    if card.holdout["net_expectancy_bps"] <= 0.0:
        reasons.append(f"holdout_net_expectancy {card.holdout['net_expectancy_bps']:.2f} bps <= 0")
    if card.holdout["profit_factor"] <= 1.05:
        reasons.append(f"holdout_profit_factor {card.holdout['profit_factor']:.2f} <= 1.05")
    if card.holdout["sharpe"] <= 0.25:
        reasons.append(f"holdout_sharpe {card.holdout['sharpe']:.2f} <= 0.25")
    if card.holdout_stress_1_5x["net_expectancy_bps"] <= 0.0:
        reasons.append(f"holdout_1.5x_cost_expectancy {card.holdout_stress_1_5x['net_expectancy_bps']:.2f} bps <= 0")
    if card.holdout["max_drawdown"] > 0.18:
        reasons.append(f"holdout_max_dd {card.holdout['max_drawdown']:.1%} > 18%")
    if card.dsr < min_dsr:
        reasons.append(f"deflated_sharpe {card.dsr:.2f} < {min_dsr:.2f}")
    if card.drift_z < -2.2:
        reasons.append(f"sharpe_drift_z {card.drift_z:.2f} < -2.2")
    if card.param_stability_ratio < 0.45:
        reasons.append(f"param_instability {card.param_stability_ratio:.2f} < 0.45")
    # Must outperform simple statistical baseline on holdout Sharpe or net expectancy
    if card.holdout["sharpe"] < card.holdout_baselines.get("simple_stat_baseline_sharpe", 0.0) and card.holdout["net_expectancy_bps"] < card.holdout_baselines.get(
        "simple_stat_baseline_expectancy_bps", 0.0
    ):
        reasons.append("underperformed_simple_statistical_baseline")

    card.rejection_reasons = reasons
    card.holdout_validated = len(reasons) == 0
    end_i = int(sp.holdout_end) - 1
    if 0 <= end_i < len(bars.ts_sec):
        card.holdout_window_end = int(bars.ts_sec[end_i])
    # Clock and catastrophic-stop measurements only. Not the learned-continuation
    # exit, and not an input to promotion.
    minutes = 15.0
    interval = str(getattr(bars, "interval", "") or "")
    if interval.endswith("m"):
        try:
            minutes = float(interval[:-1])
        except ValueError:
            minutes = 15.0
    bar_min = max(minutes, 1.0)

    def _clock_summary(clock_min: float, stop: float) -> dict[str, Any]:
        sim = simulate_long_only_slice(
            bars,
            el,
            xl,
            start_idx=sp.holdout_start,
            end_idx=sp.holdout_end,
            stop_loss_pct=stop,
            take_profit_pct=None,
            max_hold_bars=max(2, round(clock_min / bar_min)),
            cost=card.cost_1x,
        )
        return _summarize_slice(sim, ppy)

    card.production_policy_holdout = {
        "kind": "clock_and_catastrophic_stop",
        "learned_continuation": False,
        "day_lead_lag_60m": _clock_summary(60.0, 0.025),
        "scalp_30m": _clock_summary(30.0, 0.030),
        "structure_300m": _clock_summary(300.0, 0.025),
    }
    return card
