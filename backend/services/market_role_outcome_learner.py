"""
Market-Role & Multi-Timeframe Context Outcome Learner — connects closed trade outcomes to entry context.

Architecture
============
When a DAY or SCALP trade closes:
  1. The SELL path calls record_trade_outcome() with realized PnL, MFE, MAE,
     hold duration, exit reason, execution_mode ('broker' or 'paper'), and entry context JSON.
  2. Each context feature's direction at entry is compared with the realized net outcome.
  3. Running statistics are persisted across restarts in `market_role_trade_outcomes`,
     `market_role_outcome_stats`, and mode-isolated `market_role_mode_stats`.

Safety
======
  - Broker and paper outcome cohorts are tracked separately in `market_role_mode_stats`.
  - Learned adjustment never blocks a trade.
  - Combined live + learned impact on rank_score is capped at ±0.08.
"""

from __future__ import annotations

import json
import logging
import math
import sqlite3
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

MIN_OUTCOME_SAMPLES: int = 10
CONFIDENCE_FULL_SAMPLES: int = 50
OUTCOME_RETENTION_DAYS: int = 90
MAX_LEARNED_ADJ_PER_FEATURE: float = 0.02
MAX_LEARNED_ADJ_TOTAL: float = 0.02

# Features tracked and their neutral values
_FEATURE_NEUTRALS: dict[str, float] = {
    "rs_short_1h": 0.0,
    "rs_medium_4h": 0.0,
    "rs_long_24h": 0.0,
    "momentum_score": 0.5,
    "volatility_score": 0.35,
    "volume_accel": 1.0,
    "btc_correlation": 0.0,
    "btc_beta": 1.0,
    "catalyst_score": 0.0,
    "htf_trend_score": 0.0,
    "broad_selling_pressure": 0.35,
    "rebound_quality_score": 0.0,
    "trend_efficiency_4h": 0.0,
    "continuation_score": 0.0,
    "order_flow_imbalance": 0.0,
    "live_ranking_delta": 0.0,
}

_EXTRA_OUTCOME_COLUMNS: tuple[tuple[str, str], ...] = (
    ("execution_mode", "TEXT NOT NULL DEFAULT 'paper'"),
    ("mtf_state", "TEXT"),
    ("relative_state", "TEXT"),
    ("continuation_state", "TEXT"),
    ("rs_long_24h", "REAL"),
    ("htf_trend_score", "REAL"),
    ("broad_selling_pressure", "REAL"),
    ("rebound_quality_score", "REAL"),
    ("trend_efficiency_4h", "REAL"),
    ("continuation_score", "REAL"),
    ("order_flow_imbalance", "REAL"),
)

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS market_role_trade_outcomes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    trade_id TEXT,
    buy_trade_id TEXT,
    symbol TEXT NOT NULL,
    strategy TEXT NOT NULL,
    realized_pnl_pct REAL,
    hold_seconds INTEGER,
    exit_reason TEXT,
    mfe_pct REAL,
    mae_pct REAL,
    market_regime TEXT,
    rs_short_1h REAL,
    rs_medium_4h REAL,
    momentum_score REAL,
    volatility_score REAL,
    volume_accel REAL,
    btc_correlation REAL,
    btc_beta REAL,
    catalyst_score REAL,
    live_ranking_delta REAL,
    created_at TEXT NOT NULL,
    execution_mode TEXT NOT NULL DEFAULT 'paper',
    mtf_state TEXT,
    relative_state TEXT,
    continuation_state TEXT,
    rs_long_24h REAL,
    htf_trend_score REAL,
    broad_selling_pressure REAL,
    rebound_quality_score REAL,
    trend_efficiency_4h REAL,
    continuation_score REAL,
    order_flow_imbalance REAL
);

CREATE TABLE IF NOT EXISTS market_role_outcome_stats (
    symbol TEXT NOT NULL,
    strategy TEXT NOT NULL,
    feature_name TEXT NOT NULL,
    sample_count INTEGER NOT NULL DEFAULT 0,
    correlation REAL NOT NULL DEFAULT 0.0,
    learned_adjustment REAL NOT NULL DEFAULT 0.0,
    confidence REAL NOT NULL DEFAULT 0.0,
    confidence_status TEXT NOT NULL DEFAULT 'insufficient_data',
    last_updated TEXT,
    PRIMARY KEY (symbol, strategy, feature_name)
);

CREATE TABLE IF NOT EXISTS market_role_mode_stats (
    execution_mode TEXT NOT NULL,
    symbol TEXT NOT NULL,
    strategy TEXT NOT NULL,
    feature_name TEXT NOT NULL,
    sample_count INTEGER NOT NULL DEFAULT 0,
    correlation REAL NOT NULL DEFAULT 0.0,
    learned_adjustment REAL NOT NULL DEFAULT 0.0,
    mean_pnl_pct REAL NOT NULL DEFAULT 0.0,
    confidence REAL NOT NULL DEFAULT 0.0,
    confidence_status TEXT NOT NULL DEFAULT 'insufficient_data',
    last_updated TEXT,
    PRIMARY KEY (execution_mode, symbol, strategy, feature_name)
);
"""

_SCHEMA_INIT_DONE: set[str] = set()


def _norm_symbol(symbol: str) -> str:
    return str(symbol or "").strip().upper().replace("/", "").replace("-", "")


def _canonical_family(strategy: str) -> str:
    low = str(strategy or "").strip().lower()
    head = low.split("@", 1)[0]
    if head.startswith("scalp"):
        return "scalp"
    if head.startswith("day"):
        return "day"
    return head or "day"


def _norm_mode(execution_mode: str | None) -> str:
    raw = str(execution_mode or "").strip().lower()
    if raw in {"broker", "live", "exchange"}:
        return "broker"
    return "paper"


def _ensure_schema(db_path: str) -> None:
    key = str(db_path)
    if key in _SCHEMA_INIT_DONE:
        return
    try:
        with sqlite3.connect(db_path) as conn:
            conn.executescript(_SCHEMA_SQL)
            existing = {r[1] for r in conn.execute("PRAGMA table_info(market_role_trade_outcomes)")}
            for col, decl in _EXTRA_OUTCOME_COLUMNS:
                if col not in existing:
                    conn.execute(f"ALTER TABLE market_role_trade_outcomes ADD COLUMN {col} {decl}")
            # Normalize any legacy slash/hyphen symbols written before symbol canonicalization
            conn.execute(
                """
                UPDATE market_role_trade_outcomes
                SET symbol = REPLACE(REPLACE(UPPER(symbol), '/', ''), '-', '')
                WHERE symbol LIKE '%/%' OR symbol LIKE '%-%'
                """
            )
            conn.commit()
        _SCHEMA_INIT_DONE.add(key)
    except Exception as exc:
        logger.warning("market_role_outcome_learner schema init failed: %s", exc)


def _confidence(n: int) -> tuple[float, str]:
    if n < MIN_OUTCOME_SAMPLES:
        return 0.0, "insufficient_data"
    raw = (n - MIN_OUTCOME_SAMPLES) / max(1, CONFIDENCE_FULL_SAMPLES - MIN_OUTCOME_SAMPLES)
    conf = max(0.0, min(1.0, raw))
    status = "confident" if conf >= 0.5 else "low_confidence"
    return round(conf, 4), status


def _pearson(x: list[float], y: list[float]) -> float:
    if len(x) < MIN_OUTCOME_SAMPLES or len(y) < MIN_OUTCOME_SAMPLES:
        return 0.0
    ax, ay = np.array(x, dtype=np.float64), np.array(y, dtype=np.float64)
    std_x, std_y = float(np.std(ax)), float(np.std(ay))
    if std_x < 1e-10 or std_y < 1e-10:
        return 0.0
    corr = float(np.corrcoef(ax, ay)[0, 1])
    return 0.0 if not np.isfinite(corr) else corr


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


@dataclass
class LearningStats:
    """Per-symbol learning statistics returned to callers."""

    symbol: str
    strategy: str
    sample_count: int
    learned_adjustment: float  # total bounded adjustment for ranking
    confidence: float
    confidence_status: str  # "insufficient_data" / "low_confidence" / "confident"
    per_feature: dict[str, dict]  # feature → {corr, adj, count, status}
    execution_mode: str = "all"


def record_trade_outcome(
    db_path: str,
    *,
    trade_id: str,
    buy_trade_id: str,
    symbol: str,
    strategy: str,
    realized_pnl_pct: float,
    hold_seconds: int,
    exit_reason: str,
    mfe_pct: float | None,
    mae_pct: float | None,
    market_regime: str,
    context_snapshot_json: str | None,
    execution_mode: str = "paper",
) -> None:
    """Record one closed-trade outcome and update running statistics."""
    _ensure_schema(db_path)

    ctx: dict[str, Any] = {}
    if context_snapshot_json:
        try:
            parsed = json.loads(context_snapshot_json)
            if isinstance(parsed, dict):
                ctx = parsed
        except (json.JSONDecodeError, TypeError):
            pass

    def _f(key: str, fallback_key: str | None = None) -> float | None:
        v = ctx.get(key)
        if v is None and fallback_key is not None:
            v = ctx.get(fallback_key)
        if v is None:
            return None
        try:
            fv = float(v)
            return fv if math.isfinite(fv) else None
        except (TypeError, ValueError):
            return None

    def _s(key: str) -> str | None:
        v = ctx.get(key)
        return str(v) if v is not None and str(v).strip() else None

    sym = _norm_symbol(symbol)
    strat = str(strategy or "day").strip().lower()
    mode = _norm_mode(execution_mode)
    now_iso = datetime.now(timezone.utc).isoformat()
    cutoff_iso = datetime.fromtimestamp(time.time() - OUTCOME_RETENTION_DAYS * 86400, tz=timezone.utc).isoformat()

    try:
        with sqlite3.connect(db_path) as conn:
            if trade_id:
                dup = conn.execute(
                    "SELECT 1 FROM market_role_trade_outcomes WHERE trade_id = ? AND execution_mode = ? LIMIT 1",
                    (str(trade_id), mode),
                ).fetchone()
                if dup:
                    return
            conn.execute(
                """
                INSERT INTO market_role_trade_outcomes
                  (trade_id, buy_trade_id, symbol, strategy, realized_pnl_pct,
                   hold_seconds, exit_reason, mfe_pct, mae_pct, market_regime,
                   rs_short_1h, rs_medium_4h, momentum_score, volatility_score,
                   volume_accel, btc_correlation, btc_beta, catalyst_score,
                   live_ranking_delta, created_at, execution_mode, mtf_state,
                   relative_state, continuation_state, rs_long_24h, htf_trend_score,
                   broad_selling_pressure, rebound_quality_score, trend_efficiency_4h,
                   continuation_score, order_flow_imbalance)
                VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                """,
                (
                    trade_id,
                    buy_trade_id,
                    sym,
                    strat,
                    float(realized_pnl_pct),
                    int(hold_seconds),
                    str(exit_reason),
                    mfe_pct,
                    mae_pct,
                    market_regime,
                    _f("rs_short_1h"),
                    _f("rs_medium_4h"),
                    _f("momentum_score"),
                    _f("volatility_score"),
                    _f("volume_accel"),
                    _f("btc_correlation"),
                    _f("btc_beta"),
                    _f("catalyst_score"),
                    _f("live_context_adjustment", "live_ranking_delta"),
                    now_iso,
                    mode,
                    _s("mtf_state"),
                    _s("relative_state"),
                    _s("continuation_state"),
                    _f("rs_long_24h"),
                    _f("htf_trend_score"),
                    _f("broad_selling_pressure"),
                    _f("rebound_quality_score"),
                    _f("trend_efficiency_4h"),
                    _f("continuation_score"),
                    _f("order_flow_imbalance"),
                ),
            )
            conn.execute(
                "DELETE FROM market_role_trade_outcomes WHERE created_at < ? AND symbol = ? AND strategy = ?",
                (cutoff_iso, sym, strat),
            )
            conn.commit()

        _recompute_stats(db_path, sym, strat, mode)
    except Exception as exc:
        logger.warning("record_trade_outcome %s/%s failed: %s", symbol, strategy, exc)


def _recompute_stats(db_path: str, symbol: str, strategy: str, execution_mode: str = "paper") -> None:
    """Recompute per-feature statistics for exact strategy and canonical family, keeping modes separate."""
    feature_cols = list(_FEATURE_NEUTRALS.keys())
    col_sql = ", ".join(feature_cols)
    family = _canonical_family(strategy)
    now_iso = datetime.now(timezone.utc).isoformat()

    try:
        with sqlite3.connect(db_path) as conn:
            # 1. Mode-isolated stats (strictly separates broker vs paper evidence)
            for target_strat, where_sql, params in (
                (strategy, "symbol = ? AND strategy = ? AND execution_mode = ?", (symbol, strategy, execution_mode)),
                (
                    family,
                    "symbol = ? AND (strategy = ? OR strategy LIKE ? || '@%' OR strategy LIKE ? || '_v2%') AND execution_mode = ?",
                    (symbol, family, family, family, execution_mode),
                ),
            ):
                rows = conn.execute(
                    f"SELECT realized_pnl_pct, {col_sql} FROM market_role_trade_outcomes WHERE {where_sql} ORDER BY created_at ASC",
                    params,
                ).fetchall()
                if not rows:
                    continue
                pnls_all = [float(r[0]) for r in rows if r[0] is not None]
                mean_pnl = float(np.mean(pnls_all)) if pnls_all else 0.0
                for idx, feat in enumerate(feature_cols, start=1):
                    neutral = _FEATURE_NEUTRALS.get(feat, 0.0)
                    pairs = [(float(r[idx]) - neutral, float(r[0])) for r in rows if r[idx] is not None and r[0] is not None]
                    nf = len(pairs)
                    conf, status = _confidence(nf)
                    if nf < MIN_OUTCOME_SAMPLES:
                        corr, adj = 0.0, 0.0
                    else:
                        corr = _pearson([p[0] for p in pairs], [p[1] for p in pairs])
                        adj = round(max(-MAX_LEARNED_ADJ_PER_FEATURE, min(MAX_LEARNED_ADJ_PER_FEATURE, corr * 0.02)), 6)
                    conn.execute(
                        """
                        INSERT INTO market_role_mode_stats
                          (execution_mode, symbol, strategy, feature_name, sample_count,
                           correlation, learned_adjustment, mean_pnl_pct, confidence, confidence_status, last_updated)
                        VALUES (?,?,?,?,?,?,?,?,?,?,?)
                        ON CONFLICT(execution_mode, symbol, strategy, feature_name) DO UPDATE SET
                          sample_count = excluded.sample_count,
                          correlation = excluded.correlation,
                          learned_adjustment = excluded.learned_adjustment,
                          mean_pnl_pct = excluded.mean_pnl_pct,
                          confidence = excluded.confidence,
                          confidence_status = excluded.confidence_status,
                          last_updated = excluded.last_updated
                        """,
                        (execution_mode, symbol, target_strat, feat, nf, round(corr, 6), adj, round(mean_pnl, 6), conf, status, now_iso),
                    )
                    # Mirror same-mode stats to `market_role_outcome_stats` for existing readers
                    conn.execute(
                        """
                        INSERT INTO market_role_outcome_stats
                          (symbol, strategy, feature_name, sample_count,
                           correlation, learned_adjustment, confidence, confidence_status, last_updated)
                        VALUES (?,?,?,?,?,?,?,?,?)
                        ON CONFLICT(symbol, strategy, feature_name) DO UPDATE SET
                          sample_count = excluded.sample_count,
                          correlation = excluded.correlation,
                          learned_adjustment = excluded.learned_adjustment,
                          confidence = excluded.confidence,
                          confidence_status = excluded.confidence_status,
                          last_updated = excluded.last_updated
                        """,
                        (symbol, target_strat, feat, nf, round(corr, 6), adj, conf, status, now_iso),
                    )
            conn.commit()
    except Exception as exc:
        logger.warning("_recompute_stats %s/%s failed: %s", symbol, strategy, exc)


def get_learning_stats(
    db_path: str,
    symbol: str,
    strategy: str,
    *,
    execution_mode: str | None = None,
) -> LearningStats:
    """
    Return current learning statistics for (symbol, strategy).
    When ``execution_mode`` is supplied ('broker' or 'paper'), reads strictly from
    that cohort in ``market_role_mode_stats``. Falls back to canonical family
    ('day' / 'scalp') when a versioned strategy string has no exact rows.
    """
    _ensure_schema(db_path)
    sym = _norm_symbol(symbol)
    strat = str(strategy or "day").strip().lower()
    family = _canonical_family(strat)

    per_feature: dict[str, dict] = {}
    total_adj = 0.0
    max_samples = 0
    eff_mode = _norm_mode(execution_mode) if execution_mode is not None else "all"

    try:
        with sqlite3.connect(db_path) as conn:
            rows = []
            if execution_mode is not None:
                for candidate in (strat, family):
                    rows = conn.execute(
                        """
                        SELECT feature_name, sample_count, correlation, learned_adjustment,
                               confidence, confidence_status
                        FROM market_role_mode_stats
                        WHERE execution_mode = ? AND symbol = ? AND strategy = ?
                        """,
                        (eff_mode, sym, candidate),
                    ).fetchall()
                    if rows:
                        break
            else:
                for candidate in (strat, family):
                    rows = conn.execute(
                        """
                        SELECT feature_name, sample_count, correlation, learned_adjustment,
                               confidence, confidence_status
                        FROM market_role_outcome_stats
                        WHERE symbol = ? AND strategy = ?
                        """,
                        (sym, candidate),
                    ).fetchall()
                    if rows:
                        break

        for feat, cnt, corr, adj, conf, status in rows:
            per_feature[feat] = {
                "sample_count": cnt,
                "correlation": round(corr, 4),
                "learned_adjustment": round(adj, 6),
                "confidence": round(conf, 4),
                "confidence_status": status,
            }
            max_samples = max(max_samples, cnt)
            total_adj += adj

    except Exception as exc:
        logger.debug("get_learning_stats %s/%s failed: %s", symbol, strategy, exc)

    total_adj = round(max(-MAX_LEARNED_ADJ_TOTAL, min(MAX_LEARNED_ADJ_TOTAL, total_adj)), 6)
    conf, status = _confidence(max_samples)

    return LearningStats(
        symbol=sym,
        strategy=strat,
        sample_count=max_samples,
        learned_adjustment=total_adj,
        confidence=conf,
        confidence_status=status,
        per_feature=per_feature,
        execution_mode=eff_mode,
    )


def get_learned_adjustment(
    db_path: str,
    symbol: str,
    strategy: str,
    *,
    execution_mode: str | None = None,
) -> float:
    """Fast accessor: return total bounded learned adjustment for ranking."""
    try:
        stats = get_learning_stats(db_path, symbol, strategy, execution_mode=execution_mode)
        return stats.learned_adjustment if stats.sample_count >= MIN_OUTCOME_SAMPLES else 0.0
    except Exception:
        return 0.0


__all__ = [
    "CONFIDENCE_FULL_SAMPLES",
    "MIN_OUTCOME_SAMPLES",
    "LearningStats",
    "get_learned_adjustment",
    "get_learning_stats",
    "record_trade_outcome",
]
