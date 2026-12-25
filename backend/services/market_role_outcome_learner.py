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
from pathlib import Path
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
                    # Mirror to `market_role_outcome_stats` without allowing paper stats to overwrite broker stats
                    has_broker = (
                        conn.execute(
                            "SELECT 1 FROM market_role_mode_stats WHERE execution_mode = 'broker' AND symbol = ? AND strategy = ? AND sample_count > 0 LIMIT 1",
                            (symbol, target_strat),
                        ).fetchone()
                        is not None
                    )
                    if execution_mode == "broker" or not has_broker:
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


def get_active_paper_role_adjustment(
    db_paths: str | Path | list[str | Path] | tuple[str | Path, ...],
    symbol: str,
    strategy: str,
    live_context: dict[str, Any] | None = None,
    *,
    before_epoch: float | None = None,
) -> tuple[float, int]:
    """Read-only continuous paper outcome adjustment with smooth Bayesian shrinkage from n >= 1.

    Never writes to any database (`?mode=ro`), enforces `execution_mode='paper'`, and applies
    zero arbitrary sample-count waiting periods while bounding total impact to ±0.005 (±50 bps).
    """
    cutoff = time.time() if before_epoch is None else float(before_epoch)
    if not math.isfinite(cutoff):
        return 0.0, 0
    paths = [db_paths] if isinstance(db_paths, (str, Path)) else list(db_paths or [])
    sym = _norm_symbol(symbol)
    family = _canonical_family(strategy)
    ctx = live_context if isinstance(live_context, dict) else {}
    live_mtf_state = str(ctx.get("mtf_state") or "").strip()

    verified_sym_rows: list[tuple] = []
    verified_fam_rows: list[tuple] = []
    fallback_sym_rows: list[tuple] = []
    fallback_fam_rows: list[tuple] = []
    seen_verified_sym: set[str] = set()
    seen_verified_fam: set[str] = set()
    seen_fallback_sym: set[str] = set()
    seen_fallback_fam: set[str] = set()
    feature_cols = list(_FEATURE_NEUTRALS.keys())

    for raw_p in paths:
        if not raw_p:
            continue
        p = Path(raw_p)
        if not p.is_file():
            continue
        try:
            conn = sqlite3.connect(f"{p.resolve().as_uri()}?mode=ro", uri=True, timeout=1.0)
        except sqlite3.Error:
            continue
        try:
            tbl = conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='market_role_trade_outcomes'").fetchone()
            if tbl is None:
                continue
            cols = {r[1] for r in conn.execute("PRAGMA table_info(market_role_trade_outcomes)")}
            if not {"execution_mode", "created_at"}.issubset(cols):
                continue
            avail_feats = [f if f in cols else "NULL" for f in feature_cols]
            mtf_col = "mtf_state" if "mtf_state" in cols else "NULL"
            tid_col = "trade_id" if "trade_id" in cols else "CAST(id AS TEXT)"
            sym_col = "symbol" if "symbol" in cols else "''"
            q_all = f"""
                SELECT {tid_col}, {sym_col}, realized_pnl_pct, {mtf_col}, {", ".join(avail_feats)}, created_at
                FROM market_role_trade_outcomes
                WHERE execution_mode = 'paper'
                  AND realized_pnl_pct IS NOT NULL
                  AND ABS(realized_pnl_pct) < 0.50
                  AND (strategy = ? OR strategy LIKE ? || '@%' OR strategy LIKE ? || '_v2%')
                ORDER BY id ASC
            """
            for row in conn.execute(q_all, (family, family, family)):
                tid = str(row[0] or "")
                row_sym = _norm_symbol(str(row[1] or ""))
                # A role row is available at materialization, not its trade's exit.
                # Ignore unknown/naive/future clocks rather than retroactively
                # changing a decision scored during bar catch-up.
                try:
                    receipt = datetime.fromisoformat(str(row[-1]))
                    if receipt.utcoffset() is None or receipt.timestamp() >= cutoff:
                        continue
                except (ValueError, TypeError, OverflowError, OSError):
                    continue
                payload = row[2:-1]
                dedup_key = tid or f"{p}:{len(fallback_fam_rows)}"
                is_verified_paper = tid.startswith("paper-close:")
                if is_verified_paper:
                    if dedup_key not in seen_verified_fam:
                        seen_verified_fam.add(dedup_key)
                        verified_fam_rows.append(payload)
                    if row_sym == sym and dedup_key not in seen_verified_sym:
                        seen_verified_sym.add(dedup_key)
                        verified_sym_rows.append(payload)
                else:
                    if dedup_key not in seen_fallback_fam:
                        seen_fallback_fam.add(dedup_key)
                        fallback_fam_rows.append(payload)
                    if row_sym == sym and dedup_key not in seen_fallback_sym:
                        seen_fallback_sym.add(dedup_key)
                        fallback_sym_rows.append(payload)
        except sqlite3.Error:
            continue
        finally:
            conn.close()

    if verified_sym_rows or verified_fam_rows:
        if verified_sym_rows:
            best_rows = verified_sym_rows
            best_is_symbol_specific = True
        else:
            best_rows = verified_fam_rows
            best_is_symbol_specific = False
    elif fallback_sym_rows:
        best_rows = fallback_sym_rows
        best_is_symbol_specific = True
    else:
        best_rows = fallback_fam_rows
        best_is_symbol_specific = False

    n = len(best_rows)
    if n == 0:
        return 0.0, 0

    pnls = [float(r[0]) for r in best_rows if r[0] is not None and math.isfinite(float(r[0]))]
    if not pnls:
        return 0.0, 0

    pool_weight = 1.0 if best_is_symbol_specific else 0.30
    shrink = pool_weight * (len(pnls) / (len(pnls) + (4.0 if best_is_symbol_specific else 6.0)))
    mean_term = shrink * max(-0.015, min(0.015, float(np.mean(pnls)))) * 0.20

    state_term = 0.0
    if live_mtf_state:
        st_pnls = [float(r[0]) for r in best_rows if r[0] is not None and str(r[1] or "") == live_mtf_state and math.isfinite(float(r[0]))]
        if st_pnls:
            st_shrink = pool_weight * (len(st_pnls) / (len(st_pnls) + 3.0))
            state_term = st_shrink * max(-0.02, min(0.02, float(np.mean(st_pnls)))) * 0.20

    feat_term = 0.0
    if ctx and len(pnls) >= 2:
        f_contribs: list[float] = []
        for idx, feat in enumerate(feature_cols, start=2):
            live_v = ctx.get("live_context_adjustment" if feat == "live_ranking_delta" else feat)
            if live_v is None and feat == "live_ranking_delta":
                live_v = ctx.get("live_ranking_delta")
            if live_v is None:
                continue
            try:
                lv = float(live_v)
            except (TypeError, ValueError):
                continue
            if not math.isfinite(lv):
                continue
            neutral = _FEATURE_NEUTRALS.get(feat, 0.0)
            pairs = [(float(r[idx]) - neutral, float(r[0])) for r in best_rows if r[idx] is not None and r[0] is not None]
            if len(pairs) < 2:
                continue
            xs = np.array([p[0] for p in pairs], dtype=np.float64)
            ys = np.array([p[1] for p in pairs], dtype=np.float64)
            sx, sy = float(np.std(xs)), float(np.std(ys))
            if sx < 1e-10 or sy < 1e-10:
                continue
            corr = float(np.corrcoef(xs, ys)[0, 1])
            if not math.isfinite(corr):
                continue
            z_live = max(-2.0, min(2.0, (lv - neutral) / max(sx, 1e-4)))
            f_shrink = len(pairs) / (len(pairs) + 5.0)
            f_contribs.append(f_shrink * corr * z_live * 0.0008)
        if f_contribs:
            feat_term = float(np.sum(f_contribs))

    total = max(-0.005, min(0.005, mean_term + state_term + feat_term))
    return round(total, 6), len(pnls)


def _to_epoch(raw: Any) -> float:
    if raw is None:
        return 0.0
    if isinstance(raw, (int, float)):
        return float(raw) / 1000.0 if float(raw) > 1e12 else float(raw)
    s = str(raw).strip()
    if not s:
        return 0.0
    try:
        v = float(s)
        return v / 1000.0 if v > 1e12 else v
    except ValueError:
        s = s.replace("Z", "+00:00")
        dt = datetime.fromisoformat(s)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.timestamp()


def _closed_ohlcv_at(conn: sqlite3.Connection, sym_usdt: str, interval: str, bar_sec: int, as_of_ts: float, limit: int) -> list[list[float]]:
    base = sym_usdt.upper().replace("USDT", "")
    variants = (f"{base}-USDT", f"{base}/USDT", f"{base}USDT")
    probe = conn.execute("SELECT ts FROM feature_ohlcv WHERE symbol IN (?,?,?) AND interval=? LIMIT 1", (*variants, interval)).fetchone()
    if probe is None:
        return []
    sample = probe[0]
    if isinstance(sample, (int, float)):
        bound: float | str = float(as_of_ts) * 1000.0 if float(sample) > 1e12 else float(as_of_ts)
    elif "T" in str(sample)[:13]:
        bound = datetime.fromtimestamp(float(as_of_ts), tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.999999Z")
    else:
        bound = datetime.fromtimestamp(float(as_of_ts), tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S.999999")
    rows = conn.execute(
        "SELECT ts, open, high, low, close, volume FROM feature_ohlcv WHERE symbol IN (?,?,?) AND interval=? AND ts<=? ORDER BY ts DESC LIMIT ?",
        (*variants, interval, bound, int(limit) + 4),
    ).fetchall()
    by_ms: dict[int, list[float]] = {}
    for raw_ts, op, hi, lo, cl, vol in rows:
        if isinstance(raw_ts, (int, float)):
            ep = float(raw_ts) / 1000.0 if float(raw_ts) > 1e12 else float(raw_ts)
        else:
            s = str(raw_ts).strip().replace("Z", "+00:00")
            dt = datetime.fromisoformat(s)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            ep = dt.timestamp()
        if ep <= 0.0 or (ep + bar_sec) > float(as_of_ts):
            continue
        ms = round(ep * 1000.0)
        by_ms[ms] = [float(ms), float(op), float(hi), float(lo), float(cl), float(vol or 0.0)]
    return [by_ms[k] for k in sorted(by_ms)][-limit:]


def sync_historical_outcomes_to_role_learner(
    trading_db_path: str,
    paper_db_path: str | None = None,
) -> dict[str, int]:
    """Idempotently sync verified completed broker & paper outcomes into mode-isolated role stats using strictly causal OHLCV."""
    import contextlib
    import math

    from backend.services.market_role_intelligence import (
        _align_candles,
        _beta,
        _pearson_correlation,
        _returns,
        _slope_diff_pct,
        _volatility_score,
        _volume_acceleration,
        classify_integrated_market_intelligence,
    )
    from backend.services.paper_learning_contract import venue_step_size

    if not trading_db_path or not sqlite3:
        return {"broker_synced": 0, "paper_synced": 0}
    _ensure_schema(trading_db_path)
    try:
        with sqlite3.connect(trading_db_path, timeout=5.0) as conn:
            existing = {r[0] for r in conn.execute("SELECT trade_id FROM market_role_trade_outcomes")}
            tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            if "feature_ohlcv" not in tables:
                return {"broker_synced": 0, "paper_synced": 0}

            ohlcv_cache: dict[tuple[str, str, int], list[list[float]]] = {}

            def _series(sym_u: str, iv: str, bsec: int, grid: int, lim: int) -> list[list[float]]:
                k = (sym_u, iv, grid)
                if k not in ohlcv_cache:
                    ohlcv_cache[k] = _closed_ohlcv_at(conn, sym_u, iv, bsec, float(grid), lim)
                return ohlcv_cache[k]

            def _causal_ctx_json(sym_u: str, entry_ts: float) -> tuple[str | None, str]:
                grid = int(math.floor(float(entry_ts) / 900.0) * 900)
                btc_1h = _series("BTCUSDT", "1h", 3600, grid, 80)
                sym_1h = btc_1h if sym_u == "BTCUSDT" else _series(sym_u, "1h", 3600, grid, 80)
                if len(sym_1h) < 12 or len(btc_1h) < 12:
                    return None, "unknown"
                btc_4h = _series("BTCUSDT", "4h", 14400, grid, 30)
                sym_4h = btc_4h if sym_u == "BTCUSDT" else _series(sym_u, "4h", 14400, grid, 30)
                sym_15m = _series(sym_u, "15m", 900, grid, 28)
                btc_1d = _series("BTCUSDT", "1d", 86400, grid, 25)
                sym_1d = btc_1d if sym_u == "BTCUSDT" else _series(sym_u, "1d", 86400, grid, 25)
                is_btc = sym_u == "BTCUSDT"
                rs_1h = 0.0 if is_btc else (_slope_diff_pct(sym_1h, btc_1h, lookback=1) or 0.0)
                rs_4h = 0.0 if is_btc else ((_slope_diff_pct(sym_4h, btc_4h, lookback=1) if sym_4h and btc_4h else None) or (_slope_diff_pct(sym_1h, btc_1h, lookback=4) or 0.0))
                if is_btc:
                    corr, beta = 1.0, 1.0
                else:
                    s_al, b_al = _align_candles(sym_1h, btc_1h)
                    na = min(len(s_al), len(b_al), 48)
                    if na >= 10:
                        sr = _returns(np.array([float(r[4]) for r in s_al[-na:]], dtype=np.float64))
                        br = _returns(np.array([float(r[4]) for r in b_al[-na:]], dtype=np.float64))
                        nr = min(len(sr), len(br))
                        corr = _pearson_correlation(sr[-nr:], br[-nr:]) if nr >= 10 else None
                        beta = _beta(sr[-nr:], br[-nr:]) if nr >= 10 else None
                    else:
                        corr, beta = None, None
                vol_sc = _volatility_score(sym_1h)
                v24 = sum(r[4] * r[5] for r in sym_1h[-24:])
                v2 = sum(r[4] * r[5] for r in sym_1h[-2:])
                vac = _volume_acceleration(v2, (v24 / 12.0) if v24 > 0 else 0.0)
                above_4h = 0
                r24s = []
                for usym in ("BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT"):
                    u1 = _series(usym, "1h", 3600, grid, 30)
                    if len(u1) >= 5 and u1[-1][4] > u1[-5][4]:
                        above_4h += 1
                    if len(u1) >= 25 and u1[-25][4] > 0:
                        r24s.append(u1[-1][4] / u1[-25][4] - 1.0)
                intel = classify_integrated_market_intelligence(
                    is_btc=is_btc,
                    sym_rows_1h=sym_1h,
                    btc_rows_1h=btc_1h,
                    sym_rows_4h=sym_4h,
                    btc_rows_4h=btc_4h,
                    sym_rows_15m=sym_15m,
                    sym_rows_1d=sym_1d,
                    btc_rows_1d=btc_1d,
                    rs_short_1h=rs_1h,
                    rs_medium_4h=rs_4h,
                    volume_accel=vac,
                    universe_breadth_4h=above_4h / 4.0,
                    broad_24h_change_pct=float(np.mean(r24s)) if r24s else None,
                    order_flow_imbalance=None,
                    sentiment_score=None,
                )
                snap = {
                    "rs_short_1h": rs_1h,
                    "rs_medium_4h": rs_4h,
                    "momentum_score": None,
                    "volatility_score": vol_sc,
                    "volume_accel": vac,
                    "btc_correlation": corr,
                    "btc_beta": beta,
                    "catalyst_score": None,
                    "live_context_adjustment": None,
                    **intel,
                }
                return json.dumps(snap), str(intel.get("mtf_state") or "unknown")

            broker_synced = 0
            if {"live_exchange_fills", "strategy_order_intents", "trade_learning_outcomes"} <= tables:
                b_rows = conn.execute(
                    """
                    SELECT b.mystic_trade_id, b.symbol, i.engine_id, i.setup,
                           MIN(COALESCE(b.event_ts_submitted, b.event_ts_exchange)) AS entry_ts,
                           MAX(s.event_ts_exchange) AS exit_ts,
                           SUM(o.net_profit_usd) AS net_usd,
                           SUM(o.quantity * o.entry_price) AS basis_usd
                    FROM (SELECT DISTINCT mystic_trade_id, symbol, client_order_id, event_ts_submitted, event_ts_exchange FROM live_exchange_fills WHERE side='BUY') b
                    JOIN strategy_order_intents i ON i.trade_id = b.mystic_trade_id AND i.side = 'BUY'
                    JOIN (SELECT DISTINCT mystic_trade_id, exchange_order_id, event_ts_exchange FROM live_exchange_fills WHERE side='SELL' AND exchange_order_id IS NOT NULL) s
                      ON s.mystic_trade_id = b.mystic_trade_id
                    JOIN trade_learning_outcomes o
                      ON o.event_key = 'live-close:' || s.exchange_order_id
                     AND o.mode = 'live' AND COALESCE(o.manual_sell_flag, 0) = 0 AND COALESCE(o.realized_profit_unknown, 0) = 0
                    GROUP BY b.mystic_trade_id
                    """
                ).fetchall()
                for b_id, raw_sym, eng_id, _setup, entry_ts, exit_ts, net_usd, basis_usd in b_rows:
                    tid = f"broker-close:{b_id}"
                    ent_ep = _to_epoch(entry_ts)
                    ext_ep = _to_epoch(exit_ts) or ent_ep
                    if tid in existing or ent_ep <= 0 or not basis_usd or float(basis_usd) <= 0:
                        continue
                    sym_u = _norm_symbol(raw_sym)
                    ctx_json, reg = _causal_ctx_json(sym_u, ent_ep)
                    if ctx_json is None:
                        continue
                    strat = "scalp" if "SCALP" in str(eng_id or "").upper() else "day"
                    record_trade_outcome(
                        trading_db_path,
                        trade_id=tid,
                        buy_trade_id=str(b_id),
                        symbol=sym_u,
                        strategy=strat,
                        realized_pnl_pct=float(net_usd) / float(basis_usd),
                        hold_seconds=max(0, round(ext_ep - ent_ep)),
                        exit_reason="BROKER_VERIFIED_CLOSE",
                        mfe_pct=None,
                        mae_pct=None,
                        market_regime=reg,
                        context_snapshot_json=ctx_json,
                        execution_mode="broker",
                    )
                    existing.add(tid)
                    broker_synced += 1

            paper_synced = 0
            if paper_db_path and Path(paper_db_path).is_file():
                with contextlib.closing(sqlite3.connect(f"file:{paper_db_path}?mode=ro", uri=True, timeout=3.0)) as pconn:
                    ptables = {r[0] for r in pconn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
                    if {"paper_trades", "paper_positions"} <= ptables:
                        rem_map = {r[0]: (int(r[1] or 0), float(r[2] or 0.0), str(r[3] or "")) for r in pconn.execute("SELECT opportunity, dust, quantity, exit_reason FROM paper_positions")}
                        by_opp: dict[str, list[tuple]] = {}
                        trade_cols = {r[1] for r in pconn.execute("PRAGMA table_info(paper_trades)")}
                        sha_sql = ", code_sha" if "code_sha" in trade_cols else ", NULL"
                        from backend.services.verified_paper_execution import current_paper_code_sha

                        current_sha = current_paper_code_sha()
                        for leg in pconn.execute(f"SELECT opportunity, side, quantity, price, fee, filled, pnl, engine_id, symbol, exit_reason{sha_sql} FROM paper_trades ORDER BY filled, id"):
                            by_opp.setdefault(str(leg[0]), []).append(tuple(leg))
                        for opp, legs in by_opp.items():
                            tid = f"paper-close:{opp}"
                            if tid in existing or len(legs) < 2 or legs[0][1] != "BUY":
                                continue
                            buy_sha = str(legs[0][10] or "") if len(legs[0]) > 10 else ""
                            if buy_sha != current_sha:
                                continue
                            rem = rem_map.get(opp)
                            sym_u = _norm_symbol(legs[0][8])
                            sold_qty = sum(float(x[2]) for x in legs[1:] if x[1] == "SELL")
                            if rem is not None:
                                is_dust, rqty, rexit = rem
                                if not (is_dust and rexit and rqty <= venue_step_size(sym_u) * 1.01):
                                    continue
                            full_basis = float(legs[0][2]) * float(legs[0][3]) + float(legs[0][4])
                            if full_basis <= 0 or sold_qty <= 0:
                                continue
                            basis = full_basis * (sold_qty / float(legs[0][2]))
                            net = sum(float(x[6] or 0.0) for x in legs[1:] if x[1] == "SELL")
                            entry_ts = _to_epoch(legs[0][5])
                            exit_ts = _to_epoch(legs[-1][5]) or entry_ts
                            if entry_ts <= 0:
                                continue
                            ctx_json, reg = _causal_ctx_json(sym_u, entry_ts)
                            if ctx_json is None:
                                continue
                            strat = "scalp" if "SCALP" in str(legs[0][7] or "").upper() else "day"
                            mfe_v = None
                            mae_v = None
                            if "paper_position_state" in ptables:
                                st_r = pconn.execute("SELECT mfe, mae FROM paper_position_state WHERE opportunity=?", (opp,)).fetchone()
                                if st_r is not None:
                                    mfe_v = float(st_r[0]) if st_r[0] is not None else None
                                    mae_v = float(st_r[1]) if st_r[1] is not None else None
                            record_trade_outcome(
                                trading_db_path,
                                trade_id=tid,
                                buy_trade_id=opp,
                                symbol=sym_u,
                                strategy=strat,
                                realized_pnl_pct=net / basis,
                                hold_seconds=max(0, round(exit_ts - entry_ts)),
                                exit_reason=str(legs[-1][9] or "PAPER_VERIFIED_CLOSE"),
                                mfe_pct=mfe_v,
                                mae_pct=mae_v,
                                market_regime=reg,
                                context_snapshot_json=ctx_json,
                                execution_mode="paper",
                            )
                            existing.add(tid)
                            paper_synced += 1
            return {"broker_synced": broker_synced, "paper_synced": paper_synced}
    except Exception as exc:
        logger.debug("sync_historical_outcomes_to_role_learner skipped: %s", exc)
        return {"broker_synced": 0, "paper_synced": 0}


__all__ = [
    "CONFIDENCE_FULL_SAMPLES",
    "MIN_OUTCOME_SAMPLES",
    "LearningStats",
    "get_active_paper_role_adjustment",
    "get_learned_adjustment",
    "get_learning_stats",
    "record_trade_outcome",
    "sync_historical_outcomes_to_role_learner",
]
