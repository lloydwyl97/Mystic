"""Durable diagnostic ledger for research predictions.

Predictions are immutable after submission. Outcomes are filled later, and
only after the outcome time is at or after the decision time. This module
refuses the trading database. The portfolio engine does not read the ledger.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

MODEL_VERSION = "research_ridge_continuous_v1"
AUTHORITY = "DIAGNOSTIC_ONLY"
DEFAULT_PATH = Path("/home/mystic/mystic_research/prediction_ledger.db")
TRADING_DB_NAME = "mystic_trading.db"

# Frozen before the 2026-12-01 prospective window. Do not retune on that window.
FROZEN_SPEC: dict[str, Any] = {
    "model_version": MODEL_VERSION,
    "features": (
        "b5",
        "b15",
        "b60",
        "a5",
        "a15",
        "a60",
        "accel",
        "persist",
        "relvol",
        "vol30",
        "range",
        "rs5",
        "rs15",
    ),
    "ridge_lambda": 10.0,
    "min_train": 25,
    "purge": "training outcome end_t <= decision time",
    "training_cost_bps": 6.6,
    "frozen_before_utc": "2026-11-30T17:20:00+00:00",
}

MODEL_DIGEST = hashlib.sha256(
    json.dumps(
        {k: list(v) if isinstance(v, tuple) else v for k, v in sorted(FROZEN_SPEC.items())},
        sort_keys=True,
        separators=(",", ":"),
    ).encode()
).hexdigest()[:32]

_PREDICTION_FIELDS = (
    "original_decision_id",
    "model_digest",
    "features_json",
    "capture_latency_sec",
    "capture_timing_class",
    "order_submitted_at_utc",
    "order_filled_at_utc",
    "predicted_net",
    "p_converge",
    "p_reversal",
    "p_persist",
    "p_positive_net",
    "predicted_gross",
    "predicted_mae",
    "fixed_forecast",
    "adaptive_ewma_net",
    "feature_asof_utc",
    "feature_availability",
    "execution_provenance",
    "population",
    "model_version",
    "strategy",
    "symbol",
    "decision_time_utc",
    "authority",
)

_MIGRATION_COLUMNS: tuple[tuple[str, str], ...] = (
    ("original_decision_id", "TEXT"),
    ("model_digest", "TEXT"),
    ("features_json", "TEXT"),
    ("capture_latency_sec", "REAL"),
    ("capture_timing_class", "TEXT"),
    ("order_submitted_at_utc", "TEXT"),
    ("order_filled_at_utc", "TEXT"),
    ("adaptive_ewma_net", "REAL"),
    ("resolved_execution_provenance", "TEXT"),
    ("resolved_trade_id", "TEXT"),
    ("resolved_exit_reason", "TEXT"),
    ("resolved_fees_usd", "REAL"),
    ("resolved_dust_qty", "REAL"),
    ("resolved_partial_fill", "INTEGER"),
    ("realized_btc_return", "REAL"),
    ("realized_hold_min", "REAL"),
    ("realized_mfe", "REAL"),
    ("realized_mfe_min", "REAL"),
    ("realized_mfe_timing_source", "TEXT"),
    ("realized_mae_min", "REAL"),
    ("realized_first_pos_min", "REAL"),
    ("realized_alloc_frac", "REAL"),
    ("realized_profit_per_cap_min", "REAL"),
    ("realized_return_per_dollar_min", "REAL"),
    ("realized_usd_per_pos_min", "REAL"),
    ("realized_account_ret_per_eq_min", "REAL"),
)


class LedgerError(Exception):
    pass


def _utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


def _parse_utc(ts: str) -> datetime:
    dt = datetime.fromisoformat(str(ts).replace("Z", "+00:00"))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def prediction_id(model_version: str, strategy: str, symbol: str, decision_time_utc: str) -> str:
    raw = f"{model_version}|{strategy}|{symbol}|{decision_time_utc}".encode()
    return hashlib.sha256(raw).hexdigest()[:32]


def feature_availability(
    first_available_at: str | None,
    observed: bool,
    *,
    first_finalized_at: str | None = None,
    decision_time_utc: str | None = None,
    last_revised_at: str | None = None,
) -> str:
    """Classify order-flow / external feature availability without inventing timestamps."""
    if not observed:
        return "ABSENT"
    if first_finalized_at and decision_time_utc:
        fin_dt = _parse_utc(first_finalized_at)
        dec_dt = _parse_utc(decision_time_utc)
        if fin_dt <= dec_dt:
            if last_revised_at and _parse_utc(last_revised_at) > dec_dt:
                return "FINALIZED_REVISED_AFTER_DECISION"
            return "VERIFIED_FINALIZED_BEFORE_DECISION"
        if first_available_at and _parse_utc(first_available_at) <= dec_dt:
            return "PARTIAL_ONLY_AT_DECISION_FINALIZED_LATER"
        return "FINALIZED_AFTER_DECISION"
    if first_available_at is None:
        return "HISTORICAL_FIRST_AVAILABILITY_UNVERIFIED"
    if decision_time_utc and _parse_utc(first_available_at) > _parse_utc(decision_time_utc):
        return "AVAILABLE_AFTER_DECISION"
    return "VERIFIED_FIRST_AVAILABILITY"


def assert_research_path(path: Path) -> Path:
    resolved = path.expanduser().resolve()
    if resolved.name == TRADING_DB_NAME or resolved.parts[-2:] == ("mystic", "mystic_trading.db"):
        raise LedgerError(f"refusing trading database: {resolved}")
    return resolved


def connect(path: Path | None = None) -> sqlite3.Connection:
    target = assert_research_path(Path(path) if path is not None else DEFAULT_PATH)
    target.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(target, timeout=15.0)
    conn.row_factory = sqlite3.Row
    conn.executescript(_TABLE_SQL)
    existing = {row[1] for row in conn.execute("PRAGMA table_info(research_predictions)")}
    for col, col_type in _MIGRATION_COLUMNS:
        if col not in existing:
            conn.execute(f"ALTER TABLE research_predictions ADD COLUMN {col} {col_def(col_type)}")
    conn.executescript(_TRIGGER_SQL)
    conn.commit()
    return conn


def col_def(raw: str) -> str:
    return raw


def _serialize_features(raw: Any) -> str:
    if raw is None:
        return "{}"
    if isinstance(raw, str):
        parsed = json.loads(raw) if raw.strip() else {}
        return json.dumps(parsed, sort_keys=True, separators=(",", ":"))
    if isinstance(raw, dict):
        return json.dumps(raw, sort_keys=True, separators=(",", ":"))
    raise LedgerError("features_json must be a mapping or JSON string")


def submit(conn: sqlite3.Connection, row: dict[str, Any]) -> str:
    """Insert one prediction. A second submit of the same decision is a no-op."""
    required = (
        "strategy",
        "symbol",
        "decision_time_utc",
        "model_version",
        "feature_asof_utc",
        "feature_availability",
        "execution_provenance",
        "population",
    )
    missing = [k for k in required if not row.get(k)]
    if missing:
        raise LedgerError(f"missing {missing}")
    if row["model_version"] != MODEL_VERSION:
        raise LedgerError("model version is not the frozen research model")
    dec_dt = _parse_utc(str(row["decision_time_utc"]))
    submitted_at = str(row.get("submitted_at_utc") or _utcnow())
    sub_dt = _parse_utc(submitted_at)
    pid = prediction_id(row["model_version"], row["strategy"], row["symbol"], row["decision_time_utc"])
    existing = conn.execute("SELECT 1 FROM research_predictions WHERE prediction_id=?", (pid,)).fetchone()
    if existing is not None:
        return "duplicate"
    features_payload = _serialize_features(row.get("features_json"))
    digest = str(row.get("model_digest") or MODEL_DIGEST)
    decision_id = str(row.get("original_decision_id") or pid)
    latency_sec = float(row["capture_latency_sec"]) if row.get("capture_latency_sec") is not None else max(0.0, (sub_dt - dec_dt).total_seconds())
    timing_class = str(row.get("capture_timing_class") or "GENUINE_PRE_EXECUTION_FORECAST")
    conn.execute(
        """
        INSERT INTO research_predictions (
            prediction_id, original_decision_id, population, model_version, model_digest,
            strategy, symbol, decision_time_utc, submitted_at_utc,
            capture_latency_sec, capture_timing_class,
            order_submitted_at_utc, order_filled_at_utc,
            feature_asof_utc, feature_availability, features_json,
            predicted_net, p_converge, p_reversal, p_persist, p_positive_net,
            predicted_gross, predicted_mae, fixed_forecast, adaptive_ewma_net,
            outcome_status, execution_provenance, authority
        ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
        """,
        (
            pid,
            decision_id,
            row["population"],
            row["model_version"],
            digest,
            row["strategy"],
            row["symbol"],
            row["decision_time_utc"],
            submitted_at,
            latency_sec,
            timing_class,
            row.get("order_submitted_at_utc"),
            row.get("order_filled_at_utc"),
            row["feature_asof_utc"],
            row["feature_availability"],
            features_payload,
            row.get("predicted_net"),
            row.get("p_converge"),
            row.get("p_reversal"),
            row.get("p_persist"),
            row.get("p_positive_net"),
            row.get("predicted_gross"),
            row.get("predicted_mae"),
            row.get("fixed_forecast"),
            row.get("adaptive_ewma_net"),
            "PENDING",
            row["execution_provenance"],
            AUTHORITY,
        ),
    )
    conn.commit()
    return "inserted"


def resolve(conn: sqlite3.Connection, prediction_key: str, outcome: dict[str, Any]) -> str:
    """Fill a pending outcome. Refuses an outcome time before the decision."""
    row = conn.execute("SELECT * FROM research_predictions WHERE prediction_id=?", (prediction_key,)).fetchone()
    if row is None:
        raise LedgerError("unknown prediction")
    if row["outcome_status"] != "PENDING":
        raise LedgerError("outcome already resolved")
    outcome_time = outcome.get("outcome_time_utc")
    if not outcome_time:
        raise LedgerError("missing outcome_time_utc")
    if _parse_utc(str(outcome_time)) < _parse_utc(str(row["decision_time_utc"])):
        raise LedgerError("outcome time is before the decision")
    before = conn.execute(
        "SELECT predicted_net, p_converge, p_reversal, fixed_forecast, features_json, model_digest, capture_timing_class FROM research_predictions WHERE prediction_id=?",
        (prediction_key,),
    ).fetchone()
    resolved_prov = str(outcome.get("resolved_execution_provenance") or row["execution_provenance"])
    conn.execute(
        """
        UPDATE research_predictions
        SET outcome_status='RESOLVED',
            outcome_resolved_at_utc=?,
            realized_net=?,
            realized_gross=?,
            realized_converge=?,
            realized_reversal=?,
            realized_mae=?,
            realized_btc_return=?,
            resolved_execution_provenance=?,
            resolved_trade_id=?,
            resolved_exit_reason=?,
            resolved_fees_usd=?,
            resolved_dust_qty=?,
            resolved_partial_fill=?,
            realized_hold_min=?,
            realized_mfe=?,
            realized_mfe_min=?,
            realized_mfe_timing_source=?,
            realized_mae_min=?,
            realized_first_pos_min=?,
            realized_alloc_frac=?,
            realized_profit_per_cap_min=?,
            realized_return_per_dollar_min=?,
            realized_usd_per_pos_min=?,
            realized_account_ret_per_eq_min=?
        WHERE prediction_id=? AND outcome_status='PENDING'
        """,
        (
            str(outcome_time),
            outcome.get("realized_net"),
            outcome.get("realized_gross"),
            outcome.get("realized_converge"),
            outcome.get("realized_reversal"),
            outcome.get("realized_mae"),
            outcome.get("realized_btc_return"),
            resolved_prov,
            outcome.get("resolved_trade_id"),
            outcome.get("resolved_exit_reason"),
            outcome.get("resolved_fees_usd"),
            outcome.get("resolved_dust_qty"),
            outcome.get("resolved_partial_fill"),
            outcome.get("realized_hold_min"),
            outcome.get("realized_mfe"),
            outcome.get("realized_mfe_min"),
            outcome.get("realized_mfe_timing_source"),
            outcome.get("realized_mae_min"),
            outcome.get("realized_first_pos_min"),
            outcome.get("realized_alloc_frac"),
            outcome.get("realized_profit_per_cap_min"),
            outcome.get("realized_return_per_dollar_min"),
            outcome.get("realized_usd_per_pos_min"),
            outcome.get("realized_account_ret_per_eq_min"),
            prediction_key,
        ),
    )
    conn.commit()
    after = conn.execute(
        "SELECT predicted_net, p_converge, p_reversal, fixed_forecast, features_json, model_digest, capture_timing_class, outcome_status FROM research_predictions WHERE prediction_id=?",
        (prediction_key,),
    ).fetchone()
    if tuple(before) != tuple(after)[:7]:
        raise LedgerError("prediction changed during resolution")
    return "resolved"


def record_collector_heartbeat(conn: sqlite3.Connection, state: dict[str, Any]) -> None:
    """Persist collector liveness, error counts, and last resolution timestamps."""
    conn.execute(
        """
        INSERT INTO collector_heartbeat (
            id, last_run_at_utc, last_success_at_utc, last_resolution_at_utc,
            last_status, consecutive_failures, total_runs, total_failures, last_error
        ) VALUES (1, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(id) DO UPDATE SET
            last_run_at_utc=excluded.last_run_at_utc,
            last_success_at_utc=COALESCE(excluded.last_success_at_utc, collector_heartbeat.last_success_at_utc),
            last_resolution_at_utc=COALESCE(excluded.last_resolution_at_utc, collector_heartbeat.last_resolution_at_utc),
            last_status=excluded.last_status,
            consecutive_failures=excluded.consecutive_failures,
            total_runs=collector_heartbeat.total_runs + 1,
            total_failures=collector_heartbeat.total_failures + excluded.total_failures,
            last_error=excluded.last_error
        """,
        (
            str(state.get("last_run_at_utc") or _utcnow()),
            state.get("last_success_at_utc"),
            state.get("last_resolution_at_utc"),
            str(state.get("last_status") or "OK"),
            int(state.get("consecutive_failures") or 0),
            1,
            int(state.get("failure_inc") or 0),
            state.get("last_error"),
        ),
    )
    conn.commit()


_IMMUTABLE_COLUMNS = (*_PREDICTION_FIELDS, "prediction_id", "submitted_at_utc")
_IMMUTABLE_SQL = " OR ".join(f"OLD.{name} IS NOT NEW.{name}" for name in _IMMUTABLE_COLUMNS)

_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS research_predictions (
    prediction_id TEXT PRIMARY KEY,
    original_decision_id TEXT,
    population TEXT NOT NULL,
    model_version TEXT NOT NULL,
    model_digest TEXT,
    strategy TEXT NOT NULL,
    symbol TEXT NOT NULL,
    decision_time_utc TEXT NOT NULL,
    submitted_at_utc TEXT NOT NULL,
    capture_latency_sec REAL,
    capture_timing_class TEXT,
    order_submitted_at_utc TEXT,
    order_filled_at_utc TEXT,
    feature_asof_utc TEXT NOT NULL,
    feature_availability TEXT NOT NULL,
    features_json TEXT,
    predicted_net REAL,
    p_converge REAL,
    p_reversal REAL,
    p_persist REAL,
    p_positive_net REAL,
    predicted_gross REAL,
    predicted_mae REAL,
    fixed_forecast REAL,
    adaptive_ewma_net REAL,
    outcome_status TEXT NOT NULL,
    outcome_resolved_at_utc TEXT,
    realized_net REAL,
    realized_gross REAL,
    realized_converge INTEGER,
    realized_reversal INTEGER,
    realized_mae REAL,
    realized_btc_return REAL,
    resolved_execution_provenance TEXT,
    resolved_trade_id TEXT,
    resolved_exit_reason TEXT,
    resolved_fees_usd REAL,
    resolved_dust_qty REAL,
    resolved_partial_fill INTEGER,
    realized_hold_min REAL,
    realized_mfe REAL,
    realized_mfe_min REAL,
    realized_mfe_timing_source TEXT,
    realized_mae_min REAL,
    realized_first_pos_min REAL,
    realized_alloc_frac REAL,
    realized_profit_per_cap_min REAL,
    realized_return_per_dollar_min REAL,
    realized_usd_per_pos_min REAL,
    realized_account_ret_per_eq_min REAL,
    execution_provenance TEXT NOT NULL,
    authority TEXT NOT NULL,
    UNIQUE(model_version, strategy, symbol, decision_time_utc)
);
CREATE TABLE IF NOT EXISTS collector_heartbeat (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    last_run_at_utc TEXT NOT NULL,
    last_success_at_utc TEXT,
    last_resolution_at_utc TEXT,
    last_status TEXT NOT NULL,
    consecutive_failures INTEGER NOT NULL DEFAULT 0,
    total_runs INTEGER NOT NULL DEFAULT 0,
    total_failures INTEGER NOT NULL DEFAULT 0,
    last_error TEXT
);
"""

_TRIGGER_SQL = f"""
DROP TRIGGER IF EXISTS research_predictions_immutable;
DROP TRIGGER IF EXISTS research_predictions_outcome_once;
CREATE TRIGGER research_predictions_immutable
BEFORE UPDATE ON research_predictions
FOR EACH ROW
WHEN {_IMMUTABLE_SQL}
BEGIN
    SELECT RAISE(ABORT, 'prediction immutable');
END;
CREATE TRIGGER research_predictions_outcome_once
BEFORE UPDATE ON research_predictions
FOR EACH ROW
WHEN OLD.outcome_status != 'PENDING'
 AND (
    OLD.outcome_status IS NOT NEW.outcome_status
    OR OLD.outcome_resolved_at_utc IS NOT NEW.outcome_resolved_at_utc
    OR OLD.realized_net IS NOT NEW.realized_net
    OR OLD.realized_gross IS NOT NEW.realized_gross
    OR OLD.realized_converge IS NOT NEW.realized_converge
    OR OLD.realized_reversal IS NOT NEW.realized_reversal
    OR OLD.realized_mae IS NOT NEW.realized_mae
    OR OLD.realized_btc_return IS NOT NEW.realized_btc_return
    OR OLD.resolved_execution_provenance IS NOT NEW.resolved_execution_provenance
    OR OLD.resolved_trade_id IS NOT NEW.resolved_trade_id
    OR OLD.resolved_exit_reason IS NOT NEW.resolved_exit_reason
    OR OLD.resolved_fees_usd IS NOT NEW.resolved_fees_usd
    OR OLD.resolved_dust_qty IS NOT NEW.resolved_dust_qty
    OR OLD.resolved_partial_fill IS NOT NEW.resolved_partial_fill
    OR OLD.realized_hold_min IS NOT NEW.realized_hold_min
    OR OLD.realized_mfe IS NOT NEW.realized_mfe
    OR OLD.realized_mfe_min IS NOT NEW.realized_mfe_min
    OR OLD.realized_mae_min IS NOT NEW.realized_mae_min
    OR OLD.realized_first_pos_min IS NOT NEW.realized_first_pos_min
    OR OLD.realized_profit_per_cap_min IS NOT NEW.realized_profit_per_cap_min
    OR OLD.realized_return_per_dollar_min IS NOT NEW.realized_return_per_dollar_min
    OR OLD.realized_usd_per_pos_min IS NOT NEW.realized_usd_per_pos_min
    OR OLD.realized_account_ret_per_eq_min IS NOT NEW.realized_account_ret_per_eq_min
 )
BEGIN
    SELECT RAISE(ABORT, 'outcome already resolved');
END;
"""
