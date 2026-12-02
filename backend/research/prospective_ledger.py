"""Durable diagnostic ledger for research predictions.

Predictions are immutable after submission. Outcomes are filled later, and
only after the outcome time is at or after the decision time. Append-only
attribution corrections supersede erroneous post-hoc attributions for
analytical readers without mutating the original immutable prediction row.
This module refuses the trading database. The portfolio engine does not read
the ledger.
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
    "opportunity_id",
    "intent_id",
    "client_order_id",
    "exchange_order_id",
    "model_digest",
    "features_json",
    "event_emitted_at_utc",
    "spool_persisted_at_utc",
    "forecast_calculated_at_utc",
    "capture_latency_sec",
    "capture_timing_class",
    "forecast_timing_class",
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
    ("opportunity_id", "TEXT"),
    ("intent_id", "TEXT"),
    ("client_order_id", "TEXT"),
    ("exchange_order_id", "TEXT"),
    ("model_digest", "TEXT"),
    ("features_json", "TEXT"),
    ("event_emitted_at_utc", "TEXT"),
    ("spool_persisted_at_utc", "TEXT"),
    ("forecast_calculated_at_utc", "TEXT"),
    ("capture_latency_sec", "REAL"),
    ("capture_timing_class", "TEXT"),
    ("forecast_timing_class", "TEXT"),
    ("order_submitted_at_utc", "TEXT"),
    ("order_filled_at_utc", "TEXT"),
    ("adaptive_ewma_net", "REAL"),
    ("resolved_execution_provenance", "TEXT"),
    ("resolved_trade_id", "TEXT"),
    ("resolved_buy_trade_id", "TEXT"),
    ("resolved_buy_order_id", "TEXT"),
    ("resolved_sell_order_id", "TEXT"),
    ("resolved_order_submitted_at_utc", "TEXT"),
    ("resolved_order_filled_at_utc", "TEXT"),
    ("resolved_forecast_timing_class", "TEXT"),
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


def correction_id(prediction_key: str, correction_type: str, reason: str) -> str:
    raw = f"{prediction_key}|{correction_type}|{reason}".encode()
    return hashlib.sha256(raw).hexdigest()[:32]


def classify_forecast_timing(
    *,
    forecast_calculated_at_utc: str,
    event_emitted_at_utc: str | None = None,
    order_submitted_at_utc: str | None = None,
    order_filled_at_utc: str | None = None,
    execution_provenance: str = "PROSPECTIVE_ELIGIBLE_AT_DECISION",
    resolved_execution_provenance: str | None = None,
    legacy_capture_override: str | None = None,
) -> tuple[str, str]:
    """Classify capture & forecast timing strictly against order submission and fill.

    Crucial causality rule:
    - Even if ``event_emitted_at_utc <= order_submitted_at_utc`` (decision inputs captured
      before order submission), if ``forecast_calculated_at_utc >= earliest(order_submitted_at_utc,
      order_filled_at_utc)``, the forecast did NOT exist before submission and MUST be
      classified as ``CAUSAL_RECONSTRUCTION_POST_SUBMISSION`` (never ``GENUINE_PRE_EXECUTION_FORECAST``).
    - ``forecast_timing_class`` ONLY reports ``GENUINE_PRE_EXECUTION_FORECAST`` when an
      executed/submitted order timestamp exists and ``forecast_calculated_at_utc`` is strictly
      earlier than both submission and fill.
    """
    fc_dt = _parse_utc(forecast_calculated_at_utc)
    exec_dts = [_parse_utc(ts) for ts in (order_submitted_at_utc, order_filled_at_utc) if ts]
    if exec_dts:
        earliest_exec = min(exec_dts)
        if fc_dt < earliest_exec:
            return "GENUINE_PRE_EXECUTION_FORECAST", "GENUINE_PRE_EXECUTION_FORECAST"
        if event_emitted_at_utc and _parse_utc(event_emitted_at_utc) <= earliest_exec:
            return "CAUSAL_RECONSTRUCTION_POST_SUBMISSION", "CAUSAL_RECONSTRUCTION_POST_SUBMISSION"
        return "DELAYED_DECISION_RECONSTRUCTION_POST_EXECUTION", "DELAYED_DECISION_RECONSTRUCTION_POST_EXECUTION"

    prov = str(execution_provenance or "")
    res_prov = str(resolved_execution_provenance or "")
    cap_cls = str(legacy_capture_override or "GENUINE_PRE_EXECUTION_FORECAST")
    if res_prov == "UNFUNDED_COUNTERFACTUAL" or prov.startswith("PROSPECTIVE_BLOCKED_"):
        return cap_cls, "COUNTERFACTUAL_NO_ORDER_SUBMITTED"
    return cap_cls, "PRE_SUBMISSION_NO_ORDER_YET"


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
    conn.executescript(_EFFECTIVE_VIEW_SQL)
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


def submit(conn: sqlite3.Connection, row: dict[str, Any], *, commit: bool = True) -> str:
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
    forecast_calc_at = str(row.get("forecast_calculated_at_utc") or submitted_at)
    sub_dt = _parse_utc(forecast_calc_at)
    pid = prediction_id(row["model_version"], row["strategy"], row["symbol"], row["decision_time_utc"])
    existing = conn.execute("SELECT 1 FROM research_predictions WHERE prediction_id=?", (pid,)).fetchone()
    if existing is not None:
        return "duplicate"
    features_payload = _serialize_features(row.get("features_json"))
    digest = str(row.get("model_digest") or MODEL_DIGEST)
    decision_id = str(row.get("original_decision_id") or pid)
    latency_sec = float(row["capture_latency_sec"]) if row.get("capture_latency_sec") is not None else max(0.0, (sub_dt - dec_dt).total_seconds())
    emitted_at = str(row["event_emitted_at_utc"]) if row.get("event_emitted_at_utc") else None
    persisted_at = str(row["spool_persisted_at_utc"]) if row.get("spool_persisted_at_utc") else None
    ord_sub_at = str(row["order_submitted_at_utc"]) if row.get("order_submitted_at_utc") else None
    ord_fill_at = str(row["order_filled_at_utc"]) if row.get("order_filled_at_utc") else None

    computed_cap_cls, computed_fc_cls = classify_forecast_timing(
        forecast_calculated_at_utc=forecast_calc_at,
        event_emitted_at_utc=emitted_at,
        order_submitted_at_utc=ord_sub_at,
        order_filled_at_utc=ord_fill_at,
        execution_provenance=str(row["execution_provenance"]),
        legacy_capture_override=(str(row["capture_timing_class"]) if row.get("capture_timing_class") else None),
    )
    # Never allow an explicit override to falsely claim GENUINE_PRE_EXECUTION_FORECAST
    # when order submission or fill preceded forecast calculation.
    if computed_fc_cls in ("CAUSAL_RECONSTRUCTION_POST_SUBMISSION", "DELAYED_DECISION_RECONSTRUCTION_POST_EXECUTION"):
        timing_class = computed_cap_cls
        fc_timing_class = computed_fc_cls
    else:
        timing_class = str(row.get("capture_timing_class") or computed_cap_cls)
        fc_timing_class = str(row.get("forecast_timing_class") or computed_fc_cls)

    conn.execute(
        """
        INSERT INTO research_predictions (
            prediction_id, original_decision_id, opportunity_id, intent_id,
            client_order_id, exchange_order_id,
            population, model_version, model_digest,
            strategy, symbol, decision_time_utc, submitted_at_utc,
            event_emitted_at_utc, spool_persisted_at_utc, forecast_calculated_at_utc,
            capture_latency_sec, capture_timing_class, forecast_timing_class,
            order_submitted_at_utc, order_filled_at_utc,
            feature_asof_utc, feature_availability, features_json,
            predicted_net, p_converge, p_reversal, p_persist, p_positive_net,
            predicted_gross, predicted_mae, fixed_forecast, adaptive_ewma_net,
            outcome_status, execution_provenance, authority
        ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
        """,
        (
            pid,
            decision_id,
            row.get("opportunity_id"),
            row.get("intent_id"),
            row.get("client_order_id"),
            row.get("exchange_order_id"),
            row["population"],
            row["model_version"],
            digest,
            row["strategy"],
            row["symbol"],
            row["decision_time_utc"],
            submitted_at,
            emitted_at,
            persisted_at,
            forecast_calc_at,
            latency_sec,
            timing_class,
            fc_timing_class,
            ord_sub_at,
            ord_fill_at,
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
    if commit:
        conn.commit()
    return "inserted"


def resolve(conn: sqlite3.Connection, prediction_key: str, outcome: dict[str, Any]) -> str:
    """Fill a pending outcome. Refuses an outcome time before the decision or duplicate live trade ownership."""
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

    resolved_prov = str(outcome.get("resolved_execution_provenance") or row["execution_provenance"])
    trade_id = str(outcome.get("resolved_trade_id") or "") or None
    buy_trade_id = str(outcome.get("resolved_buy_trade_id") or "") or None
    if resolved_prov == "LIVE_EXECUTED":
        for col_name, tid_val in (("resolved_trade_id", trade_id), ("resolved_buy_trade_id", buy_trade_id)):
            if tid_val:
                owner = conn.execute(
                    f"""
                    SELECT p.prediction_id
                    FROM research_predictions p
                    WHERE p.prediction_id != ?
                      AND p.resolved_execution_provenance = 'LIVE_EXECUTED'
                      AND p.{col_name} = ?
                      AND NOT EXISTS (
                          SELECT 1 FROM prediction_attribution_corrections c
                          WHERE c.prediction_id = p.prediction_id
                            AND c.invalidates_live_execution = 1
                      )
                    LIMIT 1
                    """,
                    (prediction_key, tid_val),
                ).fetchone()
                if owner is not None:
                    raise LedgerError(f"live trade {tid_val} already attributed to prediction {owner[0]}")

    res_ord_sub = str(outcome["resolved_order_submitted_at_utc"]) if outcome.get("resolved_order_submitted_at_utc") else row["order_submitted_at_utc"]
    res_ord_fill = str(outcome["resolved_order_filled_at_utc"]) if outcome.get("resolved_order_filled_at_utc") else row["order_filled_at_utc"]
    fc_calc = str(row["forecast_calculated_at_utc"] or row["submitted_at_utc"])
    _, res_fc_cls = classify_forecast_timing(
        forecast_calculated_at_utc=fc_calc,
        event_emitted_at_utc=row["event_emitted_at_utc"],
        order_submitted_at_utc=res_ord_sub,
        order_filled_at_utc=res_ord_fill,
        execution_provenance=str(row["execution_provenance"]),
        resolved_execution_provenance=resolved_prov,
    )

    before = conn.execute(
        "SELECT predicted_net, p_converge, p_reversal, fixed_forecast, features_json, model_digest, capture_timing_class FROM research_predictions WHERE prediction_id=?",
        (prediction_key,),
    ).fetchone()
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
            resolved_buy_trade_id=?,
            resolved_buy_order_id=?,
            resolved_sell_order_id=?,
            resolved_order_submitted_at_utc=?,
            resolved_order_filled_at_utc=?,
            resolved_forecast_timing_class=?,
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
            trade_id,
            buy_trade_id,
            outcome.get("resolved_buy_order_id"),
            outcome.get("resolved_sell_order_id"),
            res_ord_sub,
            res_ord_fill,
            res_fc_cls,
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


def record_attribution_correction(conn: sqlite3.Connection, entry: dict[str, Any]) -> str:
    """Append an immutable attribution correction/invalidation record without mutating ``research_predictions``."""
    pred_key = str(entry.get("prediction_id") or "").strip()
    corr_type = str(entry.get("correction_type") or "").strip()
    reason = str(entry.get("reason") or "").strip()
    if not pred_key or not corr_type or not reason:
        raise LedgerError("prediction_id, correction_type, and reason are required")
    orig = conn.execute("SELECT * FROM research_predictions WHERE prediction_id=?", (pred_key,)).fetchone()
    if orig is None:
        raise LedgerError(f"unknown prediction_id for correction: {pred_key}")

    cid = str(entry.get("correction_id") or correction_id(pred_key, corr_type, reason))
    existing = conn.execute("SELECT 1 FROM prediction_attribution_corrections WHERE correction_id=?", (cid,)).fetchone()
    if existing is not None:
        return "duplicate"

    owner_pid = entry.get("authoritative_owner_prediction_id")
    if owner_pid:
        owner_row = conn.execute("SELECT 1 FROM research_predictions WHERE prediction_id=?", (str(owner_pid),)).fetchone()
        if owner_row is None:
            raise LedgerError(f"unknown authoritative_owner_prediction_id: {owner_pid}")

    conn.execute(
        """
        INSERT INTO prediction_attribution_corrections (
            correction_id, prediction_id, created_at_utc, correction_type,
            invalidates_live_execution, superseded_resolved_provenance, superseded_trade_id,
            authoritative_owner_prediction_id,
            effective_execution_provenance, effective_resolved_provenance,
            counterfactual_outcome_time_utc, counterfactual_exit_reason,
            counterfactual_realized_net, counterfactual_realized_gross,
            counterfactual_realized_converge, counterfactual_realized_reversal,
            counterfactual_realized_mae, counterfactual_realized_mfe,
            counterfactual_realized_btc_return, counterfactual_hold_min,
            counterfactual_return_per_dollar_min, counterfactual_profit_per_cap_min,
            reason
        ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
        """,
        (
            cid,
            pred_key,
            str(entry.get("created_at_utc") or _utcnow()),
            corr_type,
            int(bool(entry.get("invalidates_live_execution", False))),
            entry.get("superseded_resolved_provenance", orig["resolved_execution_provenance"]),
            entry.get("superseded_trade_id", orig["resolved_trade_id"]),
            owner_pid,
            entry.get("effective_execution_provenance") or orig["execution_provenance"],
            entry.get("effective_resolved_provenance") or orig["resolved_execution_provenance"],
            entry.get("counterfactual_outcome_time_utc"),
            entry.get("counterfactual_exit_reason"),
            entry.get("counterfactual_realized_net"),
            entry.get("counterfactual_realized_gross"),
            entry.get("counterfactual_realized_converge"),
            entry.get("counterfactual_realized_reversal"),
            entry.get("counterfactual_realized_mae"),
            entry.get("counterfactual_realized_mfe"),
            entry.get("counterfactual_realized_btc_return"),
            entry.get("counterfactual_hold_min"),
            entry.get("counterfactual_return_per_dollar_min"),
            entry.get("counterfactual_profit_per_cap_min"),
            reason,
        ),
    )
    conn.commit()
    return "inserted"


def read_effective_predictions(
    conn: sqlite3.Connection,
    *,
    resolved_provenance: str | None = None,
) -> list[dict[str, Any]]:
    """Canonical analytical reader overlaying append-only corrections onto immutable predictions."""
    conn.executescript(_EFFECTIVE_VIEW_SQL)
    if resolved_provenance:
        rows = conn.execute(
            "SELECT * FROM effective_research_predictions WHERE effective_resolved_provenance=? ORDER BY decision_time_utc ASC",
            (str(resolved_provenance),),
        ).fetchall()
    else:
        rows = conn.execute("SELECT * FROM effective_research_predictions ORDER BY decision_time_utc ASC").fetchall()
    return [dict(r) for r in rows]


def verify_unique_executed_trade_attribution(conn: sqlite3.Connection) -> dict[str, Any]:
    """Verify no actual executed trade resolves more than one prediction in the effective analytical view."""
    effective_live = read_effective_predictions(conn, resolved_provenance="LIVE_EXECUTED")
    by_sell_tid: dict[str, list[str]] = {}
    by_buy_tid: dict[str, list[str]] = {}
    for row in effective_live:
        pid = str(row["prediction_id"])
        s_tid = str(row.get("effective_resolved_trade_id") or "")
        b_tid = str(row.get("effective_resolved_buy_trade_id") or "")
        if s_tid:
            by_sell_tid.setdefault(s_tid, []).append(pid)
        if b_tid:
            by_buy_tid.setdefault(b_tid, []).append(pid)
    dup_sell = {k: v for k, v in by_sell_tid.items() if len(v) > 1}
    dup_buy = {k: v for k, v in by_buy_tid.items() if len(v) > 1}
    return {
        "effective_live_executed_count": len(effective_live),
        "unique_sell_trade_ids": len(by_sell_tid),
        "unique_buy_trade_ids": len(by_buy_tid),
        "duplicate_sell_trade_attributions": dup_sell,
        "duplicate_buy_trade_attributions": dup_buy,
        "unique_invariant_ok": not dup_sell and not dup_buy,
    }


def mark_spool_event_consumed(
    conn: sqlite3.Connection,
    event_id: str,
    event_kind: str,
    decision_key: str = "",
    *,
    commit: bool = True,
) -> bool:
    """Idempotently record consumption of one background spool event. Returns True on first consumption."""
    cur = conn.execute(
        """
        INSERT OR IGNORE INTO consumed_spool_events (event_id, event_kind, decision_key, consumed_at_utc)
        VALUES (?, ?, ?, ?)
        """,
        (str(event_id), str(event_kind), str(decision_key or ""), _utcnow()),
    )
    if commit:
        conn.commit()
    return cur.rowcount > 0


def stage_spool_order_event(
    conn: sqlite3.Connection,
    event_payload: dict[str, Any],
    *,
    decision_key: str = "",
    commit: bool = True,
) -> None:
    """Persist an ``ORDER_LIFECYCLE`` spool event into durable research staging before marking consumed."""
    ident = event_payload.get("identities") if isinstance(event_payload.get("identities"), dict) else {}
    ev_id = str(event_payload.get("event_id") or "")
    setup = str(event_payload.get("setup") or "")
    sym_raw = str(event_payload.get("symbol") or "").upper().replace("/", "").replace("-", "")
    base_sym = sym_raw[:-4] if sym_raw.endswith("USDT") else sym_raw
    dec_ep = int(float(event_payload.get("decision_epoch") or 0))
    conn.execute(
        """
        INSERT OR REPLACE INTO staged_spool_order_events (
            event_id, decision_key, setup, base_sym, decision_epoch,
            disposition, order_submitted_at_utc, order_filled_at_utc,
            decision_id, opportunity_id, intent_id, client_order_id,
            exchange_order_id, mystic_trade_id, staged_at_utc
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            ev_id,
            str(decision_key or f"{setup}|{base_sym}|{dec_ep}"),
            setup,
            base_sym,
            dec_ep,
            str(event_payload.get("disposition") or ""),
            event_payload.get("order_submitted_at_utc"),
            event_payload.get("order_filled_at_utc"),
            str(ident.get("decision_id") or "") or None,
            str(ident.get("opportunity_id") or "") or None,
            str(ident.get("intent_id") or "") or None,
            str(ident.get("client_order_id") or "") or None,
            str(ident.get("exchange_order_id") or "") or None,
            str(ident.get("mystic_trade_id") or "") or None,
            _utcnow(),
        ),
    )
    if commit:
        conn.commit()


def audit_prospective_net_integrity(conn: sqlite3.Connection) -> dict[str, Any]:
    """Audit gross-vs-net separation, efficiency formulas, and immutability triggers across effective predictions."""
    rows = read_effective_predictions(conn)
    triggers = {str(r[0]) for r in conn.execute("SELECT name FROM sqlite_master WHERE type='trigger'").fetchall()}
    expected_triggers = {
        "research_predictions_immutable",
        "research_predictions_no_delete",
        "research_predictions_outcome_once",
        "attribution_corrections_no_update",
        "attribution_corrections_no_delete",
    }
    missing_triggers = sorted(expected_triggers - triggers)
    gross_as_net_violations: list[str] = []
    efficiency_formula_violations: list[str] = []
    resolved_rows = [r for r in rows if r.get("outcome_status") == "RESOLVED" and r.get("effective_realized_net") is not None]
    for r in resolved_rows:
        pid = str(r["prediction_id"])
        eff_net = float(r["effective_realized_net"])
        eff_gross = float(r["effective_realized_gross"]) if r.get("effective_realized_gross") is not None else None
        fees_usd = float(r["resolved_fees_usd"]) if r.get("resolved_fees_usd") is not None else 0.0
        eff_prov = str(r.get("effective_resolved_provenance") or "")
        if eff_gross is not None:
            if (eff_prov == "LIVE_EXECUTED" and fees_usd > 1e-9 and (eff_gross - eff_net) <= 1e-9) or (eff_prov == "UNFUNDED_COUNTERFACTUAL" and (eff_gross - eff_net) <= 1e-9):
                gross_as_net_violations.append(pid)
        hold_m = float(r["effective_hold_min"]) if r.get("effective_hold_min") is not None else None
        ret_pm = float(r["effective_return_per_dollar_min"]) if r.get("effective_return_per_dollar_min") is not None else None
        if hold_m is not None and ret_pm is not None:
            denom = max(1.0, hold_m)
            expected_net_pm = eff_net / denom
            if abs(ret_pm - expected_net_pm) > 1e-7:
                efficiency_formula_violations.append(pid)

    def _group_metrics(subset: list[dict[str, Any]]) -> dict[str, Any]:
        if not subset:
            return {"count": 0, "mean_predicted_net_bps": None, "mean_realized_net_bps": None, "mean_realized_gross_bps": None, "mae_net_bps": None, "net_sign_hit_rate": None}
        n = len(subset)
        p_nets = [float(x["predicted_net"]) for x in subset if x.get("predicted_net") is not None]
        r_nets = [float(x["effective_realized_net"]) for x in subset]
        r_gross = [float(x["effective_realized_gross"]) for x in subset if x.get("effective_realized_gross") is not None]
        abs_errs = [abs(float(x["predicted_net"]) - float(x["effective_realized_net"])) for x in subset if x.get("predicted_net") is not None]
        sign_hits = [1 if (float(x["predicted_net"]) > 0.0) == (float(x["effective_realized_net"]) > 0.0) else 0 for x in subset if x.get("predicted_net") is not None]
        return {
            "count": n,
            "mean_predicted_net_bps": (sum(p_nets) / len(p_nets) * 1e4) if p_nets else None,
            "mean_realized_net_bps": (sum(r_nets) / len(r_nets) * 1e4) if r_nets else None,
            "mean_realized_gross_bps": (sum(r_gross) / len(r_gross) * 1e4) if r_gross else None,
            "mae_net_bps": (sum(abs_errs) / len(abs_errs) * 1e4) if abs_errs else None,
            "net_sign_hit_rate": (sum(sign_hits) / len(sign_hits)) if sign_hits else None,
        }

    live_sub = [r for r in resolved_rows if r.get("effective_resolved_provenance") == "LIVE_EXECUTED"]
    cf_sub = [r for r in resolved_rows if r.get("effective_resolved_provenance") == "UNFUNDED_COUNTERFACTUAL"]
    by_strategy = {strat: _group_metrics([r for r in resolved_rows if r.get("strategy") == strat]) for strat in ("DAY", "SCALP_LAG", "SCALP_CAP")}
    return {
        "net_integrity_ok": not missing_triggers and not gross_as_net_violations and not efficiency_formula_violations,
        "missing_immutability_triggers": missing_triggers,
        "gross_as_net_violations": gross_as_net_violations,
        "efficiency_formula_violations": efficiency_formula_violations,
        "resolved_effective_total": len(resolved_rows),
        "live_executed_net_vs_net": _group_metrics(live_sub),
        "counterfactual_net_vs_net": _group_metrics(cf_sub),
        "by_strategy_net_vs_net": by_strategy,
    }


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
    opportunity_id TEXT,
    intent_id TEXT,
    client_order_id TEXT,
    exchange_order_id TEXT,
    population TEXT NOT NULL,
    model_version TEXT NOT NULL,
    model_digest TEXT,
    strategy TEXT NOT NULL,
    symbol TEXT NOT NULL,
    decision_time_utc TEXT NOT NULL,
    submitted_at_utc TEXT NOT NULL,
    event_emitted_at_utc TEXT,
    spool_persisted_at_utc TEXT,
    forecast_calculated_at_utc TEXT,
    capture_latency_sec REAL,
    capture_timing_class TEXT,
    forecast_timing_class TEXT,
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
    resolved_buy_trade_id TEXT,
    resolved_buy_order_id TEXT,
    resolved_sell_order_id TEXT,
    resolved_order_submitted_at_utc TEXT,
    resolved_order_filled_at_utc TEXT,
    resolved_forecast_timing_class TEXT,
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
CREATE TABLE IF NOT EXISTS prediction_attribution_corrections (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    correction_id TEXT NOT NULL UNIQUE,
    prediction_id TEXT NOT NULL,
    created_at_utc TEXT NOT NULL,
    correction_type TEXT NOT NULL,
    invalidates_live_execution INTEGER NOT NULL DEFAULT 0,
    superseded_resolved_provenance TEXT,
    superseded_trade_id TEXT,
    authoritative_owner_prediction_id TEXT,
    effective_execution_provenance TEXT,
    effective_resolved_provenance TEXT,
    counterfactual_outcome_time_utc TEXT,
    counterfactual_exit_reason TEXT,
    counterfactual_realized_net REAL,
    counterfactual_realized_gross REAL,
    counterfactual_realized_converge INTEGER,
    counterfactual_realized_reversal INTEGER,
    counterfactual_realized_mae REAL,
    counterfactual_realized_mfe REAL,
    counterfactual_realized_btc_return REAL,
    counterfactual_hold_min REAL,
    counterfactual_return_per_dollar_min REAL,
    counterfactual_profit_per_cap_min REAL,
    reason TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS consumed_spool_events (
    event_id TEXT PRIMARY KEY,
    event_kind TEXT NOT NULL,
    decision_key TEXT,
    consumed_at_utc TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS staged_spool_order_events (
    event_id TEXT PRIMARY KEY,
    decision_key TEXT NOT NULL,
    setup TEXT NOT NULL,
    base_sym TEXT NOT NULL,
    decision_epoch INTEGER NOT NULL,
    disposition TEXT,
    order_submitted_at_utc TEXT,
    order_filled_at_utc TEXT,
    decision_id TEXT,
    opportunity_id TEXT,
    intent_id TEXT,
    client_order_id TEXT,
    exchange_order_id TEXT,
    mystic_trade_id TEXT,
    staged_at_utc TEXT NOT NULL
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
DROP TRIGGER IF EXISTS research_predictions_no_delete;
DROP TRIGGER IF EXISTS attribution_corrections_no_update;
DROP TRIGGER IF EXISTS attribution_corrections_no_delete;
CREATE TRIGGER research_predictions_immutable
BEFORE UPDATE ON research_predictions
FOR EACH ROW
WHEN {_IMMUTABLE_SQL}
BEGIN
    SELECT RAISE(ABORT, 'prediction immutable');
END;
CREATE TRIGGER research_predictions_no_delete
BEFORE DELETE ON research_predictions
FOR EACH ROW
BEGIN
    SELECT RAISE(ABORT, 'prediction delete forbidden');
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
    OR OLD.resolved_buy_trade_id IS NOT NEW.resolved_buy_trade_id
    OR OLD.resolved_buy_order_id IS NOT NEW.resolved_buy_order_id
    OR OLD.resolved_sell_order_id IS NOT NEW.resolved_sell_order_id
    OR OLD.resolved_order_submitted_at_utc IS NOT NEW.resolved_order_submitted_at_utc
    OR OLD.resolved_order_filled_at_utc IS NOT NEW.resolved_order_filled_at_utc
    OR OLD.resolved_forecast_timing_class IS NOT NEW.resolved_forecast_timing_class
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
CREATE TRIGGER attribution_corrections_no_update
BEFORE UPDATE ON prediction_attribution_corrections
FOR EACH ROW
BEGIN
    SELECT RAISE(ABORT, 'attribution correction append-only');
END;
CREATE TRIGGER attribution_corrections_no_delete
BEFORE DELETE ON prediction_attribution_corrections
FOR EACH ROW
BEGIN
    SELECT RAISE(ABORT, 'attribution correction delete forbidden');
END;
"""

_EFFECTIVE_VIEW_SQL = """
DROP VIEW IF EXISTS effective_research_predictions;
CREATE VIEW effective_research_predictions AS
WITH latest_correction AS (
    SELECT c.*
    FROM prediction_attribution_corrections c
    INNER JOIN (
        SELECT prediction_id, MAX(seq) AS max_seq
        FROM prediction_attribution_corrections
        GROUP BY prediction_id
    ) m ON c.prediction_id = m.prediction_id AND c.seq = m.max_seq
)
SELECT
    p.prediction_id,
    p.original_decision_id,
    p.opportunity_id,
    p.intent_id,
    p.client_order_id,
    p.exchange_order_id,
    p.strategy,
    p.symbol,
    p.decision_time_utc,
    p.event_emitted_at_utc,
    p.spool_persisted_at_utc,
    COALESCE(p.forecast_calculated_at_utc, p.submitted_at_utc) AS forecast_calculated_at_utc,
    p.submitted_at_utc,
    COALESCE(p.resolved_order_submitted_at_utc, p.order_submitted_at_utc) AS effective_order_submitted_at_utc,
    COALESCE(p.resolved_order_filled_at_utc, p.order_filled_at_utc) AS effective_order_filled_at_utc,
    p.capture_latency_sec,
    p.capture_timing_class,
    COALESCE(p.resolved_forecast_timing_class, p.forecast_timing_class, p.capture_timing_class) AS effective_forecast_timing_class,
    p.predicted_net,
    p.predicted_gross,
    p.p_converge,
    p.p_reversal,
    p.p_persist,
    p.p_positive_net,
    p.predicted_mae,
    p.outcome_status,
    p.execution_provenance AS raw_execution_provenance,
    p.resolved_execution_provenance AS raw_resolved_provenance,
    p.resolved_trade_id AS raw_resolved_trade_id,
    p.resolved_fees_usd,
    p.realized_alloc_frac,
    COALESCE(lc.invalidates_live_execution, 0) AS is_invalidated_live_claim,
    lc.correction_id AS applied_correction_id,
    lc.correction_type AS applied_correction_type,
    lc.authoritative_owner_prediction_id,
    lc.reason AS correction_reason,
    COALESCE(lc.effective_execution_provenance, p.execution_provenance) AS effective_execution_provenance,
    COALESCE(lc.effective_resolved_provenance, p.resolved_execution_provenance) AS effective_resolved_provenance,
    CASE WHEN COALESCE(lc.invalidates_live_execution, 0) = 1 THEN NULL ELSE p.resolved_trade_id END AS effective_resolved_trade_id,
    CASE WHEN COALESCE(lc.invalidates_live_execution, 0) = 1 THEN NULL ELSE p.resolved_buy_trade_id END AS effective_resolved_buy_trade_id,
    CASE
        WHEN COALESCE(lc.invalidates_live_execution, 0) = 1
        THEN COALESCE(lc.counterfactual_outcome_time_utc, p.outcome_resolved_at_utc)
        ELSE COALESCE(lc.counterfactual_outcome_time_utc, p.outcome_resolved_at_utc)
    END AS effective_outcome_time_utc,
    CASE
        WHEN COALESCE(lc.invalidates_live_execution, 0) = 1
        THEN COALESCE(lc.counterfactual_exit_reason, 'COUNTERFACTUAL_HORIZON')
        ELSE COALESCE(lc.counterfactual_exit_reason, p.resolved_exit_reason)
    END AS effective_exit_reason,
    CASE
        WHEN COALESCE(lc.invalidates_live_execution, 0) = 1 THEN lc.counterfactual_realized_net
        ELSE COALESCE(lc.counterfactual_realized_net, p.realized_net)
    END AS effective_realized_net,
    CASE
        WHEN COALESCE(lc.invalidates_live_execution, 0) = 1 THEN lc.counterfactual_realized_gross
        ELSE COALESCE(lc.counterfactual_realized_gross, p.realized_gross)
    END AS effective_realized_gross,
    CASE
        WHEN COALESCE(lc.invalidates_live_execution, 0) = 1 THEN lc.counterfactual_realized_converge
        ELSE COALESCE(lc.counterfactual_realized_converge, p.realized_converge)
    END AS effective_realized_converge,
    CASE
        WHEN COALESCE(lc.invalidates_live_execution, 0) = 1 THEN lc.counterfactual_realized_reversal
        ELSE COALESCE(lc.counterfactual_realized_reversal, p.realized_reversal)
    END AS effective_realized_reversal,
    CASE
        WHEN COALESCE(lc.invalidates_live_execution, 0) = 1 THEN lc.counterfactual_realized_mae
        ELSE COALESCE(lc.counterfactual_realized_mae, p.realized_mae)
    END AS effective_realized_mae,
    CASE
        WHEN COALESCE(lc.invalidates_live_execution, 0) = 1 THEN lc.counterfactual_realized_mfe
        ELSE COALESCE(lc.counterfactual_realized_mfe, p.realized_mfe)
    END AS effective_realized_mfe,
    CASE
        WHEN COALESCE(lc.invalidates_live_execution, 0) = 1 THEN lc.counterfactual_realized_btc_return
        ELSE COALESCE(lc.counterfactual_realized_btc_return, p.realized_btc_return)
    END AS effective_realized_btc_return,
    CASE
        WHEN COALESCE(lc.invalidates_live_execution, 0) = 1 THEN lc.counterfactual_hold_min
        ELSE COALESCE(lc.counterfactual_hold_min, p.realized_hold_min)
    END AS effective_hold_min,
    CASE
        WHEN COALESCE(lc.invalidates_live_execution, 0) = 1 THEN lc.counterfactual_return_per_dollar_min
        ELSE COALESCE(lc.counterfactual_return_per_dollar_min, p.realized_return_per_dollar_min)
    END AS effective_return_per_dollar_min,
    CASE
        WHEN COALESCE(lc.invalidates_live_execution, 0) = 1 THEN lc.counterfactual_profit_per_cap_min
        ELSE COALESCE(lc.counterfactual_profit_per_cap_min, p.realized_profit_per_cap_min)
    END AS effective_profit_per_cap_min
FROM research_predictions p
LEFT JOIN latest_correction lc ON p.prediction_id = lc.prediction_id;
"""
