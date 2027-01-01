"""
Bounded retention for large Mystic SQLite tables (AI / features / runtime audit).

Uses connect_rw + WAL + busy_timeout + run_locked_retry. Deletes in small batches.
Never runs VACUUM online. Offline VACUUM: scripts/offline_sqlite_vacuum_maintenance.sh (Mystic stopped).
"""

from __future__ import annotations

import logging
import os
import shutil
import sqlite3
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from backend.utils.sqlite_runtime import connect_rw, run_locked_retry

logger = logging.getLogger(__name__)

DEFAULT_BATCH_SIZE = int(os.getenv("LARGE_TABLE_RETENTION_BATCH_SIZE", "500") or "500")
DEFAULT_MAX_BATCHES_PER_TABLE = int(os.getenv("LARGE_TABLE_RETENTION_MAX_BATCHES", "100") or "100")
DEFAULT_MAX_RUN_SECONDS = float(os.getenv("LARGE_TABLE_RETENTION_MAX_RUN_SEC", "45") or "45")
DEFAULT_INTERVAL_SEC = float(os.getenv("LARGE_TABLE_RETENTION_INTERVAL_SEC", "21600") or "21600")  # 6h
# Long initial delay so retention never competes with post-restart exit/bar writes.
DEFAULT_INITIAL_DELAY_SEC = float(os.getenv("LARGE_TABLE_RETENTION_INITIAL_DELAY_SEC", "900") or "900")


@dataclass(frozen=True)
class RetentionPolicy:
    table: str
    ts_column: str
    keep_days: int
    cutoff_format: str  # "iso_utc" | "feature_ohlcv" | "epoch_seconds"
    predicate: str = ""


# Documented justification for each window. Retention length is chosen from
# reproducibility requirements, the maximum research horizon, and operational
# debug needs — never from disk pressure alone.
RETENTION_JUSTIFICATION: dict[str, str] = {
    "microstructure_feature_snapshots": (
        "SCALP microstructure telemetry written by microstructure_engine. Research extracts and "
        "the full-state label resolver read it offline; no live order decision reads it. 3 days "
        "covers every SCALP hold and the longest SCALP research horizon (20m) with room for a "
        "weekend of order-book debugging. At ~67k rows/day and ~4.6 KB/row it is most of the database."
    ),
    "book_queue_chunks": (
        "Compressed per-minute L1-L20 depth history (keyframe + level diffs + update ids) for "
        "offline queue, maker-fill and continuation research. Read only by research extracts; no "
        "live decision reads it. Measured ~38 MB/day for four symbols, so 7 days (~0.27 GB) "
        "keeps a full week of queue history for maker-fill research at a small disk cost."
    ),
    "research_market_states": (
        "Research-only full-market-state rows, one per symbol per decision interval, written "
        "whether or not a setup fired. No live decision reads them. DAY is 16 rows/hour and "
        "SCALP is a 30s sample (480 rows/hour). Together about 0.02 GB/day, so 7 days stays "
        "under a tenth of a gigabyte, inside the 5 GB free-space warning."
    ),
    "research_market_labels": (
        "Market-opportunity labels for research_market_states (executable bid over ask at each "
        "horizon). Not live P&L. Kept 7 days with the states they describe; the longest DAY "
        "horizon is 12h, so a week covers resolution plus a re-run."
    ),
    "policy_episodes": ("Research-only virtual positions. They are not orders, cash, or account P&L. 14 days covers continuation resolution and a replay of the entry-time policy trace."),
    "policy_episode_checks": ("Immutable continuation decisions for policy episodes. Kept with the episodes, 14 days. A replay reads these rows and does not recompute them on a later model."),
    "policy_group_scores": (
        "Research comparison of live entry, direct policy, and the best policy outcome for one four-coin decision. Not an order and not account P&L. Kept 14 days with the episodes."
    ),
    "policy_challenger_scores": (
        "Research scoreboard for state-conditioned policy models. Predictions were stored before the outcome. Not an order and not account P&L. Kept 14 days with the episodes."
    ),
    "policy_horizon_marks": ("Executable bids recorded after a research exit, so continuation can be compared with holding longer. Not an order. Kept 14 days with the episode."),
    "policy_group_model_scores": (
        "Research scores for the group-opportunity and coin-residual models. The prediction was stored while the episodes were open. Not an order and not account P&L. Kept 14 days."
    ),
    "external_policy_applied": ("One row per policy episode whose outside-venue features were learned. Research only. Kept 14 days with the episode so a resolved net is not learned twice."),
    "scalp_shadow_rejects": (
        "SCALP shadow gate telemetry sampled per rejected setup. Not an order, fill, accounting "
        "or clock-v2 artifact and not referenced by any sealed lock. 30 days keeps a full month "
        "of gate-behaviour history for SCALP diagnosis."
    ),
}


RETENTION_POLICIES: tuple[RetentionPolicy, ...] = (
    RetentionPolicy("ai_inference_log", "ts_utc", 90, "iso_utc"),
    RetentionPolicy("ai_context_snapshots", "ts_utc", 30, "iso_utc"),
    # 81.6% of the database and ~306 MB/day. Write-only telemetry with no reader.
    RetentionPolicy("microstructure_feature_snapshots", "ts_utc", 3, "epoch_seconds"),
    RetentionPolicy("book_queue_chunks", "chunk_start", 7, "epoch_seconds"),
    RetentionPolicy("research_market_states", "decision_ts", 7, "epoch_seconds"),
    RetentionPolicy("research_market_labels", "decision_ts", 7, "epoch_seconds"),
    RetentionPolicy("policy_episodes", "decided_at", 14, "epoch_seconds", "status='CLOSED'"),
    RetentionPolicy("policy_episode_checks", "checked_at", 14, "epoch_seconds", "episode_id NOT IN (SELECT id FROM policy_episodes WHERE status='OPEN')"),
    RetentionPolicy("policy_group_scores", "scored_at", 14, "epoch_seconds"),
    RetentionPolicy("policy_challenger_scores", "decided_at", 14, "epoch_seconds"),
    RetentionPolicy("policy_horizon_marks", "marked_at", 14, "epoch_seconds"),
    RetentionPolicy("policy_group_model_scores", "decided_at", 14, "epoch_seconds"),
    RetentionPolicy("external_policy_applied", "applied_at", 14, "epoch_seconds"),
    RetentionPolicy("scalp_shadow_rejects", "created_at", 30, "iso_utc"),
    # strategy_runtime_audit writes ~160k rows/day — keep only 3 days (~480k rows max)
    RetentionPolicy("strategy_runtime_audit", "ts_utc", 3, "iso_utc"),
    # feature_ohlcv and paper_trades are canonical history. They are never
    # deleted by timed retention.
    # Append-only high-frequency logs (created_at tracks insert time).
    RetentionPolicy("ai_live_signals", "created_at", 30, "iso_utc"),
    RetentionPolicy("pipeline_decisions", "created_at", 30, "iso_utc"),
    RetentionPolicy("ai_rank_snapshots", "created_at", 14, "iso_utc"),
    RetentionPolicy("scalp_rejects", "created_at", 7, "iso_utc"),
    RetentionPolicy("ai_feature_samples", "created_at", 14, "iso_utc"),
    RetentionPolicy("decision_book_tape", "ts_utc", 14, "iso_utc", "COALESCE(book_source,'') NOT LIKE 'paper_executable%'"),
    RetentionPolicy("day_decision_group_records", "created_at", 90, "iso_utc"),
    RetentionPolicy("day_decision_candidate_records", "created_at", 90, "iso_utc"),
    RetentionPolicy("day_decision_feature_artifacts", "created_at", 90, "iso_utc"),
    RetentionPolicy("day_decision_outcome_labels", "created_at", 90, "iso_utc"),
)

# Sealed research authority. These describe experiments and locks rather than sampling them,
# so ageing them out would silently destroy the record of what was already tried and make a
# prior result impossible to reproduce. They are tiny and must never be deleted on a timer.
PROTECTED_TABLES: frozenset[str] = frozenset(
    {
        "paper_trades",
        "live_exchange_fills",
        "portfolio_engine_ledger",
        "portfolio_engine_audit",
        "portfolio_engine_positions",
        "portfolio_engine_orders",
        "feature_ohlcv",
        "day_entry_reservations",
        "day_trailing_buy_intents",
        "day_experiment_registry",
        "day_forward_lock_registry",
        "day_path_clock_feature_snapshots",
        "day_path_clock_readiness_history",
        "day_path_clock_v2_candidate_artifact",
        "day_path_clock_v2_readiness_history",
        # CLOCK-V2 v5 authority: the partition contract and the 3h research target.
        # Deleting either would make the v5 development dataset unreproducible.
        "day_clock_v2_partition_registry",
        "day_clock_v2_outcome_labels",
        "day_clock_v2_outcome_labels_history",
        # Retired paper SCALP money tables (mystic_scalp.db removed 2026-09-22).
        # Entries retained here as tombstones so retention logic ignores any
        # residual rows if the tables still exist on an older schema version.
        "scalp_paper_trades",
        "scalp_paper_ledger",
        "scalp_paper_positions",
    }
)


def iter_retention_db_paths(
    day_db: str | Path,
    *,
    repo_root: str | Path | None = None,
    env_get: Any | None = None,
) -> list[Path]:
    """Return the list of database paths subject to retention policy.

    mystic_scalp.db was removed 2026-09-22 after the paper runner retirement.
    Only the main trading database remains.
    """
    day_path = Path(day_db)
    return [day_path]


# Learning rows a sealed lock may need to reproduce its dataset. Retention on these is
# additionally floored by the oldest cutoff any uninspected lock still depends on.
LOCK_DEPENDENT_TABLES: frozenset[str] = frozenset(
    {
        "day_decision_group_records",
        "day_decision_candidate_records",
        "day_decision_feature_artifacts",
        "day_decision_outcome_labels",
    }
)


def _table_exists(conn: sqlite3.Connection, table: str) -> bool:
    row = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=? LIMIT 1",
        (table,),
    ).fetchone()
    return row is not None


def _column_exists(conn: sqlite3.Connection, table: str, column: str) -> bool:
    rows = conn.execute(f"PRAGMA table_info({table})").fetchall()
    return any(r[1] == column for r in rows)


def _iso_to_dt(value: Any) -> datetime | None:
    if value is None or value == "":
        return None
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        raw = float(value)
        if raw > 1e12:
            raw /= 1000.0
        try:
            return datetime.fromtimestamp(raw, tz=timezone.utc)
        except (OverflowError, OSError, ValueError):
            return None
    try:
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        try:
            raw = float(value)
        except (TypeError, ValueError):
            return None
        if raw > 1e12:
            raw /= 1000.0
        try:
            return datetime.fromtimestamp(raw, tz=timezone.utc)
        except (OverflowError, OSError, ValueError):
            return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def _cutoff_value(policy: RetentionPolicy) -> str | float:
    cutoff_dt = datetime.now(timezone.utc) - timedelta(days=policy.keep_days)
    if policy.cutoff_format == "feature_ohlcv":
        return cutoff_dt.strftime("%Y-%m-%d %H:%M:%S.%f")
    if policy.cutoff_format == "epoch_seconds":
        return cutoff_dt.timestamp()
    return cutoff_dt.isoformat()


def lock_floor(conn: sqlite3.Connection) -> str | None:
    """Oldest instant any sealed forward lock still depends on.

    Retention must never delete learning rows at or after this point: the lock's dataset
    could no longer be rebuilt and an already-sealed result would become unreproducible.
    Inspected locks are protected too — a published experiment still has to be auditable.
    """
    if not _table_exists(conn, "day_forward_lock_registry"):
        return None
    cols = [row[1] for row in conn.execute("PRAGMA table_info(day_forward_lock_registry)")]
    wanted = [c for c in ("dataset_cutoff", "training_start", "locked_test_start") if c in cols]
    if not wanted:
        return None
    floors: list[str] = []
    for row in conn.execute(f"SELECT {', '.join(wanted)} FROM day_forward_lock_registry"):
        floors.extend(str(v).strip() for v in row if str(v or "").strip())
    return min(floors) if floors else None


def effective_cutoff(conn: sqlite3.Connection, policy: RetentionPolicy) -> tuple[str | float, str | None]:
    """Policy cutoff, clamped back to the lock floor for lock-dependent learning tables."""
    cutoff = _cutoff_value(policy)
    if policy.table not in LOCK_DEPENDENT_TABLES:
        return cutoff, None
    floor = lock_floor(conn)
    if floor and isinstance(cutoff, str) and floor < cutoff:
        return floor, floor
    return cutoff, floor


def retention_dry_run(db_path: str | Path) -> dict[str, Any]:
    """Report exactly what retention would remove, without deleting anything.

    Read-only. Intended to be run before enabling enforcement on a new table, and safe to
    run at any time against production.
    """
    path = Path(db_path)
    if not path.is_file():
        return {"error": f"database not found: {path}", "tables": {}}

    out: dict[str, Any] = {
        "dry_run": True,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "protected_tables": sorted(PROTECTED_TABLES),
        "tables": {},
        "total_rows_to_delete": 0,
    }
    conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        out["lock_floor"] = lock_floor(conn)
        for table in sorted(PROTECTED_TABLES):
            if _table_exists(conn, table):
                rows = int(conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])
                out["tables"][table] = {"status": "protected", "rows": rows, "rows_to_delete": 0}
        for policy in RETENTION_POLICIES:
            entry: dict[str, Any] = {
                "keep_days": policy.keep_days,
                "ts_column": policy.ts_column,
                "cutoff_format": policy.cutoff_format,
            }
            if policy.table in RETENTION_JUSTIFICATION:
                entry["justification"] = RETENTION_JUSTIFICATION[policy.table]
            out["tables"][policy.table] = entry
            if not _table_exists(conn, policy.table):
                entry["status"] = "skipped"
                entry["reason"] = "table_missing"
                continue
            if not _column_exists(conn, policy.table, policy.ts_column):
                entry["status"] = "skipped"
                entry["reason"] = f"timestamp_column_missing:{policy.ts_column}"
                continue
            cutoff, floor = effective_cutoff(conn, policy)
            entry["cutoff"] = cutoff
            entry["lock_floor_applied"] = bool(floor and floor <= cutoff)
            entry["rows"] = int(conn.execute(f"SELECT COUNT(*) FROM {policy.table}").fetchone()[0])
            entry["rows_to_delete"] = int(
                conn.execute(
                    f"SELECT COUNT(*) FROM {policy.table} WHERE {policy.ts_column} < ?{(' AND ' + policy.predicate) if policy.predicate else ''}",
                    (cutoff,),
                ).fetchone()[0]
            )
            entry["newest_row_to_delete"] = conn.execute(
                f"SELECT MAX({policy.ts_column}) FROM {policy.table} WHERE {policy.ts_column} < ?",
                (cutoff,),
            ).fetchone()[0]
            entry["oldest_row_retained"] = conn.execute(
                f"SELECT MIN({policy.ts_column}) FROM {policy.table} WHERE {policy.ts_column} >= ?",
                (cutoff,),
            ).fetchone()[0]
            try:
                total_bytes = int(conn.execute("SELECT SUM(pgsize) FROM dbstat WHERE name=?", (policy.table,)).fetchone()[0] or 0)
            except sqlite3.Error:
                total_bytes = 0
            entry["table_bytes"] = total_bytes
            entry["estimated_bytes_reclaimed"] = int(total_bytes * entry["rows_to_delete"] / entry["rows"]) if entry["rows"] else 0
            entry["status"] = "would_delete" if entry["rows_to_delete"] else "nothing_to_delete"
            out["total_rows_to_delete"] += entry["rows_to_delete"]
    finally:
        conn.close()
    return out


DISK_WARNING_FREE_GB = float(os.getenv("RETENTION_DISK_WARNING_FREE_GB", "5") or "5")
DISK_CRITICAL_FREE_GB = float(os.getenv("RETENTION_DISK_CRITICAL_FREE_GB", "2") or "2")
_LAST_DISK_ALERT_AT = 0.0


def disk_pressure(db_path: str | Path) -> dict[str, Any]:
    """Filesystem, database, and WAL sizes.

    Never deletes a database. CRITICAL is an entry gate only; exits stay authorized.
    """
    path = Path(db_path)
    root = path.parent if path.parent.exists() else Path("/")
    usage = shutil.disk_usage(root)
    free_gb = usage.free / 1024**3
    wal = Path(str(path) + "-wal")
    shm = Path(str(path) + "-shm")
    if free_gb <= DISK_CRITICAL_FREE_GB:
        severity = "CRITICAL"
    elif free_gb <= DISK_WARNING_FREE_GB:
        severity = "WARNING"
    else:
        severity = "OK"
    return {
        "db_path": str(path),
        "db_bytes": path.stat().st_size if path.is_file() else 0,
        "wal_bytes": wal.stat().st_size if wal.is_file() else 0,
        "shm_bytes": shm.stat().st_size if shm.is_file() else 0,
        "filesystem_free_gib": round(free_gb, 3),
        "filesystem_used_pct": round(100.0 * usage.used / usage.total, 1) if usage.total else None,
        "warning_free_gib": DISK_WARNING_FREE_GB,
        "critical_free_gib": DISK_CRITICAL_FREE_GB,
        "severity": severity,
        "blocks_new_entries": severity == "CRITICAL",
        "exits_retained": True,
        "deletes_databases": False,
    }


def disk_blocks_new_entries(db_path: str | Path) -> tuple[bool, str]:
    """Infrastructure gate for new entries. This function does not touch exits."""
    report = disk_pressure(db_path)
    if report["blocks_new_entries"]:
        return (
            True,
            f"DISK_CRITICAL free_gib={report['filesystem_free_gib']} threshold_gib={DISK_CRITICAL_FREE_GB}",
        )
    return False, ""


def note_disk_pressure(db_path: str | Path, *, min_interval_sec: float = 900.0) -> dict[str, Any]:
    """Rate-limited warning/critical log. Does not delete files or pause exits."""
    global _LAST_DISK_ALERT_AT
    report = disk_pressure(db_path)
    now = time.monotonic()
    if report["severity"] == "OK" or (now - _LAST_DISK_ALERT_AT) < min_interval_sec:
        return report
    _LAST_DISK_ALERT_AT = now
    message = "DISK_%s free_gib=%s used_pct=%s db_bytes=%s wal_bytes=%s blocks_new_entries=%s exits_retained=true deletes_databases=false"
    args = (
        report["severity"],
        report["filesystem_free_gib"],
        report["filesystem_used_pct"],
        report["db_bytes"],
        report["wal_bytes"],
        report["blocks_new_entries"],
    )
    if report["severity"] == "CRITICAL":
        logger.critical(message, *args)
    else:
        logger.warning(message, *args)
    return report


def storage_report(db_path: str | Path) -> dict[str, Any]:
    """Disk and learning-table growth, with a severity band.

    CRITICAL blocks new entries only. Existing positions keep exit authority.
    Disk pressure never deletes a database and is not a reason to shorten retention.
    """
    path = Path(db_path)
    out: dict[str, Any] = {"db_path": str(path), "generated_at": datetime.now(timezone.utc).isoformat()}
    if not path.is_file():
        return {**out, "error": "database not found"}

    usage = shutil.disk_usage(path.parent)
    free_gb = usage.free / 1024**3
    out["db_bytes"] = path.stat().st_size
    wal = Path(str(path) + "-wal")
    shm = Path(str(path) + "-shm")
    out["wal_bytes"] = wal.stat().st_size if wal.is_file() else 0
    out["shm_bytes"] = shm.stat().st_size if shm.is_file() else 0
    out["blocks_new_entries"] = free_gb <= DISK_CRITICAL_FREE_GB
    out["exits_retained"] = True
    out["deletes_databases"] = False
    out["db_gib"] = round(out["db_bytes"] / 1024**3, 3)
    out["filesystem_total_gib"] = round(usage.total / 1024**3, 2)
    out["filesystem_free_gib"] = round(free_gb, 2)
    out["filesystem_used_pct"] = round(100.0 * usage.used / usage.total, 1) if usage.total else None

    conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        learning_bytes = out["db_bytes"]
        oldest_dt: datetime | None = None
        newest_dt: datetime | None = None
        for table in sorted(LOCK_DEPENDENT_TABLES | PROTECTED_TABLES):
            if not _table_exists(conn, table):
                continue
            column = "created_at" if _column_exists(conn, table, "created_at") else "timestamp"
            if not _column_exists(conn, table, column):
                continue
            lo, hi = conn.execute(f"SELECT MIN({column}), MAX({column}) FROM {table}").fetchone()
            lo_dt, hi_dt = _iso_to_dt(lo), _iso_to_dt(hi)
            if lo_dt and (oldest_dt is None or lo_dt < oldest_dt):
                oldest_dt = lo_dt
            if hi_dt and (newest_dt is None or hi_dt > newest_dt):
                newest_dt = hi_dt
    finally:
        conn.close()

    out["learning_table_bytes"] = learning_bytes
    out["learning_oldest"] = oldest_dt.isoformat() if oldest_dt else None
    out["learning_newest"] = newest_dt.isoformat() if newest_dt else None
    span_days = 0.0
    if oldest_dt and newest_dt:
        span_days = max((newest_dt - oldest_dt).total_seconds() / 86400.0, 0.0)
    out["learning_span_days"] = round(span_days, 3)
    per_day = learning_bytes / span_days if span_days > 0 else 0.0
    out["learning_bytes_per_day"] = int(per_day)
    out["learning_mb_per_day"] = round(per_day / 1024**2, 3)
    for horizon in (30, 60, 90):
        out[f"projection_{horizon}d_gib"] = round(per_day * horizon / 1024**3, 3)

    if free_gb <= DISK_CRITICAL_FREE_GB:
        out["severity"] = "CRITICAL"
    elif free_gb <= DISK_WARNING_FREE_GB:
        out["severity"] = "WARNING"
    else:
        out["severity"] = "OK"
    out["severity_note"] = "CRITICAL blocks new entries only; exits stay authorized; databases are never deleted"
    return out


def _delete_one_batch(
    conn: sqlite3.Connection,
    policy: RetentionPolicy,
    cutoff: str,
    batch_size: int,
) -> int:
    sql = f"""
        DELETE FROM {policy.table}
        WHERE rowid IN (
            SELECT rowid FROM {policy.table}
            WHERE {policy.ts_column} < ?{(" AND " + policy.predicate) if policy.predicate else ""}
            LIMIT ?
        )
    """
    cur = conn.cursor()
    cur.execute(sql, (cutoff, batch_size))
    return int(cur.rowcount or 0)


def run_large_table_retention(
    db_path: str | Path,
    *,
    batch_size: int | None = None,
    max_batches_per_table: int | None = None,
    max_run_seconds: float | None = None,
    unlimited: bool = False,
    cooperative: bool = False,
) -> dict[str, Any]:
    """
    Delete rows older than each policy's retention window.

    Returns summary dict with per-table deleted/skipped counts and reasons.
    """
    path = Path(db_path)
    if not path.is_file():
        return {"error": f"database not found: {path}", "tables": {}}

    batch_sz = max(1, batch_size or DEFAULT_BATCH_SIZE)
    max_batches = max(1, max_batches_per_table or DEFAULT_MAX_BATCHES_PER_TABLE)
    run_budget = max(5.0, max_run_seconds or DEFAULT_MAX_RUN_SECONDS)
    if unlimited:
        max_batches = 10_000_000
        run_budget = 86400.0

    started = time.monotonic()
    summary: dict[str, Any] = {"tables": {}, "total_deleted": 0}

    def _budget_exhausted() -> bool:
        return time.monotonic() - started >= run_budget

    def _interrupt_when_over_budget() -> int:
        return 1 if _budget_exhausted() else 0

    def _run() -> None:
        with connect_rw(path) as conn:
            if cooperative:
                # Background maintenance must yield quickly to execution writes.
                conn.execute("PRAGMA busy_timeout=100")
            # A 12G tape scan can ignore the between-table budget and hold the
            # market writer across the next 1m close. Abort the SQLite VM instead.
            conn.set_progress_handler(_interrupt_when_over_budget, 1000)
            try:
                _run_policies(conn)
            finally:
                conn.set_progress_handler(None, 0)

    def _run_policies(conn: sqlite3.Connection) -> None:
        for policy in RETENTION_POLICIES:
            if _budget_exhausted():
                summary.setdefault("stopped_early", "run_time_budget")
                break

            entry: dict[str, Any] = {
                "keep_days": policy.keep_days,
                "ts_column": policy.ts_column,
                "deleted": 0,
                "batches": 0,
            }
            summary["tables"][policy.table] = entry

            if not _table_exists(conn, policy.table):
                entry["status"] = "skipped"
                entry["reason"] = "table_missing"
                logger.info("LARGE_TABLE_RETENTION: skip %s (table missing)", policy.table)
                continue

            if not _column_exists(conn, policy.table, policy.ts_column):
                entry["status"] = "skipped"
                entry["reason"] = f"timestamp_column_missing:{policy.ts_column}"
                logger.warning(
                    "LARGE_TABLE_RETENTION: skip %s (%s column missing)",
                    policy.table,
                    policy.ts_column,
                )
                continue

            if policy.table in PROTECTED_TABLES:
                entry["status"] = "skipped"
                entry["reason"] = "protected_research_authority"
                logger.info("LARGE_TABLE_RETENTION: skip %s (protected)", policy.table)
                continue

            cutoff, floor = effective_cutoff(conn, policy)
            entry["cutoff"] = cutoff
            if floor:
                entry["lock_floor"] = floor
            deleted_total = 0
            batches = 0

            while batches < max_batches and not _budget_exhausted():
                try:
                    conn.execute("BEGIN IMMEDIATE")
                    n = _delete_one_batch(conn, policy, cutoff, batch_sz)
                    conn.commit()
                except sqlite3.OperationalError as exc:
                    conn.rollback()
                    message = str(exc).lower()
                    if cooperative and "locked" in message:
                        entry["deferred"] = "writer_busy"
                        summary.setdefault("stopped_early", "writer_busy")
                        break
                    if "interrupt" in message:
                        entry["deferred"] = "run_time_budget"
                        summary.setdefault("stopped_early", "run_time_budget")
                        break
                    raise
                except Exception:
                    conn.rollback()
                    raise

                if n <= 0:
                    break
                deleted_total += n
                batches += 1
                if n < batch_sz:
                    break
                time.sleep(0.05 if cooperative else 0.01)

            entry["deleted"] = deleted_total
            entry["batches"] = batches
            entry["status"] = "partial" if entry.get("deferred") else ("ok" if deleted_total or batches == 0 else "partial")
            summary["total_deleted"] += deleted_total

            if deleted_total:
                logger.info(
                    "LARGE_TABLE_RETENTION: %s deleted=%d batches=%d cutoff=%s keep_days=%d",
                    policy.table,
                    deleted_total,
                    batches,
                    cutoff,
                    policy.keep_days,
                )
            else:
                logger.info(
                    "LARGE_TABLE_RETENTION: %s nothing to delete (keep_days=%d cutoff=%s)",
                    policy.table,
                    policy.keep_days,
                    cutoff,
                )

    if cooperative:
        try:
            _run()
        except sqlite3.OperationalError as exc:
            message = str(exc).lower()
            if "interrupt" in message:
                summary.setdefault("stopped_early", "run_time_budget")
            elif "locked" not in message:
                raise
            else:
                summary.setdefault("stopped_early", "writer_busy")
    else:
        run_locked_retry(_run)
    summary["elapsed_sec"] = round(time.monotonic() - started, 3)
    return summary


def run_offline_integrity_check(db_path: str | Path) -> dict[str, Any]:
    """Offline-only read-only integrity_check. Caller must ensure Mystic is stopped."""
    path = Path(db_path)
    result: dict[str, Any] = {"path": str(path)}

    def _check() -> None:
        conn = sqlite3.connect(str(path), timeout=120.0)
        try:
            conn.execute("PRAGMA busy_timeout=30000;")
            ic = conn.execute("PRAGMA integrity_check").fetchone()
            result["integrity_check"] = ic[0] if ic else "unknown"
        finally:
            conn.close()

    run_locked_retry(_check)
    return result


def run_offline_vacuum_and_integrity(db_path: str | Path) -> dict[str, Any]:
    """Offline-only: integrity_check then VACUUM. Caller must ensure Mystic is stopped."""
    path = Path(db_path)
    result: dict[str, Any] = {"path": str(path)}

    def _vacuum() -> None:
        conn = sqlite3.connect(str(path), timeout=120.0)
        try:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA busy_timeout=30000;")
            ic = conn.execute("PRAGMA integrity_check").fetchone()
            result["integrity_check"] = ic[0] if ic else "unknown"
            if result["integrity_check"] != "ok":
                return
            conn.execute("VACUUM")
            conn.commit()
            result["vacuum"] = "ok"
        finally:
            conn.close()

    run_locked_retry(_vacuum)
    return result


if __name__ == "__main__":
    import argparse
    import json
    import sys

    from backend.database_schema import DATABASE_PATH

    parser = argparse.ArgumentParser(description="Large-table SQLite retention (offline-capable)")
    parser.add_argument("--db", default=str(DATABASE_PATH))
    parser.add_argument("--unlimited", action="store_true", help="Delete until caught up (offline)")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Report what would be deleted and exit without touching the database",
    )
    parser.add_argument(
        "--integrity-check",
        action="store_true",
        help="Run integrity_check after retention (offline only, no VACUUM)",
    )
    parser.add_argument(
        "--vacuum",
        action="store_true",
        help="Run integrity_check + VACUUM after retention (offline only, Mystic stopped)",
    )
    args = parser.parse_args()

    if args.dry_run:
        print(json.dumps({"retention": retention_dry_run(args.db), "storage": storage_report(args.db)}, indent=2))
        sys.exit(0)

    before = Path(args.db).stat().st_size if Path(args.db).is_file() else 0
    out = run_large_table_retention(args.db, unlimited=args.unlimited)
    after_ret = Path(args.db).stat().st_size if Path(args.db).is_file() else 0
    out["size_before_bytes"] = before
    out["size_after_retention_bytes"] = after_ret

    if args.integrity_check:
        ic = run_offline_integrity_check(args.db)
        out["integrity"] = ic
        if ic.get("integrity_check") != "ok":
            print(json.dumps(out, indent=2))
            sys.exit(f"integrity_check failed: {ic.get('integrity_check')!r}")

    if args.vacuum:
        vac = run_offline_vacuum_and_integrity(args.db)
        out["vacuum_result"] = vac
        out["size_after_vacuum_bytes"] = Path(args.db).stat().st_size
        if vac.get("integrity_check") != "ok":
            print(json.dumps(out, indent=2))
            sys.exit(f"integrity_check failed: {vac.get('integrity_check')!r}")
        if vac.get("vacuum") != "ok":
            print(json.dumps(out, indent=2))
            sys.exit("VACUUM did not complete")

    print(json.dumps(out, indent=2))
    sys.exit(0 if "error" not in out else 1)
