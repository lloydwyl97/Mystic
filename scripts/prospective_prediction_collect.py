#!/usr/bin/env python3
"""Diagnostic-only prospective prediction collector.

Runs completely outside the portfolio engine (`cron` or standalone). Opens the
trading database strictly read-only (`mode=ro`). The adaptive cycle writes
only to its sibling research database and has no trading authority.

Exit semantics:
- Returns non-zero (`2`) on uncaught collection failures after durably recording
  the failure into `collector_heartbeat` and `collector_health.json`, so
  persistent failures are never silently concealed by a zero exit code.
- Because this runs as a standalone cron process completely separate from the
  portfolio engine, a non-zero exit code never affects Mystic trading services.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import logging
import os
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from backend.database_schema import DATABASE_PATH
from backend.research.adaptive_cycle import run_adaptive_cycle
from backend.research.adaptive_predecision import issue_predecision
from backend.research.hyperliquid_collector import DEFAULT_DERIVATIVES_DB
from backend.research.prospective_collector import (
    DEFAULT_HEALTH_PATH,
    DEFAULT_WEIGHTS_PATH,
    _parse_epoch,
    load_or_fit_frozen_models,
    run_collection_cycle,
    write_health_snapshot,
)
from backend.research.prospective_ledger import (
    DEFAULT_PATH,
    MODEL_DIGEST,
    MODEL_VERSION,
    audit_prospective_net_integrity,
    connect,
    record_collector_heartbeat,
)
from backend.research.verified_replay_evidence import run_paired_validation

logger = logging.getLogger("prospective_prediction_collect")


def _utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


def _print_summary(ledger_path: Path, health_path: Path) -> int:
    conn = connect(ledger_path)
    try:
        total, pending, resolved = conn.execute(
            "SELECT COUNT(*), SUM(CASE WHEN outcome_status='PENDING' THEN 1 ELSE 0 END), SUM(CASE WHEN outcome_status='RESOLVED' THEN 1 ELSE 0 END) FROM research_predictions"
        ).fetchone()
        by_prov = conn.execute(
            "SELECT COALESCE(effective_resolved_provenance, effective_execution_provenance), outcome_status, COUNT(*) FROM effective_research_predictions GROUP BY 1, 2 ORDER BY 1, 2"
        ).fetchall()
        by_timing = conn.execute("SELECT COALESCE(effective_forecast_timing_class, 'UNKNOWN'), COUNT(*) FROM effective_research_predictions GROUP BY 1 ORDER BY 1").fetchall()
        net_audit = audit_prospective_net_integrity(conn)
        hb = conn.execute("SELECT * FROM collector_heartbeat WHERE id=1").fetchone()
        integrity = conn.execute("PRAGMA quick_check").fetchone()[0]
    finally:
        conn.close()
    print(
        json.dumps(
            {
                "ledger_path": str(ledger_path),
                "health_path": str(health_path),
                "model_version": MODEL_VERSION,
                "model_digest": MODEL_DIGEST,
                "db_integrity": integrity,
                "db_size_bytes": ledger_path.stat().st_size if ledger_path.exists() else 0,
                "total": int(total or 0),
                "pending": int(pending or 0),
                "resolved": int(resolved or 0),
                "capture_timing_groups": [{"timing_class": r[0], "count": int(r[1])} for r in by_timing],
                "groups": [{"provenance": r[0], "status": r[1], "count": int(r[2])} for r in by_prov],
                "net_integrity_audit": net_audit,
                "heartbeat": dict(hb) if hb is not None else None,
            }
        )
    )
    return 0


def _record_failure(ledger_path: Path, health_path: Path, err_text: str) -> None:
    now_iso = _utcnow()
    consec = 1
    try:
        conn = connect(ledger_path)
        try:
            prev = conn.execute("SELECT consecutive_failures FROM collector_heartbeat WHERE id=1").fetchone()
            consec = (int(prev[0] or 0) + 1) if prev is not None else 1
            record_collector_heartbeat(
                conn,
                {
                    "last_run_at_utc": now_iso,
                    "last_success_at_utc": None,
                    "last_resolution_at_utc": None,
                    "last_status": "ERROR",
                    "consecutive_failures": consec,
                    "failure_inc": 1,
                    "last_error": err_text[:500],
                },
            )
        finally:
            conn.close()
    except Exception:
        logger.warning("collector_heartbeat failure write skipped", exc_info=True)

    try:
        write_health_snapshot(
            health_path,
            {
                "status": "ERROR",
                "captured_at_utc": now_iso,
                "consecutive_failures": consec,
                "last_error": err_text[:500],
            },
        )
    except Exception:
        logger.warning("collector_health.json failure write skipped", exc_info=True)


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--trading-db", default=DATABASE_PATH)
    ap.add_argument("--ledger-db", default=str(DEFAULT_PATH))
    ap.add_argument("--weights-cache", default=str(DEFAULT_WEIGHTS_PATH))
    ap.add_argument("--health-file", default=str(DEFAULT_HEALTH_PATH))
    ap.add_argument("--derivatives-db", default=str(DEFAULT_DERIVATIVES_DB))
    ap.add_argument("--lock-file", default="/tmp/mystic_prospective_collector.flock")
    ap.add_argument("--scan-bars", type=int, default=3)
    ap.add_argument("--summary-only", action="store_true")
    ap.add_argument("--adaptive-state", type=Path)
    ap.add_argument("--replay-start", help="Run a descriptive paired replay starting at this UTC cutoff")
    args = ap.parse_args()

    ledger_path = Path(args.ledger_db)
    health_path = Path(args.health_file)
    try:
        if args.summary_only:
            return _print_summary(ledger_path, health_path)

        lock_path = Path(args.lock_file)
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        with lock_path.open("w") as lock_fh:
            try:
                fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                print(json.dumps({"status": "LOCK_BUSY", "captured_at_utc": _utcnow()}))
                return 0
            models = load_or_fit_frozen_models(args.trading_db, weights_path=args.weights_cache)
            summary = run_collection_cycle(
                trading_db_path=args.trading_db,
                ledger_path=ledger_path,
                health_path=health_path,
                derivatives_db_path=args.derivatives_db,
                models=models,
                recent_scan_bars=args.scan_bars,
            )
            print(json.dumps(summary))
            try:
                adaptive_path = args.adaptive_state or ledger_path.with_suffix(".adaptive.db")
                adaptive = run_adaptive_cycle(
                    args.trading_db,
                    ledger_path,
                    adaptive_path,
                )
                forward = issue_predecision(args.trading_db, ledger_path, adaptive_path)
            except Exception:
                logger.exception("ADAPTIVE_RESEARCH_FAILURE")
                return 3
            print(json.dumps({"adaptive_cycle": adaptive}))
            print(json.dumps({"predecision": forward}))
            try:
                start = _parse_epoch(args.replay_start) if args.replay_start else None
                if args.replay_start and not start:
                    ap.error("--replay-start requires a valid UTC time")
                paired = run_paired_validation(args.trading_db, ledger_path, adaptive_path, force_baseline=start is not None, start_after=start)
            except Exception:
                logger.exception("PAIRED_RESEARCH_FAILURE")
                return 4
            print(json.dumps({"paired_replay": paired}))
        return 0
    except Exception as exc:
        err_msg = f"{type(exc).__name__}: {exc}"
        logger.error("COLLECTOR_FAILURE %s\n%s", err_msg, traceback.format_exc())
        _record_failure(ledger_path, health_path, err_msg)
        print(json.dumps({"status": "ERROR", "captured_at_utc": _utcnow(), "error": err_msg}))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
