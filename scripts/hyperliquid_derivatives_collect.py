#!/usr/bin/env python3
"""Read-only Hyperliquid 4-coin (`BTC`, `ETH`, `SOL`, `XRP`) derivatives collector.

Runs completely outside the portfolio engine (`cron` or standalone). Opens the
trading database strictly read-only (`mode=ro` only for Binance.US spot basis)
and writes exclusively to `/home/mystic/mystic_research/derivatives_intel.db` +
`hyperliquid_health.json`.

Returns exit code `2` on uncaught errors after recording the failure to
`hyperliquid_heartbeat` and `hyperliquid_health.json` so persistent failures
are never concealed by a zero exit code.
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
from backend.research.hyperliquid_collector import (
    DEFAULT_DERIVATIVES_DB,
    DEFAULT_DERIVATIVES_HEALTH,
    backfill_funding_history,
    collect_live_snapshot,
    connect_derivatives_db,
    record_derivatives_heartbeat,
    write_derivatives_health,
)

logger = logging.getLogger("hyperliquid_derivatives_collect")


def _utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


def _record_failure(db_path: Path, health_path: Path, err_msg: str) -> None:
    now_iso = _utcnow()
    consec = 1
    try:
        conn = connect_derivatives_db(db_path)
        try:
            prev = conn.execute("SELECT consecutive_failures FROM hyperliquid_heartbeat WHERE id=1").fetchone()
            consec = (int(prev[0] or 0) + 1) if prev is not None else 1
            record_derivatives_heartbeat(
                conn,
                {
                    "last_run_at_utc": now_iso,
                    "last_success_at_utc": None,
                    "last_status": "ERROR",
                    "consecutive_failures": consec,
                    "failure_inc": 1,
                    "last_error": err_msg[:500],
                },
            )
        finally:
            conn.close()
    except Exception:
        logger.warning("hyperliquid_heartbeat failure write skipped", exc_info=True)

    try:
        write_derivatives_health(
            health_path,
            {
                "status": "ERROR",
                "captured_at_utc": now_iso,
                "consecutive_failures": consec,
                "last_error": err_msg[:500],
            },
        )
    except Exception:
        logger.warning("hyperliquid_health.json failure write skipped", exc_info=True)


def _print_summary(db_path: Path, health_path: Path) -> int:
    conn = connect_derivatives_db(db_path)
    try:
        snaps = conn.execute("SELECT coin, COUNT(*) n, MIN(first_available_at_utc) min_ts, MAX(first_available_at_utc) max_ts FROM hyperliquid_snapshots GROUP BY coin ORDER BY coin").fetchall()
        fund = conn.execute("SELECT coin, COUNT(*) n, MIN(ts_utc) min_ts, MAX(ts_utc) max_ts FROM hyperliquid_funding_history GROUP BY coin ORDER BY coin").fetchall()
        hb = conn.execute("SELECT * FROM hyperliquid_heartbeat WHERE id=1").fetchone()
        integrity = conn.execute("PRAGMA quick_check").fetchone()[0]
    finally:
        conn.close()
    print(
        json.dumps(
            {
                "derivatives_db": str(db_path),
                "health_path": str(health_path),
                "db_integrity": integrity,
                "db_size_bytes": db_path.stat().st_size if db_path.exists() else 0,
                "snapshots": [dict(r) for r in snaps],
                "funding_history": [dict(r) for r in fund],
                "heartbeat": dict(hb) if hb is not None else None,
            }
        )
    )
    return 0


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--trading-db", default=DATABASE_PATH)
    ap.add_argument("--derivatives-db", default=str(DEFAULT_DERIVATIVES_DB))
    ap.add_argument("--health-file", default=str(DEFAULT_DERIVATIVES_HEALTH))
    ap.add_argument("--lock-file", default="/tmp/mystic_hyperliquid_collector.flock")
    ap.add_argument("--backfill-funding-since", default="")
    ap.add_argument("--summary-only", action="store_true")
    args = ap.parse_args()

    db_path = Path(args.derivatives_db)
    health_path = Path(args.health_file)
    try:
        if args.summary_only:
            return _print_summary(db_path, health_path)

        lock_path = Path(args.lock_file)
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        with lock_path.open("w") as lock_fh:
            try:
                fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                print(json.dumps({"status": "LOCK_BUSY", "captured_at_utc": _utcnow()}))
                return 0
            out: dict[str, object] = {}
            if args.backfill_funding_since:
                out["backfill_inserted"] = backfill_funding_history(
                    derivatives_db_path=db_path,
                    start_utc=args.backfill_funding_since,
                )
            snap_summary = collect_live_snapshot(
                derivatives_db_path=db_path,
                trading_db_path=args.trading_db,
                health_path=health_path,
            )
            out.update(snap_summary)
            print(json.dumps(out))
        return 0
    except Exception as exc:
        err_msg = f"{type(exc).__name__}: {exc}"
        logger.error("HYPERLIQUID_COLLECTOR_FAILURE %s\n%s", err_msg, traceback.format_exc())
        _record_failure(db_path, health_path, err_msg)
        print(json.dumps({"status": "ERROR", "captured_at_utc": _utcnow(), "error": err_msg}))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
