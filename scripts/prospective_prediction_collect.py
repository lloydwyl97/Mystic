#!/usr/bin/env python3
"""Diagnostic-only prospective prediction collector.

Runs completely outside the portfolio engine (`cron` or standalone). Opens the
trading database strictly read-only (`mode=ro`) and writes only to
`/home/mystic/mystic_research/prediction_ledger.db`. Any internal failure logs a
warning and exits cleanly without affecting Mystic trading services.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import logging
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from backend.database_schema import DATABASE_PATH
from backend.research.prospective_collector import DEFAULT_WEIGHTS_PATH, load_or_fit_frozen_models, run_collection_cycle
from backend.research.prospective_ledger import DEFAULT_PATH, MODEL_DIGEST, MODEL_VERSION, connect

logger = logging.getLogger("prospective_prediction_collect")


def _print_summary(ledger_path: Path) -> int:
    conn = connect(ledger_path)
    try:
        total, pending, resolved = conn.execute(
            "SELECT COUNT(*), SUM(CASE WHEN outcome_status='PENDING' THEN 1 ELSE 0 END), SUM(CASE WHEN outcome_status='RESOLVED' THEN 1 ELSE 0 END) FROM research_predictions"
        ).fetchone()
        by_prov = conn.execute("SELECT COALESCE(resolved_execution_provenance, execution_provenance), outcome_status, COUNT(*) FROM research_predictions GROUP BY 1, 2 ORDER BY 1, 2").fetchall()
    finally:
        conn.close()
    print(
        json.dumps(
            {
                "ledger_path": str(ledger_path),
                "model_version": MODEL_VERSION,
                "model_digest": MODEL_DIGEST,
                "total": int(total or 0),
                "pending": int(pending or 0),
                "resolved": int(resolved or 0),
                "groups": [{"provenance": r[0], "status": r[1], "count": int(r[2])} for r in by_prov],
            }
        )
    )
    return 0


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--trading-db", default=DATABASE_PATH)
    ap.add_argument("--ledger-db", default=str(DEFAULT_PATH))
    ap.add_argument("--weights-cache", default=str(DEFAULT_WEIGHTS_PATH))
    ap.add_argument("--lock-file", default="/tmp/mystic_prospective_collector.flock")
    ap.add_argument("--summary-only", action="store_true")
    args = ap.parse_args()

    try:
        ledger_path = Path(args.ledger_db)
        if args.summary_only:
            return _print_summary(ledger_path)

        lock_path = Path(args.lock_file)
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        with lock_path.open("w") as lock_fh:
            try:
                fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return 0
            models = load_or_fit_frozen_models(args.trading_db, weights_path=args.weights_cache)
            summary = run_collection_cycle(
                trading_db_path=args.trading_db,
                ledger_path=ledger_path,
                models=models,
            )
            print(json.dumps(summary))
        return 0
    except Exception:
        logger.warning("prospective collector cycle failed safely", exc_info=True)
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
