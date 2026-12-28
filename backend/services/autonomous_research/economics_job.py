"""Bounded read-only action research job for the existing learning worker.

The report is an economic evaluation artifact, not a model/order authority.
It uses only matured receipts and never blocks the training/portfolio loops.
"""

from __future__ import annotations

import json
import logging
import os
import sqlite3
import subprocess
import sys
import tempfile
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

logger = logging.getLogger(__name__)
PROSPECTIVE_SINCE = "2026-12-24T00:04:05+00:00"
REPORT_INTERVAL_SEC = 6 * 60 * 60
EVALUATOR_TIMEOUT_SEC = 180
REPORT_VERSION = 3


def _iso(now: float) -> str:
    return datetime.fromtimestamp(now, timezone.utc).isoformat()


def evidence_receipt(paper_db: Path) -> list[list]:
    """Cheap ledger watermark; no writes, no price traffic or invented receipts."""
    with closing(sqlite3.connect(paper_db.resolve().as_uri() + "?mode=ro", uri=True, timeout=5)) as db:
        db.execute("PRAGMA query_only=ON")
        db.execute("BEGIN")
        return [
            list(db.execute(q).fetchone())
            for q in (
                "SELECT COUNT(*), MAX(closed_at), COUNT(model_digest) FROM paper_forecast_error_log",
                "SELECT COUNT(*), MAX(created_at) FROM market_role_trade_outcomes",
                "SELECT COUNT(*), MAX(available_at) FROM paper_counterfactual_outcomes WHERE price_basis='size_executable_quote' AND execution_revision>=2",
            )
        ]


def _read_previous(path: Path) -> dict:
    try:
        obj = json.loads(path.read_text())
        if isinstance(obj, dict) and obj.get("schedule", {}).get("version") == REPORT_VERSION:
            return obj
    except (OSError, ValueError, AttributeError):
        pass
    return {}


def _atomic_write(path: Path, report: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, prefix=".economics-", suffix=".tmp", delete=False) as fp:
            temp = Path(fp.name)
            json.dump(report, fp, indent=2, allow_nan=False)
            fp.write("\n")
            fp.flush()
            os.fsync(fp.fileno())
        temp.replace(path)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def run_due(paper_db: Path, market_db: Path, report_path: Path, now: float) -> dict:
    """Run at most once per six hours with new evidence; failure retains last good report."""
    previous = _read_previous(report_path)
    schedule = previous.get("schedule", {})
    last = schedule.get("completed_as_of_epoch")
    if isinstance(last, (float, int)) and 0 <= now - last < REPORT_INTERVAL_SEC:
        return {"status": "not_due"}
    receipt = evidence_receipt(paper_db)
    if receipt == schedule.get("receipt"):
        return {"status": "unchanged"}
    # Separate low-priority single-thread process, minimal environment, no order credentials.
    command = [
        "nice",
        "-n",
        "10",
        sys.executable,
        "-m",
        "backend.services.autonomous_research.verified_action_economics",
        "--paper-db",
        str(paper_db.resolve()),
        "--market-db",
        str(market_db.resolve()),
        "--as-of",
        _iso(now),
        "--prospective-since",
        PROSPECTIVE_SINCE,
    ]
    env = {"PATH": os.defpath, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "PYTHONNOUSERSITE": "1"}
    # No shell, no inherited auth environment, no network use in evaluator.
    proc = subprocess.run(command, env=env, capture_output=True, text=True, check=True, timeout=EVALUATOR_TIMEOUT_SEC)
    report = json.loads(proc.stdout)
    if (
        report.get("as_of") != _iso(now)
        or report.get("prospective_since") != PROSPECTIVE_SINCE
        or report.get("authority_changed") is not False
        or report.get("promotion_supported") is not False
        or set(report.get("prospective_per_engine", {})) != {"DAY_V2", "SCALP_V2"}
    ):
        raise ValueError("economic report failed scope/provenance validation")
    if any(set(row) != {"BUY_actual", "BUY_unfilled", "BUY_unfilled_receipt_qualified", "HOLD"} for row in report["prospective_per_engine"].values()):
        raise ValueError("incomplete economic report heads")
    heads = {
        engine: {head: {"eligible": value["eligible"], "scored": value["scored"], "calibrated_bps": value["metrics"]["calibrated"]["net_opportunity_bps"]} for head, value in row.items()}
        for engine, row in report["prospective_per_engine"].items()
    }
    followthrough = report.get("early_sell_followthrough", {})
    if followthrough.get("promotion_supported") is not False or followthrough.get("authority_changed") is not False or set(followthrough.get("per_engine", {})) != {"DAY_V2", "SCALP_V2"}:
        raise ValueError("incomplete or unauthorized exit followthrough report")
    exit_summary = {
        engine: {cohort: {k: data[cohort][k] for k in ("observed", "complete_sampled_paths", "terminal_only", "mean_incremental_net_bps")} for cohort in ("development", "prospective")}
        for engine, data in followthrough["per_engine"].items()
    }
    report["schedule"] = {"version": REPORT_VERSION, "completed_as_of_epoch": now, "receipt": receipt, "interval_sec": REPORT_INTERVAL_SEC}
    _atomic_write(report_path, report)
    return {"status": "completed", "as_of": report["as_of"], "prospective": heads, "early_sell_followthrough": exit_summary, "promotion_supported": False}
