#!/usr/bin/env python3
"""Standalone runner & non-intrusive daemon supervisor for the Hyperliquid WS 4-coin collector.

Runs completely outside Mystic's live trading engine and never touches `mystic_trading.db`
or `start_mystic.sh`. Supports:
  - `run`    : run foreground async WebSocket collector (with single-instance flock)
  - `ensure` : idempotently spawn background collector if not already running & healthy
  - `stop`   : cleanly signal `SIGTERM` to background collector so partial bars flush
  - `status` : print JSON summary of 1m WS bars, dedup overlap, heartbeat, and retention plan
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import fcntl
import json
import logging
import os
import signal
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from backend.research.hyperliquid_collector import COINS, DEFAULT_DERIVATIVES_DB
from backend.research.hyperliquid_ws_collector import (
    DEFAULT_WS_HEALTH_PATH,
    DEFAULT_WS_LOCK_PATH,
    HYPERLIQUID_WS_URL,
    combine_deduplicated_trade_flow,
    connect_ws_research_db,
    plan_retention_archive,
    run_ws_collector,
)

logger = logging.getLogger("hyperliquid_ws_collect")


def _utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    cmdline_path = Path(f"/proc/{pid}/cmdline")
    if cmdline_path.exists():
        raw = cmdline_path.read_bytes().decode("utf-8", errors="ignore")
        return "hyperliquid_ws_collect.py" in raw
    return True


def _read_lock_pid(lock_path: Path) -> int | None:
    if not lock_path.exists():
        return None
    try:
        txt = lock_path.read_text(encoding="utf-8").strip()
        return int(txt) if txt else None
    except (OSError, ValueError):
        return None


def _cmd_status(db_path: Path, health_path: Path, lock_path: Path) -> int:
    pid = _read_lock_pid(lock_path)
    alive = _pid_alive(pid) if pid else False
    conn = connect_ws_research_db(db_path)
    try:
        bars_by_coin = [
            dict(r)
            for r in conn.execute(
                """
                SELECT coin,
                       COUNT(*) AS total_bars,
                       SUM(CASE WHEN first_finalized_available_at_utc IS NOT NULL THEN 1 ELSE 0 END) AS finalized_bars,
                       SUM(COALESCE(trade_count, 0)) AS unique_trades,
                       ROUND(SUM(COALESCE(aggr_buy_ntl, 0.0)), 2) AS buy_ntl_usd,
                       ROUND(SUM(COALESCE(aggr_sell_ntl, 0.0)), 2) AS sell_ntl_usd,
                       ROUND(SUM(COALESCE(net_aggr_flow_ntl, 0.0)), 2) AS net_flow_usd,
                       SUM(duplicate_obs_count) AS duplicate_obs,
                       SUM(late_trade_count) AS late_trades,
                       MIN(bar_open_utc) AS first_bar_utc,
                       MAX(bar_close_utc) AS last_bar_utc
                FROM hyperliquid_ws_bars_1m
                GROUP BY coin
                ORDER BY coin
                """
            ).fetchall()
        ]
        cov_counts = [dict(r) for r in conn.execute("SELECT source_coverage, COUNT(*) AS n FROM hyperliquid_ws_bars_1m GROUP BY source_coverage ORDER BY source_coverage").fetchall()]
        hb = conn.execute("SELECT * FROM hyperliquid_ws_heartbeat WHERE id=1").fetchone()
        integrity = str(conn.execute("PRAGMA quick_check").fetchone()[0])
    finally:
        conn.close()

    now_ms = int(time.time() * 1000)
    cross_source = {
        c: combine_deduplicated_trade_flow(
            derivatives_db_path=db_path,
            coin=c,
            start_ms=now_ms - 3600 * 1000,
            end_ms=now_ms + 60_000,
        )
        for c in COINS
    }
    retention = plan_retention_archive(derivatives_db_path=db_path)
    print(
        json.dumps(
            {
                "daemon_pid": pid if alive else None,
                "daemon_alive": alive,
                "db_integrity": integrity,
                "health_path": str(health_path),
                "bars_by_coin": bars_by_coin,
                "coverage_breakdown": cov_counts,
                "heartbeat": dict(hb) if hb is not None else None,
                "last_hour_cross_source_dedup": cross_source,
                "retention_plan": retention,
            },
            indent=2,
        )
    )
    return 0


def _cmd_ensure(db_path: Path, health_path: Path, lock_path: Path, log_path: Path) -> int:
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    # Probe whether an active collector currently holds `LOCK_EX` on `lock_path`
    with lock_path.open("a+", encoding="utf-8") as probe_fh:
        try:
            fcntl.flock(probe_fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            pid = _read_lock_pid(lock_path)
            print(json.dumps({"action": "already_running", "pid": pid, "checked_at_utc": _utcnow()}))
            return 0
        else:
            fcntl.flock(probe_fh.fileno(), fcntl.LOCK_UN)

    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "run",
        "--derivatives-db",
        str(db_path),
        "--health-file",
        str(health_path),
        "--lock-file",
        str(lock_path),
    ]
    with log_path.open("a", encoding="utf-8") as log_fh:
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=log_fh,
            stderr=log_fh,
            start_new_session=True,
            close_fds=True,
        )
    print(json.dumps({"action": "started", "pid": proc.pid, "started_at_utc": _utcnow()}))
    return 0


def _cmd_stop(lock_path: Path) -> int:
    pid = _read_lock_pid(lock_path)
    if pid is None or not _pid_alive(pid):
        print(json.dumps({"action": "not_running", "pid": pid}))
        return 0
    os.kill(pid, signal.SIGTERM)
    for _ in range(40):
        if not _pid_alive(pid):
            break
        time.sleep(0.1)
    print(json.dumps({"action": "stopped", "pid": pid, "alive_after_sigterm": _pid_alive(pid)}))
    return 0


def _cmd_run(db_path: Path, health_path: Path, lock_path: Path, ws_url: str, duration_sec: float | None) -> int:
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    lock_fh = lock_path.open("a+", encoding="utf-8")
    try:
        fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print(json.dumps({"status": "SKIPPED_ALREADY_RUNNING", "checked_at_utc": _utcnow()}))
        lock_fh.close()
        return 0

    try:
        lock_fh.seek(0)
        lock_fh.truncate()
        lock_fh.write(f"{os.getpid()}\n")
        lock_fh.flush()
        summary = asyncio.run(
            run_ws_collector(
                derivatives_db_path=db_path,
                health_path=health_path,
                ws_url=ws_url,
                max_runtime_sec=duration_sec,
            )
        )
        print(json.dumps(summary))
        return 0
    except Exception as exc:
        err_msg = f"{type(exc).__name__}: {exc}"
        logger.error("HYPERLIQUID_WS_FATAL %s\n%s", err_msg, traceback.format_exc())
        with contextlib.suppress(Exception):
            health_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = health_path.with_suffix(".tmp")
            tmp.write_text(json.dumps({"status": "FATAL_ERROR", "captured_at_utc": _utcnow(), "last_error": err_msg[:500]}))
            tmp.replace(health_path)
        return 2
    finally:
        with contextlib.suppress(OSError):
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)
            lock_fh.close()


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    repo_root = Path(__file__).resolve().parent.parent
    default_log = repo_root / "logs" / "hyperliquid_ws.log"

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", nargs="?", default="status", choices=("run", "ensure", "stop", "status"))
    ap.add_argument("--derivatives-db", default=str(DEFAULT_DERIVATIVES_DB))
    ap.add_argument("--health-file", default=str(DEFAULT_WS_HEALTH_PATH))
    ap.add_argument("--lock-file", default=str(DEFAULT_WS_LOCK_PATH))
    ap.add_argument("--log-file", default=str(default_log))
    ap.add_argument("--ws-url", default=HYPERLIQUID_WS_URL)
    ap.add_argument("--duration-sec", type=float, default=None)
    args = ap.parse_args()

    db_path = Path(args.derivatives_db)
    health_path = Path(args.health_file)
    lock_path = Path(args.lock_file)
    log_path = Path(args.log_file)

    if args.mode == "status":
        return _cmd_status(db_path, health_path, lock_path)
    if args.mode == "ensure":
        return _cmd_ensure(db_path, health_path, lock_path, log_path)
    if args.mode == "stop":
        return _cmd_stop(lock_path)
    return _cmd_run(db_path, health_path, lock_path, args.ws_url, args.duration_sec)


if __name__ == "__main__":
    raise SystemExit(main())
