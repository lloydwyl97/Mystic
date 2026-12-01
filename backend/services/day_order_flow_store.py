"""Persistence for tape-derived DAY order flow.

`day_order_flow_bars` holds one row per symbol per 15-minute bar on the same
grid as the DAY decision clock, so it joins to `ai_inference_log` and to the
candidate matrix on symbol and bar time.

Write-only capture. No live model or exit path reads this table; it exists so a
future entry artifact can be trained on real signed volume instead of the
`sign(close - open)` proxy that is correctly zeroed today.

Timestamp semantics on each row:
- `bar_open_epoch` / `ts_utc`: 15-minute bar open. Expected bar close is
  `bar_open_epoch + bar_sec`.
- `first_available_at_utc`: first durable DB write of the bar (may be a
  forming/partial bar if written while `now < bar_close`). Never overwritten;
  pre-existing historical rows remain NULL.
- `first_finalized_at_utc`: first durable DB write that occurred at or after
  `bar_open_epoch + bar_sec` (when the full 15-minute window had elapsed).
  Never overwritten once set; pre-existing historical rows remain NULL.
- `finalized_revision_count`: count of subsequent post-close upserts that
  actually changed a stored aggregate (`trade_count`, `buy_qty`, `sell_qty`,
  `cvd_qty`, `imbalance`, or `notional_imbalance`) after `first_finalized_at_utc`
  was already set.
- `last_aggregate_revised_at_utc`: UTC timestamp of the most recent post-close
  aggregate revision, or NULL if finalized aggregates never changed.
- `updated_at_utc`: most recent collector upsert touch.
"""

from __future__ import annotations

import logging
import sqlite3
import time
from datetime import datetime, timezone
from typing import Any

from backend.database_schema import DATABASE_PATH

logger = logging.getLogger(__name__)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS day_order_flow_bars (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    symbol TEXT NOT NULL,
    bar_open_epoch INTEGER NOT NULL,
    bar_sec INTEGER NOT NULL DEFAULT 900,
    ts_utc TEXT NOT NULL,
    trade_count INTEGER NOT NULL DEFAULT 0,
    buy_qty REAL NOT NULL DEFAULT 0,
    sell_qty REAL NOT NULL DEFAULT 0,
    buy_notional REAL NOT NULL DEFAULT 0,
    sell_notional REAL NOT NULL DEFAULT 0,
    cvd_qty REAL NOT NULL DEFAULT 0,
    cvd_notional REAL NOT NULL DEFAULT 0,
    imbalance REAL NOT NULL DEFAULT 0,
    notional_imbalance REAL NOT NULL DEFAULT 0,
    vwap REAL NOT NULL DEFAULT 0,
    first_price REAL NOT NULL DEFAULT 0,
    last_price REAL NOT NULL DEFAULT 0,
    first_print_epoch REAL NOT NULL DEFAULT 0,
    last_print_epoch REAL NOT NULL DEFAULT 0,
    coverage_sec REAL NOT NULL DEFAULT 0,
    flow_version INTEGER NOT NULL DEFAULT 1,
    updated_at_utc TEXT NOT NULL,
    first_available_at_utc TEXT,
    first_finalized_at_utc TEXT,
    finalized_revision_count INTEGER NOT NULL DEFAULT 0,
    last_aggregate_revised_at_utc TEXT,
    UNIQUE(symbol, bar_open_epoch)
);
CREATE INDEX IF NOT EXISTS ix_day_flow_bar ON day_order_flow_bars(bar_open_epoch);
CREATE INDEX IF NOT EXISTS ix_day_flow_sym_bar ON day_order_flow_bars(symbol, bar_open_epoch);
"""

_COLUMNS = (
    "symbol",
    "bar_open_epoch",
    "bar_sec",
    "trade_count",
    "buy_qty",
    "sell_qty",
    "buy_notional",
    "sell_notional",
    "cvd_qty",
    "cvd_notional",
    "imbalance",
    "notional_imbalance",
    "vwap",
    "first_price",
    "last_price",
    "first_print_epoch",
    "last_print_epoch",
    "coverage_sec",
    "flow_version",
)

_MIGRATIONS: tuple[tuple[str, str], ...] = (
    ("first_available_at_utc", "TEXT"),
    ("first_finalized_at_utc", "TEXT"),
    ("finalized_revision_count", "INTEGER NOT NULL DEFAULT 0"),
    ("last_aggregate_revised_at_utc", "TEXT"),
)

_AGG_CHANGE_EXPR = (
    "(day_order_flow_bars.trade_count != excluded.trade_count "
    "OR ABS(day_order_flow_bars.buy_qty - excluded.buy_qty) > 1e-12 "
    "OR ABS(day_order_flow_bars.sell_qty - excluded.sell_qty) > 1e-12 "
    "OR ABS(day_order_flow_bars.imbalance - excluded.imbalance) > 1e-12 "
    "OR ABS(day_order_flow_bars.notional_imbalance - excluded.notional_imbalance) > 1e-12)"
)

_tables_ready = False
_ready_paths: set[str] = set()


def _now_iso(now: float | None = None) -> str:
    if now is None:
        return datetime.now(timezone.utc).isoformat()
    return datetime.fromtimestamp(float(now), tz=timezone.utc).isoformat()


def _parse_iso_epoch(ts: str) -> float:
    dt = datetime.fromisoformat(str(ts).replace("Z", "+00:00"))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.timestamp()


def ensure_order_flow_tables(db_path: str = DATABASE_PATH) -> None:
    global _tables_ready
    if _tables_ready and db_path in _ready_paths:
        return
    try:
        with sqlite3.connect(db_path, timeout=10) as conn:
            conn.executescript(_SCHEMA)
            cols = {row[1] for row in conn.execute("PRAGMA table_info(day_order_flow_bars)")}
            for col_name, col_def in _MIGRATIONS:
                if col_name not in cols:
                    conn.execute(f"ALTER TABLE day_order_flow_bars ADD COLUMN {col_name} {col_def}")
            conn.commit()
        _tables_ready = True
        _ready_paths.add(db_path)
    except sqlite3.Error:
        logger.warning("day_order_flow_bars schema init failed", exc_info=True)


def upsert_bar_rows(
    rows: list[dict[str, Any]],
    db_path: str = DATABASE_PATH,
    *,
    available_at_utc: str | None = None,
) -> int:
    """Insert or refresh bar-flow rows while preserving partial vs finalized provenance.

    - ``first_available_at_utc`` is stamped only on initial INSERT; existing rows
      (including historical NULL rows) are never overwritten.
    - ``first_finalized_at_utc`` is stamped only when the write timestamp is at or
      after ``bar_open_epoch + bar_sec`` AND the row was not previously finalized
      (and only for rows that have a verified ``first_available_at_utc``, so
      pre-existing historical NULL rows are never retroactively stamped).
    - ``finalized_revision_count`` and ``last_aggregate_revised_at_utc`` advance
      only when an already-finalized bar receives a later post-close aggregate change.
    """
    if not rows:
        return 0
    ensure_order_flow_tables(db_path)
    now_iso = str(available_at_utc) if available_at_utc is not None else _now_iso()
    now_epoch = _parse_iso_epoch(now_iso)
    placeholders = ",".join("?" for _ in _COLUMNS)
    updates = ",".join(f"{c}=excluded.{c}" for c in _COLUMNS if c not in ("symbol", "bar_open_epoch"))
    sql = (
        f"INSERT INTO day_order_flow_bars "
        f"({','.join(_COLUMNS)}, ts_utc, updated_at_utc, first_available_at_utc, first_finalized_at_utc, finalized_revision_count, last_aggregate_revised_at_utc) "
        f"VALUES ({placeholders},?,?,?, ?, 0, NULL) "
        f"ON CONFLICT(symbol, bar_open_epoch) DO UPDATE SET "
        f"finalized_revision_count = CASE "
        f"WHEN day_order_flow_bars.first_finalized_at_utc IS NOT NULL AND {_AGG_CHANGE_EXPR} "
        f"THEN COALESCE(day_order_flow_bars.finalized_revision_count, 0) + 1 "
        f"ELSE COALESCE(day_order_flow_bars.finalized_revision_count, 0) END, "
        f"last_aggregate_revised_at_utc = CASE "
        f"WHEN day_order_flow_bars.first_finalized_at_utc IS NOT NULL AND {_AGG_CHANGE_EXPR} "
        f"THEN excluded.updated_at_utc "
        f"ELSE day_order_flow_bars.last_aggregate_revised_at_utc END, "
        f"first_finalized_at_utc = CASE "
        f"WHEN day_order_flow_bars.first_finalized_at_utc IS NOT NULL THEN day_order_flow_bars.first_finalized_at_utc "
        f"WHEN day_order_flow_bars.first_available_at_utc IS NOT NULL AND excluded.first_finalized_at_utc IS NOT NULL THEN excluded.first_finalized_at_utc "
        f"ELSE NULL END, "
        f"{updates}, "
        f"updated_at_utc = excluded.updated_at_utc"
    )
    payload = []
    for r in rows:
        bar_open = int(r.get("bar_open_epoch") or 0)
        if bar_open <= 0 or not r.get("symbol"):
            continue
        bar_sec = int(r.get("bar_sec") or 900)
        bar_iso = datetime.fromtimestamp(bar_open, tz=timezone.utc).isoformat()
        finalized_iso = now_iso if now_epoch >= float(bar_open + bar_sec) else None
        payload.append((*tuple(r.get(c) for c in _COLUMNS), bar_iso, now_iso, now_iso, finalized_iso))
    if not payload:
        return 0
    try:
        with sqlite3.connect(db_path, timeout=20) as conn:
            conn.executemany(sql, payload)
            conn.commit()
        return len(payload)
    except sqlite3.Error:
        logger.warning("day_order_flow_bars upsert failed", exc_info=True)
        return 0


def collect_symbol(
    symbol: str,
    *,
    lookback_sec: float,
    now: float | None = None,
    db_path: str = DATABASE_PATH,
    client: Any | None = None,
) -> int:
    """Read the retained tape for one symbol and persist its bar flow."""
    from backend.services.day_order_flow_tape import bar_flow_rows

    now_ts = float(now if now is not None else time.time())
    rows = bar_flow_rows(
        symbol,
        since_ts=now_ts - float(lookback_sec),
        until_ts=now_ts,
        client=client,
    )
    return upsert_bar_rows(rows, db_path=db_path, available_at_utc=_now_iso(now_ts))


def coverage_summary(db_path: str = DATABASE_PATH) -> list[dict[str, Any]]:
    """Per-symbol row counts and bar range, for verifying capture is alive."""
    ensure_order_flow_tables(db_path)
    try:
        with sqlite3.connect(db_path, timeout=10) as conn:
            cur = conn.execute(
                """
                SELECT symbol, COUNT(*), MIN(bar_open_epoch), MAX(bar_open_epoch),
                       SUM(trade_count), AVG(imbalance),
                       SUM(CASE WHEN trade_count > 0 THEN 1 ELSE 0 END)
                FROM day_order_flow_bars GROUP BY symbol ORDER BY symbol
                """
            ).fetchall()
    except sqlite3.Error:
        logger.warning("day_order_flow_bars coverage query failed", exc_info=True)
        return []
    return [
        {
            "symbol": r[0],
            "bars": int(r[1] or 0),
            "first_bar_epoch": int(r[2] or 0),
            "last_bar_epoch": int(r[3] or 0),
            "prints": int(r[4] or 0),
            "avg_imbalance": float(r[5] or 0.0),
            "bars_with_prints": int(r[6] or 0),
        }
        for r in cur
    ]
