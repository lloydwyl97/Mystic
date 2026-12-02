"""Read-only Hyperliquid derivatives market-intelligence collector.

Captures public market positioning exclusively for Mystic's 4-coin universe
(`BTC`, `ETH`, `SOL`, `XRP`) into `/home/mystic/mystic_research/derivatives_intel.db`.

Causality, privacy, and isolation invariants:
- Read-only public POST `/info` queries only; zero wallet addresses, zero private
  keys, zero order endpoints, and any `users` field on public trade feeds is
  explicitly discarded before storage.
- Never opens the trading database with write permissions (`mode=ro` only to
  read latest closed Binance.US 1m spot price for `spot_perp_basis_bps`).
- Never imports or alters live trading signals, ranking, sizing, exits, or
  order execution.
- Stamps every live snapshot with `first_available_at_utc` at actual ingest time,
  records provider `book_server_time_ms` / `source_latency_sec`, deduplicates
  `recentTrades` via Hyperliquid's official composite trade identity
  `(block_time, coin, tid)` in `hyperliquid_seen_trades` (never assuming `tid`
  is monotonic, since `tid` is a 50-bit hash of `(buyer_oid, seller_oid)`),
  explicitly classifies `trade_flow_coverage` (`COMPLETE_INTERVAL_OVERLAP` vs
  `TRUNCATED_RECENT_SAMPLE_GAP` vs `INITIAL_RECENT_SAMPLE`), and labels historical
  funding rows with `provenance='HISTORICAL_BACKFILL'` vs `'LIVE_COLLECTOR'`.
"""

from __future__ import annotations

import contextlib
import fcntl
import json
import logging
import math
import sqlite3
import threading
import time
import urllib.request
from collections.abc import Iterator
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from backend.research.prospective_ledger import assert_research_path

logger = logging.getLogger(__name__)

HYPERLIQUID_INFO_URL = "https://api.hyperliquid.xyz/info"
COINS: tuple[str, ...] = ("BTC", "ETH", "SOL", "XRP")
DEFAULT_DERIVATIVES_DB = Path("/home/mystic/mystic_research/derivatives_intel.db")
DEFAULT_DERIVATIVES_HEALTH = Path("/home/mystic/mystic_research/hyperliquid_health.json")
SEEN_TRADE_RETENTION_MS = 24 * 3600 * 1000  # 24h durable composite (coin, time_ms, tid) window

_DB_THREAD_LOCKS_GUARD = threading.Lock()
_DB_THREAD_LOCKS: dict[str, threading.Lock] = {}


@contextlib.contextmanager
def _exclusive_db_collect_lock(db_path: Path) -> Iterator[None]:
    """Serialize concurrent in-process threads and cross-process collectors per DB path."""
    resolved = str(assert_research_path(db_path))
    with _DB_THREAD_LOCKS_GUARD:
        tlock = _DB_THREAD_LOCKS.setdefault(resolved, threading.Lock())
    lock_file = Path(f"{resolved}.collect.lock")
    lock_file.parent.mkdir(parents=True, exist_ok=True)
    with tlock, lock_file.open("a+", encoding="utf-8") as fh:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS hyperliquid_snapshots (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    coin TEXT NOT NULL,
    bucket_epoch INTEGER NOT NULL,
    observed_at_utc TEXT NOT NULL,
    first_available_at_utc TEXT NOT NULL,
    funding_rate REAL,
    premium REAL,
    open_interest REAL,
    open_interest_usd REAL,
    oi_delta_5m_pct REAL,
    oi_delta_15m_pct REAL,
    oi_delta_60m_pct REAL,
    oracle_px REAL,
    mark_px REAL,
    mid_px REAL,
    prev_day_px REAL,
    day_ntl_vlm REAL,
    binance_us_spot_px REAL,
    spot_quote_unit TEXT NOT NULL DEFAULT 'USDT',
    perp_quote_unit TEXT NOT NULL DEFAULT 'USDC_USD',
    spot_perp_basis_bps REAL,
    mark_oracle_basis_bps REAL,
    spread_bps REAL,
    book_imbalance_top5 REAL,
    book_imbalance_top20 REAL,
    book_server_time_ms INTEGER,
    source_latency_sec REAL,
    recent_trade_count INTEGER,
    recent_aggr_imbalance REAL,
    prev_seen_trade_count INTEGER,
    new_trade_count INTEGER,
    new_aggr_imbalance REAL,
    new_buy_ntl REAL,
    new_sell_ntl REAL,
    max_trade_tid INTEGER,
    sample_min_time_ms INTEGER,
    sample_max_time_ms INTEGER,
    sample_span_sec REAL,
    trade_flow_coverage TEXT,
    trade_dedup_method TEXT,
    UNIQUE(coin, bucket_epoch)
);
CREATE INDEX IF NOT EXISTS ix_hl_snap_coin_bucket ON hyperliquid_snapshots(coin, bucket_epoch);
CREATE INDEX IF NOT EXISTS ix_hl_snap_avail ON hyperliquid_snapshots(coin, first_available_at_utc);

CREATE TABLE IF NOT EXISTS hyperliquid_trade_cursor (
    coin TEXT PRIMARY KEY,
    last_tid INTEGER NOT NULL,
    last_time_ms INTEGER NOT NULL,
    updated_at_utc TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS hyperliquid_seen_trades (
    coin TEXT NOT NULL,
    time_ms INTEGER NOT NULL,
    tid INTEGER NOT NULL,
    trade_sig TEXT NOT NULL DEFAULT '',
    first_seen_at_utc TEXT NOT NULL,
    notional_usd REAL,
    side_code TEXT,
    PRIMARY KEY(coin, time_ms, tid, trade_sig)
);
CREATE INDEX IF NOT EXISTS ix_hl_seen_coin_time ON hyperliquid_seen_trades(coin, time_ms);

CREATE TABLE IF NOT EXISTS hyperliquid_poll_state (
    coin TEXT PRIMARY KEY,
    last_poll_min_time_ms INTEGER,
    last_poll_max_time_ms INTEGER,
    prune_floor_time_ms INTEGER NOT NULL DEFAULT 0,
    poll_count INTEGER NOT NULL DEFAULT 0,
    updated_at_utc TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS hyperliquid_funding_history (
    coin TEXT NOT NULL,
    time_ms INTEGER NOT NULL,
    ts_utc TEXT NOT NULL,
    funding_rate REAL NOT NULL,
    premium REAL NOT NULL,
    ingested_at_utc TEXT NOT NULL,
    provenance TEXT NOT NULL DEFAULT 'HISTORICAL_BACKFILL',
    PRIMARY KEY(coin, time_ms)
);
CREATE INDEX IF NOT EXISTS ix_hl_fund_coin_ts ON hyperliquid_funding_history(coin, time_ms);

CREATE TABLE IF NOT EXISTS hyperliquid_heartbeat (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    last_run_at_utc TEXT NOT NULL,
    last_success_at_utc TEXT,
    last_status TEXT NOT NULL,
    consecutive_failures INTEGER NOT NULL DEFAULT 0,
    total_runs INTEGER NOT NULL DEFAULT 0,
    total_failures INTEGER NOT NULL DEFAULT 0,
    last_error TEXT
);
"""

_SNAPSHOT_MIGRATIONS: tuple[tuple[str, str], ...] = (
    ("oi_delta_5m_pct", "REAL"),
    ("oi_delta_15m_pct", "REAL"),
    ("oi_delta_60m_pct", "REAL"),
    ("spot_quote_unit", "TEXT NOT NULL DEFAULT 'USDT'"),
    ("perp_quote_unit", "TEXT NOT NULL DEFAULT 'USDC_USD'"),
    ("book_server_time_ms", "INTEGER"),
    ("source_latency_sec", "REAL"),
    ("prev_seen_trade_count", "INTEGER"),
    ("new_trade_count", "INTEGER"),
    ("new_aggr_imbalance", "REAL"),
    ("new_buy_ntl", "REAL"),
    ("new_sell_ntl", "REAL"),
    ("max_trade_tid", "INTEGER"),
    ("sample_min_time_ms", "INTEGER"),
    ("sample_max_time_ms", "INTEGER"),
    ("sample_span_sec", "REAL"),
    ("trade_flow_coverage", "TEXT"),
    ("trade_dedup_method", "TEXT"),
)

_FUNDING_MIGRATIONS: tuple[tuple[str, str], ...] = (("provenance", "TEXT NOT NULL DEFAULT 'HISTORICAL_BACKFILL'"),)
_SEEN_TRADES_MIGRATIONS: tuple[tuple[str, str], ...] = (
    ("notional_usd", "REAL"),
    ("side_code", "TEXT"),
)


def _utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


def _safe_float(raw: Any) -> float | None:
    if raw is None:
        return None
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return None
    return val if math.isfinite(val) else None


def _safe_int(raw: Any) -> int | None:
    if raw is None:
        return None
    try:
        return int(raw)
    except (TypeError, ValueError):
        return None


def connect_derivatives_db(path: Path | str = DEFAULT_DERIVATIVES_DB) -> sqlite3.Connection:
    target = assert_research_path(Path(path))
    target.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(target), timeout=15.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.executescript(_SCHEMA_SQL)
    snap_cols = {row[1] for row in conn.execute("PRAGMA table_info(hyperliquid_snapshots)")}
    for col, col_def in _SNAPSHOT_MIGRATIONS:
        if col not in snap_cols:
            conn.execute(f"ALTER TABLE hyperliquid_snapshots ADD COLUMN {col} {col_def}")
    # Preserve all historical rows and explicitly tag pre-upgrade rows affected by
    # the invalid `tid > last_tid` monotonic assumption vs pre-cursor rows.
    conn.execute(
        """
        UPDATE hyperliquid_snapshots
        SET trade_dedup_method = 'LEGACY_MONOTONIC_TID_INVALID',
            trade_flow_coverage = COALESCE(trade_flow_coverage, 'UNKNOWN_LEGACY_MONOTONIC_TID')
        WHERE trade_dedup_method IS NULL AND new_trade_count IS NOT NULL
        """
    )
    conn.execute(
        """
        UPDATE hyperliquid_snapshots
        SET trade_dedup_method = 'PRE_CURSOR_NONE',
            trade_flow_coverage = COALESCE(trade_flow_coverage, 'SAMPLED_RECENT_NO_DEDUP')
        WHERE trade_dedup_method IS NULL AND new_trade_count IS NULL
        """
    )
    fund_cols = {row[1] for row in conn.execute("PRAGMA table_info(hyperliquid_funding_history)")}
    for col, col_def in _FUNDING_MIGRATIONS:
        if col not in fund_cols:
            conn.execute(f"ALTER TABLE hyperliquid_funding_history ADD COLUMN {col} {col_def}")
    seen_cols = {row[1] for row in conn.execute("PRAGMA table_info(hyperliquid_seen_trades)")}
    for col, col_def in _SEEN_TRADES_MIGRATIONS:
        if col not in seen_cols:
            conn.execute(f"ALTER TABLE hyperliquid_seen_trades ADD COLUMN {col} {col_def}")
    conn.commit()
    return conn


def post_hyperliquid_info(payload: dict[str, Any], *, timeout: float = 15.0, url: str = HYPERLIQUID_INFO_URL) -> Any:
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json", "User-Agent": "mystic-research/1.0"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _book_metrics(book_payload: Any) -> tuple[float | None, float | None, float | None, int | None]:
    """Return ``(spread_bps, top5_imbalance, top20_imbalance, book_server_time_ms)`` from `l2Book`."""
    if not isinstance(book_payload, dict):
        return None, None, None, None
    srv_ms = _safe_int(book_payload.get("time"))
    levels = book_payload.get("levels")
    if not isinstance(levels, list) or len(levels) < 2 or not levels[0] or not levels[1]:
        return None, None, None, srv_ms
    bids = levels[0]
    asks = levels[1]
    best_bid = _safe_float(bids[0].get("px")) if isinstance(bids[0], dict) else None
    best_ask = _safe_float(asks[0].get("px")) if isinstance(asks[0], dict) else None
    spread_bps = None
    if best_bid and best_ask and best_bid > 0 and best_ask >= best_bid:
        mid = 0.5 * (best_bid + best_ask)
        spread_bps = ((best_ask - best_bid) / mid) * 1e4

    def _imb(depth: int) -> float | None:
        b_sz = sum(_safe_float(x.get("sz")) or 0.0 for x in bids[:depth] if isinstance(x, dict))
        a_sz = sum(_safe_float(x.get("sz")) or 0.0 for x in asks[:depth] if isinstance(x, dict))
        tot = b_sz + a_sz
        return ((b_sz - a_sz) / tot) if tot > 0 else None

    return spread_bps, _imb(5), _imb(20), srv_ms


def _composite_trade_identity(
    coin: str,
    tms: int | None,
    tid: int | None,
    px: float,
    sz: float,
    side: str,
) -> tuple[str, int, int, str]:
    """Build Hyperliquid's official composite identity `(coin, block_time_ms, tid)`.

    Per Hyperliquid's WebSocket `WsTrade` specification, `tid` is a 50-bit hash
    of `(buyer_oid, seller_oid)` rather than a monotonic sequence number; global
    uniqueness combines `(block_time, coin, tid)`. Only when `tid` is absent do
    we fall back to `(px, sz, side)` signature so non-tid payloads remain safe.
    """
    coin_up = coin.upper()
    tms_key = int(tms) if tms is not None else -1
    if tid is not None:
        return (coin_up, tms_key, int(tid), "")
    return (coin_up, tms_key, -1, f"{px:.10g}|{sz:.10g}|{side}")


def _deduplicate_recent_trades(
    conn: sqlite3.Connection,
    coin: str,
    trades_payload: Any,
    avail_iso: str,
) -> dict[str, Any]:
    """Deduplicate `recentTrades` via durable composite `(coin, time_ms, tid)` state.

    Never assumes `tid > last_tid`: smaller hashed `tid`s, multiple fills sharing
    the exact same `time_ms`, out-of-order arrivals within the 24h retention window,
    overlapping `recentTrades` polls, and restarts are all handled deterministically
    while stripping all wallet `users` fields before storage.
    """
    coin_up = coin.upper()
    poll_row = conn.execute(
        """
        SELECT last_poll_min_time_ms, last_poll_max_time_ms, prune_floor_time_ms, poll_count
        FROM hyperliquid_poll_state WHERE coin=?
        """,
        (coin_up,),
    ).fetchone()
    prior_poll_count = int(poll_row["poll_count"] or 0) if poll_row is not None else 0
    prev_max_tms = int(poll_row["last_poll_max_time_ms"]) if (poll_row is not None and poll_row["last_poll_max_time_ms"] is not None) else None
    prune_floor_tms = int(poll_row["prune_floor_time_ms"] or 0) if poll_row is not None else 0

    if not isinstance(trades_payload, list) or not trades_payload:
        conn.execute(
            """
            INSERT INTO hyperliquid_poll_state (
                coin, last_poll_min_time_ms, last_poll_max_time_ms, prune_floor_time_ms, poll_count, updated_at_utc
            ) VALUES (?, NULL, ?, ?, ?, ?)
            ON CONFLICT(coin) DO UPDATE SET
                poll_count = hyperliquid_poll_state.poll_count + 1,
                updated_at_utc = excluded.updated_at_utc
            """,
            (coin_up, prev_max_tms, prune_floor_tms, prior_poll_count + 1, avail_iso),
        )
        return {
            "recent_trade_count": 0,
            "recent_aggr_imbalance": None,
            "prev_seen_trade_count": 0,
            "new_trade_count": 0,
            "new_aggr_imbalance": None,
            "new_buy_ntl": 0.0,
            "new_sell_ntl": 0.0,
            "max_trade_tid": None,
            "sample_min_time_ms": None,
            "sample_max_time_ms": None,
            "sample_span_sec": None,
            "trade_flow_coverage": "EMPTY_RESPONSE",
            "trade_dedup_method": "COMPOSITE_TIME_COIN_TID_V2",
        }

    parsed: list[tuple[tuple[str, int, int, str], int | None, int | None, float, str]] = []
    seen_in_batch: set[tuple[str, int, int, str]] = set()
    min_tms: int | None = None
    max_tms: int | None = None
    max_tid: int | None = None
    unknown_ts_count = 0

    for item in trades_payload:
        if not isinstance(item, dict):
            continue
        px = _safe_float(item.get("px"))
        sz = _safe_float(item.get("sz"))
        side = str(item.get("side") or "").upper()
        if px is None or sz is None or px <= 0 or sz <= 0:
            continue
        tid = _safe_int(item.get("tid"))
        tms = _safe_int(item.get("time"))
        comp_key = _composite_trade_identity(coin_up, tms, tid, px, sz, side)
        if comp_key in seen_in_batch:
            continue
        seen_in_batch.add(comp_key)
        if tms is None or tms <= 0:
            unknown_ts_count += 1
        else:
            min_tms = tms if min_tms is None else min(min_tms, tms)
            max_tms = tms if max_tms is None else max(max_tms, tms)
        if tid is not None:
            max_tid = tid if max_tid is None else max(max_tid, tid)
        parsed.append((comp_key, tms, tid, px * sz, side))

    if not parsed:
        return {
            "recent_trade_count": 0,
            "recent_aggr_imbalance": None,
            "prev_seen_trade_count": 0,
            "new_trade_count": 0,
            "new_aggr_imbalance": None,
            "new_buy_ntl": 0.0,
            "new_sell_ntl": 0.0,
            "max_trade_tid": None,
            "sample_min_time_ms": None,
            "sample_max_time_ms": None,
            "sample_span_sec": None,
            "trade_flow_coverage": "EMPTY_RESPONSE",
            "trade_dedup_method": "COMPOSITE_TIME_COIN_TID_V2",
        }

    existing_keys: set[tuple[str, int, int, str]] = set()
    if min_tms is not None and max_tms is not None:
        rows = conn.execute(
            """
            SELECT coin, time_ms, tid, trade_sig
            FROM hyperliquid_seen_trades
            WHERE coin=? AND time_ms BETWEEN ? AND ?
            """,
            (coin_up, min_tms, max_tms),
        ).fetchall()
        existing_keys = {(str(r[0]), int(r[1]), int(r[2]), str(r[3])) for r in rows}

    buy_ntl = sell_ntl = 0.0
    new_buy_ntl = new_sell_ntl = 0.0
    count = prev_seen_count = new_count = 0
    to_insert: list[tuple[str, int, int, str, str, float, str]] = []

    for comp_key, tms, _tid, ntl, side in parsed:
        count += 1
        if side == "B":
            buy_ntl += ntl
        elif side == "A":
            sell_ntl += ntl

        if comp_key in existing_keys:
            prev_seen_count += 1
            continue
        if tms is None or tms <= 0:
            continue
        if prune_floor_tms > 0 and tms < prune_floor_tms:
            # Older than the 24h deduplication horizon; refuse to re-count evicted history.
            prev_seen_count += 1
            continue

        new_count += 1
        if side == "B":
            new_buy_ntl += ntl
        elif side == "A":
            new_sell_ntl += ntl
        to_insert.append((comp_key[0], comp_key[1], comp_key[2], comp_key[3], avail_iso, float(ntl), side))

    if to_insert:
        conn.executemany(
            """
            INSERT OR IGNORE INTO hyperliquid_seen_trades
            (coin, time_ms, tid, trade_sig, first_seen_at_utc, notional_usd, side_code)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            to_insert,
        )

    overall_max_tms = prev_max_tms
    if max_tms is not None:
        overall_max_tms = max_tms if overall_max_tms is None else max(overall_max_tms, max_tms)
    new_prune_floor = prune_floor_tms
    if overall_max_tms is not None:
        candidate_floor = max(0, overall_max_tms - SEEN_TRADE_RETENTION_MS)
        new_prune_floor = max(prune_floor_tms, candidate_floor)
        if new_prune_floor > 0:
            conn.execute(
                "DELETE FROM hyperliquid_seen_trades WHERE coin=? AND time_ms < ?",
                (coin_up, new_prune_floor),
            )

    conn.execute(
        """
        INSERT INTO hyperliquid_poll_state (
            coin, last_poll_min_time_ms, last_poll_max_time_ms, prune_floor_time_ms, poll_count, updated_at_utc
        ) VALUES (?, ?, ?, ?, ?, ?)
        ON CONFLICT(coin) DO UPDATE SET
            last_poll_min_time_ms = COALESCE(excluded.last_poll_min_time_ms, hyperliquid_poll_state.last_poll_min_time_ms),
            last_poll_max_time_ms = CASE
                WHEN excluded.last_poll_max_time_ms IS NULL THEN hyperliquid_poll_state.last_poll_max_time_ms
                WHEN hyperliquid_poll_state.last_poll_max_time_ms IS NULL THEN excluded.last_poll_max_time_ms
                ELSE MAX(hyperliquid_poll_state.last_poll_max_time_ms, excluded.last_poll_max_time_ms)
            END,
            prune_floor_time_ms = MAX(hyperliquid_poll_state.prune_floor_time_ms, excluded.prune_floor_time_ms),
            poll_count = hyperliquid_poll_state.poll_count + 1,
            updated_at_utc = excluded.updated_at_utc
        """,
        (coin_up, min_tms, overall_max_tms, new_prune_floor, prior_poll_count + 1, avail_iso),
    )

    if unknown_ts_count > 0 or min_tms is None or max_tms is None:
        coverage = "UNKNOWN_INCOMPLETE"
    elif prior_poll_count == 0:
        coverage = "INITIAL_RECENT_SAMPLE"
    elif prev_seen_count >= 1 or (prev_max_tms is not None and min_tms <= prev_max_tms and count < 10):
        coverage = "COMPLETE_INTERVAL_OVERLAP"
    else:
        coverage = "TRUNCATED_RECENT_SAMPLE_GAP"

    tot = buy_ntl + sell_ntl
    new_tot = new_buy_ntl + new_sell_ntl
    win_imb = ((buy_ntl - sell_ntl) / tot) if tot > 0 else None
    new_imb = ((new_buy_ntl - new_sell_ntl) / new_tot) if new_tot > 0 else None
    span_sec = ((max_tms - min_tms) / 1000.0) if (min_tms is not None and max_tms is not None and max_tms >= min_tms) else None

    return {
        "recent_trade_count": count,
        "recent_aggr_imbalance": win_imb,
        "prev_seen_trade_count": prev_seen_count,
        "new_trade_count": new_count,
        "new_aggr_imbalance": new_imb,
        "new_buy_ntl": new_buy_ntl,
        "new_sell_ntl": new_sell_ntl,
        "max_trade_tid": max_tid,
        "sample_min_time_ms": min_tms,
        "sample_max_time_ms": max_tms,
        "sample_span_sec": span_sec,
        "trade_flow_coverage": coverage,
        "trade_dedup_method": "COMPOSITE_TIME_COIN_TID_V2",
    }


def _oi_delta_pct(conn: sqlite3.Connection, coin: str, now_bucket: int, oi_now: float | None, lookback_sec: int, tol_sec: int = 240) -> float | None:
    """Compute causal open-interest percentage change over ``lookback_sec`` when a prior snapshot exists."""
    if oi_now is None or oi_now <= 0:
        return None
    target_bucket = now_bucket - lookback_sec
    row = conn.execute(
        """
        SELECT open_interest, bucket_epoch
        FROM hyperliquid_snapshots
        WHERE coin=? AND bucket_epoch BETWEEN ? AND ?
        ORDER BY ABS(bucket_epoch - ?) ASC
        LIMIT 1
        """,
        (coin, target_bucket - tol_sec, target_bucket + tol_sec, target_bucket),
    ).fetchone()
    if row is None or row["open_interest"] is None or float(row["open_interest"]) <= 0:
        return None
    prev_oi = float(row["open_interest"])
    return (oi_now - prev_oi) / prev_oi


def _latest_closed_spot_prices(trading_db_path: str | Path | None, as_of_epoch: float) -> dict[str, float]:
    """Read strictly closed 1m Binance.US spot closes (`open + 60 <= as_of_epoch`) via read-only URI."""
    if not trading_db_path:
        return {}
    p = Path(trading_db_path).expanduser().resolve()
    if not p.exists():
        return {}
    out: dict[str, float] = {}
    # Include `.999999` so `feature_ohlcv.ts` stored as `YYYY-MM-DD HH:MM:SS.000000`
    # matches `ts <= max_open_iso` while strictly requiring `open + 60.0 <= as_of_epoch`.
    max_open_iso = datetime.fromtimestamp(float(as_of_epoch) - 60.0, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S") + ".999999"
    try:
        conn = sqlite3.connect(f"file:{p}?mode=ro", uri=True, timeout=10.0)
    except sqlite3.Error:
        return {}
    try:
        for coin in COINS:
            row = conn.execute(
                """
                SELECT close FROM feature_ohlcv
                WHERE symbol IN (?, ?, ?) AND interval='1m' AND ts <= ?
                ORDER BY ts DESC LIMIT 1
                """,
                (f"{coin}-USDT", f"{coin}/USDT", f"{coin}USDT", max_open_iso),
            ).fetchone()
            if row and row[0] and float(row[0]) > 0:
                out[coin] = float(row[0])
    except sqlite3.Error:
        return out
    finally:
        conn.close()
    return out


def record_derivatives_heartbeat(conn: sqlite3.Connection, payload: dict[str, Any], *, commit: bool = True) -> None:
    conn.execute(
        """
        INSERT INTO hyperliquid_heartbeat (
            id, last_run_at_utc, last_success_at_utc, last_status,
            consecutive_failures, total_runs, total_failures, last_error
        ) VALUES (1, ?, ?, ?, ?, 1, ?, ?)
        ON CONFLICT(id) DO UPDATE SET
            last_run_at_utc=excluded.last_run_at_utc,
            last_success_at_utc=COALESCE(excluded.last_success_at_utc, hyperliquid_heartbeat.last_success_at_utc),
            last_status=excluded.last_status,
            consecutive_failures=excluded.consecutive_failures,
            total_runs=hyperliquid_heartbeat.total_runs + 1,
            total_failures=hyperliquid_heartbeat.total_failures + excluded.total_failures,
            last_error=excluded.last_error
        """,
        (
            str(payload["last_run_at_utc"]),
            payload.get("last_success_at_utc"),
            str(payload["last_status"]),
            int(payload.get("consecutive_failures", 0)),
            int(payload.get("failure_inc", 0)),
            payload.get("last_error"),
        ),
    )
    if commit:
        conn.commit()


def write_derivatives_health(path: Path, payload: dict[str, Any]) -> None:
    target = assert_research_path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2))
    tmp.replace(target)


def _fetch_recent_funding_batches(post_fn: Any, moment: float, avail_iso: str) -> list[tuple[str, int, str, float, float, str, str]]:
    """Fetch the past 3 hours of settled funding over HTTP BEFORE acquiring SQLite write locks."""
    start_ms = int((moment - 3 * 3600.0) * 1000)
    end_ms = int(moment * 1000)
    all_rows: list[tuple[str, int, str, float, float, str, str]] = []
    for coin in COINS:
        try:
            rows = post_fn({"type": "fundingHistory", "coin": coin, "startTime": start_ms, "endTime": end_ms})
        except Exception:
            continue
        if not isinstance(rows, list):
            continue
        for item in rows:
            if not isinstance(item, dict):
                continue
            t_ms = _safe_int(item.get("time")) or 0
            f_rate = _safe_float(item.get("fundingRate"))
            prem = _safe_float(item.get("premium"))
            if t_ms <= 0 or t_ms > end_ms or f_rate is None or prem is None:
                continue
            ts_iso = datetime.fromtimestamp(t_ms / 1000.0, tz=timezone.utc).isoformat()
            all_rows.append((coin, t_ms, ts_iso, f_rate, prem, avail_iso, "LIVE_COLLECTOR"))
    return all_rows


def _insert_recent_funding_batches(conn: sqlite3.Connection, batch: list[tuple[str, int, str, float, float, str, str]]) -> int:
    if not batch:
        return 0
    cur = conn.executemany(
        """
        INSERT OR IGNORE INTO hyperliquid_funding_history
        (coin, time_ms, ts_utc, funding_rate, premium, ingested_at_utc, provenance)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        batch,
    )
    return max(0, cur.rowcount)


def _sync_recent_funding(conn: sqlite3.Connection, post_fn: Any, moment: float, avail_iso: str) -> int:
    """Sync the past 3 hours of settled funding with `provenance='LIVE_COLLECTOR'`."""
    return _insert_recent_funding_batches(conn, _fetch_recent_funding_batches(post_fn, moment, avail_iso))


def collect_live_snapshot(
    *,
    derivatives_db_path: Path | str = DEFAULT_DERIVATIVES_DB,
    trading_db_path: Path | str | None = None,
    health_path: Path | str = DEFAULT_DERIVATIVES_HEALTH,
    now_ts: float | None = None,
    post_fn: Any = post_hyperliquid_info,
    sync_recent_funding: bool = True,
) -> dict[str, Any]:
    """Capture one causal 4-coin snapshot (OI, OI deltas, funding, basis, L2 depth, deduplicated trade flow)."""
    moment = float(now_ts if now_ts is not None else time.time())
    bucket_epoch = int(moment // 60) * 60
    avail_iso = datetime.fromtimestamp(moment, tz=timezone.utc).isoformat()

    meta_resp = post_fn({"type": "metaAndAssetCtxs"})
    if not isinstance(meta_resp, list) or len(meta_resp) < 2:
        raise RuntimeError("unexpected Hyperliquid metaAndAssetCtxs payload")
    universe = (meta_resp[0] or {}).get("universe") or []
    ctxs = meta_resp[1] or []
    idx_by_coin = {str(u.get("name")): idx for idx, u in enumerate(universe) if isinstance(u, dict) and u.get("name") in COINS}
    missing = [c for c in COINS if c not in idx_by_coin]
    if missing:
        raise RuntimeError(f"Hyperliquid missing required coins: {missing}")

    spot_prices = _latest_closed_spot_prices(trading_db_path, moment)
    coin_books: dict[str, Any] = {}
    coin_trades: dict[str, Any] = {}
    for coin in COINS:
        if coin not in idx_by_coin:
            continue
        coin_books[coin] = post_fn({"type": "l2Book", "coin": coin})
        coin_trades[coin] = post_fn({"type": "recentTrades", "coin": coin})

    funding_batches = _fetch_recent_funding_batches(post_fn, moment, avail_iso) if sync_recent_funding else []

    db_file = Path(derivatives_db_path)
    written = 0
    funding_synced = 0
    coverage_by_coin: dict[str, str] = {}
    new_trades_by_coin: dict[str, int] = {}

    with _exclusive_db_collect_lock(db_file):
        conn = connect_derivatives_db(db_file)
        try:
            conn.execute("BEGIN IMMEDIATE")
            for coin in COINS:
                ctx = ctxs[idx_by_coin[coin]]
                if not isinstance(ctx, dict):
                    continue
                funding = _safe_float(ctx.get("funding"))
                premium = _safe_float(ctx.get("premium"))
                oi = _safe_float(ctx.get("openInterest"))
                oracle_px = _safe_float(ctx.get("oraclePx"))
                mark_px = _safe_float(ctx.get("markPx"))
                mid_px = _safe_float(ctx.get("midPx"))
                prev_day_px = _safe_float(ctx.get("prevDayPx"))
                day_ntl_vlm = _safe_float(ctx.get("dayNtlVlm"))
                oi_usd = (oi * mark_px) if (oi is not None and mark_px is not None) else None

                oi_d5 = _oi_delta_pct(conn, coin, bucket_epoch, oi, 300)
                oi_d15 = _oi_delta_pct(conn, coin, bucket_epoch, oi, 900)
                oi_d60 = _oi_delta_pct(conn, coin, bucket_epoch, oi, 3600)

                spot_px = spot_prices.get(coin)
                spot_perp_basis_bps = (((mark_px - spot_px) / spot_px) * 1e4) if (mark_px and spot_px and spot_px > 0) else None
                mark_oracle_basis_bps = (((mark_px - oracle_px) / oracle_px) * 1e4) if (mark_px and oracle_px and oracle_px > 0) else None

                spread_bps, imb5, imb20, book_srv_ms = _book_metrics(coin_books.get(coin))
                src_lat_sec = max(0.0, moment - (book_srv_ms / 1000.0)) if book_srv_ms is not None else None

                t_res = _deduplicate_recent_trades(conn, coin, coin_trades.get(coin), avail_iso)
                coverage_by_coin[coin] = str(t_res["trade_flow_coverage"])
                new_trades_by_coin[coin] = int(t_res["new_trade_count"])

                conn.execute(
                    """
                    INSERT INTO hyperliquid_snapshots (
                        coin, bucket_epoch, observed_at_utc, first_available_at_utc,
                        funding_rate, premium, open_interest, open_interest_usd,
                        oi_delta_5m_pct, oi_delta_15m_pct, oi_delta_60m_pct,
                        oracle_px, mark_px, mid_px, prev_day_px, day_ntl_vlm,
                        binance_us_spot_px, spot_quote_unit, perp_quote_unit,
                        spot_perp_basis_bps, mark_oracle_basis_bps,
                        spread_bps, book_imbalance_top5, book_imbalance_top20,
                        book_server_time_ms, source_latency_sec,
                        recent_trade_count, recent_aggr_imbalance,
                        prev_seen_trade_count, new_trade_count, new_aggr_imbalance,
                        new_buy_ntl, new_sell_ntl, max_trade_tid,
                        sample_min_time_ms, sample_max_time_ms, sample_span_sec,
                        trade_flow_coverage, trade_dedup_method
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'USDT', 'USDC_USD', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(coin, bucket_epoch) DO UPDATE SET
                        observed_at_utc=excluded.observed_at_utc,
                        first_available_at_utc=COALESCE(hyperliquid_snapshots.first_available_at_utc, excluded.first_available_at_utc),
                        funding_rate=excluded.funding_rate,
                        premium=excluded.premium,
                        open_interest=excluded.open_interest,
                        open_interest_usd=excluded.open_interest_usd,
                        oi_delta_5m_pct=excluded.oi_delta_5m_pct,
                        oi_delta_15m_pct=excluded.oi_delta_15m_pct,
                        oi_delta_60m_pct=excluded.oi_delta_60m_pct,
                        oracle_px=excluded.oracle_px,
                        mark_px=excluded.mark_px,
                        mid_px=excluded.mid_px,
                        prev_day_px=excluded.prev_day_px,
                        day_ntl_vlm=excluded.day_ntl_vlm,
                        binance_us_spot_px=excluded.binance_us_spot_px,
                        spot_perp_basis_bps=excluded.spot_perp_basis_bps,
                        mark_oracle_basis_bps=excluded.mark_oracle_basis_bps,
                        spread_bps=excluded.spread_bps,
                        book_imbalance_top5=excluded.book_imbalance_top5,
                        book_imbalance_top20=excluded.book_imbalance_top20,
                        book_server_time_ms=excluded.book_server_time_ms,
                        source_latency_sec=excluded.source_latency_sec,
                        recent_trade_count=excluded.recent_trade_count,
                        recent_aggr_imbalance=excluded.recent_aggr_imbalance,
                        prev_seen_trade_count=excluded.prev_seen_trade_count,
                        new_trade_count=CASE
                            WHEN hyperliquid_snapshots.trade_dedup_method = 'COMPOSITE_TIME_COIN_TID_V2'
                            THEN COALESCE(hyperliquid_snapshots.new_trade_count, 0) + COALESCE(excluded.new_trade_count, 0)
                            ELSE excluded.new_trade_count
                        END,
                        new_buy_ntl=CASE
                            WHEN hyperliquid_snapshots.trade_dedup_method = 'COMPOSITE_TIME_COIN_TID_V2'
                            THEN COALESCE(hyperliquid_snapshots.new_buy_ntl, 0.0) + COALESCE(excluded.new_buy_ntl, 0.0)
                            ELSE excluded.new_buy_ntl
                        END,
                        new_sell_ntl=CASE
                            WHEN hyperliquid_snapshots.trade_dedup_method = 'COMPOSITE_TIME_COIN_TID_V2'
                            THEN COALESCE(hyperliquid_snapshots.new_sell_ntl, 0.0) + COALESCE(excluded.new_sell_ntl, 0.0)
                            ELSE excluded.new_sell_ntl
                        END,
                        new_aggr_imbalance=CASE
                            WHEN hyperliquid_snapshots.trade_dedup_method = 'COMPOSITE_TIME_COIN_TID_V2'
                                 AND (COALESCE(hyperliquid_snapshots.new_buy_ntl, 0.0) + COALESCE(excluded.new_buy_ntl, 0.0)
                                      + COALESCE(hyperliquid_snapshots.new_sell_ntl, 0.0) + COALESCE(excluded.new_sell_ntl, 0.0)) > 0.0
                            THEN (
                                (COALESCE(hyperliquid_snapshots.new_buy_ntl, 0.0) + COALESCE(excluded.new_buy_ntl, 0.0))
                                - (COALESCE(hyperliquid_snapshots.new_sell_ntl, 0.0) + COALESCE(excluded.new_sell_ntl, 0.0))
                            ) / (
                                COALESCE(hyperliquid_snapshots.new_buy_ntl, 0.0) + COALESCE(excluded.new_buy_ntl, 0.0)
                                + COALESCE(hyperliquid_snapshots.new_sell_ntl, 0.0) + COALESCE(excluded.new_sell_ntl, 0.0)
                            )
                            ELSE excluded.new_aggr_imbalance
                        END,
                        max_trade_tid=COALESCE(excluded.max_trade_tid, hyperliquid_snapshots.max_trade_tid),
                        sample_min_time_ms=excluded.sample_min_time_ms,
                        sample_max_time_ms=excluded.sample_max_time_ms,
                        sample_span_sec=excluded.sample_span_sec,
                        trade_flow_coverage=excluded.trade_flow_coverage,
                        trade_dedup_method=excluded.trade_dedup_method
                    """,
                    (
                        coin,
                        bucket_epoch,
                        avail_iso,
                        avail_iso,
                        funding,
                        premium,
                        oi,
                        oi_usd,
                        oi_d5,
                        oi_d15,
                        oi_d60,
                        oracle_px,
                        mark_px,
                        mid_px,
                        prev_day_px,
                        day_ntl_vlm,
                        spot_px,
                        spot_perp_basis_bps,
                        mark_oracle_basis_bps,
                        spread_bps,
                        imb5,
                        imb20,
                        book_srv_ms,
                        src_lat_sec,
                        t_res["recent_trade_count"],
                        t_res["recent_aggr_imbalance"],
                        t_res["prev_seen_trade_count"],
                        t_res["new_trade_count"],
                        t_res["new_aggr_imbalance"],
                        t_res["new_buy_ntl"],
                        t_res["new_sell_ntl"],
                        t_res["max_trade_tid"],
                        t_res["sample_min_time_ms"],
                        t_res["sample_max_time_ms"],
                        t_res["sample_span_sec"],
                        t_res["trade_flow_coverage"],
                        t_res["trade_dedup_method"],
                    ),
                )
                written += 1

            if sync_recent_funding and funding_batches:
                funding_synced = _insert_recent_funding_batches(conn, funding_batches)

            record_derivatives_heartbeat(
                conn,
                {
                    "last_run_at_utc": avail_iso,
                    "last_success_at_utc": avail_iso,
                    "last_status": "OK",
                    "consecutive_failures": 0,
                    "failure_inc": 0,
                    "last_error": None,
                },
                commit=False,
            )
            conn.commit()
            total_snaps = int(conn.execute("SELECT COUNT(*) FROM hyperliquid_snapshots").fetchone()[0])
            total_seen_trades = int(conn.execute("SELECT COUNT(*) FROM hyperliquid_seen_trades").fetchone()[0])
            total_fund = int(conn.execute("SELECT COUNT(*) FROM hyperliquid_funding_history").fetchone()[0])
            integrity_ok = str(conn.execute("PRAGMA quick_check").fetchone()[0]).lower() == "ok"
            hb = dict(conn.execute("SELECT * FROM hyperliquid_heartbeat WHERE id=1").fetchone())
        except Exception:
            with contextlib.suppress(sqlite3.Error):
                conn.rollback()
            raise
        finally:
            conn.close()

    summary = {
        "status": "OK",
        "captured_at_utc": avail_iso,
        "coins_written": written,
        "funding_synced": funding_synced,
        "trade_dedup_method": "COMPOSITE_TIME_COIN_TID_V2",
        "trade_flow_coverage_by_coin": coverage_by_coin,
        "new_trades_by_coin": new_trades_by_coin,
        "total_snapshots": total_snaps,
        "total_seen_trades": total_seen_trades,
        "total_funding_history": total_fund,
        "db_integrity_ok": integrity_ok,
        "db_size_bytes": db_file.stat().st_size if db_file.exists() else 0,
        "consecutive_failures": int(hb["consecutive_failures"]),
        "total_runs": int(hb["total_runs"]),
        "total_failures": int(hb["total_failures"]),
    }
    write_derivatives_health(Path(health_path), summary)
    return summary


def backfill_funding_history(
    *,
    derivatives_db_path: Path | str = DEFAULT_DERIVATIVES_DB,
    start_utc: str = "2026-08-01T00:00:00+00:00",
    end_utc: str | None = None,
    post_fn: Any = post_hyperliquid_info,
    max_pages_per_coin: int = 20,
) -> dict[str, int]:
    """Paginate Hyperliquid's native hourly `fundingHistory` for BTC, ETH, SOL, XRP."""
    start_dt = datetime.fromisoformat(start_utc.replace("Z", "+00:00"))
    end_ms = int((datetime.fromisoformat(end_utc.replace("Z", "+00:00")).timestamp() if end_utc else time.time()) * 1000)
    ingested_iso = _utcnow()
    conn = connect_derivatives_db(derivatives_db_path)
    inserted: dict[str, int] = {}
    try:
        for coin in COINS:
            cursor_ms = int(start_dt.timestamp() * 1000)
            coin_count = 0
            for _ in range(max_pages_per_coin):
                if cursor_ms > end_ms:
                    break
                rows = post_fn({"type": "fundingHistory", "coin": coin, "startTime": cursor_ms, "endTime": end_ms})
                if not isinstance(rows, list) or not rows:
                    break
                batch = []
                last_ms = cursor_ms
                for item in rows:
                    if not isinstance(item, dict):
                        continue
                    t_ms = int(item.get("time") or 0)
                    f_rate = _safe_float(item.get("fundingRate"))
                    prem = _safe_float(item.get("premium"))
                    if t_ms <= 0 or f_rate is None or prem is None:
                        continue
                    ts_iso = datetime.fromtimestamp(t_ms / 1000.0, tz=timezone.utc).isoformat()
                    batch.append((coin, t_ms, ts_iso, f_rate, prem, ingested_iso, "HISTORICAL_BACKFILL"))
                    last_ms = max(last_ms, t_ms)
                if batch:
                    cur = conn.executemany(
                        """
                        INSERT OR IGNORE INTO hyperliquid_funding_history
                        (coin, time_ms, ts_utc, funding_rate, premium, ingested_at_utc, provenance)
                        VALUES (?, ?, ?, ?, ?, ?, ?)
                        """,
                        batch,
                    )
                    coin_count += max(0, cur.rowcount)
                    conn.commit()
                if len(rows) < 500 or last_ms <= cursor_ms:
                    break
                cursor_ms = last_ms + 1
            inserted[coin] = coin_count
    finally:
        conn.close()
    return inserted


def causal_derivatives_asof(
    decision_ts: float,
    *,
    derivatives_db_path: Path | str = DEFAULT_DERIVATIVES_DB,
    coin: str,
    max_stale_sec: float = 900.0,
    funding_availability_delay_sec: float = 0.0,
    allow_backfill_funding: bool = True,
) -> dict[str, Any]:
    """Return strictly causal derivatives positioning (`first_available_at_utc <= decision_ts`).

    Separates verified prospective `LIVE_COLLECTOR` funding (`ingested_at_utc <= decision_ts`)
    from `HISTORICAL_BACKFILL` rows (which apply `funding_availability_delay_sec` and are
    explicitly marked unverified for historical receipt timing), and blocks legacy
    `LEGACY_MONOTONIC_TID_INVALID` trade counts from masquerading as valid deduplicated flow.
    """
    p = Path(derivatives_db_path).expanduser().resolve()
    if not p.exists():
        return {"available": False, "availability": "ABSENT"}
    dec_iso = datetime.fromtimestamp(float(decision_ts), tz=timezone.utc).isoformat()
    dec_ms = int(float(decision_ts) * 1000)
    backfill_cutoff_ms = int((float(decision_ts) - max(0.0, float(funding_availability_delay_sec))) * 1000)
    try:
        conn = sqlite3.connect(f"file:{p}?mode=ro", uri=True, timeout=5.0)
        conn.row_factory = sqlite3.Row
    except sqlite3.Error:
        return {"available": False, "availability": "ABSENT"}
    try:
        snap = conn.execute(
            """
            SELECT * FROM hyperliquid_snapshots
            WHERE coin=? AND first_available_at_utc <= ?
            ORDER BY first_available_at_utc DESC LIMIT 1
            """,
            (coin.upper(), dec_iso),
        ).fetchone()
        live_fund = conn.execute(
            """
            SELECT time_ms, ts_utc, funding_rate, premium, ingested_at_utc, provenance
            FROM hyperliquid_funding_history
            WHERE coin=? AND provenance='LIVE_COLLECTOR' AND time_ms <= ? AND ingested_at_utc <= ?
            ORDER BY time_ms DESC LIMIT 1
            """,
            (coin.upper(), dec_ms, dec_iso),
        ).fetchone()
        backfill_fund = None
        if live_fund is None and allow_backfill_funding:
            backfill_fund = conn.execute(
                """
                SELECT time_ms, ts_utc, funding_rate, premium, ingested_at_utc, provenance
                FROM hyperliquid_funding_history
                WHERE coin=? AND COALESCE(provenance, 'HISTORICAL_BACKFILL') != 'LIVE_COLLECTOR' AND time_ms <= ?
                ORDER BY time_ms DESC LIMIT 1
                """,
                (coin.upper(), backfill_cutoff_ms),
            ).fetchone()
    except sqlite3.Error:
        return {"available": False, "availability": "ABSENT"}
    finally:
        conn.close()

    out: dict[str, Any] = {"available": False, "availability": "ABSENT"}
    if snap is not None:
        snap_d = dict(snap)
        avail_dt = datetime.fromisoformat(str(snap_d["first_available_at_utc"]).replace("Z", "+00:00"))
        age_sec = float(decision_ts) - avail_dt.timestamp()
        dedup_method = snap_d.get("trade_dedup_method")
        legacy_invalid = dedup_method == "LEGACY_MONOTONIC_TID_INVALID"
        out["snapshot_age_sec"] = round(age_sec, 3)
        out["source_latency_sec"] = snap_d.get("source_latency_sec")
        out["book_server_time_ms"] = snap_d.get("book_server_time_ms")
        out["first_available_at_utc"] = snap_d["first_available_at_utc"]
        if 0.0 <= age_sec <= max_stale_sec:
            out.update(
                {
                    "available": True,
                    "availability": "VERIFIED_SNAPSHOT_BEFORE_DECISION",
                    "age_sec": round(age_sec, 3),
                    "open_interest": snap_d.get("open_interest"),
                    "open_interest_usd": snap_d.get("open_interest_usd"),
                    "oi_delta_5m_pct": snap_d.get("oi_delta_5m_pct"),
                    "oi_delta_15m_pct": snap_d.get("oi_delta_15m_pct"),
                    "oi_delta_60m_pct": snap_d.get("oi_delta_60m_pct"),
                    "funding_rate": snap_d.get("funding_rate"),
                    "premium": snap_d.get("premium"),
                    "spot_quote_unit": snap_d.get("spot_quote_unit") or "USDT",
                    "perp_quote_unit": snap_d.get("perp_quote_unit") or "USDC_USD",
                    "spot_perp_basis_bps": snap_d.get("spot_perp_basis_bps"),
                    "mark_oracle_basis_bps": snap_d.get("mark_oracle_basis_bps"),
                    "spread_bps": snap_d.get("spread_bps"),
                    "book_imbalance_top5": snap_d.get("book_imbalance_top5"),
                    "book_imbalance_top20": snap_d.get("book_imbalance_top20"),
                    "recent_trade_count": snap_d.get("recent_trade_count"),
                    "recent_aggr_imbalance": snap_d.get("recent_aggr_imbalance"),
                    "prev_seen_trade_count": snap_d.get("prev_seen_trade_count"),
                    "new_trade_count": None if legacy_invalid else snap_d.get("new_trade_count"),
                    "new_aggr_imbalance": None if legacy_invalid else snap_d.get("new_aggr_imbalance"),
                    "sample_min_time_ms": snap_d.get("sample_min_time_ms"),
                    "sample_max_time_ms": snap_d.get("sample_max_time_ms"),
                    "sample_span_sec": snap_d.get("sample_span_sec"),
                    "trade_flow_coverage": snap_d.get("trade_flow_coverage"),
                    "trade_dedup_method": dedup_method,
                    "historical_dedup_invalid": bool(legacy_invalid),
                }
            )
        else:
            out["availability"] = "SNAPSHOT_STALE_AT_DECISION"
    fund = live_fund if live_fund is not None else backfill_fund
    if fund is not None:
        fund_d = dict(fund)
        prov = str(fund_d.get("provenance") or "HISTORICAL_BACKFILL")
        out["settled_funding_ts_utc"] = fund_d["ts_utc"]
        out["settled_funding_rate"] = fund_d["funding_rate"]
        out["settled_premium"] = fund_d["premium"]
        out["settled_funding_ingested_at_utc"] = fund_d.get("ingested_at_utc")
        out["settled_funding_provenance"] = prov
        if prov == "LIVE_COLLECTOR":
            out["settled_funding_availability"] = "VERIFIED_LIVE_INGEST_BEFORE_DECISION"
        elif float(funding_availability_delay_sec) > 0.0:
            out["settled_funding_availability"] = "HISTORICAL_BACKFILL_DELAY_GUARDED"
        else:
            out["settled_funding_availability"] = "UNVERIFIED_BACKFILL_SETTLEMENT_TS"
        if not out["available"]:
            out["availability"] = "SETTLED_FUNDING_ONLY"
    return out


__all__ = [
    "COINS",
    "DEFAULT_DERIVATIVES_DB",
    "DEFAULT_DERIVATIVES_HEALTH",
    "HYPERLIQUID_INFO_URL",
    "SEEN_TRADE_RETENTION_MS",
    "backfill_funding_history",
    "causal_derivatives_asof",
    "collect_live_snapshot",
    "connect_derivatives_db",
    "post_hyperliquid_info",
    "record_derivatives_heartbeat",
    "write_derivatives_health",
]
