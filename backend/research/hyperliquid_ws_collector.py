"""Isolated read-only Hyperliquid continuous WebSocket 4-coin trade-flow collector.

Subscribes exclusively to public `trades` streams for Mystic's 4-coin universe
(`BTC`, `ETH`, `SOL`, `XRP`) on `wss://api.hyperliquid.xyz/ws` and persists
1-minute research bars plus durable composite `(block_time, coin, tid)`
deduplication state strictly inside `/home/mystic/mystic_research/derivatives_intel.db`.

Non-negotiable invariants:
- Diagnostic market-data collection only: zero wallet connections, zero private
  keys, zero leverage, zero short selling, zero order endpoints, and zero live
  trading authority.
- Strips all wallet-address fields (`users`, `hash`, and any non-market keys)
  immediately upon parsing before items enter memory queues or SQLite.
- Never opens `mystic_trading.db` or touches live trading processes, Redis
  trading streams, signals, sizing, or exits.
- Verified Hyperliquid `WsTrade.side` aggressor semantics:
    * `side == "B"` -> Aggressive BUY (taker lifted resting ask)
    * `side == "A"` -> Aggressive SELL (taker hit resting bid)
- Durable composite trade identity `(coin, block_time_ms, tid)` survives process
  restarts via `hyperliquid_ws_seen_trades` without starving or double-counting
  against the existing 5-minute REST `recentTrades` collector (`hyperliquid_seen_trades`).
- Never classifies missing/disconnected intervals as zero trading activity
  (`DISCONNECTED_MISSING` stores `NULL`, never `0`).
- Never classifies an open WebSocket interval as provably complete solely because
  the socket stayed open (`completeness_proven = 0`,
  `source_coverage = 'CONTINUOUS_WS_OPEN_UNPROVEN_COMPLETENESS'`).
"""

from __future__ import annotations

import asyncio
import contextlib
import gzip
import hashlib
import json
import logging
import math
import os
import random
import resource
import shutil
import signal
import sqlite3
import time
from collections import OrderedDict
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from backend.research.hyperliquid_collector import (
    COINS,
    DEFAULT_DERIVATIVES_DB,
    SEEN_TRADE_RETENTION_MS,
    _composite_trade_identity,
    _exclusive_db_collect_lock,
    _safe_float,
    _safe_int,
    connect_derivatives_db,
)
from backend.research.prospective_ledger import assert_research_path, feature_availability

logger = logging.getLogger(__name__)

HYPERLIQUID_WS_URL = "wss://api.hyperliquid.xyz/ws"
DEFAULT_WS_HEALTH_PATH = Path("/home/mystic/mystic_research/hyperliquid_ws_health.json")
DEFAULT_WS_ARCHIVE_DIR = Path("/home/mystic/mystic_research/archive")
DEFAULT_WS_LOCK_PATH = Path("/home/mystic/mystic_research/hyperliquid_ws_daemon.lock")

BAR_SEC = 60
FINALIZE_GRACE_SEC = 2.0
FLUSH_INTERVAL_SEC = 5.0
PING_INTERVAL_SEC = 25.0
STALE_STREAM_TIMEOUT_SEC = 65.0
LATE_TRADE_THRESHOLD_SEC = 5.0

MAX_QUEUE_SIZE = 4096
MAX_LRU_SEEN_PER_COIN = 16_384
MAX_INMEM_TRADES_PER_BAR = 25_000
MAX_ACTIVE_BARS_PER_COIN = 6

BACKOFF_INITIAL_SEC = 1.0
BACKOFF_MAX_SEC = 60.0
MIN_DISK_FREE_BYTES = 2 * 1024 * 1024 * 1024  # 2.0 GiB minimum free disk guard
MAX_RESEARCH_DB_BYTES = 1024 * 1024 * 1024  # 1.0 GiB maximum research SQLite DB guard

# Empirically verified against live simultaneous Hyperliquid `bbo` + `trades` feeds
# and official `WsTrade` documentation: `B` lifts the ask (aggressive buy),
# `A` hits the bid (aggressive sell).
PROVIDER_SIDE_SEMANTICS: dict[str, str] = {
    "B": "AGGRESSIVE_BUY_TAKER_LIFTS_ASK",
    "A": "AGGRESSIVE_SELL_TAKER_HITS_BID",
}

# Bounded retention & cold-archival specification (non-destructive: zero existing rows deleted).
RETENTION_POLICY_SPEC: dict[str, Any] = {
    "policy_version": "MYSTIC_RESEARCH_RETENTION_V1",
    "delete_existing_records": False,
    "seen_trades_hot_window_hours": 24,
    "ws_bars_1m_hot_window_days": 90,
    "rest_snapshots_5m_hot_window_days": 90,
    "funding_history_hot_window_days": 365,
    "cold_archive_format": "jsonl.gz_with_sha256_manifest",
    "cold_archive_partition": "monthly_utc_YYYY_MM",
    "hot_db_soft_budget_mb": 300.0,
    "hot_db_hard_cap_mb": 1024.0,
    "min_disk_free_gib": 2.0,
}

_WS_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS hyperliquid_ws_bars_1m (
    coin TEXT NOT NULL,
    bar_open_epoch INTEGER NOT NULL,
    bar_close_epoch INTEGER NOT NULL,
    bar_open_utc TEXT NOT NULL,
    bar_close_utc TEXT NOT NULL,
    source_stream TEXT NOT NULL DEFAULT 'WS_PUBLIC_TRADES_CONTINUOUS',
    trade_dedup_method TEXT NOT NULL DEFAULT 'COMPOSITE_TIME_COIN_TID_V2',
    aggr_buy_ntl REAL,
    aggr_sell_ntl REAL,
    trade_count INTEGER,
    buy_trade_count INTEGER,
    sell_trade_count INTEGER,
    unknown_side_count INTEGER NOT NULL DEFAULT 0,
    net_aggr_flow_ntl REAL,
    trade_flow_imbalance REAL,
    flow_acceleration_ntl REAL,
    flow_accel_vs_5m_mean_ntl REAL,
    min_trade_ntl REAL,
    p50_trade_ntl REAL,
    p90_trade_ntl REAL,
    max_trade_ntl REAL,
    mean_trade_ntl REAL,
    whale_ntl_share REAL,
    bucket_lt_1k_count INTEGER,
    bucket_lt_1k_ntl REAL,
    bucket_1k_10k_count INTEGER,
    bucket_1k_10k_ntl REAL,
    bucket_10k_100k_count INTEGER,
    bucket_10k_100k_ntl REAL,
    bucket_ge_100k_count INTEGER,
    bucket_ge_100k_ntl REAL,
    min_event_time_ms INTEGER,
    max_event_time_ms INTEGER,
    first_observed_at_utc TEXT,
    last_observed_at_utc TEXT,
    mean_ingest_latency_ms REAL,
    max_ingest_latency_ms REAL,
    first_partial_available_at_utc TEXT,
    first_finalized_available_at_utc TEXT,
    first_finalized_snapshot_json TEXT,
    revision_history_json TEXT NOT NULL DEFAULT '[]',
    finalized_revision_count INTEGER NOT NULL DEFAULT 0,
    last_revised_at_utc TEXT,
    updated_at_utc TEXT NOT NULL,
    source_coverage TEXT NOT NULL,
    completeness_proven INTEGER NOT NULL DEFAULT 0 CHECK (completeness_proven IN (0, 1)),
    connected_sec REAL NOT NULL DEFAULT 0.0,
    connection_uptime_ratio REAL NOT NULL DEFAULT 0.0,
    reconnect_gap_count INTEGER NOT NULL DEFAULT 0,
    duplicate_obs_count INTEGER NOT NULL DEFAULT 0,
    late_trade_count INTEGER NOT NULL DEFAULT 0,
    queue_overflow_drops INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY(coin, bar_open_epoch)
);
CREATE INDEX IF NOT EXISTS ix_hl_ws_bars_coin_close ON hyperliquid_ws_bars_1m(coin, bar_close_epoch);
CREATE INDEX IF NOT EXISTS ix_hl_ws_bars_fin ON hyperliquid_ws_bars_1m(coin, first_finalized_available_at_utc);

CREATE TABLE IF NOT EXISTS hyperliquid_ws_seen_trades (
    coin TEXT NOT NULL,
    time_ms INTEGER NOT NULL,
    tid INTEGER NOT NULL,
    trade_sig TEXT NOT NULL DEFAULT '',
    notional_usd REAL NOT NULL,
    side_code TEXT NOT NULL,
    observed_at_ms INTEGER NOT NULL,
    first_seen_at_utc TEXT NOT NULL,
    PRIMARY KEY(coin, time_ms, tid, trade_sig)
);
CREATE INDEX IF NOT EXISTS ix_hl_ws_seen_coin_time ON hyperliquid_ws_seen_trades(coin, time_ms);

CREATE TABLE IF NOT EXISTS hyperliquid_ws_state (
    coin TEXT PRIMARY KEY,
    prune_floor_time_ms INTEGER NOT NULL DEFAULT 0,
    max_event_time_ms INTEGER,
    last_bar_open_epoch INTEGER,
    updated_at_utc TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS hyperliquid_ws_heartbeat (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    pid INTEGER,
    started_at_utc TEXT NOT NULL,
    last_heartbeat_at_utc TEXT NOT NULL,
    last_message_at_utc TEXT,
    last_pong_at_utc TEXT,
    status TEXT NOT NULL,
    connected INTEGER NOT NULL DEFAULT 0,
    reconnect_count INTEGER NOT NULL DEFAULT 0,
    total_unique_trades INTEGER NOT NULL DEFAULT 0,
    total_duplicate_obs INTEGER NOT NULL DEFAULT 0,
    total_late_trades INTEGER NOT NULL DEFAULT 0,
    total_queue_overflow_drops INTEGER NOT NULL DEFAULT 0,
    queue_high_water INTEGER NOT NULL DEFAULT 0,
    rss_mb REAL,
    db_size_bytes INTEGER,
    disk_free_bytes INTEGER,
    consecutive_failures INTEGER NOT NULL DEFAULT 0,
    last_error TEXT
);
"""


def _iso_utc(epoch_sec: float) -> str:
    return datetime.fromtimestamp(float(epoch_sec), tz=timezone.utc).isoformat()


def _parse_iso_epoch(raw: str | None) -> float | None:
    if not raw:
        return None
    dt = datetime.fromisoformat(str(raw).replace("Z", "+00:00"))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.timestamp()


def current_rss_mb() -> float:
    """Return current process max/resident memory in MiB (`ru_maxrss` is KiB on Linux)."""
    usage = resource.getrusage(resource.RUSAGE_SELF)
    return round(float(usage.ru_maxrss) / 1024.0, 3)


_WS_SCHEMA_READY_PATHS: set[tuple[str, int]] = set()


def connect_ws_research_db(path: Path | str = DEFAULT_DERIVATIVES_DB) -> sqlite3.Connection:
    """Open research SQLite DB and ensure both REST and WS schemas exist without deleting data."""
    target = assert_research_path(Path(path))
    ino = target.stat().st_ino if target.exists() else -1
    key = (str(target), ino)
    if ino > 0 and key in _WS_SCHEMA_READY_PATHS:
        conn = sqlite3.connect(str(target), timeout=15.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA busy_timeout=15000")
        return conn
    conn = connect_derivatives_db(target)
    conn.execute("PRAGMA busy_timeout=15000")
    conn.executescript(_WS_SCHEMA_SQL)
    existing_cols = {str(r[1]) for r in conn.execute("PRAGMA table_info(hyperliquid_ws_bars_1m)").fetchall()}
    if "revision_history_json" not in existing_cols:
        conn.execute("ALTER TABLE hyperliquid_ws_bars_1m ADD COLUMN revision_history_json TEXT NOT NULL DEFAULT '[]'")
    conn.commit()
    if target.exists():
        _WS_SCHEMA_READY_PATHS.add((str(target), target.stat().st_ino))
    return conn


@dataclass(frozen=True, slots=True)
class SanitizedWsTrade:
    """Wallet-free public trade observation."""

    coin: str
    time_ms: int
    tid: int | None
    px: float
    sz: float
    notional_usd: float
    side: str
    observed_epoch: float
    comp_key: tuple[str, int, int, str]


def sanitize_ws_trade(raw: Any, observed_epoch: float) -> SanitizedWsTrade | None:
    """Validate one `WsTrade` dict and immediately discard `users`, `hash`, and non-4-coin symbols."""
    if not isinstance(raw, dict):
        return None
    # Explicitly ignore `raw.get("users")` and `raw.get("hash")` — never copied or logged.
    coin = str(raw.get("coin") or "").strip().upper()
    if coin not in COINS:
        return None
    px = _safe_float(raw.get("px"))
    sz = _safe_float(raw.get("sz"))
    tms = _safe_int(raw.get("time"))
    if px is None or sz is None or tms is None or px <= 0.0 or sz <= 0.0 or tms <= 0:
        return None
    tid = _safe_int(raw.get("tid"))
    side = str(raw.get("side") or "").strip().upper()
    ntl = float(px * sz)
    if not math.isfinite(ntl) or ntl <= 0.0:
        return None
    comp_key = _composite_trade_identity(coin, tms, tid, px, sz, side)
    return SanitizedWsTrade(
        coin=coin,
        time_ms=int(tms),
        tid=tid,
        px=float(px),
        sz=float(sz),
        notional_usd=ntl,
        side=side,
        observed_epoch=float(observed_epoch),
        comp_key=comp_key,
    )


def _quantile_sorted(sorted_vals: list[float], q: float) -> float | None:
    if not sorted_vals:
        return None
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    pos = max(0.0, min(1.0, float(q))) * (len(sorted_vals) - 1)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return float(sorted_vals[lo])
    frac = pos - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


def compute_reconnect_backoff_sec(attempt: int, *, jitter_ratio: float = 0.20, rng: random.Random | None = None) -> float:
    """Bounded exponential reconnect backoff `1s -> 2s -> 4s -> ... -> 60s` with bounded jitter."""
    step = max(0, int(attempt))
    base = min(BACKOFF_MAX_SEC, BACKOFF_INITIAL_SEC * (2.0 ** min(step, 10)))
    if jitter_ratio <= 0.0:
        return float(base)
    gen = rng if rng is not None else random
    factor = 1.0 + gen.uniform(-jitter_ratio, jitter_ratio)
    return float(min(BACKOFF_MAX_SEC, max(0.25, base * factor)))


@dataclass
class BarAccumulator:
    """In-memory state for one `(coin, bar_open_epoch)` 1-minute research bar."""

    coin: str
    bar_open_epoch: int
    aggr_buy_ntl: float = 0.0
    aggr_sell_ntl: float = 0.0
    trade_count: int = 0
    buy_trade_count: int = 0
    sell_trade_count: int = 0
    unknown_side_count: int = 0
    min_trade_ntl: float | None = None
    max_trade_ntl: float | None = None
    total_ntl: float = 0.0
    bucket_lt_1k_count: int = 0
    bucket_lt_1k_ntl: float = 0.0
    bucket_1k_10k_count: int = 0
    bucket_1k_10k_ntl: float = 0.0
    bucket_10k_100k_count: int = 0
    bucket_10k_100k_ntl: float = 0.0
    bucket_ge_100k_count: int = 0
    bucket_ge_100k_ntl: float = 0.0
    trade_ntls: list[float] = field(default_factory=list)
    min_event_time_ms: int | None = None
    max_event_time_ms: int | None = None
    first_observed_epoch: float | None = None
    last_observed_epoch: float | None = None
    sum_ingest_latency_ms: float = 0.0
    max_ingest_latency_ms: float | None = None
    first_partial_available_at_utc: str | None = None
    first_finalized_available_at_utc: str | None = None
    first_finalized_snapshot_json: str | None = None
    revision_history_json: str = "[]"
    finalized_revision_count: int = 0
    last_revised_at_utc: str | None = None
    duplicate_obs_count: int = 0
    late_trade_count: int = 0
    queue_overflow_drops: int = 0
    dirty: bool = True

    def add_unique_trade(self, tr: SanitizedWsTrade, *, is_late: bool = False) -> None:
        ntl = tr.notional_usd
        self.trade_count += 1
        self.total_ntl += ntl
        if tr.side == "B":
            self.aggr_buy_ntl += ntl
            self.buy_trade_count += 1
        elif tr.side == "A":
            self.aggr_sell_ntl += ntl
            self.sell_trade_count += 1
        else:
            self.unknown_side_count += 1

        self.min_trade_ntl = ntl if self.min_trade_ntl is None else min(self.min_trade_ntl, ntl)
        self.max_trade_ntl = ntl if self.max_trade_ntl is None else max(self.max_trade_ntl, ntl)
        if ntl < 1_000.0:
            self.bucket_lt_1k_count += 1
            self.bucket_lt_1k_ntl += ntl
        elif ntl < 10_000.0:
            self.bucket_1k_10k_count += 1
            self.bucket_1k_10k_ntl += ntl
        elif ntl < 100_000.0:
            self.bucket_10k_100k_count += 1
            self.bucket_10k_100k_ntl += ntl
        else:
            self.bucket_ge_100k_count += 1
            self.bucket_ge_100k_ntl += ntl

        if len(self.trade_ntls) < MAX_INMEM_TRADES_PER_BAR:
            self.trade_ntls.append(ntl)
        else:
            # Bounded-memory deterministic reservoir replacement above 25,000 prints/min/coin.
            slot = (self.trade_count * 2654435761) % MAX_INMEM_TRADES_PER_BAR
            self.trade_ntls[slot] = ntl

        self.min_event_time_ms = tr.time_ms if self.min_event_time_ms is None else min(self.min_event_time_ms, tr.time_ms)
        self.max_event_time_ms = tr.time_ms if self.max_event_time_ms is None else max(self.max_event_time_ms, tr.time_ms)
        self.first_observed_epoch = tr.observed_epoch if self.first_observed_epoch is None else min(self.first_observed_epoch, tr.observed_epoch)
        self.last_observed_epoch = tr.observed_epoch if self.last_observed_epoch is None else max(self.last_observed_epoch, tr.observed_epoch)
        lat_ms = max(0.0, tr.observed_epoch * 1000.0 - float(tr.time_ms))
        self.sum_ingest_latency_ms += lat_ms
        self.max_ingest_latency_ms = lat_ms if self.max_ingest_latency_ms is None else max(self.max_ingest_latency_ms, lat_ms)
        if is_late:
            self.late_trade_count += 1
        self.dirty = True


class ConnectionIntervalTracker:
    """Tracks actual subscribed socket intervals `[start_epoch, end_epoch]` and stream liveness."""

    def __init__(self, *, max_intervals: int = 2048) -> None:
        self._intervals: list[tuple[float, float | None]] = []
        self._active_start: float | None = None
        self._max_intervals = int(max_intervals)
        self.reconnect_events: list[float] = []
        self.last_liveness_epoch: float | None = None

    @property
    def is_connected(self) -> bool:
        return self._active_start is not None

    def mark_subscribed(self, at_epoch: float, *, is_reconnect: bool = False) -> None:
        t = float(at_epoch)
        if self._active_start is None:
            self._active_start = t
            self._intervals.append((t, None))
            if len(self._intervals) > self._max_intervals:
                self._intervals = self._intervals[-self._max_intervals :]
        if is_reconnect:
            self.reconnect_events.append(t)
            if len(self.reconnect_events) > self._max_intervals:
                self.reconnect_events = self.reconnect_events[-self._max_intervals :]
        self.last_liveness_epoch = t

    def mark_liveness(self, at_epoch: float) -> None:
        t = float(at_epoch)
        if self.last_liveness_epoch is None or t > self.last_liveness_epoch:
            self.last_liveness_epoch = t

    def mark_disconnected(self, at_epoch: float) -> None:
        t = float(at_epoch)
        if self._active_start is not None and self._intervals:
            start, end = self._intervals[-1]
            if end is None:
                self._intervals[-1] = (start, max(start, t))
        self._active_start = None
        self.reconnect_events.append(t)
        if len(self.reconnect_events) > self._max_intervals:
            self.reconnect_events = self.reconnect_events[-self._max_intervals :]

    def bar_connection_stats(self, bar_open_epoch: int, now_epoch: float) -> tuple[float, int, bool, bool]:
        """Return `(connected_sec, reconnect_gap_count, started_mid_bar, liveness_confirmed)`."""
        lo = float(bar_open_epoch)
        hi = min(float(bar_open_epoch + BAR_SEC), float(now_epoch))
        if hi <= lo:
            return 0.0, 0, False, False

        covered = 0.0
        started_mid_bar = False
        segments_in_bar = 0
        for s_raw, e_raw in self._intervals:
            e_eff = float(now_epoch) if e_raw is None else float(e_raw)
            if e_eff <= lo or s_raw >= hi:
                continue
            segments_in_bar += 1
            if s_raw > lo + 0.05:
                started_mid_bar = True
            seg_lo = max(lo, s_raw)
            seg_hi = min(hi, e_eff)
            if seg_hi > seg_lo:
                covered += seg_hi - seg_lo

        covered = min(float(BAR_SEC), max(0.0, covered))
        rec_in_bar = sum(1 for ev in self.reconnect_events if lo <= ev <= float(bar_open_epoch + BAR_SEC))
        # If multiple disjoint segments occurred inside one minute, at least one reconnect gap happened.
        if segments_in_bar > 1:
            rec_in_bar = max(rec_in_bar, segments_in_bar - 1)
        liveness_ok = self.last_liveness_epoch is not None and self.last_liveness_epoch >= lo
        return covered, rec_in_bar, started_mid_bar, liveness_ok


class HyperliquidWsAggregator:
    """Stateful, bounded-memory, restart-safe 1-minute bar aggregator & SQLite writer."""

    def __init__(
        self,
        *,
        derivatives_db_path: Path | str = DEFAULT_DERIVATIVES_DB,
        health_path: Path | str = DEFAULT_WS_HEALTH_PATH,
        min_disk_free_bytes: int = MIN_DISK_FREE_BYTES,
        max_db_bytes: int = MAX_RESEARCH_DB_BYTES,
    ) -> None:
        self.db_path = assert_research_path(Path(derivatives_db_path))
        self.health_path = assert_research_path(Path(health_path))
        self.min_disk_free_bytes = int(min_disk_free_bytes)
        self.max_db_bytes = int(max_db_bytes)

        self.conn_tracker = ConnectionIntervalTracker()
        self._lru_seen: dict[str, OrderedDict[tuple[str, int, int, str], None]] = {c: OrderedDict() for c in COINS}
        self._prune_floor_ms: dict[str, int] = dict.fromkeys(COINS, 0)
        self._max_event_ms: dict[str, int] = {}
        self._bars: dict[tuple[str, int], BarAccumulator] = {}
        self._pending_seen_inserts: list[tuple[str, int, int, str, float, str, int, str]] = []

        self.started_epoch = time.time()
        self.total_unique_trades = 0
        self.total_duplicate_obs = 0
        self.total_late_trades = 0
        self.total_queue_overflow_drops = 0
        self.reconnect_count = 0
        self.queue_high_water = 0
        self.consecutive_failures = 0
        self.last_message_epoch: float | None = None
        self.last_pong_epoch: float | None = None
        self.last_error: str | None = None
        self.storage_guard_tripped = False

        self._recover_from_sqlite()

    def _lru_contains(self, coin: str, key: tuple[str, int, int, str]) -> bool:
        od = self._lru_seen[coin]
        if key in od:
            od.move_to_end(key)
            return True
        return False

    def _lru_add(self, coin: str, key: tuple[str, int, int, str]) -> None:
        od = self._lru_seen[coin]
        od[key] = None
        od.move_to_end(key)
        while len(od) > MAX_LRU_SEEN_PER_COIN:
            od.popitem(last=False)

    def _recover_from_sqlite(self) -> None:
        """Reload recent seen trades and unfinalized/recent 1m bars so restarts are lossless."""
        with _exclusive_db_collect_lock(self.db_path):
            conn = connect_ws_research_db(self.db_path)
            try:
                for row in conn.execute("SELECT coin, prune_floor_time_ms, max_event_time_ms FROM hyperliquid_ws_state"):
                    c = str(row["coin"]).upper()
                    if c in COINS:
                        self._prune_floor_ms[c] = int(row["prune_floor_time_ms"] or 0)
                        if row["max_event_time_ms"] is not None:
                            self._max_event_ms[c] = int(row["max_event_time_ms"])

                hb = conn.execute("SELECT * FROM hyperliquid_ws_heartbeat WHERE id=1").fetchone()
                if hb is not None:
                    self.total_unique_trades = int(hb["total_unique_trades"] or 0)
                    self.total_duplicate_obs = int(hb["total_duplicate_obs"] or 0)
                    self.total_late_trades = int(hb["total_late_trades"] or 0)
                    self.total_queue_overflow_drops = int(hb["total_queue_overflow_drops"] or 0)

                # Pre-warm per-coin LRU cache with the most recent `MAX_LRU_SEEN_PER_COIN` trades
                # and reconstruct active/recent 3-minute bar accumulators from durable seen trades.
                recent_bar_floor_epoch = (int(time.time()) // BAR_SEC - 3) * BAR_SEC
                for coin in COINS:
                    rows = conn.execute(
                        """
                        SELECT coin, time_ms, tid, trade_sig, notional_usd, side_code, observed_at_ms
                        FROM hyperliquid_ws_seen_trades
                        WHERE coin=?
                        ORDER BY time_ms DESC
                        LIMIT ?
                        """,
                        (coin, MAX_LRU_SEEN_PER_COIN),
                    ).fetchall()
                    for r in reversed(rows):
                        key = (str(r["coin"]), int(r["time_ms"]), int(r["tid"]), str(r["trade_sig"]))
                        self._lru_add(coin, key)

                    bar_rows = conn.execute(
                        """
                        SELECT * FROM hyperliquid_ws_bars_1m
                        WHERE coin=? AND (first_finalized_available_at_utc IS NULL OR bar_open_epoch >= ?)
                        ORDER BY bar_open_epoch ASC
                        """,
                        (coin, recent_bar_bar_floor := recent_bar_floor_epoch),
                    ).fetchall()
                    _ = recent_bar_bar_floor
                    for brow in bar_rows:
                        b_open = int(brow["bar_open_epoch"])
                        acc = BarAccumulator(
                            coin=coin,
                            bar_open_epoch=b_open,
                            first_partial_available_at_utc=brow["first_partial_available_at_utc"],
                            first_finalized_available_at_utc=brow["first_finalized_available_at_utc"],
                            first_finalized_snapshot_json=brow["first_finalized_snapshot_json"],
                            revision_history_json=str(dict(brow).get("revision_history_json") or "[]"),
                            finalized_revision_count=int(brow["finalized_revision_count"] or 0),
                            last_revised_at_utc=brow["last_revised_at_utc"],
                            duplicate_obs_count=int(brow["duplicate_obs_count"] or 0),
                            late_trade_count=int(brow["late_trade_count"] or 0),
                            queue_overflow_drops=int(brow["queue_overflow_drops"] or 0),
                            dirty=False,
                        )
                        seen_in_bar = conn.execute(
                            """
                            SELECT coin, time_ms, tid, trade_sig, notional_usd, side_code, observed_at_ms
                            FROM hyperliquid_ws_seen_trades
                            WHERE coin=? AND time_ms >= ? AND time_ms < ?
                            ORDER BY time_ms ASC
                            """,
                            (coin, b_open * 1000, (b_open + BAR_SEC) * 1000),
                        ).fetchall()
                        for srow in seen_in_bar:
                            ntl = float(srow["notional_usd"])
                            tms = int(srow["time_ms"])
                            tid_val = int(srow["tid"]) if int(srow["tid"]) >= 0 else None
                            tr = SanitizedWsTrade(
                                coin=coin,
                                time_ms=tms,
                                tid=tid_val,
                                px=ntl,
                                sz=1.0,
                                notional_usd=ntl,
                                side=str(srow["side_code"]),
                                observed_epoch=float(srow["observed_at_ms"]) / 1000.0,
                                comp_key=(coin, tms, int(srow["tid"]), str(srow["trade_sig"])),
                            )
                            acc.add_unique_trade(tr, is_late=False)
                        acc.dirty = brow["first_finalized_available_at_utc"] is None
                        self._bars[(coin, b_open)] = acc
            finally:
                conn.close()

    def _get_or_load_bar(self, conn: sqlite3.Connection | None, coin: str, bar_open_epoch: int) -> BarAccumulator:
        key = (coin, bar_open_epoch)
        acc = self._bars.get(key)
        if acc is not None:
            return acc
        acc = BarAccumulator(coin=coin, bar_open_epoch=bar_open_epoch)
        if conn is not None:
            brow = conn.execute(
                "SELECT * FROM hyperliquid_ws_bars_1m WHERE coin=? AND bar_open_epoch=?",
                (coin, bar_open_epoch),
            ).fetchone()
            if brow is not None:
                acc.first_partial_available_at_utc = brow["first_partial_available_at_utc"]
                acc.first_finalized_available_at_utc = brow["first_finalized_available_at_utc"]
                acc.first_finalized_snapshot_json = brow["first_finalized_snapshot_json"]
                acc.revision_history_json = str(dict(brow).get("revision_history_json") or "[]")
                acc.finalized_revision_count = int(brow["finalized_revision_count"] or 0)
                acc.last_revised_at_utc = brow["last_revised_at_utc"]
                acc.duplicate_obs_count = int(brow["duplicate_obs_count"] or 0)
                acc.late_trade_count = int(brow["late_trade_count"] or 0)
                acc.queue_overflow_drops = int(brow["queue_overflow_drops"] or 0)
                seen_in_bar = conn.execute(
                    """
                    SELECT time_ms, tid, trade_sig, notional_usd, side_code, observed_at_ms
                    FROM hyperliquid_ws_seen_trades
                    WHERE coin=? AND time_ms >= ? AND time_ms < ?
                    ORDER BY time_ms ASC
                    """,
                    (coin, bar_open_epoch * 1000, (bar_open_epoch + BAR_SEC) * 1000),
                ).fetchall()
                for srow in seen_in_bar:
                    ntl = float(srow["notional_usd"])
                    tms = int(srow["time_ms"])
                    tr = SanitizedWsTrade(
                        coin=coin,
                        time_ms=tms,
                        tid=int(srow["tid"]) if int(srow["tid"]) >= 0 else None,
                        px=ntl,
                        sz=1.0,
                        notional_usd=ntl,
                        side=str(srow["side_code"]),
                        observed_epoch=float(srow["observed_at_ms"]) / 1000.0,
                        comp_key=(coin, tms, int(srow["tid"]), str(srow["trade_sig"])),
                    )
                    acc.add_unique_trade(tr, is_late=False)
        self._bars[key] = acc
        return acc

    def note_queue_overflow(self, observed_epoch: float, count: int = 1) -> None:
        bar_open = (int(observed_epoch) // BAR_SEC) * BAR_SEC
        self.total_queue_overflow_drops += int(count)
        for coin in COINS:
            acc = self._bars.setdefault((coin, bar_open), BarAccumulator(coin=coin, bar_open_epoch=bar_open))
            acc.queue_overflow_drops += int(count)
            acc.dirty = True

    def ingest_raw_trades_message(self, data_list: Any, observed_epoch: float) -> int:
        """Sanitize, deduplicate, and aggregate a batch of `WsTrade` dicts."""
        if not isinstance(data_list, list):
            return 0
        self.last_message_epoch = float(observed_epoch)
        self.conn_tracker.mark_liveness(observed_epoch)

        candidates: list[SanitizedWsTrade] = []
        for item in data_list:
            san = sanitize_ws_trade(item, observed_epoch)
            if san is None:
                continue
            bar_open = (san.time_ms // 60_000) * BAR_SEC
            prune_floor = self._prune_floor_ms.get(san.coin, 0)
            if prune_floor > 0 and san.time_ms < prune_floor:
                self.total_duplicate_obs += 1
                acc_dup = self._bars.get((san.coin, bar_open))
                if acc_dup is not None:
                    acc_dup.duplicate_obs_count += 1
                    acc_dup.dirty = True
                continue
            if self._lru_contains(san.coin, san.comp_key):
                self.total_duplicate_obs += 1
                acc_dup = self._bars.setdefault((san.coin, bar_open), BarAccumulator(coin=san.coin, bar_open_epoch=bar_open))
                acc_dup.duplicate_obs_count += 1
                acc_dup.dirty = True
                continue
            candidates.append(san)

        if not candidates:
            return 0

        # Check SQLite durable seen-trades for any candidate not in the bounded LRU cache
        by_coin: dict[str, list[SanitizedWsTrade]] = {}
        for c_tr in candidates:
            by_coin.setdefault(c_tr.coin, []).append(c_tr)

        accepted = 0
        with _exclusive_db_collect_lock(self.db_path):
            conn = connect_ws_research_db(self.db_path)
            try:
                for coin, c_list in by_coin.items():
                    min_ms = min(x.time_ms for x in c_list)
                    max_ms = max(x.time_ms for x in c_list)
                    db_seen = {
                        (str(r[0]), int(r[1]), int(r[2]), str(r[3]))
                        for r in conn.execute(
                            """
                            SELECT coin, time_ms, tid, trade_sig
                            FROM hyperliquid_ws_seen_trades
                            WHERE coin=? AND time_ms BETWEEN ? AND ?
                            """,
                            (coin, min_ms, max_ms),
                        ).fetchall()
                    }
                    for tr in c_list:
                        bar_open = (tr.time_ms // 60_000) * BAR_SEC
                        acc = self._get_or_load_bar(conn, coin, bar_open)
                        if tr.comp_key in db_seen or self._lru_contains(coin, tr.comp_key):
                            self.total_duplicate_obs += 1
                            acc.duplicate_obs_count += 1
                            acc.dirty = True
                            self._lru_add(coin, tr.comp_key)
                            continue

                        self._lru_add(coin, tr.comp_key)
                        db_seen.add(tr.comp_key)
                        is_late = (
                            acc.first_finalized_available_at_utc is not None
                            or (tr.observed_epoch - (tr.time_ms / 1000.0)) > LATE_TRADE_THRESHOLD_SEC
                            or tr.observed_epoch >= float(bar_open + BAR_SEC + FINALIZE_GRACE_SEC)
                        )
                        acc.add_unique_trade(tr, is_late=is_late)
                        if is_late:
                            self.total_late_trades += 1
                        self.total_unique_trades += 1
                        prev_max = self._max_event_ms.get(coin)
                        self._max_event_ms[coin] = tr.time_ms if prev_max is None else max(prev_max, tr.time_ms)
                        self._pending_seen_inserts.append(
                            (
                                tr.comp_key[0],
                                tr.comp_key[1],
                                tr.comp_key[2],
                                tr.comp_key[3],
                                float(tr.notional_usd),
                                tr.side,
                                round(tr.observed_epoch * 1000.0),
                                _iso_utc(tr.observed_epoch),
                            )
                        )
                        accepted += 1
            finally:
                conn.close()
        return accepted

    def record_disconnected_minute_marker(self, bar_open_epoch: int, recorded_epoch: float) -> None:
        """Explicitly record an auditable `DISCONNECTED_MISSING` minute with `NULL` flow (never `0`)."""
        for coin in COINS:
            key = (coin, int(bar_open_epoch))
            if key not in self._bars:
                acc = BarAccumulator(coin=coin, bar_open_epoch=int(bar_open_epoch))
                acc.dirty = True
                self._bars[key] = acc
        self.flush(now_epoch=recorded_epoch)

    def _classify_coverage(
        self,
        acc: BarAccumulator,
        connected_sec: float,
        reconnect_gaps: int,
        started_mid_bar: bool,
        liveness_ok: bool,
        is_finalized_window: bool,
    ) -> tuple[str, bool]:
        """Return `(source_coverage, values_are_missing_null)`.

        Invariants:
        - Missing/unobserved intervals (`connected_sec <= 0` with `trade_count == 0`,
          or partial/unconfirmed intervals with `0` observed prints) return
          `values_are_missing_null = True` so SQLite stores `NULL`, NEVER `0`.
        - Connected intervals NEVER claim `completeness_proven = 1`.
        """
        if acc.queue_overflow_drops > 0:
            return "PARTIAL_QUEUE_BACKPRESSURE", (acc.trade_count == 0)
        if connected_sec <= 0.0 and acc.trade_count == 0:
            return "DISCONNECTED_MISSING", True
        if not is_finalized_window:
            if started_mid_bar or reconnect_gaps > 0:
                return "PARTIAL_IN_PROGRESS_WITH_GAP", (acc.trade_count == 0)
            return "PARTIAL_BAR_IN_PROGRESS", False
        if reconnect_gaps > 0 or (connected_sec < 59.5 and not started_mid_bar):
            return "PARTIAL_RECONNECT_GAP", (acc.trade_count == 0)
        if started_mid_bar or connected_sec < 59.5:
            return "PARTIAL_SUBSCRIPTION_START", (acc.trade_count == 0)
        if not liveness_ok and acc.trade_count == 0:
            return "PARTIAL_HEARTBEAT_UNCONFIRMED", True
        if acc.trade_count == 0:
            return "QUIET_CONTINUOUS_WS_UNPROVEN_COMPLETENESS", False
        return "CONTINUOUS_WS_OPEN_UNPROVEN_COMPLETENESS", False

    def _compute_prior_flow_acceleration(
        self,
        conn: sqlite3.Connection,
        coin: str,
        bar_open_epoch: int,
        net_flow: float | None,
        coverage: str,
    ) -> tuple[float | None, float | None]:
        """Compute causal 1m flow acceleration only when current and prior bars have observed continuous flow."""
        if net_flow is None or not coverage.startswith(("CONTINUOUS_WS_", "QUIET_CONTINUOUS_WS_")):
            return None, None
        prior_rows = conn.execute(
            """
            SELECT bar_open_epoch, net_aggr_flow_ntl, source_coverage
            FROM hyperliquid_ws_bars_1m
            WHERE coin=? AND bar_open_epoch BETWEEN ? AND ?
            ORDER BY bar_open_epoch ASC
            """,
            (coin, bar_open_epoch - 5 * BAR_SEC, bar_open_epoch - BAR_SEC),
        ).fetchall()
        by_open = {
            int(r["bar_open_epoch"]): float(r["net_aggr_flow_ntl"])
            for r in prior_rows
            if r["net_aggr_flow_ntl"] is not None and str(r["source_coverage"] or "").startswith(("CONTINUOUS_WS_", "QUIET_CONTINUOUS_WS_"))
        }
        prev_1m = by_open.get(bar_open_epoch - BAR_SEC)
        accel_1m = (net_flow - prev_1m) if prev_1m is not None else None
        prev_5 = [v for k, v in by_open.items() if k < bar_open_epoch]
        accel_5m = (net_flow - (sum(prev_5) / len(prev_5))) if len(prev_5) >= 3 else None
        return accel_1m, accel_5m

    def _check_storage_safety(self) -> tuple[bool, int, int, str | None]:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        disk_free = shutil.disk_usage(self.db_path.parent).free
        db_size = self.db_path.stat().st_size if self.db_path.exists() else 0
        if disk_free < self.min_disk_free_bytes:
            return False, db_size, disk_free, f"DISK_FREE_BELOW_MIN:{disk_free}<{self.min_disk_free_bytes}"
        if db_size > self.max_db_bytes:
            return False, db_size, disk_free, f"RESEARCH_DB_ABOVE_CAP:{db_size}>{self.max_db_bytes}"
        return True, db_size, disk_free, None

    def flush(self, *, now_epoch: float | None = None, status_override: str | None = None) -> dict[str, Any]:
        """Durably flush seen trades, open/finalized 1m bars, heartbeat, and health JSON."""
        moment = float(now_epoch if now_epoch is not None else time.time())
        now_iso = _iso_utc(moment)
        cur_open_bar = (int(moment) // BAR_SEC) * BAR_SEC

        # Ensure current and immediately closing minutes exist for connected coins so quiet continuous minutes are tracked accurately
        if self.conn_tracker.is_connected:
            for b_ep in (cur_open_bar - BAR_SEC, cur_open_bar):
                conn_s, _, _, _ = self.conn_tracker.bar_connection_stats(b_ep, moment)
                if conn_s > 0.0:
                    for coin in COINS:
                        self._bars.setdefault((coin, b_ep), BarAccumulator(coin=coin, bar_open_epoch=b_ep))

        storage_ok, db_size, disk_free, storage_err = self._check_storage_safety()
        if not storage_ok:
            self.storage_guard_tripped = True
            self.last_error = storage_err
            if len(self._pending_seen_inserts) > MAX_LRU_SEEN_PER_COIN:
                del self._pending_seen_inserts[:-MAX_LRU_SEEN_PER_COIN]
            payload = {
                "status": "STORAGE_GUARD_PAUSED",
                "captured_at_utc": now_iso,
                "pid": os.getpid(),
                "connected": self.conn_tracker.is_connected,
                "rss_mb": current_rss_mb(),
                "db_size_bytes": db_size,
                "disk_free_bytes": disk_free,
                "last_error": storage_err,
            }
            self._write_health_file(payload)
            return payload

        self.storage_guard_tripped = False
        bars_upserted = 0
        seen_flushed = 0
        staged_prune_floors: dict[str, int] = {}
        staged_bar_commits: list[tuple[tuple[str, int], str | None, str | None, str | None, str, int, str | None]] = []

        with _exclusive_db_collect_lock(self.db_path):
            conn = connect_ws_research_db(self.db_path)
            try:
                conn.execute("BEGIN IMMEDIATE")

                if self._pending_seen_inserts:
                    conn.executemany(
                        """
                        INSERT OR IGNORE INTO hyperliquid_ws_seen_trades (
                            coin, time_ms, tid, trade_sig, notional_usd, side_code, observed_at_ms, first_seen_at_utc
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        self._pending_seen_inserts,
                    )
                    seen_flushed = len(self._pending_seen_inserts)

                for coin in COINS:
                    max_ms = self._max_event_ms.get(coin)
                    if max_ms is not None:
                        new_floor = max(self._prune_floor_ms.get(coin, 0), 0, max_ms - SEEN_TRADE_RETENTION_MS)
                        staged_prune_floors[coin] = new_floor
                        if new_floor > 0:
                            conn.execute(
                                "DELETE FROM hyperliquid_ws_seen_trades WHERE coin=? AND time_ms < ?",
                                (coin, new_floor),
                            )
                        conn.execute(
                            """
                            INSERT INTO hyperliquid_ws_state (coin, prune_floor_time_ms, max_event_time_ms, last_bar_open_epoch, updated_at_utc)
                            VALUES (?, ?, ?, ?, ?)
                            ON CONFLICT(coin) DO UPDATE SET
                                prune_floor_time_ms = MAX(hyperliquid_ws_state.prune_floor_time_ms, excluded.prune_floor_time_ms),
                                max_event_time_ms = MAX(COALESCE(hyperliquid_ws_state.max_event_time_ms, 0), COALESCE(excluded.max_event_time_ms, 0)),
                                last_bar_open_epoch = excluded.last_bar_open_epoch,
                                updated_at_utc = excluded.updated_at_utc
                            """,
                            (coin, new_floor, max_ms, cur_open_bar, now_iso),
                        )

                ordered_keys = sorted(self._bars.keys(), key=lambda item: (item[1], item[0]))
                for key in ordered_keys:
                    acc = self._bars[key]
                    bar_close = acc.bar_open_epoch + BAR_SEC
                    is_finalized_window = moment >= float(bar_close) + FINALIZE_GRACE_SEC
                    if not acc.dirty and (acc.first_finalized_available_at_utc is not None or not is_finalized_window):
                        continue

                    conn_sec, rec_gaps, started_mid, liveness_ok = self.conn_tracker.bar_connection_stats(acc.bar_open_epoch, moment)
                    uptime_ratio = min(1.0, max(0.0, conn_sec / float(BAR_SEC)))
                    coverage, missing_null = self._classify_coverage(
                        acc,
                        conn_sec,
                        rec_gaps,
                        started_mid,
                        liveness_ok,
                        is_finalized_window,
                    )

                    if missing_null:
                        buy_ntl = sell_ntl = net_flow = imb = accel_1m = accel_5m = None
                        t_cnt = b_cnt = s_cnt = None
                        min_ntl = p50_ntl = p90_ntl = max_ntl = mean_ntl = whale_share = None
                        b_lt1k_c = b_1k10k_c = b_10k100k_c = b_ge100k_c = None
                        b_lt1k_n = b_1k10k_n = b_10k100k_n = b_ge100k_n = None
                    else:
                        buy_ntl = float(acc.aggr_buy_ntl)
                        sell_ntl = float(acc.aggr_sell_ntl)
                        t_cnt = int(acc.trade_count)
                        b_cnt = int(acc.buy_trade_count)
                        s_cnt = int(acc.sell_trade_count)
                        net_flow = buy_ntl - sell_ntl
                        tot_bs = buy_ntl + sell_ntl
                        imb = ((buy_ntl - sell_ntl) / tot_bs) if tot_bs > 0.0 else None
                        accel_1m, accel_5m = self._compute_prior_flow_acceleration(conn, acc.coin, acc.bar_open_epoch, net_flow, coverage)
                        if t_cnt > 0:
                            sorted_ntls = sorted(acc.trade_ntls)
                            min_ntl = float(acc.min_trade_ntl) if acc.min_trade_ntl is not None else sorted_ntls[0]
                            p50_ntl = _quantile_sorted(sorted_ntls, 0.50)
                            p90_ntl = _quantile_sorted(sorted_ntls, 0.90)
                            max_ntl = float(acc.max_trade_ntl) if acc.max_trade_ntl is not None else sorted_ntls[-1]
                            mean_ntl = float(acc.total_ntl / t_cnt)
                            whale_share = float(acc.bucket_ge_100k_ntl / acc.total_ntl) if acc.total_ntl > 0.0 else 0.0
                            b_lt1k_c, b_lt1k_n = int(acc.bucket_lt_1k_count), float(acc.bucket_lt_1k_ntl)
                            b_1k10k_c, b_1k10k_n = int(acc.bucket_1k_10k_count), float(acc.bucket_1k_10k_ntl)
                            b_10k100k_c, b_10k100k_n = int(acc.bucket_10k_100k_count), float(acc.bucket_10k_100k_ntl)
                            b_ge100k_c, b_ge100k_n = int(acc.bucket_ge_100k_count), float(acc.bucket_ge_100k_ntl)
                        else:
                            min_ntl = p50_ntl = p90_ntl = max_ntl = mean_ntl = whale_share = None
                            b_lt1k_c = b_1k10k_c = b_10k100k_c = b_ge100k_c = 0
                            b_lt1k_n = b_1k10k_n = b_10k100k_n = b_ge100k_n = 0.0

                    next_first_partial = acc.first_partial_available_at_utc or now_iso
                    next_first_fin_utc = acc.first_finalized_available_at_utc
                    next_first_fin_snap = acc.first_finalized_snapshot_json
                    next_rev_hist_json = acc.revision_history_json or "[]"
                    next_rev_cnt = acc.finalized_revision_count
                    next_last_rev_utc = acc.last_revised_at_utc

                    snap_obj = {
                        "aggr_buy_ntl": buy_ntl,
                        "aggr_sell_ntl": sell_ntl,
                        "trade_count": t_cnt,
                        "buy_trade_count": b_cnt,
                        "sell_trade_count": s_cnt,
                        "net_aggr_flow_ntl": net_flow,
                        "trade_flow_imbalance": imb,
                        "flow_acceleration_ntl": accel_1m,
                        "flow_accel_vs_5m_mean_ntl": accel_5m,
                        "p50_trade_ntl": p50_ntl,
                        "p90_trade_ntl": p90_ntl,
                        "max_trade_ntl": max_ntl,
                        "whale_ntl_share": whale_share,
                        "source_coverage": coverage,
                        "connected_sec": round(conn_sec, 3),
                        "connection_uptime_ratio": round(uptime_ratio, 6),
                    }

                    prev_row = conn.execute(
                        """
                        SELECT trade_count, aggr_buy_ntl, aggr_sell_ntl,
                               first_partial_available_at_utc, first_finalized_available_at_utc,
                               first_finalized_snapshot_json, revision_history_json,
                               finalized_revision_count, last_revised_at_utc
                        FROM hyperliquid_ws_bars_1m
                        WHERE coin=? AND bar_open_epoch=?
                        """,
                        (acc.coin, acc.bar_open_epoch),
                    ).fetchone()

                    if prev_row is not None and prev_row["first_partial_available_at_utc"]:
                        next_first_partial = str(prev_row["first_partial_available_at_utc"])

                    was_already_finalized = prev_row is not None and prev_row["first_finalized_available_at_utc"] is not None
                    if was_already_finalized:
                        next_first_fin_utc = str(prev_row["first_finalized_available_at_utc"])
                        next_first_fin_snap = prev_row["first_finalized_snapshot_json"]
                        prev_rev_cnt = int(prev_row["finalized_revision_count"] or 0)
                        prev_hist_raw = str(prev_row["revision_history_json"] or "[]")
                        changed_after_finalize = (
                            prev_row["trade_count"] != t_cnt
                            or abs(float(prev_row["aggr_buy_ntl"] or 0.0) - float(buy_ntl or 0.0)) > 1e-9
                            or abs(float(prev_row["aggr_sell_ntl"] or 0.0) - float(sell_ntl or 0.0)) > 1e-9
                        )
                        if changed_after_finalize:
                            next_rev_cnt = prev_rev_cnt + 1
                            next_last_rev_utc = now_iso
                            try:
                                hist_list = json.loads(prev_hist_raw)
                                if not isinstance(hist_list, list):
                                    hist_list = []
                            except json.JSONDecodeError:
                                hist_list = []
                            hist_list.append(
                                {
                                    "revision_num": next_rev_cnt,
                                    "available_at_utc": now_iso,
                                    "snapshot": snap_obj,
                                }
                            )
                            next_rev_hist_json = json.dumps(hist_list, sort_keys=True, separators=(",", ":"))
                        else:
                            next_rev_cnt = prev_rev_cnt
                            next_last_rev_utc = prev_row["last_revised_at_utc"]
                            next_rev_hist_json = prev_hist_raw
                    elif is_finalized_window:
                        next_first_fin_utc = now_iso
                        next_first_fin_snap = json.dumps(snap_obj, sort_keys=True, separators=(",", ":"))

                    mean_lat = (acc.sum_ingest_latency_ms / acc.trade_count) if acc.trade_count > 0 else None
                    first_obs_iso = _iso_utc(acc.first_observed_epoch) if acc.first_observed_epoch is not None else None
                    last_obs_iso = _iso_utc(acc.last_observed_epoch) if acc.last_observed_epoch is not None else None

                    conn.execute(
                        """
                        INSERT INTO hyperliquid_ws_bars_1m (
                            coin, bar_open_epoch, bar_close_epoch, bar_open_utc, bar_close_utc,
                            source_stream, trade_dedup_method,
                            aggr_buy_ntl, aggr_sell_ntl, trade_count, buy_trade_count, sell_trade_count, unknown_side_count,
                            net_aggr_flow_ntl, trade_flow_imbalance, flow_acceleration_ntl, flow_accel_vs_5m_mean_ntl,
                            min_trade_ntl, p50_trade_ntl, p90_trade_ntl, max_trade_ntl, mean_trade_ntl, whale_ntl_share,
                            bucket_lt_1k_count, bucket_lt_1k_ntl,
                            bucket_1k_10k_count, bucket_1k_10k_ntl,
                            bucket_10k_100k_count, bucket_10k_100k_ntl,
                            bucket_ge_100k_count, bucket_ge_100k_ntl,
                            min_event_time_ms, max_event_time_ms,
                            first_observed_at_utc, last_observed_at_utc, mean_ingest_latency_ms, max_ingest_latency_ms,
                            first_partial_available_at_utc, first_finalized_available_at_utc, first_finalized_snapshot_json,
                            revision_history_json, finalized_revision_count, last_revised_at_utc, updated_at_utc,
                            source_coverage, completeness_proven,
                            connected_sec, connection_uptime_ratio, reconnect_gap_count,
                            duplicate_obs_count, late_trade_count, queue_overflow_drops
                        ) VALUES (
                            ?, ?, ?, ?, ?,
                            'WS_PUBLIC_TRADES_CONTINUOUS', 'COMPOSITE_TIME_COIN_TID_V2',
                            ?, ?, ?, ?, ?, ?,
                            ?, ?, ?, ?,
                            ?, ?, ?, ?, ?, ?,
                            ?, ?, ?, ?, ?, ?, ?, ?,
                            ?, ?,
                            ?, ?, ?, ?,
                            ?, ?, ?,
                            ?, ?, ?, ?,
                            ?, 0,
                            ?, ?, ?,
                            ?, ?, ?
                        )
                        ON CONFLICT(coin, bar_open_epoch) DO UPDATE SET
                            aggr_buy_ntl=excluded.aggr_buy_ntl,
                            aggr_sell_ntl=excluded.aggr_sell_ntl,
                            trade_count=excluded.trade_count,
                            buy_trade_count=excluded.buy_trade_count,
                            sell_trade_count=excluded.sell_trade_count,
                            unknown_side_count=excluded.unknown_side_count,
                            net_aggr_flow_ntl=excluded.net_aggr_flow_ntl,
                            trade_flow_imbalance=excluded.trade_flow_imbalance,
                            flow_acceleration_ntl=excluded.flow_acceleration_ntl,
                            flow_accel_vs_5m_mean_ntl=excluded.flow_accel_vs_5m_mean_ntl,
                            min_trade_ntl=excluded.min_trade_ntl,
                            p50_trade_ntl=excluded.p50_trade_ntl,
                            p90_trade_ntl=excluded.p90_trade_ntl,
                            max_trade_ntl=excluded.max_trade_ntl,
                            mean_trade_ntl=excluded.mean_trade_ntl,
                            whale_ntl_share=excluded.whale_ntl_share,
                            bucket_lt_1k_count=excluded.bucket_lt_1k_count,
                            bucket_lt_1k_ntl=excluded.bucket_lt_1k_ntl,
                            bucket_1k_10k_count=excluded.bucket_1k_10k_count,
                            bucket_1k_10k_ntl=excluded.bucket_1k_10k_ntl,
                            bucket_10k_100k_count=excluded.bucket_10k_100k_count,
                            bucket_10k_100k_ntl=excluded.bucket_10k_100k_ntl,
                            bucket_ge_100k_count=excluded.bucket_ge_100k_count,
                            bucket_ge_100k_ntl=excluded.bucket_ge_100k_ntl,
                            min_event_time_ms=excluded.min_event_time_ms,
                            max_event_time_ms=excluded.max_event_time_ms,
                            first_observed_at_utc=COALESCE(hyperliquid_ws_bars_1m.first_observed_at_utc, excluded.first_observed_at_utc),
                            last_observed_at_utc=COALESCE(excluded.last_observed_at_utc, hyperliquid_ws_bars_1m.last_observed_at_utc),
                            mean_ingest_latency_ms=excluded.mean_ingest_latency_ms,
                            max_ingest_latency_ms=excluded.max_ingest_latency_ms,
                            first_partial_available_at_utc=COALESCE(hyperliquid_ws_bars_1m.first_partial_available_at_utc, excluded.first_partial_available_at_utc),
                            first_finalized_available_at_utc=COALESCE(hyperliquid_ws_bars_1m.first_finalized_available_at_utc, excluded.first_finalized_available_at_utc),
                            first_finalized_snapshot_json=COALESCE(hyperliquid_ws_bars_1m.first_finalized_snapshot_json, excluded.first_finalized_snapshot_json),
                            revision_history_json=excluded.revision_history_json,
                            finalized_revision_count=excluded.finalized_revision_count,
                            last_revised_at_utc=excluded.last_revised_at_utc,
                            updated_at_utc=excluded.updated_at_utc,
                            source_coverage=excluded.source_coverage,
                            completeness_proven=0,
                            connected_sec=excluded.connected_sec,
                            connection_uptime_ratio=excluded.connection_uptime_ratio,
                            reconnect_gap_count=excluded.reconnect_gap_count,
                            duplicate_obs_count=excluded.duplicate_obs_count,
                            late_trade_count=excluded.late_trade_count,
                            queue_overflow_drops=excluded.queue_overflow_drops
                        """,
                        (
                            acc.coin,
                            acc.bar_open_epoch,
                            bar_close,
                            _iso_utc(acc.bar_open_epoch),
                            _iso_utc(bar_close),
                            buy_ntl,
                            sell_ntl,
                            t_cnt,
                            b_cnt,
                            s_cnt,
                            acc.unknown_side_count,
                            net_flow,
                            imb,
                            accel_1m,
                            accel_5m,
                            min_ntl,
                            p50_ntl,
                            p90_ntl,
                            max_ntl,
                            mean_ntl,
                            whale_share,
                            b_lt1k_c,
                            b_lt1k_n,
                            b_1k10k_c,
                            b_1k10k_n,
                            b_10k100k_c,
                            b_10k100k_n,
                            b_ge100k_c,
                            b_ge100k_n,
                            acc.min_event_time_ms,
                            acc.max_event_time_ms,
                            first_obs_iso,
                            last_obs_iso,
                            mean_lat,
                            acc.max_ingest_latency_ms,
                            next_first_partial,
                            next_first_fin_utc,
                            next_first_fin_snap,
                            next_rev_hist_json,
                            next_rev_cnt,
                            next_last_rev_utc,
                            now_iso,
                            coverage,
                            round(conn_sec, 3),
                            round(uptime_ratio, 6),
                            rec_gaps,
                            acc.duplicate_obs_count,
                            acc.late_trade_count,
                            acc.queue_overflow_drops,
                        ),
                    )
                    staged_bar_commits.append(
                        (
                            key,
                            next_first_partial,
                            next_first_fin_utc,
                            next_first_fin_snap,
                            next_rev_hist_json,
                            next_rev_cnt,
                            next_last_rev_utc,
                        )
                    )
                    bars_upserted += 1

                rss_val = current_rss_mb()
                db_sz_now = self.db_path.stat().st_size if self.db_path.exists() else db_size
                hb_status = status_override or ("OK" if self.conn_tracker.is_connected else "RECONNECTING")
                conn.execute(
                    """
                    INSERT INTO hyperliquid_ws_heartbeat (
                        id, pid, started_at_utc, last_heartbeat_at_utc, last_message_at_utc, last_pong_at_utc,
                        status, connected, reconnect_count, total_unique_trades, total_duplicate_obs,
                        total_late_trades, total_queue_overflow_drops, queue_high_water,
                        rss_mb, db_size_bytes, disk_free_bytes, consecutive_failures, last_error
                    ) VALUES (1, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(id) DO UPDATE SET
                        pid=excluded.pid,
                        last_heartbeat_at_utc=excluded.last_heartbeat_at_utc,
                        last_message_at_utc=COALESCE(excluded.last_message_at_utc, hyperliquid_ws_heartbeat.last_message_at_utc),
                        last_pong_at_utc=COALESCE(excluded.last_pong_at_utc, hyperliquid_ws_heartbeat.last_pong_at_utc),
                        status=excluded.status,
                        connected=excluded.connected,
                        reconnect_count=excluded.reconnect_count,
                        total_unique_trades=excluded.total_unique_trades,
                        total_duplicate_obs=excluded.total_duplicate_obs,
                        total_late_trades=excluded.total_late_trades,
                        total_queue_overflow_drops=excluded.total_queue_overflow_drops,
                        queue_high_water=MAX(hyperliquid_ws_heartbeat.queue_high_water, excluded.queue_high_water),
                        rss_mb=excluded.rss_mb,
                        db_size_bytes=excluded.db_size_bytes,
                        disk_free_bytes=excluded.disk_free_bytes,
                        consecutive_failures=excluded.consecutive_failures,
                        last_error=excluded.last_error
                    """,
                    (
                        os.getpid(),
                        _iso_utc(self.started_epoch),
                        now_iso,
                        _iso_utc(self.last_message_epoch) if self.last_message_epoch is not None else None,
                        _iso_utc(self.last_pong_epoch) if self.last_pong_epoch is not None else None,
                        hb_status,
                        1 if self.conn_tracker.is_connected else 0,
                        self.reconnect_count,
                        self.total_unique_trades,
                        self.total_duplicate_obs,
                        self.total_late_trades,
                        self.total_queue_overflow_drops,
                        self.queue_high_water,
                        rss_val,
                        db_sz_now,
                        disk_free,
                        self.consecutive_failures,
                        self.last_error,
                    ),
                )
                conn.commit()

                # Commit in-memory pending buffers & bar dirty/revision state STRICTLY AFTER `conn.commit()`
                # so any SQLite rollback preserves pending seen trades and dirty accumulators intact.
                if seen_flushed:
                    self._pending_seen_inserts.clear()
                for coin, pf in staged_prune_floors.items():
                    self._prune_floor_ms[coin] = pf
                for b_key, fp_u, ff_u, ff_snap, r_hist, r_cnt, lr_u in staged_bar_commits:
                    b_acc = self._bars.get(b_key)
                    if b_acc is not None:
                        b_acc.first_partial_available_at_utc = fp_u
                        b_acc.first_finalized_available_at_utc = ff_u
                        b_acc.first_finalized_snapshot_json = ff_snap
                        b_acc.revision_history_json = r_hist
                        b_acc.finalized_revision_count = r_cnt
                        b_acc.last_revised_at_utc = lr_u
                        b_acc.dirty = False

                # Evict old finalized accumulators from RAM so memory stays strictly O(1)
                evict_before = cur_open_bar - MAX_ACTIVE_BARS_PER_COIN * BAR_SEC
                for k_ev in [k for k, v in self._bars.items() if k[1] < evict_before and v.first_finalized_available_at_utc is not None and not v.dirty]:
                    self._bars.pop(k_ev, None)

                total_bars = int(conn.execute("SELECT COUNT(*) FROM hyperliquid_ws_bars_1m").fetchone()[0])
                fin_bars = int(conn.execute("SELECT COUNT(*) FROM hyperliquid_ws_bars_1m WHERE first_finalized_available_at_utc IS NOT NULL").fetchone()[0])
                ws_seen_cnt = int(conn.execute("SELECT COUNT(*) FROM hyperliquid_ws_seen_trades").fetchone()[0])
            except Exception:
                with contextlib.suppress(sqlite3.Error):
                    conn.rollback()
                raise
            finally:
                conn.close()

        summary = {
            "status": status_override or ("OK" if self.conn_tracker.is_connected else "RECONNECTING"),
            "captured_at_utc": now_iso,
            "pid": os.getpid(),
            "connected": self.conn_tracker.is_connected,
            "uptime_sec": round(max(0.0, moment - self.started_epoch), 3),
            "bars_upserted": bars_upserted,
            "seen_flushed": seen_flushed,
            "total_bars_1m": total_bars,
            "finalized_bars_1m": fin_bars,
            "ws_seen_trades_24h": ws_seen_cnt,
            "total_unique_trades": self.total_unique_trades,
            "total_duplicate_obs": self.total_duplicate_obs,
            "total_late_trades": self.total_late_trades,
            "total_queue_overflow_drops": self.total_queue_overflow_drops,
            "queue_high_water": self.queue_high_water,
            "reconnect_count": self.reconnect_count,
            "consecutive_failures": self.consecutive_failures,
            "rss_mb": rss_val,
            "active_inmem_bars": len(self._bars),
            "lru_seen_keys_total": sum(len(v) for v in self._lru_seen.values()),
            "db_size_bytes": db_sz_now,
            "disk_free_bytes": disk_free,
            "last_message_at_utc": _iso_utc(self.last_message_epoch) if self.last_message_epoch is not None else None,
            "last_pong_at_utc": _iso_utc(self.last_pong_epoch) if self.last_pong_epoch is not None else None,
            "last_error": self.last_error,
        }
        self._write_health_file(summary)
        return summary

    def _write_health_file(self, payload: dict[str, Any]) -> None:
        self.health_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.health_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, indent=2, sort_keys=True))
        tmp.replace(self.health_path)


async def run_ws_collector(
    *,
    derivatives_db_path: Path | str = DEFAULT_DERIVATIVES_DB,
    health_path: Path | str = DEFAULT_WS_HEALTH_PATH,
    ws_url: str = HYPERLIQUID_WS_URL,
    max_runtime_sec: float | None = None,
    connect_fn: Callable[..., AsyncIterator[Any]] | None = None,
) -> dict[str, Any]:
    """Run the isolated async Hyperliquid 4-coin WebSocket trade-flow collector."""
    import websockets

    agg = HyperliquidWsAggregator(
        derivatives_db_path=derivatives_db_path,
        health_path=health_path,
    )
    queue: asyncio.Queue[tuple[float, list[Any]]] = asyncio.Queue(maxsize=MAX_QUEUE_SIZE)
    stop_event = asyncio.Event()
    deadline = (time.monotonic() + float(max_runtime_sec)) if max_runtime_sec is not None else None

    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        with contextlib.suppress(NotImplementedError, RuntimeError):
            loop.add_signal_handler(sig, stop_event.set)

    async def _consumer_loop() -> None:
        last_flush_mono = time.monotonic()
        while not stop_event.is_set() or not queue.empty():
            timeout = max(0.05, min(1.0, FLUSH_INTERVAL_SEC - (time.monotonic() - last_flush_mono)))
            try:
                obs_ep, trades_batch = await asyncio.wait_for(queue.get(), timeout=timeout)
                await asyncio.to_thread(agg.ingest_raw_trades_message, trades_batch, obs_ep)
                queue.task_done()
                # Drain up to 64 queued frames per wakeup for burst efficiency
                drained = 0
                while drained < 64 and not queue.empty():
                    obs_ep2, trades_batch2 = queue.get_nowait()
                    await asyncio.to_thread(agg.ingest_raw_trades_message, trades_batch2, obs_ep2)
                    queue.task_done()
                    drained += 1
            except asyncio.TimeoutError:
                pass

            now_mono = time.monotonic()
            now_wall = time.time()
            # Flush promptly on 5s cadence OR right after 1m bar finalization boundary (`:02.1s`)
            sec_into_min = now_wall % 60.0
            near_finalize = FINALIZE_GRACE_SEC <= sec_into_min <= (FINALIZE_GRACE_SEC + 1.2)
            if (now_mono - last_flush_mono) >= FLUSH_INTERVAL_SEC or near_finalize:
                await asyncio.to_thread(agg.flush)
                last_flush_mono = now_mono

    consumer_task = asyncio.create_task(_consumer_loop())
    attempt = 0
    had_prior_session = False

    try:
        while not stop_event.is_set():
            if deadline is not None and time.monotonic() >= deadline:
                stop_event.set()
                break

            session_start_mono = time.monotonic()
            try:
                ws_ctx = (
                    connect_fn(ws_url)
                    if connect_fn is not None
                    else websockets.connect(
                        ws_url,
                        ping_interval=20.0,
                        ping_timeout=20.0,
                        close_timeout=5.0,
                        max_size=4 * 1024 * 1024,
                        max_queue=512,
                    )
                )
                async with ws_ctx as ws:
                    for coin in COINS:
                        await ws.send(
                            json.dumps(
                                {
                                    "method": "subscribe",
                                    "subscription": {"type": "trades", "coin": coin},
                                }
                            )
                        )
                    sub_acked = set()
                    last_ping_mono = time.monotonic()
                    last_frame_mono = time.monotonic()
                    agg.consecutive_failures = 0
                    agg.last_error = None
                    if had_prior_session:
                        agg.reconnect_count += 1
                    agg.conn_tracker.mark_subscribed(time.time(), is_reconnect=had_prior_session)
                    had_prior_session = True

                    while not stop_event.is_set():
                        if deadline is not None and time.monotonic() >= deadline:
                            stop_event.set()
                            break

                        now_m = time.monotonic()
                        if (now_m - last_ping_mono) >= PING_INTERVAL_SEC:
                            await ws.send(json.dumps({"method": "ping"}))
                            last_ping_mono = now_m
                        if (now_m - last_frame_mono) >= STALE_STREAM_TIMEOUT_SEC:
                            raise TimeoutError(f"Hyperliquid WS stream silent for >= {STALE_STREAM_TIMEOUT_SEC}s")

                        recv_wait = 1.0
                        if deadline is not None:
                            recv_wait = max(0.05, min(1.0, deadline - now_m))
                        try:
                            raw_frame = await asyncio.wait_for(ws.recv(), timeout=recv_wait)
                        except asyncio.TimeoutError:
                            continue

                        obs_wall = time.time()
                        last_frame_mono = time.monotonic()
                        agg.conn_tracker.mark_liveness(obs_wall)

                        try:
                            msg = json.loads(raw_frame)
                        except (TypeError, ValueError):
                            continue
                        if not isinstance(msg, dict):
                            continue
                        channel = str(msg.get("channel") or "")
                        if channel == "pong":
                            agg.last_pong_epoch = obs_wall
                            continue
                        if channel == "subscriptionResponse":
                            sub_info = (msg.get("data") or {}).get("subscription") if isinstance(msg.get("data"), dict) else None
                            if isinstance(sub_info, dict) and sub_info.get("coin") in COINS:
                                sub_acked.add(str(sub_info["coin"]))
                            continue
                        if channel == "trades":
                            data = msg.get("data")
                            if isinstance(data, list) and data:
                                try:
                                    queue.put_nowait((obs_wall, data))
                                    qsz = queue.qsize()
                                    agg.queue_high_water = max(agg.queue_high_water, qsz)
                                except asyncio.QueueFull:
                                    agg.note_queue_overflow(obs_wall, count=len(data))
            except asyncio.CancelledError:
                stop_event.set()
                raise
            except Exception as exc:
                agg.conn_tracker.mark_disconnected(time.time())
                agg.consecutive_failures += 1
                agg.last_error = f"{type(exc).__name__}: {exc}"[:400]
                logger.warning("HYPERLIQUID_WS_DISCONNECTED err=%s", agg.last_error)
                await asyncio.to_thread(agg.flush, status_override="RECONNECTING")
                if stop_event.is_set() or (deadline is not None and time.monotonic() >= deadline):
                    break
                if (time.monotonic() - session_start_mono) >= 30.0:
                    attempt = 0
                delay = compute_reconnect_backoff_sec(attempt)
                attempt += 1
                if deadline is not None:
                    delay = min(delay, max(0.0, deadline - time.monotonic()))
                with contextlib.suppress(asyncio.TimeoutError):
                    await asyncio.wait_for(stop_event.wait(), timeout=delay)
            else:
                agg.conn_tracker.mark_disconnected(time.time())
    finally:
        stop_event.set()
        agg.conn_tracker.mark_disconnected(time.time())
        with contextlib.suppress(Exception):
            await consumer_task
        final_summary = await asyncio.to_thread(
            agg.flush,
            status_override="STOPPED_CLEANLY" if agg.last_error is None else "STOPPED_AFTER_ERROR",
        )
    return final_summary


def _select_causal_bar_version(
    r_dict: dict[str, Any],
    *,
    dec_ep: float,
) -> tuple[dict[str, Any], str, int, bool] | None:
    """Select the exact finalized or revised snapshot available at `dec_ep`.

    Returns `(merged_view_dict, version_kind, revision_num, guarded_post_decision_revision)` or None
    if a post-decision revision occurred on a legacy row without any stored pre-revision snapshot.
    Distinguishes:
      - `FIRST_FINALIZED` (`revision_num = 0`)
      - `INTERMEDIATE_REVISION` (`1 <= revision_num < finalized_revision_count`)
      - `LATEST_REVISION` (`revision_num == finalized_revision_count >= 1`)
    """
    rev_count = int(r_dict.get("finalized_revision_count") or 0)
    last_rev = r_dict.get("last_revised_at_utc")
    rev_ep = _parse_iso_epoch(last_rev)
    snap0_raw = r_dict.get("first_finalized_snapshot_json")

    if rev_count <= 0 and (rev_ep is None or rev_ep <= dec_ep + 1e-9):
        return r_dict, "FIRST_FINALIZED", 0, False

    raw_hist = r_dict.get("revision_history_json")
    hist_list: list[Any] = []
    if raw_hist:
        try:
            parsed = json.loads(str(raw_hist))
            if isinstance(parsed, list):
                hist_list = parsed
        except json.JSONDecodeError:
            hist_list = []

    if hist_list:
        best_rev = 0
        best_snap: dict[str, Any] | None = None
        future_rev_seen = False
        for item in hist_list:
            if not isinstance(item, dict):
                continue
            av_ep = _parse_iso_epoch(item.get("available_at_utc"))
            rnum = int(item.get("revision_num") or 0)
            snap = item.get("snapshot")
            if av_ep is None or not isinstance(snap, dict):
                continue
            if av_ep <= dec_ep + 1e-9:
                if rnum >= best_rev:
                    best_rev = rnum
                    best_snap = snap
            else:
                future_rev_seen = True

        if best_rev == 0 or best_snap is None:
            if not snap0_raw:
                return None
            return {**r_dict, **json.loads(str(snap0_raw))}, "FIRST_FINALIZED", 0, True

        effective_total = max(rev_count, max((int(it.get("revision_num") or 0) for it in hist_list if isinstance(it, dict)), default=rev_count))
        if best_rev >= effective_total and not future_rev_seen:
            return {**r_dict, **best_snap}, "LATEST_REVISION", best_rev, False
        return {**r_dict, **best_snap}, "INTERMEDIATE_REVISION", best_rev, True

    # Legacy fallback when `revision_history_json` is empty
    if rev_ep is not None and rev_ep > dec_ep + 1e-9:
        if not snap0_raw:
            return None
        return {**r_dict, **json.loads(str(snap0_raw))}, "FIRST_FINALIZED", 0, True
    return r_dict, ("LATEST_REVISION" if rev_count > 0 else "FIRST_FINALIZED"), rev_count, False


def combine_deduplicated_trade_flow(
    *,
    derivatives_db_path: Path | str = DEFAULT_DERIVATIVES_DB,
    coin: str,
    start_ms: int,
    end_ms: int,
    as_of_epoch: float | None = None,
    require_aligned_intervals: bool = False,
) -> dict[str, Any]:
    """Compare and combine continuous WS trades + sampled 5m REST trades WITHOUT double-counting.

    Uses identical half-open event-time windows `[start_ms, end_ms)` across both tables,
    enforces causal observation availability (`<= as_of_epoch`) when provided, verifies
    WS and REST observation-interval alignment (`intervals_aligned`, `union_coverage_status`),
    and deduplicates by composite identity `(coin, time_ms, tid, trade_sig)`.
    """
    s_ms = int(start_ms)
    e_ms = int(end_ms)
    if e_ms <= s_ms:
        raise ValueError(f"end_ms ({e_ms}) must be strictly greater than start_ms ({s_ms})")

    p = assert_research_path(Path(derivatives_db_path))
    coin_up = coin.upper()
    if not p.exists():
        return {"available": False, "coin": coin_up}

    cutoff_ep = float(as_of_epoch) if as_of_epoch is not None else None
    cutoff_ms = round(cutoff_ep * 1000.0) if cutoff_ep is not None else None

    conn = sqlite3.connect(f"file:{p}?mode=ro", uri=True, timeout=5.0)
    conn.row_factory = sqlite3.Row
    try:
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        ws_map: dict[tuple[str, int, int, str], tuple[float, str]] = {}
        rest_map: dict[tuple[str, int, int, str], tuple[float | None, str | None]] = {}

        ws_prune_floor_ms = 0
        if "hyperliquid_ws_state" in tables:
            st = conn.execute("SELECT prune_floor_time_ms FROM hyperliquid_ws_state WHERE coin=?", (coin_up,)).fetchone()
            if st is not None and st[0] is not None:
                ws_prune_floor_ms = int(st[0])
        ws_within_retention = s_ms >= ws_prune_floor_ms

        start_bar = (s_ms // 1000 // BAR_SEC) * BAR_SEC
        end_bar_excl = ((e_ms - 1) // 1000 // BAR_SEC + 1) * BAR_SEC
        expected_bars = max(1, (end_bar_excl - start_bar) // BAR_SEC)
        ws_observed_bars = 0
        if "hyperliquid_ws_bars_1m" in tables:
            for br in conn.execute(
                """
                SELECT first_partial_available_at_utc, connected_sec, source_coverage
                FROM hyperliquid_ws_bars_1m
                WHERE coin=? AND bar_open_epoch >= ? AND bar_open_epoch < ?
                """,
                (coin_up, start_bar, end_bar_excl),
            ):
                fp_ep = _parse_iso_epoch(br["first_partial_available_at_utc"])
                if str(br["source_coverage"] or "") != "DISCONNECTED_MISSING" and float(br["connected_sec"] or 0.0) > 0.0 and (cutoff_ep is None or (fp_ep is not None and fp_ep <= cutoff_ep + 1e-9)):
                    ws_observed_bars += 1

        if "hyperliquid_ws_seen_trades" in tables:
            ws_cols = {r[1] for r in conn.execute("PRAGMA table_info(hyperliquid_ws_seen_trades)")}
            sel_obs = "observed_at_ms" if "observed_at_ms" in ws_cols else "NULL AS observed_at_ms"
            sel_fs = "first_seen_at_utc" if "first_seen_at_utc" in ws_cols else "NULL AS first_seen_at_utc"
            for r in conn.execute(
                f"""
                SELECT coin, time_ms, tid, trade_sig, notional_usd, side_code, {sel_obs}, {sel_fs}
                FROM hyperliquid_ws_seen_trades
                WHERE coin=? AND time_ms >= ? AND time_ms < ?
                """,
                (coin_up, s_ms, e_ms),
            ):
                if cutoff_ms is not None:
                    obs_ms = r[6]
                    fs_ep = _parse_iso_epoch(r[7])
                    if (obs_ms is not None and int(obs_ms) > cutoff_ms) or (fs_ep is not None and fs_ep > cutoff_ep + 1e-9):  # type: ignore[operator]
                        continue
                ws_map[(str(r[0]), int(r[1]), int(r[2]), str(r[3]))] = (float(r[4]), str(r[5]))

        if "hyperliquid_seen_trades" in tables:
            seen_cols = {r[1] for r in conn.execute("PRAGMA table_info(hyperliquid_seen_trades)")}
            sel_ntl = "notional_usd" if "notional_usd" in seen_cols else "NULL AS notional_usd"
            sel_side = "side_code" if "side_code" in seen_cols else "NULL AS side_code"
            sel_fs_r = "first_seen_at_utc" if "first_seen_at_utc" in seen_cols else "NULL AS first_seen_at_utc"
            for r in conn.execute(
                f"""
                SELECT coin, time_ms, tid, trade_sig, {sel_ntl}, {sel_side}, {sel_fs_r}
                FROM hyperliquid_seen_trades
                WHERE coin=? AND time_ms >= ? AND time_ms < ?
                """,
                (coin_up, s_ms, e_ms),
            ):
                if cutoff_ep is not None:
                    fs_ep = _parse_iso_epoch(r[6])
                    if fs_ep is None or fs_ep > cutoff_ep + 1e-9:
                        continue
                rest_map[(str(r[0]), int(r[1]), int(r[2]), str(r[3]))] = (
                    float(r[4]) if r[4] is not None else None,
                    str(r[5]) if r[5] is not None else None,
                )
    finally:
        conn.close()

    intervals_aligned = bool(ws_within_retention and (ws_observed_bars == expected_bars or (ws_observed_bars == 0 and bool(ws_map) and bool(rest_map))))
    if not ws_within_retention:
        union_status = "MISMATCHED_WS_PRUNED_BEFORE_WINDOW_START"
    elif ws_observed_bars == 0 and not ws_map and not rest_map:
        union_status = "UNOBSERVED_INTERVAL"
    elif ws_observed_bars < expected_bars and not (ws_observed_bars == 0 and bool(ws_map)):
        union_status = "PARTIAL_OR_MISMATCHED_WS_OBSERVATION_INTERVAL"
    else:
        union_status = "ALIGNED_EVENT_WINDOW_DEDUPLICATED"

    if (require_aligned_intervals and not intervals_aligned) or union_status == "UNOBSERVED_INTERVAL":
        return {
            "available": False,
            "coin": coin_up,
            "start_ms": s_ms,
            "end_ms": e_ms,
            "as_of_utc": _iso_utc(cutoff_ep) if cutoff_ep is not None else None,
            "intervals_aligned": False,
            "union_coverage_status": union_status,
            "ws_stream": "WS_PUBLIC_TRADES_CONTINUOUS",
            "rest_stream": "REST_RECENT_TRADES_SAMPLE",
            "ws_trade_count": None,
            "rest_trade_count": None,
            "overlap_trade_count": None,
            "ws_only_trade_count": None,
            "rest_only_trade_count": None,
            "combined_unique_trade_count": None,
            "naive_sum_would_double_count": None,
            "unpriced_legacy_rest_only_count": None,
            "combined_aggr_buy_ntl": None,
            "combined_aggr_sell_ntl": None,
            "combined_net_aggr_flow_ntl": None,
            "combined_trade_flow_imbalance": None,
        }

    ws_keys = set(ws_map.keys())
    rest_keys = set(rest_map.keys())
    overlap_keys = ws_keys & rest_keys
    ws_only_keys = ws_keys - rest_keys
    rest_only_keys = rest_keys - ws_keys
    union_keys = ws_keys | rest_keys

    buy_ntl = 0.0
    sell_ntl = 0.0
    unpriced_rest_legacy = 0
    for k in union_keys:
        if k in ws_map:
            ntl, side = ws_map[k]
        else:
            ntl_opt, side_opt = rest_map[k]
            if ntl_opt is None or side_opt is None:
                unpriced_rest_legacy += 1
                continue
            ntl, side = ntl_opt, side_opt
        if side == "B":
            buy_ntl += ntl
        elif side == "A":
            sell_ntl += ntl

    tot = buy_ntl + sell_ntl
    return {
        "available": True,
        "coin": coin_up,
        "start_ms": s_ms,
        "end_ms": e_ms,
        "as_of_utc": _iso_utc(cutoff_ep) if cutoff_ep is not None else None,
        "intervals_aligned": intervals_aligned,
        "union_coverage_status": union_status,
        "ws_stream": "WS_PUBLIC_TRADES_CONTINUOUS",
        "rest_stream": "REST_RECENT_TRADES_SAMPLE",
        "ws_trade_count": len(ws_keys),
        "rest_trade_count": len(rest_keys),
        "overlap_trade_count": len(overlap_keys),
        "ws_only_trade_count": len(ws_only_keys),
        "rest_only_trade_count": len(rest_only_keys),
        "combined_unique_trade_count": len(union_keys),
        "naive_sum_would_double_count": len(overlap_keys),
        "unpriced_legacy_rest_only_count": unpriced_rest_legacy,
        "combined_aggr_buy_ntl": round(buy_ntl, 6),
        "combined_aggr_sell_ntl": round(sell_ntl, 6),
        "combined_net_aggr_flow_ntl": round(buy_ntl - sell_ntl, 6),
        "combined_trade_flow_imbalance": round((buy_ntl - sell_ntl) / tot, 6) if tot > 0.0 else None,
    }


def causal_ws_flow_asof(
    decision_ts: float,
    *,
    derivatives_db_path: Path | str = DEFAULT_DERIVATIVES_DB,
    coin: str,
    max_stale_sec: float = 180.0,
) -> dict[str, Any]:
    """Return strictly causal finalized 1m continuous WS flow (`first_finalized_available_at_utc <= decision_ts`).

    Causality guarantees:
    - Opens `derivatives_intel.db` strictly read-only (`mode=ro`).
    - Requires `bar_close_epoch <= decision_ts` AND `first_finalized_available_at_utc <= decision_ts`.
    - Across zero, one, or multiple post-finalization revisions (`revision_history_json`), returns
      strictly the version (`FIRST_FINALIZED`, `INTERMEDIATE_REVISION`, or `LATEST_REVISION`)
      whose `available_at_utc <= decision_ts` so future late trades never leak into pre-decision features.
    - Never substitutes `0.0` for `DISCONNECTED_MISSING` bars.
    """
    p = Path(derivatives_db_path).expanduser().resolve()
    if not p.exists():
        return {"available": False, "availability": "ABSENT", "source_stream": "WS_PUBLIC_TRADES_CONTINUOUS"}
    dec_ep = float(decision_ts)
    dec_iso = _iso_utc(dec_ep)
    coin_up = coin.upper()

    try:
        conn = sqlite3.connect(f"file:{p}?mode=ro", uri=True, timeout=5.0)
        conn.row_factory = sqlite3.Row
    except sqlite3.Error:
        return {"available": False, "availability": "ABSENT", "source_stream": "WS_PUBLIC_TRADES_CONTINUOUS"}

    try:
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if "hyperliquid_ws_bars_1m" not in tables:
            return {"available": False, "availability": "ABSENT", "source_stream": "WS_PUBLIC_TRADES_CONTINUOUS"}
        ws_cols = {r[1] for r in conn.execute("PRAGMA table_info(hyperliquid_ws_bars_1m)")}
        sel_rev_hist = "revision_history_json" if "revision_history_json" in ws_cols else "'[]' AS revision_history_json"
        row = conn.execute(
            """
            SELECT * FROM hyperliquid_ws_bars_1m
            WHERE coin=? AND bar_close_epoch <= ?
              AND first_finalized_available_at_utc IS NOT NULL
              AND first_finalized_available_at_utc <= ?
              AND trade_count IS NOT NULL
            ORDER BY bar_open_epoch DESC
            LIMIT 1
            """,
            (coin_up, int(dec_ep), dec_iso),
        ).fetchone()
        if row is None:
            row = conn.execute(
                """
                SELECT * FROM hyperliquid_ws_bars_1m
                WHERE coin=? AND bar_close_epoch <= ?
                ORDER BY bar_open_epoch DESC
                LIMIT 1
                """,
                (coin_up, int(dec_ep)),
            ).fetchone()
        window_rows = conn.execute(
            f"""
            SELECT bar_open_epoch, bar_close_epoch, aggr_buy_ntl, aggr_sell_ntl, trade_count,
                   first_finalized_available_at_utc, first_finalized_snapshot_json,
                   {sel_rev_hist}, finalized_revision_count, last_revised_at_utc, source_coverage
            FROM hyperliquid_ws_bars_1m
            WHERE coin=? AND bar_close_epoch <= ? AND bar_open_epoch >= ?
            ORDER BY bar_open_epoch ASC
            """,
            (coin_up, int(dec_ep), int(dec_ep) - 5 * BAR_SEC),
        ).fetchall()
    except sqlite3.Error:
        return {"available": False, "availability": "ABSENT", "source_stream": "WS_PUBLIC_TRADES_CONTINUOUS"}
    finally:
        conn.close()

    if row is None:
        return {"available": False, "availability": "ABSENT", "source_stream": "WS_PUBLIC_TRADES_CONTINUOUS"}

    r_dict = dict(row)
    bar_close = int(r_dict["bar_close_epoch"])
    if (dec_ep - float(bar_close)) > float(max_stale_sec):
        return {
            "available": False,
            "availability": "WS_BAR_STALE_AT_DECISION",
            "source_stream": "WS_PUBLIC_TRADES_CONTINUOUS",
            "bar_close_utc": r_dict["bar_close_utc"],
            "age_sec": round(dec_ep - float(bar_close), 3),
        }

    first_part = r_dict.get("first_partial_available_at_utc")
    first_fin = r_dict.get("first_finalized_available_at_utc")
    last_rev = r_dict.get("last_revised_at_utc")
    avail_cls = feature_availability(
        first_part,
        observed=True,
        first_finalized_at=first_fin,
        decision_time_utc=dec_iso,
        last_revised_at=last_rev,
    )

    fin_ep = _parse_iso_epoch(first_fin)
    if fin_ep is None or fin_ep > dec_ep:
        return {
            "available": False,
            "availability": avail_cls,
            "source_stream": "WS_PUBLIC_TRADES_CONTINUOUS",
            "bar_open_utc": r_dict["bar_open_utc"],
            "bar_close_utc": r_dict["bar_close_utc"],
            "first_partial_available_at_utc": first_part,
            "first_finalized_available_at_utc": first_fin,
            "source_coverage": r_dict.get("source_coverage"),
            "completeness_proven": False,
        }

    selected = _select_causal_bar_version(r_dict, dec_ep=dec_ep)
    if selected is None:
        return {
            "available": False,
            "availability": "FINALIZED_REVISED_AFTER_DECISION_NO_SNAPSHOT",
            "source_stream": "WS_PUBLIC_TRADES_CONTINUOUS",
        }
    view, selected_version_kind, selected_rev_num, used_pre_revision_snapshot = selected

    coverage = str(view.get("source_coverage") or "")
    if coverage == "DISCONNECTED_MISSING" or view.get("trade_count") is None:
        return {
            "available": False,
            "availability": "DISCONNECTED_MISSING_AT_DECISION",
            "source_stream": "WS_PUBLIC_TRADES_CONTINUOUS",
            "source_coverage": coverage,
            "completeness_proven": False,
            "bar_open_utc": r_dict["bar_open_utc"],
            "bar_close_utc": r_dict["bar_close_utc"],
        }

    # Aggregate strictly finalized causal 5m rolling WS flow across exact as-of versions
    win_buy = 0.0
    win_sell = 0.0
    win_trades = 0
    win_bars_used = 0
    for wr in window_rows:
        wr_d = dict(wr)
        w_fin_ep = _parse_iso_epoch(wr_d.get("first_finalized_available_at_utc"))
        if w_fin_ep is None or w_fin_ep > dec_ep:
            continue
        w_sel = _select_causal_bar_version(wr_d, dec_ep=dec_ep)
        if w_sel is None:
            continue
        w_view, _w_kind, _w_rnum, _w_guarded = w_sel
        wb, ws, wt, wcov = (
            w_view.get("aggr_buy_ntl"),
            w_view.get("aggr_sell_ntl"),
            w_view.get("trade_count"),
            w_view.get("source_coverage"),
        )
        if wb is None or ws is None or wt is None or wcov == "DISCONNECTED_MISSING":
            continue
        win_buy += float(wb)
        win_sell += float(ws)
        win_trades += int(wt)
        win_bars_used += 1

    win_tot = win_buy + win_sell
    return {
        "available": True,
        "availability": "VERIFIED_FINALIZED_PRE_REVISION_SNAPSHOT" if used_pre_revision_snapshot else "VERIFIED_FINALIZED_BEFORE_DECISION",
        "post_decision_revision_guarded": used_pre_revision_snapshot,
        "selected_version_kind": selected_version_kind,
        "selected_revision_num": selected_rev_num,
        "finalized_revision_count": int(r_dict.get("finalized_revision_count") or 0),
        "source_stream": "WS_PUBLIC_TRADES_CONTINUOUS",
        "source_coverage": coverage,
        "completeness_proven": False,
        "bar_open_utc": r_dict["bar_open_utc"],
        "bar_close_utc": r_dict["bar_close_utc"],
        "first_partial_available_at_utc": first_part,
        "first_finalized_available_at_utc": first_fin,
        "finalized_lead_before_decision_sec": round(dec_ep - fin_ep, 3),
        "aggr_buy_ntl_1m": view.get("aggr_buy_ntl"),
        "aggr_sell_ntl_1m": view.get("aggr_sell_ntl"),
        "trade_count_1m": view.get("trade_count"),
        "net_aggr_flow_ntl_1m": view.get("net_aggr_flow_ntl"),
        "trade_flow_imbalance_1m": view.get("trade_flow_imbalance"),
        "flow_acceleration_ntl_1m": view.get("flow_acceleration_ntl"),
        "p50_trade_ntl_1m": view.get("p50_trade_ntl"),
        "p90_trade_ntl_1m": view.get("p90_trade_ntl"),
        "max_trade_ntl_1m": view.get("max_trade_ntl"),
        "whale_ntl_share_1m": view.get("whale_ntl_share"),
        "connection_uptime_ratio_1m": view.get("connection_uptime_ratio"),
        "window_5m_bars_used": win_bars_used,
        "window_5m_trade_count": win_trades if win_bars_used > 0 else None,
        "window_5m_net_aggr_flow_ntl": round(win_buy - win_sell, 6) if win_bars_used > 0 else None,
        "window_5m_trade_flow_imbalance": round((win_buy - win_sell) / win_tot, 6) if win_tot > 0.0 else None,
    }


def plan_retention_archive(
    *,
    derivatives_db_path: Path | str = DEFAULT_DERIVATIVES_DB,
    archive_dir: Path | str = DEFAULT_WS_ARCHIVE_DIR,
    now_epoch: float | None = None,
) -> dict[str, Any]:
    """Compute empirical storage usage (separating 24h dedup vs permanent bars + indexes/WAL/archive) and 0-deletion plan."""
    p = assert_research_path(Path(derivatives_db_path))
    arch_p = assert_research_path(Path(archive_dir))
    moment = float(now_epoch if now_epoch is not None else time.time())
    hot_cutoff_epoch = int(moment - RETENTION_POLICY_SPEC["ws_bars_1m_hot_window_days"] * 86_400)
    db_bytes = p.stat().st_size if p.exists() else 0
    wal_path = Path(f"{p}-wal")
    shm_path = Path(f"{p}-shm")
    wal_bytes = wal_path.stat().st_size if wal_path.exists() else 0
    shm_bytes = shm_path.stat().st_size if shm_path.exists() else 0
    archive_bytes = sum(f.stat().st_size for f in arch_p.rglob("*") if f.is_file()) if arch_p.exists() else 0
    tmp_bytes = sum(f.stat().st_size for f in p.parent.glob("*.tmp") if f.is_file()) if p.parent.exists() else 0
    disk_free = shutil.disk_usage(p.parent if p.parent.exists() else Path("/")).free

    ws_bars = rest_snaps = ws_seen = rest_seen = fund_rows = eligible_archive_ws_bars = 0
    rev_history_bytes = revised_bar_count = freelist_bytes = 0
    dbstat_by_name: dict[str, int] = {}
    if p.exists():
        conn = sqlite3.connect(f"file:{p}?mode=ro", uri=True, timeout=5.0)
        try:
            tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            with contextlib.suppress(sqlite3.Error):
                ps = int(conn.execute("PRAGMA page_size").fetchone()[0] or 4096)
                fc = int(conn.execute("PRAGMA freelist_count").fetchone()[0] or 0)
                freelist_bytes = ps * fc
            if "hyperliquid_ws_bars_1m" in tables:
                ws_bars = int(conn.execute("SELECT COUNT(*) FROM hyperliquid_ws_bars_1m").fetchone()[0])
                eligible_archive_ws_bars = int(
                    conn.execute(
                        "SELECT COUNT(*) FROM hyperliquid_ws_bars_1m WHERE bar_close_epoch < ? AND first_finalized_available_at_utc IS NOT NULL",
                        (hot_cutoff_epoch,),
                    ).fetchone()[0]
                )
                ws_cols = {r[1] for r in conn.execute("PRAGMA table_info(hyperliquid_ws_bars_1m)")}
                if "revision_history_json" in ws_cols:
                    rev_row = conn.execute(
                        """
                        SELECT COALESCE(SUM(LENGTH(revision_history_json)), 0),
                               COALESCE(SUM(CASE WHEN COALESCE(finalized_revision_count, 0) > 0 THEN 1 ELSE 0 END), 0)
                        FROM hyperliquid_ws_bars_1m
                        """
                    ).fetchone()
                    rev_history_bytes = int(rev_row[0] or 0)
                    revised_bar_count = int(rev_row[1] or 0)
            if "hyperliquid_snapshots" in tables:
                rest_snaps = int(conn.execute("SELECT COUNT(*) FROM hyperliquid_snapshots").fetchone()[0])
            if "hyperliquid_ws_seen_trades" in tables:
                ws_seen = int(conn.execute("SELECT COUNT(*) FROM hyperliquid_ws_seen_trades").fetchone()[0])
            if "hyperliquid_seen_trades" in tables:
                rest_seen = int(conn.execute("SELECT COUNT(*) FROM hyperliquid_seen_trades").fetchone()[0])
            if "hyperliquid_funding_history" in tables:
                fund_rows = int(conn.execute("SELECT COUNT(*) FROM hyperliquid_funding_history").fetchone()[0])
            with contextlib.suppress(sqlite3.Error):
                for name, total_b in conn.execute("SELECT name, SUM(pgsize) FROM dbstat GROUP BY name").fetchall():
                    dbstat_by_name[str(name)] = int(total_b or 0)
        finally:
            conn.close()

    ws_dedup_table_b = dbstat_by_name.get("hyperliquid_ws_seen_trades", 0)
    ws_dedup_idx_b = dbstat_by_name.get("sqlite_autoindex_hyperliquid_ws_seen_trades_1", 0) + dbstat_by_name.get("ix_hl_ws_seen_coin_time", 0)
    ws_dedup_total_b = ws_dedup_table_b + ws_dedup_idx_b

    rest_dedup_table_b = dbstat_by_name.get("hyperliquid_seen_trades", 0)
    rest_dedup_idx_b = dbstat_by_name.get("sqlite_autoindex_hyperliquid_seen_trades_1", 0) + dbstat_by_name.get("ix_hl_seen_trades_coin_time", 0)
    rest_dedup_total_b = rest_dedup_table_b + rest_dedup_idx_b

    ws_bars_table_b = dbstat_by_name.get("hyperliquid_ws_bars_1m", 0)
    ws_bars_idx_b = dbstat_by_name.get("sqlite_autoindex_hyperliquid_ws_bars_1m_1", 0) + dbstat_by_name.get("ix_hl_ws_bars_coin_close", 0) + dbstat_by_name.get("ix_hl_ws_bars_fin", 0)
    ws_bars_total_b = ws_bars_table_b + ws_bars_idx_b

    rest_snaps_total_b = (
        dbstat_by_name.get("hyperliquid_snapshots", 0)
        + dbstat_by_name.get("sqlite_autoindex_hyperliquid_snapshots_1", 0)
        + dbstat_by_name.get("ix_hl_snapshots_coin_avail", 0)
        + dbstat_by_name.get("ix_hl_snapshots_coin_bucket", 0)
    )
    total_index_b = sum(v for k, v in dbstat_by_name.items() if k.startswith(("ix_", "sqlite_autoindex_")))
    total_table_b = sum(v for k, v in dbstat_by_name.items() if not k.startswith(("ix_", "sqlite_autoindex_")))

    emp_ws_bar_b_per_row = (ws_bars_total_b / ws_bars) if (ws_bars >= 100 and ws_bars_total_b > 0) else 1371.0
    emp_rest_snap_b_per_row = (rest_snaps_total_b / rest_snaps) if (rest_snaps >= 100 and rest_snaps_total_b > 0) else 945.0
    ws_bars_daily_mb = round((5760 * emp_ws_bar_b_per_row) / (1024 * 1024), 4)
    rest_snaps_daily_mb = round((1152 * emp_rest_snap_b_per_row) / (1024 * 1024), 4)
    # Revision history overhead: empirical bytes per bar if observed, plus conservative 1% revised-bar allowance (~420B each = ~0.023 MB/day)
    emp_rev_b_per_bar = (rev_history_bytes / ws_bars) if ws_bars > 0 else 2.0
    rev_daily_mb = round(max(5760 * emp_rev_b_per_bar, 58 * 420.0) / (1024 * 1024), 4)

    raw_daily_mb = round(ws_bars_daily_mb + rest_snaps_daily_mb + rev_daily_mb, 3)
    unbounded_annual_mb = round(raw_daily_mb * 365.0, 2)
    steady_24h_dedup_plateau_mb = round(max(72.8, (ws_dedup_total_b + rest_dedup_total_b) / (1024 * 1024)), 2)
    hot_90d_cap_mb = round(raw_daily_mb * 90.0 + steady_24h_dedup_plateau_mb, 2)
    compressed_cold_annual_mb = round((ws_bars_daily_mb / 4.843 + rest_snaps_daily_mb / 4.160) * 365.0, 2)
    reconciled_ws_hot_days = 24
    reconciled_rest_hot_days = 30
    reconciled_hot_steady_mb = round(
        steady_24h_dedup_plateau_mb + ws_bars_daily_mb * reconciled_ws_hot_days + rest_snaps_daily_mb * reconciled_rest_hot_days + rev_daily_mb * reconciled_ws_hot_days + 4.8,
        2,
    )
    hard_guard_mb = float(RETENTION_POLICY_SPEC["hot_db_hard_cap_mb"])
    soft_budget_mb = float(RETENTION_POLICY_SPEC["hot_db_soft_budget_mb"])
    current_mb = db_bytes / (1024 * 1024)
    eff_baseline_mb = max(current_mb, steady_24h_dedup_plateau_mb + (ws_bars_total_b + rest_snaps_total_b) / (1024 * 1024))
    days_to_1gb_guard = round(max(0.0, hard_guard_mb - eff_baseline_mb) / max(raw_daily_mb, 1e-6), 2)
    days_to_300mb_soft = round(max(0.0, soft_budget_mb - eff_baseline_mb) / max(raw_daily_mb, 1e-6), 2)

    return {
        "policy": RETENTION_POLICY_SPEC,
        "current_db_size_bytes": db_bytes,
        "current_db_size_mb": round(current_mb, 3),
        "wal_size_bytes": wal_bytes,
        "shm_size_bytes": shm_bytes,
        "freelist_bytes": freelist_bytes,
        "archive_size_bytes": archive_bytes,
        "temp_files_bytes": tmp_bytes,
        "total_on_disk_bytes": db_bytes + wal_bytes + shm_bytes + archive_bytes + tmp_bytes,
        "disk_free_bytes": disk_free,
        "disk_free_gib": round(disk_free / (1024**3), 3),
        "storage_breakdown_bytes": {
            "rolling_24h_ws_dedup_table_bytes": ws_dedup_table_b,
            "rolling_24h_ws_dedup_indexes_bytes": ws_dedup_idx_b,
            "rolling_24h_ws_dedup_total_bytes": ws_dedup_total_b,
            "rolling_24h_rest_dedup_total_bytes": rest_dedup_total_b,
            "permanent_ws_bars_1m_table_bytes": ws_bars_table_b,
            "permanent_ws_bars_1m_indexes_bytes": ws_bars_idx_b,
            "permanent_ws_bars_1m_total_bytes": ws_bars_total_b,
            "permanent_ws_revision_history_payload_bytes": rev_history_bytes,
            "permanent_rest_snapshots_total_bytes": rest_snaps_total_b,
            "total_sqlite_table_bytes": total_table_b,
            "total_sqlite_index_bytes": total_index_b,
        },
        "row_counts": {
            "hyperliquid_ws_bars_1m": ws_bars,
            "hyperliquid_ws_revised_bars": revised_bar_count,
            "hyperliquid_snapshots": rest_snaps,
            "hyperliquid_ws_seen_trades_24h": ws_seen,
            "hyperliquid_seen_trades_24h": rest_seen,
            "hyperliquid_funding_history": fund_rows,
        },
        "projections": {
            "empirical_ws_bar_bytes_per_row": round(emp_ws_bar_b_per_row, 2),
            "ws_bars_1m_daily_growth_mb": ws_bars_daily_mb,
            "rest_snapshots_5m_daily_growth_mb": rest_snaps_daily_mb,
            "revision_history_daily_growth_mb": rev_daily_mb,
            "rolling_24h_dedup_steady_plateau_mb": steady_24h_dedup_plateau_mb,
            "steady_daily_bar_and_snapshot_growth_mb": raw_daily_mb,
            "projected_days_to_300mb_soft_budget": days_to_300mb_soft,
            "projected_days_to_1gb_write_guard": days_to_1gb_guard,
            "unarchived_annual_bar_and_snapshot_growth_mb": unbounded_annual_mb,
            "naive_10mb_day_upper_bound_annual_gb": 3.65,
            "bounded_90d_hot_sqlite_ceiling_mb": hot_90d_cap_mb,
            "compressed_monthly_cold_archive_annual_mb": compressed_cold_annual_mb,
            "reconciled_two_tier_proposal": {
                "requires_explicit_operator_authorization_to_prune": True,
                "ws_bars_1m_hot_sqlite_days": reconciled_ws_hot_days,
                "rest_snapshots_5m_hot_sqlite_days": reconciled_rest_hot_days,
                "funding_history_hot_sqlite_days": 365,
                "seen_trades_rolling_hours": 24,
                "projected_reconciled_hot_sqlite_steady_mb": reconciled_hot_steady_mb,
                "within_300mb_soft_budget": reconciled_hot_steady_mb <= soft_budget_mb,
                "unified_hot_plus_cold_query_window_days": 365,
                "satisfies_90d_research_window_via_hot_plus_cold": True,
                "prediction_ledger_hot_retention": "indefinite_append_only_under_15mb_per_year",
                "decision_spool_jsonl_hot_days_before_gzip": 14,
            },
        },
        "eligible_ws_bars_older_than_90d": eligible_archive_ws_bars,
        "records_deleted": 0,
    }


def export_cold_archive_partition(
    *,
    derivatives_db_path: Path | str = DEFAULT_DERIVATIVES_DB,
    archive_dir: Path | str = DEFAULT_WS_ARCHIVE_DIR,
    month_utc: str,
) -> dict[str, Any]:
    """Non-destructively export one `YYYY-MM` partition of finalized 1m WS bars to `.jsonl.gz` + SHA-256 manifest.

    Never deletes rows from `derivatives_intel.db` (`records_deleted = 0`).
    """
    db_file = assert_research_path(Path(derivatives_db_path))
    out_dir = assert_research_path(Path(archive_dir)) / month_utc
    out_dir.mkdir(parents=True, exist_ok=True)

    start_dt = datetime.strptime(f"{month_utc}-01", "%Y-%m-%d").replace(tzinfo=timezone.utc)
    if start_dt.month == 12:
        end_dt = start_dt.replace(year=start_dt.year + 1, month=1)
    else:
        end_dt = start_dt.replace(month=start_dt.month + 1)

    conn = sqlite3.connect(f"file:{db_file}?mode=ro", uri=True, timeout=10.0)
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute(
            """
            SELECT * FROM hyperliquid_ws_bars_1m
            WHERE bar_open_epoch >= ? AND bar_open_epoch < ?
              AND first_finalized_available_at_utc IS NOT NULL
            ORDER BY bar_open_epoch ASC, coin ASC
            """,
            (int(start_dt.timestamp()), int(end_dt.timestamp())),
        ).fetchall()
    finally:
        conn.close()

    gz_path = out_dir / f"hyperliquid_ws_bars_1m_{month_utc}.jsonl.gz"
    gz_tmp = out_dir / f".hyperliquid_ws_bars_1m_{month_utc}.jsonl.gz.tmp"
    hasher = hashlib.sha256()
    with gzip.open(gz_tmp, "wb", compresslevel=6) as fh:
        for r in rows:
            line = (json.dumps(dict(r), sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")
            hasher.update(line)
            fh.write(line)
    gz_tmp.replace(gz_path)

    manifest = {
        "month_utc": month_utc,
        "exported_at_utc": _iso_utc(time.time()),
        "row_count": len(rows),
        "uncompressed_sha256": hasher.hexdigest(),
        "compressed_bytes": gz_path.stat().st_size if gz_path.exists() else 0,
        "records_deleted_from_hot_db": 0,
    }
    manifest_path = out_dir / f"hyperliquid_ws_bars_1m_{month_utc}.manifest.json"
    manifest_tmp = out_dir / f".hyperliquid_ws_bars_1m_{month_utc}.manifest.json.tmp"
    manifest_tmp.write_text(json.dumps(manifest, indent=2, sort_keys=True))
    manifest_tmp.replace(manifest_path)
    return manifest


def verify_cold_archive_partition(
    *,
    archive_dir: Path | str = DEFAULT_WS_ARCHIVE_DIR,
    month_utc: str,
) -> dict[str, Any]:
    """Stream-verify cold archive `.jsonl.gz` against its SHA-256 manifest, schema, ordering, and wallet-free invariant."""
    part_dir = assert_research_path(Path(archive_dir)) / month_utc
    gz_path = part_dir / f"hyperliquid_ws_bars_1m_{month_utc}.jsonl.gz"
    manifest_path = part_dir / f"hyperliquid_ws_bars_1m_{month_utc}.manifest.json"
    if not gz_path.exists() or not manifest_path.exists():
        return {
            "verified": False,
            "month_utc": month_utc,
            "error": "missing archive or manifest file",
        }

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    hasher = hashlib.sha256()
    row_count = 0
    wallet_hits = 0
    monotonic_ok = True
    prev_key: tuple[int, str] | None = None
    coins_seen: set[str] = set()

    with gzip.open(gz_path, "rb") as fh:
        for raw_line in fh:
            hasher.update(raw_line)
            text = raw_line.decode("utf-8")
            low = text.lower()
            if "0x" in low or '"users"' in low or '"wallet"' in low:
                wallet_hits += 1
            obj = json.loads(text)
            row_count += 1
            c_up = str(obj.get("coin") or "").upper()
            coins_seen.add(c_up)
            cur_key = (int(obj.get("bar_open_epoch") or 0), c_up)
            if prev_key is not None and cur_key < prev_key:
                monotonic_ok = False
            prev_key = cur_key

    actual_sha = hasher.hexdigest()
    expected_sha = str(manifest.get("uncompressed_sha256") or "")
    expected_rows = int(manifest.get("row_count") or 0)
    actual_comp_bytes = gz_path.stat().st_size
    expected_comp_bytes = int(manifest.get("compressed_bytes") or 0)
    ok = actual_sha == expected_sha and row_count == expected_rows and actual_comp_bytes == expected_comp_bytes and wallet_hits == 0 and monotonic_ok
    return {
        "verified": bool(ok),
        "month_utc": month_utc,
        "row_count": row_count,
        "expected_row_count": expected_rows,
        "sha256_match": actual_sha == expected_sha,
        "uncompressed_sha256": actual_sha,
        "compressed_bytes_match": actual_comp_bytes == expected_comp_bytes,
        "compressed_bytes": actual_comp_bytes,
        "wallet_or_0x_hits": wallet_hits,
        "monotonic_order_ok": monotonic_ok,
        "coins": sorted(coins_seen),
        "records_deleted_from_hot_db": int(manifest.get("records_deleted_from_hot_db") or 0),
    }


def read_cold_archive_bars(
    *,
    archive_dir: Path | str = DEFAULT_WS_ARCHIVE_DIR,
    month_utc: str | None = None,
    coin: str | None = None,
    start_epoch: int | float | None = None,
    end_epoch: int | float | None = None,
    verify_manifest: bool = True,
) -> list[dict[str, Any]]:
    """Retrieve finalized 1m WS bars from verified cold `.jsonl.gz` partitions."""
    root = assert_research_path(Path(archive_dir))
    if not root.exists():
        return []
    coin_filter = str(coin).upper() if coin else None
    s_ep = int(start_epoch) if start_epoch is not None else None
    e_ep = int(end_epoch) if end_epoch is not None else None

    months = [month_utc] if month_utc else sorted(p.name for p in root.iterdir() if p.is_dir())
    results: list[dict[str, Any]] = []
    for m in months:
        if not m:
            continue
        if verify_manifest:
            ver = verify_cold_archive_partition(archive_dir=root, month_utc=m)
            if not ver.get("verified"):
                raise RuntimeError(f"cold archive verification failed for {m}: {ver}")
        gz_path = root / m / f"hyperliquid_ws_bars_1m_{m}.jsonl.gz"
        if not gz_path.exists():
            continue
        with gzip.open(gz_path, "rt", encoding="utf-8") as fh:
            for raw_ln in fh:
                ln = raw_ln.strip()
                if not ln:
                    continue
                rec = json.loads(ln)
                if coin_filter and str(rec.get("coin") or "").upper() != coin_filter:
                    continue
                b_open = int(rec.get("bar_open_epoch") or 0)
                if s_ep is not None and b_open < s_ep:
                    continue
                if e_ep is not None and b_open >= e_ep:
                    continue
                results.append(rec)
    results.sort(key=lambda r: (int(r.get("bar_open_epoch") or 0), str(r.get("coin") or "")))
    return results


def export_snapshots_cold_archive_partition(
    *,
    derivatives_db_path: Path | str = DEFAULT_DERIVATIVES_DB,
    archive_dir: Path | str = DEFAULT_WS_ARCHIVE_DIR,
    month_utc: str,
) -> dict[str, Any]:
    """Non-destructively export one ``YYYY-MM`` partition of REST 5m snapshots to ``.jsonl.gz`` + SHA-256 manifest."""
    db_file = assert_research_path(Path(derivatives_db_path))
    out_dir = assert_research_path(Path(archive_dir)) / month_utc
    out_dir.mkdir(parents=True, exist_ok=True)

    start_dt = datetime.strptime(f"{month_utc}-01", "%Y-%m-%d").replace(tzinfo=timezone.utc)
    end_dt = start_dt.replace(year=start_dt.year + 1, month=1) if start_dt.month == 12 else start_dt.replace(month=start_dt.month + 1)

    conn = sqlite3.connect(f"file:{db_file}?mode=ro", uri=True, timeout=10.0)
    conn.row_factory = sqlite3.Row
    try:
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if "hyperliquid_snapshots" not in tables:
            rows = []
        else:
            rows = conn.execute(
                """
                SELECT * FROM hyperliquid_snapshots
                WHERE bucket_epoch >= ? AND bucket_epoch < ?
                ORDER BY bucket_epoch ASC, coin ASC
                """,
                (int(start_dt.timestamp()), int(end_dt.timestamp())),
            ).fetchall()
    finally:
        conn.close()

    gz_path = out_dir / f"hyperliquid_snapshots_{month_utc}.jsonl.gz"
    gz_tmp = out_dir / f".hyperliquid_snapshots_{month_utc}.jsonl.gz.tmp"
    hasher = hashlib.sha256()
    with gzip.open(gz_tmp, "wb", compresslevel=6) as fh:
        for r in rows:
            line = (json.dumps(dict(r), sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")
            hasher.update(line)
            fh.write(line)
    gz_tmp.replace(gz_path)

    manifest = {
        "month_utc": month_utc,
        "exported_at_utc": _iso_utc(time.time()),
        "row_count": len(rows),
        "uncompressed_sha256": hasher.hexdigest(),
        "compressed_bytes": gz_path.stat().st_size if gz_path.exists() else 0,
        "records_deleted_from_hot_db": 0,
    }
    manifest_path = out_dir / f"hyperliquid_snapshots_{month_utc}.manifest.json"
    manifest_tmp = out_dir / f".hyperliquid_snapshots_{month_utc}.manifest.json.tmp"
    manifest_tmp.write_text(json.dumps(manifest, indent=2, sort_keys=True))
    manifest_tmp.replace(manifest_path)
    return manifest


def verify_snapshots_cold_archive_partition(
    *,
    archive_dir: Path | str = DEFAULT_WS_ARCHIVE_DIR,
    month_utc: str,
) -> dict[str, Any]:
    """Stream-verify cold REST snapshot archive ``.jsonl.gz`` against its SHA-256 manifest."""
    part_dir = assert_research_path(Path(archive_dir)) / month_utc
    gz_path = part_dir / f"hyperliquid_snapshots_{month_utc}.jsonl.gz"
    manifest_path = part_dir / f"hyperliquid_snapshots_{month_utc}.manifest.json"
    if not gz_path.exists() or not manifest_path.exists():
        return {"verified": False, "month_utc": month_utc, "error": "missing archive or manifest file"}

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    hasher = hashlib.sha256()
    row_count = 0
    monotonic_ok = True
    prev_key: tuple[int, str] | None = None
    with gzip.open(gz_path, "rb") as fh:
        for raw_line in fh:
            hasher.update(raw_line)
            obj = json.loads(raw_line.decode("utf-8"))
            row_count += 1
            cur_key = (int(obj.get("bucket_epoch") or 0), str(obj.get("coin") or "").upper())
            if prev_key is not None and cur_key < prev_key:
                monotonic_ok = False
            prev_key = cur_key

    actual_sha = hasher.hexdigest()
    expected_sha = str(manifest.get("uncompressed_sha256") or "")
    expected_rows = int(manifest.get("row_count") or 0)
    actual_comp = gz_path.stat().st_size
    expected_comp = int(manifest.get("compressed_bytes") or 0)
    ok = actual_sha == expected_sha and row_count == expected_rows and actual_comp == expected_comp and monotonic_ok
    return {
        "verified": bool(ok),
        "month_utc": month_utc,
        "row_count": row_count,
        "sha256_match": actual_sha == expected_sha,
        "compressed_bytes_match": actual_comp == expected_comp,
        "monotonic_order_ok": monotonic_ok,
    }


def read_ws_bars_hot_and_cold(
    *,
    derivatives_db_path: Path | str = DEFAULT_DERIVATIVES_DB,
    archive_dir: Path | str = DEFAULT_WS_ARCHIVE_DIR,
    coin: str | None = None,
    start_epoch: int | float | None = None,
    end_epoch: int | float | None = None,
    verify_manifest: bool = True,
) -> list[dict[str, Any]]:
    """Unified deduplicated retrieval of finalized 1m WS bars seamlessly spanning cold archives and hot SQLite."""
    merged: dict[tuple[int, str], dict[str, Any]] = {}
    for rec in read_cold_archive_bars(
        archive_dir=archive_dir,
        coin=coin,
        start_epoch=start_epoch,
        end_epoch=end_epoch,
        verify_manifest=verify_manifest,
    ):
        merged[(int(rec["bar_open_epoch"]), str(rec["coin"]).upper())] = rec

    db_file = assert_research_path(Path(derivatives_db_path))
    if db_file.exists():
        conn = sqlite3.connect(f"file:{db_file}?mode=ro", uri=True, timeout=10.0)
        conn.row_factory = sqlite3.Row
        try:
            tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            if "hyperliquid_ws_bars_1m" in tables:
                clauses = ["first_finalized_available_at_utc IS NOT NULL"]
                params: list[Any] = []
                if coin:
                    clauses.append("UPPER(coin)=?")
                    params.append(str(coin).upper())
                if start_epoch is not None:
                    clauses.append("bar_open_epoch >= ?")
                    params.append(int(start_epoch))
                if end_epoch is not None:
                    clauses.append("bar_open_epoch < ?")
                    params.append(int(end_epoch))
                q = f"SELECT * FROM hyperliquid_ws_bars_1m WHERE {' AND '.join(clauses)} ORDER BY bar_open_epoch ASC, coin ASC"
                for row in conn.execute(q, params).fetchall():
                    d = dict(row)
                    merged[(int(d["bar_open_epoch"]), str(d["coin"]).upper())] = d
        finally:
            conn.close()

    return [merged[k] for k in sorted(merged)]


def read_snapshots_hot_and_cold(
    *,
    derivatives_db_path: Path | str = DEFAULT_DERIVATIVES_DB,
    archive_dir: Path | str = DEFAULT_WS_ARCHIVE_DIR,
    coin: str | None = None,
    start_epoch: int | float | None = None,
    end_epoch: int | float | None = None,
    verify_manifest: bool = True,
) -> list[dict[str, Any]]:
    """Unified deduplicated retrieval of 5m REST snapshots seamlessly spanning cold archives and hot SQLite."""
    root = assert_research_path(Path(archive_dir))
    coin_up = str(coin).upper() if coin else None
    s_ep = int(start_epoch) if start_epoch is not None else None
    e_ep = int(end_epoch) if end_epoch is not None else None
    merged: dict[tuple[int, str], dict[str, Any]] = {}

    if root.exists():
        for m in sorted(p.name for p in root.iterdir() if p.is_dir()):
            gz_path = root / m / f"hyperliquid_snapshots_{m}.jsonl.gz"
            if not gz_path.exists():
                continue
            if verify_manifest:
                ver = verify_snapshots_cold_archive_partition(archive_dir=root, month_utc=m)
                if not ver.get("verified"):
                    raise RuntimeError(f"snapshot cold archive verification failed for {m}: {ver}")
            with gzip.open(gz_path, "rt", encoding="utf-8") as fh:
                for raw_ln in fh:
                    ln = raw_ln.strip()
                    if not ln:
                        continue
                    rec = json.loads(ln)
                    c_val = str(rec.get("coin") or "").upper()
                    b_ep = int(rec.get("bucket_epoch") or 0)
                    if coin_up and c_val != coin_up:
                        continue
                    if s_ep is not None and b_ep < s_ep:
                        continue
                    if e_ep is not None and b_ep >= e_ep:
                        continue
                    merged[(b_ep, c_val)] = rec

    db_file = assert_research_path(Path(derivatives_db_path))
    if db_file.exists():
        conn = sqlite3.connect(f"file:{db_file}?mode=ro", uri=True, timeout=10.0)
        conn.row_factory = sqlite3.Row
        try:
            tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            if "hyperliquid_snapshots" in tables:
                clauses: list[str] = []
                params: list[Any] = []
                if coin_up:
                    clauses.append("UPPER(coin)=?")
                    params.append(coin_up)
                if s_ep is not None:
                    clauses.append("bucket_epoch >= ?")
                    params.append(s_ep)
                if e_ep is not None:
                    clauses.append("bucket_epoch < ?")
                    params.append(e_ep)
                where_sql = f" WHERE {' AND '.join(clauses)}" if clauses else ""
                for row in conn.execute(f"SELECT * FROM hyperliquid_snapshots{where_sql} ORDER BY bucket_epoch ASC, coin ASC", params).fetchall():
                    d = dict(row)
                    merged[(int(d["bucket_epoch"]), str(d["coin"]).upper())] = d
        finally:
            conn.close()

    return [merged[k] for k in sorted(merged)]


__all__ = [
    "BAR_SEC",
    "DEFAULT_WS_ARCHIVE_DIR",
    "DEFAULT_WS_HEALTH_PATH",
    "DEFAULT_WS_LOCK_PATH",
    "FINALIZE_GRACE_SEC",
    "HYPERLIQUID_WS_URL",
    "MAX_INMEM_TRADES_PER_BAR",
    "MAX_LRU_SEEN_PER_COIN",
    "MAX_QUEUE_SIZE",
    "PROVIDER_SIDE_SEMANTICS",
    "RETENTION_POLICY_SPEC",
    "BarAccumulator",
    "ConnectionIntervalTracker",
    "HyperliquidWsAggregator",
    "SanitizedWsTrade",
    "causal_ws_flow_asof",
    "combine_deduplicated_trade_flow",
    "compute_reconnect_backoff_sec",
    "connect_ws_research_db",
    "current_rss_mb",
    "export_cold_archive_partition",
    "export_snapshots_cold_archive_partition",
    "plan_retention_archive",
    "read_cold_archive_bars",
    "read_snapshots_hot_and_cold",
    "read_ws_bars_hot_and_cold",
    "run_ws_collector",
    "sanitize_ws_trade",
    "verify_cold_archive_partition",
    "verify_snapshots_cold_archive_partition",
]
