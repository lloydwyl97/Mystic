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
  records provider `book_server_time_ms` / `source_latency_sec`, tracks incremental
  `last_seen_tid` per coin so overlapping `recentTrades` polls are never
  double-counted as new trade flow, and explicitly labels historical funding
  rows with `provenance='HISTORICAL_BACKFILL'` vs `'LIVE_COLLECTOR'`.
"""

from __future__ import annotations

import json
import logging
import math
import sqlite3
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from backend.research.prospective_ledger import assert_research_path

logger = logging.getLogger(__name__)

HYPERLIQUID_INFO_URL = "https://api.hyperliquid.xyz/info"
COINS: tuple[str, ...] = ("BTC", "ETH", "SOL", "XRP")
DEFAULT_DERIVATIVES_DB = Path("/home/mystic/mystic_research/derivatives_intel.db")
DEFAULT_DERIVATIVES_HEALTH = Path("/home/mystic/mystic_research/hyperliquid_health.json")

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
    new_trade_count INTEGER,
    new_aggr_imbalance REAL,
    max_trade_tid INTEGER,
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
    ("new_trade_count", "INTEGER"),
    ("new_aggr_imbalance", "REAL"),
    ("max_trade_tid", "INTEGER"),
)

_FUNDING_MIGRATIONS: tuple[tuple[str, str], ...] = (("provenance", "TEXT NOT NULL DEFAULT 'HISTORICAL_BACKFILL'"),)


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
    fund_cols = {row[1] for row in conn.execute("PRAGMA table_info(hyperliquid_funding_history)")}
    for col, col_def in _FUNDING_MIGRATIONS:
        if col not in fund_cols:
            conn.execute(f"ALTER TABLE hyperliquid_funding_history ADD COLUMN {col} {col_def}")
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


def _recent_trade_metrics(
    trades_payload: Any,
    *,
    last_seen_tid: int | None = None,
    last_seen_time_ms: int | None = None,
) -> tuple[int, float | None, int, float | None, int | None, int | None]:
    """Compute window and strictly new (unseen `tid` / `time_ms`) trade flow while discarding wallet `users`."""
    if not isinstance(trades_payload, list) or not trades_payload:
        return 0, None, 0, None, last_seen_tid, last_seen_time_ms
    buy_ntl = sell_ntl = 0.0
    new_buy_ntl = new_sell_ntl = 0.0
    count = new_count = 0
    max_tid = last_seen_tid
    max_tms = last_seen_time_ms
    seen_in_batch: set[tuple[int | None, int | None, float, float, str]] = set()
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
        dedup_key = (tid, tms, px, sz, side) if tid is not None else (None, tms, px, sz, side)
        if dedup_key in seen_in_batch:
            continue
        seen_in_batch.add(dedup_key)
        count += 1
        ntl = px * sz
        if side == "B":
            buy_ntl += ntl
        elif side == "A":
            sell_ntl += ntl

        is_new = True
        if tid is not None and last_seen_tid is not None:
            is_new = tid > last_seen_tid
        elif tid is None and tms is not None and last_seen_time_ms is not None:
            is_new = tms > last_seen_time_ms
        if is_new:
            new_count += 1
            if side == "B":
                new_buy_ntl += ntl
            elif side == "A":
                new_sell_ntl += ntl
        if tid is not None:
            max_tid = tid if max_tid is None else max(max_tid, tid)
        if tms is not None:
            max_tms = tms if max_tms is None else max(max_tms, tms)

    tot = buy_ntl + sell_ntl
    new_tot = new_buy_ntl + new_sell_ntl
    win_imb = ((buy_ntl - sell_ntl) / tot) if tot > 0 else None
    new_imb = ((new_buy_ntl - new_sell_ntl) / new_tot) if new_tot > 0 else None
    return count, win_imb, new_count, new_imb, max_tid, max_tms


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
    max_open_iso = datetime.fromtimestamp(float(as_of_epoch) - 60.0, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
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


def record_derivatives_heartbeat(conn: sqlite3.Connection, payload: dict[str, Any]) -> None:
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
    conn.commit()


def write_derivatives_health(path: Path, payload: dict[str, Any]) -> None:
    target = assert_research_path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2))
    tmp.replace(target)


def _sync_recent_funding(conn: sqlite3.Connection, post_fn: Any, moment: float, avail_iso: str) -> int:
    """Sync the past 3 hours of settled funding with `provenance='LIVE_COLLECTOR'`."""
    start_ms = int((moment - 3 * 3600.0) * 1000)
    end_ms = int(moment * 1000)
    inserted = 0
    for coin in COINS:
        try:
            rows = post_fn({"type": "fundingHistory", "coin": coin, "startTime": start_ms, "endTime": end_ms})
        except Exception:
            continue
        if not isinstance(rows, list):
            continue
        batch = []
        for item in rows:
            if not isinstance(item, dict):
                continue
            t_ms = _safe_int(item.get("time")) or 0
            f_rate = _safe_float(item.get("fundingRate"))
            prem = _safe_float(item.get("premium"))
            if t_ms <= 0 or t_ms > end_ms or f_rate is None or prem is None:
                continue
            ts_iso = datetime.fromtimestamp(t_ms / 1000.0, tz=timezone.utc).isoformat()
            batch.append((coin, t_ms, ts_iso, f_rate, prem, avail_iso, "LIVE_COLLECTOR"))
        if batch:
            cur = conn.executemany(
                """
                INSERT OR IGNORE INTO hyperliquid_funding_history
                (coin, time_ms, ts_utc, funding_rate, premium, ingested_at_utc, provenance)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                batch,
            )
            inserted += max(0, cur.rowcount)
    return inserted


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
    conn = connect_derivatives_db(derivatives_db_path)
    written = 0
    funding_synced = 0
    try:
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

            book_resp = post_fn({"type": "l2Book", "coin": coin})
            spread_bps, imb5, imb20, book_srv_ms = _book_metrics(book_resp)
            src_lat_sec = max(0.0, moment - (book_srv_ms / 1000.0)) if book_srv_ms is not None else None

            cur_row = conn.execute("SELECT last_tid, last_time_ms FROM hyperliquid_trade_cursor WHERE coin=?", (coin,)).fetchone()
            last_tid = int(cur_row["last_tid"]) if cur_row is not None and cur_row["last_tid"] is not None else None
            last_tms = int(cur_row["last_time_ms"]) if cur_row is not None and cur_row["last_time_ms"] is not None else None

            trades_resp = post_fn({"type": "recentTrades", "coin": coin})
            t_cnt, aggr_imb, new_cnt, new_imb, max_tid, max_tms = _recent_trade_metrics(
                trades_resp,
                last_seen_tid=last_tid,
                last_seen_time_ms=last_tms,
            )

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
                    new_trade_count, new_aggr_imbalance, max_trade_tid
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'USDT', 'USDC_USD', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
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
                    new_trade_count=excluded.new_trade_count,
                    new_aggr_imbalance=excluded.new_aggr_imbalance,
                    max_trade_tid=COALESCE(excluded.max_trade_tid, hyperliquid_snapshots.max_trade_tid)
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
                    t_cnt,
                    aggr_imb,
                    new_cnt,
                    new_imb,
                    max_tid,
                ),
            )
            if max_tid is not None or max_tms is not None:
                conn.execute(
                    """
                    INSERT INTO hyperliquid_trade_cursor (coin, last_tid, last_time_ms, updated_at_utc)
                    VALUES (?, ?, ?, ?)
                    ON CONFLICT(coin) DO UPDATE SET
                        last_tid=MAX(hyperliquid_trade_cursor.last_tid, excluded.last_tid),
                        last_time_ms=MAX(hyperliquid_trade_cursor.last_time_ms, excluded.last_time_ms),
                        updated_at_utc=excluded.updated_at_utc
                    """,
                    (coin, int(max_tid or 0), int(max_tms or 0), avail_iso),
                )
            written += 1

        if sync_recent_funding:
            funding_synced = _sync_recent_funding(conn, post_fn, moment, avail_iso)
        conn.commit()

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
        )
        total_snaps = int(conn.execute("SELECT COUNT(*) FROM hyperliquid_snapshots").fetchone()[0])
        total_fund = int(conn.execute("SELECT COUNT(*) FROM hyperliquid_funding_history").fetchone()[0])
        integrity_ok = str(conn.execute("PRAGMA quick_check").fetchone()[0]).lower() == "ok"
        hb = dict(conn.execute("SELECT * FROM hyperliquid_heartbeat WHERE id=1").fetchone())
    finally:
        conn.close()

    db_file = Path(derivatives_db_path)
    summary = {
        "status": "OK",
        "captured_at_utc": avail_iso,
        "coins_written": written,
        "funding_synced": funding_synced,
        "total_snapshots": total_snaps,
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
) -> dict[str, Any]:
    """Return strictly causal derivatives positioning (`first_available_at_utc <= decision_ts`)."""
    p = Path(derivatives_db_path).expanduser().resolve()
    if not p.exists():
        return {"available": False, "availability": "ABSENT"}
    dec_iso = datetime.fromtimestamp(float(decision_ts), tz=timezone.utc).isoformat()
    dec_ms = int(float(decision_ts) * 1000)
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
        fund = conn.execute(
            """
            SELECT time_ms, ts_utc, funding_rate, premium, ingested_at_utc, provenance
            FROM hyperliquid_funding_history
            WHERE coin=? AND time_ms <= ?
            ORDER BY time_ms DESC LIMIT 1
            """,
            (coin.upper(), dec_ms),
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
                    "recent_aggr_imbalance": snap_d.get("recent_aggr_imbalance"),
                    "new_trade_count": snap_d.get("new_trade_count"),
                    "new_aggr_imbalance": snap_d.get("new_aggr_imbalance"),
                }
            )
        else:
            out["availability"] = "SNAPSHOT_STALE_AT_DECISION"
    if fund is not None:
        fund_d = dict(fund)
        out["settled_funding_ts_utc"] = fund_d["ts_utc"]
        out["settled_funding_rate"] = fund_d["funding_rate"]
        out["settled_premium"] = fund_d["premium"]
        out["settled_funding_ingested_at_utc"] = fund_d.get("ingested_at_utc")
        out["settled_funding_provenance"] = fund_d.get("provenance") or "HISTORICAL_BACKFILL"
        if not out["available"]:
            out["availability"] = "SETTLED_FUNDING_ONLY"
    return out


__all__ = [
    "COINS",
    "DEFAULT_DERIVATIVES_DB",
    "DEFAULT_DERIVATIVES_HEALTH",
    "HYPERLIQUID_INFO_URL",
    "backfill_funding_history",
    "causal_derivatives_asof",
    "collect_live_snapshot",
    "connect_derivatives_db",
    "post_hyperliquid_info",
    "record_derivatives_heartbeat",
    "write_derivatives_health",
]
