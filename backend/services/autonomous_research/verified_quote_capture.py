"""Bounded independent websocket evidence capture for verified PAPER research.

Consumes existing fresh Redis depth only. No REST, no execution, no paper
position selection, no synthetic quotes, and no authority to place an order.
A missed or contended sample remains missing; never replay the last book.
"""

from __future__ import annotations

import json
import logging
import math
import os
import sqlite3
import time
from collections import Counter
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path

logger = logging.getLogger(__name__)
SYMBOLS = ("BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT")
SOURCE = "paper_executable_ws_quote"
TABLE = "verified_ws_quote_tape"
SAMPLE_INTERVAL = 15.0
MAX_AGE = 5.0
VERSION = 1


def _num(value):
    try:
        out = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return out if math.isfinite(out) and not isinstance(value, bool) else None


def _iso(stamp):
    return datetime.fromtimestamp(stamp, UTC).isoformat()


def _five_levels(raw, *, bids):
    if not isinstance(raw, list) or len(raw) < 5:
        return None
    levels = []
    for item in raw[:5]:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            return None
        price, qty = map(_num, item)
        if price is None or qty is None or price <= 0 or qty <= 0:
            return None
        if levels and (price >= levels[-1][0] if bids else price <= levels[-1][0]):
            return None
        levels.append([price, qty])
    return levels


def parse_sample(raw, symbol, observed, last_id):
    """Use actual frame receipt, actual Redis publication and actual sample clock."""
    try:
        p = json.loads(raw)
    except (TypeError, ValueError):
        return None, "missing_or_invalid_payload"
    if not isinstance(p, dict) or p.get("source") != "websocket" or symbol not in SYMBOLS:
        return None, "wrong_source_or_symbol"
    received, published = _num(p.get("source_received_at")), _num(p.get("fetched_at"))
    update = p.get("last_update_id")
    if not isinstance(update, int) or isinstance(update, bool) or update <= 0 or update <= last_id:
        return None, "missing_or_repeated_update_id"
    if received is None or published is None or not (0 < received <= published <= observed and observed - received <= MAX_AGE):
        return None, "stale_or_uncertified_receipt"
    bids = _five_levels(p.get("bids"), bids=True)
    asks = _five_levels(p.get("asks"), bids=False)
    if bids is None or asks is None or bids[0][0] > asks[0][0]:
        return None, "invalid_full_five_level_book"
    age = observed - received
    meta = {
        "version": VERSION,
        "symbol": symbol,
        "source": SOURCE,
        "last_update_id": update,
        "received_at": received,
        "published_at": published,
        "observed_at": observed,
    }
    return {
        "symbol": symbol,
        "stamp": _iso(observed),
        "bid": bids[0][0],
        "ask": asks[0][0],
        "bid_qty": sum(q for _, q in bids),
        "ask_qty": sum(q for _, q in asks),
        "age": age,
        "levels": json.dumps({"bids": bids, "asks": asks}, allow_nan=False, separators=(",", ":")),
        "metadata": json.dumps(meta, sort_keys=True, allow_nan=False, separators=(",", ":")),
        "update": update,
    }, "valid"


def qualified_metadata(raw, *, symbol, observed, age, last_id):
    """Independently validate persisted source, identity and chronology in research."""
    try:
        p = json.loads(raw)
    except (TypeError, ValueError):
        return None
    if not isinstance(p, dict) or p.get("version") != VERSION or p.get("symbol") != symbol or p.get("source") != SOURCE:
        return None
    received, published, recorded = map(_num, (p.get("received_at"), p.get("published_at"), p.get("observed_at")))
    update = p.get("last_update_id")
    if None in (received, published, recorded) or not (
        isinstance(update, int)
        and not isinstance(update, bool)
        and update > max(0, last_id)
        and 0 < received <= published <= recorded
        and math.isclose(observed, recorded, abs_tol=1e-6, rel_tol=0)
        and 0 <= recorded - received <= MAX_AGE
        and math.isclose(age, recorded - received, abs_tol=1e-6, rel_tol=0)
    ):
        return None
    return update


def _connect(path):
    # Existing SQLite market file only; bounded busy time, no schema or PRAGMA
    # journal changes on the live writer. A busy sample remains missing.
    return sqlite3.connect(Path(path).resolve().as_uri() + "?mode=rw", uri=True, timeout=8.0)


def ensure_capture_table(path):
    # Deliberately separate from decision_book_tape, which active regime
    # features read without source filtering. Never silently change that input.
    with closing(_connect(path)) as db, db:
        db.execute("""CREATE TABLE IF NOT EXISTS verified_ws_quote_tape (
            id INTEGER PRIMARY KEY, ts_utc TEXT NOT NULL, engine TEXT NOT NULL,
            symbol TEXT NOT NULL, selected_action TEXT NOT NULL, selection_reason TEXT,
            best_bid REAL NOT NULL, best_ask REAL NOT NULL, mid REAL, spread_pct REAL,
            bid_qty_top5 REAL, ask_qty_top5 REAL, book_source TEXT NOT NULL,
            book_age_sec REAL NOT NULL, extras_json TEXT NOT NULL, levels_json TEXT NOT NULL
        )""")
        db.execute("CREATE INDEX IF NOT EXISTS idx_verified_ws_quote_symbol_ts ON verified_ws_quote_tape(symbol,ts_utc)")


def load_recent_ids(path, now):
    last = {}
    with closing(_connect(path)) as db:
        for symbol in SYMBOLS:
            row = db.execute(
                "SELECT extras_json FROM verified_ws_quote_tape WHERE symbol=? AND ts_utc>=? AND book_source=? ORDER BY ts_utc DESC,id DESC LIMIT 1",
                (symbol, _iso(now - 600), SOURCE),
            ).fetchone()
            if row:
                try:
                    value = json.loads(row[0]).get("last_update_id")
                    if isinstance(value, int) and not isinstance(value, bool) and value > 0:
                        last[symbol] = value
                except (TypeError, ValueError):
                    pass
    return last


def persist_samples(path, samples):
    if not samples:
        return
    with closing(_connect(path)) as db, db:
        params = []
        for r in samples:
            mid = (r["bid"] + r["ask"]) / 2
            params.append(
                (
                    r["stamp"],
                    "",
                    r["symbol"],
                    "quote",
                    SOURCE,
                    r["bid"],
                    r["ask"],
                    mid,
                    (r["ask"] - r["bid"]) / mid,
                    r["bid_qty"],
                    r["ask_qty"],
                    SOURCE,
                    r["age"],
                    r["metadata"],
                    r["levels"],
                )
            )
        db.executemany(
            """INSERT INTO verified_ws_quote_tape
            (ts_utc,engine,symbol,selected_action,selection_reason,best_bid,best_ask,mid,spread_pct,
             bid_qty_top5,ask_qty_top5,book_source,book_age_sec,extras_json,levels_json)
            VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            params,
        )


def sample_once(path, redis, last_ids, *, clock=time.time):
    """Bounded four-symbol MGET and one short SQLite transaction."""
    raw = redis.mget([f"scalp:ws_depth:{s}" for s in SYMBOLS])
    observed = clock()
    counts = Counter()
    samples = []
    if len(raw) != len(SYMBOLS):
        return {"invalid_batch": 1}
    for symbol, value in zip(SYMBOLS, raw, strict=True):
        row, reason = parse_sample(value, symbol, observed, last_ids.get(symbol, 0))
        if row is None:
            counts[reason] += 1
        else:
            samples.append(row)
    last_error: Exception | None = None
    for attempt in range(5):
        try:
            persist_samples(path, samples)
            last_error = None
            break
        except sqlite3.OperationalError as exc:
            last_error = exc
            if attempt < 4:
                time.sleep(0.25 * (attempt + 1))
                continue
        except (sqlite3.Error, OSError) as exc:
            counts[f"storage_{type(exc).__name__}"] += len(samples)
            return dict(counts)
    if last_error is not None:
        counts[f"storage_{type(last_error).__name__}"] += len(samples)
        return dict(counts)
    for row in samples:
        last_ids[row["symbol"]] = row["update"]
        counts["stored"] += 1
    return dict(counts)


def run_quote_capture():
    """Existing single learning worker, independent of synchronous training."""
    import redis

    from backend.database_schema import DATABASE_PATH

    path = Path(DATABASE_PATH).resolve()
    client = None
    last_ids = None
    totals = Counter()
    next_log = time.monotonic()
    while True:
        started = time.monotonic()
        try:
            if client is None:
                client = redis.from_url(
                    os.getenv("REDIS_URL", "redis://127.0.0.1:6379/0"),
                    decode_responses=True,
                    socket_timeout=2,
                    socket_connect_timeout=2,
                )
            if last_ids is None:
                ensure_capture_table(path)
                last_ids = load_recent_ids(path, time.time())
            totals.update(sample_once(path, client, last_ids))
        except (
            sqlite3.Error,
            OSError,
            redis.RedisError,
            ValueError,
            TypeError,
            RuntimeError,
        ) as exc:
            totals[f"sample_{type(exc).__name__}"] += 1
        if time.monotonic() >= next_log:
            logger.info("VERIFIED_QUOTE_CAPTURE %s", dict(totals))
            totals.clear()
            next_log = time.monotonic() + 300
        time.sleep(max(0, SAMPLE_INTERVAL - (time.monotonic() - started)))
