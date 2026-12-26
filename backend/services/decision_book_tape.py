"""Decision-time book/tape collector. Persistence only.

Does not select trades. Does not change EV, rank, HOLD, or exits.
Does not call Binance REST. Reads Redis hashes written by the live book/tape
streams. Fail-open: any error is swallowed.
"""

from __future__ import annotations

import json
import logging
import math
import os
import sqlite3
import time
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any

from backend.database_schema import DATABASE_PATH
from backend.utils.sqlite_runtime import connect_rw, run_locked_retry

logger = logging.getLogger(__name__)

HOLD_EV = 0.0
THROTTLE_SEC = float(os.getenv("DECISION_BOOK_TAPE_THROTTLE_SEC", "15") or "15")
TABLE = "decision_book_tape"

_TABLE_READY = False
_LAST_QUIET: dict[str, float] = {}
_REDIS = None


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _base(symbol: str) -> str:
    s = str(symbol or "").strip().upper().replace("/", "").replace("-", "")
    if s.endswith("USDT"):
        s = s[:-4]
    return s or str(symbol or "")


def _bus(symbol: str) -> str:
    base = _base(symbol)
    return f"{base}USDT" if base else ""


def _num(value: Any) -> float | None:
    if value in (None, ""):
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(out):
        return None
    return out


def _redis_client(existing: Any = None) -> Any:
    if existing is not None:
        return existing
    global _REDIS
    if _REDIS is not None:
        return _REDIS
    try:
        import redis

        url = os.getenv("REDIS_URL", "redis://127.0.0.1:6379/0")
        _REDIS = redis.from_url(url, decode_responses=True)
        return _REDIS
    except Exception:
        return None


def _hgetall(r: Any, key: str) -> dict[str, Any]:
    if r is None:
        return {}
    try:
        raw = r.hgetall(key)
    except Exception:
        return {}
    return dict(raw or {})


def _get(r: Any, key: str) -> Any:
    if r is None:
        return None
    try:
        return r.get(key)
    except Exception:
        return None


def snapshot_book(symbol: str, redis_client: Any = None) -> dict[str, Any]:
    """Best-effort Redis book/tape. Never fetches REST depth."""
    r = _redis_client(redis_client)
    base = _base(symbol)
    bus = _bus(symbol)
    book = {
        "best_bid": None,
        "best_ask": None,
        "mid": None,
        "spread_pct": None,
        "bid_qty_top5": None,
        "ask_qty_top5": None,
        "imbalance_top5": None,
        "ofi_5s": None,
        "agg_flow_imbalance_5s": None,
        "microprice_pressure": None,
        "book_source": "missing",
        "book_age_sec": None,
    }
    if not base:
        return book
    depth_raw = _get(r, f"scalp:depth_cache:{bus}")
    if depth_raw:
        try:
            payload = json.loads(depth_raw)
            bids = payload.get("bids") or []
            asks = payload.get("asks") or []
            fetched_at = float(payload.get("fetched_at") or 0)
            if bids and asks:
                best_bid = float(bids[0][0])
                best_ask = float(asks[0][0])
                mid = (best_bid + best_ask) / 2.0 if best_bid > 0 and best_ask > 0 else 0.0
                bid_qty = sum(float(q) for _, q in bids[:5])
                ask_qty = sum(float(q) for _, q in asks[:5])
                book.update(
                    {
                        "best_bid": best_bid,
                        "best_ask": best_ask,
                        "mid": mid or None,
                        "spread_pct": ((best_ask - best_bid) / mid) if mid > 0 else None,
                        "bid_qty_top5": bid_qty,
                        "ask_qty_top5": ask_qty,
                        "imbalance_top5": ((bid_qty - ask_qty) / (bid_qty + ask_qty)) if (bid_qty + ask_qty) > 0 else None,
                        "book_source": "redis_depth_cache",
                        "book_age_sec": (time.time() - fetched_at) if fetched_at else None,
                    }
                )
        except Exception:
            pass
    ob = _hgetall(r, f"orderbook:{base}")
    micro = _hgetall(r, f"microstructure:{base}")
    if book["best_bid"] is None:
        bid = _num(ob.get("bid") if ob.get("bid") not in (None, "") else ob.get("bid_price"))
        ask = _num(ob.get("ask") if ob.get("ask") not in (None, "") else ob.get("ask_price"))
        if bid and ask:
            mid = (bid + ask) / 2.0
            book["best_bid"] = bid
            book["best_ask"] = ask
            book["mid"] = mid
            book["spread_pct"] = _num(ob.get("spread_pct")) or ((ask - bid) / mid if mid else None)
            book["book_source"] = "redis_orderbook"
            ts = _num(ob.get("ts_utc") if ob.get("ts_utc") not in (None, "") else ob.get("updated_at"))
            if ts and ts > 1e12:
                ts = ts / 1000.0
            if ts and ts > 1e9:
                book["book_age_sec"] = time.time() - ts
    if book["imbalance_top5"] is None:
        book["imbalance_top5"] = _num(ob.get("order_book_imbalance"))
    book["ofi_5s"] = _num(micro.get("ofi_5s") if micro.get("ofi_5s") not in (None, "") else ob.get("ofi_5s"))
    book["agg_flow_imbalance_5s"] = _num(micro.get("agg_flow_imbalance_5s") if micro.get("agg_flow_imbalance_5s") not in (None, "") else ob.get("agg_flow_imbalance_5s"))
    book["microprice_pressure"] = _num(micro.get("microprice_pressure") if micro.get("microprice_pressure") not in (None, "") else ob.get("microprice_pressure"))
    if book["book_source"] == "missing" and (book["ofi_5s"] is not None or book["microprice_pressure"] is not None):
        book["book_source"] = "redis_microstructure"
    return book


def _ensure_table() -> None:
    global _TABLE_READY
    if _TABLE_READY:
        return

    def _create() -> None:
        with connect_rw(DATABASE_PATH) as conn:
            conn.execute(
                f"""
                CREATE TABLE IF NOT EXISTS {TABLE} (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts_utc TEXT NOT NULL,
                    engine TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    selected_action TEXT,
                    selection_reason TEXT,
                    buy_ev REAL,
                    hold_ev REAL,
                    model_version TEXT,
                    best_bid REAL,
                    best_ask REAL,
                    mid REAL,
                    spread_pct REAL,
                    bid_qty_top5 REAL,
                    ask_qty_top5 REAL,
                    imbalance_top5 REAL,
                    ofi_5s REAL,
                    agg_flow_imbalance_5s REAL,
                    microprice_pressure REAL,
                    book_source TEXT,
                    book_age_sec REAL,
                    extras_json TEXT,
                    realized_close_net REAL,
                    realized_fill_net REAL,
                    labeled_at TEXT
                )
                """
            )
            conn.execute(f"CREATE INDEX IF NOT EXISTS idx_{TABLE}_engine_ts ON {TABLE}(engine, ts_utc)")
            conn.execute(f"CREATE INDEX IF NOT EXISTS idx_{TABLE}_symbol_ts ON {TABLE}(symbol, ts_utc)")
            conn.execute(f"CREATE INDEX IF NOT EXISTS idx_{TABLE}_identity ON {TABLE}(symbol, book_source, extras_json)")

    run_locked_retry(_create)
    _TABLE_READY = True


def _should_write(engine: str, force: bool) -> bool:
    if force:
        return True
    now = time.time()
    last = _LAST_QUIET.get(engine, 0.0)
    if (now - last) < THROTTLE_SEC:
        return False
    _LAST_QUIET[engine] = now
    return True


def record_rows(rows: list[dict[str, Any]], *, force: bool = False) -> int:
    """Insert decision+book rows. Returns inserted count. Never raises."""
    try:
        if not rows:
            return 0
        engine = str(rows[0].get("engine") or "")
        any_buy = any(str(r.get("selected_action") or "").upper().startswith("BUY") or ((_num(r.get("buy_ev")) or 0.0) > HOLD_EV) for r in rows)
        if not _should_write(engine, force or any_buy):
            return 0
        _ensure_table()

        def _insert() -> int:
            n = 0
            with connect_rw(DATABASE_PATH) as conn:
                for r in rows:
                    conn.execute(
                        f"""
                        INSERT INTO {TABLE} (
                            ts_utc, engine, symbol, selected_action, selection_reason,
                            buy_ev, hold_ev, model_version,
                            best_bid, best_ask, mid, spread_pct,
                            bid_qty_top5, ask_qty_top5, imbalance_top5,
                            ofi_5s, agg_flow_imbalance_5s, microprice_pressure,
                            book_source, book_age_sec, extras_json
                        ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                        """,
                        (
                            r.get("ts_utc") or _now_iso(),
                            str(r.get("engine") or ""),
                            str(r.get("symbol") or ""),
                            r.get("selected_action"),
                            r.get("selection_reason"),
                            _num(r.get("buy_ev")),
                            _num(r.get("hold_ev")) if r.get("hold_ev") not in (None, "") else HOLD_EV,
                            r.get("model_version"),
                            _num(r.get("best_bid")),
                            _num(r.get("best_ask")),
                            _num(r.get("mid")),
                            _num(r.get("spread_pct")),
                            _num(r.get("bid_qty_top5")),
                            _num(r.get("ask_qty_top5")),
                            _num(r.get("imbalance_top5")),
                            _num(r.get("ofi_5s")),
                            _num(r.get("agg_flow_imbalance_5s")),
                            _num(r.get("microprice_pressure")),
                            r.get("book_source"),
                            _num(r.get("book_age_sec")),
                            r.get("extras_json"),
                        ),
                    )
                    n += 1
            return n

        return int(run_locked_retry(_insert) or 0)
    except Exception as exc:
        logger.debug("decision_book_tape record failed: %s", exc)
        return 0


def record_day_bar_authority(decision: dict[str, Any], *, redis_client: Any = None) -> int:
    """Persist BTC/ETH/SOL/XRP + HOLD on every DAY bar. Never changes the decision."""
    try:
        dec = dict(decision or {})
        hold_ev = HOLD_EV
        selected = str(dec.get("selected_action") or "HOLD")
        winner = str(dec.get("path_ev_winner") or "HOLD")
        extras = {
            "day_authority_mode": dec.get("day_authority_mode"),
            "old_rank_execution_authority": False,
            "old_rank_nominee": dec.get("old_rank_nominee"),
            "old_rank_score": dec.get("old_rank_score"),
            "btc_path_ev": dec.get("btc_path_ev"),
            "eth_path_ev": dec.get("eth_path_ev"),
            "sol_path_ev": dec.get("sol_path_ev"),
            "xrp_path_ev": dec.get("xrp_path_ev"),
            "hold_ev": hold_ev,
            "path_ev_winner": winner,
            "selected_action": selected,
            "selected_symbol": dec.get("selected_symbol"),
            "selected_ev": dec.get("selected_ev"),
            "path_net_model_id": dec.get("path_net_model_id"),
            "path_aware_policy_id": dec.get("path_aware_policy_id"),
            "why_selected": dec.get("why_selected"),
        }
        try:
            from backend.services.day_4h_entry_telemetry import merge_4h_entry_extras

            extras = merge_4h_entry_extras(extras, dec, redis_client=redis_client)
        except Exception as exc:
            logger.debug("decision_book_tape 4h extras failed: %s", exc)
        payload = json.dumps(extras, default=str)
        ts = dec.get("prediction_timestamp") or _now_iso()
        version = dec.get("path_net_model_id") or dec.get("forward_net_model_version")
        rows = []
        for sym, ev in (
            ("BTCUSDT", dec.get("btc_path_ev")),
            ("ETHUSDT", dec.get("eth_path_ev")),
            ("SOLUSDT", dec.get("sol_path_ev")),
            ("XRPUSDT", dec.get("xrp_path_ev")),
            ("HOLD", hold_ev),
        ):
            book = (
                snapshot_book(sym, redis_client)
                if sym != "HOLD"
                else {
                    "best_bid": None,
                    "best_ask": None,
                    "mid": None,
                    "spread_pct": None,
                    "bid_qty_top5": None,
                    "ask_qty_top5": None,
                    "imbalance_top5": None,
                    "ofi_5s": None,
                    "agg_flow_imbalance_5s": None,
                    "microprice_pressure": None,
                    "book_source": "hold",
                    "book_age_sec": None,
                }
            )
            action = selected if (sym == winner or (sym == "HOLD" and selected == "HOLD")) else "HOLD"
            rows.append(
                {
                    "ts_utc": ts,
                    "engine": "day",
                    "symbol": sym,
                    "selected_action": action,
                    "selection_reason": dec.get("why_selected"),
                    "buy_ev": ev if sym != "HOLD" else hold_ev,
                    "hold_ev": hold_ev,
                    "model_version": version,
                    **book,
                    "extras_json": payload,
                }
            )
        return record_rows(rows, force=True)
    except Exception as exc:
        logger.debug("decision_book_tape day bar failed: %s", exc)
        return 0


def record_day_decision(
    *,
    symbol: str,
    provenance: dict[str, Any] | None,
    redis_client: Any = None,
    extras: dict[str, Any] | None = None,
) -> int:
    """Stamp one DAY authority decision. Does not change the decision."""
    try:
        prov = dict(provenance or {})
        book = snapshot_book(symbol, redis_client)
        row = {
            "ts_utc": prov.get("prediction_timestamp") or _now_iso(),
            "engine": "day",
            "symbol": _bus(symbol),
            "selected_action": prov.get("selected_action"),
            "selection_reason": prov.get("selection_reason"),
            "buy_ev": prov.get("buy_ev") if prov.get("buy_ev") not in (None, "") else prov.get("predicted_net_return"),
            "hold_ev": prov.get("hold_ev") if prov.get("hold_ev") not in (None, "") else HOLD_EV,
            "model_version": prov.get("model_version") or prov.get("forward_net_model_version"),
            **book,
            "extras_json": json.dumps(extras, default=str) if extras else None,
        }
        return record_rows([row], force=True)
    except Exception as exc:
        logger.debug("decision_book_tape day failed: %s", exc)
        return 0


def record_scalp_cycle(
    *,
    ranked: list[dict[str, Any]] | None,
    chosen: dict[str, Any] | None,
    redis_client: Any = None,
    hold_ev: float = HOLD_EV,
    model_version: str = "",
) -> int:
    """Stamp one SCALP cycle (all four coins). HOLD and BUY. Does not change the pick."""
    try:
        rows_in = list(ranked or [])
        chosen_sym = _bus(str((chosen or {}).get("symbol") or ""))
        version = model_version or str((chosen or {}).get("forward_net_model_version") or "")
        if not version and rows_in:
            version = str(rows_in[0].get("forward_net_model_version") or "")
        selected_action = f"BUY_{chosen_sym}" if chosen_sym else "HOLD"
        selection_reason = "PATH_NET_BEATS_HOLD" if chosen_sym else "HOLD_WINS_ACTION_RANK"
        out = []
        for item in rows_in:
            sym = _bus(str(item.get("symbol") or ""))
            if not sym:
                continue
            ev = item.get("expected_net_ev")
            if ev in (None, ""):
                ev = item.get("predicted_net_return")
            book = snapshot_book(sym, redis_client)
            action = selected_action if sym == chosen_sym else "HOLD"
            out.append(
                {
                    "ts_utc": _now_iso(),
                    "engine": "scalp",
                    "symbol": sym,
                    "selected_action": action,
                    "selection_reason": selection_reason if action.startswith("BUY") else "HOLD_WINS_ACTION_RANK",
                    "buy_ev": ev,
                    "hold_ev": hold_ev,
                    "model_version": version or item.get("forward_net_model_version"),
                    **book,
                    "extras_json": None,
                }
            )
        if not out:
            book = snapshot_book(chosen_sym or "BTCUSDT", redis_client)
            out.append(
                {
                    "ts_utc": _now_iso(),
                    "engine": "scalp",
                    "symbol": chosen_sym or "HOLD",
                    "selected_action": selected_action,
                    "selection_reason": selection_reason,
                    "buy_ev": (chosen or {}).get("expected_net_ev"),
                    "hold_ev": hold_ev,
                    "model_version": version,
                    **book,
                    "extras_json": None,
                }
            )
        return record_rows(out)
    except Exception as exc:
        logger.debug("decision_book_tape scalp failed: %s", exc)
        return 0


EXECUTABLE_BOOK_SOURCE = "paper_executable"
EXECUTABLE_QUOTE_SOURCE = "paper_executable_quote"
EXECUTABLE_FILL_SOURCE = "paper_executable_fill"
EXECUTABLE_BID_SOURCES = (EXECUTABLE_QUOTE_SOURCE, EXECUTABLE_BOOK_SOURCE, EXECUTABLE_FILL_SOURCE)


def displayed_book_levels(levels, *, depth: int = 5) -> list[list[float]]:
    """Best-first price and quantity pairs, limited to the displayed depth."""
    out: list[list[float]] = []
    for level in list(levels or [])[:depth]:
        try:
            price, qty = float(level[0]), float(level[1])
        except (TypeError, ValueError, IndexError):
            continue
        if price > 0 and qty > 0 and math.isfinite(price) and math.isfinite(qty):
            out.append([price, qty])
    return out


def _levels_json(bid_levels, ask_levels) -> str | None:
    bids = displayed_book_levels(bid_levels)
    asks = displayed_book_levels(ask_levels)
    if not bids and not asks:
        return None
    return json.dumps({"bids": bids, "asks": asks})


def _stored_levels(raw) -> tuple[list, list]:
    if not raw:
        return [], []
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError:
        return [], []
    if not isinstance(payload, dict):
        return [], []
    return list(payload.get("bids") or []), list(payload.get("asks") or [])


def record_paper_executable(
    db_path: str,
    *,
    symbol: str,
    ts: float,
    bid: float | None = None,
    ask: float | None = None,
    role: str = "quote",
    opportunity: str = "",
    engine: str = "",
    source: str | None = None,
    bid_qty: float | None = None,
    ask_qty: float | None = None,
    book_age_sec: float | None = None,
    bid_levels=None,
    ask_levels=None,
) -> bool:
    """Persist one observed book or one confirmed fill. Never invents the missing side.

    ``paper_executable_quote`` is a market book seen at ``ts``.
    ``paper_executable_fill`` is the price a paper order actually traded.
    Older rows tagged ``paper_executable`` remain fills copied before the split.
    """
    try:
        bid_v = _num(bid)
        ask_v = _num(ask)
        if (bid_v is None or bid_v <= 0) and (ask_v is None or ask_v <= 0):
            return False
        sym = _bus(symbol)
        if not sym:
            return False
        path = Path(db_path)
        if not path.is_file() or path.stat().st_size < 100:
            return False
        # A market database can be large; validating its signature needs only
        # the header, never a full-file allocation on each paper observation.
        with path.open("rb") as stream:
            if stream.read(15) != b"SQLite format 3":
                return False
        kind = source or (EXECUTABLE_FILL_SOURCE if str(role).startswith("fill_") else EXECUTABLE_QUOTE_SOURCE)
        stamp = datetime.fromtimestamp(float(ts), timezone.utc).isoformat()
        identity = f"{kind}|{opportunity}|{role}|{stamp}"
        _ensure_table_at(db_path)
        levels_raw = _levels_json(bid_levels, ask_levels)

        def _write() -> bool:
            with connect_rw(db_path) as conn:
                # Serialize the identity check and append in a single short write
                # transaction; two overlapping receipt workers cannot duplicate it.
                conn.execute("BEGIN IMMEDIATE")
                existing = conn.execute(
                    f"SELECT 1 FROM {TABLE} WHERE book_source=? AND symbol=? AND extras_json=? LIMIT 1",
                    (kind, sym, identity),
                ).fetchone()
                if existing:
                    return True
                mid = None
                spread = None
                if bid_v and ask_v and bid_v > 0 and ask_v > 0:
                    mid = (bid_v + ask_v) / 2.0
                    spread = (ask_v - bid_v) / mid if mid else None
                conn.execute(
                    f"""
                    INSERT INTO {TABLE} (
                        ts_utc, engine, symbol, selected_action, selection_reason,
                        buy_ev, hold_ev, model_version,
                        best_bid, best_ask, mid, spread_pct,
                        bid_qty_top5, ask_qty_top5, imbalance_top5,
                        ofi_5s, agg_flow_imbalance_5s, microprice_pressure,
                        book_source, book_age_sec, extras_json, levels_json
                    ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                    """,
                    (
                        stamp,
                        str(engine or ""),
                        sym,
                        role,
                        kind,
                        None,
                        None,
                        None,
                        bid_v,
                        ask_v,
                        mid,
                        spread,
                        _num(bid_qty),
                        _num(ask_qty),
                        None,
                        None,
                        None,
                        None,
                        kind,
                        _num(book_age_sec),
                        identity,
                        levels_raw,
                    ),
                )
            return True

        return bool(run_locked_retry(_write))
    except Exception as exc:
        if isinstance(exc, sqlite3.OperationalError) and any(reason in str(exc).lower() for reason in ("no such table", "no such column", "has no column")):
            # An external schema migration/replacement can invalidate the cache.
            _ensure_table_for_identity.cache_clear()
        logger.debug("paper executable quote failed: %s", exc)
        return False


def _ensure_table_at(db_path: str) -> None:
    path = Path(db_path).resolve()
    identity = path.stat()
    _ensure_table_for_identity(str(path), identity.st_dev, identity.st_ino)


@lru_cache(maxsize=32)
def _ensure_table_for_identity(db_path: str, _device: int, _inode: int) -> None:
    """Prepare the writer schema once per actual database file, not each quote."""
    with connect_rw(db_path) as conn:
        conn.execute(
            f"""
            CREATE TABLE IF NOT EXISTS {TABLE} (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts_utc TEXT NOT NULL,
                engine TEXT NOT NULL,
                symbol TEXT NOT NULL,
                selected_action TEXT,
                selection_reason TEXT,
                buy_ev REAL,
                hold_ev REAL,
                model_version TEXT,
                best_bid REAL,
                best_ask REAL,
                mid REAL,
                spread_pct REAL,
                bid_qty_top5 REAL,
                ask_qty_top5 REAL,
                imbalance_top5 REAL,
                ofi_5s REAL,
                agg_flow_imbalance_5s REAL,
                microprice_pressure REAL,
                book_source TEXT,
                book_age_sec REAL,
                extras_json TEXT,
                realized_close_net REAL,
                realized_fill_net REAL,
                labeled_at TEXT,
                levels_json TEXT
            )
            """
        )
        conn.execute(f"CREATE INDEX IF NOT EXISTS idx_{TABLE}_identity ON {TABLE}(symbol, book_source, extras_json)")
        cols = {str(row[1]) for row in conn.execute(f"PRAGMA table_info({TABLE})")}
        if "levels_json" not in cols:
            conn.execute(f"ALTER TABLE {TABLE} ADD COLUMN levels_json TEXT")


def observed_quote_bid_between(
    db_path: str,
    symbol: str,
    start: float,
    end: float,
) -> tuple[float, float] | None:
    """Return the first observed quote bid and its actual timestamp, never a fill.

    The supplied window bounds the observation; the result is a quoted
    liquidation mark, not proof that a position of arbitrary size could fill.
    """
    try:
        sym = _bus(symbol)
        if not sym or not (math.isfinite(start) and math.isfinite(end)) or end < start:
            return None
        lo = datetime.fromtimestamp(float(start), timezone.utc).isoformat()
        hi = datetime.fromtimestamp(float(end), timezone.utc).isoformat()
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=5)
        try:
            row = conn.execute(
                f"""
                SELECT ts_utc, best_bid FROM {TABLE}
                WHERE book_source=? AND symbol=? AND best_bid>0
                  AND ts_utc>=? AND ts_utc<=?
                ORDER BY ts_utc, id LIMIT 1
                """,
                (EXECUTABLE_QUOTE_SOURCE, sym, lo, hi),
            ).fetchone()
        finally:
            conn.close()
        if not row:
            return None
        stamp = datetime.fromisoformat(str(row[0])).timestamp()
        bid = float(row[1])
        if not (start <= stamp <= end and math.isfinite(bid) and bid > 0):
            return None
        return bid, stamp
    except (sqlite3.Error, TypeError, ValueError, OSError, OverflowError):
        return None


def observed_quote_bid_depth(
    db_path: str,
    symbol: str,
    start: float,
    end: float,
) -> dict[str, float] | None:
    """First observed bid in the window, with the displayed top-of-book quantity.

    This is a quote mark. It is not a fill and it does not prove the displayed
    quantity could be lifted.
    """
    try:
        sym = _bus(symbol)
        if not sym or not (math.isfinite(start) and math.isfinite(end)) or end < start:
            return None
        lo = datetime.fromtimestamp(float(start), timezone.utc).isoformat()
        hi = datetime.fromtimestamp(float(end), timezone.utc).isoformat()
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=5)
        try:
            try:
                row = conn.execute(
                    f"""
                SELECT ts_utc, best_bid, bid_qty_top5, levels_json, book_age_sec
                FROM {TABLE}
                WHERE book_source=? AND symbol=? AND best_bid>0
                  AND ts_utc>=? AND ts_utc<=?
                  AND (book_age_sec IS NULL OR book_age_sec <= 30)
                ORDER BY ts_utc, id LIMIT 1
                    """,
                    (EXECUTABLE_QUOTE_SOURCE, sym, lo, hi),
                ).fetchone()
            except sqlite3.OperationalError:
                row = conn.execute(
                    f"""
                    SELECT ts_utc, best_bid, bid_qty_top5, NULL
                    FROM {TABLE}
                    WHERE book_source=? AND symbol=? AND best_bid>0
                      AND ts_utc>=? AND ts_utc<=?
                    ORDER BY ts_utc, id LIMIT 1
                    """,
                    (EXECUTABLE_QUOTE_SOURCE, sym, lo, hi),
                ).fetchone()
        finally:
            conn.close()
        if not row:
            return None
        stamp = datetime.fromisoformat(str(row[0])).timestamp()
        bid = float(row[1])
        qty = None if row[2] is None else float(row[2])
        _bids, _asks = _stored_levels(row[3])
        if not (start <= stamp <= end and math.isfinite(bid) and bid > 0):
            return None
        if qty is not None and not math.isfinite(qty):
            qty = None
        age = None if len(row) < 5 or row[4] is None else _num(row[4])
        return {"bid": bid, "ts": stamp, "bid_qty": qty if qty is not None else float("nan"), "bid_levels": _bids, "ask_levels": _asks, "book_age_sec": age}
    except (sqlite3.Error, TypeError, ValueError, OSError, OverflowError):
        return None


def observed_decision_ask(
    db_path: str,
    symbol: str,
    decision_ts: float,
    *,
    max_age_sec: float = 30.0,
) -> dict[str, float] | None:
    """Last executable ask at or before the decision, within the freshness window.

    A quote is usable only when both sides are positive, the ask is not below
    the bid, the print is not after the decision, the print and book age are
    inside ``max_age_sec``, and displayed ask quantity is positive.
    """
    try:
        sym = _bus(symbol)
        moment = float(decision_ts)
        if not sym or not math.isfinite(moment):
            return None
        lo = datetime.fromtimestamp(moment - float(max_age_sec), timezone.utc).isoformat()
        hi = datetime.fromtimestamp(moment, timezone.utc).isoformat()
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=5)
        try:
            try:
                row = conn.execute(
                    f"""
                    SELECT ts_utc, best_bid, best_ask, ask_qty_top5, book_age_sec, levels_json
                    FROM {TABLE}
                    WHERE book_source=? AND symbol=? AND best_ask>0 AND best_bid>0
                      AND ts_utc>=? AND ts_utc<=?
                    ORDER BY ts_utc DESC, id DESC LIMIT 1
                    """,
                    (EXECUTABLE_QUOTE_SOURCE, sym, lo, hi),
                ).fetchone()
            except sqlite3.OperationalError:
                row = conn.execute(
                    f"""
                    SELECT ts_utc, best_bid, best_ask, ask_qty_top5, book_age_sec, NULL
                    FROM {TABLE}
                    WHERE book_source=? AND symbol=? AND best_ask>0 AND best_bid>0
                      AND ts_utc>=? AND ts_utc<=?
                    ORDER BY ts_utc DESC, id DESC LIMIT 1
                    """,
                    (EXECUTABLE_QUOTE_SOURCE, sym, lo, hi),
                ).fetchone()
        finally:
            conn.close()
        if not row:
            return None
        stamp = datetime.fromisoformat(str(row[0])).timestamp()
        bid = float(row[1])
        ask = float(row[2])
        qty = None if row[3] is None else float(row[3])
        age = None if row[4] is None else float(row[4])
        if not (moment - float(max_age_sec) <= stamp <= moment and ask >= bid > 0):
            return None
        if age is not None and (not math.isfinite(age) or age > float(max_age_sec)):
            return None
        if qty is None or not math.isfinite(qty) or qty <= 0.0:
            return None
        mid = (ask + bid) / 2.0
        spread = (ask - bid) / mid if mid > 0 else None
        if spread is None or spread > 0.02:
            return None
        bids, asks = _stored_levels(row[5])
        return {
            "ask": ask,
            "bid": bid,
            "ts": stamp,
            "book_age_sec": age,
            "spread": float(spread),
            "ask_qty": qty,
            "bid_levels": bids,
            "ask_levels": asks,
        }
    except (sqlite3.Error, TypeError, ValueError, OSError, OverflowError):
        return None


def executable_bid_between(db_path: str, symbol: str, start: float, end: float) -> float | None:
    """Prefer observed bids; fall back only to attributed primary-ledger sell fills.

    Earlier anonymous fill rows may have originated from the comparison arm
    or a transaction that never committed. Preserve them, but do not use
    them as executable continuation evidence.
    """
    try:
        sym = _bus(symbol)
        if not sym:
            return None
        lo = datetime.fromtimestamp(float(start), timezone.utc).isoformat()
        hi = datetime.fromtimestamp(float(end), timezone.utc).isoformat()
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=5)
        try:
            row = conn.execute(
                f"""
                SELECT best_bid FROM {TABLE}
                WHERE book_source IN ({",".join("?" for _ in EXECUTABLE_BID_SOURCES)}) AND symbol=? AND best_bid>0 AND ts_utc>=? AND ts_utc<=?
                  AND (book_source=? OR (
                      engine IN ('DAY_V2','SCALP_V2')
                      AND UPPER(selected_action)='FILL_SELL'
                      AND extras_json NOT LIKE '%||%'
                  ))
                ORDER BY CASE book_source WHEN ? THEN 0 WHEN ? THEN 1 ELSE 2 END, ts_utc
                LIMIT 1
                """,
                (*EXECUTABLE_BID_SOURCES, sym, lo, hi, EXECUTABLE_QUOTE_SOURCE, EXECUTABLE_QUOTE_SOURCE, EXECUTABLE_BOOK_SOURCE),
            ).fetchone()
        finally:
            conn.close()
        if not row or row[0] is None:
            return None
        return float(row[0])
    except (sqlite3.Error, TypeError, ValueError, OSError):
        return None


def backfill_executable_fills(market_db: str, paper_db: str) -> int:
    """Copy confirmed paper fill prices into the executable tape. Does not invent a missing side."""
    try:
        source = sqlite3.connect(f"file:{paper_db}?mode=ro", uri=True, timeout=10)
        try:
            rows = source.execute("SELECT engine_id, symbol, side, price, filled, opportunity FROM paper_trades WHERE price>0 AND filled>0").fetchall()
        finally:
            source.close()
    except sqlite3.Error:
        return 0
    written = 0
    for engine, symbol, side, price, filled, opportunity in rows:
        side_u = str(side or "").upper()
        bid = float(price) if side_u == "SELL" else None
        ask = float(price) if side_u == "BUY" else None
        if record_paper_executable(
            market_db,
            symbol=str(symbol or ""),
            ts=float(filled),
            bid=bid,
            ask=ask,
            role=f"fill_{side_u}",
            opportunity=str(opportunity or ""),
            engine=str(engine or ""),
            source=EXECUTABLE_FILL_SOURCE,
        ):
            written += 1
    return written
