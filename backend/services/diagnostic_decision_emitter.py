"""Isolated nonblocking diagnostic decision-event emitter and background spooler.

Design invariants:
- Strictly bounded in-memory ``queue.Queue(maxsize=...)`` (never an unbounded ``SimpleQueue``).
- Zero synchronous disk, SQLite, Redis, or network I/O on the trading coroutine.
- Zero live model inference; captures only immutable decision-time primitives already in memory.
- Order submission never depends on diagnostic emission or spool persistence succeeding.
- Every dropped event, queue overflow, validation error, or background write failure
  atomically increments observable diagnostic counters so events are never silently lost.
"""

from __future__ import annotations

import atexit
import hashlib
import json
import math
import os
import queue
import threading
import time
import weakref
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCHEMA_VERSION = "mystic.decision_event.v1"
DEFAULT_QUEUE_MAXSIZE = 256
DEFAULT_SPOOL_DIR = Path("/home/mystic/mystic_research/decision_spool")
DEFAULT_SPOOL_HEALTH_PATH = Path("/home/mystic/mystic_research/decision_spool_health.json")
TRADING_DB_NAME = "mystic_trading.db"

EVENT_KIND_DECISION = "DECISION_CAPTURED"
EVENT_KIND_ORDER = "ORDER_LIFECYCLE"


def _utc_iso(epoch_sec: float | None = None) -> str:
    ts = float(epoch_sec if epoch_sec is not None else time.time())
    return datetime.fromtimestamp(ts, tz=timezone.utc).isoformat()


def _assert_safe_spool_path(path: Path) -> Path:
    resolved = path.expanduser().resolve()
    if resolved.name == TRADING_DB_NAME or "mystic_trading.db" in str(resolved):
        raise ValueError(f"refusing trading database path for diagnostic spool: {resolved}")
    return resolved


def _freeze_primitive(val: Any) -> Any:
    """Recursively convert mutable values into JSON-safe immutable primitives."""
    if val is None or isinstance(val, (bool, int, str)):
        return val
    if isinstance(val, float):
        if not math.isfinite(val):
            return None
        return val
    if isinstance(val, (list, tuple, set, frozenset)):
        seq = sorted(val, key=str) if isinstance(val, (set, frozenset)) else val
        return [_freeze_primitive(x) for x in seq]
    if isinstance(val, dict):
        return {str(k): _freeze_primitive(v) for k, v in sorted(val.items(), key=lambda kv: str(kv[0]))}
    return str(val)


def compute_event_id(
    *,
    event_kind: str,
    engine_id: str,
    setup: str,
    symbol: str,
    decision_time_utc: str,
    disposition: str,
    decision_id: str = "",
    opportunity_id: str = "",
    intent_id: str = "",
    client_order_id: str = "",
) -> str:
    raw = "|".join(
        (
            SCHEMA_VERSION,
            str(event_kind or ""),
            str(engine_id or "").upper(),
            str(setup or ""),
            str(symbol or "").upper(),
            str(decision_time_utc or ""),
            str(disposition or ""),
            str(decision_id or ""),
            str(opportunity_id or ""),
            str(intent_id or ""),
            str(client_order_id or ""),
        )
    ).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:32]


class DecisionEventEmitter:
    """Bounded in-memory nonblocking decision capture queue with daemon JSONL spool writer."""

    def __init__(
        self,
        *,
        spool_dir: Path | str = DEFAULT_SPOOL_DIR,
        health_path: Path | str | None = DEFAULT_SPOOL_HEALTH_PATH,
        maxsize: int = DEFAULT_QUEUE_MAXSIZE,
        flush_interval_sec: float = 0.25,
        auto_start: bool = True,
    ) -> None:
        if int(maxsize) <= 0:
            raise ValueError("DecisionEventEmitter maxsize must be strictly positive (bounded queue required)")
        self._spool_dir = _assert_safe_spool_path(Path(spool_dir))
        self._health_path = _assert_safe_spool_path(Path(health_path)) if health_path is not None else None
        self._maxsize = int(maxsize)
        self._flush_interval_sec = max(0.02, float(flush_interval_sec))
        self._queue: queue.Queue[dict[str, Any] | None] = queue.Queue(maxsize=self._maxsize)

        self._lock = threading.Lock()
        self._closed = False
        self._emitted_count = 0
        self._persisted_count = 0
        self._overflow_drop_count = 0
        self._invalid_drop_count = 0
        self._write_failure_count = 0
        self._partial_line_repairs_count = 0
        self._queue_high_water = 0
        self._last_emitted_at_utc: str | None = None
        self._last_persisted_at_utc: str | None = None
        self._last_error: str | None = None
        self._repaired_files: set[str] = set()

        self._stop_event = threading.Event()
        self._writer_thread: threading.Thread | None = None
        weak_self = weakref.ref(self)

        def _atexit_drain() -> None:
            inst = weak_self()
            if inst is not None:
                inst.close(timeout_sec=1.0)

        atexit.register(_atexit_drain)
        if auto_start:
            self.start()

    @property
    def maxsize(self) -> int:
        return self._maxsize

    def start(self) -> None:
        with self._lock:
            if self._closed:
                return
            if self._writer_thread is not None and self._writer_thread.is_alive():
                return
            self._stop_event.clear()
            t = threading.Thread(
                target=self._writer_loop,
                name="mystic-decision-spool-writer",
                daemon=True,
            )
            self._writer_thread = t
            t.start()

    def get_diagnostics_snapshot(self) -> dict[str, Any]:
        """Return observable in-memory telemetry without performing any disk I/O."""
        qsize = self._queue.qsize()
        with self._lock:
            return {
                "schema_version": SCHEMA_VERSION,
                "queue_type": "bounded_queue.Queue",
                "queue_maxsize": self._maxsize,
                "current_queue_depth": qsize,
                "queue_high_water": max(self._queue_high_water, qsize),
                "emitted_count": self._emitted_count,
                "persisted_count": self._persisted_count,
                "overflow_drop_count": self._overflow_drop_count,
                "invalid_drop_count": self._invalid_drop_count,
                "total_drop_count": self._overflow_drop_count + self._invalid_drop_count,
                "write_failure_count": self._write_failure_count,
                "partial_line_repairs_count": self._partial_line_repairs_count,
                "last_emitted_at_utc": self._last_emitted_at_utc,
                "last_persisted_at_utc": self._last_persisted_at_utc,
                "last_error": self._last_error,
                "writer_alive": bool(self._writer_thread is not None and self._writer_thread.is_alive()),
                "closed": self._closed,
            }

    def emit_decision_event(
        self,
        *,
        engine_id: str,
        strategy: str,
        setup: str,
        symbol: str,
        signal_bar_open_ts: int | float,
        signal_bar_close_ts: int | float,
        disposition: str,
        block_reason: str = "",
        decision_id: str = "",
        opportunity_id: str = "",
        intent_id: str = "",
        reservation_id: str = "",
        client_order_id: str = "",
        signal_score: float | None = None,
        close_price: float | None = None,
        atr_15m: float | None = None,
        detail: str = "",
        ask_price: float | None = None,
        book_age_sec: float | None = None,
        notional_usd: float | None = None,
        quantity: float | None = None,
        equity_usd: float | None = None,
        available_cash_usd: float | None = None,
        sleeve_remaining_usd: float | None = None,
        open_engine_symbols: list[str] | tuple[str, ...] | set[str] | None = None,
        frozen_features: dict[str, float] | None = None,
        emitted_epoch: float | None = None,
    ) -> str:
        """Nonblocking in-memory capture of a live decision candidate before order submission.

        Never performs disk, DB, or network I/O; never raises to the trading caller.
        """
        try:
            now_ep = float(emitted_epoch if emitted_epoch is not None else time.time())
            emitted_iso = _utc_iso(now_ep)
            bar_open_int = int(float(signal_bar_open_ts))
            bar_close_int = int(float(signal_bar_close_ts))
            if not engine_id or not symbol or bar_close_int <= 0:
                self._record_invalid_drop("missing required decision fields")
                return "dropped_invalid_event"
            decision_iso = _utc_iso(bar_close_int)
            eff_intent = str(intent_id or reservation_id or opportunity_id or "")
            input_snapshot = _freeze_primitive(
                {
                    "signal_bar_open_ts": bar_open_int,
                    "signal_bar_close_ts": bar_close_int,
                    "signal_score": signal_score,
                    "close_price": close_price,
                    "atr_15m": atr_15m,
                    "detail": str(detail or ""),
                    "ask_price_at_intent": ask_price,
                    "book_age_sec": book_age_sec,
                    "notional_usd": notional_usd,
                    "quantity": quantity,
                    "equity_usd": equity_usd,
                    "available_cash_usd": available_cash_usd,
                    "sleeve_remaining_usd": sleeve_remaining_usd,
                    "open_engine_symbols": list(open_engine_symbols) if open_engine_symbols is not None else [],
                    "frozen_features": dict(frozen_features) if isinstance(frozen_features, dict) else None,
                    "frozen_model_version": "research_ridge_continuous_v1",
                }
            )
            snap_bytes = json.dumps(input_snapshot, sort_keys=True, separators=(",", ":")).encode("utf-8")
            snap_sha256 = hashlib.sha256(snap_bytes).hexdigest()[:32]
            ev_id = compute_event_id(
                event_kind=EVENT_KIND_DECISION,
                engine_id=engine_id,
                setup=setup,
                symbol=symbol,
                decision_time_utc=decision_iso,
                disposition=disposition,
                decision_id=decision_id,
                opportunity_id=opportunity_id,
                intent_id=eff_intent,
                client_order_id=client_order_id,
            )
            record: dict[str, Any] = {
                "schema_version": SCHEMA_VERSION,
                "event_id": ev_id,
                "event_kind": EVENT_KIND_DECISION,
                "authority": "DIAGNOSTIC_ONLY",
                "engine_id": str(engine_id).upper(),
                "strategy": str(strategy),
                "setup": str(setup),
                "symbol": str(symbol).upper().replace("/", "").replace("-", ""),
                "decision_time_utc": decision_iso,
                "decision_epoch": float(bar_close_int),
                "event_emitted_at_utc": emitted_iso,
                "event_emitted_epoch": now_ep,
                "disposition": str(disposition),
                "block_reason": str(block_reason or ""),
                "identities": {
                    "decision_id": str(decision_id or ""),
                    "opportunity_id": str(opportunity_id or ""),
                    "intent_id": eff_intent,
                    "reservation_id": str(reservation_id or ""),
                    "client_order_id": str(client_order_id or ""),
                },
                "input_snapshot_sha256": snap_sha256,
                "input_snapshot": input_snapshot,
            }
            return self._enqueue_nowait(record, emitted_iso)
        except Exception as exc:
            self._record_invalid_drop(f"emit_decision_event_error:{type(exc).__name__}:{exc}")
            return "dropped_invalid_event"

    def emit_order_lifecycle_event(
        self,
        *,
        engine_id: str,
        setup: str,
        symbol: str,
        signal_bar_close_ts: int | float,
        outcome: str,
        decision_id: str = "",
        opportunity_id: str = "",
        intent_id: str = "",
        reservation_id: str = "",
        client_order_id: str = "",
        exchange_order_id: str = "",
        mystic_trade_id: str = "",
        order_submitted_at_utc: str | None = None,
        order_filled_at_utc: str | None = None,
        filled_price: float | None = None,
        filled_qty: float | None = None,
        reject_reason: str = "",
        emitted_epoch: float | None = None,
    ) -> str:
        """Nonblocking in-memory capture of post-attempt order submission / fill identities."""
        try:
            now_ep = float(emitted_epoch if emitted_epoch is not None else time.time())
            emitted_iso = _utc_iso(now_ep)
            bar_close_int = int(float(signal_bar_close_ts))
            if not engine_id or not symbol or bar_close_int <= 0:
                self._record_invalid_drop("missing required order lifecycle fields")
                return "dropped_invalid_event"
            decision_iso = _utc_iso(bar_close_int)
            eff_intent = str(intent_id or reservation_id or opportunity_id or "")
            ev_id = compute_event_id(
                event_kind=EVENT_KIND_ORDER,
                engine_id=engine_id,
                setup=setup,
                symbol=symbol,
                decision_time_utc=decision_iso,
                disposition=outcome,
                decision_id=decision_id,
                opportunity_id=opportunity_id,
                intent_id=eff_intent,
                client_order_id=client_order_id or exchange_order_id or mystic_trade_id,
            )
            record: dict[str, Any] = {
                "schema_version": SCHEMA_VERSION,
                "event_id": ev_id,
                "event_kind": EVENT_KIND_ORDER,
                "authority": "DIAGNOSTIC_ONLY",
                "engine_id": str(engine_id).upper(),
                "setup": str(setup),
                "symbol": str(symbol).upper().replace("/", "").replace("-", ""),
                "decision_time_utc": decision_iso,
                "decision_epoch": float(bar_close_int),
                "event_emitted_at_utc": emitted_iso,
                "event_emitted_epoch": now_ep,
                "disposition": str(outcome),
                "reject_reason": str(reject_reason or ""),
                "order_submitted_at_utc": str(order_submitted_at_utc) if order_submitted_at_utc else None,
                "order_filled_at_utc": str(order_filled_at_utc) if order_filled_at_utc else None,
                "filled_price": _freeze_primitive(filled_price),
                "filled_qty": _freeze_primitive(filled_qty),
                "identities": {
                    "decision_id": str(decision_id or ""),
                    "opportunity_id": str(opportunity_id or ""),
                    "intent_id": eff_intent,
                    "reservation_id": str(reservation_id or ""),
                    "client_order_id": str(client_order_id or ""),
                    "exchange_order_id": str(exchange_order_id or ""),
                    "mystic_trade_id": str(mystic_trade_id or ""),
                },
            }
            return self._enqueue_nowait(record, emitted_iso)
        except Exception as exc:
            self._record_invalid_drop(f"emit_order_lifecycle_error:{type(exc).__name__}:{exc}")
            return "dropped_invalid_event"

    def _enqueue_nowait(self, record: dict[str, Any], emitted_iso: str) -> str:
        with self._lock:
            if self._closed:
                self._invalid_drop_count += 1
                self._last_error = "emitter_closed"
                return "dropped_emitter_closed"
            try:
                self._queue.put_nowait(record)
            except queue.Full:
                self._overflow_drop_count += 1
                self._last_error = "bounded_queue_overflow"
                return "dropped_queue_full"
            self._emitted_count += 1
            self._last_emitted_at_utc = emitted_iso
            depth = self._queue.qsize()
            self._queue_high_water = max(self._queue_high_water, depth)
            return "enqueued"

    def _record_invalid_drop(self, msg: str) -> None:
        with self._lock:
            self._invalid_drop_count += 1
            self._last_error = str(msg)[:240]

    def flush(self, timeout_sec: float = 2.0) -> bool:
        """Wait up to ``timeout_sec`` for queued events to be drained by the background thread.

        Intended for tests and graceful shutdown only — never called on the live trading path.
        """
        deadline = time.monotonic() + max(0.01, float(timeout_sec))
        while time.monotonic() < deadline:
            if self._queue.unfinished_tasks == 0 and self._queue.empty():
                self._write_health_file_safe()
                return True
            time.sleep(0.01)
        return self._queue.empty()

    def close(self, timeout_sec: float = 2.0) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
        self._stop_event.set()
        try:
            self._queue.put_nowait(None)
        except queue.Full:
            pass
        t = self._writer_thread
        if t is not None and t.is_alive():
            t.join(timeout=max(0.05, float(timeout_sec)))
        self._write_health_file_safe()

    def _writer_loop(self) -> None:
        last_health_write = 0.0
        while True:
            batch: list[dict[str, Any]] = []
            stop_seen = False
            try:
                first = self._queue.get(timeout=self._flush_interval_sec)
                if first is None:
                    self._queue.task_done()
                    stop_seen = True
                else:
                    batch.append(first)
            except queue.Empty:
                if self._stop_event.is_set() and self._queue.empty():
                    break

            while len(batch) < 64:
                try:
                    nxt = self._queue.get_nowait()
                except queue.Empty:
                    break
                if nxt is None:
                    self._queue.task_done()
                    stop_seen = True
                    break
                batch.append(nxt)

            if batch:
                self._persist_batch(batch)
                for _ in batch:
                    self._queue.task_done()

            now_mono = time.monotonic()
            if batch or (now_mono - last_health_write) >= 5.0:
                self._write_health_file_safe()
                last_health_write = now_mono

            if stop_seen and self._queue.empty():
                break

    def _ensure_trailing_newline(self, spool_file: Path) -> None:
        key = str(spool_file)
        if key in self._repaired_files:
            return
        self._repaired_files.add(key)
        if not spool_file.exists():
            return
        size = spool_file.stat().st_size
        if size <= 0:
            return
        rfd = os.open(spool_file, os.O_RDONLY)
        try:
            os.lseek(rfd, size - 1, os.SEEK_SET)
            last_byte = os.read(rfd, 1)
        finally:
            os.close(rfd)
        if last_byte != b"\n":
            wfd = os.open(spool_file, os.O_WRONLY | os.O_APPEND)
            try:
                os.write(wfd, b"\n")
                os.fsync(wfd)
            finally:
                os.close(wfd)
            with self._lock:
                self._partial_line_repairs_count += 1

    def _persist_batch(self, batch: list[dict[str, Any]]) -> None:
        persisted_ep = time.time()
        persisted_iso = _utc_iso(persisted_ep)
        day_tag = datetime.fromtimestamp(persisted_ep, tz=timezone.utc).strftime("%Y%m%d")
        try:
            self._spool_dir.mkdir(parents=True, exist_ok=True)
            spool_file = self._spool_dir / f"decisions_{day_tag}.jsonl"
            self._ensure_trailing_newline(spool_file)
            lines_bytes = bytearray()
            for item in batch:
                enriched = dict(item)
                enriched["spool_persisted_at_utc"] = persisted_iso
                enriched["spool_persisted_epoch"] = persisted_ep
                lines_bytes.extend((json.dumps(enriched, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8"))
            fd = os.open(spool_file, os.O_CREAT | os.O_WRONLY | os.O_APPEND, 0o644)
            try:
                os.write(fd, bytes(lines_bytes))
                os.fsync(fd)
            finally:
                os.close(fd)
            with self._lock:
                self._persisted_count += len(batch)
                self._last_persisted_at_utc = persisted_iso
        except Exception as exc:
            with self._lock:
                self._write_failure_count += len(batch)
                self._last_error = f"spool_write_failure:{type(exc).__name__}:{exc}"[:240]

    def _write_health_file_safe(self) -> None:
        if self._health_path is None:
            return
        snap = self.get_diagnostics_snapshot()
        try:
            self._health_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self._health_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(snap, sort_keys=True))
            tmp.replace(self._health_path)
        except Exception as exc:
            with self._lock:
                self._write_failure_count += 1
                self._last_error = f"health_write_failure:{type(exc).__name__}:{exc}"[:240]


_GLOBAL_LOCK = threading.Lock()
_GLOBAL_EMITTER: DecisionEventEmitter | None = None


def get_decision_event_emitter() -> DecisionEventEmitter:
    """Return process-wide singleton bounded nonblocking emitter."""
    global _GLOBAL_EMITTER
    with _GLOBAL_LOCK:
        if _GLOBAL_EMITTER is None or _GLOBAL_EMITTER.get_diagnostics_snapshot()["closed"]:
            spool_dir = os.environ.get("MYSTIC_DECISION_SPOOL_DIR") or str(DEFAULT_SPOOL_DIR)
            health_path = os.environ.get("MYSTIC_DECISION_SPOOL_HEALTH_PATH") or str(DEFAULT_SPOOL_HEALTH_PATH)
            maxsize = int(os.environ.get("MYSTIC_DECISION_QUEUE_MAXSIZE") or DEFAULT_QUEUE_MAXSIZE)
            _GLOBAL_EMITTER = DecisionEventEmitter(
                spool_dir=spool_dir,
                health_path=health_path,
                maxsize=maxsize,
            )
        return _GLOBAL_EMITTER


__all__ = [
    "DEFAULT_QUEUE_MAXSIZE",
    "DEFAULT_SPOOL_DIR",
    "DEFAULT_SPOOL_HEALTH_PATH",
    "EVENT_KIND_DECISION",
    "EVENT_KIND_ORDER",
    "SCHEMA_VERSION",
    "DecisionEventEmitter",
    "compute_event_id",
    "get_decision_event_emitter",
]
