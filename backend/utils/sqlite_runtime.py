"""
SQLite runtime helpers for live write reliability.

Scope: runtime stability only (no schema/strategy changes).
"""

from __future__ import annotations

import contextlib
import os
import random
import sqlite3
import time
from collections.abc import Callable
from pathlib import Path
from typing import TypeVar

T = TypeVar("T")


def _db_timeout_sec() -> float:
    try:
        return float(os.getenv("SQLITE_CONNECT_TIMEOUT_SEC", "10"))
    except (TypeError, ValueError):
        return 10.0


def _busy_timeout_ms() -> int:
    try:
        return int(float(os.getenv("SQLITE_BUSY_TIMEOUT_MS", "10000")))
    except (TypeError, ValueError):
        return 10000


def _locked_retries() -> int:
    try:
        return max(1, int(os.getenv("SQLITE_LOCK_RETRIES", "5")))
    except (TypeError, ValueError):
        return 5


def _base_backoff_sec() -> float:
    try:
        return max(0.01, float(os.getenv("SQLITE_LOCK_RETRY_BASE_SEC", "0.05")))
    except (TypeError, ValueError):
        return 0.05


def is_locked_error(exc: BaseException) -> bool:
    if not isinstance(exc, sqlite3.OperationalError):
        return False
    msg = str(exc).lower()
    return "database is locked" in msg or "database table is locked" in msg


_wal_ready: set[str] = set()


def ensure_wal(db_path: str | Path) -> None:
    """Set WAL once per process — avoid journal_mode churn on every hot connect."""
    key = str(db_path)
    if key in _wal_ready:
        return
    conn = sqlite3.connect(key, timeout=_db_timeout_sec())
    try:
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute(f"PRAGMA busy_timeout={_busy_timeout_ms()};")
        _wal_ready.add(key)
    finally:
        conn.close()


class _AutoCloseConnection:
    """Proxy around sqlite3.Connection that closes the connection on `with` exit.

    `sqlite3.Connection.__exit__` only commits/rolls back the transaction; it does
    NOT close the connection or its file descriptor. Every `with connect_rw(...) as
    conn:` call site across the codebase relied on that assumption, so each call
    leaked one open connection/fd. Under sustained write contention (retries via
    run_locked_retry, repeated bar-cycle failures) this leak compounds quickly and
    starves the single SQLite writer lock, causing cascading "database is locked"
    errors. This wrapper preserves the exact commit/rollback-on-exit behavior
    callers already depend on, and additionally guarantees `.close()` runs after,
    with zero changes required at any of the 37 existing call sites.
    """

    __slots__ = ("_conn", "_depth")

    def __init__(self, conn: sqlite3.Connection) -> None:
        object.__setattr__(self, "_conn", conn)
        object.__setattr__(self, "_depth", 0)

    def __enter__(self):
        depth = int(self._depth) + 1
        object.__setattr__(self, "_depth", depth)
        if depth == 1:
            self._conn.__enter__()
        return self

    def __exit__(self, exc_type, exc, tb):
        try:
            # Nested `with conn:` is a transaction boundary. Closing here would
            # make the outer `with connect_rw(...)` operate on a closed handle.
            return self._conn.__exit__(exc_type, exc, tb)
        finally:
            depth = int(self._depth) - 1
            object.__setattr__(self, "_depth", max(0, depth))
            if depth <= 0:
                with contextlib.suppress(Exception):
                    self._conn.close()

    def __getattr__(self, name):
        return getattr(self._conn, name)

    def __setattr__(self, name, value):
        setattr(self._conn, name, value)

    def __del__(self):
        with contextlib.suppress(Exception):
            self._conn.close()


def connect_rw(db_path: str | Path) -> sqlite3.Connection:
    """Read-write connection for portfolio writer / mutation paths.

    Returns an _AutoCloseConnection proxy (see class docstring) so `with
    connect_rw(...) as conn:` always releases the underlying connection/fd.
    """
    ensure_wal(db_path)
    conn = sqlite3.connect(str(db_path), timeout=_db_timeout_sec())
    conn.execute("PRAGMA synchronous=NORMAL;")
    conn.execute("PRAGMA foreign_keys=ON;")
    conn.execute(f"PRAGMA busy_timeout={_busy_timeout_ms()};")
    return _AutoCloseConnection(conn)  # type: ignore[return-value]


def connect_ro(db_path: str | Path, *, timeout_sec: float | None = None) -> sqlite3.Connection:
    """Short-lived read connection for GET/dashboard routes — no write txn, no WAL rewrite.

    Returns an _AutoCloseConnection proxy (see class docstring on connect_rw) so
    `with connect_ro(...) as conn:` always releases the underlying connection/fd.
    This path is hit on every GET/status API request, so an unclosed connection
    here leaks fast under normal dashboard/API polling traffic.
    """
    timeout = _db_timeout_sec() if timeout_sec is None else max(0.1, float(timeout_sec))
    path = str(db_path)
    try:
        conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=timeout)
    except sqlite3.OperationalError:
        conn = sqlite3.connect(path, timeout=timeout)
        with contextlib.suppress(sqlite3.Error):
            conn.execute("PRAGMA query_only=ON;")
    conn.execute(f"PRAGMA busy_timeout={int(timeout * 1000)};")
    return _AutoCloseConnection(conn)  # type: ignore[return-value]


@contextlib.contextmanager
def connect_managed(db_path: str | Path, *, timeout: float | None = None):
    """Drop-in replacement for bare `with sqlite3.connect(db_path) as conn:`.

    `sqlite3.Connection.__exit__` only commits/rolls back — it never closes the
    connection/fd. Call sites written as `with sqlite3.connect(...) as conn:`
    (bypassing `connect_rw`/`connect_ro`) leak one fd per call, same root cause
    as `_AutoCloseConnection` above. This preserves the exact connect() args and
    the exact commit-on-success/rollback-on-exception semantics callers already
    depend on (no pragma/WAL changes), and guarantees `.close()` runs after.
    """
    conn = sqlite3.connect(str(db_path), timeout=timeout) if timeout is not None else sqlite3.connect(str(db_path))
    try:
        with conn:
            yield conn
    finally:
        with contextlib.suppress(Exception):
            conn.close()


def run_locked_retry(
    op: Callable[[], T],
    *,
    max_attempts: int | None = None,
) -> T:
    attempts = max_attempts or _locked_retries()
    base = _base_backoff_sec()
    for i in range(attempts):
        try:
            return op()
        except sqlite3.OperationalError as exc:
            if not is_locked_error(exc) or i >= attempts - 1:
                raise
            sleep_s = min(0.6, base * (2**i)) + random.uniform(0.0, 0.02)
            time.sleep(sleep_s)
    # Defensive: loop always returns or raises above.
    return op()


@contextlib.contextmanager
def short_write_txn(db_path: str | Path):
    """Short IMMEDIATE write transaction with busy_timeout + bounded retry on connect."""

    def _open():
        conn = connect_rw(db_path)
        conn.execute("BEGIN IMMEDIATE")
        return conn

    conn = run_locked_retry(_open)
    try:
        yield conn
        conn.commit()
    except Exception:
        with contextlib.suppress(Exception):
            conn.rollback()
        raise
    finally:
        with contextlib.suppress(Exception):
            conn.close()
