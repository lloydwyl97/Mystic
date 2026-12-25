"""Bounded supplemental logical backup when a full SQLite copy cannot fit.

A logical archive is never a verified physical restore point. Capture uses a
pinned read-only snapshot and verifies the resulting gzip stream; restoration
is a separate operation into a new database, with integrity and row-count
checks. No live database writes, old backup deletion, or reboot authority.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import math
import os
import shutil
import sqlite3
import time
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

UTC = timezone.utc
FORMAT = "mystic_logical_sql_v1"
CHUNK = 1024 * 1024
MAX_SECONDS = 1800.0


def _identifier(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def _literal(kind: bytes, value) -> str:
    if kind == b"null":
        return "NULL"
    if kind == b"integer":
        return str(value)
    if kind == b"real":
        if math.isnan(value):
            raise ValueError("unsupported NaN REAL")
        if math.isinf(value):
            return "9e999" if value > 0 else "-9e999"
        return repr(value)
    if kind in (b"text", b"blob") and isinstance(value, bytes):
        literal = "X'" + value.hex() + "'"
        # Unlike SQLite quote()/iterdump, this preserves embedded NUL and
        # exact UTF-8 TEXT bytes, independently from BLOB storage class.
        return f"CAST({literal} AS TEXT)" if kind == b"text" else literal
    raise ValueError("unsupported SQLite storage class")


def _inventory(conn: sqlite3.Connection) -> tuple[list[tuple], list[str]]:
    objects = conn.execute("SELECT type,name,sql FROM sqlite_schema WHERE sql IS NOT NULL ORDER BY rowid").fetchall()
    table_list = {r[1]: r for r in conn.execute("PRAGMA main.table_list")}
    tables, trailing = [], []
    for kind, name, sql in objects:
        if kind != "table":
            if kind not in ("index", "view", "trigger") or name.startswith("sqlite_"):
                raise ValueError(f"unsupported schema object {name}")
            trailing.append(sql)
            continue
        if name.startswith("sqlite_") and name != "sqlite_sequence":
            raise ValueError(f"unsupported internal table {name}")
        table = table_list.get(name)
        if table is None or table[2] != "table":
            raise ValueError(f"unsupported virtual/shadow table {name}")
        cols = conn.execute("SELECT * FROM pragma_table_xinfo(?)", (name,)).fetchall()
        if not cols or any(col[6] != 0 for col in cols):
            raise ValueError(f"unsupported generated/hidden columns in {name}")
        names = [col[1] for col in cols]
        # Preserve implicit rowids unless an INTEGER PRIMARY KEY already
        # aliases it. A rowid table with all aliases shadowed is not silently
        # accepted as a complete logical snapshot.
        if not table[4]:  # WITHOUT ROWID flag
            pk = [col for col in cols if col[5]]
            pk_index = any(r[3] == "pk" for r in conn.execute("SELECT * FROM pragma_index_list(?)", (name,)))
            aliases_rowid = len(pk) == 1 and pk[0][2].upper() == "INTEGER" and not pk_index
            if not aliases_rowid:
                lower = {col.lower() for col in names}
                alias = next((x for x in ("rowid", "_rowid_", "oid") if x not in lower), None)
                if alias is None:
                    raise ValueError(f"inaccessible implicit rowid in {name}")
                names.insert(0, alias)
        tables.append((name, sql, names))
    # AUTOINCREMENT creates sqlite_sequence when ordinary tables are created.
    tables.sort(key=lambda row: row[0] == "sqlite_sequence")
    return tables, trailing


def _atomic_json(path: Path, payload: dict) -> None:
    tmp = path.with_name(path.name + ".partial")
    owned = False
    try:
        with open(tmp, "x", encoding="utf-8") as out:
            owned = True
            tmp.chmod(0o600)
            json.dump(payload, out, sort_keys=True, indent=2, allow_nan=False)
            out.flush()
            os.fsync(out.fileno())
        tmp.replace(path)
        owned = False
        fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    finally:
        if owned:
            tmp.unlink(missing_ok=True)


def _stream_check(path: Path, digest: str, size: int, guard) -> None:
    check = hashlib.sha256()
    count = 0
    with gzip.open(path, "rb") as source:
        while block := source.read(CHUNK):
            guard()
            check.update(block)
            count += len(block)
    if count != size or check.hexdigest() != digest:
        raise OSError("logical backup gzip round-trip mismatch")


def capture(db: Path, directory: Path, *, now: datetime, reserve: int, source_reserve: int, max_seconds: float = MAX_SECONDS) -> dict:
    """Capture without touching any existing physical or logical restore point."""
    if now.tzinfo is None or max_seconds <= 0:
        raise ValueError("invalid snapshot clock or deadline")
    start = time.monotonic()
    stamp = now.astimezone(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    final = directory / f"mystic_logical_{stamp}.sql.gz"
    partial = final.with_name(final.name + ".partial")
    manifest_path = final.with_name(final.name + ".json")
    digest = hashlib.sha256()
    size = 0
    counts = {}
    last_check = 0.0
    last_checked_size = 0
    owned_partial = False

    def guard(*, force=True):
        nonlocal last_check, last_checked_size
        elapsed = time.monotonic()
        if elapsed - start > max_seconds:
            raise TimeoutError("logical backup deadline exceeded")
        if force or elapsed - last_check >= 1.0 or size - last_checked_size >= CHUNK:
            if shutil.disk_usage(directory).free < reserve + 2 * CHUNK:
                raise OSError("logical backup would consume storage reserve")
            if shutil.disk_usage(db.parent).free < source_reserve + 2 * CHUNK:
                raise OSError("pinned source WAL would consume storage reserve")
            last_check = elapsed
            last_checked_size = size

    def progress():
        try:
            guard(force=False)
        except (OSError, TimeoutError):
            return 1
        return 0

    try:
        if directory.is_symlink():
            raise ValueError("logical snapshot directory must not be a symlink")
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        if final.exists() or manifest_path.exists():
            raise FileExistsError("logical snapshot target already exists")
        guard()
        with closing(sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True, timeout=5)) as conn:
            conn.execute("PRAGMA query_only=ON")
            conn.set_progress_handler(progress, 50_000)
            conn.execute("BEGIN")
            conn.execute("SELECT name FROM sqlite_schema LIMIT 1").fetchone()
            encoding = conn.execute("PRAGMA encoding").fetchone()[0]
            if encoding.upper() != "UTF-8":
                raise ValueError("logical exporter supports UTF-8 SQLite snapshots only")
            tables, trailing = _inventory(conn)
            user_version = conn.execute("PRAGMA user_version").fetchone()[0]
            application_id = conn.execute("PRAGMA application_id").fetchone()[0]
            source_database_bytes = conn.execute("PRAGMA page_count").fetchone()[0] * conn.execute("PRAGMA page_size").fetchone()[0]
            integrity = list(conn.execute("PRAGMA integrity_check"))
            if integrity != [("ok",)]:
                raise ValueError("pinned source integrity check failed")
            conn.text_factory = bytes
            with open(partial, "xb") as raw:
                owned_partial = True
                partial.chmod(0o600)
                with gzip.GzipFile(fileobj=raw, mode="wb", compresslevel=6, mtime=0) as zipped:

                    def emit(statement: str):
                        nonlocal size
                        data = (statement.rstrip() + ";\n").encode("utf-8")
                        for offset in range(0, len(data), CHUNK):
                            guard(force=False)
                            block = data[offset : offset + CHUNK]
                            zipped.write(block)
                            digest.update(block)
                            size += len(block)

                    emit("PRAGMA foreign_keys=OFF")
                    emit("PRAGMA encoding='UTF-8'")
                    emit(f"PRAGMA user_version={user_version}")
                    emit(f"PRAGMA application_id={application_id}")
                    emit("BEGIN TRANSACTION")
                    for name, sql, _ in tables:
                        if name != "sqlite_sequence":
                            emit(sql.rstrip().removesuffix(";"))
                    for name, _, columns in tables:
                        qname = _identifier(name)
                        cols = [_identifier(col) for col in columns]
                        if name == "sqlite_sequence":
                            emit("DELETE FROM sqlite_sequence")
                        projection = ",".join(f"typeof({col}),{col}" for col in cols)
                        prefix = f"INSERT INTO {qname} ({','.join(cols)}) VALUES ("
                        count = 0
                        for row in conn.execute(f"SELECT {projection} FROM {qname}"):
                            values = ",".join(_literal(row[i], row[i + 1]) for i in range(0, len(row), 2))
                            emit(prefix + values + ")")
                            count += 1
                        counts[name] = count
                    for sql in trailing:
                        emit(sql.rstrip().removesuffix(";"))
                    emit("COMMIT")
                raw.flush()
                os.fsync(raw.fileno())
            conn.rollback()
        # Release the source snapshot before reading the compressed artifact.
        _stream_check(partial, digest.hexdigest(), size, guard)
        guard()
        manifest = {
            "format": FORMAT,
            "name": final.name,
            "source": str(db),
            "created_utc": now.astimezone(UTC).isoformat(),
            "source_integrity": "ok",
            "stream_roundtrip_verified": True,
            "restore_verified": False,
            "sha256_uncompressed": digest.hexdigest(),
            "uncompressed_bytes": size,
            "compressed_bytes": partial.stat().st_size,
            "tables": counts,
            "encoding": encoding,
            "user_version": user_version,
            "application_id": application_id,
            "source_database_bytes": source_database_bytes,
        }
        # Never overwrite an older successful artifact. Manifest publication
        # happens after the data; an orphan stream is not a verified backup.
        os.link(partial, final)
        partial.unlink()
        owned_partial = False
        _atomic_json(manifest_path, manifest)
        return {
            "status": "supplemental_captured",
            "path": str(final),
            "manifest": str(manifest_path),
            "bytes": manifest["compressed_bytes"],
            "source_integrity": "ok",
            "stream_roundtrip_verified": True,
            "restore_verified": False,
            "table_count": len(counts),
        }
    except (OSError, ValueError, sqlite3.Error, TimeoutError) as exc:
        return {"status": "supplemental_failed", "error": str(exc)[:250], "restore_verified": False}
    finally:
        if owned_partial:
            partial.unlink(missing_ok=True)


def restore_to_new_file(archive: Path, destination: Path, *, reserve: int = 2 * 1024**3) -> dict:
    """Restore only into a new file, never over a live or existing backup.

    Call only with adequate destination space. Source gzip hash is verified
    before the new SQLite file is published; row counts and integrity must pass.
    This function is deliberately not called by the hourly scheduler.
    """
    manifest_path = archive.with_name(archive.name + ".json")
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("format") != FORMAT or not manifest.get("stream_roundtrip_verified") or manifest.get("name") != archive.name:
        raise ValueError("unsupported or unverified logical snapshot stream")
    partial = destination.with_name(destination.name + ".partial")
    if destination.exists() or partial.exists() or destination.is_symlink() or partial.is_symlink():
        raise FileExistsError("restore destination must be new")
    if reserve < 0 or shutil.disk_usage(destination.parent).free < int(manifest["source_database_bytes"] * 1.25) + reserve:
        raise OSError("insufficient destination space for a separate restore")

    def guard():
        if shutil.disk_usage(destination.parent).free < reserve + 2 * CHUNK:
            raise OSError("restore would consume storage reserve")

    _stream_check(archive, manifest["sha256_uncompressed"], manifest["uncompressed_bytes"], guard)
    digest = hashlib.sha256()
    size = 0
    # Database file created exclusively; source is never used as destination.
    fd = os.open(partial, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    os.close(fd)
    try:
        with closing(sqlite3.connect(partial, isolation_level=None)) as conn, gzip.open(archive, "rb") as source:
            # The logical dump must never attach another file, even when a
            # purported archive contains a changed statement.
            conn.set_authorizer(lambda action, *_: sqlite3.SQLITE_DENY if action in (sqlite3.SQLITE_ATTACH, sqlite3.SQLITE_DETACH) else sqlite3.SQLITE_OK)
            statement = ""
            checked_size = 0
            for line in source:
                digest.update(line)
                size += len(line)
                if size - checked_size >= CHUNK:
                    guard()
                    checked_size = size
                statement += line.decode("utf-8")
                if sqlite3.complete_statement(statement):
                    conn.execute(statement)
                    statement = ""
            if statement.strip() or conn.in_transaction:
                raise ValueError("incomplete SQL snapshot")
            if size != manifest["uncompressed_bytes"] or digest.hexdigest() != manifest["sha256_uncompressed"]:
                raise ValueError("restore stream checksum mismatch")
            if list(conn.execute("PRAGMA integrity_check")) != [("ok",)]:
                raise ValueError("restored database integrity check failed")
            for table, expected in manifest["tables"].items():
                if conn.execute(f"SELECT count(*) FROM {_identifier(table)}").fetchone()[0] != expected:
                    raise ValueError(f"restored row count differs: {table}")
            if (
                conn.execute("PRAGMA user_version").fetchone()[0] != manifest["user_version"]
                or conn.execute("PRAGMA application_id").fetchone()[0] != manifest["application_id"]
                or conn.execute("PRAGMA encoding").fetchone()[0] != manifest["encoding"]
            ):
                raise ValueError("restored database metadata differs")
            conn.execute("PRAGMA journal_mode=DELETE")
        with open(partial, "rb") as out:
            os.fsync(out.fileno())
        os.link(partial, destination)
        return {"status": "restore_verified", "path": str(destination), "tables": len(manifest["tables"])}
    finally:
        partial.unlink(missing_ok=True)
        for suffix in ("-journal", "-wal", "-shm"):
            Path(str(partial) + suffix).unlink(missing_ok=True)


def scheduled_fallback(db: Path, directory: Path, *, now: datetime, cadence_hours: float, reserve: int, source_reserve: int, dry_run: bool) -> dict:
    """Respect existing backup cadence, including unsuccessful attempts."""
    if directory.is_symlink():
        return {"status": "supplemental_failed", "error": "logical snapshot directory is a symlink"}
    state = directory / "last_attempt.json"
    if state.exists():
        try:
            previous = json.loads(state.read_text())
            attempted = datetime.fromisoformat(previous["attempted_utc"])
            if attempted.tzinfo is not None and 0 <= (now - attempted).total_seconds() < cadence_hours * 3600:
                return {"status": "supplemental_not_due", "previous": previous.get("result")}
        except (OSError, ValueError, KeyError, TypeError):
            return {"status": "supplemental_failed", "error": "unreadable attempt state"}
    # Do not try repeatedly when physical free space cannot even support a
    # bounded stream. Dry run neither creates directories nor writes a marker.
    if not directory.parent.is_dir():
        return {"status": "supplemental_unavailable", "reason": "backup parent unavailable"}
    if shutil.disk_usage(directory.parent).free < reserve + 2 * CHUNK:
        return {"status": "supplemental_unavailable", "reason": "storage reserve"}
    if dry_run:
        return {"status": "supplemental_dry_run", "restore_verified": False}
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    marker = {"attempted_utc": now.isoformat(), "result": {"status": "supplemental_started"}}
    _atomic_json(state, marker)
    result = capture(db, directory, now=now, reserve=reserve, source_reserve=source_reserve)
    _atomic_json(state, {**marker, "result": result})
    return result
