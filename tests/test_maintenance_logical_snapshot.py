import gzip
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from backend.services.maintenance_logical_snapshot import capture, restore_to_new_file, scheduled_fallback

NOW = datetime(2026, 12, 25, tzinfo=timezone.utc)


def _database(path):
    with sqlite3.connect(path) as c:
        c.execute("PRAGMA user_version=7")
        c.execute("PRAGMA application_id=12345")
        c.execute('CREATE TABLE "quotes" (symbol TEXT, raw BLOB, amount REAL)')
        c.execute("INSERT INTO quotes(rowid,symbol,raw,amount) VALUES (10,?,?,?)", ("BTC\x00USDT", b"\x00\x01", 1.25))
        c.execute("INSERT INTO quotes(rowid,symbol,raw,amount) VALUES (99,?,?,?)", ("ETH", b"\xff", float("inf")))
        c.execute("CREATE TABLE ledger(id INTEGER PRIMARY KEY AUTOINCREMENT, amount INT)")
        c.execute("INSERT INTO ledger(id,amount) VALUES(55,2)")
        c.execute("DELETE FROM ledger WHERE id=55")
        c.execute("CREATE TABLE strict_key (key TEXT PRIMARY KEY, val INTEGER) WITHOUT ROWID")
        c.execute("INSERT INTO strict_key VALUES('a',7)")
        c.execute("CREATE INDEX symbol_idx ON quotes(symbol)")


def test_logical_snapshot_preserves_rows_types_hidden_rowids_and_sequence(tmp_path):
    db = tmp_path / "original.db"
    _database(db)
    result = capture(db, tmp_path / "logical", now=NOW, reserve=0, source_reserve=0)
    assert result["status"] == "supplemental_captured"
    assert result["restore_verified"] is False
    archive = Path(result["path"])
    target = tmp_path / "restored.db"
    assert restore_to_new_file(archive, target, reserve=0)["status"] == "restore_verified"
    with sqlite3.connect(db) as source, sqlite3.connect(target) as restored:
        for query in ("SELECT rowid,* FROM quotes", "SELECT * FROM sqlite_sequence", "SELECT * FROM strict_key", "PRAGMA user_version", "PRAGMA application_id"):
            assert source.execute(query).fetchall() == restored.execute(query).fetchall()
    with pytest.raises(FileExistsError):
        restore_to_new_file(archive, target, reserve=0)


def test_backup_dry_run_and_attempt_cadence(tmp_path):
    db = tmp_path / "original.db"
    _database(db)
    folder = tmp_path / "logical"
    args = {"cadence_hours": 24, "reserve": 0, "source_reserve": 0}
    assert scheduled_fallback(db, folder, now=NOW, dry_run=True, **args)["status"] == "supplemental_dry_run"
    assert not folder.exists()
    result = scheduled_fallback(db, folder, now=NOW, dry_run=False, **args)
    assert result["status"] == "supplemental_captured"
    later = scheduled_fallback(db, folder, now=NOW + timedelta(hours=1), dry_run=False, **args)
    assert later["status"] == "supplemental_not_due"
    assert len(list(folder.glob("*.sql.gz"))) == 1


def test_tampered_stream_cannot_overwrite_or_publish_restore(tmp_path):
    db = tmp_path / "original.db"
    _database(db)
    result = capture(db, tmp_path / "logical", now=NOW, reserve=0, source_reserve=0)
    assert result["status"] == "supplemental_captured"
    archive = Path(result["path"])
    with gzip.open(archive, "wb") as stream:
        stream.write(b"ATTACH DATABASE '/other.db' AS outside;\n")
    dest = tmp_path / "new.db"
    with pytest.raises(OSError, match="round-trip mismatch"):
        restore_to_new_file(archive, dest, reserve=0)
    assert not dest.exists()
    assert not dest.with_name(dest.name + ".partial").exists()


def test_inadequate_reserve_never_publishes_backup(tmp_path):
    db = tmp_path / "original.db"
    _database(db)
    directory = tmp_path / "logical"
    result = capture(db, directory, now=NOW, reserve=10**20, source_reserve=0)
    assert result["status"] == "supplemental_failed"
    assert not list(directory.glob("*.sql.gz"))
    assert not list(directory.glob("*.partial"))
