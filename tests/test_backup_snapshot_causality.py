"""A WAL writer must not move a backup off its initially pinned snapshot."""

import sqlite3
from contextlib import closing
from datetime import datetime, timezone

from backend.services import mystic_maintenance as maintenance


def test_backup_pins_snapshot_while_source_keeps_writing(tmp_path, monkeypatch):
    source, dest = tmp_path / "active.db", tmp_path / "backup.db"
    with closing(sqlite3.connect(source)) as writer:
        writer.execute("PRAGMA journal_mode=WAL")
        writer.execute("CREATE TABLE observations(value INTEGER, payload BLOB)")
        writer.executemany("INSERT INTO observations VALUES(?, zeroblob(4096))", [(i,) for i in range(600)])
        writer.commit()
        normal_usage = maintenance.shutil.disk_usage
        after_first_page = False

        def write_during_copy(path):
            nonlocal after_first_page
            if not after_first_page:
                writer.execute("INSERT INTO observations VALUES(600, zeroblob(4096))")
                writer.commit()
                after_first_page = True
            return normal_usage(path)

        monkeypatch.setattr(maintenance.shutil, "disk_usage", write_during_copy)
        result = maintenance._write_verified_snapshot(
            source,
            dest,
            owner="",
            reason="causal_test",
            ts=datetime.now(timezone.utc),
            reserve_bytes=0,
        )
        assert result["status"] == "ok"
        assert after_first_page and writer.execute("SELECT count(*) FROM observations").fetchone()[0] == 601
        with closing(sqlite3.connect(dest)) as copied:
            assert copied.execute("SELECT count(*) FROM observations").fetchone()[0] == 600
