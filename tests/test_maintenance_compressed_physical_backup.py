"""Prove the full compressed physical backup worker without privileged mounts."""

import gzip
import hashlib
import json
import shutil
import sqlite3
from pathlib import Path

import pytest

from scripts import mystic_compressed_physical_backup as physical

STAMP = "20261225T185320Z"


@pytest.fixture
def snapshot(tmp_path):
    source = tmp_path / "live.db"
    with sqlite3.connect(source) as conn:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("CREATE TABLE evidence (id INTEGER PRIMARY KEY, value BLOB)")
        conn.executemany("INSERT INTO evidence(value) VALUES (?)", [(bytes([i]) * 2048,) for i in range(20)])
    target = tmp_path / "snapshot.db"
    assert physical.copy_snapshot(source, target, tmp_path, 0) == target.stat().st_size
    directory = tmp_path / "backups"
    directory.mkdir()
    return source, target, directory


def test_physical_gzip_can_restore_exact_sqlite(snapshot):
    source, target, directory = snapshot
    result = physical.publish_snapshot(source, target, directory, STAMP, 0)
    assert result["status"] == "ok"
    archive = Path(result["path"])
    manifest = json.loads((directory / f"mystic_trading_{STAMP}.db.json").read_text())
    restored = directory / "restored.db"
    with gzip.open(archive, "rb") as zipped, restored.open("wb") as raw:
        shutil.copyfileobj(zipped, raw)
    assert manifest["integrity"] == "ok"
    assert manifest["sha256"] == hashlib.sha256(target.read_bytes()).hexdigest() == hashlib.sha256(restored.read_bytes()).hexdigest()
    assert manifest["gz_bytes"] == archive.stat().st_size
    with sqlite3.connect(restored) as conn:
        assert conn.execute("PRAGMA integrity_check").fetchall() == [("ok",)]
        assert conn.execute("SELECT count(*), sum(length(value)) FROM evidence").fetchone() == (20, 40960)


def test_failed_publish_preserves_previous_backup(snapshot):
    source, target, directory = snapshot
    previous = directory / "mystic_trading_20261220T040637Z.db.gz"
    previous.write_bytes(b"existing verified backup")
    with pytest.raises(OSError, match="disk reserve"):
        physical.publish_snapshot(source, target, directory, STAMP, 10**20)
    assert previous.read_bytes() == b"existing verified backup"
    assert list(directory.iterdir()) == [previous]


def test_archive_rename_recovery_rechecks_exact_content(snapshot):
    source, target, directory = snapshot
    original = physical.publish_snapshot(source, target, directory, STAMP, 0)
    manifest = directory / f"mystic_trading_{STAMP}.db.json"
    manifest.unlink()
    repaired = physical.publish_snapshot(source, target, directory, STAMP, 0)
    assert repaired["sha256"] == original["sha256"]
    assert manifest.is_file()
    assert physical.publish_snapshot(source, target, directory, STAMP, 0)["sha256"] == original["sha256"]


def test_existing_wrong_archive_is_never_overwritten(snapshot):
    source, target, directory = snapshot
    archive = directory / f"mystic_trading_{STAMP}.db.gz"
    archive.write_bytes(gzip.compress(b"not the snapshot"))
    wrong = archive.read_bytes()
    with pytest.raises(OSError, match="round-trip"):
        physical.publish_snapshot(source, target, directory, STAMP, 0)
    assert archive.read_bytes() == wrong
    assert not (directory / f"mystic_trading_{STAMP}.db.json").exists()


def test_publish_deadline_covers_a_large_database_pass():
    assert physical.PUBLISH_MAX_SECONDS >= 6 * 3600
    assert physical.COPY_MAX_SECONDS >= 3 * 3600
    assert physical._phase_timeout("publish") > 3000


def test_legacy_physical_stage_is_reclaimed_when_unattached(tmp_path, monkeypatch):
    leftover = tmp_path / ".physical-stage-20261225T185320Z.opSEwD"
    leftover.mkdir()
    (leftover / "physical.img").write_bytes(b"abandoned")
    monkeypatch.setattr(physical, "image_attached", lambda _image: False)
    assert physical.reclaim_legacy_stages(tmp_path) == [leftover.name]
    assert not leftover.exists()


def test_resume_keeps_completed_stage_and_drops_incomplete_extras(tmp_path, monkeypatch):
    source = tmp_path / "live.db"
    source.write_bytes(b"sqlite")
    completed = tmp_path / ".rolling-physical-keep"
    extra = tmp_path / ".rolling-physical-extra"
    for stage, copied in ((completed, True), (extra, False)):
        stage.mkdir()
        (stage / "state.json").write_text(json.dumps({"source": str(source.resolve()), "stamp": STAMP, "copied": copied}))
    monkeypatch.setattr(physical, "recover_stage_ownership", lambda _stage: None)
    monkeypatch.setattr(physical, "_owned_stage", lambda _stage: True)
    monkeypatch.setattr(physical, "image_attached", lambda _image: False)
    assert physical.select_resume_stage(tmp_path, source) == completed
    assert completed.exists()
    assert not extra.exists()
