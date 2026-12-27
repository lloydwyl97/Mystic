#!/usr/bin/env python3
"""Low-space physical SQLite replacement, invoked only by root maintenance.

A private Btrfs loop image is a temporary compressed staging filesystem, not
a device to format or a change to the live DB. All SQLite and gzip operations
run as the database owner. The prior verified copy survives until the exact
new conventional archive has passed integrity and gzip round-trip checks.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import pwd
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

GIB = 1024**3
BLOCK = 4 * 1024**2
PREFIX = ".rolling-physical-"
LEGACY_PREFIX = ".physical-stage-"
COPY_MAX_SECONDS = 3 * 3600
PUBLISH_MAX_SECONDS = 6 * 3600
WORKER_GRACE_SECONDS = 300


def _utc():
    return datetime.now(timezone.utc)


def _guard(directory: Path, reserve: int, deadline: float):
    if time.monotonic() > deadline:
        raise TimeoutError("compressed physical backup deadline exceeded")
    if shutil.disk_usage(directory).free < reserve + 2 * BLOCK:
        raise OSError("compressed physical backup would consume disk reserve")


def _fsync_directory(path: Path):
    fd = os.open(path, os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _atomic_json(path: Path, payload: dict):
    temp = path.with_name(path.name + ".partial")
    owned = False
    try:
        with temp.open("x", encoding="utf-8") as stream:
            owned = True
            json.dump(payload, stream, sort_keys=True, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        temp.replace(path)
        owned = False
        _fsync_directory(path.parent)
    finally:
        if owned:
            temp.unlink(missing_ok=True)


def copy_snapshot(source: Path, target: Path, outer: Path, reserve: int, *, max_seconds: float = COPY_MAX_SECONDS) -> int:
    """Copy a pinned online snapshot; check capacity on the *outer* filesystem."""
    if target.exists() or target.is_symlink():
        raise FileExistsError(target)
    deadline = time.monotonic() + max_seconds
    with closing(sqlite3.connect(source.resolve().as_uri() + "?mode=ro", uri=True, timeout=5)) as src, closing(sqlite3.connect(target, timeout=5)) as dst:
        src.execute("PRAGMA query_only=ON")
        src.execute("BEGIN")
        src.execute("SELECT name FROM sqlite_schema LIMIT 1").fetchone()
        dst.execute("PRAGMA journal_mode=DELETE")
        dst.execute("PRAGMA synchronous=FULL")
        src.backup(dst, pages=512, progress=lambda *_: _guard(outer, reserve, deadline), sleep=0.025)
        src.rollback()
    with target.open("rb") as stream:
        os.fsync(stream.fileno())
    return target.stat().st_size


def publish_snapshot(source: Path, snapshot: Path, directory: Path, stamp: str, reserve: int, *, max_seconds: float = PUBLISH_MAX_SECONDS) -> dict:
    """Integrity-check the physical file and publish its exact gzip representation."""
    deadline = time.monotonic() + max_seconds
    if not re.fullmatch(r"\d{8}T\d{6}Z", stamp):
        raise ValueError("invalid backup stamp")
    name = f"mystic_trading_{stamp}.db"
    archive = directory / (name + ".gz")
    manifest = directory / (name + ".json")
    partial = directory / (name + ".gz.partial")
    if any(p.is_symlink() for p in (archive, manifest, partial)) or partial.exists():
        raise FileExistsError("unexpected compressed backup destination")
    if manifest.exists() and not archive.is_file():
        raise FileExistsError("compressed manifest without archive")
    _guard(directory, reserve, deadline)

    def progress():
        try:
            _guard(directory, reserve, deadline)
        except (OSError, TimeoutError):
            return 1
        return 0

    with closing(sqlite3.connect(snapshot.resolve().as_uri() + "?mode=ro&immutable=1", uri=True, timeout=5)) as conn:
        conn.set_progress_handler(progress, 1_000_000)
        if conn.execute("PRAGMA integrity_check").fetchall() != [("ok",)]:
            raise OSError("physical snapshot integrity check failed")
    first = hashlib.sha256()
    second = hashlib.sha256()
    count = 0
    owned = False
    try:
        # A crash after the archive rename but before the manifest is
        # recoverable without rewriting or trusting the existing archive.
        if archive.exists():
            with snapshot.open("rb") as raw:
                while block := raw.read(BLOCK):
                    _guard(directory, reserve, deadline)
                    first.update(block)
            checked_archive = archive
        else:
            with snapshot.open("rb") as raw, partial.open("xb") as out:
                owned = True
                partial.chmod(0o600)
                with gzip.GzipFile(fileobj=out, mode="wb", compresslevel=1, mtime=0) as zipped:
                    while block := raw.read(BLOCK):
                        _guard(directory, reserve, deadline)
                        first.update(block)
                        zipped.write(block)
                out.flush()
                os.fsync(out.fileno())
            checked_archive = partial
        with gzip.open(checked_archive, "rb") as zipped:
            while block := zipped.read(BLOCK):
                _guard(directory, reserve, deadline)
                second.update(block)
                count += len(block)
        if count != snapshot.stat().st_size or first.hexdigest() != second.hexdigest():
            raise OSError("physical archive gzip round-trip mismatch")
        created = datetime.strptime(stamp, "%Y%m%dT%H%M%SZ").replace(tzinfo=timezone.utc).isoformat()
        finished = _utc().isoformat()
        record = {
            "name": name,
            "source": str(source.resolve()),
            "created_utc": created,
            "verified_utc": finished,
            "integrity": "ok",
            "sha256": first.hexdigest(),
            "bytes": count,
            "compressed": True,
            "compressed_utc": finished,
            "gz_bytes": checked_archive.stat().st_size,
            "reason": "verified_online_compressed_staging",
        }
        if manifest.exists():
            previous = json.loads(manifest.read_text())
            if any(previous.get(k) != record[k] for k in ("name", "source", "integrity", "sha256", "bytes", "gz_bytes")):
                raise OSError("existing compressed manifest does not match physical snapshot")
            record = previous
        else:
            if owned:
                partial.replace(archive)
                owned = False
                _fsync_directory(directory)
            _atomic_json(manifest, record)
        return {"status": "ok", "path": str(archive), **record}
    finally:
        if owned:
            partial.unlink(missing_ok=True)


def _command(args: list[str], **kwargs):
    return subprocess.run(args, check=True, **kwargs)


def _phase_timeout(phase: str) -> int:
    return PUBLISH_MAX_SECONDS if phase == "publish" else COPY_MAX_SECONDS


def _worker(owner: str, *args: str) -> dict:
    # The worker can neither format nor mount devices. It sees the read-only
    # live source and our purpose-created mountpoint.
    phase = "copy"
    if "--phase" in args:
        phase = args[args.index("--phase") + 1]
    timeout = _phase_timeout(phase) + WORKER_GRACE_SECONDS
    cmd = [
        "timeout",
        "--kill-after=30s",
        f"{timeout}s",
        "runuser",
        "-u",
        owner,
        "--",
        "nice",
        "-n",
        "15",
        "ionice",
        "-c2",
        "-n7",
        sys.executable,
        str(Path(__file__).resolve()),
        *args,
    ]
    done = _command(cmd, capture_output=True, text=True)
    return json.loads(done.stdout.strip().splitlines()[-1])


def _owned_stage(stage: Path) -> bool:
    return stage.is_dir() and not stage.is_symlink() and stage.stat().st_uid == 0


def image_attached(image: Path) -> bool:
    if not image.is_file() or image.is_symlink():
        return False
    try:
        done = subprocess.run(["losetup", "-j", str(image)], capture_output=True, text=True, check=False)
    except FileNotFoundError:
        return False
    return done.returncode == 0 and bool(done.stdout.strip())


def reclaim_legacy_stages(outer: Path) -> list[str]:
    """Drop abandoned pre-rolling physical stages that are no longer mounted."""
    removed: list[str] = []
    if not outer.is_dir():
        return removed
    for stage in sorted(outer.glob(LEGACY_PREFIX + "*")):
        if not stage.is_dir() or stage.is_symlink():
            continue
        if image_attached(stage / "physical.img"):
            continue
        shutil.rmtree(stage)
        removed.append(stage.name)
    return removed


def _stage_record(stage: Path) -> dict | None:
    try:
        record = json.loads((stage / "state.json").read_text())
    except (OSError, ValueError):
        return None
    return record if isinstance(record, dict) else None


def recover_stage_ownership(stage: Path) -> None:
    """Keep helper-owned stages root-owned after a permissions sweep."""
    if os.geteuid() != 0 or not stage.is_dir() or stage.is_symlink():
        return
    os.chown(stage, 0, 0)
    stage.chmod(0o711)
    for child in stage.iterdir():
        if child.is_symlink() or child.name == "mount":
            continue
        os.chown(child, 0, 0)


def select_resume_stage(outer: Path, source: Path) -> Path | None:
    """Reuse one valid stage and discard extra incomplete leftovers."""
    stages = sorted(p for p in outer.glob(PREFIX + "*") if p.is_dir() and not p.is_symlink())
    source_name = str(source.resolve())
    for stage in stages:
        record = _stage_record(stage)
        if record and record.get("source") == source_name:
            recover_stage_ownership(stage)
    owned = [p for p in stages if _owned_stage(p)]
    if not owned:
        if stages:
            raise RuntimeError("unrecognized compressed stage retained for review")
        return None
    completed = [p for p in owned if (_stage_record(p) or {}).get("copied")]
    incomplete = [p for p in owned if p not in completed]
    if len(completed) > 1:
        raise RuntimeError("multiple compressed backup stages need operator review")
    keep = completed[0] if completed else max(incomplete, key=lambda p: p.stat().st_mtime)
    for stage in incomplete:
        if stage == keep:
            continue
        if image_attached(stage / "physical.img"):
            raise RuntimeError("incomplete stage is still attached")
        shutil.rmtree(stage)
    return keep


def staged_backup(source: Path, directory: Path, owner: str, reserve: int) -> dict:
    """Run in a private mount namespace, reusing a completed copy after failure."""
    if os.geteuid() != 0:
        raise PermissionError("compressed staging requires root maintenance")
    if not source.is_file() or source.is_symlink() or directory.is_symlink():
        raise ValueError("invalid source or backup directory")
    directory.mkdir(parents=True, exist_ok=True)
    uid, gid = pwd.getpwnam(owner).pw_uid, pwd.getpwnam(owner).pw_gid
    outer = directory.parent
    reclaim_legacy_stages(outer)
    _guard(outer, reserve, time.monotonic() + PUBLISH_MAX_SECONDS)
    resume = select_resume_stage(outer, source)
    existing = resume is not None
    stage = resume if existing else Path(tempfile.mkdtemp(prefix=PREFIX, dir=outer))
    stage.chmod(0o711)  # Traversal for the unprivileged snapshot worker only.
    image, mountpoint, state = stage / "physical.img", stage / "mount", stage / "state.json"
    if existing:
        if any(p.is_symlink() for p in (image, mountpoint, state)):
            raise ValueError("unexpected stage symlink")
        if not state.is_file() or state.stat().st_uid != 0:
            raise RuntimeError("unrecognized compressed stage retained for review")
        record = json.loads(state.read_text())
        if record["source"] != str(source.resolve()):
            raise ValueError("compressed stage belongs to another source")
    else:
        stamp = _utc().strftime("%Y%m%dT%H%M%SZ")
        record = {"source": str(source.resolve()), "stamp": stamp, "copied": False}
        _atomic_json(state, record)
    stamp = record["stamp"]
    if not re.fullmatch(r"\d{8}T\d{6}Z", stamp):
        raise ValueError("invalid stage stamp")
    # No existing device or user file is formatted: the helper owns this file.
    if not record["copied"]:
        if image.exists():
            if image.is_symlink() or image.stat().st_uid != 0:
                raise ValueError("unexpected staging image")
            attached = subprocess.run(["losetup", "-j", str(image)], capture_output=True, text=True, check=True)
            if attached.stdout.strip():
                raise RuntimeError("incomplete stage is still attached")
            image.unlink()  # Only our incomplete temporary image, never a backup.
        mountpoint.mkdir(mode=0o700, exist_ok=True)
        with image.open("xb") as stream:
            image.chmod(0o600)
            logical_size = max(512 * 1024**2, int((source.stat().st_size + 512 * 1024**2) * 1.4))
            stream.truncate(logical_size)
        _command(["mkfs.btrfs", "-q", "-d", "single", "-m", "single", str(image)], capture_output=True, text=True)
        _command(["mount", "-o", "loop,compress-force=zstd:1,nosuid,nodev,noexec", str(image), str(mountpoint)])
        try:
            os.chown(mountpoint, uid, gid)
            mountpoint.chmod(0o700)
            output = _worker(owner, "--phase", "copy", "--source", str(source), "--snapshot", str(mountpoint / "snapshot.db"), "--directory", str(outer), "--reserve", str(reserve))
            record["bytes"] = int(output["bytes"])
        finally:
            _command(["umount", str(mountpoint)])
        with image.open("rb") as stream:
            os.fsync(stream.fileno())
        record["copied"] = True
        _atomic_json(state, record)
    if not image.is_file() or image.is_symlink() or image.stat().st_uid != 0:
        raise ValueError("invalid completed physical stage")
    if subprocess.run(["losetup", "-j", str(image)], capture_output=True, text=True, check=True).stdout.strip():
        raise RuntimeError("completed stage is still attached")
    # Recover only our own uniquely named partial from a killed publication,
    # under the caller's exclusive maintenance lock.
    for partial in (directory / f"mystic_trading_{stamp}.db.gz.partial", directory / f"mystic_trading_{stamp}.db.json.partial"):
        if partial.exists() or partial.is_symlink():
            if partial.is_symlink() or not partial.is_file() or partial.stat().st_uid != uid:
                raise RuntimeError("unexpected publication partial retained for review")
            # An open descriptor from an interrupted worker is not safe to remove.
            target = partial.stat()
            for fd in Path("/proc").glob("[0-9]*/fd/[0-9]*"):
                try:
                    opened = fd.stat()
                except (FileNotFoundError, ProcessLookupError, PermissionError):
                    continue
                if (opened.st_dev, opened.st_ino) == (target.st_dev, target.st_ino):
                    raise RuntimeError("publication partial is still open")
            partial.unlink()
    _command(["mount", "-o", "ro,loop,nosuid,nodev,noexec", str(image), str(mountpoint)])
    try:
        snapshot = mountpoint / "snapshot.db"
        if snapshot.stat().st_size != record["bytes"]:
            raise OSError("completed physical stage size mismatch")
        result = _worker(owner, "--phase", "publish", "--source", str(source), "--snapshot", str(snapshot), "--stamp", stamp, "--directory", str(directory), "--reserve", str(reserve))
        if result.get("status") != "ok":
            raise OSError(str(result))
    finally:
        _command(["umount", str(mountpoint)])
    # Only after conventional verified publication and successful unmount.
    shutil.rmtree(stage)
    _fsync_directory(outer)
    return result


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--reserve", type=int, required=True)
    parser.add_argument("--owner", default="mystic")
    parser.add_argument("--phase", choices=("stage", "copy", "publish"), default="stage")
    parser.add_argument("--snapshot", type=Path)
    parser.add_argument("--stamp")
    args = parser.parse_args()
    try:
        if args.phase == "copy":
            result = {"status": "ok", "bytes": copy_snapshot(args.source, args.snapshot, args.directory, args.reserve)}
        elif args.phase == "publish":
            result = publish_snapshot(args.source, args.snapshot, args.directory, args.stamp, args.reserve)
        else:
            result = staged_backup(args.source, args.directory, args.owner, args.reserve)
    except Exception as exc:
        result = {"status": "error", "error": str(exc)[:400]}
    print(json.dumps(result))
    return 0 if result.get("status") == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
