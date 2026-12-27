"""Production infrastructure maintenance: disk guard, backups, temp/log retention, WAL
hygiene and the safe-reboot gate.

Infrastructure only. Nothing here reads or changes strategy, entry/exit logic, sizing,
capital sleeves, ownership, accounting or breakers. The only writes to the live database
are the existing ``sqlite_large_table_retention`` policies (aggressive disk mode only) and a
PASSIVE WAL checkpoint. VACUUM is never run.

Safety invariants:
  * deletions are limited to catalog backups and to old database copies under the backups
    root. Other unknown files are reported, never removed
  * the live DB, the newest verified backup, one older verified fallback, pinned backups
    and any file open by a process are never deleted
  * an unverified backup older than the weekly horizon is not kept forever once two
    verified restore points exist
  * a held deploy lock turns every run into measure-only
  * one run at a time (flock); ``dry_run`` performs no filesystem or database mutation
"""

from __future__ import annotations

import contextlib
import fcntl
import fnmatch
import gzip
import hashlib
import json
import logging
import os
import pwd
import re
import shutil
import sqlite3
import subprocess
import sys
import time
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

logger = logging.getLogger("mystic.maintenance")

GIB = 1024**3


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, str(default)) or default)
    except ValueError:
        return default


def _env_int(name: str, default: int) -> int:
    return int(_env_float(name, default))


@dataclass
class MaintConfig:
    repo: Path = Path(os.getenv("MYSTIC_REPO", "/home/mystic/mystic"))
    home: Path = Path(os.getenv("MYSTIC_HOME", "/home/mystic"))
    tmp_dir: Path = Path(os.getenv("MAINT_TMP_DIR", "/tmp"))
    lock_path: Path = Path(os.getenv("MAINT_LOCK_PATH", "/run/mystic/maintenance_job.lock"))
    deploy_locks: tuple[Path, ...] = (
        Path(os.getenv("MYSTIC_DEPLOY_LOCK", "/run/mystic/deploy.lock")),
        Path(os.getenv("MYSTIC_MAINTENANCE_LOCK", "/tmp/mystic_maintenance.lock")),
    )
    reboot_flag: Path = Path(os.getenv("MAINT_REBOOT_FLAG", "/var/run/reboot-required"))
    owner: str = os.getenv("MAINT_OWNER", "mystic")
    status_url: str = os.getenv("MAINT_STATUS_URL", "http://127.0.0.1:8000/api/portfolio-engine/status")
    task_health_url: str = os.getenv("MAINT_TASK_HEALTH_URL", "http://127.0.0.1:8000/api/system/task-health")
    # Owner-selected rolling replacement: keep one verified generation per
    # database. The next one must be verified before retiring its predecessor.
    single_verified_backup: bool = os.getenv("MAINT_SINGLE_VERIFIED_BACKUP", "true").strip().lower() in {"1", "true", "yes"}
    # The older generation policy remains available when explicitly configured.
    backup_interval_hours: float = _env_float("MAINT_BACKUP_INTERVAL_HOURS", 24)
    keep_hourly: int = _env_int("MAINT_BACKUP_KEEP_HOURLY", 24)
    keep_daily: int = _env_int("MAINT_BACKUP_KEEP_DAILY", 3)
    keep_weekly: int = _env_int("MAINT_BACKUP_KEEP_WEEKLY", 2)
    aggressive_keep_daily: int = _env_int("MAINT_BACKUP_AGGRESSIVE_KEEP_DAILY", 1)
    aggressive_keep_weekly: int = _env_int("MAINT_BACKUP_AGGRESSIVE_KEEP_WEEKLY", 0)
    backup_free_reserve_bytes: int = int(_env_float("MAINT_BACKUP_FREE_RESERVE_GB", 2.0) * GIB)
    reboot_backup_max_age_min: float = _env_float("MAINT_REBOOT_BACKUP_MAX_AGE_MIN", 60)
    reboot_drain_sec: float = _env_float("MAINT_REBOOT_DRAIN_SEC", 15)
    temp_age_hours: float = _env_float("MAINT_TEMP_AGE_HOURS", 24)
    aggressive_temp_age_hours: float = _env_float("MAINT_AGGRESSIVE_TEMP_AGE_HOURS", 2)
    log_snapshot_compress_hours: float = _env_float("MAINT_LOG_SNAPSHOT_COMPRESS_HOURS", 24)
    log_snapshot_keep_days: float = _env_float("MAINT_LOG_SNAPSHOT_KEEP_DAYS", 14)
    aggressive_log_snapshot_keep_days: float = _env_float("MAINT_AGGRESSIVE_LOG_SNAPSHOT_KEEP_DAYS", 3)
    stale_log_days: float = _env_float("MAINT_STALE_LOG_DAYS", 14)
    normal_pct: float = _env_float("MAINT_DISK_NORMAL_PCT", 75)
    aggressive_pct: float = _env_float("MAINT_DISK_AGGRESSIVE_PCT", 85)
    critical_pct: float = _env_float("MAINT_DISK_CRITICAL_PCT", 92)
    wal_checkpoint_bytes: int = int(_env_float("MAINT_WAL_CHECKPOINT_MB", 256) * 1024**2)
    post_reboot_timeout_sec: float = _env_float("MAINT_POST_REBOOT_TIMEOUT_SEC", 900)
    core_process_patterns: tuple[str, ...] = (
        "venv/bin/python -m uvicorn backend.main:app",
        "start_live_market_data.py",
        "start_ai_signal_generator.py",
        "start_portfolio_engine_integration.py",
        "start_ai_market_context.py",
        "start_ai_learning.py",
    )

    @property
    def live_db(self) -> Path:
        return Path(os.getenv("MAINT_LIVE_DB", str(self.repo / "mystic_trading.db")))

    @property
    def backup_dir(self) -> Path:
        return Path(os.getenv("MAINT_BACKUP_DIR", str(self.home / "backups" / "db")))

    @property
    def backups_root(self) -> Path:
        return self.backup_dir.parent

    @property
    def logs_dir(self) -> Path:
        return self.repo / "logs"

    @property
    def status_path(self) -> Path:
        return Path(os.getenv("MAINT_STATUS_PATH", str(self.logs_dir / "maintenance_status.json")))

    @property
    def reboot_marker(self) -> Path:
        return self.logs_dir / "maintenance_reboot_marker.json"


# ---------------------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------------------


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _iso(dt: datetime | None) -> str | None:
    return dt.isoformat().replace("+00:00", "Z") if dt else None


def _action(actions: list[dict[str, Any]], kind: str, path: Path | str, *, dry_run: bool, **extra: Any) -> None:
    entry = {"action": kind, "path": str(path), "dry_run": dry_run, **extra}
    actions.append(entry)
    logger.info("MAINT %s %s", kind, json.dumps({k: v for k, v in entry.items() if k != "action"}, default=str))


def _size(path: Path) -> int:
    try:
        if path.is_symlink():
            return 0
        if path.is_file():
            return path.stat().st_size
        if path.is_dir():
            total = 0
            for root, _dirs, files in os.walk(path):
                for f in files:
                    with contextlib.suppress(OSError):
                        p = Path(root) / f
                        if not p.is_symlink():
                            total += p.stat().st_size
            return total
    except OSError:
        return 0
    return 0


def _newest_mtime(path: Path) -> float:
    try:
        newest = path.lstat().st_mtime
    except OSError:
        return time.time()
    if path.is_dir() and not path.is_symlink():
        for root, dirs, files in os.walk(path):
            for name in dirs + files:
                with contextlib.suppress(OSError):
                    newest = max(newest, (Path(root) / name).lstat().st_mtime)
    return newest


def open_paths(proc_root: Path = Path("/proc")) -> set[str]:
    """Real paths of every file currently open by any process we can inspect."""
    out: set[str] = set()
    try:
        pids = [p for p in proc_root.iterdir() if p.name.isdigit()]
    except OSError:
        return out
    for pid in pids:
        fd_dir = pid / "fd"
        try:
            fds = list(fd_dir.iterdir())
        except OSError:
            continue
        for fd in fds:
            with contextlib.suppress(OSError):
                target = str(fd.readlink())
                if target.startswith("/"):
                    out.add(target.removesuffix(" (deleted)"))
    return out


def _is_open(path: Path, opened: set[str]) -> bool:
    real = os.path.realpath(path)
    if real in opened:
        return True
    if path.is_dir():
        prefix = real.rstrip("/") + "/"
        return any(p.startswith(prefix) for p in opened)
    return False


def _remove(path: Path) -> None:
    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path)
    else:
        path.unlink()


def sha256_file(path: Path, *, opener: Callable[[Path], Any] | None = None) -> str:
    h = hashlib.sha256()
    with (opener or (lambda p: open(p, "rb")))(path) as fh:
        for chunk in iter(lambda: fh.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_json_atomic(path: Path, data: dict[str, Any], *, mode: int = 0o600) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    with open(tmp, "w") as fh:
        json.dump(data, fh, indent=2, sort_keys=True, default=str)
        fh.flush()
        os.fsync(fh.fileno())
    tmp.chmod(mode)
    tmp.replace(path)


def _owner_ids(owner: str) -> tuple[int, int] | None:
    try:
        pw = pwd.getpwnam(owner)
    except KeyError:
        return None
    return pw.pw_uid, pw.pw_gid


def _chown(path: Path, owner: str) -> None:
    ids = _owner_ids(owner)
    if ids and os.geteuid() == 0:
        with contextlib.suppress(OSError):
            os.chown(path, *ids, follow_symlinks=False)


# ---------------------------------------------------------------------------------------
# Locks
# ---------------------------------------------------------------------------------------


class MaintenanceLockBusyError(RuntimeError):
    pass


@contextlib.contextmanager
def maintenance_lock(path: Path) -> Iterator[None]:
    """Exclusive non-blocking lock; raises ``MaintenanceLockBusyError`` if another run holds it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fh = open(path, "a+")
    try:
        try:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise MaintenanceLockBusyError(str(path)) from exc
        fh.seek(0)
        fh.truncate()
        fh.write(f"{os.getpid()} {_iso(utc_now())}\n")
        fh.flush()
        yield
    finally:
        with contextlib.suppress(OSError):
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
        fh.close()


def deploy_lock_held(cfg: MaintConfig) -> Path | None:
    for p in cfg.deploy_locks:
        if p.exists() or p.is_symlink():
            return p
    return None


# ---------------------------------------------------------------------------------------
# Disk guard
# ---------------------------------------------------------------------------------------

LEGACY_BACKUP_GLOBS = ("mystic_trading.db.bak*", "mystic_trading.db.pre_*", "scalp_state_bak_*")


def legacy_backup_paths(cfg: MaintConfig) -> list[Path]:
    out: list[Path] = []
    for pattern in LEGACY_BACKUP_GLOBS:
        out.extend(sorted(cfg.home.glob(pattern)))
    return out


def disk_mode(used_pct: float, cfg: MaintConfig) -> str:
    if used_pct >= cfg.critical_pct:
        return "critical"
    if used_pct >= cfg.aggressive_pct:
        return "aggressive"
    return "normal"


def disk_snapshot(cfg: MaintConfig) -> dict[str, Any]:
    usage = shutil.disk_usage(cfg.live_db.parent if cfg.live_db.parent.exists() else "/")
    used_pct = 100.0 * usage.used / usage.total if usage.total else 0.0
    wal = Path(f"{cfg.live_db}-wal")
    backup_bytes = _size(cfg.backups_root) + sum(_size(p) for p in legacy_backup_paths(cfg))
    return {
        "measured_utc": _iso(utc_now()),
        "fs_total_bytes": usage.total,
        "fs_used_bytes": usage.used,
        "fs_free_bytes": usage.free,
        "fs_used_pct": round(used_pct, 2),
        "fs_free_gb": round(usage.free / GIB, 2),
        "live_db_bytes": _size(cfg.live_db),
        "live_wal_bytes": _size(wal),
        "backup_bytes": backup_bytes,
        "logs_bytes": _size(cfg.logs_dir),
        "temp_bytes": sum(_size(p) for p in iter_mystic_temp(cfg)),
        "mode": disk_mode(used_pct, cfg),
    }


# ---------------------------------------------------------------------------------------
# Permissions
# ---------------------------------------------------------------------------------------

CREDENTIAL_GLOBS_REPO = (".env", ".env.bak*", ".env.*.bak*", "core_only_local.env")
SENSITIVE_GLOBS_HOME = (
    "mystic_trading.db.*",
    "scalp_state_bak_*",
    "pre_audit_snapshot_*.json",
    "pre_deploy_*.json",
    "scalp_v2_label_backfill_pre_*.json",
    "*.env",
    ".env*",
)


def harden_permissions(cfg: MaintConfig, *, dry_run: bool) -> list[dict[str, Any]]:
    """Credential files and backups: owner-only (600 files / 700 dirs). Never loosens."""
    actions: list[dict[str, Any]] = []
    targets: list[tuple[Path, int]] = []
    for pattern in CREDENTIAL_GLOBS_REPO:
        targets += [(p, 0o600) for p in cfg.repo.glob(pattern) if p.is_file() and not p.is_symlink()]
    for pattern in SENSITIVE_GLOBS_HOME:
        targets += [(p, 0o600) for p in cfg.home.glob(pattern) if p.is_file() and not p.is_symlink()]
    if cfg.backups_root.is_dir():
        targets.append((cfg.backups_root, 0o700))
        for root, dirs, files in os.walk(cfg.backups_root):
            if Path(root) == cfg.backup_dir.parent:
                # The physical backup helper manages ownership of its staging tree.
                dirs[:] = [name for name in dirs if not name.startswith((".rolling-physical-", ".physical-stage-"))]
            targets += [(Path(root) / d, 0o700) for d in dirs]
            targets += [(Path(root) / f, 0o600) for f in files]
    ids = _owner_ids(cfg.owner)
    for path, mode in targets:
        try:
            st = path.lstat()
        except OSError:
            continue
        if path.is_symlink():
            continue
        current = st.st_mode & 0o777
        if current & ~mode:
            _action(actions, "chmod", path, dry_run=dry_run, mode_from=oct(current), mode_to=oct(mode))
            if not dry_run:
                path.chmod(current & mode)
        if ids and os.geteuid() == 0 and (st.st_uid, st.st_gid) != ids:
            _action(actions, "chown", path, dry_run=dry_run, owner=cfg.owner)
            if not dry_run:
                _chown(path, cfg.owner)
    return actions


# ---------------------------------------------------------------------------------------
# Backups
# ---------------------------------------------------------------------------------------

BACKUP_RE = re.compile(r"^mystic_trading_(\d{8}T\d{6}Z)\.db(\.gz)?$")
PIN_FILE = "PINNED"


@dataclass
class BackupInfo:
    path: Path
    ts: datetime
    compressed: bool
    manifest: dict[str, Any] = field(default_factory=dict)

    @property
    def verified(self) -> bool:
        return self.manifest.get("integrity") == "ok" and bool(self.manifest.get("sha256"))

    @property
    def verified_file(self) -> bool:
        """A published manifest must agree with the current regular archive."""
        expected = self.manifest.get("gz_bytes" if self.compressed else "bytes")
        try:
            return (
                self.verified
                and re.fullmatch(r"[0-9a-fA-F]{64}", str(self.manifest.get("sha256") or "")) is not None
                and not self.path.is_symlink()
                and isinstance(expected, int)
                and expected > 0
                and self.path.stat().st_size == expected
            )
        except OSError:
            return False

    @property
    def manifest_path(self) -> Path:
        return manifest_path_for(self.path)


def manifest_path_for(path: Path) -> Path:
    base = path.name.removesuffix(".gz")
    return path.with_name(f"{base}.json")


def backup_name(ts: datetime) -> str:
    return f"mystic_trading_{ts.strftime('%Y%m%dT%H%M%SZ')}.db"


def list_backups(backup_dir: Path) -> list[BackupInfo]:
    out: list[BackupInfo] = []
    if not backup_dir.is_dir():
        return out
    for p in backup_dir.iterdir():
        m = BACKUP_RE.match(p.name)
        if not m or not p.is_file():
            continue
        ts = datetime.strptime(m.group(1), "%Y%m%dT%H%M%SZ").replace(tzinfo=timezone.utc)
        manifest: dict[str, Any] = {}
        with contextlib.suppress(OSError, ValueError):
            manifest = json.loads(manifest_path_for(p).read_text())
        out.append(BackupInfo(p, ts, bool(m.group(2)), manifest))
    out.sort(key=lambda b: (b.ts, not b.compressed))
    return out


def pinned_names(backup_dir: Path) -> set[str]:
    names: set[str] = set()
    pin = backup_dir / PIN_FILE
    with contextlib.suppress(OSError):
        for raw in pin.read_text().splitlines():
            line = raw.split("#", 1)[0].strip()
            if line:
                names.add(line)
                names.add(line.removesuffix(".gz"))
                names.add(f"{line.removesuffix('.gz')}.gz")
    if backup_dir.is_dir():
        for p in backup_dir.glob("*.pin"):
            stem = p.name.removesuffix(".pin")
            names |= {stem, stem.removesuffix(".gz"), f"{stem.removesuffix('.gz')}.gz"}
    return names


def newest_verified(backups: Iterable[BackupInfo]) -> BackupInfo | None:
    verified = [b for b in backups if b.verified]
    return max(verified, key=lambda b: b.ts) if verified else None


def select_retained(
    backups: list[BackupInfo],
    *,
    now: datetime,
    keep_hourly: int,
    keep_daily: int,
    keep_weekly: int,
    pinned: set[str],
    unverified_max_age: timedelta | None = None,
    single_verified_backup: bool = False,
) -> set[Path]:
    """Generation policy. Returns the set of backup paths to keep.

    Always kept: newest verified, pinned, and a recent unverified file that has not yet
    been judged. An unverified file older than ``unverified_max_age`` is not kept once
    two verified restore points exist, so a missing ``integrity=ok`` cannot pin disk
    forever. Then the newest per hour for ``keep_hourly`` hours, the newest per day for
    ``keep_daily`` distinct days and the newest per ISO week for ``keep_weekly`` weeks.
    """
    if single_verified_backup:
        # A manifest must match the present archive before it can replace
        # anything. Unverified or unmanaged copies never authorize removal.
        verified = [b for b in backups if b.verified_file]
        newest = max(verified, key=lambda b: (b.ts, b.compressed), default=None)
        if newest is None:
            return {b.path for b in backups}
        return {b.path for b in backups if b.path == newest.path or b.path.name in pinned or not b.verified_file}

    keep: set[Path] = set()
    # Always preserve two distinct verified generations when they exist,
    # including in aggressive mode; a compressed copy is a restore point.
    seen_restore_times: set[datetime] = set()
    for b in sorted((b for b in backups if b.verified), key=lambda b: b.ts, reverse=True):
        if b.ts in seen_restore_times:
            continue
        keep.add(b.path)
        seen_restore_times.add(b.ts)
        if len(seen_restore_times) == 2:
            break
    verified_count = sum(1 for b in backups if b.verified)
    for b in backups:
        if b.path.name in pinned:
            keep.add(b.path)
            continue
        if not b.verified:
            aged_out = unverified_max_age is not None and verified_count >= 2 and (now - b.ts) > unverified_max_age
            if not aged_out:
                keep.add(b.path)
    verified = sorted((b for b in backups if b.verified), key=lambda b: b.ts, reverse=True)

    def _bucketed(key: Callable[[BackupInfo], Any], limit: int, candidates: list[BackupInfo]) -> None:
        seen: list[Any] = []
        for b in candidates:
            k = key(b)
            if k in seen:
                continue
            if len(seen) >= limit:
                break
            seen.append(k)
            keep.add(b.path)

    hourly = [b for b in verified if now - b.ts <= timedelta(hours=keep_hourly)]
    _bucketed(lambda b: b.ts.strftime("%Y%m%d%H"), keep_hourly, hourly)
    _bucketed(lambda b: b.ts.date(), keep_daily, verified)
    _bucketed(lambda b: tuple(b.ts.isocalendar())[:2], keep_weekly, verified)
    return keep


def sqlite_integrity(path: Path, *, immutable: bool = False) -> str:
    # immutable: never create -wal/-shm sidecars or take locks on a finished backup file.
    conn = sqlite3.connect(f"file:{path}?mode=ro{'&immutable=1' if immutable else ''}", uri=True)
    try:
        rows = conn.execute("PRAGMA integrity_check").fetchall()
    finally:
        conn.close()
    result = "; ".join(str(r[0]) for r in rows[:5])
    return "ok" if result == "ok" else result


def create_backup(cfg: MaintConfig, *, dry_run: bool, reason: str = "scheduled") -> dict[str, Any]:
    """Online SQLite backup of the live DB, integrity-checked, then atomically published."""
    db = cfg.live_db
    if not db.is_file():
        return {"status": "error", "error": f"live db missing: {db}"}
    db_bytes = db.stat().st_size + _size(Path(f"{db}-wal"))
    if not dry_run:
        cfg.backup_dir.mkdir(parents=True, exist_ok=True)
    disk_path = cfg.backup_dir
    while not disk_path.exists() and disk_path != disk_path.parent:
        disk_path = disk_path.parent
    need = int(db_bytes * 1.05) + cfg.backup_free_reserve_bytes
    free = shutil.disk_usage(disk_path).free
    if free < need and not dry_run:
        # Retire superseded copies under the owner-selected policy. Never
        # remove the last verified snapshot before its replacement exists.
        apply_backup_retention(cfg, mode="normal", dry_run=False, opened=open_paths())
        free = shutil.disk_usage(cfg.backup_dir).free
        # A large live database can outgrow the space available for a second
        # raw copy. Keep the previous verified restore point losslessly, but
        # permit its checked compression before taking the new online backup.
        # Do not sacrifice the disk reserve or an open or pinned restore point.
        if free < need:
            previous = newest_verified(list_backups(cfg.backup_dir))
            if previous and not previous.compressed and previous.path.name not in pinned_names(cfg.backup_dir) and not _is_open(previous.path, open_paths()):
                res = compress_backup(previous, owner=cfg.owner, reserve_bytes=cfg.backup_free_reserve_bytes)
                logger.info("MAINT backup_headroom_compression %s", json.dumps(res))
                free = shutil.disk_usage(cfg.backup_dir).free
    if free < need:
        logger.warning("BACKUP_SKIPPED_INSUFFICIENT_SPACE free_bytes=%s need_bytes=%s", free, need)
        # A logical archive is a supplemental recovery artifact, not a verified
        # physical backup or permission to reboot. Never consume space that
        # would push this running host into aggressive storage maintenance.
        from backend.services.maintenance_logical_snapshot import scheduled_fallback

        usage = shutil.disk_usage(disk_path)
        reserve = max(
            cfg.backup_free_reserve_bytes,
            int(usage.total * (1.0 - cfg.aggressive_pct / 100.0)) + 128 * 1024**2,
        )
        source_usage = shutil.disk_usage(db.parent)
        source_reserve = max(
            cfg.backup_free_reserve_bytes,
            int(source_usage.total * (1.0 - cfg.aggressive_pct / 100.0)) + 128 * 1024**2,
        )
        try:
            supplemental = scheduled_fallback(
                db,
                cfg.backups_root / "logical",
                now=utc_now(),
                cadence_hours=cfg.backup_interval_hours,
                reserve=reserve,
                source_reserve=source_reserve,
                dry_run=dry_run,
            )
        except (OSError, ValueError, sqlite3.Error) as exc:
            supplemental = {"status": "supplemental_failed", "error": str(exc)[:250]}
        return {"status": "skipped", "reason": "insufficient_free_space", "free_bytes": free, "need_bytes": need, "supplemental_logical_backup": supplemental}
    ts = utc_now().replace(microsecond=0)
    final = cfg.backup_dir / backup_name(ts)
    if dry_run:
        return {"status": "dry_run", "would_write": str(final), "estimated_bytes": db_bytes}
    return _write_verified_snapshot(db, final, owner=cfg.owner, reason=reason, ts=ts, reserve_bytes=cfg.backup_free_reserve_bytes)


def _write_verified_snapshot(db: Path, final: Path, *, owner: str, reason: str, ts: datetime, reserve_bytes: int) -> dict[str, Any]:
    """Publish a self-contained, integrity-checked SQLite copy and manifest."""
    partial = final.with_name(final.name + ".partial")
    started = time.monotonic()
    try:
        src = sqlite3.connect(f"file:{db}?mode=ro", uri=True, timeout=60)
        dst = sqlite3.connect(str(partial))
        try:

            def check_headroom(_status: int, _remaining: int, _total: int) -> None:
                if shutil.disk_usage(final.parent).free < reserve_bytes + 2 * 1024**2:
                    raise OSError("backup copy would consume disk reserve")

            # Pin the source read transaction so writes on another connection cannot
            # restart a multi-gigabyte WAL backup on every page batch. The reader
            # is released immediately after copying; integrity/hash checks are on
            # the destination only. The progress reserve also covers WAL growth.
            src.execute("BEGIN")
            src.execute("SELECT name FROM sqlite_master LIMIT 1").fetchone()
            src.backup(dst, pages=256, progress=check_headroom)
            src.rollback()
            # A self-contained single file: no -wal/-shm sidecars appear when it is read
            # (the app re-enables WAL on its own connections after a restore).
            dst.execute("PRAGMA journal_mode=DELETE")
        finally:
            dst.close()
            src.close()
        partial.chmod(0o600)
        integrity = sqlite_integrity(partial)
        if integrity != "ok":
            partial.unlink(missing_ok=True)
            logger.warning("BACKUP_VERIFY_FAILED name=%s integrity=%s", final.name, integrity[:200])
            return {"status": "error", "error": f"integrity_check failed: {integrity[:200]}"}
        digest = sha256_file(partial)
        with open(partial, "rb") as fh:
            os.fsync(fh.fileno())
        # Publish the database before the manifest. A crash in between leaves a young
        # unverified file, which the next verify pass adopts. A partial name is never
        # treated as a finished backup.
        partial.replace(final)
        _chown(final, owner)
        manifest = {
            "name": final.name,
            "source": str(db),
            "created_utc": _iso(ts),
            "verified_utc": _iso(utc_now()),
            "integrity": "ok",
            "sha256": digest,
            "bytes": final.stat().st_size,
            "compressed": False,
            "reason": reason,
        }
        _write_json_atomic(manifest_path_for(final), manifest)
        _chown(manifest_path_for(final), owner)
    except Exception as exc:
        partial.unlink(missing_ok=True)
        return {"status": "error", "error": str(exc)[:300]}
    finally:
        for suffix in ("-wal", "-shm", "-journal"):
            Path(f"{partial}{suffix}").unlink(missing_ok=True)
    out = {"status": "ok", "path": str(final), "bytes": manifest["bytes"], "elapsed_sec": round(time.monotonic() - started, 1)}
    logger.info("MAINT backup_created %s", json.dumps(out))
    return out


ADOPT_MIN_AGE_SEC = 600
# Not created by this module. Once verified it follows the same keep/compress/delete
# policy as scheduled backups; a pin is the only way to keep one forever.
ADOPTED_REASON = "adopted_unverified"
DEPLOY_SNAPSHOT_REASON = "deploy_snapshot"
DEPLOY_SNAPSHOT_GLOB = "mystic_trading*.db"


def backup_paper_ledgers(cfg: MaintConfig, *, dry_run: bool) -> dict[str, Any]:
    """Back up the actual verified paper account and its separate comparator.

    These are independent SQLite snapshots, not an atomic multi-DB checkpoint.
    Each ledger retains its own verified generations. Legacy/main backup cleanup
    must not mistake these account snapshots for its own catalog files.
    """
    root = cfg.backups_root / "verified-paper-ledgers"
    reports: dict[str, Any] = {}
    now = utc_now().replace(microsecond=0)
    for name in ("verified_paper_execution", "verified_paper_structural"):
        db = cfg.repo / f"{name}.db"
        if not db.is_file():
            reports[name] = {"status": "missing_source"}
            continue
        folder = root / name
        prefix = f"{name}_"

        def catalog(folder: Path = folder, prefix: str = prefix) -> list[BackupInfo]:
            out = []
            if not folder.is_dir():
                return out
            for path in folder.iterdir():
                match = re.fullmatch(re.escape(prefix) + r"(\d{8}T\d{6}Z)\.db", path.name)
                if not match or not path.is_file() or path.is_symlink():
                    continue
                try:
                    ts = datetime.strptime(match.group(1), "%Y%m%dT%H%M%SZ").replace(tzinfo=timezone.utc)
                    manifest = json.loads(manifest_path_for(path).read_text())
                    if isinstance(manifest, dict):
                        out.append(BackupInfo(path, ts, False, manifest))
                except (OSError, ValueError):
                    continue
            return out

        previous = newest_verified(b for b in catalog() if not cfg.single_verified_backup or b.verified_file)
        if previous and now - previous.ts < timedelta(hours=cfg.backup_interval_hours):
            reports[name] = {"status": "current", "path": str(previous.path), "verified_utc": previous.manifest.get("verified_utc")}
            continue
        final = folder / f"{prefix}{now.strftime('%Y%m%dT%H%M%SZ')}.db"
        if dry_run:
            reports[name] = {"status": "dry_run", "would_write": str(final)}
            continue
        folder.mkdir(parents=True, exist_ok=True)
        need = int((db.stat().st_size + _size(Path(f"{db}-wal"))) * 1.05) + cfg.backup_free_reserve_bytes
        if shutil.disk_usage(folder).free < need:
            reports[name] = {"status": "skipped", "reason": "insufficient_free_space"}
            continue
        result = _write_verified_snapshot(db, final, owner=cfg.owner, reason="verified_paper_ledger", ts=now, reserve_bytes=cfg.backup_free_reserve_bytes)
        reports[name] = result
        if result.get("status") != "ok":
            continue
        backups = catalog()
        keep = select_retained(
            backups,
            now=now,
            keep_hourly=cfg.keep_hourly,
            keep_daily=cfg.keep_daily,
            keep_weekly=cfg.keep_weekly,
            pinned=pinned_names(folder),
            single_verified_backup=cfg.single_verified_backup,
        )
        opened = open_paths()
        for b in backups:
            if b.path not in keep and b.verified and not _is_open(b.path, opened):
                b.path.unlink()
                b.manifest_path.unlink(missing_ok=True)
    failed = any(result.get("status") in {"error", "skipped", "missing_source"} for result in reports.values())
    return {"status": "error" if failed else "ok", "ledgers": reports}


def verify_unverified_backups(
    cfg: MaintConfig,
    *,
    dry_run: bool,
    opened: set[str] | None = None,
    limit: int = 1,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Verify backups published without a manifest (e.g. a deploy-time ``.backup()``).

    A file that passes integrity_check gets a manifest and joins normal retention; a
    failing one is reported and left in place. Files still being written (recent mtime,
    open by a process) and compressed files are not touched. At most ``limit`` per run.
    """
    ref = (now or utc_now()).timestamp()
    pending = [b for b in list_backups(cfg.backup_dir) if not b.manifest and not b.compressed]
    out: dict[str, Any] = {"status": "ok", "unverified_found": len(pending), "verified": [], "failed": [], "deferred": []}
    for info in pending:
        if len(out["verified"]) + len(out["failed"]) >= limit:
            out["deferred"].append(info.path.name)
            continue
        if ref - info.path.stat().st_mtime < ADOPT_MIN_AGE_SEC or _is_open(info.path, opened if opened is not None else open_paths()):
            out["deferred"].append(info.path.name)
            continue
        if dry_run:
            out["verified"].append({"name": info.path.name, "dry_run": True})
            continue
        try:
            integrity = sqlite_integrity(info.path, immutable=True)
        except sqlite3.Error as exc:
            integrity = f"unreadable: {exc}"
        if integrity != "ok":
            logger.warning("BACKUP_VERIFY_FAILED name=%s integrity=%s", info.path.name, integrity[:200])
            out["failed"].append({"name": info.path.name, "integrity": integrity[:200]})
            out["status"] = "error"
            out["error"] = f"unverified backup failed integrity_check: {info.path.name}"
            continue
        manifest = {
            "name": info.path.name,
            "source": "external_backup_adopted",
            "created_utc": _iso(info.ts),
            "verified_utc": _iso(utc_now()),
            "integrity": "ok",
            "sha256": sha256_file(info.path),
            "bytes": info.path.stat().st_size,
            "compressed": False,
            "reason": ADOPTED_REASON,
        }
        _write_json_atomic(manifest_path_for(info.path), manifest)
        _chown(manifest_path_for(info.path), cfg.owner)
        out["verified"].append({"name": info.path.name, "sha256": manifest["sha256"]})
        logger.info("MAINT backup_verified %s", json.dumps({"name": info.path.name, "reason": ADOPTED_REASON}))
    return out


def deploy_snapshot_candidates(cfg: MaintConfig) -> list[Path]:
    """Raw DB snapshots left in the backups root (or one directory below) by deploys."""
    root = cfg.backups_root
    found: list[Path] = []
    if not root.is_dir():
        return found
    for entry in sorted(root.iterdir()):
        if entry.is_symlink() or entry == cfg.backup_dir:
            continue
        if entry.name.startswith((".rolling-physical-", ".physical-stage-")):
            continue
        try:
            children = sorted(entry.iterdir()) if entry.is_dir() else [entry]
        except OSError:
            continue
        found += [p for p in children if p.is_file() and not p.is_symlink() and fnmatch.fnmatch(p.name, DEPLOY_SNAPSHOT_GLOB)]
    live = cfg.live_db.resolve()
    return [p for p in found if p.resolve() != live]


def _checkpoint_snapshot(path: Path) -> None:
    """Fold a snapshot's WAL into the database so the file stands alone."""
    conn = sqlite3.connect(str(path), timeout=60)
    try:
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    finally:
        conn.close()


def _catalog_path(cfg: MaintConfig, ts: datetime) -> Path:
    while True:
        final = cfg.backup_dir / backup_name(ts)
        if not final.exists() and not Path(f"{final}.gz").exists() and not manifest_path_for(final).exists():
            return final
        ts += timedelta(seconds=1)


def adopt_deploy_snapshots(
    cfg: MaintConfig,
    *,
    dry_run: bool,
    opened: set[str] | None = None,
    limit: int = 1,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Move verified deploy-time snapshots into the catalog so retention manages them.

    A non-empty WAL is checkpointed into the database, then the file is integrity
    checked, hashed, cataloged and compressed. The raw snapshot and its WAL are
    removed only after the gzip round trip matches. Recent, open or cross-filesystem
    files are skipped. Nothing is skipped only because a WAL exists.
    """
    ref = (now or utc_now()).timestamp()
    pending = deploy_snapshot_candidates(cfg)
    out: dict[str, Any] = {"status": "ok", "found": len(pending), "adopted": [], "failed": [], "deferred": [], "skipped": []}
    if pending and not dry_run:
        cfg.backup_dir.mkdir(parents=True, exist_ok=True)
    for path in pending:
        if len(out["adopted"]) + len(out["failed"]) >= limit:
            out["deferred"].append(str(path))
            continue
        st = path.stat()
        if ref - st.st_mtime < ADOPT_MIN_AGE_SEC or _is_open(path, opened if opened is not None else open_paths()):
            out["deferred"].append(str(path))
            continue
        wal = Path(f"{path}-wal")
        wal_pending = wal.exists() and wal.stat().st_size > 0
        if cfg.backup_dir.exists() and st.st_dev != cfg.backup_dir.stat().st_dev:
            out["skipped"].append({"path": str(path), "reason": "other_filesystem"})
            continue
        ts = datetime.fromtimestamp(int(st.st_mtime), tz=timezone.utc)
        final = _catalog_path(cfg, ts)
        if dry_run:
            out["adopted"].append({"origin": str(path), "name": final.name, "bytes": st.st_size, "wal": wal_pending, "dry_run": True})
            continue
        if wal_pending:
            try:
                _checkpoint_snapshot(path)
            except sqlite3.Error as exc:
                out["failed"].append({"path": str(path), "integrity": f"wal_checkpoint:{exc}"[:200]})
                out["status"] = "error"
                out["error"] = f"deploy snapshot wal checkpoint failed: {path}"
                continue
            if wal.exists() and wal.stat().st_size > 0:
                out["failed"].append({"path": str(path), "integrity": "wal_checkpoint_incomplete"})
                out["status"] = "error"
                out["error"] = f"deploy snapshot wal checkpoint incomplete: {path}"
                continue
        try:
            integrity = sqlite_integrity(path, immutable=True)
        except sqlite3.Error as exc:
            integrity = f"unreadable: {exc}"
        if integrity != "ok":
            out["failed"].append({"path": str(path), "integrity": integrity[:200]})
            out["status"] = "error"
            out["error"] = f"deploy snapshot failed integrity_check: {path}"
            continue
        digest = sha256_file(path)
        manifest = {
            "name": final.name,
            "source": DEPLOY_SNAPSHOT_REASON,
            "origin": str(path),
            "created_utc": _iso(ts),
            "verified_utc": _iso(utc_now()),
            "integrity": "ok",
            "sha256": digest,
            "bytes": path.stat().st_size,
            "compressed": False,
            "wal_checkpointed": wal_pending,
            "reason": DEPLOY_SNAPSHOT_REASON,
        }
        _write_json_atomic(manifest_path_for(final), manifest)
        path.rename(final)
        for suffix in ("-wal", "-shm"):
            Path(f"{path}{suffix}").unlink(missing_ok=True)
        _chown(final, cfg.owner)
        _chown(manifest_path_for(final), cfg.owner)
        if wal_pending:
            info = next((b for b in list_backups(cfg.backup_dir) if b.path == final), None)
            compressed = compress_backup(info, owner=cfg.owner) if info is not None else {"status": "error", "error": "catalog miss"}
            if compressed.get("status") != "ok":
                out["failed"].append({"path": str(final), "integrity": f"compress:{compressed.get('error')}"[:200]})
                out["status"] = "error"
                out["error"] = f"deploy snapshot compress failed: {final}"
                continue
        out["adopted"].append({"origin": str(path), "name": final.name, "sha256": digest, "bytes": manifest["bytes"], "compressed": wal_pending})
        logger.info("MAINT deploy_snapshot_adopted %s", json.dumps({"origin": str(path), "name": final.name, "compressed": wal_pending}))
    return out


def reclaim_abandoned_backup_stages(cfg: MaintConfig, *, dry_run: bool) -> dict[str, Any]:
    """Remove leftover physical staging trees that are no longer attached."""
    if dry_run or os.geteuid() != 0 or not cfg.backups_root.is_dir():
        return {"removed": []}
    repo = str(cfg.repo)
    if repo not in sys.path:
        sys.path.insert(0, repo)
    from scripts.mystic_compressed_physical_backup import reclaim_legacy_stages

    return {"removed": reclaim_legacy_stages(cfg.backups_root)}


def unmanaged_backups(cfg: MaintConfig) -> list[dict[str, Any]]:
    """Everything in the backups root outside the catalog, largest first, so nothing hides."""
    root = cfg.backups_root
    if not root.is_dir():
        return []
    now = time.time()
    rows = [{"name": p.name, "bytes": _size(p), "age_days": round((now - _newest_mtime(p)) / 86400.0, 2)} for p in root.iterdir() if p != cfg.backup_dir and not p.is_symlink()]
    return sorted(rows, key=lambda r: r["bytes"], reverse=True)


def compress_backup(info: BackupInfo, *, owner: str = "mystic", reserve_bytes: int = 2 * GIB) -> dict[str, Any]:
    """gzip a verified backup; the original is removed only after the round trip matches."""
    src = info.path
    gz = src.with_name(src.name + ".gz")
    partial = gz.with_name(gz.name + ".partial")
    expected = info.manifest.get("sha256")
    if not info.verified or info.compressed:
        return {"status": "error", "error": "not a verified raw backup"}
    h = hashlib.sha256()
    try:
        with open(src, "rb") as fin, gzip.open(partial, "wb", compresslevel=6) as fout:
            for chunk in iter(lambda: fin.read(4 * 1024 * 1024), b""):
                # Leave headroom even for incompressible pages and a busy live DB.
                if shutil.disk_usage(src.parent).free < reserve_bytes + len(chunk) + 65536:
                    raise OSError("backup compression would consume disk reserve")
                h.update(chunk)
                fout.write(chunk)
        with open(partial, "rb") as fh:
            os.fsync(fh.fileno())
        if h.hexdigest() != expected:
            partial.unlink(missing_ok=True)
            return {"status": "error", "error": "source changed since verification"}
        if sha256_file(partial, opener=lambda p: gzip.open(p, "rb")) != expected:
            partial.unlink(missing_ok=True)
            return {"status": "error", "error": "gzip round-trip mismatch"}
        partial.chmod(0o600)
        partial.replace(gz)
        _chown(gz, owner)
        manifest = dict(info.manifest)
        manifest.update({"compressed": True, "gz_bytes": gz.stat().st_size, "compressed_utc": _iso(utc_now())})
        _write_json_atomic(manifest_path_for(src), manifest)
        _chown(manifest_path_for(src), owner)
        src.unlink()
    except Exception as exc:
        partial.unlink(missing_ok=True)
        return {"status": "error", "error": str(exc)[:300]}
    return {"status": "ok", "path": str(gz), "bytes_before": info.manifest.get("bytes"), "bytes_after": gz.stat().st_size}


def redundant_archive_copies(cfg: MaintConfig, backups: list[BackupInfo], *, now: datetime, max_age: timedelta) -> list[Path]:
    """Old database copies outside the catalog.

    ``backups/archive`` and similarly named snapshots are not seen by ``list_backups``.
    They are redundant once two verified catalog backups exist and the file is older
    than the weekly horizon. Model directories and other names are left alone.
    """
    if sum(1 for b in backups if b.verified) < 2 or not cfg.backups_root.is_dir():
        return []
    catalog = cfg.backup_dir.resolve()
    found: list[Path] = []
    for path in cfg.backups_root.rglob("*"):
        if not path.is_file() or path.is_symlink():
            continue
        try:
            if path.resolve().is_relative_to(catalog):
                continue
        except (OSError, ValueError):
            continue
        name = path.name
        if not (name.startswith("mystic_trading") or name.startswith("scalp_state")):
            continue
        if not (name.endswith(".db") or name.endswith(".gz") or name.endswith(".sha256")):
            continue
        try:
            age = now.timestamp() - path.stat().st_mtime
        except OSError:
            continue
        if age > max_age.total_seconds():
            found.append(path)
    return found


def apply_backup_retention(
    cfg: MaintConfig,
    *,
    mode: str,
    dry_run: bool,
    opened: set[str],
    now: datetime | None = None,
    compress: Callable[[BackupInfo], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    backups = list_backups(cfg.backup_dir)
    aggressive = mode in ("aggressive", "critical")
    pinned = pinned_names(cfg.backup_dir)
    moment = now or utc_now()
    weeks = cfg.aggressive_keep_weekly if aggressive else cfg.keep_weekly
    unverified_max_age = timedelta(days=max(int(weeks), 0) * 7)
    keep = select_retained(
        backups,
        now=moment,
        keep_hourly=cfg.keep_hourly,
        keep_daily=cfg.aggressive_keep_daily if aggressive else cfg.keep_daily,
        keep_weekly=weeks,
        pinned=pinned,
        unverified_max_age=unverified_max_age,
        single_verified_backup=cfg.single_verified_backup,
    )
    newest = newest_verified(backups)
    actions: list[dict[str, Any]] = []
    reclaimed = 0
    errors: list[str] = []
    for b in backups:
        if b.path in keep or b.path.name in pinned or (newest and b.path == newest.path):
            continue
        if _is_open(b.path, opened):
            _action(actions, "skip_open_backup", b.path, dry_run=dry_run)
            continue
        size = _size(b.path)
        _action(actions, "delete_backup", b.path, dry_run=dry_run, bytes=size)
        if not dry_run:
            b.path.unlink(missing_ok=True)
            if not any(o.path != b.path and manifest_path_for(o.path) == b.manifest_path for o in backups):
                b.manifest_path.unlink(missing_ok=True)
        reclaimed += size
    for b in backups:
        if b.path not in keep or b.compressed or not b.verified or (newest and b.path == newest.path) or cfg.single_verified_backup:
            continue
        if _is_open(b.path, opened):
            continue
        size = _size(b.path)
        _action(actions, "compress_backup", b.path, dry_run=dry_run, bytes=size)
        if dry_run:
            continue
        res = (compress or (lambda info: compress_backup(info, owner=cfg.owner, reserve_bytes=cfg.backup_free_reserve_bytes)))(b)
        if res.get("status") == "ok":
            reclaimed += size - int(res.get("bytes_after") or 0)
        else:
            errors.append(f"compress {b.path.name}: {res.get('error')}")
            logger.warning("BACKUP_ROTATION_FAILED compress %s: %s", b.path.name, res.get("error"))
    for path in [] if cfg.single_verified_backup else redundant_archive_copies(cfg, backups, now=moment, max_age=unverified_max_age):
        if _is_open(path, opened) or path.name in pinned:
            _action(actions, "skip_open_backup", path, dry_run=dry_run)
            continue
        size = _size(path)
        _action(actions, "delete_archive", path, dry_run=dry_run, bytes=size)
        if not dry_run:
            path.unlink(missing_ok=True)
        reclaimed += size
    unmanaged = unmanaged_backups(cfg)
    newest_age_h = None
    if newest is not None:
        newest_age_h = round((moment - newest.ts).total_seconds() / 3600.0, 1)
        logger.info("BACKUP_LAST_VERIFIED_AGE hours=%s name=%s", newest_age_h, newest.path.name)
    if errors:
        logger.warning("BACKUP_ROTATION_FAILED errors=%s", "; ".join(errors)[:300])
    return {
        "backups": len(backups),
        "unmanaged": unmanaged,
        "unmanaged_bytes": sum(r["bytes"] for r in unmanaged),
        "kept": sorted(p.name for p in keep),
        "pinned": sorted(n for n in pinned if BACKUP_RE.match(n)),
        "newest_verified": newest.path.name if newest else None,
        "newest_verified_utc": newest.manifest.get("verified_utc") if newest else None,
        "newest_verified_age_hours": newest_age_h,
        "actions": actions,
        "bytes_reclaimed": reclaimed,
        "errors": errors,
    }


def backup_due(cfg: MaintConfig, *, now: datetime | None = None) -> bool:
    if cfg.single_verified_backup and any(cfg.backup_dir.parent.glob(".rolling-physical-*")):
        return True
    newest = newest_verified(b for b in list_backups(cfg.backup_dir) if not cfg.single_verified_backup or b.verified_file)
    if newest is None:
        return True
    return (now or utc_now()) - newest.ts >= timedelta(hours=cfg.backup_interval_hours)


# ---------------------------------------------------------------------------------------
# Temp files
# ---------------------------------------------------------------------------------------

# Top-level names in /tmp that only Mystic tooling creates. Deliberately narrow: generic
# names (``st.json``, ``a_db.py``) are never matched automatically.
MYSTIC_TMP_PATTERNS: tuple[str, ...] = (
    "mystic_*",
    "mystic-*",
    "ocean_*",
    "scalp_*",
    "day_*",
    "replay_*",
    "rebuild_*",
    "pyc_check*",
    "micro_export*",
    "portfolio_pre_*",
)
# Never touched even when a pattern matches: lock files (the legacy deploy lock lives at
# /tmp/mystic_maintenance.lock), pid files, sockets and monitor control files.
MYSTIC_TMP_EXCLUDE: tuple[str, ...] = ("*.lock", "*.sock", "*.pid", "*_until_epoch")


def iter_mystic_temp(cfg: MaintConfig) -> Iterator[Path]:
    try:
        entries = list(cfg.tmp_dir.iterdir())
    except OSError:
        return
    excluded = {str(p) for p in cfg.deploy_locks}
    for p in entries:
        name = p.name
        if str(p) in excluded or any(fnmatch.fnmatch(name, x) for x in MYSTIC_TMP_EXCLUDE):
            continue
        if any(fnmatch.fnmatch(name, pat) for pat in MYSTIC_TMP_PATTERNS):
            yield p


def clean_temp(cfg: MaintConfig, *, mode: str, dry_run: bool, opened: set[str], now: float | None = None) -> dict[str, Any]:
    age_h = cfg.aggressive_temp_age_hours if mode in ("aggressive", "critical") else cfg.temp_age_hours
    cutoff = (now or time.time()) - age_h * 3600
    allowed_uids = {0}
    ids = _owner_ids(cfg.owner)
    if ids:
        allowed_uids.add(ids[0])
    allowed_uids.add(os.geteuid())
    actions: list[dict[str, Any]] = []
    reclaimed = 0
    for p in iter_mystic_temp(cfg):
        try:
            st = p.lstat()
        except OSError:
            continue
        if st.st_uid not in allowed_uids:
            continue
        if _newest_mtime(p) > cutoff:
            continue
        if _is_open(p, opened):
            _action(actions, "skip_open_temp", p, dry_run=dry_run)
            continue
        size = _size(p)
        _action(actions, "delete_temp", p, dry_run=dry_run, bytes=size)
        if not dry_run:
            with contextlib.suppress(OSError):
                _remove(p)
        reclaimed += size
    return {"age_hours": age_h, "actions": actions, "bytes_reclaimed": reclaimed}


# ---------------------------------------------------------------------------------------
# Logs (logrotate owns logs/*.log; this handles what it cannot see)
# ---------------------------------------------------------------------------------------

LOG_SNAPSHOT_GLOBS = ("*.pre_*", "*.prerestart*", "*.predeploy*")


def _gzip_file(src: Path, dst: Path) -> None:
    partial = dst.with_name(dst.name + ".partial")
    expected = sha256_file(src)
    with open(src, "rb") as fin, gzip.open(partial, "wb", compresslevel=6) as fout:
        shutil.copyfileobj(fin, fout, 4 * 1024 * 1024)
    if sha256_file(partial, opener=lambda p: gzip.open(p, "rb")) != expected:
        partial.unlink(missing_ok=True)
        raise OSError(f"gzip round-trip mismatch for {src}")
    shutil.copystat(src, partial)
    partial.replace(dst)
    src.unlink()


def apply_log_retention(cfg: MaintConfig, *, mode: str, dry_run: bool, opened: set[str], now: float | None = None) -> dict[str, Any]:
    now = now or time.time()
    keep_days = cfg.aggressive_log_snapshot_keep_days if mode in ("aggressive", "critical") else cfg.log_snapshot_keep_days
    actions: list[dict[str, Any]] = []
    reclaimed = 0
    errors: list[str] = []
    if not cfg.logs_dir.is_dir():
        return {"actions": actions, "bytes_reclaimed": 0, "errors": errors}
    candidates: set[Path] = set()
    for pattern in LOG_SNAPSHOT_GLOBS:
        candidates |= {p for p in cfg.logs_dir.glob(pattern) if p.is_file()}
    # Abandoned *.log files (process retired) that logrotate keeps forever because they
    # never grow past its size rule.
    for p in cfg.logs_dir.glob("*.log"):
        with contextlib.suppress(OSError):
            if p.is_file() and now - p.stat().st_mtime > cfg.stale_log_days * 86400 and not _is_open(p, opened):
                candidates.add(p)
    for p in sorted(candidates):
        try:
            mtime = p.stat().st_mtime
        except OSError:
            continue
        if _is_open(p, opened):
            continue
        size = _size(p)
        if p.name.endswith(".gz"):
            if now - mtime > keep_days * 86400:
                _action(actions, "delete_log_snapshot", p, dry_run=dry_run, bytes=size)
                if not dry_run:
                    p.unlink(missing_ok=True)
                reclaimed += size
            continue
        if now - mtime < cfg.log_snapshot_compress_hours * 3600:
            continue
        dst = p.with_name(p.name + ".gz") if not p.name.endswith(".log") else p.with_name(f"{p.name}.stale.gz")
        _action(actions, "compress_log", p, dry_run=dry_run, bytes=size)
        if dry_run:
            continue
        try:
            _gzip_file(p, dst)
            reclaimed += size - _size(dst)
        except Exception as exc:
            errors.append(f"{p.name}: {exc}")
    return {"keep_days": keep_days, "actions": actions, "bytes_reclaimed": reclaimed, "errors": errors}


# ---------------------------------------------------------------------------------------
# Database (WAL hygiene + existing table retention)
# ---------------------------------------------------------------------------------------


def db_report(db_path: Path, *, checkpoint_threshold_bytes: int, dry_run: bool) -> dict[str, Any]:
    out: dict[str, Any] = {"db": str(db_path)}
    wal = Path(f"{db_path}-wal")
    out["wal_bytes_before"] = _size(wal)
    conn = sqlite3.connect(str(db_path), timeout=30)
    try:
        conn.execute("PRAGMA busy_timeout=30000")
        for pragma in ("journal_mode", "wal_autocheckpoint", "page_size", "page_count", "freelist_count"):
            out[pragma] = conn.execute(f"PRAGMA {pragma}").fetchone()[0]
        if out["wal_bytes_before"] >= checkpoint_threshold_bytes:
            if dry_run:
                out["checkpoint"] = "would_run_passive"
            else:
                busy, log_frames, ckpt = conn.execute("PRAGMA wal_checkpoint(PASSIVE)").fetchone()
                out["checkpoint"] = {"mode": "PASSIVE", "busy": busy, "log_frames": log_frames, "checkpointed": ckpt}
    finally:
        conn.close()
    out["wal_bytes_after"] = _size(wal)
    return out


def db_table_retention(db_path: Path, *, dry_run: bool) -> dict[str, Any]:
    """Run the existing, documented retention policies once (no new tables, no new ages)."""
    from backend.services import sqlite_large_table_retention as r

    policy_tables = [p.table for p in r.RETENTION_POLICIES]

    def _counts() -> dict[str, int]:
        out: dict[str, int] = {}
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=30)
        try:
            for t in policy_tables:
                if r._table_exists(conn, t):
                    out[t] = int(conn.execute(f'SELECT COUNT(*) FROM "{t}"').fetchone()[0])
            out["__page_count"] = int(conn.execute("PRAGMA page_count").fetchone()[0])
            out["__freelist_count"] = int(conn.execute("PRAGMA freelist_count").fetchone()[0])
        finally:
            conn.close()
        return out

    before = _counts()
    if dry_run:
        return {"dry_run": True, "rows_before": before, "would_run": "run_large_table_retention"}
    summary = r.run_large_table_retention(db_path)
    after = _counts()
    tables = {}
    for t in policy_tables:
        if t in before:
            removed = int((summary.get("tables", {}).get(t) or {}).get("deleted") or 0)
            tables[t] = {"rows_before": before[t], "removed": removed, "remaining": after.get(t)}
    return {
        "tables": tables,
        "pages_before": before.get("__page_count"),
        "pages_after": after.get("__page_count"),
        "freelist_after": after.get("__freelist_count"),
        "total_deleted": summary.get("total_deleted", 0),
        "vacuum": "not_run",
    }


# ---------------------------------------------------------------------------------------
# Safe reboot
# ---------------------------------------------------------------------------------------


def http_json(url: str, *, timeout: float = 15.0) -> tuple[int, dict[str, Any] | None]:
    import urllib.error
    import urllib.request

    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return exc.code, None
    except Exception:
        return 0, None


MAINTENANCE_REBOOT_REASON = "MAINTENANCE_REBOOT"
_BUY_UNRESOLVED = ("PENDING", "ACKED", "OPEN", "PARTIAL", "WORKING", "FEE_PENDING")
_SELL_WORKING = ("PENDING", "ACKED", "OPEN", "PARTIAL", "WORKING")
_RECONCILE_OK = frozenset({"ok", "healthy", ""})


def release_maintenance_reboot_barrier(mode: str, reason: str, *, ownership_known: bool) -> tuple[str, str] | None:
    """Resume only the reboot pause, and only after ownership recovery has finished."""
    if ownership_known and str(mode) == "PAUSE_BUYS" and str(reason) == MAINTENANCE_REBOOT_REASON:
        return "RESUME", ""
    return None


def reboot_exposure(db_path: Path, *, now: float | None = None, reconcile_file: Path | None = None) -> list[str]:
    """Durable order state a positions_count of zero does not show.

    Missing database means there is nothing to classify, which the caller treats
    as not-flat. A missing table is empty, not unknown.
    """
    if not db_path.is_file():
        return ["live_db_missing"]
    moment = time.time() if now is None else float(now)
    reasons: list[str] = []
    try:
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=5)
    except sqlite3.Error:
        return ["live_db_unreadable"]
    try:
        tables = {str(row[0]) for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if "strategy_order_intents" in tables:
            buy_marks = ",".join("?" for _ in _BUY_UNRESOLVED)
            sell_marks = ",".join("?" for _ in _SELL_WORKING)
            buy_rows = conn.execute(
                f"SELECT status, COUNT(*) FROM strategy_order_intents WHERE side='BUY' AND status IN ({buy_marks}) GROUP BY status",
                _BUY_UNRESOLVED,
            ).fetchall()
            for status, count in buy_rows:
                if int(count) > 0:
                    reasons.append(f"unresolved_buy:{status}:{int(count)}")
            sell_rows = conn.execute(
                f"SELECT status, COUNT(*) FROM strategy_order_intents WHERE side='SELL' AND status IN ({sell_marks}) GROUP BY status",
                _SELL_WORKING,
            ).fetchall()
            for status, count in sell_rows:
                if int(count) > 0:
                    reasons.append(f"working_sell:{status}:{int(count)}")
            fee_sells = conn.execute("SELECT COUNT(*) FROM strategy_order_intents WHERE side='SELL' AND status='FEE_PENDING'").fetchone()
            if fee_sells and int(fee_sells[0]) > 0:
                reasons.append(f"sell_fee_pending:{int(fee_sells[0])}")
        if "day_entry_reservations" in tables:
            active = conn.execute(
                "SELECT COUNT(*) FROM day_entry_reservations WHERE status='ACTIVE' AND expires_at > ?",
                (moment,),
            ).fetchone()
            if active and int(active[0]) > 0:
                reasons.append(f"active_reservation:{int(active[0])}")
    except sqlite3.Error:
        return ["live_db_unreadable"]
    finally:
        conn.close()
    reasons.extend(reconciliation_blockers(reconcile_file))
    return reasons


def reconciliation_blockers(path: Path | None) -> list[str]:
    if path is None or not path.is_file():
        return []
    try:
        payload = json.loads(path.read_text())
    except (OSError, ValueError):
        return ["reconciliation_unreadable"]
    if not isinstance(payload, dict):
        return ["reconciliation_unreadable"]
    status = str(payload.get("account_reconciliation_status") or "").strip().lower()
    if status not in _RECONCILE_OK:
        return [f"reconciliation:{status}"]
    return []


def _ledger_kill(conn: sqlite3.Connection) -> tuple[str, str] | None:
    tables = {str(row[0]) for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    if "portfolio_engine_ledger" not in tables:
        return None
    cols = {str(row[1]) for row in conn.execute("PRAGMA table_info(portfolio_engine_ledger)")}
    if "kill_switch_mode" not in cols:
        return None
    reason_sql = "COALESCE(kill_switch_reason, '')" if "kill_switch_reason" in cols else "''"
    row = conn.execute(f"SELECT COALESCE(kill_switch_mode, 'RESUME'), {reason_sql} FROM portfolio_engine_ledger WHERE id=1").fetchone()
    if row is None:
        return None
    return str(row[0] or "RESUME"), str(row[1] or "")


def arm_maintenance_reboot_barrier(db_path: Path) -> dict[str, Any]:
    """Block new buys in the running engine. Sells stay on the in-memory PAUSE_BUYS rule.

    The live process rereads this ledger row on every buy. It does not need a restart.
    An operator pause is left untouched.
    """
    if not db_path.is_file():
        return {"armed": False, "we_set": False, "error": "live_db_missing"}
    conn = sqlite3.connect(str(db_path), timeout=10)
    try:
        conn.execute("BEGIN IMMEDIATE")
        current = _ledger_kill(conn)
        if current is None:
            conn.rollback()
            return {"armed": False, "we_set": False, "error": "ledger_missing"}
        mode, reason = current
        if mode == "PAUSE_BUYS" and reason == MAINTENANCE_REBOOT_REASON:
            conn.commit()
            return {"armed": True, "we_set": False, "previous_mode": mode, "previous_reason": reason}
        if mode != "RESUME":
            conn.rollback()
            return {"armed": True, "we_set": False, "previous_mode": mode, "previous_reason": reason, "operator_pause": True}
        conn.execute(
            "UPDATE portfolio_engine_ledger SET kill_switch_mode=?, kill_switch_reason=?, last_updated=? WHERE id=1",
            ("PAUSE_BUYS", MAINTENANCE_REBOOT_REASON, _iso(utc_now())),
        )
        conn.commit()
    except sqlite3.Error as exc:
        with contextlib.suppress(sqlite3.Error):
            conn.rollback()
        return {"armed": False, "we_set": False, "error": str(exc)[:200]}
    finally:
        conn.close()
    logger.warning("MAINT reboot_barrier_armed reason=%s", MAINTENANCE_REBOOT_REASON)
    return {"armed": True, "we_set": True, "previous_mode": "RESUME", "previous_reason": ""}


def clear_maintenance_reboot_barrier(db_path: Path) -> bool:
    """Drop only the maintenance pause. An operator pause is not cleared."""
    if not db_path.is_file():
        return False
    conn = sqlite3.connect(str(db_path), timeout=10)
    try:
        conn.execute("BEGIN IMMEDIATE")
        current = _ledger_kill(conn)
        if current is None or current != ("PAUSE_BUYS", MAINTENANCE_REBOOT_REASON):
            conn.rollback()
            return False
        conn.execute(
            "UPDATE portfolio_engine_ledger SET kill_switch_mode='RESUME', kill_switch_reason='', last_updated=? WHERE id=1",
            (_iso(utc_now()),),
        )
        conn.commit()
    except sqlite3.Error:
        with contextlib.suppress(sqlite3.Error):
            conn.rollback()
        return False
    finally:
        conn.close()
    logger.warning("MAINT reboot_barrier_cleared")
    return True


def passive_wal_checkpoint(db_path: Path) -> dict[str, Any]:
    if not db_path.is_file():
        return {"ok": False, "error": "live_db_missing"}
    conn = sqlite3.connect(str(db_path), timeout=5)
    try:
        row = conn.execute("PRAGMA wal_checkpoint(PASSIVE)").fetchone()
    except sqlite3.Error as exc:
        return {"ok": False, "error": str(exc)[:200]}
    finally:
        conn.close()
    busy = int(row[0]) if row else 1
    return {"ok": busy == 0, "busy": busy, "log": int(row[1]) if row else 0, "checkpointed": int(row[2]) if row else 0}


def expected_reboot_kernel(pkgs: str | None) -> str | None:
    # Package-manager output can name both the preceding and replacement
    # kernel. Compare version components, not the first line or text order.
    versions = []
    for line in str(pkgs or "").splitlines():
        match = re.fullmatch(r"linux-image-(\d+(?:[.-]\d+)+)-generic", line.strip())
        if match:
            version = match.group(1)
            versions.append((tuple(int(part) for part in re.split(r"[.-]", version)), f"{version}-generic"))
    return max(versions)[1] if versions else None


def exchange_open_orders_count(env_file: Path | None = None) -> int | None:
    """Open Binance.US orders via the existing readiness probe. ``None`` = unknown.

    Cron does not inherit the app environment, so credentials are loaded from the same
    ``.env`` start_mystic.sh sources (in-process only; never logged).
    """
    import asyncio

    try:
        if env_file is not None and env_file.is_file():
            from dotenv import load_dotenv

            load_dotenv(env_file, override=False)
        from backend.services.live_readiness_service import _fetch_exchange_account_auth

        res = asyncio.run(_fetch_exchange_account_auth(force=True))
    except Exception:
        return None
    if res.get("binance_api_auth_status") != "ok" or res.get("errors"):
        return None
    count = res.get("open_binance_orders_count")
    return int(count) if count is not None else None


def evaluate_reboot_gate(
    *,
    reboot_required: bool,
    deploy_lock: Path | None,
    status_code: int,
    status: dict[str, Any] | None,
    open_orders: int | None,
) -> list[str]:
    """Reasons a reboot must be deferred. Empty list = safe. Dust never counts."""
    reasons: list[str] = []
    if not reboot_required:
        reasons.append("reboot_not_required")
    if deploy_lock is not None:
        reasons.append(f"deploy_lock_held:{deploy_lock}")
    data = (status or {}).get("data") if isinstance(status, dict) else None
    if status_code != 200 or not isinstance(data, dict):
        reasons.append(f"status_unavailable:{status_code}")
        return reasons
    if int(data.get("positions_count") or 0) > 0:
        reasons.append(f"active_positions:{data.get('positions_count')}")
    if data.get("trailing_buy_intents"):
        reasons.append(f"trailing_buy_intents:{len(data.get('trailing_buy_intents') or [])}")
    if data.get("exit_blocked_positions"):
        reasons.append("exit_blocked_positions")
    if open_orders is None:
        reasons.append("open_orders_unknown")
    elif open_orders > 0:
        reasons.append(f"open_exchange_orders:{open_orders}")
    if str(data.get("account_status") or "").upper() != "HEALTHY":
        reasons.append(f"account_status:{data.get('account_status')}")
    if data.get("accounting_healthy") is not True:
        reasons.append("accounting_unhealthy")
    if data.get("equity_invariant_ok") is False:
        reasons.append("equity_invariant_failed")
    return reasons


def _systemctl_reboot() -> None:
    subprocess.run(["systemctl", "reboot"], check=False)


# Held back from unattended-upgrades (deploy/apt-52mystic-unattended-upgrades) because
# their maintainer scripts restart services Mystic depends on.
HELD_PACKAGES: tuple[str, ...] = ("redis-server", "redis-tools")


def held_upgrades_pending() -> list[str]:
    try:
        res = subprocess.run(
            ["apt-get", "-s", "install", "--only-upgrade", *HELD_PACKAGES],
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
            env={**os.environ, "DEBIAN_FRONTEND": "noninteractive", "LC_ALL": "C"},
        )
    except Exception:
        return []
    return sorted({line.split()[1] for line in res.stdout.splitlines() if line.startswith("Inst ")})


def _upgrade_held_packages(pkgs: list[str]) -> dict[str, Any]:
    res = subprocess.run(
        ["apt-get", "install", "-y", "--only-upgrade", "-o", "Dpkg::Options::=--force-confold", *pkgs],
        capture_output=True,
        text=True,
        timeout=900,
        check=False,
        env={**os.environ, "DEBIAN_FRONTEND": "noninteractive", "NEEDRESTART_MODE": "l"},
    )
    return {"packages": pkgs, "rc": res.returncode, "tail": res.stdout.strip()[-300:]}


def maybe_reboot(
    cfg: MaintConfig,
    *,
    dry_run: bool,
    fetch_status: Callable[[], tuple[int, dict[str, Any] | None]] | None = None,
    open_orders: Callable[[], int | None] | None = None,
    make_backup: Callable[[], dict[str, Any]] | None = None,
    reboot: Callable[[], None] | None = None,
    held_pending: Callable[[], list[str]] | None = None,
    upgrade_held: Callable[[list[str]], dict[str, Any]] | None = None,
    exposure: Callable[[], list[str]] | None = None,
    arm_barrier: Callable[[], dict[str, Any]] | None = None,
    clear_barrier: Callable[[], bool] | None = None,
    checkpoint: Callable[[], dict[str, Any]] | None = None,
    sleep: Callable[[float], None] | None = None,
) -> dict[str, Any]:
    fetch_status = fetch_status or (lambda: http_json(cfg.status_url))
    open_orders = open_orders or (lambda: exchange_open_orders_count(cfg.repo / ".env"))
    exposure = exposure or (lambda: reboot_exposure(cfg.live_db, reconcile_file=cfg.logs_dir / "mystic_live_reconcile.json"))
    arm_barrier = arm_barrier or (lambda: arm_maintenance_reboot_barrier(cfg.live_db))
    clear_barrier = clear_barrier or (lambda: clear_maintenance_reboot_barrier(cfg.live_db))
    checkpoint = checkpoint or (lambda: passive_wal_checkpoint(cfg.live_db))
    sleep = sleep or time.sleep
    held = (held_pending or held_upgrades_pending)()
    # Held packages are reported. They are not a reboot reason: their maintainer
    # scripts restart services the book depends on, and a pending upgrade of a
    # blacklisted package must not make the host reboot-eligible.
    required = cfg.reboot_flag.exists()
    out: dict[str, Any] = {"reboot_required": required, "reboot_flag": cfg.reboot_flag.exists(), "held_upgrades": held, "rebooted": False}
    if not required:
        out["deferral_reason"] = None
        return out

    def _defer(reasons: list[str]) -> dict[str, Any]:
        out["deferral_reason"] = ",".join(reasons)
        logger.info("MAINT reboot_deferred %s", out["deferral_reason"])
        return out

    def _gate() -> list[str]:
        code, status = fetch_status()
        reasons = evaluate_reboot_gate(
            reboot_required=required,
            deploy_lock=deploy_lock_held(cfg),
            status_code=code,
            status=status,
            open_orders=open_orders(),
        )
        try:
            reasons.extend(exposure())
        except Exception as exc:
            reasons.append(f"exposure_unreadable:{str(exc)[:120]}")
        return reasons

    reasons = _gate()
    if reasons:
        return _defer(reasons)
    newest = newest_verified(list_backups(cfg.backup_dir))
    fresh = newest is not None and utc_now() - newest.ts <= timedelta(minutes=cfg.reboot_backup_max_age_min)
    if dry_run:
        out["deferral_reason"] = "dry_run"
        out["would_backup"] = not fresh
        return out
    if not fresh:
        res = (make_backup or (lambda: create_backup(cfg, dry_run=False, reason="pre_reboot")))()
        out["pre_reboot_backup"] = res
        if res.get("status") != "ok":
            out["deferral_reason"] = f"pre_reboot_backup_failed:{res.get('reason') or res.get('error')}"
            return out
    # Positions or orders could have appeared while the backup ran.
    reasons = _gate()
    if reasons:
        return _defer(reasons)
    # The maintenance flock does not stop the portfolio loop. Hold new buys, let an
    # in-flight submit become a position or an intent, then decide. A timeout never
    # reboots over whatever is still open, and exits are not paused.
    barrier = arm_barrier()
    out["reboot_barrier"] = barrier
    if not barrier.get("armed"):
        return _defer([f"reboot_barrier:{barrier.get('error') or 'not_armed'}"])
    sleep(max(0.0, float(cfg.reboot_drain_sec)))
    reasons = _gate()
    if reasons:
        if barrier.get("we_set"):
            clear_barrier()
        return _defer(reasons)
    wal = checkpoint()
    out["wal_checkpoint"] = wal
    if not wal.get("ok"):
        if barrier.get("we_set"):
            clear_barrier()
        return _defer([f"wal_checkpoint:{wal.get('error') or 'busy'}"])
    marker = {
        "requested_utc": _iso(utc_now()),
        "reason": "reboot-required",
        "pkgs": _read_text(Path(f"{cfg.reboot_flag}.pkgs")),
        "held_upgrades": held,
    }
    _write_json_atomic(cfg.reboot_marker, marker, mode=0o644)
    logger.warning("MAINT reboot_now %s", json.dumps(marker))
    out["rebooted"] = True
    out["deferral_reason"] = None
    (reboot or _systemctl_reboot)()
    return out


def _read_text(path: Path) -> str | None:
    try:
        return path.read_text().strip()[:2000]
    except OSError:
        return None


def _pgrep_count(pattern: str) -> int:
    try:
        res = subprocess.run(["pgrep", "-fc", pattern], capture_output=True, text=True, timeout=10, check=False)
        return int((res.stdout or "0").strip() or 0)
    except Exception:
        return 0


def _port_listening(port: int) -> bool:
    import socket

    with contextlib.suppress(OSError), socket.create_connection(("127.0.0.1", port), timeout=3):
        return True
    return False


def post_reboot_checks(cfg: MaintConfig) -> list[str]:
    """Failures (empty = healthy) for the post-reboot contract."""
    failures: list[str] = []
    for pattern in cfg.core_process_patterns:
        n = _pgrep_count(pattern)
        if n == 0:
            failures.append(f"process_missing:{pattern}")
        elif "uvicorn" in pattern and n != 1:
            failures.append(f"uvicorn_count:{n}")
    if not _port_listening(8000):
        failures.append("port_8000_not_listening")
    code, status = http_json(cfg.status_url)
    data = (status or {}).get("data") if status else None
    if code != 200 or not isinstance(data, dict):
        failures.append(f"status_http:{code}")
    else:
        live = data.get("always_live") or {}
        # AGENTS.md: the verified-paper account is the only authorized order
        # authority. A healthy paper restart must not be reported as a failure.
        if str(live.get("execution_mode") or "").upper() != "PAPER":
            failures.append(f"execution_mode:{live.get('execution_mode')}")
        if str(live.get("configured_mode") or "").upper() != "PAPER":
            failures.append(f"configured_mode:{live.get('configured_mode')}")
        if live.get("day_live") is not False or live.get("scalp_live") is not False:
            failures.append("real_money_execution_not_confirmed_off")
        if str(data.get("kill_switch_mode") or "").upper() != "RESUME":
            failures.append(f"kill_switch:{data.get('kill_switch_mode')}")
        if str(data.get("account_status") or "").upper() != "HEALTHY":
            failures.append(f"account_status:{data.get('account_status')}")
        if data.get("accounting_healthy") is not True:
            failures.append("accounting_unhealthy")
    code, health = http_json(cfg.task_health_url)
    tasks = (health or {}).get("tasks") or {}
    for name in ("order_book_collector:ws_messages", "agg_trade_collector:ws_messages"):
        if (tasks.get(name) or {}).get("status") != "OK":
            failures.append(f"market_data_stale:{name}")
    if not _learning_running():
        failures.append("learning_not_running")
    wanted = _reboot_kernel_wanted(cfg)
    if wanted is not None and os.uname().release != wanted:
        failures.append(f"kernel:{os.uname().release}:wanted:{wanted}")
    return failures


def _reboot_kernel_wanted(cfg: MaintConfig) -> str | None:
    pkgs = _read_text(Path(f"{cfg.reboot_flag}.pkgs"))
    if not pkgs:
        with contextlib.suppress(OSError, ValueError):
            payload = json.loads(cfg.reboot_marker.read_text())
            pkgs = str(payload.get("pkgs") or "")
    return expected_reboot_kernel(pkgs)


def _learning_running() -> bool:
    try:
        import redis

        raw = redis.Redis(host="127.0.0.1", port=6379, socket_timeout=3).get("ai_learning_stats")
        stats = json.loads(raw) if raw else {}
    except Exception:
        return False
    return stats.get("status") == "active" and bool(stats.get("pipeline_running"))


def post_reboot_verify(cfg: MaintConfig, *, sleep: Callable[[float], None] = time.sleep) -> dict[str, Any]:
    marker = None
    with contextlib.suppress(OSError, ValueError):
        marker = json.loads(cfg.reboot_marker.read_text())
    deadline = time.monotonic() + cfg.post_reboot_timeout_sec
    failures: list[str] = ["not_checked"]
    while time.monotonic() < deadline:
        failures = post_reboot_checks(cfg)
        if not failures:
            break
        sleep(30)
    out = {"verified_utc": _iso(utc_now()), "maintenance_reboot": marker, "ok": not failures, "failures": failures}
    if failures:
        logger.critical("MAINT POST_REBOOT_VERIFY_FAILED %s", json.dumps(out))
    else:
        logger.info("MAINT post_reboot_verified %s", json.dumps(out))
        cfg.reboot_marker.unlink(missing_ok=True)
    return out


# ---------------------------------------------------------------------------------------
# Status
# ---------------------------------------------------------------------------------------


def read_status(cfg: MaintConfig | None = None) -> dict[str, Any]:
    cfg = cfg or MaintConfig()
    try:
        return json.loads(cfg.status_path.read_text())
    except (OSError, ValueError):
        return {}


def maintenance_status_summary(cfg: MaintConfig | None = None) -> dict[str, Any]:
    """Compact block for the portfolio status endpoint."""
    cfg = cfg or MaintConfig()
    s = read_status(cfg)
    disk = s.get("disk_after") or s.get("disk_before") or {}
    backup = s.get("backup_retention") or {}
    reboot = s.get("reboot") or {}
    verified_utc = backup.get("newest_verified_utc")
    newest = newest_verified(list_backups(cfg.backup_dir))
    catalog_utc = newest.manifest.get("verified_utc") if newest else None
    if catalog_utc and (not verified_utc or str(catalog_utc) > str(verified_utc)):
        verified_utc = catalog_utc
    return {
        "last_maintenance_utc": s.get("finished_utc"),
        "dry_run": s.get("dry_run"),
        "disk_mode": disk.get("mode"),
        "disk_used_pct": disk.get("fs_used_pct"),
        "free_gb": disk.get("fs_free_gb"),
        "live_db_gb": round((disk.get("live_db_bytes") or 0) / GIB, 3) if disk else None,
        "backup_gb": round((disk.get("backup_bytes") or 0) / GIB, 3) if disk else None,
        "backup_unmanaged_gb": round((backup.get("unmanaged_bytes") or 0) / GIB, 3) if backup else None,
        "last_backup_verified_utc": verified_utc,
        "last_retention_run_utc": s.get("finished_utc") if backup else None,
        "bytes_reclaimed": s.get("bytes_reclaimed"),
        "reboot_required": reboot.get("reboot_required"),
        "reboot_deferral_reason": reboot.get("deferral_reason"),
        "last_post_reboot_verify": s.get("post_reboot_verify"),
        "errors": s.get("errors") or [],
    }


# ---------------------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------------------


def _run_owner_task(cfg: MaintConfig, task: str, *args: str) -> dict[str, Any]:
    """Run a DB task as the app owner so no root-owned -wal/-shm/backup files appear."""
    script = cfg.repo / "scripts" / "mystic_maintenance.py"
    # Only the existing privileged maintenance orchestrator can mount a
    # private compressed staging image. The SQLite workers remain the app
    # owner; no production database is mounted or formatted.
    if task == "backup-create" and "--dry-run" not in args and cfg.single_verified_backup and os.geteuid() == 0 and cfg.live_db.is_file():
        needed = int((cfg.live_db.stat().st_size + _size(Path(f"{cfg.live_db}-wal"))) * 1.05) + cfg.backup_free_reserve_bytes
        disk_path = cfg.backup_dir
        while not disk_path.exists() and disk_path != disk_path.parent:
            disk_path = disk_path.parent
        helper = cfg.repo / "scripts" / "mystic_compressed_physical_backup.py"
        resume_stage = any(cfg.backup_dir.parent.glob(".rolling-physical-*"))
        use_staging = resume_stage or cfg.live_db.stat().st_size >= GIB or shutil.disk_usage(disk_path).free < needed
        tools_ready = helper.is_file() and all(shutil.which(tool) for tool in ("unshare", "mkfs.btrfs", "mount", "umount", "losetup", "runuser", "nice", "ionice", "timeout"))
        if resume_stage and not tools_ready:
            return {"status": "error", "error": "existing physical stage requires its compressed backup tools"}
        if use_staging and tools_ready:
            cmd = [
                "unshare",
                "--mount",
                "--propagation",
                "private",
                sys.executable,
                str(helper),
                "--source",
                str(cfg.live_db),
                "--directory",
                str(cfg.backup_dir),
                "--owner",
                cfg.owner,
                "--reserve",
                str(max(cfg.backup_free_reserve_bytes, 3 * GIB)),
            ]
            res = subprocess.run(cmd, capture_output=True, text=True, cwd=str(cfg.repo), check=False)
            try:
                return json.loads(res.stdout.strip().splitlines()[-1])
            except (IndexError, ValueError):
                return {"status": "error", "error": f"compressed backup rc={res.returncode} {res.stderr.strip()[-300:]}"}
    cmd = [sys.executable, str(script), task, *args]
    if os.geteuid() == 0 and cfg.owner != "root":
        cmd = ["runuser", "-u", cfg.owner, "--", "nice", "-n", "19", "ionice", "-c3", *cmd]
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "MAINT_INSIDE_LOCK": "1"}
    res = subprocess.run(cmd, capture_output=True, text=True, cwd=str(cfg.repo), env=env, check=False)
    try:
        return json.loads(res.stdout.strip().splitlines()[-1])
    except (IndexError, ValueError):
        return {"status": "error", "error": f"rc={res.returncode} {res.stderr.strip()[-300:]}"}


def run_maintenance(
    cfg: MaintConfig,
    *,
    dry_run: bool,
    allow_reboot: bool = True,
    owner_task: Callable[..., dict[str, Any]] | None = None,
    reboot_fn: Callable[..., dict[str, Any]] | None = None,
) -> dict[str, Any]:
    owner_task = owner_task or (lambda task, *a: _run_owner_task(cfg, task, *a))
    started = utc_now()
    report: dict[str, Any] = {"started_utc": _iso(started), "dry_run": dry_run, "errors": []}
    try:
        with maintenance_lock(cfg.lock_path):
            before = disk_snapshot(cfg)
            report["disk_before"] = before
            mode = before["mode"]
            if mode == "critical":
                logger.critical("MAINT DISK_CRITICAL used_pct=%s free_gb=%s", before["fs_used_pct"], before["fs_free_gb"])
            lock = deploy_lock_held(cfg)
            if lock is not None:
                report["skipped"] = f"deploy_lock_held:{lock}"
                report["disk_after"] = before
                return _finish(cfg, report, dry_run=dry_run)
            opened = open_paths()
            report["permissions"] = harden_permissions(cfg, dry_run=dry_run)
            report["backup_stage_cleanup"] = reclaim_abandoned_backup_stages(cfg, dry_run=dry_run)
            report["temp"] = clean_temp(cfg, mode=mode, dry_run=dry_run, opened=opened)
            report["logs"] = apply_log_retention(cfg, mode=mode, dry_run=dry_run, opened=opened)
            report["errors"] += report["logs"].get("errors", [])
            report["paper_ledger_backup"] = owner_task("backup-paper-ledgers", *(["--dry-run"] if dry_run else []))
            if report["paper_ledger_backup"].get("status") == "error":
                report["errors"].append("paper_ledger_backup_failed")
            if backup_due(cfg):
                report["backup_create"] = owner_task("backup-create", *(["--dry-run"] if dry_run else []))
                if report["backup_create"].get("status") == "error":
                    report["errors"].append(f"backup: {report['backup_create'].get('error')}")
                elif report["backup_create"].get("status") == "skipped":
                    report["errors"].append(f"backup_due_not_written: {report['backup_create'].get('reason')}")
            report["backup_verify"] = owner_task("backup-verify", *(["--dry-run"] if dry_run else []))
            if report["backup_verify"].get("status") == "error":
                report["errors"].append(f"backup_verify: {report['backup_verify'].get('error')}")
            report["backup_adopt"] = owner_task("backup-adopt", *(["--dry-run"] if dry_run else []))
            if report["backup_adopt"].get("status") == "error":
                report["errors"].append(f"backup_adopt: {report['backup_adopt'].get('error')}")
            # In-process (root) so files held open by any user's process are visible.
            report["backup_retention"] = apply_backup_retention(cfg, mode=mode, dry_run=dry_run, opened=opened)
            report["errors"] += report["backup_retention"].get("errors", [])
            report["db"] = owner_task("db-report", *(["--dry-run"] if dry_run else []))
            if mode in ("aggressive", "critical"):
                report["db_retention"] = owner_task("db-retention", *(["--dry-run"] if dry_run else []))
            after = disk_snapshot(cfg)
            report["disk_after"] = after
            report["bytes_reclaimed"] = max(0, after["fs_free_bytes"] - before["fs_free_bytes"]) if not dry_run else 0
            report["bytes_reclaimable_dry_run"] = sum(int((report.get(k) or {}).get("bytes_reclaimed") or 0) for k in ("temp", "logs", "backup_retention")) if dry_run else None
            if allow_reboot:
                report["reboot"] = (reboot_fn or (lambda: maybe_reboot(cfg, dry_run=dry_run, make_backup=lambda: owner_task("backup-create"))))()
            else:
                report["reboot"] = {"reboot_required": cfg.reboot_flag.exists(), "deferral_reason": "reboot_disabled_for_run"}
            return _finish(cfg, report, dry_run=dry_run)
    except MaintenanceLockBusyError:
        logger.info("MAINT skipped: another maintenance run holds %s", cfg.lock_path)
        return {"skipped": "maintenance_lock_busy", "dry_run": dry_run}


def _finish(cfg: MaintConfig, report: dict[str, Any], *, dry_run: bool) -> dict[str, Any]:
    report["finished_utc"] = _iso(utc_now())
    prev = read_status(cfg)
    if "post_reboot_verify" in prev and "post_reboot_verify" not in report:
        report["post_reboot_verify"] = prev["post_reboot_verify"]
    # A deploy-lock skip returns before retention runs. Replacing the status
    # file with that partial report cleared newest_verified_utc (Ocean 2026-10-05
    # 01:17) even though verified backups were still in the catalog.
    if "backup_retention" not in report and prev.get("backup_retention"):
        report["backup_retention"] = prev["backup_retention"]
    if not dry_run:
        _write_json_atomic(cfg.status_path, report, mode=0o644)
        _chown(cfg.status_path, cfg.owner)
    return report


def record_post_reboot(cfg: MaintConfig, result: dict[str, Any]) -> None:
    s = read_status(cfg)
    s["post_reboot_verify"] = result
    if not result.get("ok"):
        s.setdefault("errors", []).append("post_reboot_verify_failed")
    _write_json_atomic(cfg.status_path, s, mode=0o644)
    _chown(cfg.status_path, cfg.owner)
