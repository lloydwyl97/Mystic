"""Production maintenance: retention safety, temp patterns, disk thresholds, reboot gate."""

from __future__ import annotations

import json
import os
import sqlite3
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from backend.services import mystic_maintenance as m

NOW = datetime(2026, 10, 3, 12, 0, tzinfo=timezone.utc)


@pytest.fixture
def cfg(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    home = tmp_path / "home"
    tmp = tmp_path / "tmp"
    for d in (repo / "logs", repo / "scripts", home / "backups" / "db", tmp):
        d.mkdir(parents=True)
    monkeypatch.setenv("MAINT_LIVE_DB", str(repo / "mystic_trading.db"))
    monkeypatch.delenv("MAINT_BACKUP_DIR", raising=False)
    monkeypatch.delenv("MAINT_STATUS_PATH", raising=False)
    c = m.MaintConfig()
    c.repo, c.home, c.tmp_dir = repo, home, tmp
    c.lock_path = tmp_path / "run" / "maint.lock"
    c.deploy_locks = (tmp_path / "run" / "deploy.lock", tmp / "mystic_maintenance.lock")
    c.reboot_flag = tmp_path / "reboot-required"
    c.owner = "nobody-such-user"
    # Historical generation-policy tests deliberately cover the opt-out.
    c.single_verified_backup = False
    return c


def _live_db(cfg, rows=50):
    conn = sqlite3.connect(cfg.live_db)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("CREATE TABLE paper_trades (id INTEGER PRIMARY KEY, v TEXT)")
    conn.executemany("INSERT INTO paper_trades (v) VALUES (?)", [(f"row{i}" * 20,) for i in range(rows)])
    conn.commit()
    conn.close()


def _fake_backup(cfg, ts: datetime, *, verified=True, compressed=False, payload=b"x" * 64) -> Path:
    name = m.backup_name(ts) + (".gz" if compressed else "")
    p = cfg.backup_dir / name
    p.write_bytes(payload)
    if verified:
        manifest = {"integrity": "ok", "sha256": "f" * 64, "verified_utc": m._iso(ts), "bytes": len(payload)}
        m.manifest_path_for(p).write_text(json.dumps(manifest))
    return p


def _old(path: Path, hours: float) -> None:
    t = time.time() - hours * 3600
    os.utime(path, (t, t))


# --- backup retention -------------------------------------------------------------


def test_retention_keeps_newest_and_generations(cfg):
    paths = [_fake_backup(cfg, NOW - timedelta(days=d), compressed=d > 0) for d in range(0, 30)]
    backups = m.list_backups(cfg.backup_dir)
    keep = m.select_retained(backups, now=NOW, keep_hourly=24, keep_daily=3, keep_weekly=2, pinned=set())
    assert paths[0] in keep
    assert {paths[0], paths[1], paths[2]} <= keep
    assert len(keep) <= 1 + 3 + 2
    assert paths[29] not in keep


def test_retention_never_deletes_newest_pinned_recent_unverified_or_open(cfg):
    newest = _fake_backup(cfg, NOW)
    fallback = _fake_backup(cfg, NOW - timedelta(days=1), compressed=True)
    pinned = _fake_backup(cfg, NOW - timedelta(days=40), compressed=True)
    unverified = _fake_backup(cfg, NOW, verified=False)
    opened = _fake_backup(cfg, NOW - timedelta(days=42), compressed=True)
    doomed = _fake_backup(cfg, NOW - timedelta(days=43), compressed=True)
    (cfg.backup_dir / m.PIN_FILE).write_text(f"# forensic\n{pinned.name}\n")
    out = m.apply_backup_retention(cfg, mode="aggressive", dry_run=False, opened={os.path.realpath(opened)}, now=NOW, compress=lambda _b: {"status": "ok"})
    for p in (newest, fallback, pinned, unverified, opened):
        assert p.exists(), p
    assert not doomed.exists()
    assert not m.manifest_path_for(doomed).exists()
    assert any(a["action"] == "skip_open_backup" for a in out["actions"])


def test_ancient_unverified_backup_does_not_pin_disk_when_two_verified_exist(cfg):
    newest = _fake_backup(cfg, NOW)
    fallback = _fake_backup(cfg, NOW - timedelta(days=1), compressed=True)
    ancient = _fake_backup(cfg, NOW - timedelta(days=41), verified=False, compressed=True)
    out = m.apply_backup_retention(cfg, mode="normal", dry_run=False, opened=set(), now=NOW, compress=lambda _b: {"status": "ok"})
    assert newest.exists() and fallback.exists()
    assert not ancient.exists()
    assert any(a["action"] == "delete_backup" and a["path"].endswith(ancient.name) for a in out["actions"])


def test_single_verified_backup_keeps_an_unverified_file(cfg):
    only = _fake_backup(cfg, NOW)
    extra = _fake_backup(cfg, NOW - timedelta(days=41), verified=False, compressed=True)
    m.apply_backup_retention(cfg, mode="normal", dry_run=False, opened=set(), now=NOW, compress=lambda _b: {"status": "ok"})
    assert only.exists() and extra.exists()


def test_archive_copies_are_removed_once_two_verified_backups_exist(cfg):
    _fake_backup(cfg, NOW)
    _fake_backup(cfg, NOW - timedelta(days=1), compressed=True)
    archive = cfg.home / "backups" / "archive"
    archive.mkdir()
    old = archive / "mystic_trading.db.pre_audit_20260929T142427Z.gz"
    old.write_bytes(b"old-archive")
    side = archive / "mystic_trading.db.pre_audit_20260929T142427Z.sha256"
    side.write_bytes(b"abc")
    young = archive / "mystic_trading.db.just_written.gz"
    young.write_bytes(b"young")
    stamp = (NOW - timedelta(days=40)).timestamp()
    os.utime(old, (stamp, stamp))
    os.utime(side, (stamp, stamp))
    dry = m.apply_backup_retention(cfg, mode="normal", dry_run=True, opened=set(), now=NOW, compress=lambda _b: {"status": "ok"})
    assert old.exists() and any(a["action"] == "delete_archive" for a in dry["actions"])
    m.apply_backup_retention(cfg, mode="normal", dry_run=False, opened=set(), now=NOW, compress=lambda _b: {"status": "ok"})
    assert not old.exists() and not side.exists()
    assert young.exists()


def test_archive_is_kept_when_only_one_verified_backup_exists(cfg):
    _fake_backup(cfg, NOW)
    archive = cfg.home / "backups" / "archive"
    archive.mkdir()
    old = archive / "mystic_trading.db.pre_audit_20260929T142427Z.gz"
    old.write_bytes(b"only-copy-besides-one")
    stamp = (NOW - timedelta(days=40)).timestamp()
    os.utime(old, (stamp, stamp))
    m.apply_backup_retention(cfg, mode="normal", dry_run=False, opened=set(), now=NOW, compress=lambda _b: {"status": "ok"})
    assert old.exists()


def test_failed_backup_leaves_the_previous_verified_file(cfg, monkeypatch):
    previous = _fake_backup(cfg, NOW - timedelta(days=1))
    _live_db(cfg)
    monkeypatch.setattr(m, "sqlite_integrity", lambda _p: "corrupt")
    res = m.create_backup(cfg, dry_run=False)
    assert res["status"] == "error"
    assert previous.exists()
    assert m.list_backups(cfg.backup_dir)[0].path == previous


def test_partial_backup_is_not_a_catalog_entry(cfg):
    _fake_backup(cfg, NOW)
    partial = cfg.backup_dir / (m.backup_name(NOW - timedelta(hours=3)) + ".partial")
    partial.write_bytes(b"not-finished")
    names = {b.path.name for b in m.list_backups(cfg.backup_dir)}
    assert partial.name not in names
    assert partial.exists()


def test_thirty_cycles_stay_within_the_generation_cap(cfg):
    for day in range(30):
        _fake_backup(cfg, NOW - timedelta(days=day), compressed=day > 0)
    backups = m.list_backups(cfg.backup_dir)
    keep = m.select_retained(backups, now=NOW, keep_hourly=24, keep_daily=3, keep_weekly=2, pinned=set(), unverified_max_age=timedelta(days=14))
    assert len(keep) <= 5


def test_retention_ignores_files_it_did_not_create(cfg):
    _fake_backup(cfg, NOW)
    foreign = cfg.backup_dir / "mystic_trading.db.pre_audit_20260929T142427Z"
    foreign.write_bytes(b"keep me")
    partial = cfg.backup_dir / (m.backup_name(NOW - timedelta(days=50)) + ".partial")
    partial.write_bytes(b"in flight")
    m.apply_backup_retention(cfg, mode="critical", dry_run=False, opened=set(), now=NOW, compress=lambda _b: {"status": "ok"})
    assert foreign.exists() and partial.exists()


def test_backup_create_verify_compress_round_trip(cfg):
    _live_db(cfg)
    res = m.create_backup(cfg, dry_run=False)
    assert res["status"] == "ok", res
    [info] = m.list_backups(cfg.backup_dir)
    assert info.verified and not info.compressed
    assert oct(info.path.stat().st_mode & 0o777) == "0o600"
    assert sorted(p.name for p in cfg.backup_dir.iterdir()) == sorted([info.path.name, info.manifest_path.name])
    conn = sqlite3.connect(info.path)
    assert conn.execute("PRAGMA journal_mode").fetchone()[0] == "delete"
    assert conn.execute("SELECT COUNT(*) FROM paper_trades").fetchone()[0] == 50
    conn.close()
    out = m.compress_backup(info, owner=cfg.owner)
    assert out["status"] == "ok"
    [gz] = m.list_backups(cfg.backup_dir)
    assert gz.compressed and gz.manifest["compressed"] is True
    assert m.sha256_file(gz.path, opener=lambda p: __import__("gzip").open(p, "rb")) == info.manifest["sha256"]


def test_backup_skips_when_disk_cannot_hold_it(cfg, monkeypatch):
    _live_db(cfg)
    cfg.backup_free_reserve_bytes = 10**18
    res = m.create_backup(cfg, dry_run=False)
    assert res["status"] == "skipped"
    assert m.list_backups(cfg.backup_dir) == []


def test_backup_rejects_corrupt_copy(cfg, monkeypatch):
    _live_db(cfg)
    monkeypatch.setattr(m, "sqlite_integrity", lambda _p: "*** page 3: btree corrupt")
    res = m.create_backup(cfg, dry_run=False)
    assert res["status"] == "error"
    assert list(cfg.backup_dir.iterdir()) == []


def test_compress_aborts_if_source_changed(cfg):
    p = _fake_backup(cfg, NOW - timedelta(days=5))
    [info] = m.list_backups(cfg.backup_dir)
    out = m.compress_backup(info, owner=cfg.owner)
    assert out["status"] == "error"
    assert p.exists() and not p.with_name(p.name + ".gz").exists()


# --- temp + logs --------------------------------------------------------------------


def test_temp_cleanup_only_old_unopened_mystic_patterns(cfg):
    t = cfg.tmp_dir
    old_mystic = t / "replay_copy.db"
    young_mystic = t / "scalp_slim.db"
    foreign = t / "systemd-private-abc"
    generic = t / "st.json"
    legacy_lock = t / "mystic_maintenance.lock"
    pid = t / "mystic_ai_learning.pid"
    monitor = t / "mystic_monitor_run_until_epoch"
    open_one = t / "ocean_profit.json"
    keep = (young_mystic, foreign, generic, legacy_lock, pid, monitor, open_one)
    for p in (old_mystic, young_mystic, generic, legacy_lock, pid, monitor, open_one):
        p.write_text("x")
    foreign.mkdir()
    for p in (old_mystic, foreign, generic, legacy_lock, pid, monitor, open_one):
        _old(p, 72)
    out = m.clean_temp(cfg, mode="normal", dry_run=False, opened={os.path.realpath(open_one)})
    assert not old_mystic.exists()
    for p in keep:
        assert p.exists(), p
    assert out["bytes_reclaimed"] == 1


def test_aggressive_mode_shortens_temp_age(cfg):
    p = cfg.tmp_dir / "day_scratch.json"
    p.write_text("x")
    _old(p, 3)
    m.clean_temp(cfg, mode="normal", dry_run=False, opened=set())
    assert p.exists()
    m.clean_temp(cfg, mode="aggressive", dry_run=False, opened=set())
    assert not p.exists()


def test_log_snapshots_compressed_then_expired(cfg):
    logs = cfg.logs_dir
    snap = logs / "mystic_portfolio.log.pre_ca07c60"
    snap.write_text("line\n" * 1000)
    _old(snap, 48)
    active = logs / "mystic_portfolio.log"
    active.write_text("live")
    _old(active, 24 * 30)
    old_gz = logs / "mystic_portfolio.log.pre_old.gz"
    old_gz.write_bytes(b"gz")
    _old(old_gz, 24 * 20)
    m.apply_log_retention(cfg, mode="normal", dry_run=False, opened={os.path.realpath(active)})
    assert not snap.exists() and (logs / "mystic_portfolio.log.pre_ca07c60.gz").exists()
    assert active.exists()  # open by a process: never touched
    assert not old_gz.exists()


# --- disk guard ---------------------------------------------------------------------


@pytest.mark.parametrize(("pct", "mode"), [(10, "normal"), (74.9, "normal"), (75, "normal"), (85, "aggressive"), (91.9, "aggressive"), (92, "critical"), (99, "critical")])
def test_disk_thresholds(cfg, pct, mode):
    assert m.disk_mode(pct, cfg) == mode


# --- DB retention -------------------------------------------------------------------


def test_db_retention_uses_only_existing_policies_and_never_vacuums(tmp_path):
    from backend.services import sqlite_large_table_retention as r

    db = tmp_path / "t.db"
    conn = sqlite3.connect(db)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("CREATE TABLE ai_context_snapshots (id INTEGER PRIMARY KEY, ts_utc TEXT, blob TEXT)")
    conn.execute("CREATE TABLE paper_trades (id INTEGER PRIMARY KEY, created_at TEXT)")
    conn.execute("CREATE TABLE trade_learning_outcomes (id INTEGER PRIMARY KEY, created_at TEXT)")
    old = (datetime.now(timezone.utc) - timedelta(days=60)).isoformat()
    new = datetime.now(timezone.utc).isoformat()
    conn.executemany("INSERT INTO ai_context_snapshots (ts_utc, blob) VALUES (?, ?)", [(old, "x" * 500)] * 300 + [(new, "y" * 500)] * 10)
    conn.executemany("INSERT INTO paper_trades (created_at) VALUES (?)", [(old,)] * 20)
    conn.executemany("INSERT INTO trade_learning_outcomes (created_at) VALUES (?)", [(old,)] * 20)
    conn.commit()
    conn.close()
    assert "paper_trades" in r.PROTECTED_TABLES
    assert "trade_learning_outcomes" not in {p.table for p in r.RETENTION_POLICIES}
    out = m.db_table_retention(db, dry_run=False)
    t = out["tables"]["ai_context_snapshots"]
    assert (t["rows_before"], t["removed"], t["remaining"]) == (310, 300, 10)
    assert "paper_trades" not in out["tables"] and "trade_learning_outcomes" not in out["tables"]
    conn = sqlite3.connect(db)
    assert conn.execute("SELECT COUNT(*) FROM paper_trades").fetchone()[0] == 20
    assert conn.execute("SELECT COUNT(*) FROM trade_learning_outcomes").fetchone()[0] == 20
    conn.close()
    assert out["vacuum"] == "not_run"
    assert out["pages_after"] == out["pages_before"]  # space reused, file not rewritten


def test_db_report_reports_wal_and_checkpoints_only_when_large(cfg):
    _live_db(cfg)
    out = m.db_report(cfg.live_db, checkpoint_threshold_bytes=10**12, dry_run=False)
    assert out["journal_mode"] == "wal" and "checkpoint" not in out
    out = m.db_report(cfg.live_db, checkpoint_threshold_bytes=0, dry_run=False)
    assert out["checkpoint"]["mode"] == "PASSIVE"


# --- reboot gate --------------------------------------------------------------------


def _status(**over):
    data = {
        "positions_count": 0,
        "trailing_buy_intents": [],
        "exit_blocked_positions": [],
        "account_status": "HEALTHY",
        "accounting_healthy": True,
        "equity_invariant_ok": True,
        "dust_positions": [],
    }
    data.update(over)
    return {"success": True, "data": data}


def _gate(status=None, *, orders=0, code=200, lock=None, required=True):
    return m.evaluate_reboot_gate(reboot_required=required, deploy_lock=lock, status_code=code, status=status or _status(), open_orders=orders)


def test_gate_passes_when_flat_and_healthy():
    assert _gate() == []


def test_dust_does_not_block_reboot():
    assert _gate(_status(dust_positions=[{"symbol": "SOLUSDT", "value": 0.4}], dust_market_value=0.4)) == []


@pytest.mark.parametrize(
    ("kwargs", "reason"),
    [
        ({"status": _status(positions_count=1)}, "active_positions:1"),
        ({"orders": 2}, "open_exchange_orders:2"),
        ({"orders": None}, "open_orders_unknown"),
        ({"status": _status(account_status="DEGRADED")}, "account_status:DEGRADED"),
        ({"status": _status(accounting_healthy=False)}, "accounting_unhealthy"),
        ({"status": _status(trailing_buy_intents=[{"symbol": "BTCUSDT"}])}, "trailing_buy_intents:1"),
        ({"code": 503, "status": {}}, "status_unavailable:503"),
        ({"lock": Path("/run/mystic/deploy.lock")}, "deploy_lock_held:/run/mystic/deploy.lock"),
        ({"required": False}, "reboot_not_required"),
    ],
)
def test_gate_blocks(kwargs, reason):
    assert reason in _gate(**kwargs)


def _reboot_harness(cfg, *, statuses, orders=0, exposure=None, arm=None, clear=None, checkpoint=None):
    calls = {"reboot": 0, "backup": 0, "arm": 0, "clear": 0}
    seq = iter(statuses)
    seen = exposure if exposure is not None else (lambda: [])

    def backup():
        calls["backup"] += 1
        _fake_backup(cfg, m.utc_now().replace(microsecond=0))
        return {"status": "ok"}

    def _arm():
        calls["arm"] += 1
        if arm is not None:
            return arm()
        return {"armed": True, "we_set": True, "previous_mode": "RESUME", "previous_reason": ""}

    def _clear():
        calls["clear"] += 1
        return True if clear is None else clear()

    out = m.maybe_reboot(
        cfg,
        dry_run=False,
        fetch_status=lambda: (200, next(seq)),
        open_orders=lambda: orders,
        make_backup=backup,
        reboot=lambda: calls.__setitem__("reboot", calls["reboot"] + 1),
        held_pending=lambda: [],
        upgrade_held=lambda _pkgs: {},
        exposure=seen,
        arm_barrier=_arm,
        clear_barrier=_clear,
        checkpoint=checkpoint or (lambda: {"ok": True}),
        sleep=lambda _seconds: None,
    )
    return out, calls


def test_reboot_takes_backup_then_rechecks_then_reboots(cfg):
    cfg.reboot_flag.write_text("*** System restart required ***")
    out, calls = _reboot_harness(cfg, statuses=[_status(), _status(), _status()])
    assert calls["reboot"] == 1 and calls["backup"] == 1 and calls["arm"] == 1 and calls["clear"] == 0
    assert out["rebooted"] is True
    assert json.loads(cfg.reboot_marker.read_text())["reason"] == "reboot-required"


def test_busy_checkpoint_defers_and_clears_the_barrier(cfg):
    cfg.reboot_flag.write_text("x")
    out, calls = _reboot_harness(cfg, statuses=[_status(), _status(), _status()], checkpoint=lambda: {"ok": False, "busy": 1})
    assert calls["reboot"] == 0 and calls["arm"] == 1 and calls["clear"] == 1
    assert out["deferral_reason"] == "wal_checkpoint:busy"


def test_position_opened_during_backup_defers_reboot(cfg):
    cfg.reboot_flag.write_text("x")
    out, calls = _reboot_harness(cfg, statuses=[_status(), _status(positions_count=1)])
    assert calls["reboot"] == 0
    assert out["deferral_reason"] == "active_positions:1"


def test_buy_intent_during_backup_defers_reboot(cfg):
    cfg.reboot_flag.write_text("x")
    seen = iter([[], ["unresolved_buy:PENDING:1"]])
    out, calls = _reboot_harness(cfg, statuses=[_status(), _status()], exposure=lambda: next(seen))
    assert calls["reboot"] == 0 and calls["backup"] == 1 and calls["arm"] == 0
    assert out["deferral_reason"] == "unresolved_buy:PENDING:1"


def test_lost_ack_buy_defers_reboot(cfg):
    cfg.reboot_flag.write_text("x")
    out, calls = _reboot_harness(cfg, statuses=[_status(), _status()], exposure=lambda: ["unresolved_buy:ACKED:1"])
    assert calls == {"reboot": 0, "backup": 0, "arm": 0, "clear": 0}
    assert "unresolved_buy:ACKED:1" in out["deferral_reason"]


def test_partial_buy_defers_reboot(cfg):
    cfg.reboot_flag.write_text("x")
    out, calls = _reboot_harness(cfg, statuses=[_status(), _status()], exposure=lambda: ["unresolved_buy:PARTIAL:1"])
    assert calls["reboot"] == 0 and calls["backup"] == 0
    assert "unresolved_buy:PARTIAL:1" in out["deferral_reason"]


def test_working_sell_defers_reboot(cfg):
    cfg.reboot_flag.write_text("x")
    out, calls = _reboot_harness(cfg, statuses=[_status(), _status()], exposure=lambda: ["working_sell:WORKING:1"])
    assert calls["reboot"] == 0
    assert "working_sell:WORKING:1" in out["deferral_reason"]


def test_intent_after_barrier_cancels_reboot_and_clears_pause(cfg):
    cfg.reboot_flag.write_text("x")
    seen = iter([[], [], ["unresolved_buy:PENDING:1"]])
    out, calls = _reboot_harness(cfg, statuses=[_status(), _status(), _status()], exposure=lambda: next(seen))
    assert calls["reboot"] == 0 and calls["arm"] == 1 and calls["clear"] == 1
    assert out["deferral_reason"] == "unresolved_buy:PENDING:1"
    assert out["rebooted"] is False


def test_fee_pending_sell_defers_even_when_positions_are_zero(cfg):
    cfg.reboot_flag.write_text("x")
    out, calls = _reboot_harness(cfg, statuses=[_status(), _status()], exposure=lambda: ["sell_fee_pending:1"])
    assert calls["reboot"] == 0
    assert "sell_fee_pending:1" in out["deferral_reason"]


def _ledger(db: Path, mode: str = "RESUME", reason: str = "") -> None:
    conn = sqlite3.connect(db)
    conn.execute("CREATE TABLE portfolio_engine_ledger (id INTEGER PRIMARY KEY, kill_switch_mode TEXT, kill_switch_reason TEXT, last_updated TEXT)")
    conn.execute("INSERT INTO portfolio_engine_ledger (id, kill_switch_mode, kill_switch_reason) VALUES (1, ?, ?)", (mode, reason))
    conn.commit()
    conn.close()


def test_barrier_blocks_new_buys_and_a_later_intent_is_visible(cfg):
    _live_db(cfg)
    _ledger(cfg.live_db)
    conn = sqlite3.connect(cfg.live_db)
    conn.execute(
        """
        CREATE TABLE strategy_order_intents (
            side TEXT, status TEXT, created_at REAL
        )
        """
    )
    conn.commit()
    conn.close()
    assert m.reboot_exposure(cfg.live_db) == []
    armed = m.arm_maintenance_reboot_barrier(cfg.live_db)
    assert armed["we_set"] is True
    row = sqlite3.connect(cfg.live_db).execute("SELECT kill_switch_mode, kill_switch_reason FROM portfolio_engine_ledger WHERE id=1").fetchone()
    assert row == ("PAUSE_BUYS", "MAINTENANCE_REBOOT")
    conn = sqlite3.connect(cfg.live_db)
    conn.execute("INSERT INTO strategy_order_intents (side, status, created_at) VALUES ('BUY', 'PENDING', 1)")
    conn.commit()
    conn.close()
    assert any(item.startswith("unresolved_buy:PENDING") for item in m.reboot_exposure(cfg.live_db))
    assert m.clear_maintenance_reboot_barrier(cfg.live_db) is True
    row = sqlite3.connect(cfg.live_db).execute("SELECT kill_switch_mode FROM portfolio_engine_ledger WHERE id=1").fetchone()
    assert row == ("RESUME",)


def test_operator_pause_is_not_cleared_when_reboot_is_deferred(cfg):
    _live_db(cfg)
    _ledger(cfg.live_db, "PAUSE_BUYS", "operator")
    armed = m.arm_maintenance_reboot_barrier(cfg.live_db)
    assert armed["operator_pause"] is True and armed["we_set"] is False
    assert m.clear_maintenance_reboot_barrier(cfg.live_db) is False
    row = sqlite3.connect(cfg.live_db).execute("SELECT kill_switch_mode, kill_switch_reason FROM portfolio_engine_ledger WHERE id=1").fetchone()
    assert row == ("PAUSE_BUYS", "operator")


def test_release_waits_for_ownership_recovery():
    assert m.release_maintenance_reboot_barrier("PAUSE_BUYS", "MAINTENANCE_REBOOT", ownership_known=False) is None
    assert m.release_maintenance_reboot_barrier("PAUSE_BUYS", "operator", ownership_known=True) is None
    assert m.release_maintenance_reboot_barrier("PAUSE_BUYS", "MAINTENANCE_REBOOT", ownership_known=True) == ("RESUME", "")


def test_partial_file_is_ignored_when_a_reboot_interrupts_backup(cfg):
    partial = cfg.backup_dir / (m.backup_name(NOW) + ".partial")
    partial.write_bytes(b"truncated")
    assert m.list_backups(cfg.backup_dir) == []
    assert m.newest_verified([]) is None


def test_open_order_defers_reboot_without_backup(cfg):
    cfg.reboot_flag.write_text("x")
    out, calls = _reboot_harness(cfg, statuses=[_status()], orders=1)
    assert calls["reboot"] == 0 and calls["backup"] == 0
    assert "open_exchange_orders:1" in out["deferral_reason"]


def test_no_reboot_when_not_required(cfg):
    out, calls = _reboot_harness(cfg, statuses=[])
    assert calls["reboot"] == 0 and calls["backup"] == 0 and out["reboot_required"] is False


def test_held_redis_upgrade_is_reported_and_does_not_reboot(cfg):
    calls = {"reboot": 0, "upgrade": 0}

    def upgrade(pkgs):
        calls["upgrade"] += 1
        return {"packages": pkgs}

    out = m.maybe_reboot(
        cfg,
        dry_run=False,
        fetch_status=lambda: (200, _status()),
        open_orders=lambda: 0,
        make_backup=lambda: {"status": "ok"},
        reboot=lambda: calls.__setitem__("reboot", calls["reboot"] + 1),
        held_pending=lambda: ["redis-server", "redis-tools"],
        upgrade_held=upgrade,
    )
    assert out["reboot_required"] is False and out["rebooted"] is False
    assert out["held_upgrades"] == ["redis-server", "redis-tools"]
    assert calls == {"reboot": 0, "upgrade": 0}
    assert not cfg.reboot_marker.exists()


# --- orchestration ------------------------------------------------------------------


def test_maintenance_lock_is_exclusive(cfg):
    with m.maintenance_lock(cfg.lock_path), pytest.raises(m.MaintenanceLockBusyError), m.maintenance_lock(cfg.lock_path):
        pass
    with m.maintenance_lock(cfg.lock_path):
        pass  # released after the first holder exits


def test_concurrent_run_is_skipped(cfg):
    with m.maintenance_lock(cfg.lock_path):
        out = m.run_maintenance(cfg, dry_run=False, owner_task=lambda *_a: {}, reboot_fn=lambda: {})
    assert out["skipped"] == "maintenance_lock_busy"


def _populate(cfg):
    _live_db(cfg)
    tmp_old = cfg.tmp_dir / "rebuild_30a9a4f.log"
    tmp_old.write_text("x")
    _old(tmp_old, 72)
    snap = cfg.logs_dir / "mystic_portfolio.log.pre_x"
    snap.write_text("x")
    _old(snap, 72)
    base = m.utc_now().replace(microsecond=0) - timedelta(days=2)
    for d in range(0, 20):
        _fake_backup(cfg, base - timedelta(days=d), compressed=True)
    env = cfg.repo / ".env"
    env.write_text("SECRET=1")
    env.chmod(0o644)
    return [tmp_old, snap, env, *cfg.backup_dir.iterdir()]


def _owner_task_direct(cfg):
    def run(task, *args):
        dry = "--dry-run" in args
        if task == "backup-create":
            return m.create_backup(cfg, dry_run=dry)
        if task == "backup-paper-ledgers":
            return m.backup_paper_ledgers(cfg, dry_run=dry)
        if task == "db-report":
            return m.db_report(cfg.live_db, checkpoint_threshold_bytes=cfg.wal_checkpoint_bytes, dry_run=dry)
        return m.db_table_retention(cfg.live_db, dry_run=dry)

    return run


def test_dry_run_deletes_nothing(cfg):
    files = _populate(cfg)
    before = {p: (p.stat().st_size, p.stat().st_mode) for p in files}
    out = m.run_maintenance(cfg, dry_run=True, owner_task=_owner_task_direct(cfg), reboot_fn=lambda: {"deferral_reason": "dry_run"})
    after = {p: (p.stat().st_size, p.stat().st_mode) for p in files}
    assert before == after
    assert not cfg.status_path.exists()
    assert out["temp"]["actions"] and out["backup_retention"]["actions"]
    assert all(a["dry_run"] for a in out["temp"]["actions"] + out["backup_retention"]["actions"] + out["permissions"])


def test_real_run_cleans_and_writes_status(cfg):
    files = _populate(cfg)
    out = m.run_maintenance(cfg, dry_run=False, owner_task=_owner_task_direct(cfg), reboot_fn=lambda: {"reboot_required": False, "deferral_reason": None})
    assert not files[0].exists()
    assert (cfg.logs_dir / "mystic_portfolio.log.pre_x.gz").exists()
    assert oct(files[2].stat().st_mode & 0o777) == "0o600"
    assert cfg.live_db.exists()
    assert out["backup_create"]["status"] == "ok"
    summary = m.maintenance_status_summary(cfg)
    assert summary["last_backup_verified_utc"] and summary["disk_used_pct"] is not None
    assert summary["reboot_required"] is False


def test_deploy_lock_makes_run_measure_only(cfg):
    files = _populate(cfg)
    cfg.deploy_locks[1].write_text("deploy")
    out = m.run_maintenance(cfg, dry_run=False, owner_task=_owner_task_direct(cfg), reboot_fn=lambda: {})
    assert out["skipped"].startswith("deploy_lock_held")
    assert all(p.exists() for p in files)


def test_due_backup_skipped_for_space_is_reported_as_an_error(cfg, monkeypatch):
    """Ocean 2026-10-06: 5.3 GB free < 4.0 GB x 1.05 + 2 GB reserve, yet the run reported errors: []."""
    _live_db(cfg, rows=3)
    monkeypatch.setattr(cfg, "backup_free_reserve_bytes", 10**18)
    out = m.run_maintenance(cfg, dry_run=False, allow_reboot=False, owner_task=_owner_task_direct(cfg))
    assert out["backup_create"]["status"] == "skipped"
    assert "backup_due_not_written: insufficient_free_space" in out["errors"]


def test_deploy_lock_skip_keeps_the_verified_backup_stamp(cfg):
    """Ocean 2026-10-05 01:17: a deploy-lock skip replaced the status and cleared last_backup_verified_utc."""
    _live_db(cfg, rows=3)
    first = m.run_maintenance(cfg, dry_run=False, allow_reboot=False, owner_task=_owner_task_direct(cfg))
    stamped = first["backup_retention"]["newest_verified_utc"]
    assert stamped
    cfg.deploy_locks[1].write_text("deploy")
    skipped = m.run_maintenance(cfg, dry_run=False, allow_reboot=False, owner_task=_owner_task_direct(cfg))
    assert skipped["skipped"].startswith("deploy_lock_held")
    assert skipped["backup_retention"]["newest_verified_utc"] == stamped
    assert m.maintenance_status_summary(cfg)["last_backup_verified_utc"] == stamped


def test_status_reads_a_newer_catalog_stamp_than_the_stored_report(cfg):
    _write = {
        "finished_utc": "2026-10-05T01:17:01Z",
        "backup_retention": {"newest_verified_utc": "2026-10-04T20:29:27Z"},
        "disk_after": {"mode": "normal", "fs_used_pct": 73.0, "fs_free_gb": 12.0, "live_db_bytes": 0, "backup_bytes": 0},
    }
    cfg.status_path.write_text(json.dumps(_write))
    later = datetime(2026, 10, 5, 2, 40, tzinfo=timezone.utc)
    _fake_backup(cfg, later)
    summary = m.maintenance_status_summary(cfg)
    assert summary["last_backup_verified_utc"] == m._iso(later)


def test_open_orders_probe_loads_env_file_and_unknown_on_auth_failure(tmp_path, monkeypatch):
    import backend.services.live_readiness_service as lrs

    env = tmp_path / ".env"
    env.write_text("MAINT_TEST_PROBE_KEY=loaded\n")
    monkeypatch.delenv("MAINT_TEST_PROBE_KEY", raising=False)
    seen = {}

    async def ok(*_args, **_kwargs):
        seen["key"] = os.environ.get("MAINT_TEST_PROBE_KEY")
        seen["force"] = _kwargs.get("force")
        return {"binance_api_auth_status": "ok", "errors": [], "open_binance_orders_count": 2}

    monkeypatch.setattr(lrs, "_fetch_exchange_account_auth", ok)
    assert m.exchange_open_orders_count(env) == 2
    assert seen["key"] == "loaded"
    assert seen["force"] is True

    async def missing(*_args, **_kwargs):
        return {"binance_api_auth_status": "missing_keys", "errors": ["missing"], "open_binance_orders_count": 0}

    monkeypatch.setattr(lrs, "_fetch_exchange_account_auth", missing)
    assert m.exchange_open_orders_count(env) is None
    monkeypatch.delenv("MAINT_TEST_PROBE_KEY", raising=False)


def test_backup_headroom_compresses_last_verified_copy(cfg, monkeypatch):
    import shutil
    from types import SimpleNamespace

    _live_db(cfg)
    t = m.utc_now() - timedelta(days=2)
    content = b"prior verified backup" * 10000
    previous = _fake_backup(cfg, t, payload=content)
    mp = m.manifest_path_for(previous)
    meta = json.loads(mp.read_text())
    meta["sha256"] = m.sha256_file(previous)
    mp.write_text(json.dumps(meta))
    real = shutil.disk_usage
    cfg.backup_free_reserve_bytes = 0

    # Model the insufficient headroom until verified compression frees the raw file.
    def disk_usage(path):
        if previous.exists():
            return SimpleNamespace(free=100)
        return real(path)

    monkeypatch.setattr(m.shutil, "disk_usage", disk_usage)
    real_compress = m.compress_backup

    def compress(info, **kw):
        # Compression itself has enough space in this controlled case.
        monkeypatch.setattr(m.shutil, "disk_usage", real)
        try:
            return real_compress(info, **kw)
        finally:
            monkeypatch.setattr(m.shutil, "disk_usage", disk_usage)

    monkeypatch.setattr(m, "compress_backup", compress)
    result = m.create_backup(cfg, dry_run=False)
    assert result["status"] == "ok", result
    assert not previous.exists()
    assert m.sha256_file(previous.with_name(previous.name + ".gz"), opener=lambda p: __import__("gzip").open(p, "rb")) == meta["sha256"]
    assert len([b for b in m.list_backups(cfg.backup_dir) if b.verified]) == 2


def test_compression_respects_disk_reserve(cfg, monkeypatch):
    from types import SimpleNamespace

    previous = _fake_backup(cfg, NOW)
    mp = m.manifest_path_for(previous)
    meta = json.loads(mp.read_text())
    meta["sha256"] = m.sha256_file(previous)
    mp.write_text(json.dumps(meta))
    info = m.list_backups(cfg.backup_dir)[0]
    monkeypatch.setattr(m.shutil, "disk_usage", lambda _p: SimpleNamespace(free=1))
    result = m.compress_backup(info, owner=cfg.owner, reserve_bytes=100)
    assert result["status"] == "error"
    assert previous.exists()
    assert list(cfg.backup_dir.glob("*.gz*")) == []


def test_aggressive_retention_preserves_two_verified_generations(cfg):
    first = _fake_backup(cfg, NOW)
    second = _fake_backup(cfg, NOW - timedelta(days=5), compressed=True)
    third = _fake_backup(cfg, NOW - timedelta(days=10), compressed=True)
    keep = m.select_retained(m.list_backups(cfg.backup_dir), now=NOW, keep_hourly=0, keep_daily=1, keep_weekly=0, pinned=set())
    assert keep == {first, second}
    assert third not in keep


def test_verified_paper_ledgers_backed_up_independently(cfg):
    for name in ("verified_paper_execution", "verified_paper_structural"):
        with sqlite3.connect(cfg.repo / f"{name}.db") as conn:
            conn.execute("CREATE TABLE account (name TEXT)")
            conn.execute("INSERT INTO account VALUES (?)", (name,))
    result = m.backup_paper_ledgers(cfg, dry_run=False)
    assert result["status"] == "ok", result
    for name, row in result["ledgers"].items():
        assert row["status"] == "ok"
        path = Path(row["path"])
        assert path.is_file()
        assert m.sqlite_integrity(path, immutable=True) == "ok"
        with sqlite3.connect(path) as conn:
            assert conn.execute("SELECT name FROM account").fetchone()[0] == name
        assert not path.name.startswith("mystic_trading")
        manifest = json.loads(m.manifest_path_for(path).read_text())
        assert manifest["sha256"] == m.sha256_file(path)
    assert {item["status"] for item in m.backup_paper_ledgers(cfg, dry_run=False)["ledgers"].values()} == {"current"}


def test_post_reboot_verify_requires_paper_not_live(cfg, monkeypatch):
    monkeypatch.setattr(m, "_pgrep_count", lambda _pattern: 1)
    monkeypatch.setattr(m, "_port_listening", lambda _port: True)
    monkeypatch.setattr(m, "_learning_running", lambda: True)
    status = {
        "data": {
            "always_live": {"configured_mode": "PAPER", "execution_mode": "PAPER", "day_live": False, "scalp_live": False},
            "account_status": "HEALTHY",
            "kill_switch_mode": "RESUME",
            "accounting_healthy": True,
        }
    }

    def fake_http(url):
        if url == cfg.status_url:
            return 200, status
        return 200, {"tasks": {"order_book_collector:ws_messages": {"status": "OK"}, "agg_trade_collector:ws_messages": {"status": "OK"}}}

    monkeypatch.setattr(m, "http_json", fake_http)
    assert m.post_reboot_checks(cfg) == []
    status["data"]["always_live"]["execution_mode"] = "LIVE"
    status["data"]["always_live"]["day_live"] = True
    assert "execution_mode:LIVE" in m.post_reboot_checks(cfg)
    assert "real_money_execution_not_confirmed_off" in m.post_reboot_checks(cfg)


def test_expected_kernel_uses_latest_numeric_version():
    assert m.expected_reboot_kernel("linux-image-6.8.0-151-generic\nlinux-image-6.8.0-155-generic\nlinux-base") == "6.8.0-155-generic"


def test_single_verified_replacement_preserves_previous_until_success(cfg):
    cfg.single_verified_backup = True
    previous = _fake_backup(cfg, NOW - timedelta(days=1))
    incomplete = _fake_backup(cfg, NOW, verified=False)
    m.apply_backup_retention(cfg, mode="critical", dry_run=False, opened=set(), now=NOW)
    assert previous.exists() and incomplete.exists()
    # A malformed or inconsistent manifest cannot retire the last good copy.
    m.manifest_path_for(incomplete).write_text(json.dumps({"integrity": "ok", "sha256": "f" * 64, "bytes": 999}))
    m.apply_backup_retention(cfg, mode="critical", dry_run=False, opened=set(), now=NOW)
    assert previous.exists() and incomplete.exists()
    replacement = _fake_backup(cfg, NOW + timedelta(seconds=1))
    m.apply_backup_retention(cfg, mode="normal", dry_run=False, opened=set(), now=NOW + timedelta(seconds=1))
    assert replacement.exists() and incomplete.exists()
    assert not previous.exists()
    assert not m.manifest_path_for(previous).exists()


def test_single_backup_keeps_pinned_and_open_recovery_points(cfg):
    cfg.single_verified_backup = True
    newest = _fake_backup(cfg, NOW)
    older = _fake_backup(cfg, NOW - timedelta(days=1))
    pinned = _fake_backup(cfg, NOW - timedelta(days=2))
    opened = _fake_backup(cfg, NOW - timedelta(days=3))
    (cfg.backup_dir / m.PIN_FILE).write_text(pinned.name + "\n")
    m.apply_backup_retention(cfg, mode="critical", dry_run=False, opened={os.path.realpath(opened)}, now=NOW)
    assert newest.exists() and pinned.exists() and opened.exists()
    assert not older.exists()


def test_single_rolling_ledger_backups_keep_one_per_independent_account(cfg, monkeypatch):
    cfg.single_verified_backup = True
    cfg.backup_interval_hours = 0
    monkeypatch.setattr(m, "utc_now", lambda: NOW)
    for name in ("verified_paper_execution", "verified_paper_structural"):
        with sqlite3.connect(cfg.repo / f"{name}.db") as conn:
            conn.execute("CREATE TABLE account (name TEXT)")
            conn.execute("INSERT INTO account VALUES (?)", (name,))
    first = m.backup_paper_ledgers(cfg, dry_run=False)
    assert first["status"] == "ok"
    monkeypatch.setattr(m, "utc_now", lambda: NOW + timedelta(seconds=60))
    second = m.backup_paper_ledgers(cfg, dry_run=False)
    assert second["status"] == "ok"
    for name, row in second["ledgers"].items():
        latest = Path(row["path"])
        assert latest.is_file() and m.sqlite_integrity(latest, immutable=True) == "ok"
        assert not Path(first["ledgers"][name]["path"]).exists()
        assert list(latest.parent.glob("*.db")) == [latest]


def test_single_backup_default_is_enabled():
    assert m.MaintConfig.__dataclass_fields__["single_verified_backup"].default is True


def test_single_backup_resumes_completed_stage_even_with_free_space(cfg, monkeypatch):
    from types import SimpleNamespace

    cfg.single_verified_backup = True
    _live_db(cfg)
    (cfg.repo / "scripts" / "mystic_compressed_physical_backup.py").write_text("# helper fixture")
    (cfg.backup_dir.parent / ".rolling-physical-fixture").mkdir()
    monkeypatch.setattr(m.os, "geteuid", lambda: 0)
    monkeypatch.setattr(m.shutil, "which", lambda name: f"/usr/bin/{name}")
    calls = []

    def fake_run(cmd, **kwargs):
        calls.append(cmd)
        return SimpleNamespace(stdout='{"status":"ok"}', stderr="", returncode=0)

    monkeypatch.setattr(m.subprocess, "run", fake_run)
    assert m.backup_due(cfg)
    assert m._run_owner_task(cfg, "backup-create")["status"] == "ok"
    assert calls[0][:4] == ["unshare", "--mount", "--propagation", "private"]
    assert "mystic_compressed_physical_backup.py" in calls[0][5]
    assert m._run_owner_task(cfg, "backup-create", "--dry-run")["status"] == "ok"
    assert calls[1][0] != "unshare"


def test_permissions_leave_rolling_stage_for_the_backup_helper(cfg):
    stage = cfg.backup_dir.parent / ".rolling-physical-fixture"
    stage.mkdir()
    stage.chmod(0o711)
    marker = stage / "physical.img"
    marker.write_bytes(b"img")
    marker.chmod(0o600)
    m.harden_permissions(cfg, dry_run=False)
    assert stage.stat().st_mode & 0o777 == 0o711
    assert marker.stat().st_mode & 0o777 == 0o600
