"""Regression coverage for paper runtime contention; no venue or production data."""

import asyncio
import threading
from types import SimpleNamespace

import pytest

from backend.services import verified_alpha_signals as signals
from backend.services import verified_paper_execution as paper
from backend.services.paper_policy_comparison import PaperPolicyComparison


@pytest.mark.asyncio
async def test_both_ledgers_allow_writer_commit_during_reader_snapshot(tmp_path):
    runner = paper.VerifiedPaper(tmp_path / "market.db", cash=100, latency={}, compare=True)
    comparison = await runner._comparison_runner()
    assert comparison is not None
    for arm in (runner, comparison.baseline):
        with paper._connect(arm.path, read_only=True) as reader:
            assert reader.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
            reader.execute("BEGIN")
            old = reader.execute("SELECT cash FROM paper_account").fetchone()[0]
            await paper._paper_transaction(arm.path, lambda db: db.execute("UPDATE paper_account SET cash=cash+1"))
            assert reader.execute("SELECT cash FROM paper_account").fetchone()[0] == old
        with paper._connect(arm.path, read_only=True) as reader:
            assert reader.execute("SELECT cash FROM paper_account").fetchone()[0] == old + 1


@pytest.mark.asyncio
async def test_entry_preparation_does_not_delay_protection(tmp_path, monkeypatch):
    runner = paper.VerifiedPaper(tmp_path / "market.db", cash=100, latency={})
    runner.background_quote_capture = True
    monkeypatch.setattr(paper, "enabled", lambda: True)
    monkeypatch.setattr(paper, "decision_engine_enabled", lambda: True)
    monkeypatch.setattr(signals, "synchronized_bar_ready", lambda *_: True)
    monkeypatch.setattr(runner, "_bar_due", lambda _: True)
    preparing = asyncio.Event()
    release = asyncio.Event()
    protected = asyncio.Event()

    async def inputs(_):
        preparing.set()
        await release.wait()
        return False, {}

    async def exits(_intervals, _receipts):
        assert runner.lock.locked()
        protected.set()

    monkeypatch.setattr(runner, "_entry_inputs", inputs)
    monkeypatch.setattr(runner, "_exits_locked", exits)
    entry = asyncio.create_task(runner.entries(60, None, SimpleNamespace()))
    try:
        await asyncio.wait_for(preparing.wait(), 3)
        await asyncio.wait_for(runner.exits({paper.DAY: 5, paper.SCALP: 5}), 3)
        assert protected.is_set()
        assert not entry.done()
    finally:
        release.set()
        await entry


@pytest.mark.asyncio
async def test_cancelled_writer_does_not_release_before_commit(tmp_path):
    runner = paper.VerifiedPaper(tmp_path / "market.db", cash=100, latency={})
    started = threading.Event()
    release = threading.Event()

    def write(db):
        started.set()
        assert release.wait(3)
        db.execute("UPDATE paper_account SET cash=123")

    writer = asyncio.create_task(paper._paper_transaction(runner.path, write))
    try:
        assert await asyncio.to_thread(started.wait, 3)
        writer.cancel()
        await asyncio.sleep(0)
        assert not writer.done()
    finally:
        release.set()
    with pytest.raises(asyncio.CancelledError):
        await writer
    with paper._connect(runner.path, read_only=True) as db:
        assert db.execute("SELECT cash FROM paper_account").fetchone()[0] == 123


@pytest.mark.asyncio
async def test_structural_exit_does_not_delay_primary_exit(tmp_path, monkeypatch):
    runner = paper.VerifiedPaper(tmp_path / "market.db", cash=100, latency={})
    runner.background_quote_capture = True
    comparison = PaperPolicyComparison(runner)
    baseline_started = asyncio.Event()
    gate = asyncio.Event()
    active_finished = asyncio.Event()

    async def baseline(_):
        baseline_started.set()
        await gate.wait()

    async def primary(_):
        await baseline_started.wait()
        active_finished.set()

    monkeypatch.setattr(comparison.baseline, "_exits", baseline)
    monkeypatch.setattr(runner, "_exits", primary)
    try:
        await asyncio.wait_for(comparison.exits({paper.DAY: 5, paper.SCALP: 5}), 3)
        assert active_finished.is_set()
        assert not comparison._baseline_exit_task.done()
    finally:
        gate.set()
        await comparison.stop_exit_worker()


@pytest.mark.asyncio
async def test_receipt_persistence_happens_after_account_lock_release(tmp_path, monkeypatch):
    runner = paper.VerifiedPaper(tmp_path / "market.db", cash=100, latency={})
    runner.background_quote_capture = True
    seen = []

    async def protected(_intervals, receipts):
        assert runner.lock.locked()
        receipts.append({"symbol": "BTCUSDT", "ts": 1.0, "bid": 100, "ask": 101})

    async def submit(receipts):
        assert not runner.lock.locked()
        seen.extend(receipts)

    monkeypatch.setattr(runner, "_exits_locked", protected)
    monkeypatch.setattr(runner, "_submit_exit_receipts", submit)
    await runner._exits({paper.DAY: 5})
    assert len(seen) == 1
    assert seen[0]["symbol"] == "BTCUSDT"
