import sqlite3
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

from backend.services import paper_position_management as position_management
from backend.services import verified_paper_execution as paper
from backend.services.market_role_outcome_learner import (
    get_active_paper_role_adjustment,
    record_trade_outcome,
)


@pytest.mark.asyncio
async def test_all_day_discovery_paths_use_the_nominal_closed_bar(tmp_path, monkeypatch):
    calls = []
    bar = 1_800_000_840
    market = tmp_path / "missing.db"
    runner = SimpleNamespace(market=market)
    monkeypatch.setattr(paper, "_operator_blocks", lambda *_: False)
    monkeypatch.setattr("backend.services.day_v2.config.DAY_V2_ENABLED", True)
    monkeypatch.setattr(paper, "evaluate_paper_btc_signals", lambda *_a, **_k: {})
    monkeypatch.setattr(paper, "evaluate_day_verified_signals", lambda *_a, **_k: [])
    monkeypatch.setattr(paper, "evaluate_scalp_verified_signals", lambda *_a, **_k: [])
    monkeypatch.setattr(paper, "evaluate_scalp_scan", lambda *_a, **_k: {"signals": [], "evidence": {"reason": "NO_QUALIFYING_OPPORTUNITY", "qualified": []}})

    def record(name):
        def scan(market_path, minute_bar_open, *, now_ts=None):
            calls.append((name, minute_bar_open, now_ts))
            return []

        return scan

    monkeypatch.setattr(position_management, "structure_day_signals", record("structure"))
    monkeypatch.setattr(position_management, "discovery_day_signals", record("discovery"))
    await paper.VerifiedPaper._entry_inputs(runner, bar)
    assert calls == [("structure", bar, bar + 60), ("discovery", bar, bar + 60)]


@pytest.mark.asyncio
async def test_day_entries_wait_for_the_fifteen_minute_close(tmp_path, monkeypatch):
    calls = []
    bar = 1_800_000_000
    market = tmp_path / "missing.db"
    runner = SimpleNamespace(market=market)
    monkeypatch.setattr(paper, "_operator_blocks", lambda *_: False)
    monkeypatch.setattr("backend.services.day_v2.config.DAY_V2_ENABLED", True)
    monkeypatch.setattr(paper, "evaluate_paper_btc_signals", lambda *_a, **_k: {})
    monkeypatch.setattr(paper, "evaluate_day_verified_signals", lambda *_a, **_k: [])
    monkeypatch.setattr(paper, "evaluate_scalp_verified_signals", lambda *_a, **_k: [])
    monkeypatch.setattr(paper, "evaluate_scalp_scan", lambda *_a, **_k: {"signals": [], "evidence": {"reason": "NO_QUALIFYING_OPPORTUNITY", "qualified": []}})

    def record(name):
        def scan(market_path, minute_bar_open, *, now_ts=None):
            calls.append((name, minute_bar_open, now_ts))
            return []

        return scan

    monkeypatch.setattr(position_management, "structure_day_signals", record("structure"))
    monkeypatch.setattr(position_management, "discovery_day_signals", record("discovery"))
    _blocked, candidates = await paper.VerifiedPaper._entry_inputs(runner, bar)
    assert calls == []
    assert candidates[paper.DAY] == []
    assert runner._pending_scan_rows[paper.DAY]["reason"] == "WAITING_FOR_15M_CLOSE"
    assert runner._pending_scan_rows[paper.SCALP]["clock"] == "1m"


def test_role_adjustment_only_learns_materialized_verified_paper_rows(tmp_path):
    db = tmp_path / "role.db"
    decision = 1_800_000_000
    for index, clock in enumerate(
        (
            datetime.fromtimestamp(decision - 1, tz=timezone.utc).isoformat(),
            datetime.fromtimestamp(decision, tz=timezone.utc).isoformat(),
            datetime.fromtimestamp(decision + 1, tz=timezone.utc).isoformat(),
            "unknown",
            "2026-01-01T00:00:00",
        )
    ):
        trade = f"paper-close:clock-{index}"
        record_trade_outcome(
            db,
            trade_id=trade,
            buy_trade_id=trade,
            symbol="BTCUSDT",
            strategy="day",
            realized_pnl_pct=0.01 if index == 0 else -0.02,
            hold_seconds=60,
            exit_reason="test",
            mfe_pct=0.01,
            mae_pct=-0.001,
            market_regime="test",
            context_snapshot_json='{"mtf_state":"countertrend_rebound"}',
            execution_mode="paper",
        )
        with sqlite3.connect(db) as conn:
            conn.execute("UPDATE market_role_trade_outcomes SET created_at=? WHERE trade_id=?", (clock, trade))
    adj, count = get_active_paper_role_adjustment(db, "BTCUSDT", "day", {"mtf_state": "countertrend_rebound"}, before_epoch=decision)
    assert count == 1 and adj > 0
    _, later_count = get_active_paper_role_adjustment(db, "BTCUSDT", "day", {"mtf_state": "countertrend_rebound"}, before_epoch=decision + 2)
    assert later_count == 3
