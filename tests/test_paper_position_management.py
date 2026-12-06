"""Managed DAY and SCALP lifecycles stay out of the fixed-horizon learner."""

from __future__ import annotations

import sqlite3
import time
from types import SimpleNamespace

from backend.services.day_v2.live_exit_evaluator import evaluate_day_v2_exit
from backend.services.day_v2.live_signal import ENABLED_SETUPS, SETUP_REVERSAL_BREAKOUT
from backend.services.paper_position_management import (
    LIFECYCLE_DAY_STRUCTURE,
    LIFECYCLE_DAY_VERIFIED,
    LIFECYCLE_SCALP,
    lifecycle_for,
    load_state,
    managed_opportunities,
    record_managed_outcome,
    stamp_position,
)
from backend.services.scalp_v2.exit_evaluator import evaluate_scalp_v2_exit
from backend.services.verified_alpha_signals import (
    DAY_VERIFIED_LEAD_LAG_SETUP,
    SCALP_VERIFIED_LEAD_LAG_SETUP,
)


def test_supported_structure_setups_exclude_reversal() -> None:
    assert "HTF_TREND_PULLBACK" in ENABLED_SETUPS
    assert "BREAKOUT_CONTINUATION" in ENABLED_SETUPS
    assert "RANGE_BOUNCE" in ENABLED_SETUPS
    assert "VWAP_REVERSION" in ENABLED_SETUPS
    assert "EXHAUSTION_MR" in ENABLED_SETUPS
    assert SETUP_REVERSAL_BREAKOUT not in ENABLED_SETUPS
    assert lifecycle_for("DAY_V2", "HTF_TREND_PULLBACK") == LIFECYCLE_DAY_STRUCTURE
    assert lifecycle_for("DAY_V2", DAY_VERIFIED_LEAD_LAG_SETUP) == LIFECYCLE_DAY_VERIFIED
    assert lifecycle_for("SCALP_V2", SCALP_VERIFIED_LEAD_LAG_SETUP) == LIFECYCLE_SCALP


def test_structure_day_holds_past_sixty_minutes_and_sells_at_ceiling() -> None:
    now = 1_800_000_000.0
    held = evaluate_day_v2_exit(
        engine_id="DAY_V2",
        entry_price=100.0,
        current_price=101.0,
        bar_low=99.8,
        highest_price=101.0,
        atr_at_entry=0.4,
        structural_anchor=98.0,
        target_price=104.0,
        entry_time=now - 90 * 60,
        estimated_roundtrip_cost=0.00066,
        setup="HTF_TREND_PULLBACK",
        atr_1h_at_entry=1.0,
        objective_structural=104.0,
        expected_terminal_net=0.02,
        now=now,
    )
    assert held is None
    expired = evaluate_day_v2_exit(
        engine_id="DAY_V2",
        entry_price=100.0,
        current_price=101.0,
        bar_low=99.8,
        highest_price=101.0,
        atr_at_entry=0.4,
        structural_anchor=0.0,
        target_price=104.0,
        entry_time=now - 301 * 60,
        estimated_roundtrip_cost=0.00066,
        setup="BREAKOUT_CONTINUATION",
        atr_1h_at_entry=1.0,
        now=now,
    )
    assert expired is not None and expired["reason"] == "DAY_V2_TIME_EXPIRATION"


def test_verified_day_keeps_the_sixty_minute_ceiling() -> None:
    now = 1_800_000_000.0
    early = evaluate_day_v2_exit(
        engine_id="DAY_V2",
        entry_price=100.0,
        current_price=100.2,
        bar_low=99.9,
        highest_price=100.2,
        atr_at_entry=1.0,
        structural_anchor=90.0,
        target_price=110.0,
        entry_time=now - 20 * 60,
        estimated_roundtrip_cost=0.00066,
        setup=DAY_VERIFIED_LEAD_LAG_SETUP,
        now=now,
    )
    assert early is None
    clock = evaluate_day_v2_exit(
        engine_id="DAY_V2",
        entry_price=100.0,
        current_price=100.2,
        bar_low=99.9,
        highest_price=100.2,
        atr_at_entry=1.0,
        structural_anchor=90.0,
        target_price=110.0,
        entry_time=now - 60 * 60,
        estimated_roundtrip_cost=0.00066,
        setup=DAY_VERIFIED_LEAD_LAG_SETUP,
        now=now,
    )
    assert clock is not None and clock["reason"] == "DAY_V2_VERIFIED_HORIZON_EXIT"


def test_scalp_sells_before_thirty_minutes_when_continuation_is_worse() -> None:
    pos = SimpleNamespace(engine_id="SCALP_V2", entry_price=100.0, entry_thesis=SCALP_VERIFIED_LEAD_LAG_SETUP, symbol="SOLUSDT")
    sold = evaluate_scalp_v2_exit(
        position=pos,
        current_price=100.4,
        net_pnl_pct=0.003,
        hold_minutes=8.0,
        bar_low=100.1,
        symbol="SOLUSDT",
        expected_terminal_net=-0.01,
    )
    assert sold["action"] == "sell" and sold["reason"] == "SCALP_V2_LEARNED_CONTINUATION"
    held = evaluate_scalp_v2_exit(
        position=pos,
        current_price=100.4,
        net_pnl_pct=0.003,
        hold_minutes=8.0,
        bar_low=100.1,
        symbol="SOLUSDT",
    )
    assert held["action"] == "hold"


def test_managed_outcome_is_stored_once_and_excluded_from_fixed_horizon_ids(tmp_path) -> None:
    db = sqlite3.connect(tmp_path / "paper.db")
    stamp_position(
        db,
        opportunity="STRUCT1",
        engine_id="DAY_V2",
        symbol="ETHUSDT",
        setup="HTF_TREND_PULLBACK",
        entry_price=100.0,
        opened=time.time(),
        atr_15m=1.0,
        frozen={"pm_lifecycle": LIFECYCLE_DAY_STRUCTURE, "pm_anchor": 98.0, "pm_objective": 104.0, "pm_atr_1h": 2.0},
    )
    db.commit()
    again = load_state(db, "STRUCT1")
    assert again is not None
    assert again["lifecycle"] == LIFECYCLE_DAY_STRUCTURE
    assert again["anchor"] == 98.0
    record_managed_outcome(
        db,
        opportunity="STRUCT1",
        engine_id="DAY_V2",
        symbol="ETHUSDT",
        setup="HTF_TREND_PULLBACK",
        lifecycle=LIFECYCLE_DAY_STRUCTURE,
        realized_net=0.01,
        hold_seconds=5400,
        exit_reason="DAY_V2_WINNER_PROTECTION",
        now=time.time(),
    )
    record_managed_outcome(
        db,
        opportunity="STRUCT1",
        engine_id="DAY_V2",
        symbol="ETHUSDT",
        setup="HTF_TREND_PULLBACK",
        lifecycle=LIFECYCLE_DAY_STRUCTURE,
        realized_net=0.5,
        hold_seconds=1,
        exit_reason="DUP",
        now=time.time(),
    )
    assert db.execute("SELECT COUNT(*) FROM paper_managed_outcomes").fetchone()[0] == 1
    assert db.execute("SELECT realized_net FROM paper_managed_outcomes").fetchone()[0] == 0.01
    assert managed_opportunities(db) == {"STRUCT1"}
    stamp_position(
        db,
        opportunity="OLD1",
        engine_id="DAY_V2",
        symbol="BTCUSDT",
        setup=DAY_VERIFIED_LEAD_LAG_SETUP,
        entry_price=100.0,
        opened=1.0,
        atr_15m=1.0,
        frozen={"pm_lifecycle": "fixed_horizon_v1"},
    )
    assert "OLD1" not in managed_opportunities(db)
