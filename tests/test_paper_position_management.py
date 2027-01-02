"""Managed DAY and SCALP lifecycles stay out of the fixed-horizon learner."""

from __future__ import annotations

import sqlite3
import time
from types import SimpleNamespace

import pytest

from backend.services.day_v2.config import DAY_V2_MAX_HOLD_MINUTES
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
    structure_catastrophic_exit_allowed,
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
        entry_time=now - (DAY_V2_MAX_HOLD_MINUTES + 1) * 60,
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


def test_thesis_confirmation_does_not_delay_learned_or_runner_exits() -> None:
    now = 1_800_000_000.0
    learned = evaluate_day_v2_exit(
        engine_id="DAY_V2",
        entry_price=100.0,
        current_price=99.7,
        bar_low=99.6,
        highest_price=101.0,
        atr_at_entry=2.0,
        structural_anchor=99.8,
        target_price=104.0,
        entry_time=now - 50 * 60,
        estimated_roundtrip_cost=0.00066,
        setup="HTF_TREND_PULLBACK",
        atr_1h_at_entry=1.0,
        objective_structural=104.0,
        expected_terminal_net=-0.02,
        now=now,
    )
    assert learned is not None and learned["reason"] == "DAY_V2_LEARNED_CONTINUATION"


def test_day_terminal_uses_the_installed_aggregator(tmp_path, monkeypatch) -> None:
    market = tmp_path / "market.db"
    conn = sqlite3.connect(market)
    conn.execute("CREATE TABLE adaptive_linear_model (engine_id TEXT, model TEXT, payload TEXT, updated_at TEXT)")
    conn.commit()
    conn.close()
    seen: dict[str, str] = {}

    def _surface(*_args, **kwargs):
        seen["how"] = kwargs.get("how", "")
        return 0.01

    monkeypatch.setattr("backend.services.continuation_surface.surface_advantage", _surface)
    monkeypatch.setattr("backend.services.continuation_surface.installed_aggregator", lambda *_a, **_k: "tactical")
    from backend.services.paper_position_management import continuation_terminal

    value = continuation_terminal(
        str(market),
        engine_id="DAY_V2",
        symbol="BTCUSDT",
        setup="HTF_TREND_PULLBACK",
        entry=100.0,
        mark=101.0,
        unrealized_net=0.001,
        mfe=0.01,
        mae=0.0,
        high_water=101.0,
        age_sec=120.0,
        now=1_800_000_000.0,
    )
    assert seen["how"] == "tactical"
    assert value is not None and abs(value - 0.011) < 1e-9


def test_scalp_terminal_uses_the_value_model(tmp_path, monkeypatch) -> None:
    market = tmp_path / "market.db"
    conn = sqlite3.connect(market)
    conn.execute("CREATE TABLE adaptive_linear_model (engine_id TEXT, model TEXT, payload TEXT, updated_at TEXT)")
    conn.commit()
    conn.close()
    monkeypatch.setattr("backend.services.scalp_v2.continuation_value.value", lambda *_a, **_k: {"advantage": -0.02})
    from backend.services.paper_position_management import continuation_terminal

    value = continuation_terminal(
        str(market),
        engine_id="SCALP_V2",
        symbol="ETHUSDT",
        setup="BREAKOUT_MOMENTUM",
        entry=100.0,
        mark=101.0,
        unrealized_net=0.01,
        mfe=0.02,
        mae=0.0,
        high_water=102.0,
        age_sec=90.0,
        now=1_800_000_000.0,
    )
    assert value is not None and value < 0.01
    # Lead-lag is not a BREAKOUT_MOMENTUM state. With no labels of its own, it holds.
    missing = continuation_terminal(
        str(market),
        engine_id="SCALP_V2",
        symbol="ETHUSDT",
        setup=SCALP_VERIFIED_LEAD_LAG_SETUP,
        entry=100.0,
        mark=101.0,
        unrealized_net=0.01,
        mfe=0.02,
        mae=0.0,
        high_water=102.0,
        age_sec=90.0,
        now=1_800_000_000.0,
    )
    assert missing is None


def _paper_book(path, *, exit_reason: str, exit_price: float, exit_pnl: float) -> None:
    conn = sqlite3.connect(path)
    conn.executescript(
        """
        CREATE TABLE paper_decisions (opportunity TEXT, engine_id TEXT, symbol TEXT, setup TEXT, decision_at REAL, observed_at REAL, result TEXT);
        CREATE TABLE paper_trades (
            id INTEGER PRIMARY KEY, opportunity TEXT, side TEXT, quantity REAL, price REAL,
            fee REAL, filled REAL, pnl REAL, engine_id TEXT, symbol TEXT, setup TEXT, exit_reason TEXT,
            code_sha TEXT
        );
        CREATE TABLE paper_position_state (opportunity TEXT, lifecycle TEXT, engine_id TEXT, symbol TEXT, setup TEXT, anchor REAL, atr_15m REAL, opened REAL);
        """
    )
    entry = 1_700_000_000.0
    from backend.services.verified_paper_execution import current_paper_code_sha

    sha = current_paper_code_sha()
    conn.execute(
        "INSERT INTO paper_decisions VALUES (?,?,?,?,?,?,?)",
        ("OPP", "DAY_V2", "BTCUSDT", DAY_VERIFIED_LEAD_LAG_SETUP, entry, entry, "PAPER_FILLED"),
    )
    conn.execute(
        "INSERT INTO paper_trades (opportunity, side, quantity, price, fee, filled, pnl, engine_id, symbol, setup, exit_reason, code_sha) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
        ("OPP", "BUY", 1.0, 100.0, 0.05, entry, None, "DAY_V2", "BTCUSDT", DAY_VERIFIED_LEAD_LAG_SETUP, None, sha),
    )
    conn.execute(
        "INSERT INTO paper_trades (opportunity, side, quantity, price, fee, filled, pnl, engine_id, symbol, setup, exit_reason, code_sha) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
        ("OPP", "SELL", 1.0, exit_price, 0.05, entry + 600.0, exit_pnl, "DAY_V2", "BTCUSDT", DAY_VERIFIED_LEAD_LAG_SETUP, exit_reason, sha),
    )
    conn.execute(
        "INSERT INTO paper_position_state VALUES (?,?,?,?,?,?,?,?)",
        ("OPP", "day_verified_managed_v1", "DAY_V2", "BTCUSDT", DAY_VERIFIED_LEAD_LAG_SETUP, 90.0, 1.0, entry),
    )
    conn.commit()
    conn.close()


def _minute_bar(path, opened: float, close: float) -> None:
    conn = sqlite3.connect(path)
    conn.execute("CREATE TABLE IF NOT EXISTS feature_ohlcv (ts TEXT, symbol TEXT, interval TEXT, open REAL, high REAL, low REAL, close REAL, volume REAL)")
    stamp = time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime(opened))
    conn.execute(
        "INSERT INTO feature_ohlcv VALUES (?,?,?,?,?,?,?,?)",
        (stamp, "BTC-USDT", "1m", close, close, close, close, 1.0),
    )
    conn.commit()
    conn.close()


def test_continuation_exit_keeps_cash_and_records_the_horizon_separately(tmp_path) -> None:
    from backend.services.verified_paper_execution import _closed_paper_roundtrips

    paper = tmp_path / "paper.db"
    market = tmp_path / "market.db"
    entry = 1_700_000_000.0
    _paper_book(paper, exit_reason="DAY_V2_LEARNED_CONTINUATION", exit_price=90.0, exit_pnl=-10.0)
    horizon = entry + 3600.0
    _minute_bar(market, horizon, 110.0)
    rows = _closed_paper_roundtrips(paper, horizon + 120.0, market)
    assert len(rows) == 1
    assert rows[0]["price_basis"] == "executable_fill"
    assert rows[0]["net_return"] < 0
    assert rows[0]["horizon_counterfactual_net"] > 0


def test_horizon_exit_keeps_the_realized_round_trip(tmp_path) -> None:
    from backend.services.verified_paper_execution import _closed_paper_roundtrips

    paper = tmp_path / "paper.db"
    market = tmp_path / "market.db"
    entry = 1_700_000_000.0
    _paper_book(paper, exit_reason="DAY_V2_VERIFIED_HORIZON_EXIT", exit_price=90.0, exit_pnl=-10.0)
    horizon = entry + 3600.0
    _minute_bar(market, horizon, 110.0)
    rows = _closed_paper_roundtrips(paper, horizon + 120.0, market)
    assert len(rows) == 1
    assert rows[0]["net_return"] < 0


def test_verified_paper_hold_updates_the_surface_once(tmp_path) -> None:
    from backend.services.continuation_backfill import fold_verified_paper_advantages

    root = tmp_path
    market = root / "mystic_trading.db"
    paper = root / "verified_paper_execution.db"
    entry = 1_700_000_000.0
    conn = sqlite3.connect(paper)
    conn.executescript(
        """
        CREATE TABLE paper_trades (id INTEGER PRIMARY KEY, opportunity TEXT, side TEXT, price REAL, filled REAL, fee REAL);
        CREATE TABLE paper_position_state (opportunity TEXT, engine_id TEXT, symbol TEXT, setup TEXT, anchor REAL, atr_15m REAL, opened REAL, lifecycle TEXT);
        CREATE TABLE paper_position_decisions (opportunity TEXT, evaluated_at REAL, features_json TEXT);
        """
    )
    conn.execute("INSERT INTO paper_trades (opportunity, side, price, filled, fee) VALUES (?,?,?,?,?)", ("OPP", "BUY", 100.0, entry, 0.05))
    conn.execute(
        "INSERT INTO paper_position_state VALUES (?,?,?,?,?,?,?,?)",
        ("OPP", "DAY_V2", "BTCUSDT", "HTF_TREND_PULLBACK", 98.0, 0.0, entry, "day_structure_managed_v1"),
    )
    conn.execute(
        "INSERT INTO paper_position_decisions VALUES (?,?,?)",
        ("OPP", entry + 60.0, '{"mark":100.0,"high_water":100.0,"mfe":0.0,"mae":0.0}'),
    )
    conn.commit()
    conn.close()
    from backend.services.decision_book_tape import record_paper_executable

    _minute_bar(market, entry + 60.0 + 900.0, 101.0)
    target = entry + 60.0 + 900.0
    assert record_paper_executable(
        str(market),
        symbol="BTCUSDT",
        ts=target + 10.0,
        bid=99.0,
        ask=99.01,
        role="quote",
        source="paper_executable_quote",
    )
    first = fold_verified_paper_advantages(str(market), now=entry + 60.0 + 900.0 + 120.0)
    second = fold_verified_paper_advantages(str(market), now=entry + 60.0 + 900.0 + 120.0)
    assert first >= 1
    assert second == 0
    with sqlite3.connect(market) as db:
        row = db.execute("SELECT advantage, label_time, price_basis FROM continuation_advantage_log WHERE trade_id='vpaper:OPP' AND horizon=900").fetchone()
    assert row is not None
    assert abs(row[0] - (-0.01)) < 1e-10
    assert row[1] == target + 10.0
    assert row[2] == "observed_bid_mark"


def test_day_structure_posterior_learns_realized_net_not_later_candle(tmp_path) -> None:
    from backend.services.verified_paper_execution import _closed_paper_roundtrips

    paper = tmp_path / "paper.db"
    market = tmp_path / "market.db"
    entry = 1_700_000_000.0
    _paper_book(paper, exit_reason="DAY_V2_LEARNED_CONTINUATION", exit_price=90.0, exit_pnl=-10.0)
    with sqlite3.connect(paper) as conn:
        for table in ("paper_decisions", "paper_trades", "paper_position_state"):
            conn.execute(f"UPDATE {table} SET setup='STRUCTURED_PULLBACK_RECLAIM'")
        conn.execute("UPDATE paper_position_state SET lifecycle='day_structure_managed_v1'")
    _minute_bar(market, entry + 3600.0, 110.0)
    # The losing policy outcome is available as soon as the round trip closes.
    assert not _closed_paper_roundtrips(paper, entry + 600.0, market)
    for before in (entry + 601.0, entry + 3720.0):
        rows = _closed_paper_roundtrips(paper, before, market)
        assert len(rows) == 1
        assert rows[0]["strategy"] == "STRUCTURED_PULLBACK_RECLAIM"
        assert rows[0]["price_basis"] == "executable_fill"
        assert rows[0]["closed_at"] == entry + 600.0
        assert abs(rows[0]["net_return"] - (-10.0 / 100.05)) < 1e-10


def test_early_managed_horizon_prefers_observed_bid_to_candle(tmp_path) -> None:
    from backend.config.trading_economics import taker_fee_for
    from backend.services.decision_book_tape import record_paper_executable
    from backend.services.verified_paper_execution import _closed_paper_roundtrips

    paper = tmp_path / "paper.db"
    market = tmp_path / "market.db"
    entry = 1_700_000_000.0
    horizon = entry + 3600.0
    _paper_book(paper, exit_reason="DAY_V2_LEARNED_CONTINUATION", exit_price=90.0, exit_pnl=-10.0)
    _minute_bar(market, horizon, 110.0)
    assert record_paper_executable(
        str(market),
        symbol="BTCUSDT",
        ts=horizon + 10,
        bid=95.0,
        ask=95.01,
        role="quote",
        source="paper_executable_quote",
    )
    assert record_paper_executable(
        str(market),
        symbol="BTCUSDT",
        ts=horizon + 5,
        bid=80.0,
        role="fill_SELL",
        opportunity="other",
        engine="DAY_V2",
        source="paper_executable_fill",
    )
    rows = _closed_paper_roundtrips(paper, horizon + 120.0, market)
    assert len(rows) == 1
    assert rows[0]["price_basis"] == "executable_fill"
    assert rows[0]["closed_at"] == entry + 600.0
    assert abs(rows[0]["net_return"] - (-10.0 / 100.05)) < 1e-10
    assert rows[0]["horizon_price_basis"] == "observed_bid_mark"
    assert abs(rows[0]["horizon_counterfactual_net"] - (95.0 * (1 - taker_fee_for("BTCUSDT")) - 100.05) / 100.05) < 1e-10
    early = _closed_paper_roundtrips(paper, entry + 700.0, market)
    assert len(early) == 1
    assert early[0]["horizon_counterfactual_net"] is None


def test_discovery_day_signals_rejects_pending_reclaim_and_falling_knife(tmp_path) -> None:
    """Immediate paper market signals require an actual green reclaim bar, not pending/falling-knife states."""
    from datetime import datetime, timezone

    from backend.services.paper_position_management import discovery_day_signals

    market = tmp_path / "market.db"
    start = 1_700_000_900
    with sqlite3.connect(market) as conn:
        conn.execute("CREATE TABLE feature_ohlcv (ts TEXT, symbol TEXT, interval TEXT, open REAL, high REAL, low REAL, close REAL, volume REAL)")
        px = 100.0
        rows = []
        # 80-bar uptrend to 103.20
        for i in range(80):
            t = start + i * 60
            o = px
            px = px + 0.04
            iso = datetime.fromtimestamp(t, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            rows.append((iso, "ETH-USDT", "1m", o, px + 0.05, o - 0.05, px, 10.0))
        # 13-bar pullback straight into fresh 15m low (red bars, no reclaim yet)
        for j in range(13):
            t = start + (80 + j) * 60
            o = px
            px = px - 0.09
            iso = datetime.fromtimestamp(t, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            rows.append((iso, "ETH-USDT", "1m", o + 0.02, o + 0.04, px - 0.02, px, 11.0))
        conn.executemany("INSERT INTO feature_ohlcv VALUES (?,?,?,?,?,?,?,?)", rows)
    knife_bar = start + 92 * 60
    assert discovery_day_signals(str(market), knife_bar, now_ts=knife_bar + 61) == []

    # A bounce that has already left the 15m low is a chase, not a reclaim entry.
    with sqlite3.connect(market) as conn:
        chase_rows = []
        chase_px = px
        for k in range(3):
            t = start + (93 + k) * 60
            o = chase_px
            chase_px = chase_px + 0.06
            iso = datetime.fromtimestamp(t, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            chase_rows.append((iso, "ETH-USDT", "1m", o - 0.01, chase_px + 0.03, o - 0.02, chase_px, 12.0))
        conn.executemany("INSERT INTO feature_ohlcv VALUES (?,?,?,?,?,?,?,?)", chase_rows)
    chase_bar = start + 95 * 60
    assert discovery_day_signals(str(market), chase_bar, now_ts=chase_bar + 61) == []

    # A completed 15m reclaim that is still near the 15m low qualifies.
    market2 = tmp_path / "market_reclaim.db"
    reclaim_start = 1_700_001_000
    with sqlite3.connect(market2) as conn:
        conn.execute("CREATE TABLE feature_ohlcv (ts TEXT, symbol TEXT, interval TEXT, open REAL, high REAL, low REAL, close REAL, volume REAL)")
        px = 100.0
        rows = []
        for i in range(80):
            t = reclaim_start + i * 60
            o = px
            px = px + 0.04
            iso = datetime.fromtimestamp(t, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            rows.append((iso, "ETH-USDT", "1m", o, px + 0.05, o - 0.05, px, 10.0))
        for j in range(10):
            t = reclaim_start + (80 + j) * 60
            o = px
            px = px - 0.09
            iso = datetime.fromtimestamp(t, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            rows.append((iso, "ETH-USDT", "1m", o + 0.02, o + 0.04, px - 0.02, px, 11.0))
        for k in range(15):
            t = reclaim_start + (90 + k) * 60
            o = px
            px = px + 0.006
            iso = datetime.fromtimestamp(t, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            rows.append((iso, "ETH-USDT", "1m", o - 0.001, px + 0.003, min(o, px) - 0.002, px, 12.0))
        conn.executemany("INSERT INTO feature_ohlcv VALUES (?,?,?,?,?,?,?,?)", rows)
    reclaim_bar = reclaim_start + 104 * 60
    emitted = discovery_day_signals(str(market2), reclaim_bar, now_ts=reclaim_bar + 61)
    assert len(emitted) == 1
    assert emitted[0].symbol == "ETHUSDT"
    assert emitted[0].setup == "STRUCTURED_PULLBACK_RECLAIM"
    assert "ATR_PULLBACK_PENDING_RECLAIM" not in str(emitted[0].detail)
    # Same 15m close produces a deterministic opportunity_id
    same_bucket = discovery_day_signals(str(market2), reclaim_bar, now_ts=reclaim_bar + 90)
    assert same_bucket[0].opportunity_id == emitted[0].opportunity_id
    # A completed 15m reclaim is executable only while that close is still fresh.
    assert discovery_day_signals(str(market2), reclaim_bar, now_ts=reclaim_bar + 250) == []


def test_early_trend_requires_green_reclaim_bar(tmp_path) -> None:
    from datetime import datetime, timezone

    from backend.services.paper_position_management import discovery_day_signals

    start = 1_700_000_000
    market = tmp_path / "early.db"
    rows = []

    def _add(ts: int, open_: float, close: float, vol: float) -> None:
        iso = datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        high = max(open_, close) + 0.05
        low = min(open_, close) - 0.05
        rows.append((iso, "ETH-USDT", "1m", open_, high, low, close, vol))

    px = 103.5
    for i in range(80):
        _add(start + i * 60, px, px - 0.04, 9.0)
        px -= 0.04
    for i in range(50):
        _add(start + (80 + i) * 60, 100.0, 100.0, 8.0)
    px = 100.10
    for i in range(10):
        _add(start + (130 + i) * 60, px, px + 0.08, 20.0)
        px += 0.08
    with sqlite3.connect(market) as conn:
        conn.execute("CREATE TABLE feature_ohlcv (ts TEXT, symbol TEXT, interval TEXT, open REAL, high REAL, low REAL, close REAL, volume REAL)")
        conn.executemany("INSERT INTO feature_ohlcv VALUES (?,?,?,?,?,?,?,?)", rows)
    last_bar = start + 139 * 60
    emitted = discovery_day_signals(str(market), last_bar, now_ts=last_bar + 61)
    assert emitted == []

    red_bar = last_bar + 60
    iso = datetime.fromtimestamp(red_bar, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    with sqlite3.connect(market) as conn:
        conn.execute(
            "INSERT INTO feature_ohlcv VALUES (?,?,?,?,?,?,?,?)",
            (iso, "ETH-USDT", "1m", px, px + 0.02, px - 0.20, px - 0.12, 20.0),
        )
    assert discovery_day_signals(str(market), red_bar, now_ts=red_bar + 61) == []


def test_early_trend_requires_developing_multihour_trend(tmp_path, monkeypatch) -> None:
    from datetime import datetime, timezone

    from backend.services.paper_position_management import discovery_day_signals

    start = 1_700_000_000
    market = tmp_path / "early-down.db"
    rows = []

    def _add(ts: int, open_: float, close: float, vol: float) -> None:
        iso = datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        high = max(open_, close) + 0.05
        low = min(open_, close) - 0.05
        rows.append((iso, "ETH-USDT", "1m", open_, high, low, close, vol))

    px = 103.5
    for i in range(80):
        _add(start + i * 60, px, px - 0.04, 9.0)
        px -= 0.04
    for i in range(50):
        _add(start + (80 + i) * 60, 100.0, 100.0, 8.0)
    px = 100.10
    for i in range(10):
        _add(start + (130 + i) * 60, px, px + 0.08, 20.0)
        px += 0.08
    with sqlite3.connect(market) as conn:
        conn.execute("CREATE TABLE feature_ohlcv (ts TEXT, symbol TEXT, interval TEXT, open REAL, high REAL, low REAL, close REAL, volume REAL)")
        conn.executemany("INSERT INTO feature_ohlcv VALUES (?,?,?,?,?,?,?,?)", rows)
    last_bar = start + 139 * 60

    def _down(_path, _symbol, *, as_of):
        return {"horizons": {"1h": -0.01, "4h": -0.02}, "developing_trend": False}

    monkeypatch.setattr("backend.services.day_intraday_context.read_day_intraday_context", _down)
    assert discovery_day_signals(str(market), last_bar, now_ts=last_bar + 61) == []
    monkeypatch.setattr(
        "backend.services.day_intraday_context.read_day_intraday_context",
        lambda *_a, **_k: {"horizons": {"1h": 0.01, "4h": 0.02}, "developing_trend": True},
    )
    assert discovery_day_signals(str(market), last_bar, now_ts=last_bar + 61) == []


def test_structure_fill_rejects_red_bar_and_high_chase() -> None:
    from backend.services.paper_position_management import _structure_fill_still_valid

    rising = [{"open": 100.0 + i * 0.01, "high": 100.08 + i * 0.01, "low": 99.98 + i * 0.01, "close": 100.04 + i * 0.01} for i in range(20)]
    assert _structure_fill_still_valid("HTF_TREND_PULLBACK", rising)
    red = [dict(bar) for bar in rising]
    red[-1] = {"open": 100.30, "high": 100.32, "low": 100.10, "close": 100.18}
    assert not _structure_fill_still_valid("HTF_TREND_PULLBACK", red)
    chased = [{"open": 100.70, "high": 100.82, "low": 100.68, "close": 100.80} for _ in range(20)]
    chased[-2] = {"open": 100.60, "high": 100.72, "low": 100.58, "close": 100.70}
    assert not _structure_fill_still_valid("VWAP_REVERSION", chased)
    assert not _structure_fill_still_valid("RANGE_BOUNCE", chased)


def test_day_structure_learned_exit_waits_for_one_hour() -> None:
    from backend.services.paper_position_management import (
        LIFECYCLE_DAY_STRUCTURE,
        LIFECYCLE_DAY_VERIFIED,
        LIFECYCLE_SCALP,
        structure_intact_hold_terminal,
        structure_learned_exit_terminal,
    )

    assert structure_learned_exit_terminal(LIFECYCLE_DAY_STRUCTURE, 15.0, -0.01) is None
    assert structure_learned_exit_terminal(LIFECYCLE_DAY_STRUCTURE, 900.0, -0.01) is None
    assert structure_learned_exit_terminal(LIFECYCLE_DAY_STRUCTURE, 3599.0, -0.01) is None
    assert structure_learned_exit_terminal(LIFECYCLE_DAY_STRUCTURE, 3600.0, -0.01) == -0.01
    assert structure_learned_exit_terminal(LIFECYCLE_DAY_VERIFIED, 15.0, -0.01) == -0.01
    assert structure_learned_exit_terminal(LIFECYCLE_SCALP, 15.0, -0.01) == -0.01
    assert structure_catastrophic_exit_allowed(LIFECYCLE_DAY_STRUCTURE, 28.0 * 60.0) is False
    assert structure_catastrophic_exit_allowed(LIFECYCLE_DAY_STRUCTURE, 3599.0) is False
    assert structure_catastrophic_exit_allowed(LIFECYCLE_DAY_STRUCTURE, 3600.0) is True
    assert structure_catastrophic_exit_allowed(LIFECYCLE_DAY_VERIFIED, 15.0) is True
    assert structure_catastrophic_exit_allowed(LIFECYCLE_SCALP, 15.0) is True
    assert (
        structure_intact_hold_terminal(
            LIFECYCLE_DAY_STRUCTURE,
            mark=100.2,
            anchor=99.8,
            unrealized_net=-0.003,
            terminal=-0.009,
        )
        == -0.003
    )
    assert (
        structure_intact_hold_terminal(
            LIFECYCLE_DAY_STRUCTURE,
            mark=99.4,
            anchor=99.8,
            unrealized_net=-0.006,
            terminal=-0.009,
        )
        == -0.009
    )
    assert (
        structure_intact_hold_terminal(
            LIFECYCLE_SCALP,
            mark=100.2,
            anchor=99.8,
            unrealized_net=-0.003,
            terminal=-0.009,
        )
        == -0.009
    )


def test_structure_day_signals_reject_a_stale_fifteen_minute_close(tmp_path) -> None:
    from datetime import datetime, timezone

    from backend.services.paper_position_management import STRUCTURE_SIGNAL_MAX_AGE_SEC, structure_day_signals

    market = tmp_path / "stale15.db"
    start = 1_700_000_000
    with sqlite3.connect(market) as conn:
        conn.execute("CREATE TABLE feature_ohlcv (ts TEXT, symbol TEXT, interval TEXT, open REAL, high REAL, low REAL, close REAL, volume REAL)")
        rows = []
        px = 100.0
        for i in range(40):
            ts = start + i * 900
            iso = datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            rows.append((iso, "ETH-USDT", "15m", px, px + 0.4, px - 0.4, px + 0.1, 10.0))
            px += 0.1
        conn.executemany("INSERT INTO feature_ohlcv VALUES (?,?,?,?,?,?,?,?)", rows)
    last_open = start + 39 * 900
    fresh = structure_day_signals(str(market), last_open + 900, now_ts=last_open + 900 + 60)
    stale = structure_day_signals(str(market), last_open + 900, now_ts=last_open + 900 + STRUCTURE_SIGNAL_MAX_AGE_SEC + 1)
    assert stale == []
    assert isinstance(fresh, list)


def test_structure_day_signals_resample_1m_when_stored_15m_lags(tmp_path) -> None:
    from datetime import datetime, timezone

    from backend.services.paper_position_management import structure_day_signals
    from backend.services.verified_alpha_signals import expected_last_closed_open, htf_series_is_current

    market = tmp_path / "lag15.db"
    close_as_of = 1_700_003_700
    last_closed = expected_last_closed_open(close_as_of, 900)
    stale_last = last_closed - 900
    with sqlite3.connect(market) as conn:
        conn.execute("CREATE TABLE feature_ohlcv (ts TEXT, symbol TEXT, interval TEXT, open REAL, high REAL, low REAL, close REAL, volume REAL)")
        rows = []
        px = 100.0
        for i in range(40):
            ts = stale_last - (39 - i) * 900
            iso = datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            rows.append((iso, "ETH-USDT", "15m", px, px + 0.4, px - 0.4, px + 0.1, 10.0))
            px += 0.1
        start_1m = last_closed - 39 * 900
        for i in range(40 * 15):
            ts = start_1m + i * 60
            iso = datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            rows.append((iso, "ETH-USDT", "1m", px, px + 0.05, px - 0.05, px, 2.0))
        conn.executemany("INSERT INTO feature_ohlcv VALUES (?,?,?,?,?,?,?,?)", rows)
    from backend.services.paper_position_management import _fresh_htf_bars

    bars = _fresh_htf_bars(str(market), "ETHUSDT", "15m", 900, close_as_of + 4, 80)
    assert bars
    assert htf_series_is_current(bars[-1]["ts_epoch"], close_as_of + 4, 900)
    assert isinstance(structure_day_signals(str(market), int(close_as_of) - 60, now_ts=close_as_of + 4), list)


def test_paper_hold_extremes_fold_closed_1m_high_into_winner_water(tmp_path) -> None:
    from datetime import datetime, timezone

    from backend.services.day_v2.live_exit_evaluator import evaluate_day_v2_exit
    from backend.services.paper_position_management import paper_hold_extremes, stamp_position, update_excursion

    market = tmp_path / "hw.db"
    opened = 1_700_000_012.0
    peak_open = 1_700_000_120.0
    now = peak_open + 60.0
    with sqlite3.connect(market) as conn:
        conn.execute("CREATE TABLE feature_ohlcv (ts TEXT, symbol TEXT, interval TEXT, open REAL, high REAL, low REAL, close REAL, volume REAL)")
        rows = []
        for ts, high, low, close in (
            (1_700_000_000.0, 110.0, 90.0, 100.0),
            (peak_open, 105.0, 100.2, 101.0),
        ):
            iso = datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            rows.append((iso, "BTC-USDT", "1m", 100.0, high, low, close, 2.0))
        conn.executemany("INSERT INTO feature_ohlcv VALUES (?,?,?,?,?,?,?,?)", rows)
        stamp_position(
            conn,
            opportunity="HW1",
            engine_id="DAY_V2",
            symbol="BTCUSDT",
            setup="BREAKOUT_CONTINUATION",
            entry_price=100.0,
            opened=opened,
            atr_15m=1.2,
            frozen={"pm_lifecycle": LIFECYCLE_DAY_STRUCTURE, "pm_atr": 1.2, "pm_atr_1h": 3.0, "pm_anchor": 98.0, "pm_objective": 110.0},
        )
        high, low = paper_hold_extremes(str(market), "BTCUSDT", opened=opened, now=now, mark=101.0, high_water=100.0, low_water=100.0)
        assert high == pytest.approx(105.0)
        assert low == pytest.approx(100.0)
        state = update_excursion(conn, "HW1", 101.0, 100.0, 0.0006, observed_high=high, observed_low=low)
        assert state is not None
        assert float(state["high_water"]) == pytest.approx(105.0)
        sold = evaluate_day_v2_exit(
            engine_id="DAY_V2",
            entry_price=100.0,
            current_price=100.4,
            bar_low=100.4,
            highest_price=float(state["high_water"]),
            atr_at_entry=1.2,
            structural_anchor=98.0,
            target_price=110.0,
            entry_time=now - 3600.0,
            estimated_roundtrip_cost=0.0006,
            atr_1h_at_entry=3.0,
            now=now,
        )
        missed = evaluate_day_v2_exit(
            engine_id="DAY_V2",
            entry_price=100.0,
            current_price=100.4,
            bar_low=100.4,
            highest_price=101.0,
            atr_at_entry=1.2,
            structural_anchor=98.0,
            target_price=110.0,
            entry_time=now - 3600.0,
            estimated_roundtrip_cost=0.0006,
            atr_1h_at_entry=3.0,
            now=now,
        )
    assert sold is not None and sold["reason"] == "DAY_V2_WINNER_PROTECTION"
    assert missed is None


def test_verified_paper_exit_folds_1m_hold_extremes() -> None:
    import inspect

    from backend.services.verified_paper_execution import VerifiedPaper

    body = inspect.getsource(VerifiedPaper._exit)
    assert "paper_hold_extremes" in body
    assert "observed_high" in body
    assert "observed_low" in body
