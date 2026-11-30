"""A false unattributed removal must not hand a live remainder to an older fill.

Also proves the verified learning write changes state and does not change the
verified order edge.
"""

from __future__ import annotations

import sqlite3
from types import SimpleNamespace

from backend.services.engine_strategy_dust import (
    EVENT_CONVERSION,
    EVENT_UNATTRIBUTED,
    attribute_unclaimed_strategy_dust,
    ensure_schema,
)


def _db() -> sqlite3.Connection:
    conn = sqlite3.connect(":memory:")
    ensure_schema(conn)
    conn.execute(
        """
        CREATE TABLE live_exchange_fills (
            id INTEGER PRIMARY KEY,
            mystic_trade_id TEXT,
            symbol TEXT,
            side TEXT,
            executed_qty REAL,
            fee_amount REAL,
            fee_asset TEXT,
            avg_fill_price REAL
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE paper_trades (
            trade_id TEXT, side TEXT, engine_id TEXT, strategy_id TEXT, price REAL, timestamp TEXT
        )
        """
    )
    return conn


def test_unattributed_removal_does_not_block_the_owning_fill():
    conn = _db()
    conn.execute("INSERT INTO live_exchange_fills VALUES (1,'old','ETH/USDT','BUY',0.0184,0.00000368,'ETH',2712.73)")
    conn.execute("INSERT INTO live_exchange_fills VALUES (2,'old','ETH/USDT','SELL',0.0183,0.01,'USDT',2713.52)")
    conn.execute("INSERT INTO live_exchange_fills VALUES (3,'new','ETH/USDT','BUY',0.1609,0.00003218,'ETH',1672.76)")
    conn.execute("INSERT INTO live_exchange_fills VALUES (4,'new','ETH/USDT','SELL',0.1608,0.05,'USDT',1668.29)")
    conn.executemany(
        "INSERT INTO paper_trades VALUES (?,?,?,?,?,?)",
        [
            ("old", "BUY", "SCALP_V2", "", 2712.73, "2026-11-01T00:00:00+00:00"),
            ("new", "BUY", "DAY_V2", "", 1672.76, "2026-11-29T18:29:59+00:00"),
        ],
    )
    conn.execute(
        """
        INSERT INTO external_balance_events
        (detected_at, symbol, asset, engine_id, source_trade_id, quantity, event_class, venue_evidence_json, source)
        VALUES ('2026-11-30T06:07:02+00:00','ETH/USDT','ETH','DAY_V2','new',0.00006782,?, '{}', 'test')
        """,
        (EVENT_UNATTRIBUTED,),
    )
    claimed = attribute_unclaimed_strategy_dust(conn, symbol="ETH/USDT", max_quantity=0.00006782)
    assert [row["source_trade_id"] for row in claimed] == ["new"]
    assert claimed[0]["engine_id"] == "DAY_V2"
    stored = conn.execute("SELECT entry_price FROM engine_strategy_dust WHERE source_trade_id='new'").fetchone()
    assert abs(stored[0] - 1672.76) < 1e-6
    conn.execute(
        """
        INSERT INTO external_balance_events
        (detected_at, symbol, asset, engine_id, source_trade_id, quantity, event_class, venue_evidence_json, source)
        VALUES ('2026-11-30T06:08:00+00:00','ETH/USDT','ETH','SCALP_V2','old',0.00009,?, '{}', 'test')
        """,
        (EVENT_CONVERSION,),
    )
    again = attribute_unclaimed_strategy_dust(conn, symbol="ETH/USDT", max_quantity=0.00009)
    assert all(row["source_trade_id"] != "old" for row in again)
    conn.close()


def test_verified_learning_updates_state_and_not_the_order_edge(tmp_path):
    from backend.services.adaptive_learning import current_strategy_version, observe
    from backend.services.verified_alpha_signals import verified_scalp_executable_edge

    db = str(tmp_path / "learn.db")
    before = verified_scalp_executable_edge()["final_executable_edge_pct"]
    version = current_strategy_version("SCALP_V2")
    assert observe(
        db,
        engine="SCALP_V2",
        symbol="XRPUSDT",
        setup="BTC_LEAD_LAG_SCALP",
        regime="verified_alpha",
        metric="trade_net",
        value=-0.007356,
        strategy_version=version,
        now=1_700_000_000.0,
    )
    conn = sqlite3.connect(db)
    row = conn.execute("SELECT n, ewma FROM adaptive_metric_state").fetchone()
    assert row[0] == 1
    assert abs(row[1] + 0.007356) < 1e-12
    assert observe(
        db,
        engine="SCALP_V2",
        symbol="XRPUSDT",
        setup="BTC_LEAD_LAG_SCALP",
        regime="verified_alpha",
        metric="trade_net",
        value=0.001,
        strategy_version=version,
        now=1_700_001_800.0,
    )
    after = conn.execute("SELECT n, ewma FROM adaptive_metric_state").fetchone()
    assert after[0] > 1
    assert after[1] != row[1]
    assert verified_scalp_executable_edge()["final_executable_edge_pct"] == before
    conn.close()


def test_verified_hold_horizon_and_stop_for_each_follower():
    from backend.services.day_v2.live_exit_evaluator import evaluate_day_v2_exit
    from backend.services.scalp_v2.exit_evaluator import evaluate_scalp_v2_exit

    for symbol in ("ETH/USDT", "SOL/USDT", "XRP/USDT"):
        pos = SimpleNamespace(
            engine_id="SCALP_V2",
            symbol=symbol,
            entry_price=100.0,
            entry_thesis="BTC_LEAD_LAG_SCALP",
            highest_price=100.0,
            lowest_price=100.0,
        )
        held = evaluate_scalp_v2_exit(position=pos, current_price=100.0, net_pnl_pct=0.0, hold_minutes=10, bar_low=99.0, symbol=symbol)
        assert held.get("action") != "sell"
        horizon = evaluate_scalp_v2_exit(position=pos, current_price=99.5, net_pnl_pct=-0.005, hold_minutes=30, bar_low=99.4, symbol=symbol)
        assert horizon.get("reason") == "SCALP_V2_VERIFIED_HORIZON_EXIT"
        stopped = evaluate_scalp_v2_exit(position=pos, current_price=96.0, net_pnl_pct=-0.04, hold_minutes=5, bar_low=96.9, symbol=symbol)
        assert stopped.get("reason") == "SCALP_V2_CATASTROPHIC_STOP"
        day_hold = evaluate_day_v2_exit(
            engine_id="DAY_V2",
            entry_price=100.0,
            current_price=100.0,
            bar_low=99.0,
            highest_price=100.0,
            atr_at_entry=1.0,
            structural_anchor=97.5,
            target_price=101.5,
            entry_time=1_000.0,
            estimated_roundtrip_cost=0.00066,
            setup="BTC_LEAD_LAG_CATCHUP",
            now=1_000.0 + 20 * 60,
        )
        assert not day_hold or day_hold.get("action") != "sell"
        day_exit = evaluate_day_v2_exit(
            engine_id="DAY_V2",
            entry_price=100.0,
            current_price=100.2,
            bar_low=99.8,
            highest_price=100.4,
            atr_at_entry=1.0,
            structural_anchor=97.5,
            target_price=101.5,
            entry_time=1_000.0,
            estimated_roundtrip_cost=0.00066,
            setup="BTC_LEAD_LAG_CATCHUP",
            now=1_000.0 + 60 * 60,
        )
        assert day_exit and day_exit.get("reason") == "DAY_V2_VERIFIED_HORIZON_EXIT"
