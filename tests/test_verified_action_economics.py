import json
import sqlite3
from datetime import datetime, timezone

import pytest

from backend.services.autonomous_research.counterfactual_learning import (
    backfill_authoritative_forecasts,
    record_confirmed_forecast_error,
    sealed_forecast_digest,
)
from backend.services.autonomous_research.verified_action_economics import (
    _continuation,
    _depth_value,
    _iso,
    sequential_observed_cohort,
    walk_forward,
)


def _ledger():
    db = sqlite3.connect(":memory:")
    db.executescript("""
      CREATE TABLE paper_execution_chain(opportunity TEXT, engine_id TEXT, symbol TEXT,
      model_digest TEXT, prediction_id TEXT, sealed_forecast_at REAL, decision_at REAL,
      entry_context_json TEXT, entry_fill_id INTEGER, chain_status TEXT);
      CREATE TABLE paper_trades(id INTEGER, opportunity TEXT, engine_id TEXT, symbol TEXT,
      side TEXT, filled REAL, is_synthetic INTEGER, mode TEXT);
      CREATE TABLE paper_entry_priority(engine_id TEXT, decision_at REAL, recorded_at REAL, forecasts_json TEXT);
      CREATE TABLE paper_decisions(opportunity TEXT, decision_at REAL);
    """)
    meta = {"model_digest": "sealed-digest", "prediction_id": "sealed-prediction", "expected_net": 0.01}
    db.execute("INSERT INTO paper_execution_chain VALUES(?,?,?,?,?,?,?,?,?,?)", ("o", "DAY_V2", "BTCUSDT", "sealed-digest", "sealed-prediction", 99, 100, json.dumps(meta), 7, "ROUND_TRIP_CLOSED"))
    db.execute("INSERT INTO paper_trades VALUES(?,?,?,?,?,?,?,?)", (7, "o", "DAY_V2", "BTCUSDT", "BUY", 105, 0, "paper"))
    db.execute("INSERT INTO paper_entry_priority VALUES(?,?,?,?)", ("DAY_V2", 100, 103, json.dumps({"o": meta})))
    db.execute("INSERT INTO paper_decisions VALUES(?,?)", ("o", 100))
    return db


def _record(db):
    record_confirmed_forecast_error(
        db,
        opportunity="o",
        engine_id="DAY_V2",
        symbol="BTCUSDT",
        setup="x",
        regime_label="x",
        exit_reason="x",
        predicted_net=0.01,
        realized_net=-0.02,
        mfe_pct=0,
        mae_pct=0.02,
        hold_seconds=60,
        closed_at=200,
    )


def test_confirmed_writer_and_backfill_restore_exact_digest_once():
    db = _ledger()
    _record(db)
    assert db.execute("SELECT model_digest FROM paper_forecast_error_log").fetchone()[0] == "sealed-digest"
    db.execute("UPDATE paper_forecast_error_log SET model_digest=NULL")
    assert backfill_authoritative_forecasts(db) == 1
    row = db.execute("SELECT model_digest,predicted_net,realized_net,forecast_error FROM paper_forecast_error_log").fetchone()
    assert row[0] == "sealed-digest"
    assert row[1:] == pytest.approx((0.01, -0.02, -0.03))
    assert backfill_authoritative_forecasts(db) == 0


@pytest.mark.parametrize(
    "sql",
    [
        "UPDATE paper_entry_priority SET recorded_at=106",
        "UPDATE paper_execution_chain SET sealed_forecast_at=101",
        "UPDATE paper_execution_chain SET model_digest='different'",
        "UPDATE paper_trades SET is_synthetic=1",
        "UPDATE paper_trades SET mode='live'",
        "UPDATE paper_trades SET symbol='ETHUSDT'",
        "UPDATE paper_execution_chain SET chain_status='ENTRY_FILLED'",
        "UPDATE paper_entry_priority SET forecasts_json='{}'",
    ],
)
def test_digest_does_not_invent_identity(sql):
    db = _ledger()
    db.execute(sql)
    assert sealed_forecast_digest(db, "o", "DAY_V2", "BTCUSDT", 0.01) is None
    _record(db)
    assert db.execute("SELECT model_digest FROM paper_forecast_error_log").fetchone()[0] is None


def test_same_id_different_forecast_is_not_attributed():
    db = _ledger()
    assert sealed_forecast_digest(db, "o", "DAY_V2", "BTCUSDT", 0.02) is None


def test_depth_walk_requires_whole_quantity():
    raw = json.dumps({"bids": [[100, 1], [99, 0.5]]})
    assert _depth_value(raw, 1.5) == pytest.approx(149.5)
    assert _depth_value(raw, 1.6) is None
    assert _depth_value('{"bids":[[99,1],[100,1]]}', 2) is None
    assert _depth_value(raw, float("nan")) is None


def _row(i, t, available=None):
    return {
        "id": str(i),
        "symbol": "BTCUSDT",
        "engine": "DAY_V2",
        "decision": t,
        "label": t + 10,
        "available": t + 11 if available is None else available,
        "features": [float(i % 3), 0.0],
        "target": 0.01 if i % 2 else -0.01,
        "incumbent": 0.001,
        "base": 0.0,
        "cost": 10.0,
        "proceeds": 10.1,
        "entry": t,
        "exit": t + 10,
    }


def test_chronological_folds_require_materialized_prior_labels():
    start = datetime(2026, 12, 1, tzinfo=timezone.utc).timestamp()
    prior = [_row(i, start + (i // 12) * 86400 + (i % 12) * 60) for i in range(24)]
    test = _row(25, start + 2 * 86400)
    result, scored = walk_forward([*prior, test])
    assert result["scored"] == 1 and scored[0]["id"] == "25"
    # Move only one label's availability beyond the test. It cannot train.
    prior[0]["available"] = test["decision"] + 1
    result, _ = walk_forward([*prior, test])
    assert result["scored"] == 0 and result["max_prior_nonoverlap"] == 23


def test_training_purges_overlapping_same_symbol_episodes():
    start = datetime(2026, 12, 1, tzinfo=timezone.utc).timestamp()
    prior = [_row(i, start + (i // 12) * 86400 + (i % 12) * 5) for i in range(24)]
    result, _ = walk_forward([*prior, _row(25, start + 2 * 86400)])
    assert result["scored"] == 0
    assert result["max_prior_nonoverlap"] == 12


def test_account_uses_observed_notional_and_reconciles():
    rows = [dict(_row(1, 100), calibrated=0.01), dict(_row(2, 105), calibrated=0.02)]
    result = sequential_observed_cohort(rows, "calibrated", 100)
    assert result["entries"] == 1 and result["capacity_skips"] == 1
    assert result["net_usd"] == pytest.approx(0.1) and result["reconciliation_residual"] == 0


def test_continuation_targets_incremental_full_depth_cash_not_entry_pnl():
    from collections import Counter

    paper = sqlite3.connect(":memory:")
    market = sqlite3.connect(":memory:")
    paper.row_factory = market.row_factory = sqlite3.Row
    paper.execute(
        "CREATE TABLE paper_position_decisions(opportunity TEXT, evaluated_at REAL, bucket INTEGER, action TEXT, reason TEXT, features_json TEXT, continuation_net REAL, unrealized_net REAL)"
    )
    market.execute("CREATE TABLE decision_book_tape(id INTEGER,symbol TEXT,engine TEXT,book_source TEXT,extras_json TEXT,ts_utc TEXT,book_age_sec REAL,levels_json TEXT,best_bid REAL,best_ask REAL)")
    point = 400.0
    paper.execute("INSERT INTO paper_position_decisions VALUES(?,?,?,?,?,?,?,?)", ("o", point, 1, "hold", "HOLD", json.dumps({"mark": 100, "high_water": 101, "low_water": 99}), 0.03, -0.001))
    identity = f"paper_executable_quote|o|quote|{_iso(point)}"
    market.execute(
        "INSERT INTO decision_book_tape VALUES(?,?,?,?,?,?,?,?,?,?)", (1, "BTCUSDT", "DAY_V2", "paper_executable_quote", identity, _iso(point), 0.2, json.dumps({"bids": [[100, 1]]}), 100, 100.01)
    )
    r = {"opportunity": "o", "engine_id": "DAY_V2", "symbol": "BTCUSDT"}
    base = {"available": 600.0, "label": 550.0}
    legs = (1.0, 100.0, 0.02, 100.0, 100.02, 102.0, 550.0, 550.0)
    out = _continuation(paper, market, r, base, legs, Counter())
    assert out["target"] == pytest.approx((102 - 99.98) / 99.98)
    assert out["liquidation"] == pytest.approx(99.98)
    market.execute("UPDATE decision_book_tape SET levels_json='{\"bids\":[[100,0.2]]}'")
    counts = Counter()
    assert _continuation(paper, market, r, base, legs, counts) is None
    assert counts["continuation_insufficient_depth"] == 1


def test_new_simulated_receipts_use_original_observation_and_priority():
    from backend.services.autonomous_research.counterfactual_learning import (
        _clean_levels,
        _new_receipt_provenance,
        _receipt_entry_time,
        entry_quote_time,
    )
    from backend.services.autonomous_research.verified_action_economics import _receipt_qualified_unfilled

    assert entry_quote_time(100, 115) == 100
    assert _receipt_entry_time(100, 115, 119) == 119
    assert _clean_levels([[100, 1], [100, 2]], buy=True) == []
    assert _clean_levels([[100, 1], [101, 2]], buy=False) == []
    target = (61.875 * 0.999 - 62.5625) / 62.5625
    clocks = [100.0, 119.0, 115.0, 3720.0, 3780.0]
    timing = {
        "entry_reference_at": 119.0,
        "entry_quote_at": 118.0,
        "entry_book_age_sec": 0.5,
        "exit_quote_at": 3720.0,
        "exit_book_age_sec": 0.1,
        "entry_avg_ask": 100.0,
        "quantity": 0.625,
        "exit_avg_bid": 99.0,
        "entry_fee": 0.0625,
        "fee_rate": 0.001,
    }
    record = {"horizon_sec": 3600, "learning_provenance_json": _new_receipt_provenance(target, "size_executable_quote", 3720.0, 3780.0, timing=timing, observed=115.0, priority=119.0)}
    assert _receipt_qualified_unfilled(record, clocks, target)
    for changed in ({"entry_reference_at": 100}, {"entry_quote_at": 120}, {"exit_book_age_sec": -1}, {"quantity": 0.5}, {"entry_book_age_sec": float("inf")}):
        record["learning_provenance_json"] = _new_receipt_provenance(target, "size_executable_quote", 3720.0, 3780.0, timing=dict(timing, **changed), observed=115.0, priority=119.0)
        assert not _receipt_qualified_unfilled(record, clocks, target)
    record["learning_provenance_json"] = None
    assert not _receipt_qualified_unfilled(record, clocks, target)


def test_closed_legs_do_not_cross_engine_or_symbol_identity():
    from backend.services.autonomous_research.verified_action_economics import _closed_legs

    db = sqlite3.connect(":memory:")
    db.row_factory = sqlite3.Row
    db.execute("""CREATE TABLE paper_trades(id INTEGER, opportunity TEXT, engine_id TEXT,
        symbol TEXT, side TEXT, quantity REAL, price REAL, fee REAL, filled REAL,
        pnl REAL, mode TEXT, is_synthetic INTEGER, counts_toward_realized INTEGER)""")
    db.executemany(
        "INSERT INTO paper_trades VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
        [
            (1, "o", "DAY_V2", "BTCUSDT", "BUY", 1, 100, 0, 100, 0, "paper", 0, 1),
            (2, "o", "DAY_V2", "BTCUSDT", "SELL", 1, 101, 0, 200, 1, "paper", 0, 1),
        ],
    )
    r = {"opportunity": "o", "engine_id": "DAY_V2", "symbol": "BTCUSDT", "closed_at": 200.0, "realized_net": 0.01}
    assert _closed_legs(db, r) is not None
    db.execute("UPDATE paper_trades SET symbol='ETHUSDT' WHERE id=2")
    assert _closed_legs(db, r) is None
