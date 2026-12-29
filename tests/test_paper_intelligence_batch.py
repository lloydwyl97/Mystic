"""Regression cases for the combined paper intelligence update."""

import json
import sqlite3

import pytest

from backend.services.autonomous_research.counterfactual_learning import ensure_counterfactual_tables
from backend.services.autonomous_research.paper_policy_review import account, buy_hold_marks, score
from backend.services.day_intraday_context import _window_returns, forecast_calibration_adjustment
from backend.services.paper_intelligence import calibration
from backend.services.paper_position_management import ensure_position_tables
from backend.services.verified_paper_execution import SCHEMA, ledger_path


def test_missing_exact_endpoint_never_stretches_an_hour():
    bars = [(t, t + 1, 2) for t in range(0, 7260, 60) if t != 3600]
    result = _window_returns(bars, 7200)
    assert result["1h"] is None
    assert result["2h"] == pytest.approx(7200)
    assert _window_returns(bars, 7260)["15m"] is None


def test_day_bias_only_uses_day_pairs_available_before_entry(tmp_path):
    path = tmp_path / "paper.db"
    with sqlite3.connect(path) as db:
        ensure_counterfactual_tables(db)
        for i in range(12):
            engine = "DAY_V2" if i < 5 or i == 11 else "SCALP_V2"
            error = .001 if i < 5 else -.01
            db.execute("""
                INSERT INTO paper_forecast_error_log
                (opportunity,engine_id,symbol,setup,closed_at,predicted_net,realized_net,forecast_error,forecast_lineage)
                VALUES (?,?, 'ETHUSDT','same',?,0,?,?,'paired_decision_time')
            """, (str(i), engine, i, error, error))
    assert forecast_calibration_adjustment(str(path), "same", before=11) == pytest.approx(.001)


def test_ledger_pairs_one_position_two_exits_without_legacy_data(tmp_path):
    market = tmp_path / "market.db"
    with sqlite3.connect(market) as db:
        db.execute("CREATE TABLE paper_trades (pnl REAL)")
        db.execute("INSERT INTO paper_trades VALUES(9999)")
    meta = {"model_digest": "m", "prediction_id": "p", "expected_net": .01,
            "posterior_estimate": .02, "predictive_sd": .003, "base_qty": 2, "decision_ask": 50}
    with sqlite3.connect(ledger_path(market)) as db:
        db.executescript(SCHEMA)
        ensure_position_tables(db)
        ensure_counterfactual_tables(db)
        db.execute("""
            INSERT INTO paper_execution_chain
            (opportunity,prediction_id,decision_id,engine_id,strategy,symbol,setup,decision_at,
             sealed_forecast_at,model_digest,decision_result,entry_fill_id,chain_status,closed_at,entry_context_json)
            VALUES ('a','p','d','DAY_V2','s','SOLUSDT','x',10,9,'m','PAPER_FILLED',1,'ROUND_TRIP_CLOSED',40,?)
        """, (json.dumps(meta),))
        db.execute("INSERT INTO paper_entry_priority VALUES('DAY_V2',10,11,'a','[]','[]',?)",
                   (json.dumps({"a": meta}),))
        db.executemany("""
            INSERT INTO paper_trades(id,opportunity,engine_id,symbol,side,filled,quantity,price,pnl,fee)
            VALUES (?,'a','DAY_V2','SOLUSDT',?,?,?,?,?,0)
        """, [(1, "BUY", 12, 2, 50, None), (2, "SELL", 30, 1, 52, 2), (3, "SELL", 40, 1, 49, -1)])
        db.execute("""
            INSERT INTO paper_forecast_error_log
            (opportunity,engine_id,symbol,setup,predicted_net,realized_net,closed_at,model_digest,forecast_lineage)
            VALUES ('a','DAY_V2','SOLUSDT','x',.01,.01,40,'m','paired_decision_time')
        """)
    report = calibration(market)
    d = report["details"]["DAY_V2"]["total"]
    assert (d["n"], d["fills"], d["wins"], d["paired"], d["pnl"]) == (1, 2, 1, 1, 1)
    assert d["mae"] == 0
    assert report["details"]["SCALP_V2"]["total"]["n"] == 0
    with sqlite3.connect(ledger_path(market)) as db:
        db.execute("UPDATE paper_entry_priority SET recorded_at=20")
    stale = calibration(market)["details"]["DAY_V2"]["total"]
    assert stale["paired"] == 0 and stale["pnl"] == 1


def test_reserved_period_and_delayed_outcomes_are_excluded():
    def case(t, label, available):
        return dict(id=str(t), decision=t, label=label, available=available, engine="DAY_V2",
                    symbol="ETHUSDT", target=.03, incumbent=.01)

    rows = [case(1, 4, 5), case(2, 6, 7), case(8, 9, 11), case(11, 12, 13), case(15, 16, 17)]
    reserved = score(rows, reserved_from=11)
    assert [r["history"] for r in reserved] == [1, 1]
    assert reserved[0]["candidate"] == reserved[1]["candidate"]
    assert score(rows)[-1]["history"] == 3
    with pytest.raises(ValueError):
        score([rows[0], dict(rows[1], engine="SCALP_V2")])


def test_simultaneous_engine_capital_is_separate(monkeypatch):
    monkeypatch.setenv("DAY_CAPITAL_SHARE", ".5")
    monkeypatch.setenv("SCALP_CAPITAL_SHARE", ".5")
    row = dict(entry=1, exit=2, id="a", engine="DAY_V2", symbol="BTCUSDT", cost=40, proceeds=41)
    replay = account([row, dict(row, id="b", engine="SCALP_V2"), dict(row, id="c")], 100)
    assert replay["entries"] == 2 and replay["equity"] == 102
    assert replay["reconciliation_residual"] == 0


def test_benchmark_never_prices_an_empty_book():
    with sqlite3.connect(":memory:") as db:
        db.execute("""CREATE TABLE decision_book_tape(id,ts_utc,symbol,book_source,book_age_sec,
                    levels_json,best_bid,best_ask)""")
        assert buy_hold_marks(db, 1, 201, 1000)["equal_weight_net"] is None


def test_entry_inputs_preserve_zero_and_reject_bad_receipts():
    from backend.services.verified_paper_execution import _entry_vector

    assert _entry_vector({"a": 0, "b": -1}, ("a", "b")) == (0, -1)
    assert _entry_vector({"a": 0}, ("a", "b")) is None
    assert _entry_vector({"a": float("nan")}, ("a",)) is None
