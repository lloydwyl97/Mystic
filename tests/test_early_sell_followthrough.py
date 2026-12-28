import json
import sqlite3
from collections import Counter
from datetime import datetime

import pytest

from backend.services.autonomous_research import verified_action_economics as econ

NOW = datetime.fromisoformat(econ.FOLLOWTHROUGH_SINCE).timestamp() + 7200


def _fixture(engine="DAY_V2", *, decision_offset=600):
    paper = sqlite3.connect(":memory:")
    market = sqlite3.connect(":memory:")
    paper.row_factory = market.row_factory = sqlite3.Row
    paper.executescript("""
      CREATE TABLE paper_trades(id INTEGER,opportunity TEXT,side TEXT,engine_id TEXT,symbol TEXT,quantity REAL,price REAL,fee REAL,filled REAL,exit_reason TEXT,
              mode TEXT,is_synthetic INTEGER,counts_toward_realized INTEGER);
      CREATE TABLE paper_position_decisions(opportunity TEXT,bucket INTEGER,action TEXT,reason TEXT,evaluated_at REAL,features_json TEXT);
    """)
    market.execute(
        "CREATE TABLE decision_book_tape(id INTEGER,ts_utc TEXT,symbol TEXT,book_source TEXT,engine TEXT,selected_action TEXT,"
        "book_age_sec REAL,levels_json TEXT,best_bid REAL,best_ask REAL,extras_json TEXT)"
    )
    bought = NOW - 4000
    stamp = bought + decision_offset
    sold = stamp + 1
    reason = engine + "_LEARNED_CONTINUATION"
    paper.execute("INSERT INTO paper_trades VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)", (1, "o", "BUY", engine, "BTCUSDT", 1.0, 100.0, 0.02, bought, None, "paper", 0, 1))
    paper.execute("INSERT INTO paper_trades VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)", (2, "o", "SELL", engine, "BTCUSDT", 1.0, 100.0, 0.02, sold, reason, "paper", 0, 1))
    paper.execute("INSERT INTO paper_position_decisions VALUES(?,?,?,?,?,?)", ("o", 1, "sell", reason, stamp, json.dumps({"anchor": 99.0})))
    for i, offset in enumerate(range(0, int(econ.CHECKPOINT[engine]) + 31, 15)):
        clock = stamp + offset
        bid = 101.0 if offset >= econ.CHECKPOINT[engine] else 99.5
        if offset > econ.CHECKPOINT[engine]:
            bid = 120.0  # must not pick this later, more favorable quote
        iso = econ._iso(clock)
        market.execute(
            "INSERT INTO decision_book_tape VALUES(?,?,?,?,?,?,?,?,?,?,?)",
            (i, iso, "BTCUSDT", "paper_executable_quote", "", "quote", 0.1, json.dumps({"bids": [[bid, 2.0]]}), bid, bid + 0.01, f"paper_executable_quote||quote|{iso}"),
        )
    return paper, market, {"engine": engine, "symbol": "BTCUSDT", "id": "o", "entry": bought, "exit": sold, "proceeds": 99.98, "available": sold + 30}, stamp


@pytest.mark.parametrize("engine", ["DAY_V2", "SCALP_V2"])
def test_first_fixed_terminal_book_full_size_net_fee_once(engine):
    p, m, b, stamp = _fixture(engine)
    counts = Counter()
    row = econ._exit_followthrough(p, m, b, counts, NOW)
    assert row["incremental_net_usd"] == pytest.approx(0.9998)
    assert row["incremental_net_bps"] == pytest.approx(100.0)
    assert row["observed_min_bps"] == pytest.approx(-50.0)
    assert row["decision"] == stamp and counts["complete_sampled_path"] == 1 and row["path_complete"]


@pytest.mark.parametrize(
    "sql,db,reason",
    [
        ("UPDATE paper_trades SET exit_reason='DAY_V2_STRUCTURAL_INVALIDATION' WHERE side='SELL'", "p", "not_learned_sell"),
        ("UPDATE paper_trades SET quantity=.5 WHERE side='SELL'", "p", "invalid_actual_fill"),
        ("UPDATE paper_position_decisions SET evaluated_at=evaluated_at-100", "p", "sell_decision_clock_mismatch"),
        ("UPDATE decision_book_tape SET book_age_sec=20 WHERE id=20", "m", "terminal_invalid_quote"),
        ("UPDATE decision_book_tape SET extras_json='wrong' WHERE id=20", "m", "terminal_invalid_quote"),
        ("UPDATE decision_book_tape SET levels_json='{\"bids\":[[101,0.1]]}' WHERE id=20", "m", "terminal_insufficient_or_invalid_full_depth"),
        ("DELETE FROM decision_book_tape WHERE id>=20", "m", "missing_terminal_quote"),
        ("UPDATE decision_book_tape SET engine='DAY_V2' WHERE id>=20", "m", "missing_terminal_quote"),
    ],
)
def test_invalid_path_or_protective_exit_never_imputed(sql, db, reason):
    p, m, b, _ = _fixture()
    (p if db == "p" else m).execute(sql)
    counts = Counter()
    assert econ._exit_followthrough(p, m, b, counts, NOW) is None
    assert counts[reason] == 1


def test_horizon_not_extended_and_new_window_separated():
    p, m, b, _ = _fixture(decision_offset=3500)
    counts = Counter()
    assert econ._exit_followthrough(p, m, b, counts, NOW) is None
    assert counts["outside_existing_horizon"] == 1
    p, m, b, _ = _fixture()
    cohorts = {"DAY_V2": {"BUY_actual": [b]}, "SCALP_V2": {"BUY_actual": []}}
    r = econ.evaluate_exit_followthrough(p, m, cohorts, NOW)
    assert r["per_engine"]["DAY_V2"]["development"]["observed"] == 0
    assert r["per_engine"]["DAY_V2"]["prospective"]["observed"] == 1
    assert r["promotion_supported"] is False and r["authority_changed"] is False


@pytest.mark.parametrize(
    "sql,reason",
    [
        ("DELETE FROM decision_book_tape WHERE id BETWEEN 2 AND 6", "sampling_gap"),
        ("UPDATE decision_book_tape SET book_age_sec=20 WHERE id=2", "invalid_intermediate_quote"),
        ("UPDATE decision_book_tape SET extras_json='wrong' WHERE id=2", "invalid_intermediate_quote"),
        ("UPDATE decision_book_tape SET levels_json='{\"bids\":[[99.5,0.1]]}' WHERE id=2", "intermediate_depth"),
    ],
)
def test_intermediate_failure_retains_terminal_only_not_path(sql, reason):
    p, m, b, _ = _fixture()
    m.execute(sql)
    counts = Counter()
    row = econ._exit_followthrough(p, m, b, counts, NOW)
    assert row is not None and row["path_complete"] is False
    assert row["incremental_net_bps"] == pytest.approx(100.0)
    assert counts["terminal_only_" + reason] == 1 and counts["complete_sampled_path"] == 0
