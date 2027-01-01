import json
import sqlite3
from collections import Counter

import pytest
from test_early_sell_followthrough import NOW, _fixture

from backend.services.autonomous_research import verified_action_economics as econ
from backend.services.autonomous_research import verified_quote_capture as cap


def payload(at, update=1, *, bid=100.0, ask=100.01):
    return {
        "source": "websocket",
        "source_received_at": at - 0.5,
        "fetched_at": at - 0.25,
        "last_update_id": update,
        "bids": [[bid - 0.01 * i, 2.0] for i in range(5)],
        "asks": [[ask + 0.01 * i, 2.0] for i in range(5)],
    }


@pytest.mark.parametrize(
    ("changes", "reason"),
    [
        ({"source_received_at": None}, "stale_or_uncertified_receipt"),
        ({"source_received_at": 100.1}, "stale_or_uncertified_receipt"),
        ({"source_received_at": 90.0}, "stale_or_uncertified_receipt"),
        (
            {"source_received_at": 99.9, "fetched_at": 99.8},
            "stale_or_uncertified_receipt",
        ),
        ({"last_update_id": True}, "missing_or_repeated_update_id"),
        ({"last_update_id": 0}, "missing_or_repeated_update_id"),
        ({"source": "REST"}, "wrong_source_or_symbol"),
        ({"bids": [[100.0, 2.0]]}, "invalid_full_five_level_book"),
        ({"asks": [[99 + i, 2.0] for i in range(5)]}, "invalid_full_five_level_book"),
    ],
)
def test_reject_invalid_receipts_or_incomplete_depth(changes, reason):
    sample, status = cap.parse_sample(json.dumps(payload(100.0) | changes), "BTCUSDT", 100.0, 0)
    assert sample is None and status == reason


def test_duplicate_and_future_metadata_cannot_advance_path():
    row, status = cap.parse_sample(json.dumps(payload(100.0, 7)), "BTCUSDT", 100.0, 6)
    assert status == "valid"
    assert row["age"] == 0.5 and row["bid_qty"] == 10
    assert cap.qualified_metadata(row["metadata"], symbol="BTCUSDT", observed=100.0, age=0.5, last_id=6) == 7
    assert cap.qualified_metadata(row["metadata"], symbol="BTCUSDT", observed=100.0, age=0.5, last_id=7) is None
    assert cap.qualified_metadata(row["metadata"], symbol="BTCUSDT", observed=101.0, age=0.5, last_id=0) is None
    assert cap.parse_sample(json.dumps(payload(100.0, 7)), "BTCUSDT", 100.0, 7)[0] is None


def test_bounded_sample_writes_four_exact_rows_and_restart_id(tmp_path):
    db = tmp_path / "market.db"
    with sqlite3.connect(db):
        pass
    cap.ensure_capture_table(db)

    class LocalRedis:
        def mget(self, keys):
            assert keys == [f"scalp:ws_depth:{s}" for s in cap.SYMBOLS]
            return [json.dumps(payload(100.0, 7)) for _ in keys]

    last = {}
    assert cap.sample_once(db, LocalRedis(), last, clock=lambda: 100.0) == {"stored": 4}
    assert cap.sample_once(db, LocalRedis(), last, clock=lambda: 100.0) == {"missing_or_repeated_update_id": 4}
    assert cap.load_recent_ids(db, 101.0) == last == dict.fromkeys(cap.SYMBOLS, 7)
    with sqlite3.connect(db) as conn:
        assert (
            conn.execute(
                "SELECT COUNT(*) FROM verified_ws_quote_tape WHERE book_source=? AND engine='' AND selected_action='quote'",
                (cap.SOURCE,),
            ).fetchone()[0]
            == 4
        )


def test_storage_contention_does_not_advance_provenance(monkeypatch, tmp_path):
    class Redis:
        def mget(self, keys):
            return [json.dumps(payload(100.0, 7)) for _ in keys]

    def busy(*args):
        raise sqlite3.OperationalError("locked")

    monkeypatch.setattr(cap, "persist_samples", busy)
    last = {}
    assert cap.sample_once(tmp_path / "x", Redis(), last, clock=lambda: 100.0) == {"storage_OperationalError": 4}
    assert last == {}


def test_storage_contention_retries_once_then_stores(monkeypatch, tmp_path):
    class Redis:
        def mget(self, keys):
            return [json.dumps(payload(100.0, 7)) for _ in keys]

    db = tmp_path / "quotes.db"
    with sqlite3.connect(db):
        pass
    cap.ensure_capture_table(db)
    calls = {"n": 0}
    real = cap.persist_samples

    def flaky_persist(path, samples):
        calls["n"] += 1
        if calls["n"] == 1:
            raise sqlite3.OperationalError("locked")
        return real(path, samples)

    monkeypatch.setattr(cap, "persist_samples", flaky_persist)
    last = {}
    out = cap.sample_once(db, Redis(), last, clock=lambda: 100.0)
    assert calls["n"] == 2
    assert out.get("stored") == 4
    assert last == dict.fromkeys(cap.SYMBOLS, 7)


@pytest.mark.parametrize("engine", ["DAY_V2", "SCALP_V2"])
def test_independent_websocket_fills_quote_gap_not_fabricated_fills(engine):
    paper, market, base, stamp = _fixture(engine)
    market.execute("DELETE FROM decision_book_tape WHERE id>0")
    market.execute("CREATE TABLE verified_ws_quote_tape AS SELECT * FROM decision_book_tape WHERE 0")
    for i, offset in enumerate(range(15, int(econ.CHECKPOINT[engine]) + 1, 15), 1):
        at = stamp + offset
        bid = 101.0 if offset == econ.CHECKPOINT[engine] else 99.5
        row, status = cap.parse_sample(
            json.dumps(payload(at, i, bid=bid, ask=bid + 0.01)),
            "BTCUSDT",
            at,
            0,
        )
        assert status == "valid"
        market.execute(
            "INSERT INTO verified_ws_quote_tape VALUES(?,?,?,?,?,?,?,?,?,?,?)",
            (
                i,
                row["stamp"],
                "BTCUSDT",
                cap.SOURCE,
                "",
                "quote",
                row["age"],
                row["levels"],
                row["bid"],
                row["ask"],
                row["metadata"],
            ),
        )
    result = econ._exit_followthrough(paper, market, base, Counter(), NOW)
    assert result["path_complete"]
    assert result["ws_sample_count"] == econ.CHECKPOINT[engine] // 15
    assert result["incremental_net_bps"] == pytest.approx(100.0)
    # A fake repeated update cannot be treated as continuous coverage.
    row = market.execute("SELECT extras_json FROM verified_ws_quote_tape WHERE id=2").fetchone()[0]
    data = json.loads(row)
    data["last_update_id"] = 1
    market.execute(
        "UPDATE verified_ws_quote_tape SET extras_json=? WHERE id=2",
        (json.dumps(data),),
    )
    result = econ._exit_followthrough(paper, market, base, Counter(), NOW)
    assert result is not None and not result["path_complete"]


def test_learning_launch_is_independent_of_training_event_loop():
    import ast
    from pathlib import Path

    tree = ast.parse((Path(__file__).resolve().parents[1] / "start_ai_learning.py").read_text())
    thread = next(n for n in ast.walk(tree) if isinstance(n, ast.Call) and any(k.arg == "target" and isinstance(k.value, ast.Name) and k.value.id == "run_quote_capture" for k in n.keywords))
    assert any(k.arg == "daemon" and isinstance(k.value, ast.Constant) and k.value.value is True for k in thread.keywords)
