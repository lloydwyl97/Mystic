"""Counterfactual entry prices stay causal and do not touch the paper account."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from backend.services.autonomous_research.counterfactual_learning import (
    _entry_ref_price,
    _hypothetical_outcome,
    ensure_counterfactual_tables,
    entry_quote_time,
    get_counterfactual_forecast_adjustment,
    rebuild_counterfactual_targets,
    reconcile_counterfactual_execution,
    resolve_verified_paper_counterfactuals,
)


def _iso(epoch: float) -> str:
    return datetime.fromtimestamp(epoch, timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def _market(path: Path) -> None:
    conn = sqlite3.connect(path)
    conn.execute("CREATE TABLE feature_ohlcv (ts TEXT, symbol TEXT, interval TEXT, open REAL, high REAL, low REAL, close REAL, volume REAL)")
    conn.execute(
        """
        CREATE TABLE decision_book_tape (
            id INTEGER PRIMARY KEY, ts_utc TEXT, symbol TEXT, best_bid REAL, best_ask REAL,
            bid_qty_top5 REAL, ask_qty_top5 REAL, book_age_sec REAL, book_source TEXT, levels_json TEXT
        )
        """
    )
    # Bar opens at 940 and closes at 1000 with close 100. The next bar closes at 1060 with close 999.
    conn.execute(
        "INSERT INTO feature_ohlcv VALUES (?,?,?,?,?,?,?,?)",
        (_iso(940), "ETH-USDT", "1m", 90, 110, 80, 100, 1),
    )
    conn.execute(
        "INSERT INTO feature_ohlcv VALUES (?,?,?,?,?,?,?,?)",
        (_iso(1000), "ETH-USDT", "1m", 100, 120, 90, 999, 1),
    )
    conn.execute(
        "INSERT INTO feature_ohlcv VALUES (?,?,?,?,?,?,?,?)",
        (_iso(1060), "ETH-USDT", "1m", 999, 1000, 990, 1010, 1),
    )
    conn.commit()
    conn.close()


def test_a_late_evaluation_does_not_use_the_earlier_ask(tmp_path: Path, monkeypatch) -> None:
    market = tmp_path / "market.db"
    paper = tmp_path / "paper.db"
    _market(market)
    with sqlite3.connect(market) as db:
        _quote(db, 990, 99.0, 101.0, 5.0, 5.0, json.dumps({"bids": [[99.0, 5.0]], "asks": [[101.0, 5.0]]}))
        _quote(db, 1060, 110.0, 111.0, 5.0, 5.0, json.dumps({"bids": [[110.0, 5.0]], "asks": [[111.0, 5.0]]}))
    with sqlite3.connect(paper) as db:
        db.execute(
            """
            CREATE TABLE paper_decisions (
                opportunity TEXT PRIMARY KEY, engine_id TEXT, symbol TEXT, setup TEXT,
                decision_at REAL, observed_at REAL, result TEXT
            )
            """
        )
        db.execute("INSERT INTO paper_decisions VALUES ('late','DAY_V2','ETHUSDT','VWAP_REVERSION',1000,1200,'PAPER_VERIFIED_COOLDOWN')")
    monkeypatch.setattr("backend.services.autonomous_research.counterfactual_learning.verified_horizon_seconds", lambda _engine: 60)
    assert entry_quote_time(1000, 1200) == 1200
    assert entry_quote_time(1000, 1020) == 1000
    resolve_verified_paper_counterfactuals(str(paper), str(market), now_ts=3000, max_batch=2)
    with sqlite3.connect(paper) as db:
        basis = db.execute("SELECT price_basis FROM paper_counterfactual_outcomes WHERE opportunity='late'").fetchone()
    assert basis is None or basis[0] != "size_executable_quote"


def test_entry_reference_ignores_a_candle_that_closes_after_the_decision(tmp_path: Path) -> None:
    market = tmp_path / "market.db"
    _market(market)
    assert _entry_ref_price(str(market), "ETHUSDT", 1000.0) == 100.0
    assert _entry_ref_price(str(market), "ETHUSDT", 999.0) is None


def test_executable_quote_round_trip_is_labeled_and_does_not_change_cash(tmp_path: Path, monkeypatch) -> None:
    market = tmp_path / "market.db"
    paper = tmp_path / "paper.db"
    _market(market)
    with sqlite3.connect(market) as db:
        db.execute(
            "INSERT INTO decision_book_tape (ts_utc, symbol, best_bid, best_ask, bid_qty_top5, ask_qty_top5, book_age_sec, book_source, levels_json) VALUES (?,?,?,?,?,?,?,?,?)",
            (
                datetime.fromtimestamp(990, timezone.utc).isoformat(),
                "ETHUSDT",
                99.0,
                101.0,
                5.0,
                5.0,
                0.2,
                "paper_executable_quote",
                json.dumps({"bids": [[99.0, 5.0]], "asks": [[101.0, 5.0]]}),
            ),
        )
        db.execute(
            "INSERT INTO decision_book_tape (ts_utc, symbol, best_bid, best_ask, bid_qty_top5, ask_qty_top5, book_age_sec, book_source, levels_json) VALUES (?,?,?,?,?,?,?,?,?)",
            (
                datetime.fromtimestamp(1060, timezone.utc).isoformat(),
                "ETHUSDT",
                110.0,
                111.0,
                5.0,
                5.0,
                0.2,
                "paper_executable_quote",
                json.dumps({"bids": [[110.0, 5.0]], "asks": [[111.0, 5.0]]}),
            ),
        )
    with sqlite3.connect(paper) as db:
        db.execute("CREATE TABLE paper_account (id INTEGER PRIMARY KEY, cash REAL, principal REAL)")
        db.execute("INSERT INTO paper_account VALUES (1, 871.53, 957.98)")
        db.execute("CREATE TABLE paper_trades (id INTEGER PRIMARY KEY, opportunity TEXT, side TEXT, pnl REAL, is_synthetic INTEGER, filled REAL)")
        db.execute(
            """
            CREATE TABLE paper_decisions (
                opportunity TEXT PRIMARY KEY, engine_id TEXT, symbol TEXT, setup TEXT,
                decision_at REAL, observed_at REAL, result TEXT
            )
            """
        )
        db.execute("INSERT INTO paper_decisions VALUES ('old','DAY_V2','ETHUSDT','VWAP_REVERSION',1000,1000,'PAPER_VERIFIED_COOLDOWN')")
        db.execute("INSERT INTO paper_decisions VALUES ('new','DAY_V2','ETHUSDT','VWAP_REVERSION',5000,5000,'PAPER_VERIFIED_COOLDOWN')")
    monkeypatch.setattr(
        "backend.services.paper_position_management.verified_horizon_seconds",
        lambda _engine: 60,
    )
    monkeypatch.setattr(
        "backend.services.autonomous_research.counterfactual_learning.verified_horizon_seconds",
        lambda _engine: 60,
    )
    resolve_verified_paper_counterfactuals(str(paper), str(market), now_ts=3000, max_batch=2)
    with sqlite3.connect(paper) as db:
        db.row_factory = sqlite3.Row
        assert db.execute("SELECT cash, principal FROM paper_account").fetchone()[:] == (871.53, 957.98)
        assert db.execute("SELECT COUNT(*) FROM paper_trades").fetchone()[0] == 0
        row = db.execute(
            """
            SELECT price_basis, outcome_source, original_net_return, label_at, available_at
            FROM paper_counterfactual_outcomes WHERE opportunity='old'
            """
        ).fetchone()
    assert row is not None
    assert row["price_basis"] == "size_executable_quote"
    assert row["outcome_source"] == "COUNTERFACTUAL_SIMULATED"
    assert row["label_at"] < 3000
    assert row["available_at"] == 3000
    marked = _hypothetical_outcome(str(market), symbol="ETHUSDT", decision_ts=1000, horizon_sec=60, before=2000)
    assert marked is not None
    assert marked[2] == "size_executable_quote"
    assert row["label_at"] == marked[1]
    early, early_meta = get_counterfactual_forecast_adjustment(str(paper), engine_id="DAY_V2", symbol="ETHUSDT", setup="VWAP_REVERSION", before_epoch=2000)
    _late, late_meta = get_counterfactual_forecast_adjustment(str(paper), engine_id="DAY_V2", symbol="ETHUSDT", setup="VWAP_REVERSION", before_epoch=3001)
    assert early_meta["counterfactual_samples"] == 0
    assert early == 0.0
    assert late_meta["counterfactual_samples"] == 1
    no_quote = tmp_path / "noquote.db"
    _market(no_quote)
    approx = _hypothetical_outcome(str(no_quote), symbol="ETHUSDT", decision_ts=1000, horizon_sec=60, before=2000)
    assert approx is not None
    assert approx[2] == "approximate_1m_close"


def test_executable_hold_reaches_the_forecast_adjustment(tmp_path: Path) -> None:
    paper = tmp_path / "paper.db"
    conn = sqlite3.connect(paper)
    ensure_counterfactual_tables(conn)
    for i, net in enumerate((0.01, 0.02, 0.0, -0.01, 0.015)):
        conn.execute(
            """
        INSERT INTO paper_hold_observations (
            hold_id, engine_id, symbol, bar_open_ts, ref_price, horizon_sec,
            resolved_at, available_at, counterfactual_net_return, price_basis, outcome_source
        ) VALUES (?,?,?,?,?,?,?,?,?,?,?)
        """,
            (f"h{i}", "SCALP_V2", "BTCUSDT", 300 + i * 300, 100, 1800, 2000 + i, 2000 + i, net, "size_executable_quote", "COUNTERFACTUAL_SIMULATED"),
        )
    conn.commit()
    conn.close()
    adj, meta = get_counterfactual_forecast_adjustment(str(paper), engine_id="SCALP_V2", symbol="BTCUSDT", setup="BTC_LEAD_LAG_SCALP", before_epoch=3000)
    assert meta["hold_samples"] >= 5
    assert adj != 0.0


def test_rebuild_keeps_the_original_target(tmp_path: Path) -> None:
    market = tmp_path / "market.db"
    paper = tmp_path / "paper.db"
    _market(market)
    conn = sqlite3.connect(paper)
    ensure_counterfactual_tables(conn)
    conn.execute(
        """
        INSERT INTO paper_counterfactual_outcomes (
            opportunity, engine_id, symbol, setup, decision_result, decision_at, horizon_sec,
            resolved_at, counterfactual_net_return, price_basis, outcome_source
        ) VALUES ('old','DAY_V2','ETHUSDT','VWAP_REVERSION','PAPER_VERIFIED_COOLDOWN',1000,60,1200,0.5,'observed_bid_mark','COUNTERFACTUAL_SIMULATED')
        """
    )
    conn.commit()
    changed = rebuild_counterfactual_targets(conn, str(market), limit=10)
    conn.commit()
    row = conn.execute("SELECT original_net_return, original_price_basis, original_resolved_at, label_at, price_basis FROM paper_counterfactual_outcomes").fetchone()
    conn.close()
    assert changed == 1
    assert row[0] == 0.5
    assert row[1] == "observed_bid_mark"
    assert row[2] == 1200
    assert row[3] == 1120
    assert row[4] == "approximate_1m_close"


def test_rebuild_prices_a_late_hold_at_the_evaluation_clock(tmp_path: Path) -> None:
    market = tmp_path / "market.db"
    paper = tmp_path / "paper.db"
    _market(market)
    with sqlite3.connect(market) as db:
        _quote(db, 990, 99.0, 101.0, 5.0, 5.0, json.dumps({"bids": [[99.0, 5.0]], "asks": [[101.0, 5.0]]}))
        _quote(db, 1060, 110.0, 111.0, 5.0, 5.0, json.dumps({"bids": [[110.0, 5.0]], "asks": [[111.0, 5.0]]}))
        _quote(db, 1200, 140.0, 150.0, 5.0, 5.0, json.dumps({"bids": [[140.0, 5.0]], "asks": [[150.0, 5.0]]}))
        _quote(db, 1260, 148.0, 149.0, 5.0, 5.0, json.dumps({"bids": [[148.0, 5.0]], "asks": [[149.0, 5.0]]}))
    early = _hypothetical_outcome(str(market), symbol="ETHUSDT", decision_ts=1000, horizon_sec=60, before=1400)
    late = _hypothetical_outcome(str(market), symbol="ETHUSDT", decision_ts=1200, horizon_sec=60, before=1400)
    assert early is not None and late is not None and early[0] != late[0]
    conn = sqlite3.connect(paper)
    ensure_counterfactual_tables(conn)
    conn.execute(
        """
        INSERT INTO paper_hold_observations (
            hold_id, engine_id, symbol, bar_open_ts, ref_price, horizon_sec, evaluated_at,
            resolved_at, counterfactual_net_return, price_basis, outcome_source
        ) VALUES ('late','SCALP_V2','ETHUSDT',940,100,60,1200,1300,0.5,'preserved_unrebuilt','COUNTERFACTUAL_SIMULATED')
        """
    )
    conn.commit()
    rebuild_counterfactual_targets(conn, str(market), limit=10)
    conn.commit()
    row = conn.execute("SELECT counterfactual_net_return, price_basis FROM paper_hold_observations").fetchone()
    conn.close()
    assert row[0] == late[0]
    assert row[1] == late[2]


def test_a_late_executable_outcome_is_corrected_without_touching_cash_or_the_original(tmp_path: Path) -> None:
    market = tmp_path / "market.db"
    paper = tmp_path / "paper.db"
    _market(market)
    with sqlite3.connect(market) as db:
        _quote(db, 990, 99.0, 101.0, 5.0, 5.0, json.dumps({"bids": [[99.0, 5.0]], "asks": [[101.0, 5.0]]}))
        _quote(db, 1060, 110.0, 111.0, 5.0, 5.0, json.dumps({"bids": [[110.0, 5.0]], "asks": [[111.0, 5.0]]}))
        _quote(db, 1200, 149.0, 150.0, 5.0, 5.0, json.dumps({"bids": [[149.0, 5.0]], "asks": [[150.0, 5.0]]}))
        _quote(db, 1260, 151.0, 151.5, 5.0, 5.0, json.dumps({"bids": [[151.0, 5.0]], "asks": [[151.5, 5.0]]}))
    early = _hypothetical_outcome(str(market), symbol="ETHUSDT", decision_ts=1000, horizon_sec=60, before=1180)
    late = _hypothetical_outcome(str(market), symbol="ETHUSDT", decision_ts=1200, horizon_sec=60, before=1380)
    assert early is not None and late is not None and early[2] == "size_executable_quote" and late[2] == "size_executable_quote" and late[0] != early[0]
    conn = sqlite3.connect(paper)
    ensure_counterfactual_tables(conn)
    conn.execute("CREATE TABLE paper_account (id INTEGER PRIMARY KEY, cash REAL, principal REAL)")
    conn.execute("INSERT INTO paper_account VALUES (1, 459.40, 957.98)")
    conn.execute(
        """
        CREATE TABLE paper_decisions (
            opportunity TEXT PRIMARY KEY, engine_id TEXT, symbol TEXT, setup TEXT,
            decision_at REAL, observed_at REAL, result TEXT
        )
        """
    )
    conn.execute("INSERT INTO paper_decisions VALUES ('late','DAY_V2','ETHUSDT','VWAP_REVERSION',1000,1200,'PAPER_VERIFIED_COOLDOWN')")
    conn.execute("INSERT INTO paper_decisions VALUES ('nobook','DAY_V2','BTCUSDT','VWAP_REVERSION',1000,1200,'PAPER_VERIFIED_COOLDOWN')")
    conn.execute(
        """
        INSERT INTO paper_counterfactual_outcomes (
            opportunity, engine_id, symbol, setup, decision_result, decision_at, horizon_sec,
            resolved_at, counterfactual_net_return, price_basis, outcome_source,
            original_net_return, original_price_basis, label_at, available_at
        ) VALUES ('late','DAY_V2','ETHUSDT','VWAP_REVERSION','PAPER_VERIFIED_COOLDOWN',1000,60,1300,?, 'size_executable_quote','COUNTERFACTUAL_SIMULATED',0.5,'size_executable_quote',1060,1300)
        """,
        (early[0],),
    )
    conn.execute(
        """
        INSERT INTO paper_counterfactual_outcomes (
            opportunity, engine_id, symbol, setup, decision_result, decision_at, horizon_sec,
            resolved_at, counterfactual_net_return, price_basis, outcome_source,
            original_net_return, original_price_basis, label_at, available_at
        ) VALUES ('nobook','DAY_V2','BTCUSDT','VWAP_REVERSION','PAPER_VERIFIED_COOLDOWN',1000,60,1300,-0.01,'size_executable_quote','COUNTERFACTUAL_SIMULATED',-0.2,'size_executable_quote',1060,1300)
        """
    )
    conn.commit()
    from backend.services.autonomous_research.counterfactual_learning import LATE_WITHOUT_ENTRY_QUOTE, correct_late_evaluation_evidence

    changed = correct_late_evaluation_evidence(conn, str(market), limit=10, migrated_at=4000)
    conn.commit()
    assert changed == 2
    assert correct_late_evaluation_evidence(conn, str(market), limit=10, migrated_at=9000) == 0
    assert tuple(conn.execute("SELECT cash, principal FROM paper_account").fetchone()) == (459.40, 957.98)
    priced = tuple(
        conn.execute("SELECT counterfactual_net_return, price_basis, original_net_return, prior_net_return, available_at FROM paper_counterfactual_outcomes WHERE opportunity='late'").fetchone()
    )
    withdrawn = tuple(conn.execute("SELECT counterfactual_net_return, price_basis, original_net_return, available_at FROM paper_counterfactual_outcomes WHERE opportunity='nobook'").fetchone())
    conn.close()
    assert priced[0] == late[0]
    assert priced[1] == "size_executable_quote"
    assert priced[2] == 0.5
    assert priced[3] == early[0]
    assert priced[4] == 4000
    assert withdrawn[0] == -0.01
    assert withdrawn[1] == LATE_WITHOUT_ENTRY_QUOTE
    assert withdrawn[2] == -0.2
    assert withdrawn[3] == 4000
    _before, before_meta = get_counterfactual_forecast_adjustment(str(paper), engine_id="DAY_V2", symbol="ETHUSDT", setup="VWAP_REVERSION", before_epoch=4000)
    _after, after_meta = get_counterfactual_forecast_adjustment(str(paper), engine_id="DAY_V2", symbol="ETHUSDT", setup="VWAP_REVERSION", before_epoch=4001)
    assert before_meta["counterfactual_samples"] == 0
    assert after_meta["counterfactual_samples"] == 1


def test_a_later_label_cannot_enter_an_earlier_decision(tmp_path: Path) -> None:
    paper = tmp_path / "paper.db"
    conn = sqlite3.connect(paper)
    ensure_counterfactual_tables(conn)
    for i in range(5):
        conn.execute(
            """
            INSERT INTO paper_hold_observations (
                hold_id, engine_id, symbol, bar_open_ts, ref_price, horizon_sec,
                resolved_at, label_at, available_at, counterfactual_net_return, price_basis, outcome_source,
                original_resolved_at
            ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)
            """,
            (f"h{i}", "SCALP_V2", "ETHUSDT", 300 + i * 300, 100, 1800, 1000, 5000, 5001, 0.05, "size_executable_quote", "COUNTERFACTUAL_SIMULATED", 1000),
        )
    conn.execute(
        """
        INSERT INTO paper_hold_observations (
            hold_id, engine_id, symbol, bar_open_ts, ref_price, horizon_sec,
            resolved_at, label_at, counterfactual_net_return, price_basis, outcome_source
        ) VALUES ('mark','SCALP_V2','ETHUSDT',9000,100,1800,1000,1000,0.5,'observed_quote_mark','COUNTERFACTUAL_SIMULATED')
        """
    )
    conn.commit()
    conn.close()
    early, early_meta = get_counterfactual_forecast_adjustment(str(paper), engine_id="SCALP_V2", symbol="ETHUSDT", setup="BTC_LEAD_LAG_SCALP", before_epoch=3000)
    late, late_meta = get_counterfactual_forecast_adjustment(str(paper), engine_id="SCALP_V2", symbol="ETHUSDT", setup="BTC_LEAD_LAG_SCALP", before_epoch=6000)
    assert early_meta["hold_samples"] == 0
    assert early == 0.0
    assert late_meta["hold_samples"] == 5
    assert late_meta["hold_lineage"] == "size_executable_hold_v1"
    assert late_meta["hold_contribution"] > 0.00035
    assert late == 0.00035
    assert late_meta["cap_applied"] is True
    assert late_meta["capped_adjustment"] == 0.00035


def test_displayed_size_below_the_probe_stays_a_quote_mark(tmp_path: Path) -> None:
    market = tmp_path / "thin.db"
    _market(market)
    with sqlite3.connect(market) as db:
        db.execute(
            "INSERT INTO decision_book_tape (ts_utc, symbol, best_bid, best_ask, bid_qty_top5, ask_qty_top5, book_age_sec, book_source) VALUES (?,?,?,?,?,?,?,?)",
            (datetime.fromtimestamp(990, timezone.utc).isoformat(), "ETHUSDT", 99.0, 101.0, 5.0, 0.01, 0.2, "paper_executable_quote"),
        )
        db.execute(
            "INSERT INTO decision_book_tape (ts_utc, symbol, best_bid, best_ask, bid_qty_top5, ask_qty_top5, book_age_sec, book_source) VALUES (?,?,?,?,?,?,?,?)",
            (datetime.fromtimestamp(1060, timezone.utc).isoformat(), "ETHUSDT", 110.0, 111.0, 5.0, 5.0, 0.2, "paper_executable_quote"),
        )
    marked = _hypothetical_outcome(str(market), symbol="ETHUSDT", decision_ts=1000, horizon_sec=60, before=2000)
    assert marked is not None
    assert marked[2] == "observed_quote_mark"


def _quote(db, ts, bid, ask, bid_qty, ask_qty, levels) -> None:
    db.execute(
        "INSERT INTO decision_book_tape (ts_utc, symbol, best_bid, best_ask, bid_qty_top5, ask_qty_top5, book_age_sec, book_source, levels_json) VALUES (?,?,?,?,?,?,?,?,?)",
        (datetime.fromtimestamp(ts, timezone.utc).isoformat(), "ETHUSDT", bid, ask, bid_qty, ask_qty, 0.2, "paper_executable_quote", levels),
    )


def test_best_level_shortfall_uses_deeper_prices_when_the_aggregate_can_fill(tmp_path: Path) -> None:
    market = tmp_path / "levels.db"
    _market(market)
    with sqlite3.connect(market) as db:
        _quote(db, 990, 99.0, 101.0, 5.0, 5.1, json.dumps({"bids": [[99.0, 5.0]], "asks": [[101.0, 0.1], [130.0, 5.0]]}))
        _quote(db, 1060, 110.0, 111.0, 5.0, 5.0, json.dumps({"bids": [[110.0, 5.0]], "asks": [[111.0, 5.0]]}))
    walked = _hypothetical_outcome(str(market), symbol="ETHUSDT", decision_ts=1000, horizon_sec=60, before=2000)
    touch_market = tmp_path / "touch.db"
    _market(touch_market)
    with sqlite3.connect(touch_market) as db:
        _quote(db, 990, 99.0, 101.0, 5.0, 5.0, json.dumps({"bids": [[99.0, 5.0]], "asks": [[101.0, 5.0]]}))
        _quote(db, 1060, 110.0, 111.0, 5.0, 5.0, json.dumps({"bids": [[110.0, 5.0]], "asks": [[111.0, 5.0]]}))
    touch = _hypothetical_outcome(str(touch_market), symbol="ETHUSDT", decision_ts=1000, horizon_sec=60, before=2000)
    assert walked is not None and touch is not None
    assert walked[2] == "size_executable_quote"
    assert touch[2] == "size_executable_quote"
    assert walked[0] < touch[0]


def test_aggregate_quantity_without_level_prices_is_not_size_executable(tmp_path: Path) -> None:
    market = tmp_path / "aggregate.db"
    _market(market)
    with sqlite3.connect(market) as db:
        db.execute(
            "INSERT INTO decision_book_tape (ts_utc, symbol, best_bid, best_ask, bid_qty_top5, ask_qty_top5, book_age_sec, book_source) VALUES (?,?,?,?,?,?,?,?)",
            (datetime.fromtimestamp(990, timezone.utc).isoformat(), "ETHUSDT", 99.0, 101.0, 5.0, 5.0, 0.2, "paper_executable_quote"),
        )
        db.execute(
            "INSERT INTO decision_book_tape (ts_utc, symbol, best_bid, best_ask, bid_qty_top5, ask_qty_top5, book_age_sec, book_source) VALUES (?,?,?,?,?,?,?,?)",
            (datetime.fromtimestamp(1060, timezone.utc).isoformat(), "ETHUSDT", 110.0, 111.0, 5.0, 5.0, 0.2, "paper_executable_quote"),
        )
    marked = _hypothetical_outcome(str(market), symbol="ETHUSDT", decision_ts=1000, horizon_sec=60, before=2000)
    assert marked is not None
    assert marked[2] == "cumulative_top5_mark"


def test_corrected_record_waits_for_its_availability_time(tmp_path: Path) -> None:
    paper = tmp_path / "paper.db"
    conn = sqlite3.connect(paper)
    ensure_counterfactual_tables(conn)
    for i in range(5):
        conn.execute(
            """
            INSERT INTO paper_hold_observations (
                hold_id, engine_id, symbol, bar_open_ts, ref_price, horizon_sec,
                resolved_at, label_at, available_at, counterfactual_net_return, price_basis, outcome_source
            ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)
            """,
            (f"h{i}", "DAY_V2", "SOLUSDT", 900 + i * 900, 100, 3600, 1000, 1000, 5000, 0.01, "size_executable_quote", "COUNTERFACTUAL_SIMULATED"),
        )
    conn.commit()
    conn.close()
    early, early_meta = get_counterfactual_forecast_adjustment(str(paper), engine_id="DAY_V2", symbol="SOLUSDT", setup="VWAP_REVERSION", before_epoch=3000)
    _late, late_meta = get_counterfactual_forecast_adjustment(str(paper), engine_id="DAY_V2", symbol="SOLUSDT", setup="VWAP_REVERSION", before_epoch=6000)
    assert early_meta["hold_samples"] == 0
    assert early == 0.0
    assert late_meta["hold_samples"] == 5
    assert late_meta["hold_contribution"] != 0.0


def test_previously_rebuilt_record_keeps_originals_and_recomputes_together(tmp_path: Path) -> None:
    market = tmp_path / "market.db"
    paper = tmp_path / "paper.db"
    _market(market)
    with sqlite3.connect(market) as db:
        db.execute(
            "INSERT INTO decision_book_tape (ts_utc, symbol, best_bid, best_ask, bid_qty_top5, ask_qty_top5, book_age_sec, book_source) VALUES (?,?,?,?,?,?,?,?)",
            (datetime.fromtimestamp(990, timezone.utc).isoformat(), "ETHUSDT", 99.0, 101.0, 5.0, 5.0, 0.2, "paper_executable_quote"),
        )
        db.execute(
            "INSERT INTO decision_book_tape (ts_utc, symbol, best_bid, best_ask, bid_qty_top5, ask_qty_top5, book_age_sec, book_source) VALUES (?,?,?,?,?,?,?,?)",
            (datetime.fromtimestamp(1060, timezone.utc).isoformat(), "ETHUSDT", 110.0, 111.0, 5.0, 5.0, 0.2, "paper_executable_quote"),
        )
    conn = sqlite3.connect(paper)
    ensure_counterfactual_tables(conn)
    conn.execute(
        """
        INSERT INTO paper_counterfactual_outcomes (
            opportunity, engine_id, symbol, setup, decision_result, decision_at, horizon_sec,
            resolved_at, label_at, counterfactual_net_return, price_basis, outcome_source,
            original_net_return, original_price_basis, original_resolved_at
        ) VALUES ('old','DAY_V2','ETHUSDT','VWAP_REVERSION','PAPER_VERIFIED_COOLDOWN',1000,60,1200,1200,0.5,'size_executable_quote','COUNTERFACTUAL_SIMULATED',0.2,'observed_bid_mark',1100)
        """
    )
    conn.commit()
    changed = reconcile_counterfactual_execution(conn, str(market), limit=10, migrated_at=9000)
    conn.commit()
    row = conn.execute(
        """
        SELECT original_net_return, original_price_basis, original_resolved_at,
               prior_net_return, prior_price_basis, prior_label_at,
               counterfactual_net_return, price_basis, label_at, available_at, outcome_source
        FROM paper_counterfactual_outcomes
        """
    ).fetchone()
    conn.close()
    marked = _hypothetical_outcome(str(market), symbol="ETHUSDT", decision_ts=1000, horizon_sec=60, before=1180)
    assert changed == 1
    assert marked is not None
    assert row[0] == 0.2
    assert row[1] == "observed_bid_mark"
    assert row[2] == 1100
    assert row[3] == 0.5
    assert row[4] == "size_executable_quote"
    assert row[5] == 1200
    assert row[6] == marked[0]
    assert row[7] == marked[2] == "cumulative_top5_mark"
    assert row[8] == marked[1]
    assert row[9] == 9000
    assert row[10] == "COUNTERFACTUAL_SIMULATED"


def test_missing_or_early_availability_cannot_enter_learning(tmp_path: Path) -> None:
    paper = tmp_path / "paper.db"
    conn = sqlite3.connect(paper)
    ensure_counterfactual_tables(conn)
    conn.execute(
        """
        INSERT INTO paper_hold_observations (
            hold_id, engine_id, symbol, bar_open_ts, ref_price, horizon_sec,
            resolved_at, label_at, available_at, counterfactual_net_return, price_basis, outcome_source
        ) VALUES ('early','SCALP_V2','BTCUSDT',300,100,1800,1000,5000,1000,0.2,'size_executable_quote','COUNTERFACTUAL_SIMULATED')
        """
    )
    conn.execute(
        """
        INSERT INTO paper_hold_observations (
            hold_id, engine_id, symbol, bar_open_ts, ref_price, horizon_sec,
            resolved_at, label_at, counterfactual_net_return, price_basis, outcome_source
        ) VALUES ('unreceived','SCALP_V2','BTCUSDT',600,100,1800,1000,1000,0.2,'size_executable_quote','COUNTERFACTUAL_SIMULATED')
        """
    )
    conn.commit()
    conn.close()
    _adj, meta = get_counterfactual_forecast_adjustment(str(paper), engine_id="SCALP_V2", symbol="BTCUSDT", setup="BTC_LEAD_LAG_SCALP", before_epoch=4000)
    assert meta["hold_samples"] == 0


def test_partial_book_and_stale_exit_are_not_executable(tmp_path: Path) -> None:
    partial = tmp_path / "partial.db"
    _market(partial)
    with sqlite3.connect(partial) as db:
        _quote(db, 990, 99.0, 100.0, 0.05, 0.05, json.dumps({"bids": [[99.0, 1.0]], "asks": [[100.0, 0.05]]}))
        _quote(db, 1060, 110.0, 111.0, 5.0, 5.0, json.dumps({"bids": [[110.0, 5.0]], "asks": [[111.0, 5.0]]}))
    marked = _hypothetical_outcome(str(partial), symbol="ETHUSDT", decision_ts=1000, horizon_sec=60, before=2000)
    assert marked is not None
    assert marked[2] != "size_executable_quote"
    thin_bid = tmp_path / "thinbid.db"
    _market(thin_bid)
    with sqlite3.connect(thin_bid) as db:
        _quote(db, 990, 99.0, 101.0, 5.0, 5.0, json.dumps({"bids": [[99.0, 5.0]], "asks": [[101.0, 5.0]]}))
        _quote(db, 1060, 110.0, 111.0, 0.01, 5.0, json.dumps({"bids": [[110.0, 0.01]], "asks": [[111.0, 5.0]]}))
    one_side = _hypothetical_outcome(str(thin_bid), symbol="ETHUSDT", decision_ts=1000, horizon_sec=60, before=2000)
    assert one_side is not None
    assert one_side[2] != "size_executable_quote"
    stale = tmp_path / "stale.db"
    _market(stale)
    with sqlite3.connect(stale) as db:
        _quote(db, 990, 99.0, 101.0, 5.0, 5.0, json.dumps({"bids": [[99.0, 5.0]], "asks": [[101.0, 5.0]]}))
        db.execute(
            "INSERT INTO decision_book_tape (ts_utc, symbol, best_bid, best_ask, bid_qty_top5, ask_qty_top5, book_age_sec, book_source, levels_json) VALUES (?,?,?,?,?,?,?,?,?)",
            (datetime.fromtimestamp(1060, timezone.utc).isoformat(), "ETHUSDT", 110.0, 111.0, 5.0, 5.0, 120.0, "paper_executable_quote", json.dumps({"bids": [[110.0, 5.0]], "asks": [[111.0, 5.0]]})),
        )
    stale_mark = _hypothetical_outcome(str(stale), symbol="ETHUSDT", decision_ts=1000, horizon_sec=60, before=2000)
    assert stale_mark is None or stale_mark[2] != "size_executable_quote"
    crossed = tmp_path / "crossed.db"
    _market(crossed)
    with sqlite3.connect(crossed) as db:
        _quote(db, 990, 99.0, 101.0, 5.0, 5.0, json.dumps({"bids": [[99.0, 5.0]], "asks": [[90.0, 5.0]]}))
        _quote(db, 1060, 110.0, 111.0, 5.0, 5.0, json.dumps({"bids": [[110.0, 5.0]], "asks": [[111.0, 5.0]]}))
    impossible = _hypothetical_outcome(str(crossed), symbol="ETHUSDT", decision_ts=1000, horizon_sec=60, before=2000)
    assert impossible is not None
    assert impossible[2] != "size_executable_quote"


def test_walked_round_trip_pays_both_taker_fees(tmp_path: Path) -> None:
    from backend.config.trading_economics import TAKER_FEE

    market = tmp_path / "fees.db"
    _market(market)
    with sqlite3.connect(market) as db:
        _quote(db, 990, 100.0, 101.0, 5.0, 5.0, json.dumps({"bids": [[100.0, 5.0]], "asks": [[101.0, 5.0]]}))
        _quote(db, 1060, 110.0, 111.0, 5.0, 5.0, json.dumps({"bids": [[110.0, 5.0]], "asks": [[111.0, 5.0]]}))
    marked = _hypothetical_outcome(str(market), symbol="ETHUSDT", decision_ts=1000, horizon_sec=60, before=2000)
    assert marked is not None
    assert marked[2] == "size_executable_quote"
    gross = (110.0 - 101.0) / 101.0
    assert marked[0] < gross - (2 * TAKER_FEE) + 1e-9


def test_provenance_and_migration_leave_the_account_unchanged(tmp_path: Path) -> None:
    from backend.services.autonomous_research.counterfactual_learning import stamp_learning_provenance

    market = tmp_path / "market.db"
    paper = tmp_path / "paper.db"
    _market(market)
    conn = sqlite3.connect(paper)
    ensure_counterfactual_tables(conn)
    conn.execute("CREATE TABLE paper_account (id INTEGER PRIMARY KEY, cash REAL, principal REAL)")
    conn.execute("INSERT INTO paper_account VALUES (1, 431.01, 957.98)")
    conn.execute("CREATE TABLE paper_trades (id INTEGER PRIMARY KEY, opportunity TEXT, side TEXT, pnl REAL, filled REAL)")
    conn.execute("INSERT INTO paper_trades VALUES (1, 'fill', 'SELL', -1.25, 1000)")
    conn.execute(
        """
        INSERT INTO paper_counterfactual_outcomes (
            opportunity, engine_id, symbol, setup, decision_result, decision_at, horizon_sec,
            resolved_at, label_at, available_at, counterfactual_net_return, price_basis, outcome_source,
            original_net_return, original_price_basis, original_resolved_at,
            prior_net_return, prior_price_basis, prior_label_at, execution_revision
        ) VALUES (
            'old','DAY_V2','ETHUSDT','VWAP_REVERSION','PAPER_VERIFIED_COOLDOWN',1000,60,
            1200,1060,9000,-0.01,'cumulative_top5_mark','COUNTERFACTUAL_SIMULATED',
            0.2,'observed_bid_mark',1100,0.5,'size_executable_quote',1200,2
        )
        """
    )
    conn.commit()
    written = stamp_learning_provenance(conn, limit=10)
    conn.commit()
    raw = conn.execute("SELECT learning_provenance_json, counterfactual_net_return, price_basis FROM paper_counterfactual_outcomes").fetchone()
    account = conn.execute("SELECT cash, principal FROM paper_account").fetchone()
    trades = conn.execute("SELECT COUNT(*), SUM(pnl) FROM paper_trades").fetchone()
    conn.close()
    versions = json.loads(raw[0])
    assert written == 1
    assert [item["role"] for item in versions] == ["original", "prior", "current"]
    assert versions[0]["net_return"] == 0.2
    assert versions[1]["price_basis"] == "size_executable_quote"
    assert versions[2]["price_basis"] == "cumulative_top5_mark"
    assert raw[1] == -0.01
    assert tuple(account) == (431.01, 957.98)
    assert trades[0] == 1
    assert trades[1] == -1.25
