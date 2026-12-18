"""Counterfactual entry prices stay causal and do not touch the paper account."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from backend.services.autonomous_research.counterfactual_learning import (
    _entry_ref_price,
    _hypothetical_outcome,
    ensure_counterfactual_tables,
    get_counterfactual_forecast_adjustment,
    rebuild_counterfactual_targets,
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
            bid_qty_top5 REAL, ask_qty_top5 REAL, book_age_sec REAL, book_source TEXT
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
            "INSERT INTO decision_book_tape (ts_utc, symbol, best_bid, best_ask, bid_qty_top5, ask_qty_top5, book_age_sec, book_source) VALUES (?,?,?,?,?,?,?,?)",
            (datetime.fromtimestamp(990, timezone.utc).isoformat(), "ETHUSDT", 99.0, 101.0, 5.0, 5.0, 0.2, "paper_executable_quote"),
        )
        db.execute(
            "INSERT INTO decision_book_tape (ts_utc, symbol, best_bid, best_ask, bid_qty_top5, ask_qty_top5, book_age_sec, book_source) VALUES (?,?,?,?,?,?,?,?)",
            (datetime.fromtimestamp(1060, timezone.utc).isoformat(), "ETHUSDT", 110.0, 111.0, 5.0, 5.0, 0.2, "paper_executable_quote"),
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
        row = db.execute("SELECT price_basis, outcome_source, original_net_return FROM paper_counterfactual_outcomes WHERE opportunity='old'").fetchone()
    assert row is not None
    assert row["price_basis"] == "size_executable_quote"
    assert row["outcome_source"] == "COUNTERFACTUAL_SIMULATED"
    marked = _hypothetical_outcome(str(market), symbol="ETHUSDT", decision_ts=1000, horizon_sec=60, before=2000)
    assert marked is not None
    assert marked[2] == "size_executable_quote"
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
            resolved_at, counterfactual_net_return, price_basis, outcome_source
        ) VALUES (?,?,?,?,?,?,?,?,?,?)
        """,
            (f"h{i}", "SCALP_V2", "BTCUSDT", 300 + i * 300, 100, 1800, 2000 + i, net, "size_executable_quote", "COUNTERFACTUAL_SIMULATED"),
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


def test_a_later_label_cannot_enter_an_earlier_decision(tmp_path: Path) -> None:
    paper = tmp_path / "paper.db"
    conn = sqlite3.connect(paper)
    ensure_counterfactual_tables(conn)
    for i in range(5):
        conn.execute(
            """
            INSERT INTO paper_hold_observations (
                hold_id, engine_id, symbol, bar_open_ts, ref_price, horizon_sec,
                resolved_at, label_at, counterfactual_net_return, price_basis, outcome_source,
                original_resolved_at
            ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)
            """,
            (f"h{i}", "SCALP_V2", "ETHUSDT", 300 + i * 300, 100, 1800, 1000, 5000, 0.05, "size_executable_quote", "COUNTERFACTUAL_SIMULATED", 1000),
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
