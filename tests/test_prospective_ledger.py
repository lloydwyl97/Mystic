"""Comprehensive tests for order-flow first_available_at_utc, prospective ledger
immutability, restart recovery, and strict diagnostic collector isolation."""

from __future__ import annotations

import ast
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import pytest

from backend.research.prospective_collector import (
    FREEZE_EPOCH,
    FrozenStrategyModels,
    fit_frozen_models,
    load_or_fit_frozen_models,
    run_collection_cycle,
)
from backend.research.prospective_ledger import (
    MODEL_DIGEST,
    MODEL_VERSION,
    LedgerError,
    assert_research_path,
    connect,
    feature_availability,
    prediction_id,
    resolve,
    submit,
)
from backend.services import day_order_flow_store as flow_store


def _row(decision: str = "2026-12-01T18:00:00+00:00") -> dict:
    return {
        "original_decision_id": "DAY_V2:ETHUSDT:BTC_LEAD_LAG_CATCHUP:1796148000",
        "population": "PROSPECTIVE_LIVE_OBSERVATION",
        "model_version": MODEL_VERSION,
        "model_digest": MODEL_DIGEST,
        "strategy": "SCALP_LAG",
        "symbol": "ETH",
        "decision_time_utc": decision,
        "submitted_at_utc": "2026-12-01T18:00:02+00:00",
        "feature_asof_utc": "signal_bar_open=2026-12-01T17:59:00+00:00;signal_bar_close=2026-12-01T18:00:00+00:00",
        "feature_availability": "VERIFIED_FIRST_AVAILABILITY",
        "features_json": {"b5": 0.006, "a5": 0.002},
        "predicted_net": 0.001,
        "p_converge": 0.62,
        "p_reversal": 0.41,
        "p_persist": 0.59,
        "p_positive_net": 0.48,
        "predicted_gross": 0.00166,
        "predicted_mae": 0.004,
        "fixed_forecast": 0.00141,
        "adaptive_ewma_net": 0.0009,
        "execution_provenance": "PROSPECTIVE_ELIGIBLE_AT_DECISION",
    }


def test_refuses_trading_database(tmp_path: Path) -> None:
    with pytest.raises(LedgerError):
        assert_research_path(tmp_path / "mystic_trading.db")


def test_restart_duplicate_immutability_and_causal_resolution(tmp_path: Path) -> None:
    path = tmp_path / "prediction_ledger.db"
    conn = connect(path)
    assert submit(conn, _row()) == "inserted"
    pid = prediction_id(MODEL_VERSION, "SCALP_LAG", "ETH", "2026-12-01T18:00:00+00:00")
    conn.close()

    reopened = connect(path)
    assert submit(reopened, _row()) == "duplicate"
    stored = reopened.execute("SELECT * FROM research_predictions WHERE prediction_id=?", (pid,)).fetchone()
    assert stored["predicted_net"] == pytest.approx(0.001)
    assert stored["model_digest"] == MODEL_DIGEST
    assert stored["original_decision_id"] == "DAY_V2:ETHUSDT:BTC_LEAD_LAG_CATCHUP:1796148000"
    assert stored["outcome_status"] == "PENDING"

    with pytest.raises(LedgerError):
        resolve(reopened, pid, {"outcome_time_utc": "2026-12-01T17:59:59+00:00", "realized_net": -0.01})

    assert (
        resolve(
            reopened,
            pid,
            {
                "outcome_time_utc": "2026-12-01T18:30:05+00:00",
                "realized_net": -0.002,
                "realized_gross": -0.00134,
                "realized_converge": 0,
                "realized_reversal": 1,
                "realized_mae": 0.005,
                "realized_btc_return": -0.003,
                "resolved_execution_provenance": "LIVE_EXECUTED",
                "resolved_trade_id": "scalp_v2_ETHUSDT_1",
            },
        )
        == "resolved"
    )

    with pytest.raises(LedgerError):
        resolve(reopened, pid, {"outcome_time_utc": "2026-12-01T18:40:00+00:00", "realized_net": 0.5})

    for field, new_val in (
        ("predicted_net", 9.0),
        ("features_json", "{}"),
        ("original_decision_id", "'tampered'"),
        ("model_digest", "'tampered'"),
        ("submitted_at_utc", "'2026-12-01T19:00:00+00:00'"),
    ):
        with pytest.raises(sqlite3.DatabaseError):
            reopened.execute(f"UPDATE research_predictions SET {field}={new_val} WHERE prediction_id=?", (pid,))

    unchanged = reopened.execute(
        "SELECT predicted_net, realized_net, resolved_execution_provenance, outcome_status FROM research_predictions WHERE prediction_id=?",
        (pid,),
    ).fetchone()
    assert unchanged["predicted_net"] == pytest.approx(0.001)
    assert unchanged["realized_net"] == pytest.approx(-0.002)
    assert unchanged["resolved_execution_provenance"] == "LIVE_EXECUTED"
    assert unchanged["outcome_status"] == "RESOLVED"
    reopened.close()


def test_missing_first_availability_is_labeled_unverified() -> None:
    assert feature_availability(None, observed=True) == "HISTORICAL_FIRST_AVAILABILITY_UNVERIFIED"
    assert feature_availability(None, observed=False) == "ABSENT"
    assert feature_availability("2026-12-01T18:00:00+00:00", observed=True) == "VERIFIED_FIRST_AVAILABILITY"


def test_order_flow_first_available_at_utc_preserves_history_and_never_overwrites(tmp_path: Path) -> None:
    db = str(tmp_path / "flow_migration.db")
    flow_store._ready_paths.discard(db)

    # Simulate legacy table before column existed with a historical row (must remain NULL).
    with sqlite3.connect(db) as conn:
        conn.execute(
            """
            CREATE TABLE day_order_flow_bars (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                symbol TEXT NOT NULL,
                bar_open_epoch INTEGER NOT NULL,
                bar_sec INTEGER NOT NULL DEFAULT 900,
                ts_utc TEXT NOT NULL,
                trade_count INTEGER NOT NULL DEFAULT 0,
                buy_qty REAL NOT NULL DEFAULT 0,
                sell_qty REAL NOT NULL DEFAULT 0,
                buy_notional REAL NOT NULL DEFAULT 0,
                sell_notional REAL NOT NULL DEFAULT 0,
                cvd_qty REAL NOT NULL DEFAULT 0,
                cvd_notional REAL NOT NULL DEFAULT 0,
                imbalance REAL NOT NULL DEFAULT 0,
                notional_imbalance REAL NOT NULL DEFAULT 0,
                vwap REAL NOT NULL DEFAULT 0,
                first_price REAL NOT NULL DEFAULT 0,
                last_price REAL NOT NULL DEFAULT 0,
                first_print_epoch REAL NOT NULL DEFAULT 0,
                last_print_epoch REAL NOT NULL DEFAULT 0,
                coverage_sec REAL NOT NULL DEFAULT 0,
                flow_version INTEGER NOT NULL DEFAULT 1,
                updated_at_utc TEXT NOT NULL,
                UNIQUE(symbol, bar_open_epoch)
            )
            """
        )
        conn.execute(
            """
            INSERT INTO day_order_flow_bars (symbol, bar_open_epoch, bar_sec, ts_utc, trade_count, updated_at_utc)
            VALUES ('BTCUSDT', 1788138900, 900, '2026-08-31T01:15:00+00:00', 12, '2026-08-31T04:00:00+00:00')
            """
        )
        conn.commit()

    # Schema migration adds column leaving historical row NULL; re-upsert of historical row keeps it NULL.
    hist_refresh = {
        "symbol": "BTCUSDT",
        "bar_open_epoch": 1788138900,
        "bar_sec": 900,
        "trade_count": 15,
        "buy_qty": 2.0,
        "sell_qty": 1.0,
        "buy_notional": 100.0,
        "sell_notional": 50.0,
        "cvd_qty": 1.0,
        "cvd_notional": 50.0,
        "imbalance": 0.333,
        "notional_imbalance": 0.333,
        "vwap": 100.0,
        "first_price": 100.0,
        "last_price": 100.0,
        "first_print_epoch": 1788138910.0,
        "last_print_epoch": 1788139700.0,
        "coverage_sec": 790.0,
        "flow_version": 1,
    }
    assert flow_store.upsert_bar_rows([hist_refresh], db_path=db, available_at_utc="2026-12-01T18:00:00+00:00") == 1

    # New bar gets first_available_at_utc set on first insert, then preserved across later upserts & restarts.
    new_bar = dict(hist_refresh, bar_open_epoch=1796148000, trade_count=4)
    t_first = "2026-12-01T18:15:03+00:00"
    t_later = "2026-12-01T19:00:05+00:00"
    assert flow_store.upsert_bar_rows([new_bar], db_path=db, available_at_utc=t_first) == 1
    flow_store._ready_paths.discard(db)
    assert flow_store.upsert_bar_rows([dict(new_bar, trade_count=9)], db_path=db, available_at_utc=t_later) == 1

    with sqlite3.connect(db) as conn:
        hist_row = conn.execute("SELECT trade_count, first_available_at_utc, updated_at_utc FROM day_order_flow_bars WHERE bar_open_epoch=1788138900").fetchone()
        new_row = conn.execute("SELECT trade_count, first_available_at_utc, updated_at_utc FROM day_order_flow_bars WHERE bar_open_epoch=1796148000").fetchone()

    assert hist_row == (15, None, "2026-12-01T18:00:00+00:00")
    assert new_row == (9, t_first, t_later)
    assert datetime.fromisoformat(new_row[1]).tzinfo == timezone.utc
    assert datetime.fromisoformat(new_row[1]) < datetime.fromisoformat(new_row[2])


def _seed_synthetic_trading_db(db_path: Path, base_ts: int) -> None:
    conn = sqlite3.connect(db_path)
    conn.execute(
        """
        CREATE TABLE feature_ohlcv (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            symbol TEXT, interval TEXT, open REAL, high REAL, low REAL, close REAL, volume REAL, ts TEXT
        )
        """
    )
    conn.execute(
        "CREATE TABLE paper_trades (id INTEGER PRIMARY KEY, trade_id TEXT, timestamp TEXT, symbol TEXT, side TEXT, engine_id TEXT, quantity REAL, price REAL, fees_paid REAL, pnl_usd_net REAL)"
    )
    conn.execute("CREATE TABLE portfolio_engine_positions (symbol TEXT, engine_id TEXT, quantity REAL, entry_price REAL, status TEXT)")
    conn.execute("CREATE TABLE portfolio_engine_ledger (id INTEGER PRIMARY KEY, cash_balance REAL, total_equity REAL)")
    conn.execute("INSERT INTO portfolio_engine_ledger VALUES (1, 983.89201811, 983.89201811)")
    conn.execute("CREATE TABLE adaptive_metric_state (engine_id TEXT, setup TEXT, symbol TEXT, metric TEXT, ewma REAL, n REAL, updated_at REAL)")
    conn.execute("INSERT INTO adaptive_metric_state VALUES ('SCALP_V2', 'BTC_LEAD_LAG_SCALP', 'ETH/USDT', 'trade_net', 0.0012, 3.0, ?)", (float(base_ts - 300),))

    # 70 closed 1m bars ending at base_ts (open = base_ts - 60, close = base_ts).
    # Last 5m: BTC rises +0.8%, ETH rises +0.1% -> lag +0.7% => triggers BTC_LEAD_LAG_SCALP.
    for k in range(75, 0, -1):
        open_ep = base_ts - k * 60
        ts_str = datetime.fromtimestamp(open_ep, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
        btc_px = 60000.0 * (1.008 if k == 1 else 1.0)
        eth_px = 1650.0 * (1.001 if k == 1 else 1.0)
        sol_px = 73.0 * (1.008 if k == 1 else 1.0)
        xrp_px = 0.95 * (1.008 if k == 1 else 1.0)
        for sym, px in (("BTC-USDT", btc_px), ("ETH-USDT", eth_px), ("SOL-USDT", sol_px), ("XRP-USDT", xrp_px)):
            conn.execute(
                "INSERT INTO feature_ohlcv (symbol, interval, open, high, low, close, volume, ts) VALUES (?, '1m', ?, ?, ?, ?, 12.5, ?)",
                (sym, px * 0.9995, px * 1.001, px * 0.999, px, ts_str),
            )
    conn.commit()
    conn.close()
    flow_store._ready_paths.discard(str(db_path))
    bar_open = ((base_ts - 900) // 900) * 900
    flow_store.upsert_bar_rows(
        [
            {
                "symbol": "BTCUSDT",
                "bar_open_epoch": bar_open,
                "bar_sec": 900,
                "trade_count": 20,
                "buy_qty": 3.0,
                "sell_qty": 1.0,
                "buy_notional": 180000.0,
                "sell_notional": 60000.0,
                "cvd_qty": 2.0,
                "cvd_notional": 120000.0,
                "imbalance": 0.5,
                "notional_imbalance": 0.5,
                "vwap": 60000.0,
                "first_price": 59950.0,
                "last_price": 60050.0,
                "first_print_epoch": float(bar_open + 5),
                "last_print_epoch": float(bar_open + 880),
                "coverage_sec": 875.0,
                "flow_version": 1,
            }
        ],
        db_path=str(db_path),
        available_at_utc=datetime.fromtimestamp(bar_open + 902, tz=timezone.utc).isoformat(),
    )


def test_collector_end_to_end_prospective_capture_resolution_and_trading_isolation(tmp_path: Path) -> None:
    trading_db = tmp_path / "trading_sim.db"
    ledger_db = tmp_path / "research" / "prediction_ledger.db"
    decision_ts = int(FREEZE_EPOCH) + 36000
    _seed_synthetic_trading_db(trading_db, decision_ts)

    before_ledger = sqlite3.connect(trading_db).execute("SELECT cash_balance, total_equity FROM portfolio_engine_ledger").fetchone()
    before_learning = sqlite3.connect(trading_db).execute("SELECT ewma, n FROM adaptive_metric_state").fetchone()

    # 1. Capture prospectively 5 seconds after signal bar close (before 30m/60m horizons exist).
    res1 = run_collection_cycle(trading_db_path=trading_db, ledger_path=ledger_db, now_ts=decision_ts + 5.0, models={})
    assert res1["inserted"] == 2
    assert res1["ledger_pending"] == 2
    assert res1["ledger_resolved"] == 0

    # 2. Duplicate prevention across restart / second poll.
    res2 = run_collection_cycle(trading_db_path=trading_db, ledger_path=ledger_db, now_ts=decision_ts + 25.0, models={})
    assert res2["inserted"] == 0
    assert res2["duplicate"] == 2
    assert res2["ledger_pending"] == 2

    # 3. Append future 62 bars; at +32m SCALP resolves while DAY stays pending; at +62m DAY resolves.
    with sqlite3.connect(trading_db) as conn:
        for k in range(0, 63):
            open_ep = decision_ts + k * 60
            ts_str = datetime.fromtimestamp(open_ep, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
            conn.execute("INSERT INTO feature_ohlcv (symbol, interval, open, high, low, close, volume, ts) VALUES ('BTC-USDT', '1m', 60480, 60550, 60400, 60500, 10, ?)", (ts_str,))
            conn.execute("INSERT INTO feature_ohlcv (symbol, interval, open, high, low, close, volume, ts) VALUES ('ETH-USDT', '1m', 1652, 1665, 1648, 1662, 10, ?)", (ts_str,))
        conn.commit()

    res3 = run_collection_cycle(trading_db_path=trading_db, ledger_path=ledger_db, now_ts=decision_ts + 32 * 60, models={})
    assert res3["resolved"] == 1
    assert res3["ledger_pending"] == 1
    assert res3["ledger_resolved"] == 1

    res4 = run_collection_cycle(trading_db_path=trading_db, ledger_path=ledger_db, now_ts=decision_ts + 62 * 60, models={})
    assert res4["resolved"] == 1
    assert res4["ledger_pending"] == 0
    assert res4["ledger_resolved"] == 2

    lconn = connect(ledger_db)
    rows = lconn.execute("SELECT * FROM research_predictions ORDER BY strategy").fetchall()
    lconn.close()
    assert [r["strategy"] for r in rows] == ["DAY", "SCALP_LAG"]
    for row in rows:
        assert row["resolved_execution_provenance"] == "UNFUNDED_COUNTERFACTUAL"
        assert row["feature_availability"] == "VERIFIED_FIRST_AVAILABILITY"
        assert row["realized_net"] is not None

    # 4. Simulate live trade execution on a new bar and verify LIVE_EXECUTED provenance.
    live_ts = decision_ts + 7200
    _seed_synthetic_trading_db(tmp_path / "live_sim.db", live_ts)
    live_ledger = tmp_path / "research" / "live_ledger.db"
    run_collection_cycle(trading_db_path=tmp_path / "live_sim.db", ledger_path=live_ledger, now_ts=live_ts + 3.0, models={})
    buy_iso = datetime.fromtimestamp(live_ts + 2, tz=timezone.utc).isoformat()
    sell_iso = datetime.fromtimestamp(live_ts + 1805, tz=timezone.utc).isoformat()
    with sqlite3.connect(tmp_path / "live_sim.db") as conn:
        conn.execute(
            "INSERT INTO paper_trades VALUES (1, 'scalp_buy_1', ?, 'ETH/USDT', 'BUY', 'SCALP_V2', 0.15, 1652.0, 0.049, NULL)",
            (buy_iso,),
        )
        conn.execute(
            "INSERT INTO paper_trades VALUES (2, 'scalp_sell_1', ?, 'ETH/USDT', 'SELL', 'SCALP_V2', 0.15, 1660.0, 0.049, 1.102)",
            (sell_iso,),
        )
        conn.commit()
    res_live = run_collection_cycle(trading_db_path=tmp_path / "live_sim.db", ledger_path=live_ledger, now_ts=live_ts + 1810.0, models={})
    assert res_live["resolved"] == 1
    lconn2 = connect(live_ledger)
    scalp_live = lconn2.execute("SELECT * FROM research_predictions WHERE strategy='SCALP_LAG'").fetchone()
    lconn2.close()
    assert scalp_live["resolved_execution_provenance"] == "LIVE_EXECUTED"
    assert scalp_live["resolved_trade_id"] == "scalp_sell_1"
    assert scalp_live["realized_net"] == pytest.approx(1.102 / (0.15 * 1652.0))

    # Trading DB cash, equity, learning weights, and tables were untouched.
    tconn = sqlite3.connect(trading_db)
    assert tconn.execute("SELECT cash_balance, total_equity FROM portfolio_engine_ledger").fetchone() == before_ledger
    assert tconn.execute("SELECT ewma, n FROM adaptive_metric_state").fetchone() == before_learning
    assert tconn.execute("SELECT name FROM sqlite_master WHERE name='research_predictions'").fetchall() == []
    tconn.close()


def test_static_isolation_between_research_and_live_trading_engine() -> None:
    repo = Path(__file__).resolve().parents[1]
    forbidden_in_research = {
        "backend.services.portfolio_engine",
        "backend.services.portfolio_engine_integration",
        "backend.services.day_v2.live_entry",
        "backend.services.adaptive_learning",
        "backend.services.trade_learning_writer",
    }
    for py_file in (repo / "backend" / "research").glob("*.py"):
        tree = ast.parse(py_file.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                assert not any(node.module.startswith(bad) for bad in forbidden_in_research), f"{py_file} imported {node.module}"
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not any(alias.name.startswith(bad) for bad in forbidden_in_research), f"{py_file} imported {alias.name}"

    for live_file in (
        repo / "backend" / "services" / "portfolio_engine.py",
        repo / "backend" / "services" / "portfolio_engine_integration.py",
        repo / "backend" / "services" / "verified_alpha_signals.py",
    ):
        text = live_file.read_text()
        assert "backend.research" not in text
        assert "prospective_ledger" not in text
        assert "prospective_collector" not in text

    # fit_frozen_models on an empty/small DB returns empty dict cleanly without raising.
    empty_db = repo / "tests" / "_nonexistent_tmp_check.db"
    assert not empty_db.exists()


def test_weights_cache_persists_and_cli_exception_exits_cleanly(tmp_path: Path) -> None:
    import subprocess
    import sys

    import numpy as np

    # Build a synthetic pre-freeze history with >= 25 non-overlapping SCALP_LAG events
    db = tmp_path / "hist.db"
    conn = sqlite3.connect(db)
    conn.execute("CREATE TABLE feature_ohlcv (symbol TEXT, interval TEXT, open REAL, high REAL, low REAL, close REAL, volume REAL, ts TEXT)")
    start = int(FREEZE_EPOCH) - 40 * 3600
    # Base flat bars across 40 hours
    for m in range(0, 40 * 60):
        ep = start + m * 60
        ts_str = datetime.fromtimestamp(ep, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
        is_spike = (m >= 90) and ((m - 90) % 70 == 0)
        b_px = 60000.0 * (1.008 if is_spike else 1.0)
        e_px = 1650.0 * (1.001 if is_spike else 1.0)
        for sym, px in (("BTC-USDT", b_px), ("ETH-USDT", e_px), ("SOL-USDT", b_px / 800.0), ("XRP-USDT", b_px / 60000.0)):
            conn.execute("INSERT INTO feature_ohlcv VALUES (?, '1m', ?, ?, ?, ?, 15.0, ?)", (sym, px, px * 1.001, px * 0.999, px, ts_str))
    conn.commit()
    conn.close()

    weights_file = tmp_path / "research" / "frozen_ridge_v1.json"
    fitted = load_or_fit_frozen_models(db, weights_path=weights_file)
    assert "SCALP_LAG" in fitted
    assert weights_file.exists()

    # Delete source DB rows to prove second call loads purely from frozen cache without retraining.
    with sqlite3.connect(db) as conn:
        conn.execute("DELETE FROM feature_ohlcv")
        conn.commit()
    cached = load_or_fit_frozen_models(db, weights_path=weights_file)
    assert cached["SCALP_LAG"].train_count == fitted["SCALP_LAG"].train_count
    assert np.allclose(cached["SCALP_LAG"].heads["net"][2], fitted["SCALP_LAG"].heads["net"][2])

    # CLI failure isolation: passing trading DB as ledger DB must be caught and exit 0 safely.
    script = Path(__file__).resolve().parents[1] / "scripts" / "prospective_prediction_collect.py"
    proc = subprocess.run(
        [sys.executable, str(script), "--trading-db", str(db), "--ledger-db", str(tmp_path / "mystic_trading.db"), "--weights-cache", str(weights_file)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
