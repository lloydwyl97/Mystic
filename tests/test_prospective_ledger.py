"""Comprehensive causality, immutability, flow-finalization, outcome-separation,
frozen-artifact boundary, and reliability tests for prospective research."""

from __future__ import annotations

import ast
import json
import sqlite3
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest

from backend.research.prospective_collector import (
    FREEZE_EPOCH,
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
        "capture_latency_sec": 2.0,
        "capture_timing_class": "GENUINE_PRE_EXECUTION_FORECAST",
        "feature_asof_utc": "signal_bar_open=2026-12-01T17:59:00+00:00;signal_bar_close=2026-12-01T18:00:00+00:00",
        "feature_availability": "VERIFIED_FINALIZED_BEFORE_DECISION",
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
    assert stored["capture_timing_class"] == "GENUINE_PRE_EXECUTION_FORECAST"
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
                "resolved_exit_reason": "SCALP_V2_VERIFIED_HORIZON_EXIT",
                "resolved_fees_usd": 0.098,
                "resolved_dust_qty": 0.0004,
                "resolved_partial_fill": 0,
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
        ("capture_timing_class", "'GENUINE'"),
    ):
        with pytest.raises(sqlite3.DatabaseError):
            reopened.execute(f"UPDATE research_predictions SET {field}={new_val} WHERE prediction_id=?", (pid,))

    unchanged = reopened.execute(
        "SELECT predicted_net, realized_net, resolved_execution_provenance, resolved_exit_reason, outcome_status FROM research_predictions WHERE prediction_id=?",
        (pid,),
    ).fetchone()
    assert unchanged["predicted_net"] == pytest.approx(0.001)
    assert unchanged["realized_net"] == pytest.approx(-0.002)
    assert unchanged["resolved_execution_provenance"] == "LIVE_EXECUTED"
    assert unchanged["resolved_exit_reason"] == "SCALP_V2_VERIFIED_HORIZON_EXIT"
    assert unchanged["outcome_status"] == "RESOLVED"
    reopened.close()


def test_order_flow_partial_vs_finalized_and_revision_semantics(tmp_path: Path) -> None:
    db = str(tmp_path / "flow_semantics.db")
    flow_store._ready_paths.discard(db)

    # Legacy table before new columns existed with a historical row (must stay NULL on all new timestamps).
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

    base = {
        "symbol": "SOLUSDT",
        "bar_open_epoch": 1796148000,  # 2026-12-01T18:00:00Z -> closes 18:15:00Z
        "bar_sec": 900,
        "trade_count": 40,
        "buy_qty": 10.0,
        "sell_qty": 10.0,
        "buy_notional": 730.0,
        "sell_notional": 730.0,
        "cvd_qty": 0.0,
        "cvd_notional": 0.0,
        "imbalance": 0.0,
        "notional_imbalance": 0.0,
        "vwap": 73.0,
        "first_price": 73.0,
        "last_price": 73.0,
        "first_print_epoch": 1796148003.0,
        "last_print_epoch": 1796148700.0,
        "coverage_sec": 697.0,
        "flow_version": 1,
    }
    # 1. Partial insert at 18:12:02Z (before 18:15Z close): first_available set, first_finalized MUST be NULL.
    t_partial = "2026-12-01T18:12:02+00:00"
    assert flow_store.upsert_bar_rows([base], db_path=db, available_at_utc=t_partial) == 1
    # Also touch legacy row: both first_available and first_finalized must remain NULL.
    assert flow_store.upsert_bar_rows([dict(base, symbol="BTCUSDT", bar_open_epoch=1788138900, trade_count=15)], db_path=db, available_at_utc=t_partial) == 1

    with sqlite3.connect(db) as conn:
        r_part = conn.execute(
            "SELECT first_available_at_utc, first_finalized_at_utc, finalized_revision_count, last_aggregate_revised_at_utc FROM day_order_flow_bars WHERE symbol='SOLUSDT'"
        ).fetchone()
        r_hist = conn.execute("SELECT first_available_at_utc, first_finalized_at_utc FROM day_order_flow_bars WHERE symbol='BTCUSDT'").fetchone()
    assert r_part == (t_partial, None, 0, None)
    assert r_hist == (None, None)

    # 2. First post-close write at 18:15:03Z (109 prints): stamps first_finalized_at_utc; revision_count stays 0.
    t_fin = "2026-12-01T18:15:03+00:00"
    fin_bar = dict(base, trade_count=109, buy_qty=55.0, sell_qty=54.0, imbalance=1.0 / 109.0)
    assert flow_store.upsert_bar_rows([fin_bar], db_path=db, available_at_utc=t_fin) == 1

    # 3. Identical post-close lookback touch at 18:30:03Z: preserves first_finalized_at_utc AND keeps revision_count == 0.
    t_same = "2026-12-01T18:30:03+00:00"
    assert flow_store.upsert_bar_rows([fin_bar], db_path=db, available_at_utc=t_same) == 1

    with sqlite3.connect(db) as conn:
        r_same = conn.execute(
            "SELECT first_available_at_utc, first_finalized_at_utc, finalized_revision_count, last_aggregate_revised_at_utc, updated_at_utc FROM day_order_flow_bars WHERE symbol='SOLUSDT'"
        ).fetchone()
    assert r_same == (t_partial, t_fin, 0, None, t_same)

    # 4. Late aggregate revision at 18:45:03Z (110 prints): increments revision_count to 1 and stamps last_aggregate_revised_at_utc.
    t_rev = "2026-12-01T18:45:03+00:00"
    assert flow_store.upsert_bar_rows([dict(fin_bar, trade_count=110)], db_path=db, available_at_utc=t_rev) == 1
    with sqlite3.connect(db) as conn:
        r_rev = conn.execute(
            "SELECT first_available_at_utc, first_finalized_at_utc, finalized_revision_count, last_aggregate_revised_at_utc, updated_at_utc FROM day_order_flow_bars WHERE symbol='SOLUSDT'"
        ).fetchone()
    assert r_rev == (t_partial, t_fin, 1, t_rev, t_rev)


def _seed_synthetic_trading_db(
    db_path: Path,
    base_ts: int,
    *,
    flow_finalized_offset_sec: int = 2,
) -> None:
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
        """
        CREATE TABLE paper_trades (
            id INTEGER PRIMARY KEY,
            trade_id TEXT,
            timestamp TEXT,
            symbol TEXT,
            side TEXT,
            engine_id TEXT,
            quantity REAL,
            price REAL,
            fees_paid REAL,
            pnl_usd_net REAL,
            exit_reason TEXT,
            diagnostics_json TEXT
        )
        """
    )
    conn.execute("CREATE TABLE portfolio_engine_positions (symbol TEXT, engine_id TEXT, quantity REAL, entry_price REAL, status TEXT)")
    conn.execute("CREATE TABLE portfolio_engine_ledger (id INTEGER PRIMARY KEY, cash_balance REAL, total_equity REAL)")
    conn.execute("INSERT INTO portfolio_engine_ledger VALUES (1, 983.89201811, 983.89201811)")
    conn.execute("CREATE TABLE adaptive_metric_state (engine_id TEXT, setup TEXT, symbol TEXT, metric TEXT, ewma REAL, n REAL, updated_at REAL)")
    conn.execute("INSERT INTO adaptive_metric_state VALUES ('SCALP_V2', 'BTC_LEAD_LAG_SCALP', 'ETH/USDT', 'trade_net', 0.0012, 3.0, ?)", (float(base_ts - 300),))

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
    bar_close = bar_open + 900
    # First insert as partial before bar_close, then finalize at bar_close + flow_finalized_offset_sec.
    flow_row = {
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
    flow_store.upsert_bar_rows([flow_row], db_path=str(db_path), available_at_utc=datetime.fromtimestamp(bar_open + 600, tz=timezone.utc).isoformat())
    flow_store.upsert_bar_rows([flow_row], db_path=str(db_path), available_at_utc=datetime.fromtimestamp(bar_close + flow_finalized_offset_sec, tz=timezone.utc).isoformat())


def test_collector_prevents_future_flow_leakage_and_separates_delayed_capture_and_outcomes(tmp_path: Path) -> None:
    # Align decision_ts exactly to a 15m boundary (e.g. 18:15:00Z) where flow finalized at 18:15:04Z (> decision_ts).
    decision_ts = ((int(FREEZE_EPOCH) + 36000) // 900) * 900
    trading_db = tmp_path / "causal_sim.db"
    ledger_db = tmp_path / "research" / "causal_ledger.db"
    _seed_synthetic_trading_db(trading_db, decision_ts, flow_finalized_offset_sec=4)

    # Also append a future 1m bar at decision_ts (open=decision_ts, close=decision_ts+60) where followers rally strongly
    # without lagging BTC, plus a live BUY at decision_ts+1s.
    buy_iso = datetime.fromtimestamp(decision_ts + 1, tz=timezone.utc).isoformat()
    with sqlite3.connect(trading_db) as conn:
        for sym, px in (("BTC-USDT", 60500.0), ("ETH-USDT", 1700.0), ("SOL-USDT", 74.5), ("XRP-USDT", 0.98)):
            conn.execute(
                "INSERT INTO feature_ohlcv (symbol, interval, open, high, low, close, volume, ts) VALUES (?, '1m', ?, ?, ?, ?, 50.0, ?)",
                (sym, px, px * 1.01, px * 0.99, px, datetime.fromtimestamp(decision_ts, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S")),
            )
        conn.execute(
            "INSERT INTO paper_trades VALUES (1, 'scalp_buy_partial', ?, 'ETH/USDT', 'BUY', 'SCALP_V2', 0.0504, 1652.0, 0.016, NULL, NULL, '{\"_mystic_partial_fill\": true}')",
            (buy_iso,),
        )
        conn.commit()

    # Collector polls 65 seconds AFTER decision_ts (missed 1 minute + after live order filled at +1s).
    res = run_collection_cycle(trading_db_path=trading_db, ledger_path=ledger_db, health_path=tmp_path / "research" / "health.json", now_ts=decision_ts + 65.0, models={})
    assert res["inserted"] == 2

    lconn = connect(ledger_db)
    scalp_row = lconn.execute("SELECT * FROM research_predictions WHERE strategy='SCALP_LAG'").fetchone()
    day_row = lconn.execute("SELECT * FROM research_predictions WHERE strategy='DAY'").fetchone()
    lconn.close()

    # 1. Because collector ran at +65s and SCALP order executed at +1s, SCALP MUST be labeled DELAYED_DECISION_RECONSTRUCTION_POST_EXECUTION,
    #    whereas DAY (no order placed) is GENUINE_PRE_EXECUTION_FORECAST.
    assert scalp_row["capture_timing_class"] == "DELAYED_DECISION_RECONSTRUCTION_POST_EXECUTION"
    assert scalp_row["capture_latency_sec"] == pytest.approx(65.0)
    assert scalp_row["order_filled_at_utc"] == buy_iso
    assert day_row["capture_timing_class"] == "GENUINE_PRE_EXECUTION_FORECAST"

    # 2. Because the 15m flow bar was partial at 18:10Z and only finalized at 18:15:04Z (> decision 18:15:00Z),
    #    prediction could NOT read finalized aggregates (causal_flow_values is None).
    fpayload = json.loads(scalp_row["features_json"])
    assert scalp_row["feature_availability"] == "PARTIAL_ONLY_AT_DECISION_FINALIZED_LATER"
    assert fpayload["order_flow_context"]["causal_at_decision"] is False
    assert fpayload["order_flow_context"]["causal_flow_values"] is None
    # And OHLCV features came strictly from decision_ts - 60 (close 1650*1.001), NOT the +1m bar (1700.0).
    assert fpayload["close_price"] == pytest.approx(1650.0 * 1.001)

    # 3. Early catastrophic live stop at +6m (with partial fill & dust remainder), while hypothetical 30m horizon rallies +5%!
    #    Ensure actual executed net outcome (-3.04%) is NEVER replaced with hypothetical horizon return.
    early_sell_iso = datetime.fromtimestamp(decision_ts + 360, tz=timezone.utc).isoformat()
    with sqlite3.connect(trading_db) as conn:
        conn.execute(
            "INSERT INTO paper_trades VALUES (2, 'scalp_sell_stop', ?, 'ETH/USDT', 'SELL', 'SCALP_V2', 0.0500, 1602.44, 0.016, -2.51, 'SCALP_V2_CATASTROPHIC_STOP', NULL)",
            (early_sell_iso,),
        )
        for k in range(1, 65):
            ep = decision_ts + k * 60
            ts_str = datetime.fromtimestamp(ep, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
            conn.execute("INSERT INTO feature_ohlcv (symbol, interval, open, high, low, close, volume, ts) VALUES ('BTC-USDT', '1m', 61000, 62000, 60900, 61800, 10, ?)", (ts_str,))
            conn.execute("INSERT INTO feature_ohlcv (symbol, interval, open, high, low, close, volume, ts) VALUES ('ETH-USDT', '1m', 1720, 1750, 1595, 1740, 10, ?)", (ts_str,))
        conn.commit()

    res_after = run_collection_cycle(trading_db_path=trading_db, ledger_path=ledger_db, health_path=tmp_path / "research" / "health.json", now_ts=decision_ts + 64 * 60, models={})
    assert res_after["resolved"] == 2

    lconn = connect(ledger_db)
    scalp_done = lconn.execute("SELECT * FROM research_predictions WHERE strategy='SCALP_LAG'").fetchone()
    day_done = lconn.execute("SELECT * FROM research_predictions WHERE strategy='DAY'").fetchone()
    lconn.close()

    assert scalp_done["resolved_execution_provenance"] == "LIVE_EXECUTED"
    assert scalp_done["resolved_exit_reason"] == "SCALP_V2_CATASTROPHIC_STOP"
    assert scalp_done["resolved_partial_fill"] == 1
    assert scalp_done["resolved_dust_qty"] == pytest.approx(0.0004)
    assert scalp_done["resolved_fees_usd"] == pytest.approx(0.032)
    assert scalp_done["realized_net"] == pytest.approx(-2.51 / (0.0500 * 1652.0))
    assert scalp_done["realized_net"] < -0.025  # actual stop loss, NOT +5% horizon rally

    assert day_done["resolved_execution_provenance"] == "UNFUNDED_COUNTERFACTUAL"
    assert day_done["resolved_exit_reason"] == "COUNTERFACTUAL_STOP"


def test_frozen_model_boundary_and_tamper_detection_and_nonzero_failure_exit(tmp_path: Path) -> None:
    db = tmp_path / "hist.db"
    conn = sqlite3.connect(db)
    conn.execute("CREATE TABLE feature_ohlcv (symbol TEXT, interval TEXT, open REAL, high REAL, low REAL, close REAL, volume REAL, ts TEXT)")
    start = int(FREEZE_EPOCH) - 45 * 3600
    for m in range(0, 45 * 60):
        ep = start + m * 60
        if ep > int(FREEZE_EPOCH):
            break
        ts_str = datetime.fromtimestamp(ep, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
        is_spike = (m >= 90) and ((m - 90) % 70 == 0)
        b_px = 60000.0 * (1.008 if is_spike else 1.0)
        e_px = 1650.0 * (1.001 if is_spike else 1.0)
        for sym, px in (("BTC-USDT", b_px), ("ETH-USDT", e_px), ("SOL-USDT", b_px / 800.0), ("XRP-USDT", b_px / 60000.0)):
            conn.execute("INSERT INTO feature_ohlcv VALUES (?, '1m', ?, ?, ?, ?, 15.0, ?)", (sym, px, px * 1.001, px * 0.999, px, ts_str))
    conn.commit()
    conn.close()

    m_before = fit_frozen_models(db)
    assert "SCALP_LAG" in m_before

    # Inject 200 extreme post-freeze signals AFTER FREEZE_EPOCH; fit_frozen_models MUST produce bit-identical weights.
    with sqlite3.connect(db) as conn:
        for m in range(1, 300):
            ep = int(FREEZE_EPOCH) + m * 60
            ts_str = datetime.fromtimestamp(ep, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
            b_px = 99000.0 if m % 5 == 0 else 50000.0
            e_px = 900.0 if m % 5 == 0 else 3000.0
            for sym, px in (("BTC-USDT", b_px), ("ETH-USDT", e_px), ("SOL-USDT", 70.0), ("XRP-USDT", 0.9)):
                conn.execute("INSERT INTO feature_ohlcv VALUES (?, '1m', ?, ?, ?, ?, 99.0, ?)", (sym, px, px * 1.1, px * 0.5, px, ts_str))
        conn.commit()

    m_after = fit_frozen_models(db)
    assert m_after["SCALP_LAG"].train_count == m_before["SCALP_LAG"].train_count
    assert np.array_equal(m_after["SCALP_LAG"].heads["net"][2], m_before["SCALP_LAG"].heads["net"][2])

    weights_file = tmp_path / "research" / "frozen_ridge_v1.json"
    load_or_fit_frozen_models(db, weights_path=weights_file)
    assert weights_file.exists()

    # Corrupting cached weights MUST raise RuntimeError rather than silently refitting on restart.
    tampered = json.loads(weights_file.read_text())
    tampered["strategies"]["SCALP_LAG"]["train_count"] = 999
    weights_file.write_text(json.dumps(tampered))
    with pytest.raises(RuntimeError):
        load_or_fit_frozen_models(db, weights_path=weights_file)

    # CLI failure visibility: non-zero exit code (2) AND durable heartbeat/health error record.
    script = Path(__file__).resolve().parents[1] / "scripts" / "prospective_prediction_collect.py"
    ledger_err = tmp_path / "research" / "err_ledger.db"
    health_err = tmp_path / "research" / "err_health.json"
    proc = subprocess.run(
        [
            sys.executable,
            str(script),
            "--trading-db",
            str(db),
            "--ledger-db",
            str(ledger_err),
            "--weights-cache",
            str(weights_file),
            "--health-file",
            str(health_err),
            "--lock-file",
            str(tmp_path / "test.flock"),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 2
    health_data = json.loads(health_err.read_text())
    assert health_data["status"] == "ERROR"
    assert health_data["consecutive_failures"] == 1
    lconn = connect(ledger_err)
    hb = lconn.execute("SELECT last_status, consecutive_failures, total_failures FROM collector_heartbeat WHERE id=1").fetchone()
    lconn.close()
    assert tuple(hb) == ("ERROR", 1, 1)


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
