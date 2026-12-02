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
        assert "hyperliquid_collector" not in text


def test_time_to_mfe_min_separates_peak_clock_from_hold_duration_and_preserves_horizons(tmp_path: Path) -> None:
    from types import SimpleNamespace

    from backend.services import adaptive_learning as al
    from backend.services.buy_entry_settlement import merge_terminal_learn
    from backend.services.day_high_water import max_post_entry_1m_high_with_ts
    from backend.services.day_inventory_recovery import apply_legacy_tags_from_thesis, thesis_json_for_position

    db_old = str(tmp_path / "mfe_old.db")
    db_new = str(tmp_path / "mfe_new.db")
    t0 = 1_796_100_000.0
    for idx in range(6):
        common = {
            "engine": al.DAY_ENGINE,
            "symbol": "SOLUSDT",
            "setup": "BTC_LEAD_LAG_CATCHUP",
            "regime": "verified_lead_lag",
            "strategy_version": al.current_strategy_version(al.DAY_ENGINE),
            "net_pct": 0.005,
            "mfe_pct": 0.012,
            "mae_pct": 0.002,
            "hold_min": 60.0,
            "continuation": 0.8,
            "version_current": True,
            "is_dust": False,
            "entered_at": t0 + idx * 3600.0,
            "now": t0 + (idx + 1) * 3600.0,
            "exit_reason": "DAY_V2_VERIFIED_HORIZON_EXIT",
            "close_key": f"mfe_clock_{idx}",
        }
        assert al.learn_from_close(db_old, **common, time_to_mfe_min=None) is True
        assert al.learn_from_close(db_new, **common, time_to_mfe_min=12.0) is True

    v_old = al.day_decision(db_old, "SOLUSDT", "BTC_LEAD_LAG_CATCHUP", "verified_lead_lag", now=t0 + 7 * 3600.0)
    v_new = al.day_decision(db_new, "SOLUSDT", "BTC_LEAD_LAG_CATCHUP", "verified_lead_lag", now=t0 + 7 * 3600.0)
    # 1. Legacy holding-duration channel, _label_horizon_for, and runner_activation_mult are BIT-FOR-BIT IDENTICAL!
    assert v_new["time_to_mfe_min"] == pytest.approx(v_old["time_to_mfe_min"])
    assert v_new["runner_activation_mult"] == pytest.approx(v_old["runner_activation_mult"])
    assert al._label_horizon_for(db_new, al.DAY_ENGINE, "SOLUSDT", "BTC_LEAD_LAG_CATCHUP", "verified_lead_lag") == al._label_horizon_for(
        db_old, al.DAY_ENGINE, "SOLUSDT", "BTC_LEAD_LAG_CATCHUP", "verified_lead_lag"
    )
    # 2. Genuine MFE peak clock (`trade_mfe_peak_min`) is strictly separated from holding duration (`trade_hold_min`)!
    assert v_new["expected_hold_min"] == pytest.approx(60.0)
    assert v_new["mfe_peak_min"] < 40.0
    assert v_new["mfe_peak_min"] < v_new["expected_hold_min"]
    # When time_to_mfe_min is None (legacy/missing timestamp), trade_mfe_peak_min stays purely at prior (90.0), uncontaminated!
    assert v_old["mfe_peak_min"] == pytest.approx(90.0)

    # 3. Partial fills + equal highs: earliest timestamp among tied highs wins; capped at hold_min.
    merged_tie = merge_terminal_learn(
        [
            {
                "learn": {"engine": "DAY_V2", "entered_at": t0, "exit_reason": "DAY_V2_VERIFIED_HORIZON_EXIT", "close_key": "t1"},
                "facts": {
                    "net_profit_usd": 0.6,
                    "entry_price": 100.0,
                    "quantity": 0.5,
                    "highest_price": 101.5,
                    "highest_price_at": t0 + 12 * 60.0,
                    "lowest_price": 99.8,
                    "entry_timestamp": t0,
                    "exit_timestamp": t0 + 30 * 60.0,
                },
            },
            {
                "learn": {"engine": "DAY_V2", "entered_at": t0, "exit_reason": "DAY_V2_VERIFIED_HORIZON_EXIT", "close_key": "t1"},
                "facts": {
                    "net_profit_usd": 0.6,
                    "entry_price": 100.0,
                    "quantity": 0.5,
                    "highest_price": 101.5,
                    "highest_price_at": t0 + 45 * 60.0,
                    "lowest_price": 99.7,
                    "entry_timestamp": t0,
                    "exit_timestamp": t0 + 60 * 60.0,
                },
            },
        ]
    )
    assert merged_tie["hold_min"] == pytest.approx(60.0)
    assert merged_tie["time_to_mfe_min"] == pytest.approx(12.0)

    # 4. Never-positive MFE (high <= entry): time_to_mfe_min == 0.0
    merged_zero = merge_terminal_learn(
        [
            {
                "learn": {"engine": "SCALP_V2", "entered_at": t0, "exit_reason": "SCALP_V2_VERIFIED_HORIZON_EXIT", "close_key": "t2"},
                "facts": {
                    "net_profit_usd": -0.5,
                    "entry_price": 100.0,
                    "quantity": 1.0,
                    "highest_price": 100.0,
                    "highest_price_at": 0.0,
                    "lowest_price": 99.2,
                    "entry_timestamp": t0,
                    "exit_timestamp": t0 + 30 * 60.0,
                },
            }
        ]
    )
    assert merged_zero["time_to_mfe_min"] == pytest.approx(0.0)

    # 5. Missing timestamp on positive MFE: None (never fabricated as hold_min)
    merged_missing = merge_terminal_learn(
        [
            {
                "learn": {"engine": "DAY_V2", "entered_at": t0, "exit_reason": "DAY_V2_VERIFIED_HORIZON_EXIT", "close_key": "t3"},
                "facts": {
                    "net_profit_usd": 0.8,
                    "entry_price": 100.0,
                    "quantity": 1.0,
                    "highest_price": 102.0,
                    "highest_price_at": 0.0,
                    "lowest_price": 99.9,
                    "entry_timestamp": t0,
                    "exit_timestamp": t0 + 60 * 60.0,
                },
            }
        ]
    )
    assert merged_missing["time_to_mfe_min"] is None

    # 6. Restart recovery: thesis_json round-trip + 1m historical candle peak timestamp
    pos = SimpleNamespace(symbol="SOL/USDT", highest_price=103.2, highest_price_at=t0 + 19 * 60.0)
    t_json = thesis_json_for_position(pos)
    assert t_json["highest_price_at"] == pytest.approx(t0 + 19 * 60.0)
    pos_restored = SimpleNamespace(symbol="SOL/USDT", highest_price_at=float(t_json.get("highest_price_at") or 0.0))
    apply_legacy_tags_from_thesis(pos_restored, t_json)
    assert pos_restored.highest_price_at == pytest.approx(t0 + 19 * 60.0)
    best_h, best_ts = max_post_entry_1m_high_with_ts(
        t0,
        [
            {"open_time": t0 + 60.0, "high": 101.0},
            {"open_time": t0 + 420.0, "high": 104.5},
            {"open_time": t0 + 900.0, "high": 104.5},
        ],
    )
    assert best_h == pytest.approx(104.5)
    assert best_ts == pytest.approx(t0 + 420.0)  # earliest of equal highs


def test_hyperliquid_collector_causality_wallet_stripping_dedup_and_prospective_join(tmp_path: Path) -> None:
    from backend.research.hyperliquid_collector import (
        backfill_funding_history,
        causal_derivatives_asof,
        collect_live_snapshot,
        connect_derivatives_db,
    )

    decision_ts = ((int(FREEZE_EPOCH) + 72000) // 900) * 900
    trading_db = tmp_path / "hl_trading.db"
    deriv_db = tmp_path / "research" / "derivatives_intel.db"
    ledger_db = tmp_path / "research" / "hl_ledger.db"
    hl_health = tmp_path / "research" / "hl_health.json"
    _seed_synthetic_trading_db(trading_db, decision_ts, flow_finalized_offset_sec=-10)

    oi_mult = {"v": 1.0}
    extra_trade: list[dict[str, object]] = []

    def _mock_post(payload: dict) -> object:
        ptype = payload.get("type")
        if ptype == "metaAndAssetCtxs":
            m = oi_mult["v"]
            return [
                {"universe": [{"name": "BTC"}, {"name": "ETH"}, {"name": "SOL"}, {"name": "XRP"}]},
                [
                    {
                        "funding": "0.000012",
                        "premium": "0.0002",
                        "openInterest": str(35000 * m),
                        "oraclePx": "60450",
                        "markPx": "60480",
                        "midPx": "60479",
                        "prevDayPx": "60000",
                        "dayNtlVlm": "4000000000",
                    },
                    {
                        "funding": "0.000008",
                        "premium": "-0.0001",
                        "openInterest": str(600000 * m),
                        "oraclePx": "1651",
                        "markPx": "1652",
                        "midPx": "1651.9",
                        "prevDayPx": "1645",
                        "dayNtlVlm": "900000000",
                    },
                    {
                        "funding": "0.000005",
                        "premium": "0.0",
                        "openInterest": str(3900000 * m),
                        "oraclePx": "73.5",
                        "markPx": "73.55",
                        "midPx": "73.54",
                        "prevDayPx": "73.0",
                        "dayNtlVlm": "120000000",
                    },
                    {
                        "funding": "0.000004",
                        "premium": "0.0001",
                        "openInterest": str(62000000 * m),
                        "oraclePx": "0.955",
                        "markPx": "0.956",
                        "midPx": "0.9555",
                        "prevDayPx": "0.95",
                        "dayNtlVlm": "25000000",
                    },
                ],
            ]
        if ptype == "l2Book":
            return {
                "coin": payload["coin"],
                "time": int((decision_ts - 21) * 1000),
                "levels": [
                    [{"px": "1651.8", "sz": "12.0", "n": 4}],
                    [{"px": "1652.0", "sz": "4.0", "n": 2}],
                ],
            }
        if ptype == "recentTrades":
            base_trades: list[dict[str, object]] = [
                {"coin": payload["coin"], "tid": 1001, "side": "B", "px": "1652.0", "sz": "3.0", "time": int((decision_ts - 30) * 1000), "users": ["0xdeadbeef1", "0xdeadbeef2"]},
                {"coin": payload["coin"], "tid": 1002, "side": "A", "px": "1651.8", "sz": "1.0", "time": int((decision_ts - 25) * 1000), "users": ["0xdeadbeef3", "0xdeadbeef4"]},
            ]
            return base_trades + [dict(t, coin=payload["coin"]) for t in extra_trade]
        if ptype == "fundingHistory":
            return [
                {"coin": payload["coin"], "time": int((decision_ts - 1800) * 1000), "fundingRate": "0.000011", "premium": "0.00015"},
            ]
        raise AssertionError(f"unexpected payload {payload}")

    with pytest.raises(LedgerError):
        connect_derivatives_db(tmp_path / "mystic_trading.db")

    bf = backfill_funding_history(
        derivatives_db_path=deriv_db,
        start_utc=datetime.fromtimestamp(decision_ts - 3600, tz=timezone.utc).isoformat(),
        end_utc=datetime.fromtimestamp(decision_ts, tz=timezone.utc).isoformat(),
        post_fn=_mock_post,
    )
    assert bf == {"BTC": 1, "ETH": 1, "SOL": 1, "XRP": 1}

    # Poll 1 at decision_ts - 320s (5m earlier) -> 2 new trades
    collect_live_snapshot(
        derivatives_db_path=deriv_db,
        trading_db_path=trading_db,
        health_path=hl_health,
        now_ts=decision_ts - 320.0,
        post_fn=_mock_post,
        sync_recent_funding=False,
    )
    # Poll 2 at decision_ts - 20s with +5% OI and 1 new trade (tid 1003) + 2 overlapping trades (tid 1001, 1002):
    # overlapping trades MUST NOT be counted in new_trade_count!
    oi_mult["v"] = 1.05
    extra_trade.append({"tid": 1003, "side": "A", "px": "1651.5", "sz": "2.0", "time": int((decision_ts - 21) * 1000), "users": ["0xdeadbeef5", "0xdeadbeef6"]})
    snap_res = collect_live_snapshot(
        derivatives_db_path=deriv_db,
        trading_db_path=trading_db,
        health_path=hl_health,
        now_ts=decision_ts - 20.0,
        post_fn=_mock_post,
        sync_recent_funding=False,
    )
    assert snap_res["coins_written"] == 4
    assert b"0xdeadbeef" not in deriv_db.read_bytes()

    pre_view = causal_derivatives_asof(decision_ts - 400.0, derivatives_db_path=deriv_db, coin="ETH")
    assert pre_view["available"] is False
    assert pre_view["availability"] == "SETTLED_FUNDING_ONLY"
    assert pre_view["settled_funding_provenance"] == "HISTORICAL_BACKFILL"

    at_dec = causal_derivatives_asof(decision_ts, derivatives_db_path=deriv_db, coin="ETH")
    assert at_dec["available"] is True
    assert at_dec["availability"] == "VERIFIED_SNAPSHOT_BEFORE_DECISION"
    assert at_dec["spot_quote_unit"] == "USDT"
    assert at_dec["perp_quote_unit"] == "USDC_USD"
    assert at_dec["oi_delta_5m_pct"] == pytest.approx(0.05)
    assert at_dec["new_trade_count"] == 1
    assert at_dec["new_aggr_imbalance"] == pytest.approx(-1.0)
    assert at_dec["source_latency_sec"] == pytest.approx(1.0)
    assert at_dec["book_imbalance_top5"] == pytest.approx((12.0 - 4.0) / 16.0)

    # Run prospective collector + counterfactual horizon resolution and verify derivatives_context + capital efficiency metrics.
    run_collection_cycle(
        trading_db_path=trading_db,
        ledger_path=ledger_db,
        health_path=tmp_path / "research" / "p_health.json",
        derivatives_db_path=deriv_db,
        now_ts=decision_ts + 2.0,
        models={},
    )
    with sqlite3.connect(trading_db) as conn:
        for k in range(0, 65):
            ep = decision_ts + k * 60
            ts_str = datetime.fromtimestamp(ep, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
            hi = 1675.0 if k == 7 else 1660.0
            lo = 1645.0 if k == 3 else 1653.0
            cl = 1662.0 if k >= 2 else 1652.0
            conn.execute("INSERT INTO feature_ohlcv (symbol, interval, open, high, low, close, volume, ts) VALUES ('BTC-USDT', '1m', 60500, 60600, 60450, 60550, 10, ?)", (ts_str,))
            conn.execute("INSERT INTO feature_ohlcv (symbol, interval, open, high, low, close, volume, ts) VALUES ('ETH-USDT', '1m', 1652, ?, ?, ?, 10, ?)", (hi, lo, cl, ts_str))
        conn.commit()

    run_collection_cycle(
        trading_db_path=trading_db,
        ledger_path=ledger_db,
        health_path=tmp_path / "research" / "p_health.json",
        derivatives_db_path=deriv_db,
        now_ts=decision_ts + 64 * 60,
        models={},
    )
    lconn = connect(ledger_db)
    srow = lconn.execute("SELECT * FROM research_predictions WHERE strategy='SCALP_LAG'").fetchone()
    lconn.close()
    feats = json.loads(srow["features_json"])
    assert feats["derivatives_context"]["follower"]["available"] is True
    assert feats["predicted_hold_min"] == pytest.approx(30.0)
    assert feats["pos_return_per_dollar_min"] == pytest.approx(srow["predicted_net"] / 30.0)
    assert feats["account_return_per_eq_min"] == pytest.approx(0.25 * srow["predicted_net"] / 30.0)
    assert feats["turnover_score"] == pytest.approx(srow["predicted_net"] / 30.0)
    assert srow["realized_hold_min"] == pytest.approx(30.0)
    assert srow["realized_mfe_min"] == pytest.approx(7.0)
    assert srow["realized_mae_min"] == pytest.approx(3.0)
    assert srow["realized_first_pos_min"] == pytest.approx(2.0)
    assert srow["realized_return_per_dollar_min"] == pytest.approx(srow["realized_net"] / 30.0)
    assert srow["realized_account_ret_per_eq_min"] == pytest.approx(0.25 * srow["realized_net"] / 30.0)
    assert srow["realized_profit_per_cap_min"] == pytest.approx(0.25 * srow["realized_net"] / 30.0)


def test_live_executed_sell_match_disambiguates_distinct_sell_trade_ids(tmp_path: Path) -> None:
    """Verify _match_live_execution matches the exact SELL for a BUY via entry_timestamp when SELL has mystic_sell_* trade_id."""
    decision_ts = ((int(FREEZE_EPOCH) + 108000) // 900) * 900
    trading_db = tmp_path / "live_match_trading.db"
    ledger_db = tmp_path / "research" / "live_match_ledger.db"
    _seed_synthetic_trading_db(trading_db, decision_ts, flow_finalized_offset_sec=-10)

    buy_iso = datetime.fromtimestamp(decision_ts + 4.0, tz=timezone.utc).isoformat()
    earlier_other_sell_iso = datetime.fromtimestamp(decision_ts + 120.0, tz=timezone.utc).isoformat()
    actual_sell_iso = datetime.fromtimestamp(decision_ts + 1804.0, tz=timezone.utc).isoformat()

    with sqlite3.connect(trading_db) as conn:
        conn.execute("ALTER TABLE paper_trades ADD COLUMN entry_timestamp TEXT")
        conn.execute("CREATE TABLE IF NOT EXISTS portfolio_engine_ledger (id INTEGER PRIMARY KEY, total_equity REAL)")
        conn.execute("INSERT OR REPLACE INTO portfolio_engine_ledger (id, total_equity) VALUES (1, 1000.0)")
        # Actual BUY at decision_ts + 4s
        conn.execute(
            "INSERT INTO paper_trades (trade_id, engine_id, symbol, side, quantity, price, fees_paid, timestamp, entry_timestamp) VALUES (?,?,?,?,?,?,?,?,?)",
            ("scalp_v2_ETHUSDT_100", "SCALP_V2", "ETH/USDT", "BUY", 0.15, 1652.0, 0.05, buy_iso, buy_iso),
        )
        # Unrelated SELL for an older lot closing at decision_ts + 120s (has a DIFFERENT entry_timestamp!)
        conn.execute(
            "INSERT INTO paper_trades (trade_id, engine_id, symbol, side, quantity, price, fees_paid, pnl_usd_net, exit_reason, timestamp, entry_timestamp) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            ("mystic_sell_ETH/USDT_099", "SCALP_V2", "ETH/USDT", "SELL", 0.10, 1640.0, 0.03, -1.25, "OTHER_LOT_SELL", earlier_other_sell_iso, "2026-11-01T00:00:00+00:00"),
        )
        # Matching SELL closing at decision_ts + 1804s (linked by entry_timestamp == buy_iso)
        conn.execute(
            "INSERT INTO paper_trades (trade_id, engine_id, symbol, side, quantity, price, fees_paid, pnl_usd_net, exit_reason, timestamp, entry_timestamp) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            ("mystic_sell_ETH/USDT_100", "SCALP_V2", "ETH/USDT", "SELL", 0.15, 1662.0, 0.05, 1.40, "SCALP_V2_VERIFIED_HORIZON_EXIT", actual_sell_iso, buy_iso),
        )
        for k in range(0, 35):
            ep = decision_ts + k * 60
            ts_str = datetime.fromtimestamp(ep, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
            conn.execute("INSERT INTO feature_ohlcv (symbol, interval, open, high, low, close, volume, ts) VALUES ('BTC-USDT', '1m', 60500, 60600, 60450, 60550, 10, ?)", (ts_str,))
            conn.execute("INSERT INTO feature_ohlcv (symbol, interval, open, high, low, close, volume, ts) VALUES ('ETH-USDT', '1m', 1652, 1665, 1650, 1662, 10, ?)", (ts_str,))
        conn.commit()

    run_collection_cycle(
        trading_db_path=trading_db,
        ledger_path=ledger_db,
        health_path=tmp_path / "research" / "lm_health.json",
        derivatives_db_path=tmp_path / "research" / "absent_deriv.db",
        now_ts=decision_ts + 10.0,
        models={},
    )
    run_collection_cycle(
        trading_db_path=trading_db,
        ledger_path=ledger_db,
        health_path=tmp_path / "research" / "lm_health.json",
        derivatives_db_path=tmp_path / "research" / "absent_deriv.db",
        now_ts=decision_ts + 1850.0,
        models={},
    )
    lconn = connect(ledger_db)
    srow = lconn.execute("SELECT * FROM research_predictions WHERE strategy='SCALP_LAG'").fetchone()
    lconn.close()
    assert srow["resolved_execution_provenance"] == "LIVE_EXECUTED"
    assert srow["resolved_trade_id"] == "mystic_sell_ETH/USDT_100"
    assert srow["resolved_exit_reason"] == "SCALP_V2_VERIFIED_HORIZON_EXIT"
    assert srow["realized_hold_min"] == pytest.approx(30.0)
    assert srow["realized_usd_per_pos_min"] == pytest.approx(1.40 / 30.0)
    assert srow["realized_account_ret_per_eq_min"] == pytest.approx(1.40 / (1000.0 * 30.0))


def test_hyperliquid_composite_tid_non_monotonic_shared_ts_out_of_order_restart_concurrency(tmp_path: Path) -> None:
    """Verify official Hyperliquid composite `(block_time, coin, tid)` deduplication across all edge cases."""
    from concurrent.futures import ThreadPoolExecutor

    from backend.research.hyperliquid_collector import (
        causal_derivatives_asof,
        collect_live_snapshot,
        connect_derivatives_db,
    )

    deriv_db = tmp_path / "research" / "hl_composite.db"
    hl_health = tmp_path / "research" / "hl_composite_health.json"
    deriv_db.parent.mkdir(parents=True, exist_ok=True)
    base_ms = 1_796_175_550_000

    # Seed pre-upgrade `3e88178` schema rows to verify preservation + explicit legacy invalidation tagging.
    raw_conn = sqlite3.connect(str(deriv_db))
    raw_conn.execute(
        """
        CREATE TABLE hyperliquid_snapshots (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            coin TEXT NOT NULL,
            bucket_epoch INTEGER NOT NULL,
            observed_at_utc TEXT NOT NULL,
            first_available_at_utc TEXT NOT NULL,
            funding_rate REAL,
            premium REAL,
            open_interest REAL,
            open_interest_usd REAL,
            oracle_px REAL,
            mark_px REAL,
            mid_px REAL,
            prev_day_px REAL,
            day_ntl_vlm REAL,
            binance_us_spot_px REAL,
            spot_perp_basis_bps REAL,
            mark_oracle_basis_bps REAL,
            spread_bps REAL,
            book_imbalance_top5 REAL,
            book_imbalance_top20 REAL,
            recent_trade_count INTEGER,
            recent_aggr_imbalance REAL,
            new_trade_count INTEGER,
            new_aggr_imbalance REAL,
            max_trade_tid INTEGER,
            UNIQUE(coin, bucket_epoch)
        )
        """
    )
    raw_conn.execute(
        """
        INSERT INTO hyperliquid_snapshots
        (coin, bucket_epoch, observed_at_utc, first_available_at_utc, new_trade_count, new_aggr_imbalance)
        VALUES ('BTC', 1796170000, '2026-12-01T23:56:00+00:00', '2026-12-01T23:56:00+00:00', NULL, NULL)
        """
    )
    raw_conn.execute(
        """
        INSERT INTO hyperliquid_snapshots
        (coin, bucket_epoch, observed_at_utc, first_available_at_utc, new_trade_count, new_aggr_imbalance)
        VALUES ('BTC', 1796173780, '2026-12-02T01:03:00+00:00', '2026-12-02T01:03:00+00:00', 0, NULL)
        """
    )
    raw_conn.commit()
    raw_conn.close()

    migrated = connect_derivatives_db(deriv_db)
    rows = migrated.execute("SELECT id, trade_dedup_method, trade_flow_coverage FROM hyperliquid_snapshots ORDER BY id ASC").fetchall()
    migrated.close()
    assert len(rows) == 2
    assert rows[0]["trade_dedup_method"] == "PRE_CURSOR_NONE"
    assert rows[1]["trade_dedup_method"] == "LEGACY_MONOTONIC_TID_INVALID"

    # Legacy broken snapshot must NOT expose invalid new_trade_count=0 as valid deduplicated flow.
    legacy_asof = causal_derivatives_asof(1796173800.0, derivatives_db_path=deriv_db, coin="BTC")
    assert legacy_asof["historical_dedup_invalid"] is True
    assert legacy_asof["new_trade_count"] is None

    current_trades: dict[str, list[dict[str, object]]] = {c: [] for c in ("BTC", "ETH", "SOL", "XRP")}

    def _mock_post(payload: dict) -> object:
        ptype = payload.get("type")
        if ptype == "metaAndAssetCtxs":
            return [
                {"universe": [{"name": "BTC"}, {"name": "ETH"}, {"name": "SOL"}, {"name": "XRP"}]},
                [
                    {"funding": "0.00001", "premium": "0.0001", "openInterest": "1000", "oraclePx": "90000", "markPx": "90010", "midPx": "90009", "prevDayPx": "89000", "dayNtlVlm": "1000000"},
                    {"funding": "0.00001", "premium": "0.0001", "openInterest": "2000", "oraclePx": "3000", "markPx": "3001", "midPx": "3000.5", "prevDayPx": "2950", "dayNtlVlm": "500000"},
                    {"funding": "0.00001", "premium": "0.0001", "openInterest": "3000", "oraclePx": "180", "markPx": "180.1", "midPx": "180.05", "prevDayPx": "175", "dayNtlVlm": "200000"},
                    {"funding": "0.00001", "premium": "0.0001", "openInterest": "4000", "oraclePx": "2.1", "markPx": "2.101", "midPx": "2.1005", "prevDayPx": "2.0", "dayNtlVlm": "100000"},
                ],
            ]
        if ptype == "l2Book":
            return {"coin": payload["coin"], "time": base_ms, "levels": [[{"px": "100.0", "sz": "5.0"}], [{"px": "100.1", "sz": "5.0"}]]}
        if ptype == "recentTrades":
            return list(current_trades[str(payload["coin"])])
        return []

    # Poll 1 (cold start -> INITIAL_RECENT_SAMPLE): high 50-bit tid + intra-response exact duplicate + 3 fills sharing exact timestamp.
    high_tid = 1_119_297_160_432_541  # 99.4% of 2^50 - 1
    current_trades["BTC"] = [
        {"coin": "BTC", "tid": high_tid, "side": "B", "px": "90000", "sz": "0.1", "time": base_ms, "users": ["0xa", "0xb"]},
        {"coin": "BTC", "tid": high_tid, "side": "B", "px": "90000", "sz": "0.1", "time": base_ms, "users": ["0xa", "0xb"]},  # exact duplicate in batch
        {"coin": "BTC", "tid": 777, "side": "B", "px": "90000", "sz": "0.1", "time": base_ms},  # same timestamp, smaller tid, identical px/sz/side!
        {"coin": "BTC", "tid": 888, "side": "A", "px": "90000", "sz": "0.2", "time": base_ms},  # 3rd fill sharing exact timestamp!
    ]
    r1 = collect_live_snapshot(derivatives_db_path=deriv_db, health_path=hl_health, now_ts=base_ms / 1000.0 + 1.0, post_fn=_mock_post, sync_recent_funding=False)
    assert r1["new_trades_by_coin"]["BTC"] == 3
    assert r1["trade_flow_coverage_by_coin"]["BTC"] == "INITIAL_RECENT_SAMPLE"

    # Poll 2 (overlapping response + smaller tid + out-of-order timestamp -> COMPLETE_INTERVAL_OVERLAP):
    # - `(base_ms, high_tid)` and `(base_ms, 777)` were already seen -> prev_seen_trade_count == 2
    # - `(base_ms + 500, tid=42)` has numerically tiny tid=42 << high_tid -> MUST be accepted!
    # - `(base_ms - 250, tid=55)` arrived out-of-order (`time < base_ms`) -> MUST be accepted once!
    current_trades["BTC"] = [
        {"coin": "BTC", "tid": high_tid, "side": "B", "px": "90000", "sz": "0.1", "time": base_ms},
        {"coin": "BTC", "tid": 777, "side": "B", "px": "90000", "sz": "0.1", "time": base_ms},
        {"coin": "BTC", "tid": 42, "side": "B", "px": "90010", "sz": "0.5", "time": base_ms + 500},
        {"coin": "BTC", "tid": 55, "side": "A", "px": "89990", "sz": "0.25", "time": base_ms - 250},
    ]
    r2 = collect_live_snapshot(derivatives_db_path=deriv_db, health_path=hl_health, now_ts=base_ms / 1000.0 + 65.0, post_fn=_mock_post, sync_recent_funding=False)
    assert r2["new_trades_by_coin"]["BTC"] == 2
    assert r2["trade_flow_coverage_by_coin"]["BTC"] == "COMPLETE_INTERVAL_OVERLAP"

    # Poll 3 (restart recovery): fresh connection on identical payload -> 0 new trades, 4 prev_seen!
    r3 = collect_live_snapshot(derivatives_db_path=deriv_db, health_path=hl_health, now_ts=base_ms / 1000.0 + 130.0, post_fn=_mock_post, sync_recent_funding=False)
    assert r3["new_trades_by_coin"]["BTC"] == 0
    assert r3["trade_flow_coverage_by_coin"]["BTC"] == "COMPLETE_INTERVAL_OVERLAP"

    # Poll 4 (5 minutes later, 10 new trades with zero overlap -> TRUNCATED_RECENT_SAMPLE_GAP):
    current_trades["BTC"] = [{"coin": "BTC", "tid": 10 + i, "side": "B" if i % 2 == 0 else "A", "px": "90100", "sz": "0.1", "time": base_ms + 300_000 + i * 100} for i in range(10)]
    r4 = collect_live_snapshot(derivatives_db_path=deriv_db, health_path=hl_health, now_ts=base_ms / 1000.0 + 310.0, post_fn=_mock_post, sync_recent_funding=False)
    assert r4["new_trades_by_coin"]["BTC"] == 10
    assert r4["trade_flow_coverage_by_coin"]["BTC"] == "TRUNCATED_RECENT_SAMPLE_GAP"

    # Poll 5 (concurrent collection across 4 threads on 2 new + 8 overlapping trades in same minute):
    # total new_trades across all 4 concurrent calls MUST equal exactly 2!
    current_trades["BTC"] = [
        *current_trades["BTC"][2:],
        {"coin": "BTC", "tid": 1, "side": "B", "px": "90150", "sz": "0.4", "time": base_ms + 305_000},
        {"coin": "BTC", "tid": 2, "side": "B", "px": "90160", "sz": "0.6", "time": base_ms + 305_000},
    ]
    with ThreadPoolExecutor(max_workers=4) as pool:
        futs = [
            pool.submit(
                collect_live_snapshot,
                derivatives_db_path=deriv_db,
                health_path=hl_health,
                now_ts=base_ms / 1000.0 + 370.0 + idx * 0.1,
                post_fn=_mock_post,
                sync_recent_funding=False,
            )
            for idx in range(4)
        ]
        conc_results = [f.result() for f in futs]
    assert sum(res["new_trades_by_coin"]["BTC"] for res in conc_results) == 2

    check_conn = connect_derivatives_db(deriv_db)
    snap_conc = check_conn.execute("SELECT new_trade_count, new_aggr_imbalance, trade_dedup_method FROM hyperliquid_snapshots WHERE coin='BTC' ORDER BY bucket_epoch DESC LIMIT 1").fetchone()
    check_conn.close()
    assert snap_conc["new_trade_count"] == 2
    assert snap_conc["new_aggr_imbalance"] == pytest.approx(1.0)
    assert snap_conc["trade_dedup_method"] == "COMPOSITE_TIME_COIN_TID_V2"


def test_funding_delay_guard_and_paper_mode_isolation_and_candle_boundary_mfe(tmp_path: Path) -> None:
    """Verify conservative funding delay guard, `mode='paper'` exclusion, actual vs assumed capital allocation, and MFE boundary safety."""
    from backend.research.hyperliquid_collector import (
        backfill_funding_history,
        causal_derivatives_asof,
    )

    decision_ts = ((int(FREEZE_EPOCH) + 144000) // 900) * 900
    trading_db = tmp_path / "cap_eff_trading.db"
    deriv_db = tmp_path / "research" / "cap_eff_deriv.db"
    ledger_db = tmp_path / "research" / "cap_eff_ledger.db"
    _seed_synthetic_trading_db(trading_db, decision_ts, flow_finalized_offset_sec=-10)

    # Funding settled 120s before decision_ts (HISTORICAL_BACKFILL): visible at 60s delay, excluded at 300s delay!
    def _fund_post(payload: dict) -> object:
        if payload.get("type") == "fundingHistory":
            return [
                {"coin": payload["coin"], "time": int((decision_ts - 3720) * 1000), "fundingRate": "0.000010", "premium": "0.0001"},
                {"coin": payload["coin"], "time": int((decision_ts - 120) * 1000), "fundingRate": "0.000055", "premium": "0.0009"},
            ]
        return []

    backfill_funding_history(
        derivatives_db_path=deriv_db,
        start_utc=datetime.fromtimestamp(decision_ts - 7200, tz=timezone.utc).isoformat(),
        end_utc=datetime.fromtimestamp(decision_ts, tz=timezone.utc).isoformat(),
        post_fn=_fund_post,
    )
    f_60 = causal_derivatives_asof(decision_ts, derivatives_db_path=deriv_db, coin="ETH", funding_availability_delay_sec=60.0)
    f_300 = causal_derivatives_asof(decision_ts, derivatives_db_path=deriv_db, coin="ETH", funding_availability_delay_sec=300.0)
    f_live_only = causal_derivatives_asof(decision_ts, derivatives_db_path=deriv_db, coin="ETH", allow_backfill_funding=False)
    assert f_60["settled_funding_rate"] == pytest.approx(0.000055)
    assert f_60["settled_funding_availability"] == "HISTORICAL_BACKFILL_DELAY_GUARDED"
    assert f_300["settled_funding_rate"] == pytest.approx(0.000010)
    assert "settled_funding_rate" not in f_live_only

    # Seed `paper_trades` with:
    # 1) A `mode='paper'` ETH BUY+SELL right at decision_ts (MUST BE IGNORED!)
    # 2) An open `mode='live'` SCALP_V2 SOL position costing $300 out of $983.89 equity -> leaves $191.945 in SCALP 50% sleeve!
    # 3) A `mode='live'` ETH SCALP_V2 BUY at decision_ts + 15s (mid-minute!) and SELL at decision_ts + 315s (mid-minute!),
    #    with huge pre-entry wick on entry candle (high=1900) and huge post-exit wick on exit candle (high=1950),
    #    and interior 1m candle high=1670 -> MFE MUST equal (1670-1652)/1652 (NOT 1900/1950!), and `realized_mfe_min` MUST be None (not fabricated!).
    buy_ep = decision_ts + 15.0
    sell_ep = decision_ts + 315.0
    buy_iso = datetime.fromtimestamp(buy_ep, tz=timezone.utc).isoformat()
    sell_iso = datetime.fromtimestamp(sell_ep, tz=timezone.utc).isoformat()

    with sqlite3.connect(trading_db) as conn:
        conn.execute("ALTER TABLE paper_trades ADD COLUMN mode TEXT")
        conn.execute("ALTER TABLE paper_trades ADD COLUMN entry_timestamp TEXT")
        conn.execute("CREATE TABLE IF NOT EXISTS portfolio_engine_ledger (id INTEGER PRIMARY KEY, total_equity REAL, cash_balance REAL)")
        conn.execute("INSERT OR REPLACE INTO portfolio_engine_ledger (id, total_equity, cash_balance) VALUES (1, 983.89, 683.89)")
        # Decoy `mode='paper'` trade at decision_ts + 2s -> MUST NOT match live execution!
        decoy_buy_iso = datetime.fromtimestamp(decision_ts + 2.0, tz=timezone.utc).isoformat()
        decoy_sell_iso = datetime.fromtimestamp(decision_ts + 62.0, tz=timezone.utc).isoformat()
        sol_open_iso = datetime.fromtimestamp(decision_ts - 600.0, tz=timezone.utc).isoformat()
        conn.execute(
            "INSERT INTO paper_trades (trade_id, engine_id, symbol, side, quantity, price, fees_paid, timestamp, entry_timestamp, mode) VALUES (?,?,?,?,?,?,?,?,?,?)",
            ("paper_decoy_1", "SCALP_V2", "ETH/USDT", "BUY", 1.0, 1652.0, 0.0, decoy_buy_iso, decoy_buy_iso, "paper"),
        )
        conn.execute(
            "INSERT INTO paper_trades (trade_id, engine_id, symbol, side, quantity, price, fees_paid, pnl_usd_net, exit_reason, timestamp, entry_timestamp, mode) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            ("paper_decoy_1_sell", "SCALP_V2", "ETH/USDT", "SELL", 1.0, 1500.0, 0.0, -152.0, "PAPER_STOP", decoy_sell_iso, decoy_buy_iso, "paper"),
        )
        # Open live SOL SCALP_V2 position before decision_ts ($300 notional)
        conn.execute(
            "INSERT INTO paper_trades (trade_id, engine_id, symbol, side, quantity, price, fees_paid, timestamp, entry_timestamp, mode) VALUES (?,?,?,?,?,?,?,?,?,?)",
            ("live_sol_open", "SCALP_V2", "SOL/USDT", "BUY", 2.0, 150.0, 0.10, sol_open_iso, sol_open_iso, "live"),
        )
        # Actual live ETH SCALP_V2 BUY at +15s ($191.945 notional = 0.11618947 ETH @ 1652) and SELL at +315s (@ 1662)
        conn.execute(
            "INSERT INTO paper_trades (trade_id, engine_id, symbol, side, quantity, price, fees_paid, timestamp, entry_timestamp, mode) VALUES (?,?,?,?,?,?,?,?,?,?)",
            ("live_eth_200", "SCALP_V2", "ETH/USDT", "BUY", 0.11618947, 1652.0, 0.03, buy_iso, buy_iso, "live"),
        )
        conn.execute(
            "INSERT INTO paper_trades (trade_id, engine_id, symbol, side, quantity, price, fees_paid, pnl_usd_net, exit_reason, timestamp, entry_timestamp, mode) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            ("live_eth_200_sell", "SCALP_V2", "ETH/USDT", "SELL", 0.11618947, 1662.0, 0.03, 1.10, "SCALP_V2_VERIFIED_TP", sell_iso, buy_iso, "live"),
        )
        for k in range(0, 10):
            ep = decision_ts + k * 60
            ts_str = datetime.fromtimestamp(ep, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
            # k=0 is entry candle [decision_ts, decision_ts+60) containing buy at +15s -> pre-entry high 1900 MUST be excluded!
            # k=5 is exit candle [decision_ts+300, decision_ts+360) containing sell at +315s -> post-exit high 1950 MUST be excluded!
            # k=2 is strictly interior [decision_ts+120, decision_ts+180) -> high 1670 is valid interior MFE!
            if k == 0:
                hi = 1900.0
            elif k == 5:
                hi = 1950.0
            elif k == 2:
                hi = 1670.0
            else:
                hi = 1658.0
            conn.execute("INSERT INTO feature_ohlcv (symbol, interval, open, high, low, close, volume, ts) VALUES ('BTC-USDT', '1m', 60500, 60600, 60450, 60550, 10, ?)", (ts_str,))
            conn.execute("INSERT INTO feature_ohlcv (symbol, interval, open, high, low, close, volume, ts) VALUES ('ETH-USDT', '1m', 1652, ?, 1650, 1656, 10, ?)", (hi, ts_str))
        conn.commit()

    run_collection_cycle(
        trading_db_path=trading_db,
        ledger_path=ledger_db,
        health_path=tmp_path / "research" / "ce_health.json",
        derivatives_db_path=deriv_db,
        now_ts=decision_ts + 5.0,
        models={},
    )
    run_collection_cycle(
        trading_db_path=trading_db,
        ledger_path=ledger_db,
        health_path=tmp_path / "research" / "ce_health.json",
        derivatives_db_path=deriv_db,
        now_ts=decision_ts + 400.0,
        models={},
    )

    lconn = connect(ledger_db)
    srow = lconn.execute("SELECT * FROM research_predictions WHERE strategy='SCALP_LAG'").fetchone()
    lconn.close()
    feats = json.loads(srow["features_json"])
    # Assumed 0.25 vs actual sleeve remaining ($491.945 - $300.00 = $191.945 -> 19.5088% of $983.89 equity)
    assert feats["assumed_slot_alloc_frac"] == pytest.approx(0.25)
    assert feats["actual_decision_notional_usd"] == pytest.approx(191.945, abs=1e-3)
    assert feats["actual_decision_alloc_frac"] == pytest.approx(191.945 / 983.89, abs=1e-5)
    assert feats["actual_pred_account_return_per_eq_min"] == pytest.approx(feats["actual_decision_alloc_frac"] * srow["predicted_net"] / 30.0)
    # Paper decoy ignored; actual live trade matched; entry/exit candle wicks excluded; coarse 1m OHLCV does not fabricate exact MFE minute!
    assert srow["resolved_trade_id"] == "live_eth_200_sell"
    assert srow["realized_mfe"] == pytest.approx((1670.0 - 1652.0) / 1652.0)
    assert srow["realized_mfe_min"] is None
    assert srow["realized_mfe_timing_source"] == "APPROXIMATE_1M_CANDLE_INTERIOR"
    assert srow["realized_alloc_frac"] == pytest.approx((0.11618947 * 1652.0) / 983.89, rel=1e-4)


def test_repeated_isolated_day_and_scalp_lifecycle_signal_entry_hold_exit_learning_and_ledger(tmp_path: Path) -> None:
    """Run repeated isolated qualifying DAY_V2 & SCALP_V2 signal -> entry -> hold -> exit -> learning -> ledger cycles."""
    from backend.services.adaptive_learning import estimate, learn_from_close
    from backend.services.strategy_version import DAY_STRATEGY_VERSION, SCALP_STRATEGY_VERSION

    base_decision = ((int(FREEZE_EPOCH) + 180000) // 900) * 900
    ledger_db = tmp_path / "research" / "repeated_cycles_ledger.db"
    deriv_db = tmp_path / "research" / "repeated_cycles_deriv.db"

    for cycle_idx in range(3):
        decision_ts = base_decision + cycle_idx * 7200
        trading_db = tmp_path / f"cycle_{cycle_idx}_trading.db"
        _seed_synthetic_trading_db(trading_db, decision_ts, flow_finalized_offset_sec=-10)

        # Also add a qualifying SCALP_CAP setup on SOL (-3.4% 60m drop with rebound) alongside DAY + SCALP_LAG on ETH!
        with sqlite3.connect(trading_db) as conn:
            conn.execute("ALTER TABLE paper_trades ADD COLUMN mode TEXT")
            conn.execute("ALTER TABLE paper_trades ADD COLUMN entry_timestamp TEXT")
            conn.execute("CREATE TABLE IF NOT EXISTS portfolio_engine_ledger (id INTEGER PRIMARY KEY, total_equity REAL, cash_balance REAL)")
            conn.execute("INSERT OR REPLACE INTO portfolio_engine_ledger (id, total_equity, cash_balance) VALUES (1, 1000.0, 1000.0)")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS trade_learning_outcomes (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    indicators_while_holding_json TEXT,
                    extra_json TEXT
                )
                """
            )
            for k in range(-95, 0):
                ep = decision_ts + k * 60
                ts_str = datetime.fromtimestamp(ep, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
                if k <= -61:
                    sol_px = 100.0
                elif k < -5:
                    sol_px = 100.0 - 3.6 * ((k + 61) / 56.0)
                else:
                    sol_px = 96.4 + 0.08 * (k + 5)
                conn.execute(
                    "INSERT INTO feature_ohlcv (symbol, interval, open, high, low, close, volume, ts) VALUES ('SOL-USDT', '1m', ?, ?, ?, ?, 500, ?)",
                    (sol_px - 0.05, sol_px + 0.1, sol_px - 0.15, sol_px, ts_str),
                )
            conn.commit()

        # Step 1: Capture prospective predictions right at decision_ts + 2s (before fills -> GENUINE_PRE_EXECUTION_FORECAST)
        c1 = run_collection_cycle(
            trading_db_path=trading_db,
            ledger_path=ledger_db,
            health_path=tmp_path / "research" / f"rc_{cycle_idx}_health.json",
            derivatives_db_path=deriv_db,
            now_ts=decision_ts + 2.0,
            models={},
        )
        assert c1["signals_seen"] >= 2
        assert c1["inserted"] >= 2

        # Step 2: Execute isolated DAY_V2 (ETH) & SCALP_V2 (ETH) entry -> hold -> exit -> adaptive learning -> exact MFE outcome
        day_buy_ep = decision_ts + 5.0
        day_sell_ep = decision_ts + 3605.0
        scalp_buy_ep = decision_ts + 4.0
        scalp_sell_ep = decision_ts + 1804.0
        day_tid = f"day_eth_c{cycle_idx}"
        scalp_tid = f"scalp_eth_c{cycle_idx}"

        day_buy_iso = datetime.fromtimestamp(day_buy_ep, tz=timezone.utc).isoformat()
        day_sell_iso = datetime.fromtimestamp(day_sell_ep, tz=timezone.utc).isoformat()
        scalp_buy_iso = datetime.fromtimestamp(scalp_buy_ep, tz=timezone.utc).isoformat()
        scalp_sell_iso = datetime.fromtimestamp(scalp_sell_ep, tz=timezone.utc).isoformat()
        with sqlite3.connect(trading_db) as conn:
            conn.execute(
                "INSERT INTO paper_trades (trade_id, engine_id, symbol, side, quantity, price, fees_paid, timestamp, entry_timestamp, mode) VALUES (?,?,?,?,?,?,?,?,?,?)",
                (day_tid, "DAY_V2", "ETH/USDT", "BUY", 0.15, 1652.0, 0.06, day_buy_iso, day_buy_iso, "live"),
            )
            conn.execute(
                "INSERT INTO paper_trades (trade_id, engine_id, symbol, side, quantity, price, fees_paid, pnl_usd_net, exit_reason, timestamp, entry_timestamp, mode) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                (f"{day_tid}_sell", "DAY_V2", "ETH/USDT", "SELL", 0.15, 1668.52, 0.06, 2.358, "DAY_V2_VERIFIED_HORIZON_EXIT", day_sell_iso, day_buy_iso, "live"),
            )
            conn.execute(
                "INSERT INTO trade_learning_outcomes (indicators_while_holding_json, extra_json) VALUES (?, ?)",
                (
                    json.dumps({"mfe_pct": 0.0125, "mae_pct": 0.0018}),
                    json.dumps({"trade_id": f"{day_tid}_sell", "mfe_timing_source": "EXACT_TRADE_TAPE", "mfe_peak_min": 21.75}),
                ),
            )
            conn.execute(
                "INSERT INTO paper_trades (trade_id, engine_id, symbol, side, quantity, price, fees_paid, timestamp, entry_timestamp, mode) VALUES (?,?,?,?,?,?,?,?,?,?)",
                (scalp_tid, "SCALP_V2", "ETH/USDT", "BUY", 0.15, 1652.0, 0.06, scalp_buy_iso, scalp_buy_iso, "live"),
            )
            conn.execute(
                "INSERT INTO paper_trades (trade_id, engine_id, symbol, side, quantity, price, fees_paid, pnl_usd_net, exit_reason, timestamp, entry_timestamp, mode) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                (f"{scalp_tid}_sell", "SCALP_V2", "ETH/USDT", "SELL", 0.15, 1660.26, 0.06, 1.119, "SCALP_V2_VERIFIED_HORIZON_EXIT", scalp_sell_iso, scalp_buy_iso, "live"),
            )
            conn.execute(
                "INSERT INTO trade_learning_outcomes (indicators_while_holding_json, extra_json) VALUES (?, ?)",
                (
                    json.dumps({"mfe_pct": 0.0068, "mae_pct": 0.0012}),
                    json.dumps({"trade_id": f"{scalp_tid}_sell", "mfe_timing_source": "EXACT_TRADE_TAPE", "mfe_peak_min": 11.25}),
                ),
            )
            for k in range(0, 65):
                ep = decision_ts + k * 60
                ts_str = datetime.fromtimestamp(ep, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
                conn.execute("INSERT INTO feature_ohlcv (symbol, interval, open, high, low, close, volume, ts) VALUES ('BTC-USDT', '1m', 60500, 60600, 60450, 60550, 10, ?)", (ts_str,))
                conn.execute("INSERT INTO feature_ohlcv (symbol, interval, open, high, low, close, volume, ts) VALUES ('ETH-USDT', '1m', 1652, 1669, 1650, 1665, 10, ?)", (ts_str,))
                conn.execute("INSERT INTO feature_ohlcv (symbol, interval, open, high, low, close, volume, ts) VALUES ('SOL-USDT', '1m', 96.8, 97.6, 96.6, 97.4, 50, ?)", (ts_str,))
            conn.commit()

        assert learn_from_close(
            str(trading_db),
            engine="DAY_V2",
            symbol="ETH/USDT",
            setup="DAY_BTC_LEAD_ALT_LAG",
            regime="trend",
            strategy_version=DAY_STRATEGY_VERSION,
            net_pct=0.0095,
            mfe_pct=0.0125,
            mae_pct=0.0018,
            hold_min=60.0,
            time_to_mfe_min=21.75,
            continuation=0.85,
            version_current=True,
            is_dust=False,
            entered_at=day_buy_ep,
            now=day_sell_ep,
            exit_reason="DAY_V2_VERIFIED_HORIZON_EXIT",
            close_key=day_tid,
        )
        assert learn_from_close(
            str(trading_db),
            engine="SCALP_V2",
            symbol="ETH/USDT",
            setup="SCALP_BTC_LEAD_ALT_LAG",
            regime="trend",
            strategy_version=SCALP_STRATEGY_VERSION,
            net_pct=0.0045,
            mfe_pct=0.0068,
            mae_pct=0.0012,
            hold_min=30.0,
            time_to_mfe_min=11.25,
            continuation=None,
            version_current=True,
            is_dust=False,
            entered_at=scalp_buy_ep,
            now=scalp_sell_ep,
            exit_reason="SCALP_V2_VERIFIED_HORIZON_EXIT",
            close_key=scalp_tid,
        )

        # Verify learning horizons/metrics remain strictly separated!
        d_legacy = estimate(str(trading_db), "DAY_V2", "ETH/USDT", "DAY_BTC_LEAD_ALT_LAG", "trend", "trade_time_to_mfe_min", now=day_sell_ep)
        d_peak = estimate(str(trading_db), "DAY_V2", "ETH/USDT", "DAY_BTC_LEAD_ALT_LAG", "trend", "trade_mfe_peak_min", now=day_sell_ep)
        assert d_legacy["n"] > 0.0
        assert d_peak["n"] > 0.0
        with sqlite3.connect(trading_db) as mconn:
            leg_ewma = mconn.execute("SELECT ewma FROM adaptive_metric_state WHERE engine_id='DAY_V2' AND metric='trade_time_to_mfe_min' AND symbol='ETHUSDT'").fetchone()[0]
            pk_ewma = mconn.execute("SELECT ewma FROM adaptive_metric_state WHERE engine_id='DAY_V2' AND metric='trade_mfe_peak_min' AND symbol='ETHUSDT'").fetchone()[0]
        assert leg_ewma == pytest.approx(60.0)
        assert pk_ewma == pytest.approx(21.75)

        # Step 3: Resolve pending predictions and verify exact trade-tape MFE timing provenance!
        c2 = run_collection_cycle(
            trading_db_path=trading_db,
            ledger_path=ledger_db,
            health_path=tmp_path / "research" / f"rc_{cycle_idx}_health.json",
            derivatives_db_path=deriv_db,
            now_ts=decision_ts + 3900.0,
            models={},
        )
        assert c2["resolved"] >= 2

    lconn = connect(ledger_db)
    day_eth_rows = lconn.execute("SELECT * FROM research_predictions WHERE strategy='DAY' AND symbol='ETH' AND outcome_status='RESOLVED' ORDER BY decision_time_utc ASC").fetchall()
    scalp_eth_rows = lconn.execute("SELECT * FROM research_predictions WHERE strategy='SCALP_LAG' AND symbol='ETH' AND outcome_status='RESOLVED' ORDER BY decision_time_utc ASC").fetchall()
    sol_cf_rows = lconn.execute("SELECT * FROM research_predictions WHERE symbol='SOL' AND outcome_status='RESOLVED'").fetchall()
    lconn.close()
    assert len(day_eth_rows) == 3
    assert len(scalp_eth_rows) == 3
    assert len(sol_cf_rows) >= 3
    assert all(r["resolved_execution_provenance"] == "UNFUNDED_COUNTERFACTUAL" for r in sol_cf_rows)
    for d_row, s_row in zip(day_eth_rows, scalp_eth_rows, strict=True):
        assert d_row["resolved_execution_provenance"] == "LIVE_EXECUTED"
        assert d_row["realized_mfe_timing_source"] == "EXACT_TRADE_TAPE"
        assert d_row["realized_mfe_min"] == pytest.approx(21.75)
        assert s_row["resolved_execution_provenance"] == "LIVE_EXECUTED"
        assert s_row["realized_mfe_timing_source"] == "EXACT_TRADE_TAPE"
        assert s_row["realized_mfe_min"] == pytest.approx(11.25)
