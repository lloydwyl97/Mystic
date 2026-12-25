"""Comprehensive verification for causal decision capture, attribution corrections,
reporting reconciliation, derivatives composite deduplication, cold archive retrieval,
and repeated isolated DAY_V2 / SCALP_V2 lifecycles.
"""

from __future__ import annotations

import ast
import gzip
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

from backend.endpoints.performance_endpoints import _build_strategy_sell_filter
from backend.research.hyperliquid_collector import (
    _composite_trade_identity,
    _deduplicate_recent_trades,
    connect_derivatives_db,
)
from backend.research.hyperliquid_ws_collector import (
    HyperliquidWsAggregator,
    combine_deduplicated_trade_flow,
    connect_ws_research_db,
    export_cold_archive_partition,
    plan_retention_archive,
    read_cold_archive_bars,
    sanitize_ws_trade,
    verify_cold_archive_partition,
)
from backend.research.prospective_collector import run_collection_cycle
from backend.research.prospective_ledger import (
    MODEL_DIGEST,
    MODEL_VERSION,
    LedgerError,
    classify_forecast_timing,
    connect,
    prediction_id,
    read_effective_predictions,
    record_attribution_correction,
    resolve,
    submit,
    verify_unique_executed_trade_attribution,
)
from backend.services import adaptive_learning as al
from backend.services.day_v2.live_exit_evaluator import evaluate_day_v2_exit
from backend.services.diagnostic_decision_emitter import DecisionEventEmitter
from backend.services.scalp_v2.exit_evaluator import evaluate_scalp_v2_exit
from backend.services.strategy_version import (
    DAY_ENGINE,
    SCALP_ENGINE,
    engine_versions,
    performance_by_version,
    reconcile_verified_roundtrips,
)
from backend.services.verified_alpha_signals import (
    ALT_UNIVERSE,
    DAY_LEAD_LAG_CATASTROPHIC_PCT,
    DAY_LEAD_LAG_MAX_HOLD_MIN,
    SCALP_VERIFIED_CATASTROPHIC_PCT,
    SCALP_VERIFIED_MAX_HOLD_MIN,
    VERIFIED_SIGNAL_COOLDOWN_SEC,
    evaluate_day_verified_signals,
    evaluate_scalp_verified_signals,
    is_symbol_on_verified_cooldown,
)


def test_bounded_emitter_nonblocking_overflow_write_failure_and_immutability(tmp_path: Path) -> None:
    assert MODEL_DIGEST == "41d9772eca667a0053b5ea345c5cf144"

    with pytest.raises(ValueError, match="strictly positive"):
        DecisionEventEmitter(spool_dir=tmp_path / "spool", health_path=None, maxsize=0, auto_start=False)

    with pytest.raises(ValueError, match=r"mystic_trading\.db"):
        DecisionEventEmitter(spool_dir=tmp_path / "mystic_trading.db", health_path=None, maxsize=8, auto_start=False)

    # 1. Overflow accounting on a paused bounded queue (maxsize=3)
    emitter = DecisionEventEmitter(
        spool_dir=tmp_path / "spool",
        health_path=tmp_path / "spool_health.json",
        maxsize=3,
        auto_start=False,
    )
    mutable_open = ["SOLUSDT"]
    statuses = [
        emitter.emit_decision_event(
            engine_id="DAY_V2",
            strategy="DAY",
            setup="BTC_LEAD_LAG_CATCHUP",
            symbol="XRPUSDT",
            signal_bar_open_ts=1_796_200_000 + i * 60,
            signal_bar_close_ts=1_796_200_060 + i * 60,
            disposition="PROSPECTIVE_ELIGIBLE_AT_DECISION",
            decision_id=f"did_{i}",
            opportunity_id=f"opp_{i}",
            intent_id=f"res_{i}",
            signal_score=0.004,
            close_price=0.95,
            atr_15m=0.008,
            open_engine_symbols=mutable_open,
        )
        for i in range(5)
    ]
    assert statuses == ["enqueued", "enqueued", "enqueued", "dropped_queue_full", "dropped_queue_full"]
    # Mutating caller list after emission must never alter the frozen snapshot
    mutable_open.append("ETHUSDT")

    snap_before = emitter.get_diagnostics_snapshot()
    assert snap_before["queue_type"] == "bounded_queue.Queue"
    assert snap_before["queue_maxsize"] == 3
    assert snap_before["emitted_count"] == 3
    assert snap_before["overflow_drop_count"] == 2
    assert snap_before["total_drop_count"] == 2

    # Start background writer and verify spool flush + health persistence
    emitter.start()
    assert emitter.flush(timeout_sec=2.0) is True
    emitter.close()

    snap_after = emitter.get_diagnostics_snapshot()
    assert snap_after["persisted_count"] == 3
    assert snap_after["overflow_drop_count"] == 2
    assert snap_after["write_failure_count"] == 0

    spool_files = list((tmp_path / "spool").glob("decisions_*.jsonl"))
    assert len(spool_files) == 1
    persisted_rows = [json.loads(ln) for ln in spool_files[0].read_text().splitlines() if ln.strip()]
    assert len(persisted_rows) == 3
    assert persisted_rows[0]["input_snapshot"]["open_engine_symbols"] == ["SOLUSDT"]
    assert "spool_persisted_at_utc" in persisted_rows[0]

    # 2. Write failure counter when spool_dir is blocked by a regular file
    blocker_file = tmp_path / "not_a_directory"
    blocker_file.write_text("file blocking mkdir")
    bad_emitter = DecisionEventEmitter(
        spool_dir=blocker_file / "nested",
        health_path=None,
        maxsize=4,
        flush_interval_sec=0.02,
        auto_start=True,
    )
    st = bad_emitter.emit_decision_event(
        engine_id="SCALP_V2",
        strategy="SCALP_LAG",
        setup="BTC_LEAD_LAG_SCALP",
        symbol="ETHUSDT",
        signal_bar_open_ts=1_796_200_000,
        signal_bar_close_ts=1_796_200_060,
        disposition="PROSPECTIVE_ELIGIBLE_AT_DECISION",
    )
    assert st == "enqueued"
    bad_emitter.flush(timeout_sec=1.0)
    bad_emitter.close()
    bad_snap = bad_emitter.get_diagnostics_snapshot()
    assert bad_snap["write_failure_count"] >= 1
    assert "spool_write_failure" in str(bad_snap["last_error"])


def test_six_timestamps_and_post_submission_forecast_is_causal_reconstruction(tmp_path: Path) -> None:
    # 1. Direct unit test of classify_forecast_timing:
    #    Inputs emitted BEFORE order submission, but forecast calculated AFTER order submission ->
    #    MUST be CAUSAL_RECONSTRUCTION_POST_SUBMISSION, NEVER GENUINE_PRE_EXECUTION_FORECAST!
    cap_cls, fc_cls = classify_forecast_timing(
        forecast_calculated_at_utc="2026-12-02T08:02:02.000000+00:00",
        event_emitted_at_utc="2026-12-02T08:01:58.900000+00:00",
        order_submitted_at_utc="2026-12-02T08:01:59.061729+00:00",
        order_filled_at_utc="2026-12-02T08:01:59.751000+00:00",
        execution_provenance="PROSPECTIVE_ELIGIBLE_AT_DECISION",
        legacy_capture_override="GENUINE_PRE_EXECUTION_FORECAST",
    )
    assert cap_cls == "CAUSAL_RECONSTRUCTION_POST_SUBMISSION"
    assert fc_cls == "CAUSAL_RECONSTRUCTION_POST_SUBMISSION"

    # 2. Forecast calculated strictly BEFORE order submission & fill -> GENUINE_PRE_EXECUTION_FORECAST
    cap_pre, fc_pre = classify_forecast_timing(
        forecast_calculated_at_utc="2026-12-02T08:01:00.400000+00:00",
        event_emitted_at_utc="2026-12-02T08:01:00.050000+00:00",
        order_submitted_at_utc="2026-12-02T08:01:00.900000+00:00",
        order_filled_at_utc="2026-12-02T08:01:01.200000+00:00",
        execution_provenance="PROSPECTIVE_ELIGIBLE_AT_DECISION",
    )
    assert cap_pre == "GENUINE_PRE_EXECUTION_FORECAST"
    assert fc_pre == "GENUINE_PRE_EXECUTION_FORECAST"

    # 3. End-to-end spool -> collector idempotent consumption with all 6 timestamps
    trading_db = tmp_path / "trading.db"
    ledger_db = tmp_path / "research" / "prediction_ledger.db"
    spool_dir = tmp_path / "research" / "spool"
    spool_health = tmp_path / "research" / "spool_health.json"

    t0 = 1_796_300_040  # aligned 60s
    t0 = (t0 // 60) * 60
    with sqlite3.connect(trading_db) as conn:
        conn.execute("CREATE TABLE feature_ohlcv (symbol TEXT, interval TEXT, open REAL, high REAL, low REAL, close REAL, volume REAL, ts TEXT)")
        conn.execute(
            "CREATE TABLE paper_trades ("
            "id INTEGER PRIMARY KEY, trade_id TEXT, order_id TEXT, timestamp TEXT, "
            "symbol TEXT, side TEXT, engine_id TEXT, quantity REAL, price REAL, "
            "fees_paid REAL, pnl_usd_net REAL, exit_reason TEXT, diagnostics_json TEXT)"
        )
        conn.execute("CREATE TABLE live_exchange_fills (mystic_trade_id TEXT, event_ts_submitted TEXT, event_ts_exchange TEXT)")
        for m in range(70):
            ep = t0 - (69 - m) * 60
            ts_str = datetime.fromtimestamp(ep, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S.000000")
            b_px = 60000.0 * (1.009 if m == 69 else 1.0)
            x_px = 0.95 * (1.001 if m == 69 else 1.0)
            for sym, px in (("BTC-USDT", b_px), ("ETH-USDT", 1680.0 * (1.009 if m == 69 else 1.0)), ("SOL-USDT", 73.0 * (1.009 if m == 69 else 1.0)), ("XRP-USDT", x_px)):
                conn.execute("INSERT INTO feature_ohlcv VALUES (?, '1m', ?, ?, ?, ?, 25.0, ?)", (sym, px, px * 1.001, px * 0.999, px, ts_str))
        conn.commit()

    decision_close = t0 + 60
    emitter = DecisionEventEmitter(spool_dir=spool_dir, health_path=spool_health, maxsize=16)
    emitter.emit_decision_event(
        engine_id="DAY_V2",
        strategy="DAY",
        setup="BTC_LEAD_LAG_CATCHUP",
        symbol="XRPUSDT",
        signal_bar_open_ts=t0,
        signal_bar_close_ts=decision_close,
        disposition="PROSPECTIVE_ELIGIBLE_AT_DECISION",
        decision_id="did_xrp_1",
        opportunity_id="opp_xrp_1",
        intent_id="res_xrp_1",
        reservation_id="res_xrp_1",
        client_order_id="coid_xrp_1",
        signal_score=0.008,
        close_price=0.95095,
        atr_15m=0.007,
        emitted_epoch=decision_close + 0.20,
    )
    sub_iso = datetime.fromtimestamp(decision_close + 0.50, tz=timezone.utc).isoformat()
    fill_iso = datetime.fromtimestamp(decision_close + 0.85, tz=timezone.utc).isoformat()
    emitter.emit_order_lifecycle_event(
        engine_id="DAY_V2",
        setup="BTC_LEAD_LAG_CATCHUP",
        symbol="XRPUSDT",
        signal_bar_close_ts=decision_close,
        outcome="ORDER_FILLED",
        decision_id="did_xrp_1",
        opportunity_id="opp_xrp_1",
        intent_id="res_xrp_1",
        reservation_id="res_xrp_1",
        client_order_id="coid_xrp_1",
        exchange_order_id="581999001",
        mystic_trade_id="mystic_XRP/USDT_test1",
        order_submitted_at_utc=sub_iso,
        order_filled_at_utc=fill_iso,
        filled_price=0.9512,
        filled_qty=280.0,
        emitted_epoch=decision_close + 0.86,
    )
    emitter.flush(timeout_sec=2.0)
    emitter.close()

    with sqlite3.connect(trading_db) as conn:
        conn.execute(
            "INSERT INTO paper_trades VALUES (1, 'mystic_XRP/USDT_test1', '581999001', ?, 'XRP/USDT', 'BUY', 'DAY_V2', 280.0, 0.9512, 0.05, NULL, NULL, NULL)",
            (fill_iso,),
        )
        conn.execute("INSERT INTO live_exchange_fills VALUES ('mystic_XRP/USDT_test1', ?, ?)", (sub_iso, fill_iso))
        conn.commit()

    # Collector runs at decision_close + 3.0s (AFTER submission at +0.50s, even though decision was emitted at +0.20s!)
    c1 = run_collection_cycle(
        trading_db_path=trading_db,
        ledger_path=ledger_db,
        health_path=tmp_path / "research" / "health.json",
        spool_dir=spool_dir,
        spool_health_path=spool_health,
        now_ts=decision_close + 3.0,
        models={},
    )
    assert c1["spool_telemetry"]["spool_events_newly_consumed"] == 2
    assert c1["spool_telemetry"]["spool_events_duplicate_skipped"] == 0

    # Second pass must be 100% idempotent
    c2 = run_collection_cycle(
        trading_db_path=trading_db,
        ledger_path=ledger_db,
        health_path=tmp_path / "research" / "health.json",
        spool_dir=spool_dir,
        spool_health_path=spool_health,
        now_ts=decision_close + 4.0,
        models={},
    )
    assert c2["spool_telemetry"]["spool_events_newly_consumed"] == 0
    assert c2["spool_telemetry"]["spool_events_duplicate_skipped"] == 2

    lconn = connect(ledger_db)
    day_row = lconn.execute("SELECT * FROM research_predictions WHERE strategy='DAY' AND symbol='XRP'").fetchone()
    lconn.close()
    assert day_row is not None
    assert day_row["original_decision_id"] == "did_xrp_1"
    assert day_row["opportunity_id"] == "opp_xrp_1"
    assert day_row["intent_id"] == "res_xrp_1"
    assert day_row["client_order_id"] == "coid_xrp_1"
    assert day_row["exchange_order_id"] == "581999001"
    assert day_row["event_emitted_at_utc"] is not None
    assert day_row["spool_persisted_at_utc"] is not None
    assert day_row["forecast_calculated_at_utc"] == datetime.fromtimestamp(decision_close + 3.0, tz=timezone.utc).isoformat()
    assert day_row["order_submitted_at_utc"] == sub_iso
    assert day_row["order_filled_at_utc"] == fill_iso
    assert day_row["capture_timing_class"] == "CAUSAL_RECONSTRUCTION_POST_SUBMISSION"
    assert day_row["forecast_timing_class"] == "CAUSAL_RECONSTRUCTION_POST_SUBMISSION"


def test_append_only_attribution_correction_and_unique_trade_ownership(tmp_path: Path) -> None:
    ledger_db = tmp_path / "research" / "prediction_ledger.db"
    conn = connect(ledger_db)

    # Simulate pre-repair historical state where 08:01Z and blocked 08:02Z both claimed the same sell trade_id
    pid_0801 = prediction_id(MODEL_VERSION, "DAY", "XRP", "2026-12-02T08:01:00+00:00")
    pid_0802 = prediction_id(MODEL_VERSION, "DAY", "XRP", "2026-12-02T08:02:00+00:00")
    assert pid_0801 == "0d5b2fa538136d6868f5be7ef8a65ea4"
    assert pid_0802 == "1601d579e82b0a3c01dc8410f793cdad"

    for dec_iso, prov in (
        ("2026-12-02T08:01:00+00:00", "PROSPECTIVE_ELIGIBLE_AT_DECISION"),
        ("2026-12-02T08:02:00+00:00", "PROSPECTIVE_BLOCKED_SYMBOL_OPEN"),
    ):
        assert (
            submit(
                conn,
                {
                    "strategy": "DAY",
                    "symbol": "XRP",
                    "decision_time_utc": dec_iso,
                    "submitted_at_utc": "2026-12-02T08:02:02+00:00",
                    "model_version": MODEL_VERSION,
                    "feature_asof_utc": f"signal_bar_close={dec_iso}",
                    "feature_availability": "VERIFIED_FINALIZED_BEFORE_DECISION",
                    "execution_provenance": prov,
                    "population": "PROSPECTIVE_LIVE_OBSERVATION",
                    "predicted_net": 0.002678,
                },
            )
            == "inserted"
        )

    assert (
        resolve(
            conn,
            pid_0801,
            {
                "outcome_time_utc": "2026-12-02T09:02:08.135686+00:00",
                "realized_net": -0.00816783,
                "realized_gross": -0.00776934,
                "resolved_execution_provenance": "LIVE_EXECUTED",
                "resolved_trade_id": "mystic_sell_XRP/USDT_1796202128135",
                "resolved_buy_trade_id": "mystic_XRP/USDT_1796198519040",
            },
        )
        == "resolved"
    )

    # New resolve() guard MUST refuse a second prediction claiming the same live trade!
    with pytest.raises(LedgerError, match="already attributed"):
        resolve(
            conn,
            pid_0802,
            {
                "outcome_time_utc": "2026-12-02T09:02:08.135686+00:00",
                "realized_net": -0.00816783,
                "resolved_execution_provenance": "LIVE_EXECUTED",
                "resolved_trade_id": "mystic_sell_XRP/USDT_1796202128135",
            },
        )

    # Now test correcting a legacy pre-repair database that already had the duplicate attribution written:
    conn.executescript("DROP TRIGGER IF EXISTS research_predictions_outcome_once;")
    conn.execute(
        """
        UPDATE research_predictions
        SET outcome_status='RESOLVED',
            outcome_resolved_at_utc='2026-12-02T09:02:08.135686+00:00',
            realized_net=-0.00816783,
            resolved_execution_provenance='LIVE_EXECUTED',
            resolved_trade_id='mystic_sell_XRP/USDT_1796202128135'
        WHERE prediction_id=?
        """,
        (pid_0802,),
    )
    conn.commit()
    conn.close()
    conn = connect(ledger_db)  # restores all immutability triggers

    # Before correction, verify_unique_executed_trade_attribution detects the duplicate!
    pre_chk = verify_unique_executed_trade_attribution(conn)
    assert pre_chk["unique_invariant_ok"] is False

    # Original row cannot be mutated or deleted
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute("UPDATE research_predictions SET resolved_execution_provenance='UNFUNDED_COUNTERFACTUAL' WHERE prediction_id=?", (pid_0802,))
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute("DELETE FROM research_predictions WHERE prediction_id=?", (pid_0802,))

    # Record append-only correction for 08:02Z
    res_corr = record_attribution_correction(
        conn,
        {
            "prediction_id": pid_0802,
            "correction_type": "INVALIDATE_DUPLICATE_LIVE_ATTRIBUTION_RECLASSIFY_COUNTERFACTUAL",
            "invalidates_live_execution": True,
            "authoritative_owner_prediction_id": pid_0801,
            "effective_execution_provenance": "PROSPECTIVE_BLOCKED_SYMBOL_OPEN",
            "effective_resolved_provenance": "UNFUNDED_COUNTERFACTUAL",
            "counterfactual_outcome_time_utc": "2026-12-02T09:03:00+00:00",
            "counterfactual_exit_reason": "COUNTERFACTUAL_HORIZON",
            "counterfactual_realized_net": -0.01105,
            "counterfactual_realized_gross": -0.01039,
            "counterfactual_realized_converge": 0,
            "counterfactual_realized_reversal": 1,
            "counterfactual_realized_mae": 0.01120,
            "counterfactual_realized_mfe": 0.00084,
            "counterfactual_realized_btc_return": -0.00971,
            "counterfactual_hold_min": 60.0,
            "counterfactual_return_per_dollar_min": -0.01105 / 60.0,
            "counterfactual_profit_per_cap_min": (0.25 * -0.01105) / 60.0,
            "reason": "08:02Z XRP signal was blocked by open 08:01:59Z XRP position; pre-1561e13 matcher falsely attached 08:01Z trade.",
        },
    )
    assert res_corr == "inserted"
    # Idempotent re-insert
    assert (
        record_attribution_correction(
            conn,
            {
                "prediction_id": pid_0802,
                "correction_type": "INVALIDATE_DUPLICATE_LIVE_ATTRIBUTION_RECLASSIFY_COUNTERFACTUAL",
                "invalidates_live_execution": True,
                "reason": "08:02Z XRP signal was blocked by open 08:01:59Z XRP position; pre-1561e13 matcher falsely attached 08:01Z trade.",
            },
        )
        == "duplicate"
    )

    # Corrections table itself is append-only (no UPDATE, no DELETE)
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute("UPDATE prediction_attribution_corrections SET reason='tamper'")
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute("DELETE FROM prediction_attribution_corrections")

    # Analytical reader excludes 08:02Z from LIVE_EXECUTED and classifies it as UNFUNDED_COUNTERFACTUAL
    post_chk = verify_unique_executed_trade_attribution(conn)
    assert post_chk["unique_invariant_ok"] is True
    assert post_chk["effective_live_executed_count"] == 1

    eff_live = read_effective_predictions(conn, resolved_provenance="LIVE_EXECUTED")
    assert [r["prediction_id"] for r in eff_live] == [pid_0801]

    eff_cf = read_effective_predictions(conn, resolved_provenance="UNFUNDED_COUNTERFACTUAL")
    assert [r["prediction_id"] for r in eff_cf] == [pid_0802]
    assert eff_cf[0]["is_invalidated_live_claim"] == 1
    assert eff_cf[0]["effective_resolved_trade_id"] is None
    assert eff_cf[0]["raw_resolved_trade_id"] == "mystic_sell_XRP/USDT_1796202128135"
    assert eff_cf[0]["effective_realized_net"] == pytest.approx(-0.01105)
    conn.close()


def test_reconcile_verified_roundtrips_and_reporting_filters(tmp_path: Path) -> None:
    db = str(tmp_path / "perf.db")
    day_v = engine_versions(DAY_ENGINE)
    scalp_v = engine_versions(SCALP_ENGINE)
    assert day_v is not None and scalp_v is not None
    day_buy_v = day_sell_v = day_v
    scalp_buy_v = scalp_sell_v = scalp_v

    with sqlite3.connect(db) as conn:
        conn.execute(
            """
            CREATE TABLE paper_trades (
                id INTEGER PRIMARY KEY,
                trade_id TEXT,
                order_id TEXT,
                decision_id TEXT,
                mode TEXT,
                engine_id TEXT,
                symbol TEXT,
                side TEXT,
                quantity REAL,
                entry_price REAL,
                price REAL,
                fees_paid REAL,
                pnl REAL,
                pnl_usd_net REAL,
                entry_timestamp TEXT,
                timestamp TEXT,
                exit_reason TEXT,
                exit_type TEXT,
                counts_toward_realized INTEGER,
                diagnostics_json TEXT,
                strategy_version TEXT,
                entry_contract_version TEXT,
                exit_contract_version TEXT
            )
            """
        )
        # Pre-verified LEARNED_CONTINUATION_EXIT row (must stay in `current` but NOT in `verified_alpha`)
        conn.execute(
            "INSERT INTO paper_trades VALUES (1,'b_pre','o1','d_pre','live','DAY_V2','SOL/USDT','BUY',3.0,72.3,72.3,0.044,NULL,NULL,NULL,'2026-11-27T16:46:15Z',NULL,NULL,1,'{}',?,?,NULL)",
            (day_buy_v["strategy_version"], day_buy_v["entry_contract_version"]),
        )
        conn.execute(
            "INSERT INTO paper_trades VALUES "
            "(2,'s_pre','o2','d_pre','live','DAY_V2','SOL/USDT','SELL',3.0,72.3,72.2,0.044,"
            "-0.38,-0.38,'2026-11-27T16:46:15Z','2026-11-27T16:47:01Z','LEARNED_CONTINUATION_EXIT',NULL,1,'{}',?,?,?)",
            (day_sell_v["strategy_version"], day_sell_v["entry_contract_version"], day_sell_v["exit_contract_version"]),
        )
        # Verified DAY win
        conn.execute(
            "INSERT INTO paper_trades VALUES "
            "(3,'b_d1','o3','d_v1','live','DAY_V2','ETH/USDT','BUY',0.16186,1661.0,1661.0,0.054,"
            "NULL,NULL,NULL,'2026-11-27T15:14:56Z',NULL,NULL,1,'{\"verified_alpha\":true}',?,?,NULL)",
            (day_buy_v["strategy_version"], day_buy_v["entry_contract_version"]),
        )
        conn.execute(
            "INSERT INTO paper_trades VALUES "
            "(4,'s_d1','o4','d_v1','live','DAY_V2','ETH/USDT','SELL',0.16180,1661.0,1671.8,0.054,"
            "1.64,1.64,'2026-11-27T15:14:56Z','2026-11-27T16:14:59Z','DAY_V2_VERIFIED_HORIZON_EXIT',NULL,1,'{}',?,?,?)",
            (day_sell_v["strategy_version"], day_sell_v["entry_contract_version"], day_sell_v["exit_contract_version"]),
        )
        # Verified SCALP trade that is GROSS WIN (+0.0546) but NET LOSS (-0.0435) after BUY+SELL fees (0.049 + 0.049)
        conn.execute(
            "INSERT INTO paper_trades VALUES "
            "(5,'b_s1','o5','s_v1','live','SCALP_V2','XRP/USDT','BUY',260.148,0.9429,0.9429,0.04907,"
            "NULL,NULL,NULL,'2026-11-30T23:06:33Z',NULL,NULL,1,'{\"verified_alpha\":true}',?,?,NULL)",
            (scalp_buy_v["strategy_version"], scalp_buy_v["entry_contract_version"]),
        )
        conn.execute(
            "INSERT INTO paper_trades VALUES "
            "(6,'s_s1','o6','s_v1','live','SCALP_V2','XRP/USDT','SELL',260.100,0.9429,0.94311,0.04906,"
            "0.0546,-0.04354,'2026-11-30T23:06:33Z','2026-11-30T23:36:42Z','SCALP_V2_VERIFIED_HORIZON_EXIT',NULL,1,'{}',?,?,?)",
            (scalp_sell_v["strategy_version"], scalp_sell_v["entry_contract_version"], scalp_sell_v["exit_contract_version"]),
        )
        # Paper-mode row + DUST_WRITEOFF row (both must be excluded from live strategy metrics)
        conn.execute(
            "INSERT INTO paper_trades VALUES "
            "(7,'s_pap','o7','p1','paper','DAY_V2','XRP/USDT','SELL',100.0,0.95,0.99,0.0,"
            "4.0,4.0,'2026-12-01T00:00:00Z','2026-12-01T01:00:00Z','DAY_V2_VERIFIED_HORIZON_EXIT',NULL,1,'{}',?,?,?)",
            (day_sell_v["strategy_version"], day_sell_v["entry_contract_version"], day_sell_v["exit_contract_version"]),
        )
        conn.execute(
            "INSERT INTO paper_trades VALUES "
            "(8,'s_dust','o8','d_dust','live','DAY_V2','XRP/USDT','SELL',0.04,0.95,0.95,0.0,"
            "-0.04,-0.04,'2026-12-01T00:00:00Z','2026-12-01T01:05:00Z','DUST_WRITEOFF',NULL,0,'{}',?,?,?)",
            (day_sell_v["strategy_version"], day_sell_v["entry_contract_version"], day_sell_v["exit_contract_version"]),
        )
        conn.commit()

    rec = reconcile_verified_roundtrips(db)
    day_va = rec["engines"]["DAY_V2"]
    scalp_va = rec["engines"]["SCALP_V2"]
    assert day_va["round_trips"] == 1
    assert day_va["wins"] == 1
    assert day_va["losses"] == 0
    assert day_va["roundtrip_fees_usd"] == pytest.approx(0.108, abs=1e-4)

    # Trade 6 is a gross win (+0.0546) AND a net loss (-0.04354) — both reported cleanly without conflation
    assert scalp_va["round_trips"] == 1
    assert scalp_va["wins"] == 0
    assert scalp_va["losses"] == 1
    assert scalp_va["gross_wins"] == 1
    assert scalp_va["roundtrip_fees_usd"] == pytest.approx(0.0981, abs=1e-4)

    pbv = performance_by_version(db)
    assert pbv["engines"]["DAY_V2"]["current"]["round_trips"] == 2  # includes pre-verified LEARNED_CONTINUATION_EXIT
    assert pbv["engines"]["DAY_V2"]["verified_alpha"]["round_trips"] == 1  # strictly verified alpha

    # Verify _build_strategy_sell_filter excludes SCALP_V2 when only_non_scalp=True and excludes paper/dust
    with sqlite3.connect(db) as conn:
        cols = {str(r[1]) for r in conn.execute("PRAGMA table_info(paper_trades)")}
        w_sql, w_params = _build_strategy_sell_filter(cols, acct_mode="live", only_non_scalp=True)
        rows = conn.execute(f"SELECT COALESCE(pnl_usd_net, pnl) FROM paper_trades WHERE {w_sql}", w_params).fetchall()
        assert len(rows) == 2  # rows 2 and 4 only; SCALP row 6, paper row 7, and dust row 8 excluded!


def test_authoritative_strategy_config_and_exit_stops_and_isolation() -> None:
    # Authoritative catastrophic stops & universe
    assert pytest.approx(0.025) == DAY_LEAD_LAG_CATASTROPHIC_PCT
    assert pytest.approx(60.0) == DAY_LEAD_LAG_MAX_HOLD_MIN
    assert pytest.approx(0.030) == SCALP_VERIFIED_CATASTROPHIC_PCT
    assert pytest.approx(30.0) == SCALP_VERIFIED_MAX_HOLD_MIN
    assert ALT_UNIVERSE == ("ETHUSDT", "SOLUSDT", "XRPUSDT")
    assert "BTCUSDT" not in ALT_UNIVERSE
    assert pytest.approx(1800.0) == VERIFIED_SIGNAL_COOLDOWN_SEC

    # Live DAY_V2 verified exit evaluator uses -2.5% (-250 bps), NOT -3.0%
    d_hold = evaluate_day_v2_exit(
        engine_id="DAY_V2",
        entry_price=1.00,
        current_price=0.976,  # -2.4% -> still holds
        bar_low=0.976,
        highest_price=1.00,
        atr_at_entry=0.01,
        structural_anchor=0.975,
        target_price=1.015,
        entry_time=1000.0,
        estimated_roundtrip_cost=0.00066,
        setup="BTC_LEAD_LAG_CATCHUP",
        now=1600.0,
    )
    assert d_hold is None
    d_stop = evaluate_day_v2_exit(
        engine_id="DAY_V2",
        entry_price=1.00,
        current_price=0.974,  # -2.6% <= -2.5% -> catastrophic stop fires
        bar_low=0.974,
        highest_price=1.00,
        atr_at_entry=0.01,
        structural_anchor=0.975,
        target_price=1.015,
        entry_time=1000.0,
        estimated_roundtrip_cost=0.00066,
        setup="BTC_LEAD_LAG_CATCHUP",
        now=1600.0,
    )
    assert d_stop is not None and d_stop["action"] == "sell"

    # Live SCALP_V2 verified exit evaluator uses -3.0% (-300 bps), NOT -2.5%!
    # At -2.7% (below -250 bps!), SCALP_V2 verified position MUST NOT exit early:
    scalp_pos = SimpleNamespace(
        engine_id="SCALP_V2",
        symbol="XRP/USDT",
        cost_basis=1.00,
        entry_price=1.00,
        highest_price=1.00,
        lowest_price=0.973,
        entry_thesis="CAPITULATION_FLUSH_REBOUND",
    )
    s_hold_270 = evaluate_scalp_v2_exit(
        position=scalp_pos,
        current_price=0.973,  # -2.7% (> -3.0%) -> holds!
        net_pnl_pct=-0.02766,
        hold_minutes=5.0,
        bar_low=0.973,
        symbol="XRP/USDT",
    )
    assert s_hold_270.get("action") != "sell"
    s_stop_310 = evaluate_scalp_v2_exit(
        position=scalp_pos,
        current_price=0.969,  # -3.1% <= -3.0% -> SCALP catastrophic stop fires!
        net_pnl_pct=-0.03166,
        hold_minutes=5.0,
        bar_low=0.969,
        symbol="XRP/USDT",
    )
    assert s_stop_310.get("action") == "sell"

    # Architectural isolation firewall
    repo = Path(__file__).resolve().parents[1]
    for live_rel in (
        "backend/services/portfolio_engine.py",
        "backend/services/portfolio_engine_integration.py",
        "backend/services/verified_alpha_signals.py",
        "backend/services/diagnostic_decision_emitter.py",
    ):
        txt = (repo / live_rel).read_text()
        assert "backend.research" not in txt, f"{live_rel} leaked backend.research"
    forbidden = {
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
                assert not any(node.module.startswith(b) for b in forbidden)


def test_derivatives_composite_coin_block_time_tid_dedup_and_zero_wallet_retention(tmp_path: Path) -> None:
    db_path = tmp_path / "research" / "derivatives_intel.db"

    # Identical tid (777001) at TWO DIFFERENT block_time_ms values (t1 vs t2) + wallet/hash fields in raw payload
    t1_ms = 1_796_200_020_000
    t2_ms = 1_796_200_025_000
    raw_t1 = {
        "coin": "BTC",
        "side": "B",
        "px": "60200.0",
        "sz": "0.5",
        "time": t1_ms,
        "tid": 777001,
        "hash": "0xdeadbeefcafe0001",
        "users": ["0x1111111111111111111111111111111111111111", "0x2222222222222222222222222222222222222222"],
    }
    raw_t2_same_tid = {
        "coin": "BTC",
        "side": "A",
        "px": "60210.0",
        "sz": "0.25",
        "time": t2_ms,
        "tid": 777001,  # SAME tid, DIFFERENT block_time!
        "hash": "0xdeadbeefcafe0002",
        "users": ["0x3333333333333333333333333333333333333333", "0x4444444444444444444444444444444444444444"],
    }

    assert _composite_trade_identity("BTC", t1_ms, 777001, 60200.0, 0.5, "B") != _composite_trade_identity("BTC", t2_ms, 777001, 60210.0, 0.25, "A")

    s1 = sanitize_ws_trade(raw_t1, observed_epoch=(t1_ms + 40) / 1000.0)
    s2 = sanitize_ws_trade(raw_t2_same_tid, observed_epoch=(t2_ms + 40) / 1000.0)
    assert s1 is not None and s2 is not None
    assert "0x" not in repr(s1) and "0x" not in repr(s2)

    # 1. Continuous WebSocket ingestion accepts BOTH distinct (coin, block_time, tid) trades and deduplicates exact replay
    agg = HyperliquidWsAggregator(
        derivatives_db_path=db_path,
        health_path=tmp_path / "research" / "ws_health.json",
    )
    agg.conn_tracker.mark_subscribed(t1_ms / 1000.0 - 5.0)
    assert agg.ingest_raw_trades_message([raw_t1], observed_epoch=(t1_ms + 40) / 1000.0) == 1
    assert agg.ingest_raw_trades_message([raw_t2_same_tid], observed_epoch=(t2_ms + 40) / 1000.0) == 1  # identical tid at different block_time MUST be accepted!
    assert agg.ingest_raw_trades_message([raw_t1], observed_epoch=(t2_ms + 80) / 1000.0) == 0  # identical (coin, block_time, tid) MUST be deduplicated!
    agg.flush(now_epoch=t2_ms / 1000.0 + 70.0)

    # 2. REST recentTrades ingestion also accepts identical tid at different block_time and deduplicates exact replay
    rest_conn = connect_derivatives_db(db_path)
    r1 = _deduplicate_recent_trades(rest_conn, "BTC", [raw_t1, raw_t2_same_tid], avail_iso="2026-12-02T08:05:00+00:00")
    assert r1["new_trade_count"] == 2
    r2 = _deduplicate_recent_trades(rest_conn, "BTC", [raw_t1, raw_t2_same_tid], avail_iso="2026-12-02T08:05:05+00:00")
    assert r2["new_trade_count"] == 0
    rest_conn.commit()
    rest_conn.close()

    # 3. Combined WS + REST union keys by (coin, time_ms, tid, trade_sig) -> 2 unique trades, 2 overlap, 0 double count!
    union = combine_deduplicated_trade_flow(
        coin="BTC",
        start_ms=(t1_ms // 60_000) * 60_000,
        end_ms=(t1_ms // 60_000) * 60_000 + 60_000,
        derivatives_db_path=db_path,
    )
    assert union["available"] is True
    assert union["combined_unique_trade_count"] == 2
    assert union["overlap_trade_count"] == 2

    # 4. Zero wallet / 0x / hash strings anywhere in SQLite
    with sqlite3.connect(db_path) as chk:
        for (tbl,) in chk.execute("SELECT name FROM sqlite_master WHERE type='table'"):
            for col in [r[1] for r in chk.execute(f"PRAGMA table_info({tbl})")]:
                hits = chk.execute(f"SELECT COUNT(*) FROM {tbl} WHERE LOWER(CAST({col} AS TEXT)) LIKE '%0x%' OR LOWER(CAST({col} AS TEXT)) LIKE '%deadbeef%'").fetchone()[0]
                assert hits == 0, f"leaked hash/wallet in {tbl}.{col}"


def test_cold_archive_export_verify_tamper_and_retrieve_nondestructive(tmp_path: Path) -> None:
    db_path = tmp_path / "research" / "derivatives_intel.db"
    arch_dir = tmp_path / "research" / "ws_archive"
    base_ep = int(datetime(2026, 12, 2, 8, 0, tzinfo=timezone.utc).timestamp())

    agg = HyperliquidWsAggregator(
        derivatives_db_path=db_path,
        health_path=tmp_path / "research" / "ws_health2.json",
    )
    agg.conn_tracker.mark_subscribed(base_ep - 10.0)
    for k in range(3):
        tms = (base_ep + k * 60) * 1000 + 5000
        assert (
            agg.ingest_raw_trades_message(
                [{"coin": "BTC", "side": "B", "px": "60300.0", "sz": "0.2", "time": tms, "tid": 100 + k}],
                observed_epoch=(tms + 20) / 1000.0,
            )
            == 1
        )
    agg.flush(now_epoch=base_ep + 300.0)

    plan = plan_retention_archive(derivatives_db_path=db_path, archive_dir=arch_dir, now_epoch=base_ep + 300.0)
    assert plan["records_deleted"] == 0
    assert plan["projections"]["projected_days_to_1gb_write_guard"] > 50.0
    assert "permanent_ws_revision_history_payload_bytes" in plan["storage_breakdown_bytes"]

    with sqlite3.connect(db_path) as chk:
        hot_cnt_before = chk.execute("SELECT COUNT(*) FROM hyperliquid_ws_bars_1m").fetchone()[0]
        fin_cnt_before = chk.execute("SELECT COUNT(*) FROM hyperliquid_ws_bars_1m WHERE first_finalized_available_at_utc IS NOT NULL").fetchone()[0]

    manifest = export_cold_archive_partition(derivatives_db_path=db_path, archive_dir=arch_dir, month_utc="2026-12")
    assert manifest["row_count"] == fin_cnt_before >= 3
    assert manifest["records_deleted_from_hot_db"] == 0

    ver_ok = verify_cold_archive_partition(archive_dir=arch_dir, month_utc="2026-12")
    assert ver_ok["verified"] is True
    assert ver_ok["sha256_match"] is True
    assert ver_ok["wallet_or_0x_hits"] == 0

    retrieved = read_cold_archive_bars(
        archive_dir=arch_dir,
        month_utc="2026-12",
        coin="BTC",
        start_epoch=base_ep,
        end_epoch=base_ep + 120,
    )
    assert len(retrieved) == 2
    assert [r["bar_open_epoch"] for r in retrieved] == [base_ep, base_ep + 60]

    # Hot DB still has 100% of rows untouched
    with sqlite3.connect(db_path) as chk:
        hot_cnt_after = chk.execute("SELECT COUNT(*) FROM hyperliquid_ws_bars_1m").fetchone()[0]
    assert hot_cnt_after == hot_cnt_before

    # Tampering with archive bytes MUST fail verification and refuse read_cold_archive_bars
    gz_file = arch_dir / "2026-12" / "hyperliquid_ws_bars_1m_2026-12.jsonl.gz"
    with gzip.open(gz_file, "wb") as fh:
        fh.write(b'{"coin":"BTC","bar_open_epoch":1,"tampered":true}\n')
    ver_bad = verify_cold_archive_partition(archive_dir=arch_dir, month_utc="2026-12")
    assert ver_bad["verified"] is False
    with pytest.raises(RuntimeError, match="verification failed"):
        read_cold_archive_bars(archive_dir=arch_dir, month_utc="2026-12")


def test_repeated_isolated_day_and_scalp_signal_buy_hold_sell_learn_cycles(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TRADING_MODE", "live")
    db = str(tmp_path / "cycles.db")
    spool_dir = tmp_path / "research" / "cycle_spool"
    emitter = DecisionEventEmitter(spool_dir=spool_dir, health_path=None, maxsize=64)

    day_v = engine_versions(DAY_ENGINE)
    scalp_v = engine_versions(SCALP_ENGINE)
    assert day_v is not None and scalp_v is not None
    day_buy_v = day_sell_v = day_v
    scalp_buy_v = scalp_sell_v = scalp_v

    with sqlite3.connect(db) as conn:
        conn.execute("CREATE TABLE feature_ohlcv (symbol TEXT, interval TEXT, open REAL, high REAL, low REAL, close REAL, volume REAL, ts TEXT)")
        conn.execute(
            """
            CREATE TABLE paper_trades (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                trade_id TEXT,
                order_id TEXT,
                decision_id TEXT,
                mode TEXT,
                engine_id TEXT,
                symbol TEXT,
                side TEXT,
                quantity REAL,
                entry_price REAL,
                price REAL,
                fees_paid REAL,
                pnl REAL,
                pnl_usd_net REAL,
                entry_timestamp TEXT,
                timestamp TEXT,
                exit_reason TEXT,
                counts_toward_realized INTEGER,
                diagnostics_json TEXT,
                strategy_version TEXT,
                entry_contract_version TEXT,
                exit_contract_version TEXT
            )
            """
        )
        conn.commit()

    base_t = 1_796_400_000
    for cycle in range(3):
        cycle_start = base_t + cycle * 7200  # 2h apart (> 1800s cooldown + 60m hold)
        with sqlite3.connect(db) as conn:
            for m in range(70):
                ep = cycle_start + m * 60
                ts_str = datetime.fromtimestamp(ep, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S.000000")
                wobble = 0.0004 * ((m % 5) - 2)
                impulse = m >= 55
                frac = ((m - 54) / 15.0) if impulse else 0.0
                b_px = 60000.0 * (1.0 + (0.0085 * frac if impulse else wobble))
                e_px = 1680.0 * (1.0 + (0.0010 * frac if impulse else wobble))  # DAY + SCALP lag candidate
                s_px = 73.0 * (0.9620 if m >= 10 else 1.0 + wobble)  # SCALP capitulation candidate
                x_px = 0.95 * (1.0 + (0.0085 * frac if impulse else wobble))
                for sym, px in (("BTC-USDT", b_px), ("ETH-USDT", e_px), ("SOL-USDT", s_px), ("XRP-USDT", x_px)):
                    conn.execute("INSERT INTO feature_ohlcv VALUES (?, '1m', ?, ?, ?, ?, 30.0, ?)", (sym, px, px * 1.002, px * 0.998, px, ts_str))
            conn.commit()

        eval_ts = float(cycle_start + 70 * 60)
        day_sigs = evaluate_day_verified_signals(db, now_ts=eval_ts)
        scalp_sigs = evaluate_scalp_verified_signals(db, now_ts=eval_ts)
        assert any(s.symbol == "ETHUSDT" for s in day_sigs)
        assert any(s.symbol == "SOLUSDT" for s in scalp_sigs)

        d_sig = next(s for s in day_sigs if s.symbol == "ETHUSDT")
        s_sig = next(s for s in scalp_sigs if s.symbol == "SOLUSDT")
        assert is_symbol_on_verified_cooldown(db, "DAY_V2", "ETHUSDT", now_ts=eval_ts) is False
        assert is_symbol_on_verified_cooldown(db, "SCALP_V2", "SOLUSDT", now_ts=eval_ts) is False

        # Emit decisions & simulate buy -> hold -> horizon exit -> adaptive learning
        emitter.emit_decision_event(
            engine_id="DAY_V2",
            strategy="DAY",
            setup=d_sig.setup,
            symbol=d_sig.symbol,
            signal_bar_open_ts=d_sig.bar_open_ts,
            signal_bar_close_ts=d_sig.bar_close_ts,
            disposition="PROSPECTIVE_ELIGIBLE_AT_DECISION",
            decision_id=f"day_did_{cycle}",
            opportunity_id=d_sig.opportunity_id,
        )
        emitter.emit_decision_event(
            engine_id="SCALP_V2",
            strategy="SCALP_CAP",
            setup=s_sig.setup,
            symbol=s_sig.symbol,
            signal_bar_open_ts=s_sig.bar_open_ts,
            signal_bar_close_ts=s_sig.bar_close_ts,
            disposition="PROSPECTIVE_ELIGIBLE_AT_DECISION",
            decision_id=f"scalp_did_{cycle}",
            opportunity_id=s_sig.opportunity_id,
        )

        d_buy_iso = datetime.fromtimestamp(eval_ts + 1.0, tz=timezone.utc).isoformat()
        d_sell_iso = datetime.fromtimestamp(eval_ts + 3601.0, tz=timezone.utc).isoformat()
        s_buy_iso = datetime.fromtimestamp(eval_ts + 2.0, tz=timezone.utc).isoformat()
        s_sell_iso = datetime.fromtimestamp(eval_ts + 1802.0, tz=timezone.utc).isoformat()

        buy_ins_sql = (
            "INSERT INTO paper_trades ("
            "trade_id,order_id,decision_id,mode,engine_id,symbol,side,quantity,entry_price,price,"
            "fees_paid,entry_timestamp,timestamp,counts_toward_realized,diagnostics_json,"
            "strategy_version,entry_contract_version) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)"
        )
        sell_ins_sql = (
            "INSERT INTO paper_trades ("
            "trade_id,order_id,decision_id,mode,engine_id,symbol,side,quantity,entry_price,price,"
            "fees_paid,pnl,pnl_usd_net,entry_timestamp,timestamp,exit_reason,counts_toward_realized,"
            "diagnostics_json,strategy_version,entry_contract_version,exit_contract_version) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)"
        )
        with sqlite3.connect(db) as conn:
            conn.execute(
                buy_ins_sql,
                (
                    f"dbuy_{cycle}",
                    f"do_{cycle}",
                    f"day_did_{cycle}",
                    "live",
                    "DAY_V2",
                    "ETH/USDT",
                    "BUY",
                    0.15,
                    d_sig.close_price,
                    d_sig.close_price,
                    0.05,
                    d_buy_iso,
                    d_buy_iso,
                    1,
                    '{"verified_alpha":true}',
                    day_buy_v["strategy_version"],
                    day_buy_v["entry_contract_version"],
                ),
            )
            # Cooldown MUST immediately activate after BUY!
            conn.commit()
        assert is_symbol_on_verified_cooldown(db, "DAY_V2", "ETHUSDT", now_ts=eval_ts + 300.0) is True

        # Verify DAY hold at +30m (< 60m) and exit at +60m
        assert (
            evaluate_day_v2_exit(
                engine_id="DAY_V2",
                entry_price=d_sig.close_price,
                current_price=d_sig.close_price * 1.004,
                bar_low=d_sig.close_price * 0.999,
                highest_price=d_sig.close_price * 1.004,
                atr_at_entry=0.01,
                structural_anchor=d_sig.close_price * (1.0 - DAY_LEAD_LAG_CATASTROPHIC_PCT),
                target_price=d_sig.close_price * 1.015,
                entry_time=eval_ts + 1.0,
                estimated_roundtrip_cost=0.00066,
                setup=d_sig.setup,
                now=eval_ts + 1801.0,
            )
            is None
        )
        day_ex = evaluate_day_v2_exit(
            engine_id="DAY_V2",
            entry_price=d_sig.close_price,
            current_price=d_sig.close_price * 1.004,
            bar_low=d_sig.close_price * 0.999,
            highest_price=d_sig.close_price * 1.004,
            atr_at_entry=0.01,
            structural_anchor=d_sig.close_price * (1.0 - DAY_LEAD_LAG_CATASTROPHIC_PCT),
            target_price=d_sig.close_price * 1.015,
            entry_time=eval_ts + 1.0,
            estimated_roundtrip_cost=0.00066,
            setup=d_sig.setup,
            now=eval_ts + 3602.0,
        )
        assert day_ex is not None and day_ex["action"] == "sell"

        # Verify SCALP hold at +15m (< 30m) and exit at +30m
        s_pos = SimpleNamespace(
            engine_id="SCALP_V2",
            symbol="SOL/USDT",
            cost_basis=s_sig.close_price,
            entry_price=s_sig.close_price,
            highest_price=s_sig.close_price * 1.005,
            lowest_price=s_sig.close_price * 0.999,
            entry_thesis=s_sig.setup,
        )
        assert (
            evaluate_scalp_v2_exit(
                position=s_pos,
                current_price=s_sig.close_price * 1.005,
                net_pnl_pct=0.00434,
                hold_minutes=15.0,
                bar_low=s_sig.close_price * 0.999,
                symbol="SOL/USDT",
            ).get("action")
            != "sell"
        )
        assert (
            evaluate_scalp_v2_exit(
                position=s_pos,
                current_price=s_sig.close_price * 1.005,
                net_pnl_pct=0.00434,
                hold_minutes=30.1,
                bar_low=s_sig.close_price * 0.999,
                symbol="SOL/USDT",
            ).get("action")
            == "sell"
        )

        with sqlite3.connect(db) as conn:
            conn.execute(
                sell_ins_sql,
                (
                    f"dsell_{cycle}",
                    f"dso_{cycle}",
                    f"day_did_{cycle}",
                    "live",
                    "DAY_V2",
                    "ETH/USDT",
                    "SELL",
                    0.15,
                    d_sig.close_price,
                    d_sig.close_price * 1.004,
                    0.05,
                    0.90,
                    0.90,
                    d_buy_iso,
                    d_sell_iso,
                    "DAY_V2_VERIFIED_HORIZON_EXIT",
                    1,
                    "{}",
                    day_sell_v["strategy_version"],
                    day_sell_v["entry_contract_version"],
                    day_sell_v["exit_contract_version"],
                ),
            )
            conn.execute(
                buy_ins_sql,
                (
                    f"sbuy_{cycle}",
                    f"so_{cycle}",
                    f"scalp_did_{cycle}",
                    "live",
                    "SCALP_V2",
                    "SOL/USDT",
                    "BUY",
                    3.4,
                    s_sig.close_price,
                    s_sig.close_price,
                    0.048,
                    s_buy_iso,
                    s_buy_iso,
                    1,
                    '{"verified_alpha":true}',
                    scalp_buy_v["strategy_version"],
                    scalp_buy_v["entry_contract_version"],
                ),
            )
            conn.execute(
                sell_ins_sql,
                (
                    f"ssell_{cycle}",
                    f"sso_{cycle}",
                    f"scalp_did_{cycle}",
                    "live",
                    "SCALP_V2",
                    "SOL/USDT",
                    "SELL",
                    3.4,
                    s_sig.close_price,
                    s_sig.close_price * 1.005,
                    0.048,
                    1.10,
                    1.10,
                    s_buy_iso,
                    s_sell_iso,
                    "SCALP_V2_VERIFIED_HORIZON_EXIT",
                    1,
                    "{}",
                    scalp_sell_v["strategy_version"],
                    scalp_sell_v["entry_contract_version"],
                    scalp_sell_v["exit_contract_version"],
                ),
            )
            conn.commit()

        assert (
            al.learn_from_close(
                db,
                engine=DAY_ENGINE,
                symbol="ETHUSDT",
                setup=d_sig.setup,
                regime="verified_lead_lag",
                strategy_version=day_sell_v["strategy_version"],
                net_pct=0.0036,
                mfe_pct=0.006,
                mae_pct=0.001,
                hold_min=60.0,
                continuation=0.7,
                version_current=True,
                is_dust=False,
                entered_at=eval_ts + 1.0,
                now=eval_ts + 3601.0,
                exit_reason="DAY_V2_VERIFIED_HORIZON_EXIT",
                close_key=f"day_close_{cycle}",
            )
            is True
        )
        assert (
            al.learn_from_close(
                db,
                engine=SCALP_ENGINE,
                symbol="SOLUSDT",
                setup=s_sig.setup,
                regime="verified_alpha",
                strategy_version=scalp_sell_v["strategy_version"],
                net_pct=0.0045,
                mfe_pct=0.007,
                mae_pct=0.001,
                hold_min=30.0,
                continuation=0.6,
                version_current=True,
                is_dust=False,
                entered_at=eval_ts + 2.0,
                now=eval_ts + 1802.0,
                exit_reason="SCALP_V2_VERIFIED_HORIZON_EXIT",
                close_key=f"scalp_close_{cycle}",
            )
            is True
        )

    emitter.flush(timeout_sec=2.0)
    emitter.close()
    assert emitter.get_diagnostics_snapshot()["persisted_count"] == 6
    assert emitter.get_diagnostics_snapshot()["overflow_drop_count"] == 0

    rec = reconcile_verified_roundtrips(db)
    assert rec["engines"]["DAY_V2"]["round_trips"] == 3
    assert rec["engines"]["SCALP_V2"]["round_trips"] == 3
    assert rec["engines"]["DAY_V2"]["roundtrip_fees_usd"] == pytest.approx(0.30)
    assert rec["engines"]["SCALP_V2"]["roundtrip_fees_usd"] == pytest.approx(0.288)
