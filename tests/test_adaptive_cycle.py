import json
import sqlite3
from contextlib import closing

from backend.research.adaptive_cycle import BASE, ENGINE, FLOW, SETUP_TO_STRATEGY, _attribute, _broker_records, run_adaptive_cycle

LEDGER = """
CREATE TABLE research_predictions(
    prediction_id, strategy, symbol, submitted_at_utc, decision_time_utc,
    event_emitted_at_utc, features_json, exchange_order_id, client_order_id,
    original_decision_id, outcome_status, effective_resolved_provenance, fixed_forecast, predicted_net,
    authority DEFAULT 'DIAGNOSTIC_ONLY'
);
CREATE VIEW effective_research_predictions AS SELECT prediction_id, strategy, symbol, submitted_at_utc,
    decision_time_utc, event_emitted_at_utc, exchange_order_id, client_order_id,
    original_decision_id, outcome_status, effective_resolved_provenance, predicted_net FROM research_predictions;
CREATE TABLE staged_spool_order_events(setup, base_sym, decision_epoch, staged_at_utc, disposition,
    mystic_trade_id, exchange_order_id, client_order_id);
"""
TRADING = """
CREATE TABLE live_exchange_fills(
    mystic_trade_id, symbol, decision_id, intent_id, exchange_order_id, client_order_id,
    side, executed_qty REAL, event_ts_submitted, event_ts_exchange, event_ts_recorded
);
CREATE TABLE strategy_order_intents(trade_id, side, client_order_id, engine_id, setup);
CREATE TABLE paper_trades(trade_id, side, mode, engine_id, entry_bar_timestamp, quantity REAL);
CREATE TABLE trade_learning_outcomes(
    event_key, engine_id, setup, written_at_utc, exit_timestamp, net_profit_usd REAL,
    quantity REAL, entry_price REAL, dust_remaining_qty REAL, mode, manual_sell_flag,
    realized_profit_unknown, symbol
);
"""


def _insert(ledger, broker, strategy, n, *, closed=True, partial=False, row=True, late=False, ready=None):
    ident = f"{strategy}-{n}"
    setup = next(k for k, v in SETUP_TO_STRATEGY.items() if v == strategy)
    engine = ENGINE[strategy]
    decision = 1796000000 + n * 3600
    flow = dict.fromkeys(FLOW, n % 11 / 10)
    flow.update(availability="VERIFIED_FINALIZED_BEFORE_DECISION", first_finalized_available_at_utc=decision + 1 if late else decision - 1)
    features = {
        "spool_decision_snapshot": {"input_snapshot": {"frozen_features": dict.fromkeys(BASE, n % 7)}},
        "derivatives_context": dict.fromkeys(("btc_ws_continuous_flow", "follower_ws_continuous_flow"), flow),
    }
    if row:
        ledger.execute(
            "INSERT INTO research_predictions VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,'DIAGNOSTIC_ONLY')",
            (
                ident,
                strategy,
                "ETH",
                decision + 1,
                decision,
                decision + 1,
                json.dumps(features),
                f"buy-{ident}" if closed else None,
                None,
                "reused-id",
                "RESOLVED" if closed else "PENDING",
                "LIVE_EXECUTED" if closed else None,
                0.0,
                0.001,
            ),
        )
    if closed:
        broker.execute(
            "INSERT INTO live_exchange_fills VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (ident, "ETH/USDT", "reused-id", None, f"buy-{ident}", f"client-{ident}", "BUY", 1, decision + 6, decision + 7, decision + 8),
        )
        broker.execute("INSERT INTO strategy_order_intents VALUES (?,?,?,?,?)", (ident, "BUY", f"client-{ident}", engine, setup))
        broker.execute("INSERT INTO paper_trades VALUES (?,?,?,?,?,?)", (ident, "BUY", "live", engine, decision - 60, 1))
        sold = 0.5 if partial else 1
        broker.execute(
            "INSERT INTO live_exchange_fills VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (ident, "ETH/USDT", "reused-id", None, f"sell-{ident}", None, "SELL", sold, decision + 90, decision + 91, decision + 93),
        )
        broker.execute(
            "INSERT INTO trade_learning_outcomes VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (f"live-close:sell-{ident}", engine, setup, ready or decision + 95, decision + 94, (n % 7) - 3, sold, 100, 0, "live", 0, 0, "ETH/USDT"),
        )
    return decision


def test_collect_refit_persist_then_validate_on_later_broker_outcome(tmp_path):
    ledger_path, broker_path, state = (tmp_path / name for name in ("predictions.db", "broker.db", "cycle.db"))
    with closing(sqlite3.connect(ledger_path)) as ledger, closing(sqlite3.connect(broker_path)) as broker:
        ledger.executescript(LEDGER)
        broker.executescript(TRADING)
        for n in range(26):
            _insert(ledger, broker, "DAY", n, late=n == 0)
        _insert(ledger, broker, "DAY", 26, partial=True)
        _insert(ledger, broker, "SCALP_CAP", 26)
        broker.execute("UPDATE live_exchange_fills SET event_ts_submitted=NULL WHERE mystic_trade_id='SCALP_CAP-26' AND side='BUY'")
        _insert(ledger, broker, "SCALP_LAG", 26)
        opportunity = _insert(ledger, broker, "DAY", 27, closed=False)
        ledger.commit()
        broker.commit()

        first = run_adaptive_cycle(broker_path, ledger_path, state, now=opportunity + 2)
        assert first["DAY_V2"]["DAY"]["broker_labels"] == 26
        assert first["DAY_V2"]["DAY"]["predictions"]["ohlcv"]["historical_reconstruction"]["n"] == 25
        assert first["DAY_V2"]["DAY"]["paired_feature_comparison"]["historical_reconstruction"]["ohlcv_on_flow_population"]["n"] == 24
        assert first["SCALP_V2"]["SCALP_CAP"]["broker_labels"] == 1
        assert first["SCALP_V2"]["SCALP_LAG"]["broker_labels"] == 1
        assert first["validated_portfolio_profit_improvement"] is None
        assert run_adaptive_cycle(broker_path, ledger_path, state, now=opportunity + 3)["unchanged"]

        _insert(ledger, broker, "DAY", 27, row=False)
        broker.execute("UPDATE paper_trades SET entry_bar_timestamp=NULL WHERE trade_id='DAY-27'")
        ledger.execute("UPDATE research_predictions SET outcome_status='RESOLVED' WHERE prediction_id='DAY-27'")
        ledger.execute(
            "INSERT INTO staged_spool_order_events VALUES (?,?,?,?,?,?,?,?)",
            ("BTC_LEAD_LAG_CATCHUP", "ETH", opportunity, opportunity + 94, "ORDER_FILLED", "DAY-27", "buy-DAY-27", None),
        )
        ledger.commit()
        broker.commit()
        second = run_adaptive_cycle(broker_path, ledger_path, state, now=opportunity + 100)
        assert second["DAY_V2"]["DAY"]["predictions"]["ohlcv"]["forward_pre_order"]["n"] == 1
        assert second["DAY_V2"]["DAY"]["predictions"]["ohlcv_plus_finalized_flow"]["forward_pre_order"]["n"] == 1
        with closing(sqlite3.connect(state)) as store:
            assert store.execute("SELECT COUNT(*) FROM adaptive_cycles").fetchone()[0] == 2
            ids = store.execute("SELECT training_ids_json FROM adaptive_forecasts WHERE prediction_id='DAY-27' AND arm='ohlcv' AND cohort='forward'").fetchone()[0]
            assert "DAY-26" not in json.loads(ids)
            assert all(p.startswith("DAY-") for p in json.loads(ids))

        # A broker close learned after the prediction cutoff must remain
        # excluded from that historical fit even after the label arrives.
        broker.execute("UPDATE trade_learning_outcomes SET written_at_utc=? WHERE event_key='live-close:sell-DAY-25'", (opportunity + 200,))
        broker.commit()
        corrected = run_adaptive_cycle(broker_path, ledger_path, state, now=opportunity + 201)
        assert corrected["DAY_V2"]["DAY"]["predictions"]["ohlcv_plus_finalized_flow"]["historical_reconstruction"]["n"] == 25
        with closing(sqlite3.connect(state)) as store:
            ids = store.execute("""
                SELECT training_ids_json FROM adaptive_forecasts
                WHERE prediction_id='DAY-27' AND arm='ohlcv_plus_finalized_flow' AND cohort='historical_reconstruction'
                ORDER BY generated_at DESC LIMIT 1
            """).fetchone()[0]
            assert "DAY-25" not in json.loads(ids)


def test_only_exact_venue_residual_allocation_can_complete_partial_lot():
    with closing(sqlite3.connect(":memory:")) as ledger, closing(sqlite3.connect(":memory:")) as broker:
        broker.row_factory = sqlite3.Row
        broker.executescript(TRADING)
        decision = _insert(ledger, broker, "DAY", 0, partial=True, row=False)
        broker.execute("""
            CREATE TABLE external_balance_events(
                venue_ref, asset, event_class, venue_evidence_json, detected_at, venue_time_utc, quantity, source_trade_id, symbol, engine_id
            )
        """)
        proof = json.dumps({"tran_id": "venue", "from_asset": "ETH", "to_asset": "USDT", "operate_time_ms": (decision + 200) * 1000, "amount": 0.6})
        sql = "INSERT INTO external_balance_events VALUES ('venue','ETH','EXTERNAL_BALANCE_CONVERSION',?,?,?,?,?,'ETH/USDT','DAY_V2')"
        assert not _broker_records(broker)[1]
        broker.execute(sql, (proof, decision + 201, decision + 200, 0.5, "DAY-0"))
        actual = _broker_records(broker)[1]["DAY-0"]
        assert actual.residual_conversion_ref == "venue"
        assert actual.ready == decision + 201
        assert actual.cost_basis == 50
        assert actual.net_usd == -3
        broker.execute(sql, (proof, decision + 201, decision + 200, 0.2, "other"))
        assert not _broker_records(broker)[1]


def test_reused_decision_id_is_not_sufficient():
    row = {
        "strategy": "SCALP_LAG",
        "symbol": "ETH",
        "decision_time_utc": 1796000000,
        "original_decision_id": "reused",
        "exchange_order_id": None,
        "client_order_id": None,
    }
    buy = {
        "buy_id": "trade",
        "engine_id": "SCALP_V2",
        "symbol": "ETH-USDT",
        "setup": "BTC_LEAD_LAG_SCALP",
        "decision_id": "reused",
        "event_ts_submitted": 1796000002,
        "entry_bar_timestamp": None,
        "exchange_order_id": "venue",
        "client_order_id": "client",
    }
    assert not _attribute(row, [buy])
    assert _attribute(row | {"exchange_order_id": "venue"}, [buy]) == {"trade"}
    assert not _attribute(row | {"exchange_order_id": "conflict", "client_order_id": "client"}, [buy])


def test_legacy_day_client_alias_requires_independent_consumed_lot():
    decision = 1796000100
    row = {
        "strategy": "DAY",
        "symbol": "XRP",
        "decision_time_utc": decision,
        "original_decision_id": "preview",
        "opportunity_id": "opp",
        "exchange_order_id": None,
        "client_order_id": "a" * 32,
    }
    buy = {
        "buy_id": "lot",
        "engine_id": "DAY_V2",
        "symbol": "XRP/USDT",
        "setup": "BTC_LEAD_LAG_CATCHUP",
        "decision_id": "fill",
        "event_ts_submitted": decision + 1,
        "entry_bar_timestamp": decision - 60,
        "exchange_order_id": "venue",
        "client_order_id": "b" * 32 + "-i",
        "consumed_opportunity": "opp",
    }
    event = {"mystic_trade_id": "lot", "opportunity_id": "opp", "exchange_order_id": None, "client_order_id": "c" * 32}
    assert _attribute(row, [buy], (event,)) == {"lot"}
    assert not _attribute(row, [buy | {"consumed_opportunity": "other"}], (event,))
    assert not _attribute(row, [buy], (event | {"exchange_order_id": "conflict"},))
    assert not _attribute(row, [buy], (event | {"mystic_trade_id": "other"},))
    assert not _attribute(row | {"decision_time_utc": decision - 60}, [buy], (event,))
    assert not _attribute(row | {"client_order_id": "b" * 32 + "-bogus"}, [buy])


def test_sub_step_venue_fee_dust_completes_broker_lot_and_canonical_id_attributes():
    from backend.services.paper_learning_contract import canonical_prediction_id

    decision = 1796001800
    pred_id = canonical_prediction_id("SCALP_LAG", "XRPUSDT", decision)
    with closing(sqlite3.connect(":memory:")) as broker:
        broker.row_factory = sqlite3.Row
        broker.executescript(TRADING + "CREATE TABLE portfolio_engine_positions(trade_id, status, quantity REAL);")
        broker.execute(
            "INSERT INTO live_exchange_fills VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            ("xrp-lot", "XRP/USDT", pred_id, None, "buy-ord-1", "cid-1", "BUY", 100.04326, decision + 2, decision + 3, decision + 4),
        )
        broker.execute("INSERT INTO strategy_order_intents VALUES ('xrp-lot','BUY','cid-1','SCALP_V2','BTC_LEAD_LAG_SCALP')")
        broker.execute("INSERT INTO paper_trades VALUES ('xrp-lot','BUY','live','SCALP_V2',?,100.04326)", (decision - 60,))
        broker.execute(
            "INSERT INTO live_exchange_fills VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            ("xrp-lot", "XRP/USDT", pred_id, None, "sell-ord-1", None, "SELL", 100.0, decision + 120, decision + 121, decision + 122),
        )
        broker.execute(
            "INSERT INTO trade_learning_outcomes VALUES ('live-close:sell-ord-1','SCALP_V2','BTC_LEAD_LAG_SCALP',?,?,1.25,100.0,2.0,0,'live',0,0,'XRP/USDT')",
            (decision + 125, decision + 123),
        )
        buys, outcomes = _broker_records(broker)
        assert "xrp-lot" in outcomes
        assert outcomes["xrp-lot"].residual_conversion_ref == "VENUE_SUB_STEP_FEE_RESIDUAL"
        row = {
            "prediction_id": pred_id,
            "strategy": "SCALP_LAG",
            "symbol": "XRP",
            "decision_time_utc": decision,
            "original_decision_id": pred_id,
            "exchange_order_id": None,
            "client_order_id": None,
        }
        assert _attribute(row, buys) == {"xrp-lot"}
