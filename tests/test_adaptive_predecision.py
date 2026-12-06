import json
import sqlite3
from contextlib import closing

from backend.research import adaptive_predecision as pre
from backend.research.prospective_collector import _iso_utc
from backend.research.prospective_ledger import connect, prediction_id, resolve, submit


def _market(tmp_path):
    broker, ledger, state = (tmp_path / name for name in ("broker.db", "ledger.db", "state.db"))
    with closing(sqlite3.connect(broker)) as db:
        db.execute("CREATE TABLE feature_ohlcv(symbol,interval,ts,open,high,low,close,volume)")
    return broker, ledger, state


def _patch_bars(monkeypatch, until):
    def load(_db, *, since_epoch, until_epoch):
        assert until_epoch == until
        assert since_epoch < until_epoch
        return "prior closed bars"

    def extract(bars, symbol, bar_open):
        assert bars == "prior closed bars"
        assert bar_open == until
        return dict.fromkeys(pre.BASE, float(len(symbol)))

    monkeypatch.setattr(pre, "_load_bars", load)
    monkeypatch.setattr(pre, "_extract_feature_dict", extract)


def test_issues_only_for_independently_trained_setup_and_survives_restart(tmp_path, monkeypatch):
    paths = _market(tmp_path)
    closed = 1796000100
    _patch_bars(monkeypatch, closed - 60)
    train = [("day-0", [0.0] * len(pre.BASE), 0.001)]
    monkeypatch.setattr(pre, "_training", lambda *_: {"DAY": train, "SCALP_LAG": [], "SCALP_CAP": []})
    result = pre.issue_predecision(*paths, clock=lambda: closed + 2)
    assert result["inputs"] == 12
    assert result["issued"] == 12
    assert pre.issue_predecision(*paths, clock=lambda: closed + 10)["inputs"] == 0
    with closing(sqlite3.connect(paths[-1])) as db:
        rows = [{"prediction_id": strategy, "strategy": strategy, "symbol": "BTC-USDT", "decision_time_utc": _iso_utc(closed + 60)} for strategy in pre.ENGINE]
        assert set(pre.predecision_scores(db, rows)) == {"DAY"}
        assert pre.predecision_scores(db, rows)["DAY"][0] == closed + 2
        assert db.execute("SELECT COUNT(*) FROM adaptive_predecision").fetchone()[0] == 12
        models = dict(db.execute("SELECT strategy,model_json FROM adaptive_predecision WHERE symbol='BTC'"))
        assert json.loads(models["DAY"])["n"] == 1
        assert json.loads(models["SCALP_CAP"])["n"] == 0
        assert json.loads(models["DAY"])["predictive_sd"] > 0


def test_late_commit_is_not_sealed_or_backdated(tmp_path, monkeypatch):
    paths = _market(tmp_path)
    closed = 1796000100
    _patch_bars(monkeypatch, closed - 60)
    monkeypatch.setattr(pre, "_training", lambda *_: {strategy: [("one", [1.0] * len(pre.BASE), 0.01)] for strategy in pre.ENGINE})
    ticks = iter([closed + 2] * 13 + [closed + 60])
    assert pre.issue_predecision(*paths, clock=lambda: next(ticks))["issued"] == 0
    with closing(sqlite3.connect(paths[-1])) as db:
        assert db.execute("SELECT COUNT(*) FROM adaptive_predecision WHERE observed_committed_at IS NOT NULL").fetchone()[0] == 0


def test_training_does_not_use_late_historical_capture_or_incomplete_close(tmp_path):
    _, ledger, state = _market(tmp_path)
    decision = 1796000160
    with closing(sqlite3.connect(ledger)) as db, db:
        db.execute("CREATE TABLE research_predictions(prediction_id,strategy,symbol,decision_time_utc,submitted_at_utc,event_emitted_at_utc,features_json,authority)")
        frozen = json.dumps({"spool_decision_snapshot": {"input_snapshot": {"frozen_features": dict.fromkeys(pre.BASE, 1)}}})
        for symbol, seen in (("ETH", decision - 1), ("SOL", decision + 1), ("XRP", decision - 1)):
            db.execute(
                "INSERT INTO research_predictions VALUES (?,?,?,?,?,?,?,?)", (symbol + "prev", "DAY", symbol, _iso_utc(decision - 60), _iso_utc(seen), _iso_utc(seen - 1), frozen, "DIAGNOSTIC_ONLY")
            )
            db.execute("INSERT INTO research_predictions VALUES (?,?,?,?,?,?,?,?)", (symbol, "DAY", symbol, _iso_utc(decision), _iso_utc(decision + 3), None, None, "DIAGNOSTIC_ONLY"))
    with closing(sqlite3.connect(state)) as db:
        db.executescript(pre.SCHEMA)
        db.executescript("CREATE TABLE adaptive_cycles(id,observed_at,version); CREATE TABLE adaptive_attributions(cycle_id,prediction_id,broker_outcome_json,status);")
        db.execute("INSERT INTO adaptive_cycles VALUES (1,?,?)", (decision + 100, pre.VERSION))
        outcome = json.dumps({"submit": decision + 2, "filled": decision + 3, "ready": decision + 80, "cost_basis": 100, "net_usd": 2})
        for pid, status in (("ETH", "BROKER_RECONCILED"), ("SOL", "BROKER_RECONCILED"), ("XRP", "AWAITING_VERIFIED_CLOSE")):
            db.execute("INSERT INTO adaptive_attributions VALUES (1,?,?,?)", (pid, outcome, status))
        assert [x[0] for x in pre._training(db, ledger, decision + 101)["DAY"]] == ["ETH"]
        assert not pre._training(db, ledger, decision + 100)


def test_forward_forecasts_resolve_and_learn_separately_after_restart(tmp_path, monkeypatch):
    broker, ledger, state = paths = _market(tmp_path)
    closed = 1796000100
    decision = closed + 60
    _patch_bars(monkeypatch, closed - 60)
    assert pre.issue_predecision(*paths, clock=lambda: closed + 3)["issued"] == 12

    def candidate(db, strategy, symbol, at):
        submit(
            db,
            {
                "strategy": strategy,
                "symbol": symbol,
                "model_version": pre.MODEL_VERSION,
                "decision_time_utc": _iso_utc(at),
                "submitted_at_utc": _iso_utc(at + 1),
                "feature_asof_utc": _iso_utc(at - 60),
                "feature_availability": "TEST",
                "execution_provenance": "TEST",
                "population": "TEST",
            },
        )
        return prediction_id(pre.MODEL_VERSION, strategy, symbol, _iso_utc(at))

    with closing(connect(ledger)) as db:
        day = candidate(db, "DAY", "ETH", decision)
        proxy = candidate(db, "SCALP_CAP", "SOL", decision)
        overlap = candidate(db, "SCALP_CAP", "XRP", decision)
        waiting = candidate(db, "SCALP_LAG", "XRP", decision)
        for key in (proxy, overlap, waiting):
            resolve(
                db,
                key,
                {
                    "outcome_time_utc": _iso_utc(decision + 30),
                    "realized_net": 0.015,
                    "resolved_execution_provenance": pre.UNFUNDED,
                },
            )
    with closing(sqlite3.connect(state)) as db, db:
        db.executescript("""
            CREATE TABLE adaptive_cycles(id,observed_at,version);
            CREATE TABLE adaptive_attributions(cycle_id,prediction_id,broker_outcome_json,status);
            CREATE TABLE verified_replay_results(evidence_digest TEXT PRIMARY KEY, created_at REAL NOT NULL, results_json TEXT NOT NULL);
        """)
        db.execute("INSERT INTO adaptive_cycles VALUES (1,?,?)", (decision + 50, pre.VERSION))
        outcome = {"submit": decision + 2, "filled": decision + 3, "ready": decision + 40, "cost_basis": 100, "net_usd": 1.5}
        db.execute("INSERT INTO adaptive_attributions VALUES (1,?,?,'BROKER_RECONCILED')", (day, json.dumps(outcome)))
        db.execute("INSERT INTO adaptive_attributions VALUES (1,?,NULL,'AWAITING_VERIFIED_CLOSE')", (waiting,))
        db.execute(
            "INSERT INTO verified_replay_results VALUES ('sim',?,?)",
            (
                decision + 51,
                json.dumps({"complete_simulated_outcomes": [{"prediction_id": proxy, "closed_at": decision + 30, "net_return": -0.003}]}),
            ),
        )

    _patch_bars(monkeypatch, decision)
    next_cycle = pre.issue_predecision(*paths, clock=lambda: decision + 62)
    assert next_cycle["training_counts"] == {"DAY": 1, "SCALP_CAP": 0, "SCALP_LAG": 0}
    assert next_cycle["unfunded_training_counts"] == {"DAY": 0, "SCALP_CAP": 1, "SCALP_LAG": 0}
    assert next_cycle["depth_simulation_training_counts"] == {"DAY": 0, "SCALP_CAP": 1, "SCALP_LAG": 0}
    assert next_cycle["unfunded_audit"]["SCALP_CAP"]["overlap"] == 1
    assert next_cycle["forward_outcome_comparisons"]["DAY"][pre.BROKER]["broker_net_usd"] == 1.5
    assert pre.UNFUNDED in next_cycle["forward_outcome_comparisons"]["SCALP_CAP"]
    assert "SCALP_LAG" not in next_cycle["forward_outcome_comparisons"]
    assert pre.issue_predecision(broker, ledger, state, clock=lambda: decision + 64)["inputs"] == 0
    with closing(sqlite3.connect(state)) as db:
        original, updated = db.execute("SELECT estimate FROM adaptive_predecision WHERE strategy='DAY' AND symbol='ETH' ORDER BY decision_at").fetchall()
        assert 0 < updated[0] < outcome["net_usd"] / outcome["cost_basis"]
        assert original[0] == 0
        assert db.execute("SELECT COUNT(*) FROM adaptive_forward_resolutions WHERE provenance=?", (pre.BROKER,)).fetchone()[0] == 1


def test_paper_exec_trains_only_sealed_and_fully_reconciled_lots(tmp_path, monkeypatch):
    from backend.services.verified_alpha_signals import DAY_PAPER_BTC_SETUP

    paths = _market(tmp_path)
    _, _, state = paths
    paper = tmp_path / "verified_paper_execution.db"
    decision = 1796000160
    schema = """
        CREATE TABLE paper_decisions(opportunity,engine_id,symbol,setup,decision_at,observed_at,result);
        CREATE TABLE paper_positions(opportunity);
        CREATE TABLE paper_trades(id INTEGER PRIMARY KEY,side,quantity,price,fee,submitted,filled,pnl,engine_id,symbol,setup,mode,opportunity);
    """
    setup = "BTC_LEAD_LAG_CATCHUP"

    def buy(db, opportunity, symbol, at, strategy_setup=setup):
        db.execute("INSERT INTO paper_decisions VALUES (?,'DAY_V2',?,?,?,?, 'PAPER_FILLED')", (opportunity, symbol, strategy_setup, at, at + 1))
        db.execute("INSERT INTO paper_trades VALUES (NULL,'BUY',1,100,.02,?,?,NULL,'DAY_V2',?,?, 'paper',?)", (at + 2, at + 3, symbol, strategy_setup, opportunity))

    def sell(db, opportunity, symbol, at, quantity, strategy_setup=setup, price=102):
        db.execute(
            "INSERT INTO paper_trades VALUES (NULL,'SELL',?,?,?,?,?,?,'DAY_V2',?,?, 'paper',?)",
            (quantity, price, 0.02 * quantity, at + 4, at + 5, (price - 100 - 0.04) * quantity, symbol, strategy_setup, opportunity),
        )

    _patch_bars(monkeypatch, decision - 120)
    assert pre.issue_predecision(*paths, clock=lambda: decision - 58)["issued"] == 12
    with closing(sqlite3.connect(paper)) as db, db:
        db.executescript(schema)
        buy(db, "eth-first", "ETHUSDT", decision)
        sell(db, "eth-first", "ETHUSDT", decision, 0.5)
        sell(db, "eth-first", "ETHUSDT", decision + 1, 0.5)
        buy(db, "sol-residual", "SOLUSDT", decision)
        sell(db, "sol-residual", "SOLUSDT", decision, 0.5)
        db.execute("INSERT INTO paper_positions VALUES ('sol-residual')")
        buy(db, "xrp-no-forecast", "XRPUSDT", decision - 60)
        sell(db, "xrp-no-forecast", "XRPUSDT", decision - 60, 1)

    _patch_bars(monkeypatch, decision - 60)
    update = pre.issue_predecision(*paths, clock=lambda: decision + 10)
    assert update["paper_training_counts"] == {"DAY": 1, "SCALP_CAP": 0, "SCALP_LAG": 0, "DAY_BTC_IMPULSE": 0, "SCALP_BTC_CAP": 0}
    assert update["training_counts"] == {"DAY": 0, "SCALP_CAP": 0, "SCALP_LAG": 0}
    assert update["paper_forward_comparison"]["DAY"]["awaiting_full_close"] == 1
    assert update["paper_forward_comparison"]["DAY"]["no_causal_forecast"] == 1
    assert update["paper_forward_comparison"]["DAY"]["resolved_learned_forecasts"] == 0
    with closing(sqlite3.connect(paper)) as db, db:
        buy(db, "btc-loss", "BTCUSDT", decision + 60, DAY_PAPER_BTC_SETUP)
        sell(db, "btc-loss", "BTCUSDT", decision + 60, 1, DAY_PAPER_BTC_SETUP, price=99)
        buy(db, "eth-next", "ETHUSDT", decision + 60)
        sell(db, "eth-next", "ETHUSDT", decision + 60, 1)
        sell(db, "sol-residual", "SOLUSDT", decision + 60, 0.5)
        db.execute("DELETE FROM paper_positions WHERE opportunity='sol-residual'")

    _patch_bars(monkeypatch, decision)
    repeat = pre.issue_predecision(*paths, clock=lambda: decision + 66)
    assert repeat["paper_training_counts"]["DAY"] == 3
    assert repeat["paper_training_counts"]["DAY_BTC_IMPULSE"] == 1
    assert repeat["paper_training_counts"]["SCALP_BTC_CAP"] == 0
    assert repeat["paper_forward_comparison"]["DAY_BTC_IMPULSE"]["matched_paper_book_net_usd"] < 0
    assert repeat["paper_forward_comparison"]["DAY"]["resolved_learned_forecasts"] == 1
    assert repeat["paper_forward_comparison"]["DAY"]["adaptive_mae_bps"] is not None
    assert repeat["paper_incremental_profitability"] is None
    assert pre.issue_predecision(*paths, clock=lambda: decision + 67)["inputs"] == 0
    with closing(sqlite3.connect(state)) as db:
        models = [json.loads(row[0]) for row in db.execute("SELECT model_json FROM adaptive_predecision WHERE strategy='DAY' AND symbol='ETH' ORDER BY decision_at")]
        assert [m[pre.PAPER]["n"] for m in models] == [0, 1, 3]
        assert models[1][pre.PAPER]["training_ids"] == ["eth-first"]
        assert all(m["n"] == 0 for m in models)
        btc_model = json.loads(db.execute("SELECT model_json FROM adaptive_predecision WHERE strategy='DAY_BTC_IMPULSE' ORDER BY decision_at DESC LIMIT 1").fetchone()[0])
        assert btc_model[pre.PAPER]["training_ids"] == ["btc-loss"]
        assert btc_model[pre.PAPER]["estimate"] < 0
        assert db.execute("SELECT count(*) FROM adaptive_forward_resolutions WHERE provenance=?", (pre.PAPER,)).fetchone()[0] == 4


def test_separated_broker_outcome_learning_and_economic_cohort_isolation(tmp_path):
    broker, ledger, state = tmp_path / "broker.db", tmp_path / "ledger.db", tmp_path / "state.db"
    base_ts = 1796260200  # Dec 3 window
    from datetime import datetime, timezone

    def iso(ts: int) -> str:
        return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S.000000")

    with closing(sqlite3.connect(broker)) as db, db:
        db.executescript("""
            CREATE TABLE feature_ohlcv(symbol,interval,ts,open,high,low,close,volume);
            CREATE TABLE live_exchange_fills(
                mystic_trade_id,symbol,decision_id,intent_id,exchange_order_id,
                client_order_id,side,executed_qty REAL,event_ts_submitted,
                event_ts_exchange,event_ts_recorded
            );
            CREATE TABLE strategy_order_intents(trade_id,side,client_order_id,engine_id,setup);
            CREATE TABLE paper_trades(trade_id,side,mode,engine_id,entry_bar_timestamp,quantity REAL);
            CREATE TABLE trade_learning_outcomes(
                event_key,engine_id,setup,written_at_utc,exit_timestamp,
                net_profit_usd REAL,quantity REAL,entry_price REAL,
                dust_remaining_qty REAL,mode,manual_sell_flag,realized_profit_unknown,symbol
            );
        """)
        for sym, px0 in (("BTC-USDT", 90000.0), ("ETH-USDT", 3000.0), ("SOL-USDT", 180.0), ("XRP-USDT", 2.0)):
            for i in range(115):
                t = base_ts - (95 - i) * 60
                px = px0 * (1.0 + 0.0002 * i)
                db.execute("INSERT INTO feature_ohlcv VALUES (?,?,?, ?,?,?,?, ?)", (sym, "1m", iso(t), px, px * 1.001, px * 0.999, px, 10.0))
            for h in range(32):
                th = (base_ts // 3600) * 3600 - (32 - h) * 3600
                px = px0 * (1.0 + 0.001 * h)
                db.execute("INSERT INTO feature_ohlcv VALUES (?,?,?, ?,?,?,?, ?)", (sym, "1h", iso(th), px, px * 1.003, px * 0.997, px, 500.0))
        # Broker trade with unlinked legacy UUID decision_id (no research_predictions row fabricated!)
        db.execute("INSERT INTO live_exchange_fills VALUES ('dec3-buy-1','ETH/USDT','legacy-random-uuid',NULL,'ex-buy-1','cli-1','BUY',0.1,?,?,?)", (base_ts + 5, base_ts + 6, base_ts + 7))
        db.execute("INSERT INTO strategy_order_intents VALUES ('dec3-buy-1','BUY','cli-1','DAY_V2','BTC_LEAD_LAG_CATCHUP')")
        db.execute("INSERT INTO paper_trades VALUES ('dec3-buy-1','BUY','live','DAY_V2',?,0.1)", (base_ts - 60,))
        db.execute("INSERT INTO live_exchange_fills VALUES ('dec3-buy-1','ETH/USDT','legacy-random-uuid',NULL,'ex-sell-1',NULL,'SELL',0.1,?,?,?)", (base_ts + 600, base_ts + 601, base_ts + 602))
        db.execute("INSERT INTO trade_learning_outcomes VALUES ('live-close:ex-sell-1','DAY_V2','BTC_LEAD_LAG_CATCHUP',?,?,2.40,0.1,3000.0,0,'live',0,0,'ETH/USDT')", (base_ts + 605, base_ts + 603))

    report = pre.issue_predecision(broker, ledger, state, clock=lambda: base_ts + 662)
    # Separated contract: pre-decision forecast training stays 0 while broker outcome learning incorporates the trade!
    assert report["training_counts"]["DAY"] == 0
    assert report["broker_outcome_learning"]["total_incorporated"] == 1
    assert report["broker_outcome_learning"]["by_strategy"]["DAY"]["completed_outcomes"] == 1
    assert report["broker_outcome_learning"]["by_strategy"]["DAY"]["with_mtf_context"] == 1
    assert not ledger.exists()  # Zero fabricated historical predictions!

    # Restart persistence check
    report2 = pre.issue_predecision(broker, ledger, state, clock=lambda: base_ts + 722)
    assert report2["broker_outcome_learning"]["total_incorporated"] == 1
    with closing(sqlite3.connect(state)) as db, db:
        cohorts = {r[0] for r in db.execute("SELECT DISTINCT cohort FROM economic_context_evaluations")}
        assert cohorts == {"broker", "paper", "counterfactual"}
        row = json.loads(db.execute("SELECT model_json FROM adaptive_predecision WHERE strategy='DAY' AND symbol='ETH' ORDER BY decision_at DESC LIMIT 1").fetchone()[0])
        assert row["BROKER_OUTCOME_LEARNING"]["training_ids"] == ["dec3-buy-1"]
        assert "mtf_context" in row
        # Insert a legacy pre-MTF sealed forecast + closed paper trade and verify causal MTF recovery populates paper econ evaluation
        legacy_dec = base_ts + 420
        p_init = json.dumps({pre.PAPER: {"n": 0, "training_ids": [], "estimate": 0.0}})
        for ldec in (legacy_dec, legacy_dec + 60):
            db.execute(
                "INSERT INTO adaptive_predecision VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                (pre.SPEC, "DAY", "ETH", ldec, ldec - 60, ldec - 20, ldec - 10, json.dumps([0.0] * len(pre.BASE)), 0.0, p_init, "[]", "d0"),
            )
    paper_db = broker.with_name("verified_paper_execution.db")
    with closing(sqlite3.connect(paper_db)) as pdb, pdb:
        pdb.executescript("""
            CREATE TABLE paper_positions(opportunity PRIMARY KEY, dust INT, quantity REAL, exit_reason TEXT);
            CREATE TABLE paper_decisions(opportunity PRIMARY KEY, engine_id, symbol, setup, decision_at REAL, observed_at REAL, result);
            CREATE TABLE paper_trades(
                id INTEGER PRIMARY KEY, side, quantity REAL, price REAL, fee REAL,
                submitted REAL, filled REAL, pnl REAL, engine_id, symbol, setup, mode, opportunity
            );
        """)
        t_sql = (
            "INSERT INTO paper_trades(side,quantity,price,fee,submitted,filled,pnl,engine_id,symbol,setup,mode,opportunity) VALUES (?,?,?,?,?,?,?,'DAY_V2','ETHUSDT','BTC_LEAD_LAG_CATCHUP','paper',?)"
        )
        for idx, ldec in enumerate((legacy_dec, legacy_dec + 60), start=1):
            opp = f"p-opp-{idx}"
            pdb.execute("INSERT INTO paper_decisions VALUES (?,'DAY_V2','ETHUSDT','BTC_LEAD_LAG_CATCHUP',?,?, 'PAPER_FILLED')", (opp, ldec, ldec + 1))
            pdb.execute(t_sql, ("BUY", 1.0, 100.0, 0.02, ldec + 1, ldec + 2, None, opp))
            pdb.execute(t_sql, ("SELL", 1.0, 101.0, 0.02, ldec + 30, ldec + 31, 0.96, opp))
    report3 = pre.issue_predecision(broker, ledger, state, clock=lambda: base_ts + 782)
    assert report3["economic_context_evaluation"]["paper"]["DAY_V2"]["evaluated"] == 1
    assert report3["economic_context_evaluation"]["paper"]["DAY_V2"]["by_mtf_state_bps"]
    assert report3["economic_context_evaluation"]["paper"]["DAY_V2"]["authority_status"] == "ACTIVE_PAPER"
    assert report3["economic_context_evaluation"]["paper"]["SCALP_V2"]["authority_status"] == "ACTIVE_PAPER"
    with closing(sqlite3.connect(state)) as db:
        auths = {r[0] for r in db.execute("SELECT authority_status FROM economic_context_evaluations WHERE cohort='paper'")}
        assert auths == {"ACTIVE_PAPER"}
        latest_day = json.loads(db.execute("SELECT model_json FROM adaptive_predecision WHERE strategy='DAY' AND symbol='ETH' ORDER BY decision_at DESC LIMIT 1").fetchone()[0])
        assert latest_day[pre.PAPER]["economic_authority"] == "ACTIVE_PAPER"
        assert latest_day[pre.PAPER]["active_arm"] in {"mtf_integrated", "mtf_engine_pooled"}
