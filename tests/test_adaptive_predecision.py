import json
import sqlite3
from contextlib import closing

from backend.research import adaptive_predecision as pre
from backend.research.prospective_collector import _iso_utc
from backend.research.prospective_ledger import FROZEN_SPEC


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
    train = [(f"day-{n}", [float(n)] * len(pre.BASE), n * 0.0001) for n in range(int(FROZEN_SPEC["min_train"]))]
    monkeypatch.setattr(pre, "_training", lambda *_: {"DAY": train, "SCALP_LAG": [], "SCALP_CAP": []})
    result = pre.issue_predecision(*paths, clock=lambda: closed + 2)
    assert result["inputs"] == 12
    assert result["issued"] == 4
    assert pre.issue_predecision(*paths, clock=lambda: closed + 10)["inputs"] == 0
    with closing(sqlite3.connect(paths[-1])) as db:
        rows = [{"prediction_id": strategy, "strategy": strategy, "symbol": "BTC-USDT", "decision_time_utc": _iso_utc(closed + 60)} for strategy in pre.ENGINE]
        assert set(pre.predecision_scores(db, rows)) == {"DAY"}
        assert pre.predecision_scores(db, rows)["DAY"][0] == closed + 2
        assert db.execute("SELECT COUNT(*) FROM adaptive_predecision").fetchone()[0] == 12


def test_late_commit_is_not_sealed_or_backdated(tmp_path, monkeypatch):
    paths = _market(tmp_path)
    closed = 1796000100
    _patch_bars(monkeypatch, closed - 60)
    n = int(FROZEN_SPEC["min_train"])
    monkeypatch.setattr(pre, "_training", lambda *_: {strategy: [(str(i), [1.0] * len(pre.BASE), 0.01) for i in range(n)] for strategy in pre.ENGINE})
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
