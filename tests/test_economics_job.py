import json
import sqlite3
import subprocess
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

from backend.services.autonomous_research import economics_job as job
from backend.services.autonomous_research import verified_action_economics as econ

START = datetime(2026, 12, 25, tzinfo=timezone.utc).timestamp()


def _paper(path):
    with sqlite3.connect(path) as db:
        db.executescript("""
            CREATE TABLE paper_forecast_error_log(closed_at REAL, model_digest TEXT);
            CREATE TABLE market_role_trade_outcomes(created_at REAL);
            CREATE TABLE paper_counterfactual_outcomes(available_at REAL, price_basis TEXT, execution_revision INTEGER);
            CREATE TABLE paper_account(id INTEGER, principal REAL);
            CREATE TABLE paper_trades(id INTEGER, opportunity TEXT,side TEXT,engine_id TEXT,symbol TEXT,quantity REAL,price REAL,fee REAL,filled REAL,exit_reason TEXT,
              mode TEXT,is_synthetic INTEGER,counts_toward_realized INTEGER);
            INSERT INTO paper_account VALUES(1, 957.98);
        """)
    return path


def _report(now):
    head = {"eligible": 0, "scored": 0, "metrics": {"calibrated": {"net_opportunity_bps": None}}}
    return {
        "as_of": job._iso(now),
        "prospective_since": job.PROSPECTIVE_SINCE,
        "authority_changed": False,
        "promotion_supported": False,
        "early_sell_followthrough": {
            "promotion_supported": False,
            "authority_changed": False,
            "per_engine": {
                engine: {cohort: {"observed": 0, "complete_sampled_paths": 0, "terminal_only": 0, "mean_incremental_net_bps": None} for cohort in ("development", "prospective")}
                for engine in econ.ENGINES
            },
        },
        "prospective_per_engine": {engine: dict.fromkeys(("BUY_actual", "BUY_unfilled", "BUY_unfilled_receipt_qualified", "HOLD"), head) for engine in econ.ENGINES},
    }


def test_durable_report_only_new_evidence_after_cadence(tmp_path, monkeypatch):
    paper = _paper(tmp_path / "paper.db")
    report = tmp_path / "logs" / "research" / "report.json"
    calls = []

    def run(args, **kwargs):
        calls.append((args, kwargs))
        now = datetime.fromisoformat(args[args.index("--as-of") + 1]).timestamp()
        return SimpleNamespace(stdout=json.dumps(_report(now)))

    monkeypatch.setattr(job.subprocess, "run", run)
    monkeypatch.setenv("SECRET_TEST_TOKEN", "sensitive")
    assert job.run_due(paper, paper, report, START)["status"] == "completed"
    assert job.run_due(paper, paper, report, START + 1)["status"] == "not_due"
    later = START + job.REPORT_INTERVAL_SEC + 1
    assert job.run_due(paper, paper, report, later)["status"] == "unchanged"
    with sqlite3.connect(paper) as db:
        db.execute("INSERT INTO market_role_trade_outcomes VALUES(?)", (later,))
    assert job.run_due(paper, paper, report, later)["status"] == "completed"
    assert len(calls) == 2
    args, options = calls[-1]
    assert args[:3] == ["nice", "-n", "10"]
    assert "SECRET_TEST_TOKEN" not in options["env"]
    assert options["timeout"] == job.EVALUATOR_TIMEOUT_SEC
    assert options["env"]["OPENBLAS_NUM_THREADS"] == "1"
    assert json.loads(report.read_text())["promotion_supported"] is False


@pytest.mark.parametrize("failure", ["timeout", "invalid", "authority", "missing_head"])
def test_failure_keeps_previous_report_and_can_retry(tmp_path, monkeypatch, failure):
    paper = _paper(tmp_path / "paper.db")
    report = tmp_path / "report.json"
    monkeypatch.setattr(job.subprocess, "run", lambda *_a, **_kw: SimpleNamespace(stdout=json.dumps(_report(START))))
    job.run_due(paper, paper, report, START)
    before = report.read_bytes()
    later = START + job.REPORT_INTERVAL_SEC + 1
    with sqlite3.connect(paper) as db:
        db.execute("INSERT INTO paper_forecast_error_log VALUES(?,?)", (later, "x"))

    def fail(*a, **kw):
        if failure == "timeout":
            raise subprocess.TimeoutExpired("evaluator", 1)
        r = _report(later)
        if failure == "authority":
            r["authority_changed"] = True
        elif failure == "missing_head":
            del r["prospective_per_engine"]["DAY_V2"]["HOLD"]
        elif failure == "invalid":
            return SimpleNamespace(stdout="bad json")
        return SimpleNamespace(stdout=json.dumps(r))

    monkeypatch.setattr(job.subprocess, "run", fail)
    with pytest.raises((ValueError, subprocess.TimeoutExpired)):
        job.run_due(paper, paper, report, later)
    assert report.read_bytes() == before
    monkeypatch.setattr(job.subprocess, "run", lambda *_a, **_kw: SimpleNamespace(stdout=json.dumps(_report(later))))
    assert job.run_due(paper, paper, report, later)["status"] == "completed"


def _row(i, decision, available=None):
    return {
        "id": str(i),
        "symbol": "BTCUSDT",
        "engine": "DAY_V2",
        "decision": decision,
        "label": decision + 10,
        "available": decision + 11 if available is None else available,
        "target": 0.01 if i % 2 else -0.01,
        "incumbent": 0.001,
        "base": 0.0,
        "features": [float(i % 3), 1.0],
        "entry": decision,
        "exit": decision + 10,
        "cost": 10.0,
        "proceeds": 10.1,
    }


def test_forward_training_clock_stable_and_only_post_freeze_scored(tmp_path, monkeypatch):
    paper = _paper(tmp_path / "paper.db")
    prior = [_row(i, START - 2 * 86400 + (i // 12) * 86400 + (i % 12) * 60) for i in range(24)]
    # It would be available at the first eligible observation but not at midnight.
    prior.append(_row(30, START - 60, START + 5))
    early = _row(35, START + 10)
    fresh = _row(36, START + 100)
    rows = [*prior, early, fresh]
    full, fixed = econ.walk_forward(rows, fixed_day_start=True)
    assert full["max_prior_nonoverlap"] == 24
    before_prediction = next(r["calibrated"] for r in fixed if r["id"] == "36")
    _, later_only = econ.walk_forward([*prior, fresh], fixed_day_start=True)
    assert later_only[-1]["calibrated"] == pytest.approx(before_prediction)
    cohorts = {engine: {h: rows if h == "BUY_actual" and engine == "DAY_V2" else [] for h in ("BUY_actual", "BUY_unfilled", "BUY_unfilled_receipt_qualified", "HOLD")} for engine in econ.ENGINES}
    monkeypatch.setattr(econ, "collect", lambda *_: (cohorts, {}))
    report = econ.evaluate(paper, paper, START + 200, START + 50)
    forward = report["prospective_per_engine"]["DAY_V2"]["BUY_actual"]
    assert forward["eligible"] == forward["scored"] == 1
    assert report["prospective_observed_entry_cohort_account"]["always"]["entries"] == 1
    assert report["per_engine"]["DAY_V2"]["BUY_actual"]["scored"] == 2
    assert report["promotion_supported"] is False
    assert report["authority_changed"] is False


def test_learning_scheduler_does_not_depend_on_event_loop():
    # The existing trainer has synchronous model fits on its asyncio loop.
    # Verify the entry point is a distinct daemon thread, not a task on that loop.
    import ast
    from pathlib import Path

    tree = ast.parse((Path(__file__).resolve().parents[1] / "start_ai_learning.py").read_text())
    loop = next(node for node in tree.body if getattr(node, "name", None) == "_verified_action_economics_loop")
    assert isinstance(loop, ast.FunctionDef)
    assert not any(isinstance(n, ast.Await) for n in ast.walk(loop))
    startup = next(node for node in tree.body if getattr(node, "name", None) == "main")
    thread = next(n for n in ast.walk(startup) if isinstance(n, ast.Call) and any(kw.arg == "target" and isinstance(kw.value, ast.Name) and kw.value.id == loop.name for kw in n.keywords))
    assert isinstance(thread.func, ast.Attribute) and thread.func.attr == "Thread"
    assert any(kw.arg == "daemon" and isinstance(kw.value, ast.Constant) and kw.value.value is True for kw in thread.keywords)
