"""Read-only paper intelligence research helpers."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from scripts.research.paper_intelligence_attribution import (
    reconstruct_components,
    run_research,
    spearman,
)


def test_reconstruct_components_recovers_mtf_residual() -> None:
    ctx = {
        "posterior_estimate": -0.0004,
        "role_learned_adjustment": -0.0002,
        "regime_adjustment": 0.0,
        "counterfactual_adjustment": -0.0003,
        "continuation_rank_pull": 0.0,
        "expected_net": 0.0025,
        "live_context_adjustment": 0.02,
    }
    got = reconstruct_components(ctx)
    assert got["mtf_live_adjustment"] == pytest.approx(0.0034)
    assert got["expected_net"] == pytest.approx(0.0025)


def test_spearman_detects_inverse_rank() -> None:
    assert spearman([1.0, 2.0, 3.0, 4.0], [4.0, 3.0, 2.0, 1.0]) == pytest.approx(-1.0)


def _seed(paper: Path, market: Path) -> None:
    with sqlite3.connect(paper) as db:
        db.executescript(
            """
            CREATE TABLE paper_trades(
                id INTEGER PRIMARY KEY, engine_id TEXT, symbol TEXT, setup TEXT, side TEXT,
                quantity REAL, price REAL, fee REAL, timestamp TEXT, submitted REAL, filled REAL,
                opportunity TEXT, exit_reason TEXT, pnl REAL, code_sha TEXT
            );
            CREATE TABLE paper_execution_chain(opportunity TEXT, entry_context_json TEXT, decision_at REAL);
            CREATE TABLE paper_forecast_error_log(
                opportunity TEXT, predicted_net REAL, realized_net REAL, mfe_pct REAL, mae_pct REAL, hold_seconds REAL
            );
            CREATE TABLE paper_position_decisions(
                opportunity TEXT, evaluated_at REAL, action TEXT, reason TEXT, unrealized_net REAL, continuation_net REAL
            );
            """
        )
        ctx = {
            "posterior_estimate": -0.001,
            "role_learned_adjustment": -0.0002,
            "regime_adjustment": 0.0,
            "counterfactual_adjustment": -0.0003,
            "continuation_rank_pull": 0.0,
            "expected_net": 0.0020,
            "live_context_adjustment": 0.02,
            "mtf_state": "sustained_uptrend",
            "continuation_state": "trend_continuation",
            "rebound_quality_score": 0.4,
            "htf_trend_score": 0.2,
            "broad_selling_pressure": 0.1,
            "trend_efficiency_4h": 0.3,
            "rs_short_1h": 0.001,
        }
        db.execute("INSERT INTO paper_trades VALUES (1,'DAY_V2','ETHUSDT','STRUCTURED_PULLBACK_RECLAIM','BUY',0.1,100,0.02,'2026-12-26T10:00:00+00:00',1000,1000,'OPP1',NULL,NULL,'sha')")
        db.execute(
            "INSERT INTO paper_trades VALUES (2,'DAY_V2','ETHUSDT','STRUCTURED_PULLBACK_RECLAIM','SELL',0.1,99,0.02,"
            "'2026-12-26T10:45:00+00:00',3700,3700,'OPP1','DAY_V2_STRUCTURAL_INVALIDATION',-0.14,'sha')"
        )
        db.execute("INSERT INTO paper_execution_chain VALUES (?,?,?)", ("OPP1", json.dumps(ctx), 1000))
        db.execute("INSERT INTO paper_forecast_error_log VALUES (?,?,?,?,?,?)", ("OPP1", 0.0020, -0.014, 0.002, 0.01, 2700))
        db.execute("INSERT INTO paper_position_decisions VALUES (?,?,?,?,?,?)", ("OPP1", 1600, "hold", "HOLD", 0.001, 0.002))
        db.execute("INSERT INTO paper_position_decisions VALUES (?,?,?,?,?,?)", ("OPP1", 2200, "hold", "HOLD", -0.004, -0.001))
        db.commit()
    with sqlite3.connect(market) as db:
        db.execute("CREATE TABLE feature_ohlcv(symbol TEXT, interval TEXT, ts TEXT, open REAL, high REAL, low REAL, close REAL, volume REAL)")
        for i in range(20):
            ts = f"2026-12-26T09:{i:02d}:00"
            db.execute(
                "INSERT INTO feature_ohlcv VALUES (?,?,?,?,?,?,?,?)",
                ("ETH-USDT", "1m", ts, 100, 101, 99, 100.2, 10),
            )
        for minute in (0, 15, 30, 45):
            db.execute(
                "INSERT INTO feature_ohlcv VALUES (?,?,?,?,?,?,?,?)",
                ("ETH-USDT", "15m", f"2026-12-26T09:{minute:02d}:00", 100, 102, 98, 100.5, 40),
            )
            db.execute(
                "INSERT INTO feature_ohlcv VALUES (?,?,?,?,?,?,?,?)",
                ("BTC-USDT", "15m", f"2026-12-26T09:{minute:02d}:00", 50, 51, 49, 50.2, 40),
            )
        db.commit()


def test_run_research_is_read_only_and_returns_three_studies(tmp_path: Path) -> None:
    paper = tmp_path / "paper.db"
    market = tmp_path / "market.db"
    _seed(paper, market)
    before = paper.read_bytes()
    result = run_research(str(paper), str(market))
    assert paper.read_bytes() == before
    assert result["closed_trades"] == 1
    assert result["forecast_component_attribution"]["n"] == 1
    assert result["continuation_calibration"]["n_holds"] == 2
    assert result["pullback_outcome_classification"]["n"] == 1
    assert result["pullback_outcome_classification"]["losers"] == 1
