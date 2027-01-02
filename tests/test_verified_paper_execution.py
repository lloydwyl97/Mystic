import asyncio
import json
import sqlite3
import time
from contextlib import closing
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

from backend.services import verified_alpha_signals as signals
from backend.services import verified_paper_execution as paper
from backend.services.paper_learning_contract import FORECAST_SCHEMA
from backend.services.verified_alpha_signals import DAY_VERIFIED_SETUPS, SCALP_VERIFIED_LEAD_LAG_SETUP, is_symbol_on_verified_cooldown


@pytest.fixture
def paper_mode(monkeypatch):
    for key in ("LIVE_EXECUTION", "LIVE_TRADES_ALLOWED", "FULL_LIVE_CONFIRMED", "SCALP_LIVE", "SCALP_LIVE_ARMED"):
        monkeypatch.setenv(key, "false")
    for key in ("MYSTIC_TRADING_MODE", "TRADING_MODE", "EXECUTION_MODE"):
        monkeypatch.setenv(key, "paper")
    monkeypatch.setenv("MYSTIC_VERIFIED_PAPER_ENABLED", "true")
    monkeypatch.setenv("MYSTIC_VERIFIED_ALPHA_ONLY", "true")


def test_paper_only_interlock(paper_mode, monkeypatch):
    assert paper.enabled()
    assert paper.decision_engine_enabled()
    assert not paper.live_orders_allowed("DAY_V2")
    monkeypatch.setenv("LIVE_TRADES_ALLOWED", "true")
    assert not paper.enabled()
    assert paper.decision_engine_enabled()
    assert not paper.live_orders_allowed("DAY_V2")
    monkeypatch.setenv("LIVE_TRADES_ALLOWED", "false")
    monkeypatch.setenv("MYSTIC_TRADING_MODE", "live")
    monkeypatch.setenv("TRADING_MODE", "live")
    monkeypatch.setenv("EXECUTION_MODE", "live")
    assert not paper.enabled()
    assert paper.decision_engine_enabled()
    assert not paper.live_orders_allowed("DAY_V2")
    monkeypatch.setenv("LIVE_EXECUTION", "true")
    monkeypatch.setenv("LIVE_TRADES_ALLOWED", "true")
    monkeypatch.setenv("FULL_LIVE_CONFIRMED", "true")
    assert paper.live_orders_allowed("DAY_V2")
    assert not paper.live_orders_allowed("SCALP_V2")


def test_depth_consumption_and_price_limit(monkeypatch):
    monkeypatch.setattr(paper, "PROTECTED_LIMIT_ALLOW_PARTIAL", True)
    filters = SimpleNamespace(step_size=0.1, min_qty=0.1, min_notional=1)
    assert paper._depth_fill([[10, 1], [10.1, 1], [10.2, 20]], 3, 10.1, filters, {10: 0.5}, buy=True) == (
        1.5,
        pytest.approx((5 + 10.1) / 1.5),
        [(10, 0.5), (10.1, 1)],
    )
    assert paper._depth_fill([[9.8, 10]], 1, 10, filters, {}, buy=False) is None


@pytest.mark.asyncio
async def test_forward_dual_engine_fills_exit_restart_and_no_live_writes(tmp_path, paper_mode, monkeypatch):
    market = tmp_path / "market.db"
    with closing(sqlite3.connect(market)) as live, live:
        live.execute("CREATE TABLE live_sentinel(v TEXT)")
        live.execute("INSERT INTO live_sentinel VALUES ('unchanged')")
    original = market.read_bytes()
    runner = paper.VerifiedPaper(market, cash=960, latency={"BUY": 0.1, "SELL": 0.1})
    filters = SimpleNamespace(step_size=0.1, min_qty=0.1, min_notional=10)
    cfg = SimpleNamespace(scalp_live_max_notional=0, daily_loss_limit_pct=0.02, max_consecutive_losses=3, breaker_recovery_sec=120, circuit_breaker_epoch="")

    async def get_filters(_):
        return filters

    async def ask(_):
        return 50.0, 0.01

    async def try_fill(symbol, side, qty, reference, filters, **kwargs):
        assert qty > 0
        now = time.time()
        return ((1.2, 50.0, 0.012, now, now) if side == "BUY" else (0.8, 49.0, 0.00784, now, now)), ""

    runner.filters.get_symbol_filters = get_filters
    monkeypatch.setattr(runner, "_try_fill", try_fill)
    year = time.time()
    for engine, setup in ((paper.DAY, next(iter(DAY_VERIFIED_SETUPS))), (paper.SCALP, SCALP_VERIFIED_LEAD_LAG_SETUP)):
        sig = SimpleNamespace(symbol="ETHUSDT", setup=setup, opportunity_id=engine, atr_15m=1, bar_close_ts=year)
        await runner._candidate(engine, sig, ask, cfg, False)
        await runner._candidate(engine, sig, ask, cfg, False)
        assert is_symbol_on_verified_cooldown(str(runner.path), engine, sig.symbol, mode="paper")
    snapshot = paper.status(market)
    assert len(snapshot["positions"]) == 2
    assert snapshot["cash"] == pytest.approx(960 - 120.024)
    assert snapshot["engines"][paper.DAY]["buys"] == snapshot["engines"][paper.SCALP]["buys"] == 1
    runner2 = paper.VerifiedPaper(market, cash=1, latency={"BUY": 0.1, "SELL": 0.1})
    runner2.filters.get_symbol_filters = get_filters
    monkeypatch.setattr(runner2, "_try_fill", try_fill)
    for pos in snapshot["positions"]:
        await runner2._exit(pos, 49, 49, year + 4000)
    result = paper.status(market)
    assert result["principal"] == 960
    assert len(result["positions"]) == 2
    assert sum(p["quantity"] for p in result["positions"]) == pytest.approx(0.8)
    assert result["engines"][paper.DAY]["realized"] == pytest.approx(-0.81584)
    assert result["engines"][paper.SCALP]["realized"] == pytest.approx(-0.81584)
    assert market.read_bytes() == original


def test_paper_priority_uses_causal_scores_without_structural_fallback_and_survives_restart(tmp_path, monkeypatch):
    learning = tmp_path / "learning.db"
    monkeypatch.setenv("MYSTIC_PAPER_LEARNING_DB", str(learning))
    decision = 1796000100

    def candidate(symbol, id_, setup=signals.DAY_VERIFIED_LEAD_LAG_SETUP):
        return SimpleNamespace(symbol=f"{symbol}USDT", opportunity_id=id_, setup=setup, score=0.0)

    eth, sol, btc = candidate("ETH", "eth"), candidate("SOL", "sol"), candidate("BTC", "btc", signals.DAY_PAPER_BTC_SETUP)
    with closing(sqlite3.connect(learning)) as db, db:
        db.executescript(FORECAST_SCHEMA)
        for symbol, estimate, sealed in (("ETH", -0.02, decision - 1), ("SOL", -0.01, decision), ("BTC", -0.05, decision - 1)):
            strategy = "DAY_BTC_IMPULSE" if symbol == "BTC" else "DAY"
            paper_model = {"n": int(symbol != "BTC"), "training_ids": [] if symbol == "BTC" else ["trained"], "estimate": estimate, "predictive_sd": 0.05}
            model = json.dumps({paper.PAPER_POSTERIOR: paper_model})
            db.execute(
                "INSERT INTO adaptive_predecision VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                (paper.FORECAST_SPEC, strategy, symbol, decision, decision - 60, decision - 20, sealed, "[]", -estimate, model, "[]", "digest"),
            )
    # Late SOL row (`observed_committed_at == decision`) is strictly rejected for causality and replaced by inline causal prior (0.0),
    # while cold-start BTC (`n == 0`, sealed `< decision`) is scored immediately without any waiting-period exclusion or structural fallback.
    policy, order, audit = paper._paper_priority(learning, [eth, sol, btc], decision)
    assert policy == "ADAPTIVE_PAPER_PRIORITY"
    assert audit["sol"]["forecast_source"] == "inline_causal_posterior"
    assert audit["eth"]["forecast_source"] == "sealed_adaptive_predecision"
    assert audit["btc"]["forecast_source"] == "sealed_adaptive_predecision"
    assert all(v["economic_authority"] == "ACTIVE_PAPER" for v in audit.values())
    assert order == [sol, eth, btc]

    with closing(sqlite3.connect(learning)) as db, db:
        db.execute("UPDATE adaptive_predecision SET observed_committed_at=? WHERE symbol='SOL'", (decision - 1,))
    market = tmp_path / "market.db"
    with closing(sqlite3.connect(market)):
        pass
    runner = paper.VerifiedPaper(market, cash=960, latency={})
    assert runner._decision_order(paper.DAY, decision, [eth, sol, btc]) == [sol, eth, btc]
    with closing(sqlite3.connect(learning)) as db, db:
        db.execute("DELETE FROM adaptive_predecision")
    assert paper.VerifiedPaper(market, cash=1, latency={})._decision_order(paper.DAY, decision, [eth, sol, btc]) == [sol, eth, btc]
    snap = paper.status(market)
    assert snap["adaptive_authority"] == "ACTIVE_PAPER"
    assert snap["shadow_mode"] is False
    assert snap["engines"][paper.DAY]["adaptive_reorders"] == 1


def test_ranking_budget_leaves_time_for_order_submission():
    close = 1_800_000_000.0
    assert paper._ranking_budget_sec(close, now=close + 2.0) == 40.0
    assert paper._ranking_budget_sec(close, now=close + 140.0) == 8.0
    assert paper._ranking_budget_sec(close, now=close + 200.0) == 8.0


def test_paper_priority_deadline_keeps_original_order(tmp_path):
    eth = SimpleNamespace(symbol="ETHUSDT", opportunity_id="eth", setup=signals.DAY_VERIFIED_LEAD_LAG_SETUP, score=0.0)
    sol = SimpleNamespace(symbol="SOLUSDT", opportunity_id="sol", setup=signals.DAY_VERIFIED_LEAD_LAG_SETUP, score=0.0)
    policy, order, audit = paper._paper_priority(tmp_path / "missing.db", [eth, sol], 1_800_000_000, deadline=time.time() - 1.0)
    assert policy == "ADAPTIVE_PAPER_PRIORITY"
    assert order == [eth, sol]
    assert audit == {}


def test_continuation_is_recorded_without_being_added_to_the_posterior(tmp_path, monkeypatch):
    learning = tmp_path / "learning.db"
    decision = 1796000100

    def candidate(symbol, id_, setup=signals.DAY_VERIFIED_LEAD_LAG_SETUP):
        return SimpleNamespace(symbol=f"{symbol}USDT", opportunity_id=id_, setup=setup, score=0.0, engine_id="DAY_V2", close_price=100.0)

    eth, sol, btc = candidate("ETH", "eth"), candidate("SOL", "sol"), candidate("BTC", "btc", signals.DAY_PAPER_BTC_SETUP)
    with closing(sqlite3.connect(learning)) as db, db:
        db.executescript(FORECAST_SCHEMA)
        for symbol, estimate, sealed in (("ETH", -0.02, decision - 1), ("SOL", -0.01, decision), ("BTC", -0.05, decision - 1)):
            strategy = "DAY_BTC_IMPULSE" if symbol == "BTC" else "DAY"
            paper_model = {"n": int(symbol != "BTC"), "training_ids": [] if symbol == "BTC" else ["trained"], "estimate": estimate, "predictive_sd": 0.05}
            model = json.dumps({paper.PAPER_POSTERIOR: paper_model})
            db.execute(
                "INSERT INTO adaptive_predecision VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                (paper.FORECAST_SPEC, strategy, symbol, decision, decision - 60, decision - 20, sealed, "[]", -estimate, model, "[]", "digest"),
            )

    def adjustment(_path, sig, _decision):
        return {"eth": 0.05, "sol": -0.04, "btc": 0.0}[sig.opportunity_id]

    monkeypatch.setattr(paper, "_continuation_rank_adjustment", adjustment)
    _policy, order, audit = paper._paper_priority(learning, [eth, sol, btc], decision)
    # A worse continuation lowers SOL. ETH's positive continuation is not added to its posterior.
    assert [sig.opportunity_id for sig in order] == ["eth", "sol", "btc"]
    assert set(audit) == {"eth", "sol", "btc"}
    assert audit["eth"]["continuation_advantage"] == 0.05
    assert audit["eth"]["continuation_rank_pull"] == 0.0
    assert audit["eth"]["expected_net"] < 0
    assert audit["sol"]["continuation_rank_pull"] < 0


def test_hold_learning_contribution_changes_the_priority_score(tmp_path, monkeypatch):
    learning = tmp_path / "learning.db"
    paper_db = tmp_path / "paper.db"
    paper_db.write_bytes(b"paper")
    decision = 1796000100
    eth = SimpleNamespace(symbol="ETHUSDT", opportunity_id="eth", setup=signals.DAY_VERIFIED_LEAD_LAG_SETUP, score=0.0, engine_id="DAY_V2", close_price=100.0)
    with closing(sqlite3.connect(learning)) as db, db:
        db.executescript(FORECAST_SCHEMA)
        model = json.dumps({paper.PAPER_POSTERIOR: {"n": 1, "training_ids": ["trained"], "estimate": -0.02, "predictive_sd": 0.05}})
        db.execute(
            "INSERT INTO adaptive_predecision VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            (paper.FORECAST_SPEC, "DAY", "ETH", decision, decision - 60, decision - 20, decision - 1, "[]", 0.02, model, "[]", "digest"),
        )

    def fake(_path, *, engine_id, symbol, setup, before_epoch):
        from backend.services.autonomous_research.counterfactual_learning import _adjustment_meta

        meta = _adjustment_meta()
        meta["hold_samples"] = 8
        meta["hold_contribution"] = 0.0001
        meta["unbounded_adjustment"] = 0.0001
        meta["capped_adjustment"] = 0.0001
        return 0.0001, meta

    monkeypatch.setattr(
        "backend.services.autonomous_research.counterfactual_learning.get_counterfactual_forecast_adjustment",
        fake,
    )
    _policy, _order, audit = paper._paper_priority(learning, [eth], decision, paper_path=paper_db)
    held = audit["eth"]
    assert held["hold_learning_samples"] == 8
    assert held["hold_learning_contribution"] == 0.0001
    assert held["hold_learning_lineage"] == "size_executable_hold_v1"
    assert held["adjustment_cap"] == 0.00035
    assert held["adjustment_after_cap"] == 0.0001
    assert abs(held["expected_net"] - (held["posterior_estimate"] + held["hold_learning_contribution"])) < 1e-12


def test_high_watermark_does_not_fall_when_equity_drops(tmp_path) -> None:
    market = tmp_path / "market.db"
    market.write_bytes(b"")
    runner = paper.VerifiedPaper(market, cash=100, latency={})
    with paper._connect(runner.path) as db, db:
        db.execute("UPDATE paper_account SET cash=80, high=100")
        runner._pause(db, time.time())
        assert db.execute("SELECT high FROM paper_account WHERE id=1").fetchone()[0] == 100


def test_continuation_exit_learns_cash_not_a_horizon_mark(tmp_path) -> None:
    market = tmp_path / "market.db"
    market.write_bytes(b"")
    runner = paper.VerifiedPaper(market, cash=1000, latency={})
    from backend.services.paper_position_management import LIFECYCLE_DAY_VERIFIED, ensure_position_tables

    now = time.time()
    with paper._connect(runner.path) as db, db:
        ensure_position_tables(db)
        db.execute(
            "INSERT INTO paper_decisions VALUES (?,?,?,?,?,?,?)",
            ("opp-ll", "DAY_V2", "ETHUSDT", "BTC_LEAD_LAG_CATCHUP", now - 120, now - 100, "PAPER_FILLED"),
        )
        db.execute(
            """
            INSERT INTO paper_trades(engine_id,symbol,setup,side,quantity,price,fee,timestamp,submitted,filled,opportunity,exit_reason,pnl,code_sha)
            VALUES ('DAY_V2','ETHUSDT','BTC_LEAD_LAG_CATCHUP','BUY',1,100,0.02,'t',?,?,? ,NULL,NULL,?)
            """,
            (now - 90, now - 80, "opp-ll", paper.current_paper_code_sha()),
        )
        db.execute(
            """
            INSERT INTO paper_trades(engine_id,symbol,setup,side,quantity,price,fee,timestamp,submitted,filled,opportunity,exit_reason,pnl,code_sha)
            VALUES ('DAY_V2','ETHUSDT','BTC_LEAD_LAG_CATCHUP','SELL',1,99,0.02,'t',?,?,?,'DAY_V2_LEARNED_CONTINUATION',-1.04,?)
            """,
            (now - 40, now - 30, "opp-ll", paper.current_paper_code_sha()),
        )
        db.execute(
            "INSERT INTO paper_position_state(opportunity,engine_id,symbol,setup,lifecycle) VALUES (?,?,?,?,?)",
            ("opp-ll", "DAY_V2", "ETHUSDT", "BTC_LEAD_LAG_CATCHUP", LIFECYCLE_DAY_VERIFIED),
        )
    rows = paper._closed_paper_roundtrips(runner.path, now, None)
    assert len(rows) == 1
    assert rows[0]["price_basis"] == "executable_fill"
    assert rows[0]["horizon_counterfactual_net"] is None
    assert abs(rows[0]["net_return"] - (-1.04 / (100 + 0.02))) < 1e-9
    with sqlite3.connect(runner.path) as db:
        db.execute("UPDATE paper_trades SET code_sha=NULL")
        db.commit()
    assert paper._closed_paper_roundtrips(runner.path, now, None) == []


def test_priority_json_backfills_a_missing_forecast(tmp_path) -> None:
    from backend.services.autonomous_research.counterfactual_learning import (
        backfill_authoritative_forecasts,
        ensure_counterfactual_tables,
        forecast_lineage_counts,
        record_confirmed_forecast_error,
    )

    market = tmp_path / "market.db"
    market.write_bytes(b"")
    runner = paper.VerifiedPaper(market, cash=1000, latency={})
    with paper._connect(runner.path) as db, db:
        ensure_counterfactual_tables(db)
        record_confirmed_forecast_error(
            db,
            opportunity="opp-1",
            engine_id="DAY_V2",
            symbol="ETHUSDT",
            setup="VWAP_REVERSION",
            regime_label="unknown",
            exit_reason="DAY_V2_LEARNED_CONTINUATION",
            predicted_net=None,
            realized_net=-0.017,
            mfe_pct=0.0,
            mae_pct=0.019,
            hold_seconds=180,
            closed_at=time.time(),
        )
        db.execute(
            "INSERT INTO paper_decisions VALUES (?,?,?,?,?,?,?)",
            ("opp-1", "DAY_V2", "ETHUSDT", "VWAP_REVERSION", 100, 100, "PAPER_FILLED"),
        )
        db.execute(
            """
            INSERT INTO paper_trades(engine_id,symbol,setup,side,quantity,price,fee,timestamp,submitted,filled,opportunity)
            VALUES ('DAY_V2','ETHUSDT','VWAP_REVERSION','BUY',1,100,0.02,'t',100,150,'opp-1')
            """
        )
        db.execute(
            "INSERT INTO paper_entry_priority VALUES (?,?,?,?,?,?,?)",
            ("DAY_V2", 100, 100, "ADAPTIVE_PAPER_PRIORITY", "[]", "[]", '{"opp-1":{"expected_net":0.001418}}'),
        )
        db.execute(
            "INSERT INTO paper_entry_priority VALUES (?,?,?,?,?,?,?)",
            ("DAY_V2", 220, 220, "ADAPTIVE_PAPER_PRIORITY", "[]", "[]", '{"opp-1":{"expected_net":0.009}}'),
        )
        filled = backfill_authoritative_forecasts(db)
        row = db.execute("SELECT predicted_net, forecast_error, forecast_lineage FROM paper_forecast_error_log").fetchone()
        counts = forecast_lineage_counts(db)
    assert filled == 1
    assert abs(row["predicted_net"] - 0.001418) < 1e-12
    assert row["forecast_lineage"] == "paired_decision_time"
    assert counts["paired_forecasts"] == 1
    assert counts["missing_forecasts"] == 0
    with paper._connect(runner.path) as db, db:
        db.execute("UPDATE paper_forecast_error_log SET forecast_lineage=NULL WHERE opportunity='opp-1'")
        stamped = backfill_authoritative_forecasts(db)
        lineage = db.execute("SELECT forecast_lineage FROM paper_forecast_error_log WHERE opportunity='opp-1'").fetchone()[0]
    assert stamped == 1
    assert lineage == "paired_decision_time"


def test_backfill_keeps_the_decision_bar_and_clears_a_future_forecast(tmp_path) -> None:
    from backend.services.autonomous_research.counterfactual_learning import (
        backfill_authoritative_forecasts,
        ensure_counterfactual_tables,
        record_confirmed_forecast_error,
    )

    market = tmp_path / "market.db"
    market.write_bytes(b"")
    runner = paper.VerifiedPaper(market, cash=1000, latency={})
    with paper._connect(runner.path) as db, db:
        ensure_counterfactual_tables(db)
        record_confirmed_forecast_error(
            db,
            opportunity="future-only",
            engine_id="DAY_V2",
            symbol="BTCUSDT",
            setup="VWAP_REVERSION",
            regime_label="unknown",
            exit_reason="DAY_V2_LEARNED_CONTINUATION",
            predicted_net=0.02,
            realized_net=-0.01,
            mfe_pct=0.0,
            mae_pct=0.01,
            hold_seconds=60,
            closed_at=time.time(),
        )
        db.execute(
            "INSERT INTO paper_decisions VALUES (?,?,?,?,?,?,?)",
            ("future-only", "DAY_V2", "BTCUSDT", "VWAP_REVERSION", 100, 100, "PAPER_FILLED"),
        )
        db.execute(
            """
            INSERT INTO paper_trades(engine_id,symbol,setup,side,quantity,price,fee,timestamp,submitted,filled,opportunity)
            VALUES ('DAY_V2','BTCUSDT','VWAP_REVERSION','BUY',1,100,0.02,'t',100,150,'future-only')
            """
        )
        db.execute(
            "INSERT INTO paper_entry_priority VALUES (?,?,?,?,?,?,?)",
            ("DAY_V2", 400, 400, "ADAPTIVE_PAPER_PRIORITY", "[]", "[]", '{"future-only":{"expected_net":0.02}}'),
        )
        changed = backfill_authoritative_forecasts(db)
        row = db.execute("SELECT predicted_net, forecast_lineage FROM paper_forecast_error_log WHERE opportunity='future-only'").fetchone()
    assert changed == 1
    assert row["predicted_net"] is None
    assert row["forecast_lineage"] == "missing_forecast"


@pytest.mark.asyncio
async def test_paper_preflight_is_not_labeled_live() -> None:
    from backend.services.protected_limit_execution import run_protected_preflight

    result = await run_protected_preflight(
        symbol="ETHUSDT",
        side="BUY",
        quantity=0,
        reference_price=100.0,
        live_capable=True,
        paper_book=True,
    )
    assert result.execution_mode == "PROTECTED_LIMIT_PAPER"


def test_drawdown_does_not_pause_paper_entries(tmp_path) -> None:
    market = tmp_path / "market.db"
    market.write_bytes(b"")
    runner = paper.VerifiedPaper(market, cash=100, latency={})
    with paper._connect(runner.path) as db, db:
        db.execute("UPDATE paper_account SET cash=92, high=100")
        assert runner._pause(db, time.time()) == ""
        db.execute("UPDATE paper_account SET cash=80")
        assert runner._pause(db, time.time()) == ""


def test_day_setups_learn_their_own_net() -> None:
    from backend.services.paper_learning_contract import PAPER_SERIES

    assert PAPER_SERIES["VWAP_REVERSION"] == "VWAP_REVERSION"
    assert PAPER_SERIES["STRUCTURED_PULLBACK_RECLAIM"] == "STRUCTURED_PULLBACK_RECLAIM"
    assert PAPER_SERIES["BTC_LEAD_LAG_CATCHUP"] == "DAY"


@pytest.mark.asyncio
async def test_standalone_btc_can_fill_and_exit_in_both_paper_engines(tmp_path, paper_mode, monkeypatch):
    from backend.services.day_v2 import config

    market = tmp_path / "market.db"
    bar = (int(time.time()) // 900) * 900 - 60
    prices = {0: 100, 15: 99, 60: 104}
    bars = [(bar - i * 60, 100, 105, 98, prices.get(i, 100), 1) for i in range(74, -1, -1)]
    monkeypatch.setattr(signals, "_load_closed_1m_bars", lambda *_args, **_kwargs: bars)
    btc = signals.evaluate_paper_btc_signals(str(market), bar, now_ts=bar + 61)
    assert {s.setup for s in btc.values()} == {signals.DAY_PAPER_BTC_SETUP, signals.SCALP_PAPER_BTC_SETUP}
    assert all(s.symbol == "BTCUSDT" and s.setup not in signals.ALL_VERIFIED_SETUPS for s in btc.values())
    assert signals.evaluate_paper_btc_signals(str(market), bar, now_ts=bar + 241) == {}
    monkeypatch.setattr(paper, "evaluate_paper_btc_signals", lambda *_a, **_k: btc)
    monkeypatch.setattr(paper, "evaluate_day_verified_signals", lambda *_a, **_k: [])
    monkeypatch.setattr(paper, "evaluate_scalp_verified_signals", lambda *_a, **_k: [])
    monkeypatch.setattr(paper, "evaluate_scalp_scan", lambda *_a, **_k: {"signals": [], "evidence": {"reason": "NO_QUALIFYING_OPPORTUNITY", "qualified": []}})
    monkeypatch.setattr(config, "DAY_V2_ENABLED", True)
    monkeypatch.setattr(paper, "_operator_blocks", lambda _: False)
    runner = paper.VerifiedPaper(market, cash=960, latency={})
    with closing(sqlite3.connect(runner.path)) as db, db:
        db.execute("UPDATE paper_account SET started=?", (bar,))
    filters = SimpleNamespace(step_size=0.1, min_qty=0.1, min_notional=10)
    cfg = SimpleNamespace(scalp_live_max_notional=0, daily_loss_limit_pct=0.02, max_consecutive_losses=3, breaker_recovery_sec=120, circuit_breaker_epoch="")

    async def get_filters(_):
        return filters

    async def ask(_):
        return 100.0, 0.01

    async def try_fill(symbol, side, qty, _reference, _filters, **kwargs):
        assert symbol == "BTCUSDT" and qty > 0
        stamp = time.time()
        px = 100 if side == "BUY" else 99
        return (0.5 if side == "BUY" else qty, px, 0.01, stamp, stamp), ""

    runner.filters.get_symbol_filters = get_filters
    monkeypatch.setattr(runner, "_try_fill", try_fill)
    await runner.entries(bar, ask, cfg)
    positions = paper.status(market)["positions"]
    assert {(p["engine_id"], p["symbol"]) for p in positions} == {(paper.DAY, "BTCUSDT"), (paper.SCALP, "BTCUSDT")}
    for pos in positions:
        await runner._exit(pos, 99, 99, pos["opened"] + 3601)
    assert not paper.status(market)["positions"]
    with closing(sqlite3.connect(runner.path)) as db:
        assert db.execute("SELECT setup,side FROM paper_trades ORDER BY id").fetchall() == [
            (signals.DAY_PAPER_BTC_SETUP, "BUY"),
            (signals.SCALP_PAPER_BTC_SETUP, "BUY"),
            (signals.DAY_PAPER_BTC_SETUP, "SELL"),
            (signals.SCALP_PAPER_BTC_SETUP, "SELL"),
        ]


@pytest.mark.asyncio
async def test_a_late_bar_is_evaluated_without_submitting_an_order(tmp_path, paper_mode, monkeypatch):
    from backend.services.day_v2 import config

    market = tmp_path / "market.db"
    bar = int(time.time()) // 60 * 60 - 60
    prices = {0: 100, 15: 99, 60: 104}
    bars = [(bar - i * 60, 100, 105, 98, prices.get(i, 100), 1) for i in range(74, -1, -1)]
    monkeypatch.setattr(signals, "_load_closed_1m_bars", lambda *_args, **_kwargs: bars)
    btc = signals.evaluate_paper_btc_signals(str(market), bar, now_ts=bar + 61)
    monkeypatch.setattr(paper, "evaluate_paper_btc_signals", lambda *_a, **_k: btc)
    monkeypatch.setattr(paper, "evaluate_day_verified_signals", lambda *_a, **_k: [])
    monkeypatch.setattr(paper, "evaluate_scalp_verified_signals", lambda *_a, **_k: [])
    monkeypatch.setattr(paper, "evaluate_scalp_scan", lambda *_a, **_k: {"signals": [], "evidence": {"reason": "NO_QUALIFYING_OPPORTUNITY", "qualified": []}})
    monkeypatch.setattr(config, "DAY_V2_ENABLED", True)
    monkeypatch.setattr(paper, "_operator_blocks", lambda _: False)
    runner = paper.VerifiedPaper(market, cash=960, latency={})
    with closing(sqlite3.connect(runner.path)) as db, db:
        db.execute("UPDATE paper_account SET started=?", (bar,))
    filters = SimpleNamespace(step_size=0.1, min_qty=0.1, min_notional=10)
    cfg = SimpleNamespace(scalp_live_max_notional=0, daily_loss_limit_pct=0.02, max_consecutive_losses=3, breaker_recovery_sec=120, circuit_breaker_epoch="")

    async def get_filters(_):
        return filters

    async def ask(_):
        return 100.0, 0.01

    async def try_fill(*_args, **_kwargs):
        raise AssertionError("a bar outside the order window must not submit")

    runner.filters.get_symbol_filters = get_filters
    monkeypatch.setattr(runner, "_try_fill", try_fill)
    await runner.entries(bar, ask, cfg, evaluated_at=float(bar) + 10_000)
    assert paper.status(market)["positions"] == []
    with closing(sqlite3.connect(runner.path)) as db:
        results = {row[0] for row in db.execute("SELECT result FROM paper_decisions")}
    assert results == {"EVALUATED_AFTER_ORDER_WINDOW"}


@pytest.mark.asyncio
async def test_comparison_forwards_the_evaluation_clock(tmp_path, monkeypatch):
    seen = []

    async def _record(_self, _bar, _resolve_ask, _cfg, *, inputs=None, evaluated_at=None):
        del inputs
        seen.append(evaluated_at)

    monkeypatch.setattr(paper.VerifiedPaper, "_entries", _record)
    runner = paper.VerifiedPaper(tmp_path / "market.db", cash=100, latency={})
    from backend.services.paper_policy_comparison import PaperPolicyComparison

    comparison = PaperPolicyComparison(runner)
    await comparison.entries(1_000, None, None, False, {}, evaluated_at=2_000.0)
    assert seen == [2_000.0, 2_000.0]


@pytest.mark.asyncio
async def test_submission_deadline_is_checked_after_preflight(tmp_path, monkeypatch):
    called = []

    class _Pre:
        passed = True
        book_age_sec = 0.1
        protected_limit_price = 100.0
        executable_qty = 1.0
        reject_reason = None

    async def _preflight(**_kwargs):
        called.append(time.time())
        return _Pre()

    monkeypatch.setattr(paper, "run_protected_preflight", _preflight)
    runner = paper.VerifiedPaper(tmp_path / "market.db", cash=100, latency={"BUY": 0.0, "SELL": 0.0})
    filters = SimpleNamespace(step_size=0.1, min_qty=0.1, min_notional=1)
    fill, result = await runner._try_fill("BTCUSDT", "BUY", 1, 100, filters, submit_deadline=time.time() - 1)
    assert called
    assert fill is None
    assert result == "EVALUATED_AFTER_ORDER_WINDOW"


@pytest.mark.asyncio
async def test_locked_ledger_write_yields_the_event_loop(tmp_path):
    path = tmp_path / "paper.db"
    held = sqlite3.connect(path)
    held.execute("CREATE TABLE paper_positions (opportunity TEXT)")
    held.execute("BEGIN EXCLUSIVE")
    ticks = 0

    async def _tick():
        nonlocal ticks
        for _ in range(4):
            await asyncio.sleep(0.05)
            ticks += 1

    task = asyncio.create_task(_tick())
    started = time.time()
    with pytest.raises(sqlite3.OperationalError):
        await paper._paper_transaction(path, lambda db: db.execute("INSERT INTO paper_positions VALUES ('x')"), timeout=0.05, attempts=2)
    await task
    assert ticks >= 1
    assert time.time() - started < 2
    held.close()


def test_financial_breakers_do_not_stop_paper_but_an_operator_stop_does(tmp_path, monkeypatch):
    raw = {
        "requested_kill_mode": "PAUSE_BUYS",
        "requested_kill_reason": "CIRCUIT_BREAKER:DAILY_LOSS_FREEZE",
        "trading_paused_persisted": True,
        "pause_reason": "circuit_breaker_active",
    }
    monkeypatch.setattr(paper, "read_persisted_entry_control", lambda _: raw)
    assert paper._operator_blocks(tmp_path / "market.db") is False
    raw["pause_reason"] = ""
    raw["requested_kill_mode"] = "PAUSE_ALL_ENTRIES"
    raw["requested_kill_reason"] = "operator"
    assert paper._operator_blocks(tmp_path / "market.db") is True
    raw["requested_kill_mode"] = "PAUSE_BUYS"
    assert paper._operator_blocks(tmp_path / "market.db") is True
    raw["read_failed"] = True
    raw["requested_kill_mode"] = "RESUME"
    assert paper._operator_blocks(tmp_path / "market.db") is False


@pytest.mark.asyncio
async def test_protected_ioc_uses_arrival_book_and_does_not_reuse_depth(tmp_path, paper_mode, monkeypatch):
    runner = paper.VerifiedPaper(tmp_path / "market.db", cash=100, latency={"BUY": 0.0})
    filters = SimpleNamespace(step_size=0.1, min_qty=0.1, min_notional=1)

    async def preflight(**kwargs):
        assert kwargs["live_capable"] and not kwargs["mandatory_exit"]
        return SimpleNamespace(passed=True, book_age_sec=0.01, protected_limit_price=10.05, executable_qty=2)

    async def arrival(symbol, *, priority):
        assert symbol == "ETHUSDT" and priority == "entry"
        return SimpleNamespace(last_update_id=2, asks=[[10.02, 1], [10.1, 10]], bids=[[10, 4]])

    monkeypatch.setattr(paper, "PROTECTED_LIMIT_ALLOW_PARTIAL", True)
    monkeypatch.setattr(paper, "run_protected_preflight", preflight)
    monkeypatch.setattr(paper, "_fetch_order_book", arrival)
    monkeypatch.setattr(paper, "assess_book_freshness", lambda *_, **_kw: {"freshness_result": paper.FRESHNESS_FRESH})
    fill, why = await runner._try_fill("ETHUSDT", "BUY", 2, 10, filters, budget=20)
    assert not why
    from backend.config.trading_economics import taker_fee_for

    assert fill[:3] == (1, 10.02, 10.02 * taker_fee_for("ETHUSDT"))
    assert await runner._try_fill("ETHUSDT", "BUY", 2, 10, filters, budget=20) == (None, "PAPER_IOC_UNFILLED")


@pytest.mark.asyncio
async def test_live_bar_dispatch_and_restart_do_not_replay(tmp_path, paper_mode, monkeypatch):
    from backend.services.day_v2 import config

    monkeypatch.setattr(config, "DAY_V2_ENABLED", True)
    market = tmp_path / "market.db"
    with closing(sqlite3.connect(market)):
        pass
    runner = paper.VerifiedPaper(market, cash=100)
    bar = (int(time.time()) // 900) * 900 - 60
    with closing(sqlite3.connect(runner.path)) as db, db:
        db.execute("UPDATE paper_account SET started=?", (bar - 1800,))
    signals = {
        paper.DAY: [SimpleNamespace(bar_open_ts=bar - 60), SimpleNamespace(bar_open_ts=bar)],
        paper.SCALP: [SimpleNamespace(bar_open_ts=bar)],
    }
    monkeypatch.setattr(paper, "evaluate_day_verified_signals", lambda *_a, **_k: signals[paper.DAY])
    monkeypatch.setattr(paper, "evaluate_scalp_verified_signals", lambda *_a, **_k: signals[paper.SCALP])
    monkeypatch.setattr(paper, "evaluate_scalp_scan", lambda *_a, **_k: {"signals": signals[paper.SCALP], "evidence": {"reason": "QUALIFIED", "qualified": ["ETHUSDT"]}})
    monkeypatch.setattr(paper, "_operator_blocks", lambda _: False)
    seen = []

    async def candidate(engine, signal, *_):
        seen.append((engine, signal.bar_open_ts))

    monkeypatch.setattr(paper.VerifiedPaper, "_candidate", lambda _self, *args, **_kwargs: candidate(*args))
    await runner.entries(bar - 900, None, None)
    await runner.entries(bar, None, None)
    await paper.VerifiedPaper(runner.market, cash=200, latency={}).entries(bar, None, None)
    assert seen == [(paper.DAY, bar), (paper.SCALP, bar)]
    assert paper.status(runner.market)["last_bar"] == bar


def test_floor_eliminates_multi_level_float_ulp_dust_without_rounding_up():
    filters = SimpleNamespace(step_size=0.1, min_qty=0.1, min_notional=1.0)
    # 64.1 + (114.2 - 64.1) in IEEE-754 binary float previously shaved 0.1 XRP
    execution = paper._depth_fill([[2.10, 64.1], [2.09, 200.0]], 114.2, 2.08, filters, {}, buy=False)
    assert execution is not None
    assert execution[0] == pytest.approx(114.2, abs=1e-12)
    # Genuine fractional steps must still strictly floor
    assert paper._floor(1.599, 0.1) == pytest.approx(1.5, abs=1e-12)


@pytest.mark.asyncio
async def test_prospective_execution_chain_active_mtf_and_continuous_paper_learning(tmp_path, paper_mode, monkeypatch):
    from backend.services.paper_learning_contract import canonical_prediction_id

    learning = tmp_path / "learning.db"
    monkeypatch.setenv("MYSTIC_PAPER_LEARNING_DB", str(learning))
    decision = 1796000400
    eth = SimpleNamespace(symbol="ETHUSDT", opportunity_id="opp-eth", setup=signals.DAY_VERIFIED_LEAD_LAG_SETUP, atr_15m=1.0, bar_close_ts=decision, score=0.01)
    sol = SimpleNamespace(symbol="SOLUSDT", opportunity_id="opp-sol", setup=signals.DAY_VERIFIED_LEAD_LAG_SETUP, atr_15m=1.0, bar_close_ts=decision, score=0.005)

    # Even if legacy rows carry SHADOW_ONLY, active paper authority overrides immediately with zero shadow fallback
    with closing(sqlite3.connect(learning)) as db, db:
        db.executescript(FORECAST_SCHEMA)
        for sym, est, mstate in (("ETH", -0.02, "sustained_downtrend"), ("SOL", 0.03, "genuine_recovery")):
            pm = {
                "n": 2,
                "training_ids": ["a", "b"],
                "estimate": est,
                "mtf_estimate": est + 0.005,
                "predictive_sd": 0.04,
                "economic_authority": "SHADOW_ONLY",
            }
            mctx = {"vector": [0.01 if sym == "SOL" else -0.01, 0.01, 0.01, 0.3 if sym == "SOL" else -0.3, 0.4, -0.1, 0.2, 0.1], "mtf_state": mstate}
            db.execute(
                "INSERT INTO adaptive_predecision VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                (paper.FORECAST_SPEC, "DAY", sym, decision, decision - 60, decision - 20, decision - 5, "[]", est, json.dumps({paper.PAPER_POSTERIOR: pm, "mtf_context": mctx}), "[]", "dig-active"),
            )
    policy, ordered, audit = paper._paper_priority(learning, [eth, sol], decision)
    assert policy == "ADAPTIVE_PAPER_PRIORITY"
    assert ordered == [sol, eth]
    assert all(v["economic_authority"] == "ACTIVE_PAPER" for v in audit.values())
    assert audit["opp-sol"]["mtf_state"] == "genuine_recovery"
    assert audit["opp-eth"]["prediction_id"] == canonical_prediction_id("DAY", "ETHUSDT", decision)

    # Verify full prospective prediction -> decision -> order -> fill -> exit -> immediate continuous learning chain
    market = tmp_path / "market.db"
    market.touch()
    runner = paper.VerifiedPaper(market, cash=500, latency={"BUY": 0.0, "SELL": 0.0})
    filters = SimpleNamespace(step_size=0.1, min_qty=0.1, min_notional=10)
    cfg = SimpleNamespace(scalp_live_max_notional=0, daily_loss_limit_pct=0.02, max_consecutive_losses=3, breaker_recovery_sec=120, circuit_breaker_epoch="")

    async def _filters(_):
        return filters

    runner.filters.get_symbol_filters = _filters

    async def ask(_):
        return 100.0, 0.01

    async def fill_fn(symbol, side, qty, *_a, **_k):
        ts = float(decision + (2 if side == "BUY" else 50))
        return (1.0, 100.0 if side == "BUY" else 102.0, 0.01, ts, ts), ""

    monkeypatch.setattr(runner, "_try_fill", fill_fn)
    await runner._candidate(paper.DAY, sol, ask, cfg, False)
    with closing(sqlite3.connect(runner.path)) as db:
        row = db.execute(
            "SELECT prediction_id, decision_id, entry_order_id, entry_fill_id, chain_status, model_digest, entry_context_json FROM paper_execution_chain WHERE opportunity='opp-sol'"
        ).fetchone()
    expected_pid = canonical_prediction_id("DAY", "SOLUSDT", decision)
    assert row[:6] == (expected_pid, expected_pid, f"paper-buy:{expected_pid}:1", 1, "ENTRY_FILLED", "dig-active")
    stored = json.loads(row[6])
    assert stored["mtf_state"] == "genuine_recovery"
    assert stored["setup"] == signals.DAY_VERIFIED_LEAD_LAG_SETUP
    assert stored["atr_15m"] == 1.0

    pos = paper.status(market)["positions"][0]
    await runner._exit(pos, 102.0, 100.0, decision + 3700)
    with closing(sqlite3.connect(runner.path)) as db:
        closed = db.execute("SELECT chain_status, exit_fill_ids_json, learning_id FROM paper_execution_chain WHERE opportunity='opp-sol'").fetchone()
        role_cnt = db.execute("SELECT count(*) FROM market_role_trade_outcomes WHERE execution_mode='paper' AND symbol='SOLUSDT'").fetchone()[0]
    assert closed == ("ROUND_TRIP_CLOSED", "[2]", f"paper-learn:{expected_pid}:opp-sol")
    assert role_cnt == 1
    # The synthetic historical trade was received one second after its simulated exit.
    with closing(sqlite3.connect(runner.path)) as db:
        db.execute("UPDATE market_role_trade_outcomes SET created_at=?", (datetime.fromtimestamp(decision + 3701, tz=timezone.utc).isoformat(),))
        db.commit()

    # Next bar after exit (`decision + 3800 > decision + 3700`) immediately learns from the closed trade even without any external cron update!
    next_dec = decision + 3800
    sol_next = SimpleNamespace(symbol="SOLUSDT", opportunity_id="opp-sol-2", setup=signals.DAY_VERIFIED_LEAD_LAG_SETUP, atr_15m=1.0, bar_close_ts=next_dec, score=0.01)
    eth_next = SimpleNamespace(symbol="ETHUSDT", opportunity_id="opp-eth-2", setup=signals.DAY_VERIFIED_LEAD_LAG_SETUP, atr_15m=1.0, bar_close_ts=next_dec, score=0.02)
    pol_next, ord_next, aud_next = paper._paper_priority(tmp_path / "no_cron_yet.db", [eth_next, sol_next], next_dec, market_path=market, paper_path=runner.path)
    assert pol_next == "ADAPTIVE_PAPER_PRIORITY"
    assert aud_next["opp-sol-2"]["n"] == 1
    assert aud_next["opp-sol-2"]["role_learned_samples"] == 1
    assert aud_next["opp-sol-2"]["expected_net"] > 0.0
    assert ord_next[0].symbol == "SOLUSDT"
    with sqlite3.connect(market) as db:
        learned = db.execute("SELECT event_key FROM trade_learning_outcomes").fetchall()
        legacy_tables = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    assert learned == [("paper-close:opp-sol",)]
    assert "paper_trades" not in legacy_tables


def test_active_paper_role_adjustment_isolates_verified_paper_from_legacy_corrupt_rows(tmp_path):
    from backend.services.market_role_outcome_learner import get_active_paper_role_adjustment, record_trade_outcome

    paper_db = tmp_path / "verified_paper_execution.db"
    market_db = tmp_path / "mystic_trading.db"

    # Populate market_db with 20 retired legacy rows including -1.0 (-100%) dust write-offs + 1 synced VerifiedPaper trade
    for i in range(20):
        record_trade_outcome(
            market_db,
            trade_id=f"mystic_sell_BTC/USDT_{i}",
            buy_trade_id=f"mystic_buy_BTC/USDT_{i}",
            symbol="BTCUSDT",
            strategy="day",
            realized_pnl_pct=-1.0 if i < 5 else -0.02,
            hold_seconds=600,
            exit_reason="STOP_LOSS_EXIT",
            mfe_pct=None,
            mae_pct=None,
            market_regime="unknown",
            context_snapshot_json='{"mtf_state":"sustained_downtrend"}',
            execution_mode="paper",
        )
    record_trade_outcome(
        market_db,
        trade_id="paper-close:opp-synced-1",
        buy_trade_id="opp-synced-1",
        symbol="BTCUSDT",
        strategy="day",
        realized_pnl_pct=0.015,
        hold_seconds=3600,
        exit_reason="DAY_V2_VERIFIED_HORIZON_EXIT",
        mfe_pct=0.015,
        mae_pct=-0.002,
        market_regime="countertrend_rebound",
        context_snapshot_json='{"mtf_state":"countertrend_rebound"}',
        execution_mode="paper",
    )
    # Populate paper_db with the duplicate synced trade + a brand-new VerifiedPaper winning trade
    for tid, ret in (("paper-close:opp-synced-1", 0.015), ("paper-close:opp-fresh-2", 0.025)):
        record_trade_outcome(
            paper_db,
            trade_id=tid,
            buy_trade_id=tid,
            symbol="BTCUSDT",
            strategy="day",
            realized_pnl_pct=ret,
            hold_seconds=3600,
            exit_reason="DAY_V2_VERIFIED_HORIZON_EXIT",
            mfe_pct=ret,
            mae_pct=-0.002,
            market_regime="countertrend_rebound",
            context_snapshot_json='{"mtf_state":"countertrend_rebound"}',
            execution_mode="paper",
        )

    adj, samples = get_active_paper_role_adjustment([paper_db, market_db], "BTCUSDT", "day", {"mtf_state": "countertrend_rebound"})
    assert samples == 2
    assert adj > 0.0


@pytest.mark.asyncio
async def test_universe_quote_capture_dates_fresh_books_individually(monkeypatch):
    from backend.services import decision_book_tape
    from backend.services.protected_limit_execution import ExecutableBook, reset_book_identity

    symbols = ("BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT")
    stamps = {symbol: 1_800_000_000.0 + i for i, symbol in enumerate(symbols)}
    quotes = []

    async def shared_book(symbol, *, priority):
        assert priority == "exit"
        stamp = stamps[symbol]
        # ETH has an old source timestamp, despite a recent receive timestamp.
        age = 100.0 if symbol == "ETHUSDT" else 0.001
        return ExecutableBook(
            bids=[[100.0, 1.0]],
            asks=[[100.1, 1.0]],
            last_update_id=1,
            source_ts=stamp - age,
            receive_ts=stamp,
            exchange_ts=None,
        )

    monkeypatch.setattr(paper, "time", SimpleNamespace(time=iter(stamps.values()).__next__))
    monkeypatch.setattr(
        decision_book_tape,
        "record_paper_executable",
        lambda *_args, **kw: quotes.append(kw),
    )
    runner = SimpleNamespace(market="unused.db", _shared_book=shared_book)
    reset_book_identity()
    try:
        await paper.VerifiedPaper._record_universe_quotes(runner)
    finally:
        reset_book_identity()
    assert [q["symbol"] for q in quotes] == ["BTCUSDT", "SOLUSDT", "XRPUSDT"]
    for q in quotes:
        assert q["ts"] == stamps[q["symbol"]]
        assert q["book_age_sec"] == pytest.approx(0.001, abs=1e-6)
        assert q["source"] == "paper_executable_quote"


@pytest.mark.asyncio
async def test_arrival_book_does_not_publish_uncommitted_or_comparison_fill(tmp_path, monkeypatch):
    from backend.services import decision_book_tape

    market = tmp_path / "market.db"
    primary = paper.VerifiedPaper(market, cash=100, latency={"BUY": 0.0})
    baseline = paper.VerifiedPaper(market, cash=100, latency={"BUY": 0.0}, _baseline_path=tmp_path / "structural.db")
    filters = SimpleNamespace(step_size=0.1, min_qty=0.1, min_notional=1)
    captured = []

    async def preflight(**kwargs):
        return SimpleNamespace(passed=True, book_age_sec=0.01, protected_limit_price=10.05, executable_qty=2)

    async def arrival(symbol, *, priority):
        return SimpleNamespace(last_update_id=2, asks=[[10.02, 2]], bids=[[10.0, 4]])

    monkeypatch.setattr(paper, "run_protected_preflight", preflight)
    monkeypatch.setattr(paper, "_fetch_order_book", arrival)
    monkeypatch.setattr(paper, "assess_book_freshness", lambda *_args, **_kw: {"freshness_result": paper.FRESHNESS_FRESH, "book_age_ms": 12.0})
    monkeypatch.setattr(decision_book_tape, "record_paper_executable", lambda *_args, **kw: captured.append(kw))
    for runner in (primary, baseline):
        fill, reason = await runner._try_fill("ETHUSDT", "BUY", 1, 10, filters, budget=20)
        assert fill is not None and not reason
    assert len(captured) == 1
    assert captured[0]["source"] == "paper_executable_quote"
    assert captured[0]["book_age_sec"] == pytest.approx(0.012)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("engine", "setup", "symbol"),
    [(engine, setup, symbol) for engine, setup in ((paper.DAY, "BTC_LEAD_LAG_CATCHUP"), (paper.SCALP, "BTC_LEAD_LAG_SCALP")) for symbol in ("BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT")],
)
async def test_completed_partial_exit_training_uses_whole_lot(tmp_path, monkeypatch, engine, setup, symbol):
    from backend.services import ai_outcome_training_writer

    market = tmp_path / "market.db"
    with sqlite3.connect(market) as db:
        db.execute("CREATE TABLE sentinel (id INTEGER)")
    runner = paper.VerifiedPaper(market, cash=100, latency={})
    opened = time.time() - 4000.0
    buy = (2.0, 10.0, 0.02, opened, opened)
    with paper._connect(runner.path) as db, db:
        runner._trade(db, engine, symbol, setup, "BUY", "lot", buy)
        runner._trade(
            db,
            engine,
            symbol,
            setup,
            "SELL",
            "lot",
            (1.0, 8.0, 0.01, opened + 10, opened + 10),
            reason="STOP",
            pnl=-2.02,
        )
        db.execute(
            "INSERT INTO paper_positions VALUES (?,?,?,?,?,?,?,?,?,?,0,?)",
            (engine, symbol, setup, "lot", opened, 1.0, 10.0, 0.01, 11.0, 8.0, "STOP"),
        )
        pos = dict(db.execute("SELECT * FROM paper_positions WHERE opportunity='lot'").fetchone())

    async def get_filters(symbol):
        return SimpleNamespace(step_size=0.1, min_qty=0.1, min_notional=1)

    async def fill(*_args, **_kw):
        stamp = time.time()
        return (1.0, 11.0, 0.01, stamp, stamp), ""

    captured = []
    monkeypatch.setattr(runner.filters, "get_symbol_filters", get_filters)
    monkeypatch.setattr(runner, "_try_fill", fill)
    monkeypatch.setattr(ai_outcome_training_writer, "record_outcome_training_row", lambda **kw: captured.append(kw))
    await runner._exit(pos, 11.0, 8.0, time.time())
    assert len(captured) == 1
    row = captured[0]
    assert row["symbol"] == symbol
    assert row["strategy_id"] == ("day" if engine == paper.DAY else "scalp")
    assert row["explainability"]["setup_type"] == setup
    assert row["explainability"]["raw_exit_reason"] == "STOP"
    assert row["explainability"]["canonical_exit_reason"] == "STOP"
    assert row["explainability"]["mfe_pct"] is not None or row["explainability"]["mae_pct"] is not None
    if engine == paper.SCALP:
        assert row["features_json"] is None
    else:
        assert row["strategy_id"] == "day"
    assert row["net_profit_usd"] == pytest.approx(-1.04)
    assert row["net_profit_pct"] == pytest.approx(-1.04 / 20.02)
    assert row["exit_price"] == pytest.approx(9.5)
    assert row["gross_pnl_pct"] == pytest.approx(-0.05)
    with sqlite3.connect(market) as db:
        learned = db.execute("SELECT symbol, close_reason, event_key FROM trade_learning_outcomes").fetchall()
    assert learned == [(symbol, "STOP", "paper-close:lot")]


def test_scalp_learning_reads_verified_paper_even_when_legacy_sells_exist(tmp_path, paper_mode):
    from backend.services.scalp_v2.live_dashboard import live_closed_sell_count, live_trades

    market = tmp_path / "market.db"
    with sqlite3.connect(market) as db:
        db.execute(
            """CREATE TABLE paper_trades (
                id INTEGER PRIMARY KEY, trade_id TEXT, engine_id TEXT, symbol TEXT, side TEXT,
                quantity REAL, price REAL, fees_paid REAL, pnl REAL, pnl_pct REAL, exit_reason TEXT,
                created_at TEXT, timestamp TEXT, counts_toward_realized INTEGER, is_synthetic INTEGER
            )"""
        )
        db.execute("INSERT INTO paper_trades VALUES (1,'legacy','SCALP_V2','SOL/USDT','SELL',1,1,0,-1,0,'OLD','2026-12-04','2026-12-04',1,0)")
    runner = paper.VerifiedPaper(market, cash=100, latency={})
    with paper._connect(runner.path) as db, db:
        runner._trade(db, paper.SCALP, "ETHUSDT", "BTC_LEAD_LAG_SCALP", "BUY", "lot", (1.0, 10.0, 0.01, 10.0, 10.0))
        runner._trade(db, paper.SCALP, "ETHUSDT", "BTC_LEAD_LAG_SCALP", "SELL", "lot", (1.0, 11.0, 0.01, 20.0, 20.0), reason="STOP", pnl=0.9)
    trades = live_trades(str(market), limit=10)
    assert trades["count"] == 2
    assert {row["trade_id"] for row in trades["trades"]} == {"vpaper-1", "vpaper-2"}
    assert live_closed_sell_count(str(market)) == 1


async def test_order_boundary_blocks_entry_when_continuation_already_commands_exit(tmp_path, paper_mode, monkeypatch):
    """Regression: never buy a candidate whose own exit controller already evaluates 'exit' on the arrival book."""
    from backend.services import paper_position_management as ppm

    market = tmp_path / "market.db"
    market.write_bytes(b"")
    runner = paper.VerifiedPaper(market, cash=500, latency={"BUY": 0.0})
    filters = SimpleNamespace(step_size=0.1, min_qty=0.1, min_notional=10)
    cfg = SimpleNamespace(scalp_live_max_notional=0, daily_loss_limit_pct=0.02, max_consecutive_losses=3, breaker_recovery_sec=120, circuit_breaker_epoch="")

    async def get_filters(_):
        return filters

    async def ask(_):
        return 50.0, 0.01

    async def preflight(**_kwargs):
        return SimpleNamespace(
            passed=True,
            book_age_sec=0.01,
            best_bid=49.98,
            best_ask=50.0,
            expected_avg_fill=50.0,
            protected_limit_price=50.05,
            executable_qty=10.0,
            spread_pct=0.0004,
            price_impact_pct=0.0,
        )

    async def arrival(symbol, *, priority):
        return SimpleNamespace(last_update_id=11, asks=[[50.0, 10.0]], bids=[[49.98, 10.0]])

    runner.filters.get_symbol_filters = get_filters
    monkeypatch.setattr(paper, "run_protected_preflight", preflight)
    monkeypatch.setattr(paper, "_fetch_order_book", arrival)
    monkeypatch.setattr(paper, "assess_book_freshness", lambda *_, **_kw: {"freshness_result": paper.FRESHNESS_FRESH, "book_age_ms": 5.0})

    now_bar = int(time.time()) // 60 * 60
    bad_sig = SimpleNamespace(symbol="SOLUSDT", setup="STRUCTURED_PULLBACK_RECLAIM", opportunity_id="bad-cont", atr_15m=0.5, bar_close_ts=now_bar)
    good_sig = SimpleNamespace(symbol="ETHUSDT", setup="RANGE_BOUNCE", opportunity_id="good-cont", atr_15m=5.0, bar_close_ts=now_bar)

    def fake_terminal(_mkt, *, symbol, unrealized_net, **_kw):
        return (unrealized_net - 0.0005) if symbol == "SOLUSDT" else (unrealized_net + 0.0020)

    monkeypatch.setattr(ppm, "continuation_terminal", fake_terminal)
    await runner._candidate(paper.DAY, bad_sig, ask, cfg, False)
    await runner._candidate(paper.DAY, good_sig, ask, cfg, False)

    with closing(sqlite3.connect(runner.path)) as db:
        decs = dict(db.execute("SELECT opportunity, result FROM paper_decisions").fetchall())
        open_syms = [r[0] for r in db.execute("SELECT symbol FROM paper_positions").fetchall()]
    assert decs["bad-cont"] == "PAPER_FILLED"
    assert decs["good-cont"] == "PAPER_FILLED"
    assert set(open_syms) == {"SOLUSDT", "ETHUSDT"}


@pytest.mark.asyncio
async def test_forecast_sign_does_not_veto_a_feasible_paper_entry(tmp_path, paper_mode, monkeypatch):
    market = tmp_path / "market.db"
    market.write_bytes(b"")
    runner = paper.VerifiedPaper(market, cash=500, latency={"BUY": 0.0})
    filters = SimpleNamespace(step_size=0.1, min_qty=0.1, min_notional=10)
    cfg = SimpleNamespace(scalp_live_max_notional=0, daily_loss_limit_pct=0.02, max_consecutive_losses=3, breaker_recovery_sec=120, circuit_breaker_epoch="")
    now_bar = int(time.time()) // 60 * 60

    async def get_filters(_):
        return filters

    async def ask(_):
        return 50.0, 0.01

    async def preflight(**_kwargs):
        return SimpleNamespace(
            passed=True,
            book_age_sec=0.01,
            best_bid=49.99,
            best_ask=50.0,
            expected_avg_fill=50.0,
            protected_limit_price=50.05,
            executable_qty=10.0,
            spread_pct=0.0002,
            price_impact_pct=0.0,
        )

    async def arrival(symbol, *, priority):
        return SimpleNamespace(last_update_id=11, asks=[[50.0, 10.0]], bids=[[49.99, 10.0]])

    runner.filters.get_symbol_filters = get_filters
    monkeypatch.setattr(paper, "run_protected_preflight", preflight)
    monkeypatch.setattr(paper, "_fetch_order_book", arrival)
    monkeypatch.setattr(paper, "assess_book_freshness", lambda *_, **_kw: {"freshness_result": paper.FRESHNESS_FRESH, "book_age_ms": 5.0})

    forecasts = {
        "neg-eth": {"expected_net": -0.0044, "economic_authority": "ACTIVE_PAPER"},
        "pos-sol": {"expected_net": 0.0031, "economic_authority": "ACTIVE_PAPER"},
    }
    with closing(sqlite3.connect(runner.path)) as db, db:
        db.execute(
            "INSERT INTO paper_entry_priority VALUES (?,?,?,?,?,?,?)",
            (paper.DAY, now_bar, time.time(), "ADAPTIVE_PAPER_PRIORITY", "[]", "[]", json.dumps(forecasts)),
        )
    neg = SimpleNamespace(symbol="ETHUSDT", setup="STRUCTURED_PULLBACK_RECLAIM", opportunity_id="neg-eth", atr_15m=5.0, bar_close_ts=now_bar)
    pos = SimpleNamespace(symbol="SOLUSDT", setup="VWAP_REVERSION", opportunity_id="pos-sol", atr_15m=0.4, bar_close_ts=now_bar)
    await runner._candidate(paper.DAY, neg, ask, cfg, False)
    await runner._candidate(paper.DAY, pos, ask, cfg, False)
    with closing(sqlite3.connect(runner.path)) as db:
        decs = dict(db.execute("SELECT opportunity, result FROM paper_decisions").fetchall())
        open_syms = [r[0] for r in db.execute("SELECT symbol FROM paper_positions WHERE COALESCE(dust,0)=0").fetchall()]
    assert decs["neg-eth"] == "PAPER_FILLED"
    assert decs["pos-sol"] == "PAPER_FILLED"
    assert set(open_syms) == {"ETHUSDT", "SOLUSDT"}


@pytest.mark.asyncio
async def test_paper_buy_honors_verified_symbol_cooldown(tmp_path, paper_mode, monkeypatch):
    market = tmp_path / "market.db"
    market.write_bytes(b"")
    runner = paper.VerifiedPaper(market, cash=500, latency={"BUY": 0.0, "SELL": 0.0})
    filters = SimpleNamespace(step_size=0.1, min_qty=0.1, min_notional=10)
    cfg = SimpleNamespace(scalp_live_max_notional=0, daily_loss_limit_pct=0.02, max_consecutive_losses=3, breaker_recovery_sec=120, circuit_breaker_epoch="")
    now_bar = int(time.time()) // 60 * 60

    async def get_filters(_):
        return filters

    async def ask(_):
        return 50.0, 0.01

    async def fill_fn(symbol, side, qty, *_a, **_k):
        ts = time.time()
        px = 50.0 if side == "BUY" else 49.5
        return (1.0, px, 0.01, ts, ts), ""

    runner.filters.get_symbol_filters = get_filters
    monkeypatch.setattr(runner, "_try_fill", fill_fn)
    first = SimpleNamespace(symbol="ETHUSDT", setup="BTC_LEAD_LAG_CATCHUP", opportunity_id="cool-1", atr_15m=1.0, bar_close_ts=now_bar)
    second = SimpleNamespace(symbol="ETHUSDT", setup="BTC_LEAD_LAG_CATCHUP", opportunity_id="cool-2", atr_15m=1.0, bar_close_ts=now_bar + 60)
    await runner._candidate(paper.DAY, first, ask, cfg, False)
    pos = paper.status(market)["positions"][0]
    await runner._exit(pos, 48.0, 48.0, time.time() + 10)
    await runner._candidate(paper.DAY, second, ask, cfg, False)
    with closing(sqlite3.connect(runner.path)) as db:
        decs = dict(db.execute("SELECT opportunity, result FROM paper_decisions").fetchall())
    assert decs["cool-1"] == "PAPER_FILLED"
    assert decs["cool-2"] == "PAPER_VERIFIED_COOLDOWN"


@pytest.mark.asyncio
async def test_structure_opportunity_retries_after_cooldown_reject(tmp_path, paper_mode, monkeypatch):
    market = tmp_path / "market.db"
    market.write_bytes(b"")
    runner = paper.VerifiedPaper(market, cash=500, latency={"BUY": 0.0, "SELL": 0.0})
    filters = SimpleNamespace(step_size=0.1, min_qty=0.1, min_notional=10)
    cfg = SimpleNamespace(scalp_live_max_notional=0, daily_loss_limit_pct=0.02, max_consecutive_losses=3, breaker_recovery_sec=120, circuit_breaker_epoch="")
    now_bar = int(time.time()) // 60 * 60

    async def get_filters(_):
        return filters

    async def ask(_):
        return 50.0, 0.01

    async def fill_fn(symbol, side, qty, *_a, **_k):
        ts = time.time()
        px = 50.0 if side == "BUY" else 49.5
        return (1.0, px, 0.01, ts, ts), ""

    runner.filters.get_symbol_filters = get_filters
    monkeypatch.setattr(runner, "_try_fill", fill_fn)
    first = SimpleNamespace(symbol="ETHUSDT", setup="BTC_LEAD_LAG_CATCHUP", opportunity_id="struct-eth-open", atr_15m=1.0, bar_close_ts=now_bar)
    await runner._candidate(paper.DAY, first, ask, cfg, False)
    pos = paper.status(market)["positions"][0]
    await runner._exit(pos, 48.0, 48.0, time.time() + 10)
    cooled = SimpleNamespace(symbol="ETHUSDT", setup="BREAKOUT_CONTINUATION", opportunity_id="struct-eth", atr_15m=1.0, bar_close_ts=now_bar + 900)
    await runner._candidate(paper.DAY, cooled, ask, cfg, False)
    with closing(sqlite3.connect(runner.path)) as db:
        assert db.execute("SELECT result FROM paper_decisions WHERE opportunity='struct-eth'").fetchone()[0] == "PAPER_VERIFIED_COOLDOWN"
        assert db.execute("SELECT COUNT(*) FROM paper_positions").fetchone()[0] == 0
    assert runner._undecided_signals([cooled]) == []
    later = SimpleNamespace(symbol="ETHUSDT", setup="BREAKOUT_CONTINUATION", opportunity_id="struct-eth", atr_15m=1.0, bar_close_ts=now_bar + 1800)
    retryable = runner._undecided_signals([later])
    assert [sig.opportunity_id for sig in retryable] == ["struct-eth"]
    monkeypatch.setattr(paper, "is_symbol_on_verified_cooldown", lambda *_a, **_k: False)
    await runner._candidate(paper.DAY, later, ask, cfg, False)
    with closing(sqlite3.connect(runner.path)) as db:
        assert db.execute("SELECT result FROM paper_decisions WHERE opportunity='struct-eth'").fetchone()[0] == "PAPER_FILLED"
        assert db.execute("SELECT COUNT(*) FROM paper_positions").fetchone()[0] == 1
    assert runner._undecided_signals([later]) == []


@pytest.mark.asyncio
async def test_missing_orderbook_does_not_seal_paper_opportunity(tmp_path, paper_mode, monkeypatch):
    market = tmp_path / "market.db"
    market.write_bytes(b"")
    runner = paper.VerifiedPaper(market, cash=500, latency={"BUY": 0.0, "SELL": 0.0})
    filters = SimpleNamespace(step_size=0.1, min_qty=0.1, min_notional=10)
    cfg = SimpleNamespace(scalp_live_max_notional=0, daily_loss_limit_pct=0.02, max_consecutive_losses=3, breaker_recovery_sec=120, circuit_breaker_epoch="")
    now_bar = int(time.time()) // 60 * 60

    async def get_filters(_):
        return filters

    async def ask(_):
        return 50.0, 0.01

    calls = {"n": 0}

    async def fill_fn(symbol, side, qty, *_a, **_k):
        calls["n"] += 1
        if calls["n"] == 1:
            return None, "ORDERBOOK_MISSING"
        ts = time.time()
        return (1.0, 50.0, 0.01, ts, ts), ""

    runner.filters.get_symbol_filters = get_filters
    monkeypatch.setattr(runner, "_try_fill", fill_fn)
    sig = SimpleNamespace(symbol="SOLUSDT", setup="EARLY_TREND_CONTINUATION", opportunity_id="book-miss-1", atr_15m=1.0, bar_close_ts=now_bar)
    await runner._candidate(paper.DAY, sig, ask, cfg, False)
    with closing(sqlite3.connect(runner.path)) as db:
        assert db.execute("SELECT COUNT(*) FROM paper_decisions").fetchone()[0] == 0
        assert db.execute("SELECT COUNT(*) FROM paper_positions").fetchone()[0] == 0
    await runner._candidate(paper.DAY, sig, ask, cfg, False)
    with closing(sqlite3.connect(runner.path)) as db:
        assert db.execute("SELECT result FROM paper_decisions WHERE opportunity='book-miss-1'").fetchone()[0] == "PAPER_FILLED"
        assert db.execute("SELECT COUNT(*) FROM paper_positions").fetchone()[0] == 1


def test_missing_feature_health_is_not_treated_as_weak():
    from backend.services.day_outcome_attribution import classify_outcome_reason

    missing = classify_outcome_reason(
        explainability={"setup_type": "STRUCTURED_PULLBACK_RECLAIM"},
        net_profit_pct=-0.01,
        close_reason="DAY_V2_STRUCTURAL_INVALIDATION",
    )
    weak = classify_outcome_reason(
        explainability={"feature_health_score": 0.2},
        net_profit_pct=-0.01,
        close_reason="DAY_V2_STRUCTURAL_INVALIDATION",
    )
    failed = classify_outcome_reason(
        explainability={"feature_health_pass": False, "feature_health_score": 0.9},
        net_profit_pct=-0.01,
        close_reason="DAY_V2_STRUCTURAL_INVALIDATION",
    )
    assert missing != "FEATURE_HEALTH_WEAK"
    assert weak == "FEATURE_HEALTH_WEAK"
    assert failed == "FEATURE_HEALTH_WEAK"


def test_paper_training_backfill_restores_exit_labels(tmp_path, paper_mode):
    from backend.services.ai_canonical_storage import ensure_ai_canonical_tables

    market = tmp_path / "market.db"
    ensure_ai_canonical_tables(market, force=True)
    runner = paper.VerifiedPaper(market, cash=100, latency={})
    opened = time.time() - 120.0
    closed = time.time()
    stamp = datetime.fromtimestamp(closed, timezone.utc).isoformat()
    with paper._connect(runner.path) as db, db:
        runner._trade(db, paper.DAY, "SOLUSDT", "STRUCTURED_PULLBACK_RECLAIM", "BUY", "opp-label", (1.0, 60.0, 0.02, opened, opened))
        runner._trade(
            db,
            paper.DAY,
            "SOLUSDT",
            "STRUCTURED_PULLBACK_RECLAIM",
            "SELL",
            "opp-label",
            (1.0, 59.4, 0.02, closed, closed),
            reason="DAY_V2_STRUCTURAL_INVALIDATION",
            pnl=-0.64,
        )
        db.execute(
            """
            INSERT INTO paper_execution_chain (
                opportunity, prediction_id, decision_id, engine_id, strategy, symbol, setup,
                decision_at, decision_result, chain_status, entry_context_json
            ) VALUES (?,?,?,?,?,?,?,?,?,?,?)
            """,
            (
                "opp-label",
                "pred-label",
                "pred-label",
                paper.DAY,
                "DAY_V2",
                "SOLUSDT",
                "STRUCTURED_PULLBACK_RECLAIM",
                int(opened),
                "PAPER_FILLED",
                "ROUND_TRIP_CLOSED",
                json.dumps({"setup": "STRUCTURED_PULLBACK_RECLAIM", "frozen_features": {"pm_anchor": 59.9}, "order_flow_bar": {"imbalance": -0.1}}),
            ),
        )
    with sqlite3.connect(market) as db:
        db.execute(
            """
            INSERT INTO ai_outcome_training_rows (
                symbol, opened_at_utc, closed_at_utc, hold_seconds, strategy_id,
                context_json, score_components_json, net_pnl_pct, outcome_label, good_bad_memory_class,
                ingested_at_utc
            ) VALUES (?,?,?,?,?,?,?,?,?,?,?)
            """,
            (
                "SOL/USDT",
                datetime.fromtimestamp(opened, timezone.utc).isoformat(),
                stamp,
                120.0,
                "day",
                json.dumps({"setup": "STRUCTURED_PULLBACK_RECLAIM", "mfe_pct": 0.004, "mae_pct": 0.01}),
                json.dumps(
                    {
                        "close_reason": "DAY_V2_STRUCTURAL_INVALIDATION",
                        "canonical_exit_reason": "NET_PROFIT_EXIT",
                        "raw_exit_reason": "DAY_V2_STRUCTURAL_INVALIDATION",
                        "outcome_attribution_reason": "FEATURE_HEALTH_WEAK",
                    }
                ),
                -0.01,
                0,
                "BAD",
                stamp,
            ),
        )
        db.commit()
    with paper._connect(runner.path) as db:
        paper._backfill_training_trade_features(market, db)
    with sqlite3.connect(market) as db:
        ctx = json.loads(db.execute("SELECT context_json FROM ai_outcome_training_rows").fetchone()[0])
        score = json.loads(db.execute("SELECT score_components_json FROM ai_outcome_training_rows").fetchone()[0])
    assert ctx["trade_features"]["frozen_features"]["pm_anchor"] == 59.9
    assert score["canonical_exit_reason"] == "THESIS_INVALIDATION_EXIT"
    assert score["raw_exit_reason"] == "DAY_V2_STRUCTURAL_INVALIDATION"
    assert score["outcome_attribution_reason"] != "FEATURE_HEALTH_WEAK"
