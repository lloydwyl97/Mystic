"""The paper book, not the legacy ledger, is the operator status."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from backend.services.spread_book_telemetry import book_payload
from backend.services.verified_paper_authority import (
    apply_dashboard_authority,
    apply_day_health_authority,
    apply_performance_authority,
    apply_status_authority,
    read_verified_paper_view,
    reconcile_execution_chains,
    record_deployed_provenance,
    verified_display_context,
    verified_positions_payload,
    verified_risk_view,
)
from backend.services.verified_paper_execution import SCHEMA, VerifiedPaper


def _enable(monkeypatch) -> None:
    monkeypatch.setenv("MYSTIC_VERIFIED_PAPER_ENABLED", "true")
    monkeypatch.setenv("MYSTIC_TRADING_MODE", "paper")
    monkeypatch.setenv("TRADING_MODE", "paper")
    monkeypatch.setenv("EXECUTION_MODE", "paper")
    monkeypatch.setenv("LIVE_EXECUTION", "false")
    monkeypatch.setenv("LIVE_TRADES_ALLOWED", "false")
    monkeypatch.setenv("FULL_LIVE_CONFIRMED", "false")
    monkeypatch.setenv("SCALP_LIVE", "false")
    monkeypatch.setenv("SCALP_LIVE_ARMED", "false")


def _ledger(tmp_path: Path) -> Path:
    market = tmp_path / "mystic_trading.db"
    sqlite3.connect(market).close()
    paper = VerifiedPaper(market)
    with sqlite3.connect(paper.path) as db:
        db.execute("UPDATE paper_account SET principal=?, cash=?, high=? WHERE id=1", (957.97726954, 889.43698483, 957.97726954))
        db.commit()
    return market


def test_status_uses_paper_equity_and_keeps_the_ledger(tmp_path, monkeypatch):
    _enable(monkeypatch)
    market = _ledger(tmp_path)
    payload = apply_status_authority(
        {
            "cash_balance": 957.98,
            "total_equity": 961.92,
            "principal": 1046.64,
            "effective_entry_permitted": True,
            "account_status": "HEALTHY",
            "trading_paused": False,
            "day_mode_display": "DAY LIVE",
            "scalp_mode_display": "SCALP DISABLED",
            "operator_mode_labels": {"day": "DAY LIVE", "scalp": "SCALP DISABLED"},
        },
        market,
    )
    assert payload["authoritative_book"] == "verified_paper"
    assert payload["cash_balance"] == 889.43698483
    assert payload["available_balance"] == 889.43698483
    assert payload["total_equity"] < 890.92
    assert payload["effective_entry_permitted"] is True
    assert payload["active_breaker"] is None
    assert payload["trading_paused"] is False
    assert payload["legacy_portfolio_ledger"]["total_equity"] == 961.92
    assert payload["legacy_portfolio_ledger"]["book"] == "portfolio_engine_ledger"
    assert payload["entry_recovery"]["reset_required"] is False
    assert payload["entry_recovery"]["shortfall"] > 0
    assert payload["day_mode_display"] == "DAY PAPER"
    assert payload["scalp_mode_display"] == "SCALP PAPER"
    assert payload["operator_mode_labels"] == {"day": "DAY PAPER", "scalp": "SCALP PAPER"}
    assert payload["account_execution_mode"] == "paper"
    assert "two_engine_capital" not in payload or payload.get("two_engine_capital", {}).get("book") != "portfolio_engine_ledger"


def test_status_capital_uses_the_paper_book(tmp_path, monkeypatch):
    _enable(monkeypatch)
    market = _ledger(tmp_path)
    payload = apply_status_authority(
        {
            "cash_balance": 957.98,
            "total_equity": 961.92,
            "principal": 1046.64,
            "two_engine_capital": {"total_account_equity": 961.92, "free_cash": 957.98, "book": "portfolio_engine_ledger"},
        },
        market,
    )
    assert payload["two_engine_capital"]["book"] == "verified_paper"
    assert payload["two_engine_capital"]["total_account_equity"] == payload["total_equity"]
    assert payload["two_engine_capital"]["free_cash"] == payload["cash_balance"]
    assert payload["legacy_portfolio_ledger"]["two_engine_capital"]["total_account_equity"] == 961.92
    assert payload["legacy_portfolio_ledger"]["two_engine_capital"]["book"] == "portfolio_engine_ledger"


def test_open_position_and_reservation_reduce_sleeve_remaining(tmp_path, monkeypatch):
    _enable(monkeypatch)
    market = _ledger(tmp_path)
    paper = market.with_name("verified_paper_execution.db")
    with sqlite3.connect(paper) as db:
        db.execute(
            "INSERT INTO paper_positions VALUES (?,?,?,?,?,?,?,?,?,?,0,NULL)",
            ("DAY_V2", "ETHUSDT", "VWAP_REVERSION", "opp-open", 1, 0.1, 2000, 0.04, 2000, 1900),
        )
        db.execute(
            """
            CREATE TABLE day_entry_reservations (
                reservation_id TEXT, sleeve TEXT, notional_usd REAL, expires_at REAL, status TEXT
            )
            """
        )
        db.execute("INSERT INTO day_entry_reservations VALUES ('r1','DAY_V2',50,4102444800,'ACTIVE')")
        db.commit()
    payload = apply_status_authority(
        {"cash_balance": 1, "total_equity": 1, "two_engine_capital": {"total_account_equity": 1, "free_cash": 1}},
        market,
    )
    cap = payload["two_engine_capital"]
    assert cap["day_committed"] == pytest.approx(250.0, abs=0.02)
    assert cap["day_remaining"] == pytest.approx(cap["day_target"] - cap["day_committed"], abs=0.02)
    assert cap["scalp_committed"] == 0
    assert cap["day_remaining"] < cap["day_target"]


def test_day_health_uses_the_paper_book_not_the_legacy_reject(tmp_path, monkeypatch):
    _enable(monkeypatch)
    market = _ledger(tmp_path)
    paper = market.with_name("verified_paper_execution.db")
    with sqlite3.connect(paper) as db:
        db.execute("UPDATE paper_account SET high=cash")
        db.execute(
            "INSERT INTO paper_decisions VALUES (?,?,?,?,?,?,?)",
            ("opp-1", "DAY_V2", "ETHUSDT", "PAPER_BTC_15M_IMPULSE", 10.0, 10.0, "PAPER_FILLED"),
        )
        db.commit()
    health = apply_day_health_authority(
        {"cash_balance": 957.9773, "capital_idle_reason": "LEGACY_SETUP_DISABLED", "open_positions_count": 0},
        market,
    )
    assert health["cash_balance"] == 889.437
    assert health["capital_idle_reason"] == "PAPER_FILLED"
    assert health["legacy_idle_reason"] == "LEGACY_SETUP_DISABLED"
    assert health["authoritative_book"] == "verified_paper"


def test_day_health_reports_current_account_block_ahead_of_previous_fill(tmp_path, monkeypatch):
    _enable(monkeypatch)
    market = _ledger(tmp_path)
    with sqlite3.connect(market.with_name("verified_paper_execution.db")) as db:
        db.execute("INSERT INTO paper_decisions VALUES ('opp-1','DAY_V2','BTCUSDT','setup',10,10,'PAPER_FILLED')")
    health = apply_day_health_authority({"day_entry_enabled": True, "capital_deployable": True}, market)
    assert health["capital_idle_reason"] == "PAPER_FILLED"
    assert health["no_trade_reason"] is None
    assert health["day_entry_enabled"] is True
    assert health["capital_deployable"] is True


def test_day_health_keeps_operator_pause_and_does_not_repeat_a_cleared_reject(tmp_path, monkeypatch):
    _enable(monkeypatch)
    market = _ledger(tmp_path)
    with sqlite3.connect(market.with_name("verified_paper_execution.db")) as db:
        db.execute("UPDATE paper_account SET high=cash")
        db.execute("INSERT INTO paper_decisions VALUES ('opp-1','DAY_V2','BTCUSDT','setup',10,10,'PAPER_ACCOUNT_BREAKER')")
    with sqlite3.connect(market) as db:
        db.execute("CREATE TABLE portfolio_engine_ledger (id INTEGER, kill_switch_mode TEXT, kill_switch_reason TEXT)")
        db.execute("INSERT INTO portfolio_engine_ledger VALUES (1,'PAUSE_BUYS','operator')")
    paused = apply_day_health_authority({}, market)
    assert paused["day_entry_enabled"] is False
    assert paused["capital_idle_reason"] == "PAPER_OPERATOR_PAUSE"
    with sqlite3.connect(market) as db:
        db.execute("UPDATE portfolio_engine_ledger SET kill_switch_mode='RESUME'")
    resumed = apply_day_health_authority({"capital_idle_reason": "PAPER_OPERATOR_PAUSE"}, market)
    assert resumed["day_entry_enabled"] is True
    assert resumed["capital_idle_reason"] == "PAPER_ENTRIES_PERMITTED"
    assert resumed["latest_paper_decision"] == "PAPER_ACCOUNT_BREAKER"


def test_dashboard_snapshot_names_the_legacy_book(tmp_path, monkeypatch):
    _enable(monkeypatch)
    market = _ledger(tmp_path)
    snapshot = apply_dashboard_authority(
        {
            "risk": {"cash_balance": 957.98, "total_equity": 961.92, "account_status": "HEALTHY", "trading_paused": False},
            "operator": {"effective_entry_permitted": True, "kill_switch": "RESUME"},
            "positions": {"positions": [{"symbol": "SOL/USDT"}], "count": 1, "source": "portfolio_engine_canonical"},
            "performance": {"performance": {"realized_pnl": 973.98, "principal": 1046.64}},
        },
        market,
    )
    assert snapshot["risk"]["cash_balance"] == 889.43698483
    assert snapshot["risk"]["trading_paused"] is False
    assert snapshot["operator"]["effective_entry_permitted"] is True
    assert snapshot["positions"]["source"] == "verified_paper"
    assert snapshot["performance"]["performance"]["realized_pnl"] == 0.0
    assert snapshot["legacy_portfolio_ledger"]["risk"]["total_equity"] == 961.92
    assert snapshot["operator"]["mode"] == "PAPER"
    assert snapshot["day_mode_display"] == "DAY PAPER"
    assert snapshot["scalp_mode_display"] == "SCALP PAPER"


def test_authority_is_inactive_when_paper_is_disabled(tmp_path, monkeypatch):
    monkeypatch.setenv("MYSTIC_VERIFIED_PAPER_ENABLED", "false")
    market = _ledger(tmp_path)
    payload = {"cash_balance": 961.92, "effective_entry_permitted": True}
    assert apply_status_authority(payload, market)["cash_balance"] == 961.92


def test_missing_chain_is_rebuilt_once(tmp_path, monkeypatch):
    _enable(monkeypatch)
    market = _ledger(tmp_path)
    paper = VerifiedPaper(market).path
    with sqlite3.connect(paper) as db:
        db.row_factory = sqlite3.Row
        db.execute(
            """
            INSERT INTO paper_trades(
                engine_id, symbol, setup, side, quantity, price, fee, timestamp, submitted, filled,
                opportunity, exit_reason, pnl, counts_toward_realized, is_synthetic, mode
            ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
            """,
            ("DAY_V2", "SOLUSDT", "BTC_LEAD_LAG_CATCHUP", "BUY", 1, 60, 0.01, "2026-12-04T15:01:00+00:00", 1, 1, "OPP1", None, None, 0, 0, "paper"),
        )
        db.execute(
            """
            INSERT INTO paper_trades(
                engine_id, symbol, setup, side, quantity, price, fee, timestamp, submitted, filled,
                opportunity, exit_reason, pnl, counts_toward_realized, is_synthetic, mode
            ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
            """,
            ("DAY_V2", "SOLUSDT", "BTC_LEAD_LAG_CATCHUP", "SELL", 1, 59, 0.01, "2026-12-04T16:01:00+00:00", 2, 2, "OPP1", "DAY_V2_LEARNED_CONTINUATION", -1.5, 1, 0, "paper"),
        )
        assert reconcile_execution_chains(db) == 1
        assert reconcile_execution_chains(db) == 0
        row = db.execute("SELECT chain_status, entry_fill_id FROM paper_execution_chain WHERE opportunity='OPP1'").fetchone()
        assert row["chain_status"] == "ROUND_TRIP_CLOSED"
        assert row["entry_fill_id"] is not None
        db.commit()
    view = read_verified_paper_view(market)
    assert view["realized_pnl"] == -1.5
    assert view["sells"] == 1
    assert view["current_code_realized_pnl"] == 0.0
    assert view["current_code_sells"] == 0


def test_provenance_does_not_touch_an_empty_sentinel_or_old_boundaries(tmp_path):
    empty = tmp_path / "market.db"
    empty.write_bytes(b"")
    assert record_deployed_provenance(empty) is None
    assert empty.read_bytes() == b""

    market = tmp_path / "mystic_trading.db"
    with sqlite3.connect(market) as db:
        db.execute(
            """
            CREATE TABLE strategy_version_boundaries (
                engine_id TEXT, strategy_version TEXT, entry_contract_version TEXT,
                exit_contract_version TEXT, code_sha TEXT, started_at_utc TEXT
            )
            """
        )
        db.execute("INSERT INTO strategy_version_boundaries VALUES ('DAY_V2','v','e','x','2dbf59d','2026-09-30T03:20:09+00:00')")
        db.commit()
    assert record_deployed_provenance(market)
    first = sqlite3.connect(market).execute("SELECT recorded_at, scalp_verified_hold_min FROM strategy_deploy_provenance").fetchone()
    record_deployed_provenance(market)
    second = sqlite3.connect(market).execute("SELECT recorded_at, scalp_verified_hold_min FROM strategy_deploy_provenance").fetchone()
    assert first == second
    assert second[1] == 30.0
    assert sqlite3.connect(market).execute("SELECT code_sha FROM strategy_version_boundaries").fetchone()[0] == "2dbf59d"


def test_fee_adjusted_positions_match_equity_and_leave_balances_unchanged(tmp_path, monkeypatch):
    _enable(monkeypatch)
    market = _ledger(tmp_path)
    paper = VerifiedPaper(market)
    with sqlite3.connect(paper.path) as db:
        before = db.execute("SELECT principal, cash FROM paper_account WHERE id=1").fetchone()
        db.execute(
            "INSERT INTO paper_positions VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            ("DAY_V2", "BTCUSDT", "BTC_LEAD_LAG_CATCHUP", "OPP", 1.0, 0.01, 100.0, 0.002, 110.0, 100.0, 0, None),
        )
        db.commit()
    view = read_verified_paper_view(market)
    after = sqlite3.connect(paper.path).execute("SELECT principal, cash FROM paper_account WHERE id=1").fetchone()
    assert after == before
    assert abs(view["cash_balance"] + view["positions_value"] - view["total_equity"]) < 1e-9
    payload = apply_status_authority({"cash_balance": 1.0, "total_equity": 2.0, "principal": 1046.64, "realized_pnl": 9.0}, market)
    assert abs(payload["reconciliation"]["cash_positions_gap"]) < 1e-9
    assert payload["reconciliation"]["legacy_principal"] == 1046.64
    assert payload["reconciliation"]["authoritative_book"] == "verified_paper"
    assert payload["principal"] == before[0]


def test_spread_bps_use_the_mid_and_not_a_percent_label():
    btc = book_payload(bid=46224.92, ask=46225.67, source="test", timestamp=1_797_000_000)
    eth = book_payload(bid=1429.25, ask=1429.45, source="test", timestamp=1_797_000_000)
    assert btc["spread_bps"] == round((46225.67 - 46224.92) / ((46224.92 + 46225.67) / 2) * 10000, 6)
    assert eth["spread_bps"] == round((1429.45 - 1429.25) / ((1429.25 + 1429.45) / 2) * 10000, 6)
    assert btc["spread_bps"] < 0.2
    assert 1.3 < eth["spread_bps"] < 1.5
    assert SCHEMA


def test_paper_aliases_presentation_and_operator_pause(tmp_path, monkeypatch):
    _enable(monkeypatch)
    market = _ledger(tmp_path)
    paper = market.with_name("verified_paper_execution.db")
    with sqlite3.connect(market) as db:
        db.execute("CREATE TABLE portfolio_engine_ledger (id INTEGER, kill_switch_mode TEXT, kill_switch_reason TEXT)")
        db.execute("INSERT INTO portfolio_engine_ledger VALUES (1,'PAUSE_BUYS','operator')")
    with sqlite3.connect(paper) as db:
        db.execute(
            "INSERT INTO paper_positions VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            ("DAY_V2", "BTCUSDT", "VWAP_REVERSION", "dust", 1, 0.001, 100, 0.001, 110, 100, 1, None),
        )
    legacy = {"primary_result_label": "LIVE", "primary_result_usd": 999}
    out = apply_status_authority({"cash_usdt": 999, "pnl_presentation": legacy, "dust_market_value": 99}, market)
    assert out["cash_usdt"] == out["cash_balance"]
    assert out["net_liquidatable_equity"] == out["total_equity"]
    assert out["dust_pending_positions_current"] == 1
    assert out["dust_market_value"] == pytest.approx(out["positions_value"])
    assert out["positions"] == []
    assert out["dust_positions"][0]["symbol"] == "BTCUSDT"
    assert out["effective_entry_permitted"] is False
    assert out["pause_reason"] == "PAPER_OPERATOR_PAUSE"
    assert out["pnl_presentation"]["primary_result_usd"] == out["realized_pnl"]
    assert out["pnl_presentation"]["book"] == "verified_paper"
    assert out["legacy_portfolio_ledger"]["pnl_presentation"] == legacy
    perf = apply_performance_authority({"pnl_presentation": legacy}, market)
    assert perf["pnl_presentation"]["primary_result_usd"] == perf["performance"]["realized_pnl"]
    assert perf["legacy_pnl_presentation"] == legacy
    dash = apply_dashboard_authority({"performance": {"pnl_presentation": legacy}}, market)
    assert dash["performance"]["pnl_presentation"]["primary_result_usd"] == dash["performance"]["performance"]["realized_pnl"]
    assert dash["legacy_portfolio_ledger"]["pnl_presentation"] == legacy


def test_verified_views_agree_with_positions_dust_and_fills(tmp_path, monkeypatch):
    from backend.config.trading_economics import taker_fee_for

    _enable(monkeypatch)
    market = _ledger(tmp_path)
    paper = market.with_name("verified_paper_execution.db")
    with sqlite3.connect(paper) as db:
        db.execute("INSERT INTO paper_positions VALUES (?,?,?,?,?,?,?,?,?,?,0,NULL)", ("DAY_V2", "BTCUSDT", "setup", "a", 1, 0.001, 40000, 0.008, 41000, 39000))
        db.execute("INSERT INTO paper_positions VALUES (?,?,?,?,?,?,?,?,?,?,0,NULL)", ("SCALP_V2", "SOLUSDT", "setup", "b", 1, 1, 60, 0.012, 61, 59))
        db.execute("INSERT INTO paper_positions VALUES (?,?,?,?,?,?,?,?,?,?,1,NULL)", ("DAY_V2", "XRPUSDT", "setup", "c", 1, 0.5, 0.8, 0.00008, 0.8, 0.7))
        for engine, symbol, pnl in (("DAY_V2", "BTCUSDT", 1.0), ("SCALP_V2", "SOLUSDT", -1.0)):
            db.execute(
                "INSERT INTO paper_trades(engine_id,symbol,setup,side,quantity,price,fee,timestamp,submitted,filled,"
                "opportunity,exit_reason,pnl,counts_toward_realized,is_synthetic,mode) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,1,0,'paper')",
                (engine, symbol, "setup", "SELL", 1, 1, 0.001, "2026-12-20T15:00:00+00:00", 2, 3, symbol, "test", pnl),
            )
        db.execute("UPDATE paper_account SET cash=principal-100.42008 WHERE id=1")
    stale = {
        "positions_count": 99,
        "sqlite_open_positions_count": 99,
        "slots_used": 99,
        "slots_open": 0,
        "max_positions": 4,
        "active_position_market_value": 0,
        "dust_by_coin": [{"symbol": "OLD"}],
        "performance_equity": 300,
        "equity_check": 400,
        "exchange_equity": {"cash_usdt": "999"},
        "gross_exchange_equity": 999,
        "paper_realized_pnl": 123,
        "total_open_risk": 0,
        "open_risk_pct": 0,
    }
    status = apply_status_authority(stale, market)
    view = read_verified_paper_view(market)
    positions = verified_positions_payload(market, {})
    dashboard = apply_dashboard_authority({"performance": {"trades": [{"symbol": "OLD"}]}}, market)
    performance = apply_performance_authority({"trades": [{"symbol": "OLD"}]}, market)
    for value in (status, positions["data"], dashboard["positions"]):
        assert value["positions_count"] == value["open_positions_count"] == value["sqlite_open_positions_count"] == 2
        assert value["max_positions"] == 8
        assert value["slots_used"] == 2 and value["slots_open"] == 6
        assert value["day_open_positions_count"] == value["scalp_open_positions_count"] == 1
        assert {row["symbol"] for row in value["positions"]} == {"BTCUSDT", "SOLUSDT"}
        assert value["dust_by_coin"][0]["symbol"] == "XRPUSDT"
        assert value["dust_market_value"] == pytest.approx(0.4 * (1 - taker_fee_for("XRPUSDT")))
        assert value["active_position_market_value"] == pytest.approx(102)
    assert status["equity_check"] == pytest.approx(status["total_equity"])
    assert status["performance_equity"] == pytest.approx(status["total_equity"], abs=1e-8)
    assert status["performance_equity_consistency_ok"]
    assert status["paper_realized_pnl"] == 0
    assert status["exchange_equity"] is None
    assert status["legacy_portfolio_ledger"]["exchange_equity"]["cash_usdt"] == "999"
    assert status["legacy_portfolio_ledger"]["positions_count"] == 99
    assert status["two_engine_capital"]["total_account_equity"] == status["total_equity"]
    assert status["open_risk_pct"] is None
    assert verified_risk_view(view)["total_open_risk_pct"] is None
    assert dashboard["consistency_ok"]
    assert dashboard["performance"]["performance"]["win_rate"] == performance["performance"]["win_rate"] == 50
    assert dashboard["performance"]["trades"] == performance["trades"]
    assert all(row["book"] == "verified_paper" for row in performance["trades"])
    assert dashboard["legacy_portfolio_ledger"]["trades"] == [{"symbol": "OLD"}]
    display = verified_display_context(market)["data"]
    assert display["authoritative_book"] == "verified_paper"
    assert display["ledger_principal"] == round(status["principal"], 2)
    assert display["total_equity"] == round(status["total_equity"], 2)
    assert not display["history_incomplete"]


@pytest.mark.asyncio
async def test_positions_endpoint_reads_verified_paper_without_legacy_reload(tmp_path, monkeypatch):
    from backend.endpoints import portfolio_engine_endpoints
    from backend.services import portfolio_engine

    _enable(monkeypatch)
    market = _ledger(tmp_path)
    monkeypatch.setattr(portfolio_engine_endpoints, "DATABASE_PATH", market)

    async def forbidden():
        raise AssertionError("legacy reload must not replace verified PAPER positions")

    monkeypatch.setattr(portfolio_engine, "ensure_portfolio_engine_readable", forbidden)
    result = await portfolio_engine_endpoints.get_open_positions()
    assert result["success"] and result["authoritative_book"] == "verified_paper"
    assert result["count"] == 0 and result["max_positions"] == 8


def test_current_display_context_uses_verified_book(tmp_path, monkeypatch):
    from backend import database_schema
    from backend.endpoints import performance_endpoints

    _enable(monkeypatch)
    market = _ledger(tmp_path)
    monkeypatch.setattr(database_schema, "DATABASE_PATH", market)

    def forbidden():
        raise AssertionError("legacy ledger cannot substitute for current verified PAPER context")

    monkeypatch.setattr(performance_endpoints, "_load_ledger_row", forbidden)
    result = performance_endpoints._performance_display_context()
    assert result["data"]["authoritative_book"] == "verified_paper"
    assert result["data"]["cash_balance"] == 889.44
    assert result["data"]["today_closed_sells"] == result["data"]["today_scalp_closed_sells"] == 0


def test_empty_scan_supersedes_both_old_fills(tmp_path, monkeypatch):
    from backend.services import task_health_monitor as monitor
    from backend.services.scalp_v2.live_dashboard import live_status

    _enable(monkeypatch)
    monkeypatch.setattr(monitor, "heartbeat_age", lambda _: 1)
    monkeypatch.setattr(monitor, "read_heartbeat_sync", lambda *_: {})
    market = _ledger(tmp_path)
    path = market.with_name("verified_paper_execution.db")
    with sqlite3.connect(path) as db:
        db.execute("UPDATE paper_account SET last_bar=60")
        for engine in ("DAY_V2", "SCALP_V2"):
            db.execute("INSERT INTO paper_decisions VALUES (?,?, 'ETHUSDT','setup',120,120,'PAPER_FILLED')", (engine, engine))
    assert live_status(str(market), None)["overall_decision"] == "FILLED"
    assert apply_day_health_authority({}, market)["capital_idle_reason"] == "PAPER_FILLED"
    with sqlite3.connect(path) as db:
        db.execute("UPDATE paper_account SET last_bar=120")
    day = apply_day_health_authority({}, market)
    assert day["capital_idle_reason"] == "PAPER_NO_ENTRY"
    assert day["latest_paper_decision_at"] == 120
    scalp = live_status(str(market), None)
    assert scalp["overall_decision"] == "NO_ENTRY"
    assert scalp["latest_cycle"]["cycle_ts"] == 180
    assert scalp["latest_cycle"]["decisions"] == []
    assert scalp["last_candidate_cycle"]["cycle_ts"] == 120


def test_day_summary_partial_fills_and_utc_boundary(tmp_path, monkeypatch):
    from datetime import datetime, timezone

    from backend.services.verified_paper_reporting import day_scoreboard

    _enable(monkeypatch)
    market = _ledger(tmp_path)
    with sqlite3.connect(market.with_name("verified_paper_execution.db")) as db:
        db.executemany(
            """INSERT INTO paper_trades
            (engine_id,opportunity,side,filled,pnl,fee,is_synthetic,counts_toward_realized)
            VALUES (?,?,'SELL',?,?,0.01,?,?)""",
            [
                ("DAY_V2", "a", 86399, -2, 0, 1),
                ("DAY_V2", "a", 86400, 1, 0, 1),
                ("DAY_V2", "b", 86450, 2, 0, 1),
                ("DAY_V2", "b", 86451, -0.5, 0, 1),
                ("SCALP_V2", "c", 86400, 55, 0, 1),
                ("DAY_V2", "d", 86400, 55, 1, 1),
                ("DAY_V2", "e", 86400, 55, 0, 0),
                ("DAY_V2", "f", 172800, 55, 0, 1),
            ],
        )
    result = day_scoreboard(market, datetime.fromtimestamp(86500, timezone.utc))
    assert result["sell_fills"] == 3
    assert result["trades"] == 2
    assert result["wins"] == result["losses"] == 1
    assert result["realized_pnl"] == result["total_pnl"] == 2.5


@pytest.mark.asyncio
async def test_engine_today_reads_paper_even_without_legacy_rows(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from backend.services.portfolio_engine import PortfolioEngine

    _enable(monkeypatch)
    market = _ledger(tmp_path)
    engine = SimpleNamespace(db_path=str(market))
    result = await PortfolioEngine.get_scoreboard_today(engine)
    assert result["source"] == "verified_paper"
    assert result["trades"] == 0
    assert result["win_rate"] is None
