"""Verified-paper account is the paper-trading status authority.

The portfolio ledger stays intact and is returned beside it as a separate
historical book. This module does not reset cash, lower the 7% line, or
place an order.
"""

from __future__ import annotations

import json
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from backend.services.circuit_breaker_service import EQUITY_CIRCUIT_BREAKER_FRACTION
from backend.services.strategy_version import DAY_STRATEGY_VERSION, SCALP_STRATEGY_VERSION, current_code_sha

_SQLITE_HEADER = b"SQLite format 3"


def _sqlite_file(path: Path) -> bool:
    try:
        with path.open("rb") as handle:
            return handle.read(15) == _SQLITE_HEADER
    except OSError:
        return False


def _current_code_reading(db) -> dict[str, Any]:
    """Performance of fills opened by the running code only.

    Lifetime realized PnL stays on the account for cash reconciliation.
    Unstamped or prior-SHA fills are historical and are not current-code results.
    """
    from backend.services.verified_paper_execution import current_paper_code_sha

    sha = current_paper_code_sha()
    empty = {
        "current_code_sha": sha,
        "current_code_started_at": None,
        "current_code_realized_pnl": 0.0,
        "current_code_sells": 0,
        "current_code_wins": 0,
        "current_code_win_rate_pct": 0.0,
        "current_code_buys": 0,
        "lifetime_realized_pnl": None,
    }
    cols = {r[1] for r in db.execute("PRAGMA table_info(paper_trades)")}
    if "code_sha" not in cols:
        return empty
    started = None
    tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    if "paper_code_epochs" in tables:
        row = db.execute("SELECT started_at FROM paper_code_epochs WHERE code_sha=?", (sha,)).fetchone()
        if row is not None:
            started = float(row[0])
    buys = {str(row[0]) for row in db.execute("SELECT opportunity FROM paper_trades WHERE side='BUY' AND code_sha=?", (sha,))}
    sells = 0
    wins = 0
    realized = 0.0
    if buys:
        placeholders = ",".join("?" for _ in buys)
        for (pnl,) in db.execute(
            f"""
            SELECT pnl FROM paper_trades
            WHERE side='SELL' AND COALESCE(counts_toward_realized,1)=1 AND COALESCE(is_synthetic,0)=0
              AND opportunity IN ({placeholders})
            """,
            tuple(buys),
        ):
            sells += 1
            value = float(pnl or 0.0)
            realized += value
            if value > 0:
                wins += 1
    return {
        "current_code_sha": sha,
        "current_code_started_at": started,
        "current_code_realized_pnl": realized,
        "current_code_sells": sells,
        "current_code_wins": wins,
        "current_code_win_rate_pct": round(wins / sells * 100.0, 1) if sells else 0.0,
        "current_code_buys": len(buys),
        "lifetime_realized_pnl": None,
    }


def _latest_engine_scans(path: str | Path) -> dict[str, Any]:
    """Latest DAY and SCALP evaluation evidence, including no-opportunity scans."""
    from backend.services.verified_paper_execution import _connect

    out: dict[str, Any] = {}
    try:
        with _connect(path, read_only=True) as db:
            exists = db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='paper_engine_scans'").fetchone()
            if not exists:
                return out
            for engine in ("DAY_V2", "SCALP_V2"):
                row = db.execute(
                    "SELECT bar_open, evaluated_at, reason, qualified_json FROM paper_engine_scans WHERE engine_id=? ORDER BY bar_open DESC LIMIT 1",
                    (engine,),
                ).fetchone()
                if row:
                    out[engine] = {
                        "bar_open": row[0],
                        "evaluated_at": row[1],
                        "reason": row[2],
                        "qualified": json.loads(row[3] or "[]"),
                    }
    except Exception:
        return out
    return out


def read_verified_paper_view(market_path: str | Path) -> dict[str, Any] | None:
    """Read-only view of the verified paper book. None when the ledger is absent."""
    from backend.config.trading_economics import taker_fee_for
    from backend.services.verified_alpha_signals import VERIFIED_MAX_CONCURRENT_PER_ENGINE
    from backend.services.verified_paper_execution import VerifiedPaper, _connect, _operator_blocks, ledger_path

    path = ledger_path(market_path)
    if not path.is_file():
        return None
    now = datetime.now(timezone.utc)
    with _connect(path, read_only=True) as db:
        # One SQLite snapshot, including recent executions.
        db.execute("BEGIN")
        account, equity = VerifiedPaper._equity(db)
        realized = float(db.execute("SELECT COALESCE(SUM(pnl),0) FROM paper_trades WHERE side='SELL' AND counts_toward_realized=1").fetchone()[0] or 0.0)
        fees = float(db.execute("SELECT COALESCE(SUM(fee),0) FROM paper_trades").fetchone()[0] or 0.0)
        buys = int(db.execute("SELECT COUNT(*) FROM paper_trades WHERE side='BUY'").fetchone()[0] or 0)
        sells = int(db.execute("SELECT COUNT(*) FROM paper_trades WHERE side='SELL' AND COALESCE(counts_toward_realized,1)=1 AND COALESCE(is_synthetic,0)=0").fetchone()[0] or 0)
        wins = int(db.execute("SELECT COUNT(*) FROM paper_trades WHERE side='SELL' AND COALESCE(counts_toward_realized,1)=1 AND COALESCE(is_synthetic,0)=0 AND pnl>0").fetchone()[0] or 0)
        current_code = _current_code_reading(db)
        positions = [dict(row) for row in VerifiedPaper._positions(db)]
        today = {
            row["engine_id"]: dict(row)
            for row in db.execute(
                "SELECT engine_id, COUNT(*) AS sells, COALESCE(SUM(pnl>0),0) AS wins, COALESCE(SUM(pnl),0) AS pnl "
                "FROM paper_trades WHERE side='SELL' AND COALESCE(counts_toward_realized,1)=1 "
                "AND COALESCE(is_synthetic,0)=0 AND filled>=? GROUP BY engine_id",
                (now.replace(hour=0, minute=0, second=0, microsecond=0).timestamp(),),
            )
        }
        rounds = None
        if db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='paper_execution_chain'").fetchone():
            rounds = dict(
                db.execute("""
                SELECT count(*) AS closed,coalesce(sum(net>0),0) AS wins,
                       coalesce(sum(net<0),0) AS losses,coalesce(sum(net=0),0) AS flat
                FROM (
                    SELECT c.opportunity,sum(t.pnl) net
                    FROM paper_execution_chain c JOIN paper_trades t
                      ON t.opportunity=c.opportunity AND t.engine_id=c.engine_id AND t.symbol=c.symbol
                    WHERE c.chain_status='ROUND_TRIP_CLOSED' AND t.side='SELL' AND t.mode='paper'
                      AND t.is_synthetic=0 AND t.counts_toward_realized=1
                    GROUP BY c.opportunity HAVING count(t.pnl)=count(*)
                )
            """).fetchone()
            )
            # Historical ledgers can have fills and no chain records at all.
            if sells and not rounds["closed"] and not db.execute("SELECT 1 FROM paper_execution_chain LIMIT 1").fetchone():
                rounds = None
        recent = [
            {**dict(row), "book": "verified_paper"}
            for row in db.execute(
                "SELECT symbol, side, quantity, price, fee, pnl, timestamp, engine_id, setup, exit_reason "
                "FROM paper_trades WHERE side='SELL' AND COALESCE(counts_toward_realized,1)=1 "
                "AND COALESCE(is_synthetic,0)=0 ORDER BY filled DESC, id DESC LIMIT 50"
            )
        ]
    principal = float(account["principal"])
    cash = float(account["cash"])
    high = float(account["high"])
    equity_f = float(equity)
    resume_equity = high * float(EQUITY_CIRCUIT_BREAKER_FRACTION)
    block = "PAPER_OPERATOR_PAUSE" if _operator_blocks(market_path) else ""
    active = [row for row in positions if not row["dust"]]
    dust = [row for row in positions if row["dust"]]
    mark_value = sum(float(row["quantity"]) * float(row["mark"]) * (1.0 - float(taker_fee_for(row["symbol"]))) for row in positions)
    unrealized = sum(
        float(row["quantity"]) * (float(row["mark"]) * (1.0 - float(taker_fee_for(row["symbol"]))) - float(row["entry_price"])) - float(row["remaining_entry_fee"] or 0.0) for row in positions
    )
    drawdown = (high - equity_f) / high if high > 0 else 0.0
    rows = []
    for row in positions:
        qty = float(row["quantity"])
        entry = float(row["entry_price"])
        mark = float(row["mark"])
        basis = qty * entry + max(0.0, float(row["remaining_entry_fee"] or 0.0))
        fee = float(taker_fee_for(row["symbol"]))
        unreal = qty * (mark * (1.0 - fee) - entry) - float(row["remaining_entry_fee"] or 0.0)
        hold_min = max(0.0, now.timestamp() - float(row["opened"] or now.timestamp())) / 60.0
        rows.append(
            {
                "symbol": row["symbol"],
                "setup": row["setup"],
                "sleeve": "DUST" if row["dust"] else str(row["engine_id"]),
                "engine_id": str(row["engine_id"]),
                "status": "DUST_PENDING" if row["dust"] else "ACTIVE",
                "quantity": qty,
                "entry_fee": float(row["remaining_entry_fee"] or 0.0),
                "market_value": qty * mark,
                "net_liquidatable_value": qty * mark * (1.0 - fee),
                "estimated_liquidation_cost": qty * mark * fee,
                "entry_price": entry,
                "average_price": entry,
                "current_price": mark,
                "unrealized_pnl": unreal,
                "net_pnl_pct": (unreal / basis) if basis > 0 else 0.0,
                "hold_minutes": hold_min,
                "why_selected": row["exit_reason"] or row["engine_id"],
                "engine_exit_preview": {"next_engine_exit": row["exit_reason"] or "hold"},
                "dust": bool(row["dust"]),
            }
        )
    return {
        "book": "verified_paper",
        "principal": principal,
        "cash_balance": cash,
        "total_equity": equity_f,
        "account_equity": equity_f,
        "operational_equity": equity_f,
        "positions_value": mark_value,
        "realized_pnl": realized,
        "unrealized_pnl": unrealized,
        "fees": fees,
        "high_water_mark": high,
        "drawdown_fraction": drawdown,
        "buys": buys,
        "sells": sells,
        "round_trips": rounds,
        "winning_sells": wins,
        "losing_sells": sells - wins,
        **current_code,
        "active_positions": len(active),
        "dust_positions": len(dust),
        "dust_market_value": sum(row["net_liquidatable_value"] for row in rows if row["dust"]),
        "active_position_market_value": sum(row["market_value"] for row in rows if not row["dust"]),
        "active_position_net_liquidatable_value": sum(row["net_liquidatable_value"] for row in rows if not row["dust"]),
        "gross_paper_equity": cash + sum(row["market_value"] for row in rows),
        "estimated_liquidation_cost": sum(row["estimated_liquidation_cost"] for row in rows),
        "max_positions_per_engine": VERIFIED_MAX_CONCURRENT_PER_ENGINE,
        "day_active_positions": sum(row["engine_id"] == "DAY_V2" for row in active),
        "scalp_active_positions": sum(row["engine_id"] == "SCALP_V2" for row in active),
        "position_rows": rows,
        "recent_trades": recent,
        "today_by_engine": today,
        "engine_scans": _latest_engine_scans(path),
        "today_start": now.replace(hour=0, minute=0, second=0, microsecond=0).isoformat(),
        "last_updated": datetime.fromtimestamp(float(account["heartbeat"]), timezone.utc).isoformat() if account["heartbeat"] else None,
        "read_at": now.isoformat(),
        "entry_permitted": block == "",
        "trading_paused": block != "",
        "pause_reason": block or None,
        "entry_block": block or None,
        "active_breaker": block or None,
        "effective_entry_permitted": block == "",
        "effective_entry_state": "PAUSE" if block else "RESUME",
        "equity_circuit_breaker_active": False,
        "daily_loss_freeze_active": False,
        "failsafe_active": False,
        "account_status": "PAPER ENTRY PAUSED" if block else "HEALTHY",
        "kill_switch": "PAUSE_BUYS" if block else "RESUME",
        "blocking_reason": block or None,
        "no_trade_reason": block or None,
        "entry_recovery": {
            "mechanism": "equity_above_high_water_fraction",
            "fraction": float(EQUITY_CIRCUIT_BREAKER_FRACTION),
            "high_water_mark": high,
            "resume_equity": resume_equity,
            "equity": equity_f,
            "shortfall": max(0.0, resume_equity - equity_f),
            "reset_required": False,
            "losses_preserved": True,
        },
    }


def _verified_two_engine_capital(view: dict[str, Any], market_path: str | Path) -> dict[str, Any]:
    """Same snapshot the paper sizer uses: equity, open cost, and live reservations."""
    from types import SimpleNamespace

    from backend.services.two_engine_capital import compute_snapshot
    from backend.services.verified_paper_execution import ledger_path

    path = ledger_path(market_path)
    # Use the same account and position snapshot already read for this response.
    positions = {
        (row["engine_id"], row["symbol"]): SimpleNamespace(
            engine_id=row["engine_id"],
            quantity=row["quantity"],
            entry_price=row["entry_price"],
            entry_fee=row["entry_fee"],
            status="ACTIVE",
        )
        for row in view["position_rows"]
        if not row["dust"]
    }
    snap = compute_snapshot(str(path), float(view["total_equity"]), float(view["cash_balance"]), positions)
    out = snap.as_dict()
    out["book"] = "verified_paper"
    out["day_committed"] = snap.day.committed_total
    out["scalp_committed"] = snap.scalp.committed_total
    return out


def _verified_paper_mode_labels() -> dict[str, Any]:
    """Paper execution labels for both engines.

    The portfolio status builder used to hardcode DAY LIVE and to report the
    retired structural-scalp mode. With the structural mode unset that string
    is SCALP DISABLED, while SCALP_V2 is still evaluating paper candidates.
    """
    return {
        "day_mode_display": "DAY PAPER",
        "scalp_mode_display": "SCALP PAPER",
        "operator_mode_labels": {"day": "DAY PAPER", "scalp": "SCALP PAPER"},
        "account_execution_mode": "paper",
    }


def _paper_presentation(view: dict[str, Any]) -> dict[str, Any]:
    """Do not describe the historical live ledger as current paper performance."""
    return {
        "book": "verified_paper",
        "account_execution_mode": "paper",
        "primary_result_label": "PAPER (verified realized sell P&L, after fees)",
        "primary_result_usd": view["realized_pnl"],
        "primary_result_is_exchange_reconciled": False,
        "paper_realized_usd": view["realized_pnl"],
        "unrealized_pnl": view["unrealized_pnl"],
        "total_pnl": view["realized_pnl"] + view["unrealized_pnl"],
        "current_equity_usd": view["total_equity"],
        "net_liquidatable_equity_usd": view["total_equity"],
        "contributed_principal_usd": view["principal"],
        "paper_is_not_live_performance": True,
    }


def _position_summary(view: dict[str, Any]) -> dict[str, Any]:
    active = [row for row in view["position_rows"] if not row["dust"]]
    dust = [row for row in view["position_rows"] if row["dust"]]
    count = view["active_positions"]
    per_engine = view["max_positions_per_engine"]
    maximum = 2 * per_engine
    return {
        "positions": active,
        "open_positions": active,
        "count": count,
        "open_positions_count": count,
        "positions_count": count,
        "sqlite_open_positions_count": count,
        "max_positions": maximum,
        "combined_max_positions": maximum,
        "day_max_positions": per_engine,
        "scalp_max_positions": per_engine,
        "day_open_positions_count": view["day_active_positions"],
        "scalp_open_positions_count": view["scalp_active_positions"],
        "slots_used": count,
        "slots_open": max(0, maximum - count),
        "dust_positions": dust,
        "dust_pending_positions_current": view["dust_positions"],
        "dust_count": view["dust_positions"],
        "dust_market_value": view["dust_market_value"],
        "dust_by_coin": [
            {
                "symbol": row["symbol"],
                "engine_id": row["engine_id"],
                "quantity": row["quantity"],
                "executable_bid": row["current_price"],
                "dust_market_value": row["net_liquidatable_value"],
                "gross_market_value": row["market_value"],
                "estimated_liquidation_cost": row["estimated_liquidation_cost"],
                "net_liquidatable_value": row["net_liquidatable_value"],
                "status": "DUST_PENDING",
            }
            for row in dust
        ],
        "active_position_market_value": view["active_position_market_value"],
        "active_position_net_liquidatable_value": view["active_position_net_liquidatable_value"],
        "source": "verified_paper",
    }


def _account_aliases(view: dict[str, Any]) -> dict[str, Any]:
    cash_equity = view["cash_balance"] + view["positions_value"]
    pnl_equity = view["principal"] + view["realized_pnl"] + view["unrealized_pnl"]
    cash_ok = abs(view["total_equity"] - cash_equity) < 0.01
    pnl_ok = abs(view["total_equity"] - pnl_equity) < 0.01
    return {
        "equity_check": cash_equity,
        "cash_plus_positions_equity": cash_equity,
        "performance_equity": pnl_equity,
        "principal_based_equity": pnl_equity,
        "accounting_equity": pnl_equity,
        "equity_invariant_ok": cash_ok,
        "performance_equity_consistency_ok": pnl_ok,
        "accounting_healthy": cash_ok and pnl_ok,
        "performance_equity_uses_live_account": False,
        "paper_realized_pnl": view["realized_pnl"],
        "realized_strategy_pnl": view["realized_pnl"],
        "unrealized_strategy_pnl": view["unrealized_pnl"],
        "gross_paper_equity": view["gross_paper_equity"],
        "estimated_liquidation_cost": view["estimated_liquidation_cost"],
        # Exchange inventory is preserved separately in the historical book.
        "gross_exchange_equity": None,
        "exchange_equity": None,
    }


def verified_display_context(market_path: str | Path) -> dict[str, Any] | None:
    """Current shared PAPER account; keep today's DAY and SCALP counts separate."""
    from backend.services.verified_paper_execution import enabled

    if not enabled():
        return None
    view = read_verified_paper_view(market_path)
    if view is None:
        return None
    principal = view["principal"]
    equity = view["total_equity"]
    realized = view["realized_pnl"]
    unrealized = view["unrealized_pnl"]
    day = view["today_by_engine"].get("DAY_V2", {})
    scalp = view["today_by_engine"].get("SCALP_V2", {})
    pnl_equity = principal + realized + unrealized
    return {
        "success": True,
        "data": {
            "scope": "current",
            "authoritative_book": "verified_paper",
            "account_execution_mode": "paper",
            "ledger_principal": round(principal, 2),
            "total_equity": round(equity, 2),
            "cash_balance": round(view["cash_balance"], 2),
            "positions_value": round(view["positions_value"], 2),
            "account_return_usd": round(equity - principal, 2),
            "lifetime_account_pnl_usd": round(equity - principal, 2),
            "realized_pnl": round(realized, 2),
            "visible_history_realized_pnl": round(realized, 2),
            "current_code_sha": view.get("current_code_sha"),
            "current_code_started_at": view.get("current_code_started_at"),
            "current_code_realized_pnl": round(float(view.get("current_code_realized_pnl") or 0.0), 2),
            "current_code_win_rate_pct": float(view.get("current_code_win_rate_pct") or 0.0),
            "current_code_sells": int(view.get("current_code_sells") or 0),
            "current_code_buys": int(view.get("current_code_buys") or 0),
            "unrealized_pnl": round(unrealized, 2),
            "history_incomplete": abs(equity - pnl_equity) >= 0.01,
            "performance_equity_usd": round(pnl_equity, 2),
            "accounting_books_gap_usd": round(equity - pnl_equity, 2),
            "last_updated": view["last_updated"],
            "read_at": view["read_at"],
            "today_start": view["today_start"],
            "today_closed_sells": day.get("sells", 0),
            "today_win_rate_pct": round(day.get("wins", 0) / day["sells"] * 100.0, 1) if day.get("sells") else 0.0,
            "today_day_realized_pnl": round(day.get("pnl", 0.0), 2),
            "today_scalp_closed_sells": scalp.get("sells", 0),
            "today_scalp_win_rate_pct": round(scalp.get("wins", 0) / scalp["sells"] * 100.0, 1) if scalp.get("sells") else 0.0,
            "today_scalp_realized_pnl": round(scalp.get("pnl", 0.0), 2),
            "win_rate_basis": "net_pnl_after_fees",
            "current_run_available": True,
            "current_run_start": view.get("current_code_started_at"),
            "current_run_note": "Current-code reading uses only fills opened by the running code SHA. Prior-code fills stay on the account ledger and are not treated as fresh results.",
            "note": "Verified PAPER account includes both engines. Lifetime realized PnL is the account ledger. Current-code PnL and win rate exclude earlier code.",
        },
    }


def verified_positions_payload(market_path: str | Path, exit_policy: dict[str, Any]) -> dict[str, Any] | None:
    from backend.services.verified_paper_execution import enabled

    if not enabled():
        return None
    view = read_verified_paper_view(market_path)
    if view is None:
        return None
    summary = {**_position_summary(view), "position_exit_policy": exit_policy, "authoritative_book": "verified_paper"}
    return {"success": True, "data": summary, **summary, "timestamp": datetime.now(timezone.utc).isoformat()}


def verified_risk_view(view: dict[str, Any], *, max_risk_pct: float | None = None) -> dict[str, Any]:
    """No measured paper stop-risk is unknown, not stale legacy risk or zero."""
    risk = None if view["active_positions"] else 0.0
    return {
        "authoritative_book": "verified_paper",
        "account_status": view["account_status"],
        "trading_paused": view["trading_paused"],
        "pause_reason": view["pause_reason"],
        "total_equity": view["total_equity"],
        "cash_balance": view["cash_balance"],
        "positions_value": view["positions_value"],
        "available_balance": view["cash_balance"],
        "equity_invariant_ok": abs(view["total_equity"] - view["cash_balance"] - view["positions_value"]) < 0.01,
        "overallocated": view["cash_balance"] < 0,
        "total_open_risk_usd": risk,
        "total_open_risk_pct": risk,
        "max_risk_pct": max_risk_pct,
        "risk_cap_remaining_pct": max_risk_pct if risk == 0.0 else None,
        "position_risks": [{"symbol": row["symbol"], "engine_id": row["engine_id"], "risk_usd": None, "risk_pct": None} for row in view["position_rows"] if not row["dust"]],
        "risk_measurement": "flat" if risk == 0.0 else "verified_paper_stop_risk_not_measured",
    }


def apply_status_authority(payload: dict[str, Any], market_path: str | Path) -> dict[str, Any]:
    """Point operator fields at the paper book and keep the ledger copy."""
    from backend.services.verified_paper_execution import enabled

    if not enabled():
        return payload
    view = read_verified_paper_view(market_path)
    if view is None:
        return payload
    legacy_keys = (
        "cash_balance",
        "total_equity",
        "account_equity",
        "operational_equity",
        "principal",
        "realized_pnl",
        "unrealized_pnl",
        "positions_value",
        "trading_paused",
        "pause_reason",
        "effective_entry_permitted",
        "effective_entry_state",
        "active_breaker",
        "blocking_reason",
        "no_trade_reason",
        "account_status",
        "equity_circuit_breaker_active",
        "daily_loss_freeze_active",
        "failsafe_active",
        "kill_switch",
        "day_entry_enabled",
        "cash_usdt",
        "net_liquidatable_equity",
        "pnl_presentation",
        "positions",
        "open_positions",
        "dust_positions",
        "dust_market_value",
        "dust_pending_positions_current",
    )
    position_summary = _position_summary(view)
    aliases = _account_aliases(view)
    legacy_keys = (*legacy_keys, *position_summary, *aliases, "total_open_risk", "open_risk_pct", "risk_measurement")
    payload["legacy_portfolio_ledger"] = {"book": "portfolio_engine_ledger", **{key: payload.get(key) for key in legacy_keys if key in payload}}
    for key in (
        "cash_balance",
        "total_equity",
        "account_equity",
        "operational_equity",
        "realized_pnl",
        "unrealized_pnl",
        "positions_value",
        "trading_paused",
        "pause_reason",
        "effective_entry_permitted",
        "effective_entry_state",
        "active_breaker",
        "blocking_reason",
        "no_trade_reason",
        "account_status",
        "equity_circuit_breaker_active",
        "daily_loss_freeze_active",
        "failsafe_active",
        "kill_switch",
    ):
        if key in view:
            payload[key] = view[key]
    payload["principal"] = view["principal"]
    payload["available_balance"] = view["cash_balance"]
    payload["cash_usdt"] = view["cash_balance"]
    payload["net_liquidatable_equity"] = view["total_equity"]
    payload["pnl_presentation"] = _paper_presentation(view)
    payload.update(position_summary)
    payload.update(aliases)
    risk = verified_risk_view(view)
    payload["total_open_risk"] = risk["total_open_risk_usd"]
    payload["open_risk_pct"] = risk["total_open_risk_pct"]
    payload["risk_measurement"] = risk["risk_measurement"]
    payload["authoritative_book"] = "verified_paper"
    payload["buys"] = view["buys"]
    payload["sells"] = view["sells"]
    payload["closed_trades"] = (view.get("round_trips") or {}).get("closed", view["sells"])
    payload["trade_count_basis"] = "round_trips" if view.get("round_trips") else "sell_fills"
    equity = float(view["total_equity"])
    cash = float(view["cash_balance"])
    positions_value = float(view["positions_value"])
    realized = float(view["realized_pnl"])
    unrealized = float(view["unrealized_pnl"])
    principal = float(view["principal"])
    payload["reconciliation"] = {
        "authoritative_book": "verified_paper",
        "equity": equity,
        "cash_plus_positions": cash + positions_value,
        "principal_plus_pnl": principal + realized + unrealized,
        "cash_positions_gap": equity - (cash + positions_value),
        "pnl_gap": equity - (principal + realized + unrealized),
        "buys": view["buys"],
        "sells": view["sells"],
        "legacy_book": "portfolio_engine_ledger",
        "legacy_principal": payload["legacy_portfolio_ledger"].get("principal"),
        "legacy_cash_balance": payload["legacy_portfolio_ledger"].get("cash_balance"),
        "legacy_realized_pnl": payload["legacy_portfolio_ledger"].get("realized_pnl"),
    }
    if "two_engine_capital" in payload:
        payload["legacy_portfolio_ledger"]["two_engine_capital"] = payload.get("two_engine_capital")
    payload["two_engine_capital"] = _verified_two_engine_capital(view, market_path)
    payload["high_water_mark"] = view["high_water_mark"]
    payload["drawdown_fraction"] = view["drawdown_fraction"]
    payload["entry_recovery"] = view["entry_recovery"]
    payload["open_positions_count"] = view["active_positions"]
    payload["day_entry_enabled"] = view["entry_permitted"]
    payload.update(_verified_paper_mode_labels())
    return payload


_LEGACY_IDLE = {"LEGACY_SETUP_DISABLED", "REJECTED:LEGACY_SETUP_DISABLED"}


def _day_scan(market_path):
    from backend.services.verified_paper_execution import _connect, ledger_path
    from backend.services.verified_paper_reporting import completed_scan

    with _connect(ledger_path(market_path), read_only=True) as db:
        db.execute("BEGIN")
        scan = completed_scan(db)
        row = db.execute("SELECT result,decision_at FROM paper_decisions WHERE engine_id='DAY_V2' ORDER BY decision_at DESC LIMIT 1").fetchone()
        return scan, (str(row[0]), row[1]) if row else ("", None)


def apply_day_health_authority(payload: dict[str, Any], market_path: str | Path) -> dict[str, Any]:
    """Report current paper and operator blocks before historical decisions."""
    from backend.services.verified_paper_execution import _operator_blocks, enabled

    if not enabled():
        return payload
    view = read_verified_paper_view(market_path)
    if view is None:
        return payload
    out = dict(payload)
    out["cash_balance"] = round(float(view["cash_balance"]), 4)
    out["authoritative_book"] = "verified_paper"
    out["open_positions_count"] = view["day_active_positions"]
    out["max_open_positions"] = view["max_positions_per_engine"]
    out["failsafe_active"] = False
    operator_stop = _operator_blocks(market_path)
    out["day_entry_enabled"] = not operator_stop
    out["no_trade_reason"] = "PAPER_OPERATOR_PAUSE" if operator_stop else None
    if out.get("capital_idle_reason") in _LEGACY_IDLE:
        out["legacy_idle_reason"] = out["capital_idle_reason"]
    if operator_stop:
        out["capital_deployable"] = False
        out["capital_idle_reason"] = "PAPER_OPERATOR_PAUSE"
    else:
        scan, (latest, when) = _day_scan(market_path)
        out["last_scan_at"] = scan
        out["latest_paper_decision_at"] = when
        out["latest_paper_decision"] = latest or None
        out["engine_scans"] = view.get("engine_scans") or {}
        out["capital_deployable"] = True
        if scan and (when is None or when < scan):
            latest = "PAPER_POSITION_OPEN" if view["day_active_positions"] else "PAPER_NO_ENTRY"
        out["capital_idle_reason"] = latest if latest and latest not in {"PAPER_OPERATOR_PAUSE", "PAPER_ACCOUNT_BREAKER", "PAPER_ACCOUNT_FAILSAFE"} else "PAPER_ENTRIES_PERMITTED"
    return out


def apply_dashboard_authority(snapshot: dict[str, Any], market_path: str | Path) -> dict[str, Any]:
    """Same split for the dashboard snapshot the header and position table read."""
    from backend.services.verified_paper_execution import enabled

    if not enabled():
        return snapshot
    view = read_verified_paper_view(market_path)
    if view is None:
        return snapshot
    snapshot["legacy_portfolio_ledger"] = {
        "book": "portfolio_engine_ledger",
        "risk": snapshot.get("risk"),
        "operator": snapshot.get("operator"),
        "positions": snapshot.get("positions"),
        "performance": (snapshot.get("performance") or {}).get("performance"),
        "pnl_presentation": (snapshot.get("performance") or {}).get("pnl_presentation"),
        "trades": (snapshot.get("performance") or {}).get("trades"),
        "consistency_ok": snapshot.get("consistency_ok"),
        "consistency_violations": snapshot.get("consistency_violations"),
    }
    risk = dict(snapshot.get("risk") or {})
    risk.update(verified_risk_view(view, max_risk_pct=risk.get("max_risk_pct")))
    snapshot["risk"] = risk
    operator = dict(snapshot.get("operator") or {})
    operator.update(
        {
            "mode": "PAPER",
            "day_mode_display": "DAY PAPER",
            "scalp_mode_display": "SCALP PAPER",
            "operator_mode_labels": {"day": "DAY PAPER", "scalp": "SCALP PAPER"},
            "cash_balance": view["cash_balance"],
            "total_equity": view["total_equity"],
            "principal": view["principal"],
            "account_status": view["account_status"],
            "trading_paused": view["trading_paused"],
            "pause_reason": view["pause_reason"],
            "effective_entry_permitted": view["effective_entry_permitted"],
            "effective_entry_state": view["effective_entry_state"],
            "active_breaker": view["active_breaker"],
            "blocking_reason": view["blocking_reason"],
            "no_trade_reason": view["no_trade_reason"],
            "equity_circuit_breaker_active": view["equity_circuit_breaker_active"],
            "daily_loss_freeze_active": view["daily_loss_freeze_active"],
            "failsafe_active": view["failsafe_active"],
            "kill_switch": view["kill_switch"],
            "open_positions_count": view["active_positions"],
            "authoritative_book": "verified_paper",
        }
    )
    operator.update(_account_aliases(view))
    for key, value in _position_summary(view).items():
        if key not in {"positions", "open_positions", "dust_positions", "dust_by_coin", "source"}:
            operator[key] = value
    snapshot["operator"] = operator
    performance = dict(snapshot.get("performance") or {})
    block = dict(performance.get("performance") or {})
    rounds = view.get("round_trips")
    wins = rounds["wins"] if rounds else view["winning_sells"]
    losses = rounds["losses"] if rounds else view["losing_sells"]
    closed = rounds["closed"] if rounds else wins + losses
    block.update(
        {
            "realized_pnl": view["realized_pnl"],
            "unrealized_pnl": view["unrealized_pnl"],
            "total_pnl": view["realized_pnl"] + view["unrealized_pnl"],
            "total_equity": view["total_equity"],
            "principal": view["principal"],
            "cash_balance": view["cash_balance"],
            "positions_value": view["positions_value"],
            "total_trades": closed,
            "sells": view["sells"],
            "flat_trades": rounds["flat"] if rounds else None,
            "trade_count_basis": "round_trips" if rounds else "sell_fills",
            "winning_trades": wins,
            "losing_trades": losses,
            "win_rate": (wins / closed * 100.0) if closed else 0.0,
            "book": "verified_paper",
            "account_execution_mode": "paper",
        }
    )
    performance["performance"] = block
    performance["pnl_presentation"] = _paper_presentation(view)
    performance["trades"] = view["recent_trades"]
    snapshot["performance"] = performance
    snapshot["positions"] = _position_summary(view)
    aliases = _account_aliases(view)
    violations = []
    if not aliases["equity_invariant_ok"]:
        violations.append("verified_paper_cash_positions_mismatch")
    if not aliases["performance_equity_consistency_ok"]:
        violations.append("verified_paper_principal_pnl_mismatch")
    snapshot["consistency_violations"] = violations
    snapshot["consistency_ok"] = not violations
    snapshot["authoritative_book"] = "verified_paper"
    snapshot["entry_recovery"] = view["entry_recovery"]
    snapshot.update(_verified_paper_mode_labels())
    return snapshot


def apply_performance_authority(payload: dict[str, Any], market_path: str | Path) -> dict[str, Any]:
    """Show verified-paper results. The portfolio-ledger copy stays nested and unchanged."""
    from backend.services.verified_paper_execution import enabled

    if not enabled():
        return payload
    view = read_verified_paper_view(market_path)
    if view is None:
        return payload
    out = dict(payload)
    out["legacy_portfolio_performance"] = out.get("performance")
    out["legacy_trades"] = out.get("trades")
    out["legacy_pnl_presentation"] = out.get("pnl_presentation")
    out["pnl_presentation"] = _paper_presentation(view)
    rounds = view.get("round_trips")
    closed = int(rounds["closed"] if rounds else view["sells"])
    wins = int(rounds["wins"] if rounds else view["winning_sells"])
    equity = float(view["total_equity"])
    cash = float(view["cash_balance"])
    positions = float(view["positions_value"])
    principal = float(view["principal"])
    realized = float(view["realized_pnl"])
    unrealized = float(view["unrealized_pnl"])
    out["performance"] = {
        "account_execution_mode": "paper",
        "book": "verified_paper",
        "realized_pnl": realized,
        "unrealized_pnl": unrealized,
        "total_pnl": realized + unrealized,
        "total_trades": closed,
        "winning_trades": wins,
        "losing_trades": int(rounds["losses"] if rounds else view["losing_sells"]),
        "flat_trades": int(rounds["flat"]) if rounds else None,
        "trade_count_basis": "round_trips" if rounds else "sell_fills",
        "win_rate": (wins / closed * 100.0) if closed else 0.0,
        "total_equity": equity,
        "principal": principal,
        "cash_balance": cash,
        "positions_value": positions,
        "buys": int(view["buys"]),
        "sells": int(view["sells"]),
    }
    out["canonical_source"] = "verified_paper"
    out["accounting_check"] = {
        "book": "verified_paper",
        "equity": equity,
        "cash_plus_positions": cash + positions,
        "principal_plus_pnl": principal + realized + unrealized,
        "formula_1": "total_equity = cash_balance + fee_adjusted_positions_value",
        "formula_2": "total_equity = principal + realized_pnl + unrealized_pnl",
    }
    out["trades"] = view["recent_trades"]
    out["trades_book"] = "verified_paper"
    return out


def reconcile_execution_chains(db: sqlite3.Connection) -> int:
    """Insert a chain for a paper buy that predates the chain table. Existing rows stay."""
    inserted = 0
    buys = list(
        db.execute(
            """
            SELECT id, opportunity, engine_id, symbol, setup, filled
            FROM paper_trades WHERE side='BUY'
            """
        )
    )
    for buy in buys:
        opportunity = str(buy["opportunity"])
        if db.execute("SELECT 1 FROM paper_execution_chain WHERE opportunity=?", (opportunity,)).fetchone():
            continue
        sells = list(db.execute("SELECT id, filled FROM paper_trades WHERE opportunity=? AND side='SELL' ORDER BY filled, id", (opportunity,)))
        position = db.execute("SELECT dust FROM paper_positions WHERE opportunity=?", (opportunity,)).fetchone()
        closed = bool(sells) and (position is None or int(position["dust"] or 0) == 1)
        if closed:
            status = "ROUND_TRIP_CLOSED"
        elif sells:
            status = "EXIT_PARTIAL"
        else:
            status = "ENTRY_FILLED"
        prediction = f"legacy-paper:{opportunity}"
        closed_at = float(sells[-1]["filled"]) if closed and sells else None
        db.execute(
            """
            INSERT INTO paper_execution_chain(
                opportunity, prediction_id, decision_id, engine_id, strategy, symbol, setup,
                decision_at, sealed_forecast_at, model_digest, decision_result,
                entry_order_id, entry_fill_id, exit_order_ids_json, exit_fill_ids_json,
                chain_status, closed_at, learning_id, entry_context_json
            ) VALUES (
                ?, ?, ?, ?, ?, ?, ?,
                ?, NULL, NULL, 'PAPER_FILLED',
                ?, ?, ?, ?,
                ?, ?, ?, NULL
            )
            """,
            (
                opportunity,
                prediction,
                prediction,
                str(buy["engine_id"]),
                "day" if "DAY" in str(buy["engine_id"]) else "scalp",
                str(buy["symbol"]),
                str(buy["setup"]),
                int(float(buy["filled"] or 0)),
                f"paper-buy:{prediction}:{int(buy['id'])}",
                int(buy["id"]),
                json.dumps([int(row["id"]) for row in sells]),
                json.dumps([int(row["id"]) for row in sells]),
                status,
                closed_at,
                f"paper-learn:{prediction}:{opportunity}" if closed else None,
            ),
        )
        inserted += 1
    return inserted


def record_deployed_provenance(market_path: str | Path) -> str | None:
    """Record this process's code SHA. Historical strategy boundaries are not updated.

    An empty or non-database path is left untouched so comparison sentinels stay empty.
    """
    path = Path(market_path)
    if not _sqlite_file(path):
        return None
    from backend.services.verified_alpha_signals import SCALP_VERIFIED_MAX_HOLD_MIN

    sha = current_code_sha()
    recorded = datetime.now(timezone.utc).isoformat()
    configured = os.getenv("SCALP_HOLD_MAX_MINUTES", "").strip()
    try:
        conn = sqlite3.connect(path, timeout=15)
    except sqlite3.Error:
        return None
    try:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS strategy_deploy_provenance (
                code_sha TEXT PRIMARY KEY,
                recorded_at TEXT NOT NULL,
                day_strategy_version TEXT NOT NULL,
                scalp_strategy_version TEXT NOT NULL,
                scalp_verified_hold_min REAL NOT NULL,
                scalp_configured_hold_min TEXT
            )
            """
        )
        conn.execute(
            """
            INSERT OR IGNORE INTO strategy_deploy_provenance
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (sha, recorded, DAY_STRATEGY_VERSION, SCALP_STRATEGY_VERSION, float(SCALP_VERIFIED_MAX_HOLD_MIN), configured or None),
        )
        conn.commit()
    except sqlite3.Error:
        conn.rollback()
        return None
    finally:
        conn.close()
    return sha
