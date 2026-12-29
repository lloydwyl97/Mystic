"""
Portfolio Engine API Endpoints - Phase 9 Observability

Provides full observability into the Mystic Pro Portfolio Engine:
- Portfolio status (positions, risk, equity)
- Per-coin performance metrics
- Trade explainability (why trades happen)
- Decision history

All endpoints return live data from the portfolio engine.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import sqlite3
import time
from datetime import datetime, timezone
from types import SimpleNamespace
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request

from backend.config.trading_universe import TRADING_SYMBOLS
from backend.database_schema import DATABASE_PATH
from backend.services.admin_auth import require_admin_key
from backend.services.portfolio_engine import (
    MAX_TOTAL_OPEN_RISK_PCT,
    compute_position_risk_usd,
    get_portfolio_engine,
    initialize_portfolio_engine,
    strategy_slot_invariants,
)
from backend.services.portfolio_engine_integration import get_portfolio_integration
from backend.utils.sqlite_runtime import connect_ro, is_locked_error

_sleeve_cutover_epoch_cache: int | None = None
_DASHBOARD_CANONICAL_CACHE: dict[str, Any] = {"at": 0.0, "payload": None}
_DASHBOARD_CANONICAL_TTL_SEC = 15.0
_DASHBOARD_CANONICAL_LOCK = asyncio.Lock()
_DASHBOARD_CANONICAL_REFRESH: asyncio.Task | None = None


def _get_sleeve_cutover_epoch() -> int | None:
    """Cached lookup of the sleeve cutover epoch from operational_state."""
    global _sleeve_cutover_epoch_cache
    if _sleeve_cutover_epoch_cache is not None:
        return _sleeve_cutover_epoch_cache
    try:
        import json

        conn = sqlite3.connect(DATABASE_PATH, timeout=2)
        row = conn.execute("SELECT value_json FROM operational_state WHERE key='sleeve_cutover'").fetchone()
        conn.close()
        if row:
            data = json.loads(row[0])
            _sleeve_cutover_epoch_cache = data.get("epoch")
            return _sleeve_cutover_epoch_cache
    except Exception:
        pass
    return None


def _ts_after_cutover(ts: str | None, cutover_epoch: int) -> bool:
    """Return True if a trade timestamp is after the sleeve cutover epoch."""
    if not ts:
        return False
    try:
        dt = datetime.fromisoformat(str(ts).replace("Z", "+00:00"))
        return dt.timestamp() >= cutover_epoch
    except Exception:
        return False


logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/portfolio-engine", tags=["Portfolio Engine"])


def _authoritative_positions_value(ledger: dict[str, Any]) -> float:
    """Marked-to-market position value from the ledger. Reporting only.

    Prefers the authoritative scalar the ledger publishes. Falls back to summing a
    `positions` collection only when one is actually present, so this never
    reports 0.0 for an account that holds positions.
    """
    raw = (ledger or {}).get("positions_value")
    if raw not in (None, ""):
        try:
            return float(raw)
        except (TypeError, ValueError):
            pass
    rows = (ledger or {}).get("positions")
    if isinstance(rows, list) and rows:
        total = 0.0
        for pos in rows:
            if not isinstance(pos, dict):
                continue
            value = pos.get("current_value")
            if value in (None, ""):
                try:
                    value = float(pos.get("quantity") or 0) * float(pos.get("current_price") or 0)
                except (TypeError, ValueError):
                    value = 0.0
            try:
                total += float(value or 0.0)
            except (TypeError, ValueError):
                continue
        return total
    return 0.0


def _validate_accounting_identity(cash: float, positions: float, equity: float, realized: float, unrealized: float, total_pnl: float) -> dict[str, Any]:
    """
    INVARIANT CHECK: Validate accounting identities for PAPER mode.

    Must hold:
    1. equity = cash + positions (within 0.01 tolerance)
    2. total_pnl = realized + unrealized (within 0.01 tolerance)

    Returns dict with validation result and any violations found.
    """
    violations = []

    equity_check = abs(equity - (cash + positions))
    if equity_check > 0.01:
        violations.append(f"equity_mismatch: {equity:.2f} != {cash:.2f} + {positions:.2f} (diff={equity_check:.4f})")

    pnl_check = abs(total_pnl - (realized + unrealized))
    if pnl_check > 0.01:
        violations.append(f"pnl_mismatch: {total_pnl:.2f} != {realized:.2f} + {unrealized:.2f} (diff={pnl_check:.4f})")

    if violations:
        logger.error(f"ACCOUNTING_INVARIANT_VIOLATION: {'; '.join(violations)}")

    return {
        "valid": len(violations) == 0,
        "violations": violations,
        "checks": {
            "equity_formula": "total_equity = cash_balance + positions_value",
            "pnl_formula": "total_pnl = realized_pnl + unrealized_pnl",
        },
    }


async def _refresh_engine_from_sqlite_for_live(engine: Any, *, allow_mutations: bool = False) -> bool:
    """
    Refresh endpoint snapshot from SQLite when portfolio state can be mutated outside
    this process.

    - ``_live_execution_enabled``: live order path may run in a separate worker.
    - ``EXTERNAL_SUPERVISOR_MODE`` (default false): ``start_portfolio_engine_integration.py``
      owns bar/signal execution when set true; then this FastAPI process must read ledger/positions
      from SQLite or status stays stale after BUY_EXECUTED.

    When both are false (typical single-process paper + in-process integration), skip refresh
    on every poll to avoid racing in-process reconcile.
    """
    external_supervisor = os.getenv("EXTERNAL_SUPERVISOR_MODE", "false").lower() == "true"
    if not getattr(engine, "_live_execution_enabled", False) and not external_supervisor:
        return False
    try:
        if hasattr(engine, "_load_ledger_from_sqlite"):
            await engine._load_ledger_from_sqlite(allow_mutations=allow_mutations)
        if hasattr(engine, "_load_positions_from_sqlite"):
            await engine._load_positions_from_sqlite(allow_mutations=allow_mutations)
    except Exception as e:
        logger.warning("LIVE_STATUS_REFRESH: SQLite refresh failed: %s", e)
        return False
    return True


def _sqlite_open_positions_count_sync() -> int:
    """Count live open rows. DUST_PENDING leftover quantity does not occupy a slot."""
    conn = None
    try:
        conn = connect_ro(DATABASE_PATH, timeout_sec=2.0)
        cursor = conn.cursor()
        cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='portfolio_engine_positions'")
        if not cursor.fetchone():
            return 0
        cursor.execute(
            """
            SELECT COUNT(*) FROM portfolio_engine_positions
            WHERE quantity > 0 AND COALESCE(status, 'ACTIVE') != 'DUST_PENDING'
            """
        )
        row = cursor.fetchone()
        return int(row[0] or 0) if row else 0
    except Exception as e:
        logger.debug("SQLite open positions count failed: %s", e)
        return 0
    finally:
        if conn:
            conn.close()


def _engine_active_position_count(engine: Any) -> int:
    """In-memory positions counted the same way as the SQLite count: DUST_PENDING excluded."""
    positions = getattr(engine, "open_positions", {}) or {}
    return sum(1 for pos in positions.values() if getattr(pos, "status", "ACTIVE") != "DUST_PENDING")


async def _ensure_engine_positions_match_sqlite(engine: Any, *, allow_mutations: bool = False) -> int:
    """
    Ensure in-process engine memory matches SQLite before API responses.

    Under EXTERNAL_SUPERVISOR_MODE the integration worker writes positions to SQLite;
    this FastAPI worker must reload or dashboard/status/positions diverge.

    Read paths default to ``allow_mutations=False`` so GET/status never runs
    FIFO_RECONCILE / persist / delete side effects.
    """
    await _refresh_engine_from_sqlite_for_live(engine, allow_mutations=allow_mutations)
    sqlite_count = await asyncio.to_thread(_sqlite_open_positions_count_sync)
    engine_count = _engine_active_position_count(engine)
    if engine_count != sqlite_count and hasattr(engine, "_load_positions_from_sqlite"):
        try:
            await engine._load_positions_from_sqlite(allow_mutations=allow_mutations)
            if hasattr(engine, "_recompute_positions_values"):
                if allow_mutations:
                    mtm = await engine._fetch_mtm_prices_for_open_positions()
                    await engine._recompute_positions_values(mtm or None)
                else:
                    await engine._recompute_positions_values(None, allow_network_mtm=False)
        except Exception as e:
            logger.warning("POSITIONS_SQLITE_RESYNC failed: %s", e)
        engine_count = _engine_active_position_count(engine)
    if engine_count != sqlite_count:
        logger.warning(
            "POSITIONS_COUNT_MISMATCH: engine=%s sqlite=%s",
            engine_count,
            sqlite_count,
        )
    return sqlite_count


def _read_operator_status_from_sqlite_sync() -> dict[str, Any] | None:
    """
    Read cash_balance, total_equity, positions_value, account_status, trading_paused,
    pause_reason from portfolio_engine_ledger and open_positions_count from
    portfolio_engine_positions. Returns None if no ledger row exists yet.
    """
    conn = None
    try:
        conn = sqlite3.connect(DATABASE_PATH)
        cursor = conn.cursor()
        cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='portfolio_engine_ledger'")
        if not cursor.fetchone():
            return None
        try:
            cursor.execute("SELECT cash_balance, total_equity, positions_value, account_status, trading_paused, pause_reason, principal FROM portfolio_engine_ledger WHERE id=1")
            row = cursor.fetchone()
            principal_present = True
        except sqlite3.OperationalError:
            cursor.execute("SELECT cash_balance, total_equity, positions_value, account_status, trading_paused, pause_reason FROM portfolio_engine_ledger WHERE id=1")
            row = cursor.fetchone()
            principal_present = False
        if not row or row[0] is None:
            return None
        if principal_present:
            cash_balance, total_equity, positions_value, account_status, trading_paused, pause_reason, principal = row
        else:
            cash_balance, total_equity, positions_value, account_status, trading_paused, pause_reason = row
            principal = 0.0

        cursor.execute(
            """
            SELECT COUNT(*) FROM portfolio_engine_positions
            WHERE quantity > 0 AND COALESCE(status, 'ACTIVE') != 'DUST_PENDING'
            """
        )
        pos_row = cursor.fetchone()
        open_positions_count = pos_row[0] if pos_row else 0

        payload = {
            "cash_balance": float(cash_balance or 0),
            "total_equity": float(total_equity or 0),
            "positions_value": float(positions_value or 0),
            "principal": float(principal or 0),
            "account_status": account_status or "UNKNOWN",
            "trading_paused": bool(trading_paused),
            "pause_reason": pause_reason or "",
            "open_positions_count": int(open_positions_count),
        }
        try:
            from backend.services.buy_cash_commitment import buy_cash_view

            payload.update(buy_cash_view(DATABASE_PATH).as_dict(cash_balance, cash_sync_held=False))
            payload["cash_balance"] = float(cash_balance or 0)
        except Exception:
            logger.debug("BUY_CASH_STATUS_UNAVAILABLE", exc_info=True)
        return payload
    except Exception as e:
        logger.debug("Operator status SQLite read failed: %s", e)
        return None
    finally:
        if conn:
            conn.close()


async def _read_operator_status_from_sqlite() -> dict[str, Any] | None:
    """Async wrapper for _read_operator_status_from_sqlite_sync."""
    return await asyncio.to_thread(_read_operator_status_from_sqlite_sync)


def _read_positions_for_risk_from_sqlite_sync() -> list[dict[str, Any]]:
    """Read open positions with advisory stop metadata for risk reporting."""
    conn = None
    try:
        conn = sqlite3.connect(DATABASE_PATH)
        cursor = conn.cursor()
        cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='portfolio_engine_positions'")
        if not cursor.fetchone():
            return []
        cursor.execute("SELECT symbol, quantity, entry_price, stop_price FROM portfolio_engine_positions WHERE quantity > 0")
        rows = cursor.fetchall()
        return [
            {
                "symbol": row[0] or "",
                "quantity": float(row[1] or 0),
                "entry_price": float(row[2] or 0),
                "stop_price": float(row[3] or 0),
            }
            for row in rows
        ]
    except Exception as e:
        logger.debug("Positions for risk SQLite read failed: %s", e)
        return []
    finally:
        if conn:
            conn.close()


def _build_position_risk_rows(positions: list[dict[str, Any]], equity: float) -> tuple[list[dict[str, Any]], float]:
    """Return per-position risk rows and total open risk USD."""
    position_risks: list[dict[str, Any]] = []
    total_risk = 0.0
    for pos in positions:
        entry = float(pos.get("entry_price") or 0)
        stop = float(pos.get("stop_price") or 0)
        risk_usd = compute_position_risk_usd(float(pos.get("quantity") or 0), entry, stop)
        stop_distance_pct = ((entry - stop) / entry * 100) if entry > 0 and stop > 0 else 0.0
        total_risk += risk_usd
        position_risks.append(
            {
                "symbol": pos.get("symbol") or "",
                "risk_usd": round(risk_usd, 2),
                "risk_pct": round((risk_usd / equity * 100) if equity > 0 else 0.0, 4),
                "stop_distance_pct": round(stop_distance_pct, 4),
            }
        )
    return position_risks, total_risk


async def _read_positions_for_risk_from_sqlite() -> list[dict[str, Any]]:
    """Async wrapper for _read_positions_for_risk_from_sqlite_sync."""
    return await asyncio.to_thread(_read_positions_for_risk_from_sqlite_sync)


def _read_position_lots_from_sqlite_sync() -> list[SimpleNamespace] | None:
    """Open position rows with the fields slot accounting needs; None when unreadable."""
    conn = None
    try:
        conn = sqlite3.connect(DATABASE_PATH)
        rows = conn.execute("SELECT symbol, engine_id, status, quantity FROM portfolio_engine_positions WHERE quantity > 0").fetchall()
        return [SimpleNamespace(symbol=row[0] or "", engine_id=row[1] or "", status=row[2] or "ACTIVE", quantity=float(row[3] or 0)) for row in rows]
    except Exception as e:
        logger.debug("Position lots SQLite read failed: %s", e)
        return None
    finally:
        if conn:
            conn.close()


@router.get("/pnl-reconciliation")
async def get_pnl_reconciliation(force: bool = False, cached_only: bool = False) -> dict[str, Any]:
    """Live result reconciled against Binance.US fills, separated from paper.

    ``paper_trades`` holds paper and live rows in one table and the stored
    ``portfolio_engine_ledger.realized_pnl`` is a historical sum of both.
    Reporting that total as performance credits the live account with
    simulated profit earned before live execution began.

    Returns three separated figures, the matched/unmatched fill counts,
    exchange fees and the reconciliation window. Nothing is rewritten.
    """
    try:
        from backend.database_schema import DATABASE_PATH
        from backend.services.execution_mode_service import is_live_execution_allowed_sync
        from backend.services.live_exchange_equity import equity_basis_from_db
        from backend.services.live_pnl_reconciliation import (
            UNFETCHED_RECONCILIATION,
            account_basis_for_presentation,
            compact_reconciliation_payload,
            get_reconciliation,
            presentation_fields,
            schedule_reconciliation_refresh,
        )

        use_cache = cached_only and not force
        raw = await get_reconciliation(str(DATABASE_PATH), force=force, cached_only=use_cache)
        if use_cache and (raw.get("stale") or raw.get("error") == UNFETCHED_RECONCILIATION or not raw.get("ok")):
            schedule_reconciliation_refresh(str(DATABASE_PATH))
        ledger = {}
        try:
            conn = sqlite3.connect(f"file:{DATABASE_PATH}?mode=ro", uri=True, timeout=5)
            row = conn.execute("SELECT principal, cash_balance, total_equity FROM portfolio_engine_ledger WHERE id=1").fetchone()
            conn.close()
            if row:
                ledger = {
                    "principal": float(row[0] or 0.0),
                    "cash_balance": float(row[1] or 0.0),
                    "total_equity": float(row[2] or 0.0),
                }
        except Exception:
            ledger = {}
        return {
            "success": True,
            "data": compact_reconciliation_payload(raw),
            "presentation": presentation_fields(
                raw,
                is_live=bool(is_live_execution_allowed_sync()),
                **account_basis_for_presentation(
                    str(DATABASE_PATH),
                    **equity_basis_from_db(
                        str(DATABASE_PATH),
                        cash_usdt=float(ledger.get("cash_balance") or ledger.get("total_equity") or 0.0),
                        principal=float(ledger.get("principal") or 0.0),
                    ),
                ),
            ),
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
    except Exception as e:
        logger.exception("Error building live P&L reconciliation: %s", e)
        raise HTTPException(status_code=500, detail=str(e)) from e


@router.get("/ledger")
async def get_portfolio_ledger() -> dict[str, Any]:
    """
    Get Portfolio Engine ledger - CANONICAL BALANCE SOURCE (BUG-002 Fix)

    This is the authoritative source of truth for all balance/equity data.
    Dashboard and all services must use this endpoint, not PaperTradingService.

    Returns:
    - principal: Initial capital
    - cash_balance: Available cash
    - positions_value: Current value of all open positions
    - realized_pnl: Closed trade profits/losses
    - unrealized_pnl: Open position mark-to-market
    - total_equity: cash + positions_value (INVARIANT: must match)
    - account_status: HEALTHY, OVERALLOCATED, etc.
    - trading_paused: Whether trading is currently paused
    - pause_reason: Reason if paused
    """
    try:
        engine = get_portfolio_engine()

        # Auto-initialize if needed
        from backend.services.portfolio_engine import is_portfolio_engine_initialized

        if not is_portfolio_engine_initialized():
            await initialize_portfolio_engine()

        # Keep the historical book separate when verified PAPER is authoritative.
        from backend.services.verified_paper_authority import apply_status_authority

        ledger = await asyncio.to_thread(apply_status_authority, await engine.get_ledger(), DATABASE_PATH)

        # BUG #30 FIX: Validate equity invariant
        # INVARIANT: total_equity should equal cash_balance + positions_value
        cash_balance = float(ledger.get("cash_balance", 0))
        # The ledger exposes the authoritative scalar `positions_value`; it has no
        # `positions` collection. Summing that absent key yielded 0.0 and raised a
        # false EQUITY INVARIANT BROKEN alarm on every call with an open position.
        positions_value = _authoritative_positions_value(ledger)
        total_equity = float(ledger.get("total_equity", 0))
        expected_equity = cash_balance + positions_value

        # Check if invariant holds (allow 0.01 USD tolerance for rounding)
        invariant_check = abs(expected_equity - total_equity) < 0.01

        result = {
            "success": True,
            "ledger": ledger,
            "canonical_source": ledger.get("authoritative_book") or "portfolio_engine_ledger",
            # BUG #30 FIX: Add invariant validation to response
            "invariant_check": {
                "valid": invariant_check,
                "cash_balance": cash_balance,
                "positions_value": positions_value,
                "total_equity": total_equity,
                "expected_equity": expected_equity,
                "difference": abs(expected_equity - total_equity),
            },
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }

        if not invariant_check:
            logger.error(f"EQUITY INVARIANT BROKEN: expected {expected_equity}, got {total_equity}")
            result["warning"] = "Equity invariant violation detected - audit recommended"

        return result
    except Exception as e:
        logger.exception(f"Error getting portfolio ledger: {e}")
        raise HTTPException(status_code=500, detail=str(e)) from e


@router.get("/performance")
async def get_portfolio_performance() -> dict[str, Any]:
    """
    Get canonical profit/loss metrics from portfolio_engine_ledger.

    CANONICAL SOURCE: portfolio_engine_ledger
    Formulas:
    - total_pnl = realized_pnl + unrealized_pnl
    - equity = cash_balance + positions_value

    Trade stats derived from paper_trades for reference only.
    """
    try:
        import sqlite3

        from backend.database_schema import DATABASE_PATH

        engine = get_portfolio_engine()
        from backend.services.portfolio_engine import is_portfolio_engine_initialized

        if not is_portfolio_engine_initialized():
            await initialize_portfolio_engine()

        await engine._recompute_positions_values()
        ledger = await engine.get_ledger()
        realized_pnl = float(ledger.get("realized_pnl", 0) or 0)
        realized_pnl_live = float(ledger.get("realized_pnl_live", 0) or 0)
        realized_pnl_paper_historical = float(ledger.get("realized_pnl_paper_historical", 0) or 0)
        realized_pnl_ledger_stored = float(ledger.get("realized_pnl_ledger_stored", ledger.get("realized_pnl", 0)) or 0)
        account_execution_mode = str(ledger.get("account_execution_mode") or "")
        unrealized_pnl = float(ledger.get("unrealized_pnl", 0) or 0)
        total_equity = float(ledger.get("total_equity", 0) or 0)
        principal = float(ledger.get("principal", 0) or 0)
        cash = float(ledger.get("cash_balance", 0) or 0)
        positions = float(ledger.get("positions_value", 0) or 0)

        acct_mode = str(ledger.get("account_execution_mode") or "").strip().lower()
        non_strategy_exits = (
            "DUST_WRITEOFF",
            "ADMIN_POSITION_CLEAR",
            "STALE_PRE_CORRECTION_POSITION_CLEAR",
            "UNMATCHED_LOT_CLOSE",
            "MANUAL_SELL",
        )

        def _trades_from_sqlite():
            conn = None
            try:
                conn = sqlite3.connect(DATABASE_PATH)
                cursor = conn.cursor()
                cols = {str(r[1]) for r in cursor.execute("PRAGMA table_info(paper_trades)").fetchall()}
                pnl_expr = "COALESCE(pnl_usd_net, pnl)" if "pnl_usd_net" in cols else "pnl"
                sleeve_expr = "COALESCE(sleeve, 'ACTIVE')" if "sleeve" in cols else "'ACTIVE'"
                eng_expr = "COALESCE(engine_id, '')" if "engine_id" in cols else "''"
                tid_expr = "COALESCE(trade_id, '')" if "trade_id" in cols else "''"
                oid_expr = "COALESCE(order_id, '')" if "order_id" in cols else "''"
                rsn_expr = "COALESCE(exit_reason, '')" if "exit_reason" in cols else "''"

                clauses = ["UPPER(side) = 'SELL'", f"{pnl_expr} IS NOT NULL"]
                params: list[Any] = []
                if "mode" in cols and acct_mode in ("live", "paper"):
                    clauses.append("LOWER(COALESCE(NULLIF(TRIM(mode), ''), ?)) = ?")
                    params.extend([acct_mode, acct_mode])
                if "counts_toward_realized" in cols:
                    clauses.append("COALESCE(counts_toward_realized, 1) = 1")
                ph = ",".join("?" for _ in non_strategy_exits)
                if "exit_reason" in cols:
                    clauses.append(f"UPPER(COALESCE(exit_reason, '')) NOT IN ({ph})")
                    params.extend(non_strategy_exits)
                if "exit_type" in cols:
                    clauses.append(f"UPPER(COALESCE(exit_type, '')) NOT IN ({ph})")
                    params.extend(non_strategy_exits)

                cursor.execute(
                    f"""
                    SELECT symbol, side, quantity, price, {pnl_expr} AS net_pnl, timestamp,
                           {sleeve_expr}, {eng_expr}, {tid_expr}, {oid_expr}, {rsn_expr}
                    FROM paper_trades
                    WHERE {" AND ".join(clauses)}
                    ORDER BY timestamp DESC
                    LIMIT 500
                    """,
                    params,
                )
                return cursor.fetchall()
            except Exception as e:
                logger.warning("Failed to fetch trades from SQLite for performance metrics: %s", e)
                return []
            finally:
                if conn:
                    conn.close()

        import asyncio

        loop = asyncio.get_running_loop()
        rows = await loop.run_in_executor(None, _trades_from_sqlite)

        total_trades = len(rows)
        wins = sum(1 for r in rows if r[4] is not None and float(r[4]) > 0)
        losses = sum(1 for r in rows if r[4] is not None and float(r[4]) <= 0)
        win_rate = (wins / total_trades * 100) if total_trades > 0 else 0.0

        cutover_epoch = _get_sleeve_cutover_epoch()
        trades_data = [
            {
                "symbol": r[0],
                "side": r[1],
                "quantity": r[2],
                "price": r[3],
                "pnl": float(r[4]) if r[4] is not None else None,
                "timestamp": r[5],
                "sleeve": r[6] if len(r) > 6 else "ACTIVE",
                "engine_id": r[7] if len(r) > 7 else "",
                "trade_id": r[8] if len(r) > 8 else "",
                "order_id": r[9] if len(r) > 9 else "",
                "exit_reason": r[10] if len(r) > 10 else "",
                "sleeve_era": "post" if cutover_epoch and _ts_after_cutover(r[5], cutover_epoch) else "legacy",
            }
            for r in rows[:50]
        ]

        total_pnl = total_equity - principal

        # Validate accounting identity: equity = cash + positions
        if abs(total_equity - (cash + positions)) > 0.01:
            logger.warning(
                f"ACCOUNTING_MISMATCH in /performance: total_equity={total_equity:.2f} != cash={cash:.2f} + positions={positions:.2f}",
            )

        # The displayed trading result is the exchange-reconciled live figure.
        # Paper and the stored legacy total are reported beside it, never as
        # live performance.
        pnl_presentation: dict[str, Any] = {}
        try:
            from backend.services.live_exchange_equity import equity_basis_from_db
            from backend.services.live_pnl_reconciliation import (
                UNFETCHED_RECONCILIATION,
                account_basis_for_presentation,
                get_reconciliation,
                presentation_fields,
                schedule_reconciliation_refresh,
            )

            # Cache only: /performance must not wait on exchange round trips.
            # The dedicated /pnl-reconciliation poll refreshes the cache.
            _recon = await get_reconciliation(str(DATABASE_PATH), cached_only=True)
            if str(_recon.get("error") or "") == UNFETCHED_RECONCILIATION:
                schedule_reconciliation_refresh(str(DATABASE_PATH))
            pnl_presentation = presentation_fields(
                _recon,
                is_live=account_execution_mode == "live",
                **account_basis_for_presentation(
                    str(DATABASE_PATH),
                    **equity_basis_from_db(
                        str(DATABASE_PATH),
                        cash_usdt=cash,
                        principal=principal,
                    ),
                ),
            )
        except Exception as exc:
            logger.warning("PNL_RECONCILIATION_UNAVAILABLE: %s", exc)
            pnl_presentation = {
                "primary_result_label": "LIVE (recorded, not exchange-reconciled)",
                "primary_result_is_exchange_reconciled": False,
                "reconciliation_error": str(exc)[:200],
            }

        built = {
            "success": True,
            "pnl_presentation": pnl_presentation,
            "performance": {
                "account_execution_mode": account_execution_mode,
                "realized_pnl": realized_pnl,
                "realized_pnl_live": realized_pnl_live,
                "realized_pnl_paper_historical": realized_pnl_paper_historical,
                "realized_pnl_ledger_stored": realized_pnl_ledger_stored,
                "realized_pnl_ledger_stored_label": "LEGACY MIXED TOTAL (historical, not live profit)",
                "unrealized_pnl": unrealized_pnl,
                "total_pnl": total_pnl,
                "component_pnl_sum": realized_pnl + unrealized_pnl,
                "total_trades": total_trades,
                "winning_trades": wins,
                "losing_trades": losses,
                "win_rate": win_rate,
                "total_equity": total_equity,
                "principal": principal,
                "cash_balance": cash,
                "positions_value": positions,
            },
            "trades": trades_data,
            "canonical_source": "portfolio_engine_ledger",
            "sleeve_cutover_epoch": _get_sleeve_cutover_epoch(),
            "accounting_check": {
                "equity": total_equity,
                "cash_plus_positions": cash + positions,
                "pnl": total_pnl,
                "realized_plus_unrealized": realized_pnl + unrealized_pnl,
                "formula_1": "total_equity = cash_balance + positions_value",
                "formula_2": "total_pnl = total_equity - principal",
                "formula_3": "component_pnl_sum = realized_pnl + unrealized_pnl (open-book MTM; may differ from account return)",
            },
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        from backend.services.verified_paper_authority import apply_performance_authority

        return apply_performance_authority(built, DATABASE_PATH)
    except Exception as e:
        logger.exception(f"Error getting portfolio performance: {e}")
        raise HTTPException(status_code=500, detail=str(e)) from e


def _status_books() -> dict[str, dict[str, Any]]:
    """Top of book from Redis. The API process does not own the integration price cache."""
    books: dict[str, dict[str, Any]] = {}
    try:
        from backend.config.redis_config import get_redis_client
        from backend.services.spread_book_telemetry import read_market_book

        client = get_redis_client()
        for symbol in ("BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT"):
            book = read_market_book(client, symbol)
            if not book:
                continue
            books[f"{symbol[:-4]}-USDT"] = {
                "bid": book.get("bid") or book.get("best_bid"),
                "ask": book.get("ask") or book.get("best_ask"),
                "price": book.get("midpoint") or book.get("price"),
                "ts": book.get("timestamp") or book.get("ts"),
                "source": book.get("source") or "redis",
            }
    except Exception:
        logger.debug("STATUS_BOOK_UNAVAILABLE", exc_info=True)
    return books


@router.get("/performance/by-version")
async def get_performance_by_version() -> dict[str, Any]:
    """Current-version vs legacy closed-trade performance per engine. Read-only.

    Current = BUY stamped with the engine's current strategy + entry contract and
    closed under the current exit contract. Legacy = everything else (retained,
    never current performance). Counts carry no permission consequence.
    """
    try:
        from backend.services.strategy_version import performance_by_version

        data = await asyncio.to_thread(performance_by_version, os.getenv("TRADING_DB_PATH", DATABASE_PATH))
        return {"success": True, "data": data}
    except Exception as exc:
        logger.exception("performance-by-version failed: %s", exc)
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.get("/adaptive/state")
async def get_adaptive_state() -> dict[str, Any]:
    """Current learned adaptive state per engine, as the next candidate reads it. Read-only."""
    try:
        from backend.services.adaptive_learning import adaptive_state_report

        data = await asyncio.to_thread(adaptive_state_report, os.getenv("TRADING_DB_PATH", DATABASE_PATH))
        return {"success": True, "data": data}
    except Exception as exc:
        logger.exception("adaptive-state failed: %s", exc)
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.get("/adaptive/calibration")
async def get_adaptive_calibration() -> dict[str, Any]:
    """Verified paper round trips and decision-time forecast reliability."""
    try:
        from backend.services.paper_intelligence import calibration as calibration_report

        data = await asyncio.to_thread(calibration_report, os.getenv("TRADING_DB_PATH", DATABASE_PATH))
        return {"success": True, "data": data}
    except Exception as exc:
        logger.exception("adaptive-calibration failed: %s", exc)
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.get("/adaptive/day-candidate-markouts")
async def get_day_candidate_markouts(window_days: float = 7.0) -> dict[str, Any]:
    """Current-version DAY candidate markouts by decision state and setup. Read-only."""
    try:
        from backend.services.adaptive_learning import day_candidate_markout_report

        data = await asyncio.to_thread(day_candidate_markout_report, os.getenv("TRADING_DB_PATH", DATABASE_PATH), window_days)
        return {"success": True, "data": data}
    except Exception as exc:
        logger.exception("day-candidate-markouts failed: %s", exc)
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.get("/adaptive/scalp-value")
async def get_scalp_value_status() -> dict[str, Any]:
    """SCALP learned continuation value: installed, label clock, effective samples, mean advantage. Read-only."""
    try:
        from backend.services.scalp_v2.continuation_value import status

        data = await asyncio.to_thread(status, os.getenv("TRADING_DB_PATH", DATABASE_PATH))
        return {"success": True, "data": data}
    except Exception as exc:
        logger.exception("scalp-value status failed: %s", exc)
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.get("/adaptive/abstention")
async def get_adaptive_abstention(window_days: float = 7.0) -> dict[str, Any]:
    """Keys carrying a learned negative net expectancy (telemetry, no live veto). Read-only."""
    try:
        from backend.services.adaptive_learning import abstention_report

        data = await asyncio.to_thread(abstention_report, os.getenv("TRADING_DB_PATH", DATABASE_PATH), window_days)
        return {"success": True, "data": data}
    except Exception as exc:
        logger.exception("adaptive-abstention failed: %s", exc)
        raise HTTPException(status_code=503, detail=str(exc)) from exc


_portfolio_status_inflight: asyncio.Task | None = None


@router.get("/status")
async def get_portfolio_status() -> dict[str, Any]:
    """Coalesce overlapping dashboard requests, without caching stale balances."""
    global _portfolio_status_inflight
    task = _portfolio_status_inflight
    if task is None or task.done() or task.get_loop() is not asyncio.get_running_loop():
        task = asyncio.create_task(_build_portfolio_status())
        _portfolio_status_inflight = task
    try:
        return await asyncio.shield(task)
    finally:
        if task.done() and _portfolio_status_inflight is task:
            _portfolio_status_inflight = None


async def _build_portfolio_status() -> dict[str, Any]:
    """
    Get full portfolio status including:
    - All open positions with entry price and quantity
    - Total equity and cash balance
    - Position count vs max allowed

    Verified paper authority supplies its own reconciled ledger and actual
    policy-driven exits; legacy cache fields are observational.

    Read-only: no write txn, no FIFO reconcile, no SQLite mutations.
    """
    try:
        from backend.services.portfolio_engine import ensure_portfolio_engine_readable

        # Read-only bootstrap — never full initialize_from_canonical_sources (FIFO/Binance).
        engine = await ensure_portfolio_engine_readable()

        # Live multi-process: pull ledger/positions from SQLite (see _ensure_engine_positions_match_sqlite).
        # Paper / single-process: skip reload unless external supervisor or live worker is active.
        # Always mutation-free on GET — writer owns FIFO reconcile / heals.
        try:
            await engine._load_ledger_from_sqlite(allow_mutations=False)
            await engine._load_positions_from_sqlite(allow_mutations=False)
        except sqlite3.OperationalError as e:
            if is_locked_error(e):
                raise HTTPException(
                    status_code=503,
                    detail={"error": "sqlite_busy", "message": "database is locked"},
                ) from e
            raise
        except Exception as e:
            logger.warning("STATUS_SQLITE_RELOAD failed: %s", e)
        # Redis/cache marks only — never Binance REST on GET (was hanging status under load).
        await engine._recompute_positions_values(None, allow_network_mtm=False)
        status = await asyncio.to_thread(engine.get_portfolio_status, read_only=True)
        # Align top-level unrealized with recomputed engine marks (same as ledger MTM persist).
        status["unrealized_pnl"] = engine._unrealized_pnl
        status["positions_value"] = engine._positions_value
        status["total_equity"] = engine._total_equity
        status["account_equity"] = engine._total_equity
        status["operational_equity"] = engine._total_equity
        status["equity_check"] = engine.cash_balance + engine._positions_value
        sqlite_count = await asyncio.to_thread(_sqlite_open_positions_count_sync)
        status["positions"] = status.get("open_positions", [])
        status["sqlite_open_positions_count"] = sqlite_count
        status_position_rows = len(status.get("open_positions") or [])
        if status_position_rows != sqlite_count:
            logger.warning(
                "STATUS_POSITIONS_MISMATCH: position_rows=%s sqlite=%s",
                status_position_rows,
                sqlite_count,
            )
        engine_status = get_portfolio_integration().get_status()

        # CANONICAL FIX: No Redis overrides in PAPER mode
        # Use portfolio_engine ledger as single source for accounting
        # status already derives from engine which persists to portfolio_engine_ledger

        # Validate operational identity: account_equity == cash + positions_value (canonical ledger)
        cash = status.get("cash_balance", 0.0)
        positions = status.get("positions_value", 0.0)
        operational = float(status.get("account_equity", cash + positions))
        if abs(operational - (cash + positions)) > 0.01:
            logger.warning(
                "OPERATIONAL_EQUITY_MISMATCH: operational=%.2f != cash=%.2f + positions=%.2f",
                operational,
                cash,
                positions,
            )

        # C4: underwater thesis with profit-only hold is normal — not degraded.
        try:
            status["exit_blocked_positions"] = []
        except Exception as e:
            logger.debug("STATUS_DEGRADED_CHECK skipped: %s", e)

        pnl_presentation: dict[str, Any] = {}
        try:
            from backend.database_schema import DATABASE_PATH
            from backend.services.execution_mode_service import is_live_execution_allowed_sync
            from backend.services.live_pnl_reconciliation import (
                UNFETCHED_RECONCILIATION,
                account_basis_for_presentation,
                get_reconciliation,
                presentation_fields,
                schedule_reconciliation_refresh,
            )

            _recon = await get_reconciliation(str(DATABASE_PATH), cached_only=True)
            if str(_recon.get("error") or "") == UNFETCHED_RECONCILIATION:
                schedule_reconciliation_refresh(str(DATABASE_PATH))
            net_liq = status.get("net_liquidatable_equity")
            pnl_presentation = presentation_fields(
                _recon,
                is_live=bool(is_live_execution_allowed_sync()),
                **account_basis_for_presentation(
                    str(DATABASE_PATH),
                    current_equity=float(status.get("cash_usdt") or status.get("cash_balance") or 0.0),
                    forward_baseline_equity=float(status.get("forward_baseline_equity") or status.get("principal") or 0.0),
                    net_liquidatable_equity=float(net_liq) if net_liq is not None else None,
                    baseline_dust_known=bool(status.get("baseline_dust_known")),
                ),
            )
            status["pnl_presentation"] = pnl_presentation
        except Exception as exc:
            logger.warning("STATUS_PNL_RECONCILIATION_UNAVAILABLE: %s", exc)
            pnl_presentation = {
                "primary_result_label": "LIVE (recorded, not exchange-reconciled)",
                "primary_result_is_exchange_reconciled": False,
                "reconciliation_error": str(exc)[:200],
            }
            status["pnl_presentation"] = pnl_presentation

        try:
            from backend.database_schema import DATABASE_PATH
            from backend.services.candle_contract import candle_contract_matrix

            books = await asyncio.to_thread(_status_books)
            status["candle_contract"] = await asyncio.to_thread(candle_contract_matrix, str(DATABASE_PATH), books=books)
        except Exception as exc:
            logger.warning("STATUS_CANDLE_CONTRACT_UNAVAILABLE: %s", exc)
            status["candle_contract"] = {"error": str(exc)[:200]}

        try:
            from backend.services.microstructure_engine import compute_stats
            from backend.services.mystic_maintenance import maintenance_status_summary

            status["maintenance"] = await asyncio.to_thread(maintenance_status_summary)
            status["microstructure_compute"] = await asyncio.to_thread(compute_stats)
        except Exception as exc:
            status["maintenance"] = {"error": str(exc)[:200]}

        try:
            from backend.database_schema import DATABASE_PATH
            from backend.services.continuation_checkpoint import checkpoint_status
            from backend.services.portfolio_engine import read_reconcile_state

            status["continuation_checkpoint"] = await asyncio.to_thread(checkpoint_status, str(DATABASE_PATH))
            recovery = await asyncio.to_thread(read_reconcile_state)
            status["startup_recovery_complete"] = recovery.get("startup_recovery_complete")
            status["account_reconciliation_status"] = recovery.get("account_reconciliation_status")
            status["first_exit_pass_complete"] = recovery.get("first_exit_pass_complete")
            status["protection_ready"] = recovery.get("protection_ready")
            status["entry_ready"] = recovery.get("entry_ready")
            if recovery.get("account_reconciliation_status") not in (None, "ok") and status.get("effective_entry_permitted"):
                status["effective_entry_permitted"] = False
                status["entry_block_reason"] = "ACCOUNT_RECONCILIATION_" + str(recovery.get("account_reconciliation_status")).upper()
        except Exception as exc:
            status["continuation_checkpoint"] = {"error": str(exc)[:200]}

        from backend.services.verified_paper_authority import apply_status_authority

        status = await asyncio.to_thread(apply_status_authority, status, DATABASE_PATH)
        return {
            "success": True,
            "data": status,
            "pnl_presentation": status.get("pnl_presentation", pnl_presentation),
            "canonical_source": status.get("authoritative_book") or "portfolio_engine_ledger",
            "adopted_equity": status.get("total_equity", engine._total_equity),
            "adopted_cash": status.get("cash_balance", engine.cash_balance),
            "adopted_positions": status.get("open_positions_count", engine._count_live_slots()),
            "dust_pending_positions_current": status.get("dust_pending_positions_current", engine_status["dust_pending_positions_current"]),
            "dust_drift_events_total": engine_status["dust_drift_events_total"],
            "dust_reconcile_runs_total": engine_status["dust_reconcile_runs_total"],
            "accounting_check": "verified_paper equity = cash + fee_adjusted_positions = principal + realized_pnl + unrealized_pnl; the portfolio ledger stays under legacy_portfolio_ledger",
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.exception(f"Error getting portfolio status: {e}")
        raise HTTPException(status_code=500, detail=str(e)) from e


@router.get("/metrics")
async def get_engine_metrics() -> dict[str, Any]:
    """P4.1: Expose engine counters for audits (buys_attempted, buys_executed, cooldown_blocks, etc.)."""
    try:
        engine = get_portfolio_engine()
        return {"success": True, "metrics": engine.get_metrics(), "timestamp": datetime.now(timezone.utc).isoformat()}
    except Exception as e:
        logger.exception(f"Error getting engine metrics: {e}")
        raise HTTPException(status_code=500, detail=str(e)) from e


@router.get("/gates/today")
async def get_day_gates_today(date: str | None = None) -> dict[str, Any]:
    """DAY gate counters for today (or YYYY-MM-DD) — top blockers by hard_blocked."""
    try:
        from backend.services.day_gate_registry import registry_snapshot
        from backend.services.day_gate_telemetry import counters_today, ensure_day_gate_schema

        ensure_day_gate_schema(DATABASE_PATH)
        rows = counters_today(DATABASE_PATH, date=date)
        return {
            "success": True,
            "date": date or datetime.now(timezone.utc).strftime("%Y-%m-%d"),
            "data": {"gates": rows, "top_blockers": rows[:15]},
            "registry": {
                "decision_policy_version": registry_snapshot().get("decision_policy_version"),
                "threshold_freeze_active": registry_snapshot().get("threshold_freeze_active"),
            },
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
    except Exception as e:
        logger.exception("Error getting day gate counters: %s", e)
        raise HTTPException(status_code=500, detail=str(e)) from e


@router.get("/gates/registry")
async def get_day_gate_registry() -> dict[str, Any]:
    """Versioned DAY gate registry snapshot."""
    try:
        from backend.services.day_gate_registry import registry_snapshot

        return {"success": True, "data": registry_snapshot(), "timestamp": datetime.now(timezone.utc).isoformat()}
    except Exception as e:
        logger.exception("Error getting day gate registry: %s", e)
        raise HTTPException(status_code=500, detail=str(e)) from e


@router.get("/attribution/today")
async def get_day_attribution_today(date: str | None = None) -> dict[str, Any]:
    """Executed PnL + gate opportunity (shadow rejects) for DAY measurement window."""
    try:
        from backend.services.day_gate_telemetry import attribution_report, ensure_day_gate_schema, shadow_rejects_summary

        ensure_day_gate_schema(DATABASE_PATH)
        report = attribution_report(DATABASE_PATH, date=date)
        shadows = shadow_rejects_summary(DATABASE_PATH, limit=30)
        return {
            "success": True,
            "data": {**report, "shadow_summary": shadows},
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
    except Exception as e:
        logger.exception("Error getting day attribution: %s", e)
        raise HTTPException(status_code=500, detail=str(e)) from e


@router.get("/positions")
async def get_open_positions() -> dict[str, Any]:
    """
    Get all open positions with the fields Mystic actually uses.

    DAY_V2 exits follow the live DAY_V2 contract described in position_exit_policy.
    """
    try:
        from backend.services.day_v2.live_exit_evaluator import day_v2_exit_policy
        from backend.services.portfolio_engine import ensure_portfolio_engine_readable
        from backend.services.verified_paper_authority import verified_positions_payload

        verified = verified_positions_payload(DATABASE_PATH, day_v2_exit_policy())
        if verified is not None:
            return verified
        engine = await ensure_portfolio_engine_readable()

        await _ensure_engine_positions_match_sqlite(engine, allow_mutations=False)
        try:
            await engine._load_ledger_from_sqlite(allow_mutations=False)
            await engine._load_positions_from_sqlite(allow_mutations=False)
        except Exception as e:
            logger.warning("POSITIONS_SQLITE_RELOAD failed: %s", e)
        await engine._recompute_positions_values(None, allow_network_mtm=False)
        positions = []

        for symbol, pos in engine.open_positions.items():
            if getattr(pos, "status", "ACTIVE") == "DUST_PENDING":
                continue
            positions.append(engine.build_open_position_api_row(symbol, pos))
        engine.enrich_open_position_rows_from_buy_explain(positions)

        return {
            "success": True,
            "data": {
                "positions": positions,
                "count": len(positions),
                "max_positions": engine.get_max_open_positions(),
                "position_exit_policy": day_v2_exit_policy(),
            },
            "positions": positions,
            "count": len(positions),
            "max_positions": engine.get_max_open_positions(),
            "position_exit_policy": day_v2_exit_policy(),
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
    except Exception as e:
        logger.exception(f"Error getting positions: {e}")
        raise HTTPException(status_code=500, detail=str(e)) from e


@router.get("/coin/{symbol}")
async def get_coin_status(symbol: str) -> dict[str, Any]:
    """
    Get per-coin performance metrics:
    - Is paused and pause end time
    - 24h trade count and P&L
    - Rolling 20-trade win rate
    - Expectancy and sizing multiplier
    """
    try:
        symbol = symbol.upper().replace("/", "").replace("-", "").replace("_", "")
        if not symbol.endswith("USDT"):
            symbol = f"{symbol}USDT"

        engine = get_portfolio_engine()
        status = engine.get_coin_status(symbol)

        return {
            "success": True,
            "data": status,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
    except Exception as e:
        logger.exception(f"Error getting coin status for {symbol}: {e}")
        raise HTTPException(status_code=500, detail=str(e)) from e


@router.get("/coins")
async def get_all_coins_status() -> dict[str, Any]:
    """
    Get performance metrics for all coins in the trading universe.
    """
    try:
        engine = get_portfolio_engine()

        coins = []
        for symbol in TRADING_SYMBOLS:
            ccxt_symbol = f"{symbol[:-4]}/USDT" if symbol.endswith("USDT") else symbol
            status = engine.get_coin_status(ccxt_symbol)
            coins.append(status)

        return {
            "success": True,
            "coins": coins,
            "count": len(coins),
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
    except Exception as e:
        logger.exception(f"Error getting all coins status: {e}")
        raise HTTPException(status_code=500, detail=str(e)) from e


@router.get("/unified-ev-contract")
async def get_unified_ev_contract_manifest() -> dict[str, Any]:
    """
    Item p22: the declarative manifest of every ranking/EV/sizing/exit
    family currently wired into DAY and/or SCALP, with each family's real
    live weight/cap (never a hardcoded duplicate), stage, and module
    location. Single source of truth for "what feeds ranking and how much."
    """
    try:
        from backend.services.unified_ev_contract import manifest_as_dict

        return {
            "success": True,
            "manifest": manifest_as_dict(),
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
    except Exception as e:
        logger.exception(f"Error getting unified EV contract manifest: {e}")
        raise HTTPException(status_code=500, detail=str(e)) from e


@router.get("/unified-ev-contract/{symbol}")
async def get_unified_ev_contract_snapshot(symbol: str) -> dict[str, Any]:
    """
    Item p22: per-symbol audit breakdown — flattens the live ai_context
    Redis payload for `symbol` (+ SCALP ranking meta when available) into
    one per-family view for "why did this symbol rank where it did."
    """
    try:
        symbol = symbol.upper().replace("/", "").replace("-", "").replace("_", "")
        if not symbol.endswith("USDT"):
            symbol = f"{symbol}USDT"

        from backend.services.unified_ev_contract import compute_unified_ranking_snapshot

        engine = get_portfolio_engine()
        ctx_payload, ctx_age_sec = engine._get_context_payload(symbol)

        scalp_meta: dict[str, Any] | None = None
        with contextlib.suppress(Exception):
            from backend.services.binance_scalp.scalp_strategy_router import get_last_ranking_meta

            scalp_meta = get_last_ranking_meta(symbol)

        calibration: dict[str, Any] | None = None
        with contextlib.suppress(Exception):
            from backend.services.ai_calibration_tracker import calibration_confidence_multiplier

            cal_mult, cal_reason = calibration_confidence_multiplier(symbol)
            calibration = {"mult": cal_mult, "reason": cal_reason}

        snapshot = compute_unified_ranking_snapshot(symbol, ctx_payload=ctx_payload, scalp_ranking_meta=scalp_meta, calibration=calibration)
        snapshot["ctx_age_sec"] = ctx_age_sec if ctx_age_sec != float("inf") else None
        return {
            "success": True,
            "data": snapshot,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
    except Exception as e:
        logger.exception(f"Error getting unified EV contract snapshot for {symbol}: {e}")
        raise HTTPException(status_code=500, detail=str(e)) from e


@router.get("/model-calibration")
async def get_model_calibration_snapshots() -> dict[str, Any]:
    """
    Item p12: latest persisted Brier score / ECE model-probability
    calibration snapshot per symbol (backend/services/
    ai_calibration_tracker.py — how well predicted confidence matches
    realized win rate), recomputed every 15 minutes by the background
    calibration-tracking loop in start_ai_learning.py. Diagnostic-only —
    never gates trading. Distinct from the existing `/calibration` endpoint
    below, which reports trade-level profitability calibration (win rate,
    profit factor, cost drag), not model probability calibration.
    """
    try:
        rows: list[dict[str, Any]] = []
        with connect_ro(DATABASE_PATH) as conn:
            conn.row_factory = sqlite3.Row
            for r in conn.execute(
                """
                SELECT symbol, computed_at_utc, sample_count, brier_score, ece, available, degraded, degraded_reason
                FROM ai_calibration_snapshots
                WHERE id IN (
                    SELECT MAX(id) FROM ai_calibration_snapshots GROUP BY symbol
                )
                ORDER BY symbol
                """
            ):
                rows.append(dict(r))
        return {
            "success": True,
            "snapshots": rows,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
    except Exception as e:
        logger.exception(f"Error getting calibration snapshots: {e}")
        raise HTTPException(status_code=500, detail=str(e)) from e


@router.get("/walk-forward/{symbol}")
async def get_walk_forward_report(symbol: str, strategy_id: str = "day", n_splits: int = 5) -> dict[str, Any]:
    """
    Item p13: purged/embargoed walk-forward validation report for `symbol`
    — real after-cost win rate/profit factor/drawdown per fold from
    ai_outcome_training_rows, with training rows whose outcome window
    overlaps each test fold purged (+ a boundary embargo), removing the
    lookahead leakage present in every plain chronological split elsewhere
    in the repo. Offline diagnostic — never called from the live decision
    path.
    """
    try:
        symbol = symbol.upper().replace("/", "").replace("-", "").replace("_", "")
        if not symbol.endswith("USDT"):
            symbol = f"{symbol}USDT"

        from backend.services.walk_forward_validation import load_and_report_for_symbol

        report = load_and_report_for_symbol(strategy_id, symbol, db_path=DATABASE_PATH, n_splits=n_splits)
        return {
            "success": True,
            "data": report.to_dict(),
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
    except Exception as e:
        logger.exception(f"Error getting walk-forward report for {symbol}: {e}")
        raise HTTPException(status_code=500, detail=str(e)) from e


@router.get("/feature-ablation/{symbol}")
async def get_feature_ablation_report(symbol: str, strategy_id: str = "day") -> dict[str, Any]:
    """
    Item p14: zero-ablation impact of each named feature family on real
    after-cost net expectancy/profit factor/drawdown/MFE-capture, measured
    against the live active model artifact + real closed-trade outcome
    rows. Offline diagnostic — never called from the live decision path.
    """
    try:
        symbol = symbol.upper().replace("/", "").replace("-", "").replace("_", "")
        if not symbol.endswith("USDT"):
            symbol = f"{symbol}USDT"

        from backend.services.feature_family_ablation import load_and_run_ablation_for_symbol
        from backend.services.live_strategy_contracts import per_coin_artifact_file

        model_path = per_coin_artifact_file("models/active", strategy_id, symbol)
        report = load_and_run_ablation_for_symbol(strategy_id, symbol, db_path=DATABASE_PATH, model_artifact_path=str(model_path))
        return {
            "success": True,
            "data": report.to_dict(),
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
    except Exception as e:
        logger.exception(f"Error getting feature ablation report for {symbol}: {e}")
        raise HTTPException(status_code=500, detail=str(e)) from e


@router.get("/decisions")
async def get_last_decisions(count: int = 10) -> dict[str, Any]:
    """
    Get last N trade decisions with full explainability:
    - Why the trade was entered (scores, features)
    - Why it exited (trigger, R-multiple)
    - Regime state at entry
    - Coin performance snapshot

    When in-memory trade_explanations is empty, falls back to recent paper_trades
    so the panel shows trade activity.
    """
    try:
        if count < 1 or count > 100:
            count = 10

        engine = get_portfolio_engine()
        decisions = engine.get_last_decisions(count)

        return {
            "success": True,
            "decisions": decisions,
            "count": len(decisions),
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
    except Exception as e:
        logger.exception(f"Error getting decisions: {e}")
        raise HTTPException(status_code=500, detail=str(e)) from e


@router.get("/risk")
async def get_risk_metrics() -> dict[str, Any]:
    """
    Get portfolio-level account-state metrics for the dashboard:
    - Account status (HEALTHY, ACCOUNT_OVERALLOCATED, DELEVERAGING)
    - Equity invariant status
    - Open risk to advisory stops (USD and % of equity)

    Dashboard fix: Prefer SQLite (ledger + positions) when available.
    Integration writes there; API must read shared truth, not stale engine state.
    """
    try:
        from backend.services.verified_paper_authority import read_verified_paper_view, verified_risk_view
        from backend.services.verified_paper_execution import enabled

        max_risk_pct = MAX_TOTAL_OPEN_RISK_PCT * 100
        if enabled():
            view = read_verified_paper_view(DATABASE_PATH)
            if view is not None:
                return {
                    "success": True,
                    "data": verified_risk_view(view, max_risk_pct=max_risk_pct),
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                }
        engine = get_portfolio_engine()
        sqlite_ledger = await _read_operator_status_from_sqlite()
        sqlite_positions = await _read_positions_for_risk_from_sqlite()

        if sqlite_ledger is not None:
            equity = sqlite_ledger["total_equity"]
            cash_balance = sqlite_ledger["cash_balance"]
            positions_value = sqlite_ledger["positions_value"]
            account_status = sqlite_ledger["account_status"]
            trading_paused = sqlite_ledger["trading_paused"]
            equity_check = cash_balance + positions_value
            equity_invariant_ok = abs(equity - equity_check) < 1.0
            position_risks, total_risk = _build_position_risk_rows(sqlite_positions, equity)
            risk_pct = (total_risk / equity * 100) if equity > 0 else 0.0
            pause_reason = sqlite_ledger.get("pause_reason", "") if trading_paused else None
        else:
            equity = engine._total_equity
            cash_balance = engine.cash_balance
            positions_value = engine._positions_value
            equity_check = cash_balance + positions_value
            equity_invariant_ok = abs(equity - equity_check) < 1.0
            account_status = engine._account_status.value
            trading_paused = engine._trading_paused
            pause_reason = engine._pause_reason if engine._trading_paused else None
            engine_positions = [
                {
                    "symbol": symbol,
                    "quantity": pos.quantity,
                    "entry_price": pos.entry_price,
                    "stop_price": pos.stop_price,
                }
                for symbol, pos in engine.open_positions.items()
                if getattr(pos, "status", "ACTIVE") != "DUST_PENDING"
            ]
            position_risks, total_risk = _build_position_risk_rows(engine_positions, equity)
            risk_pct = (total_risk / equity * 100) if equity > 0 else 0.0

        # CANONICAL: DB ledger + engine-derived marks — do not override cash/equity with Redis
        # (paper_trading:cash_balance can lag PaperTradingService and falsify risk / overallocated).

        return {
            "success": True,
            "data": {
                "account_status": account_status,
                "trading_paused": trading_paused,
                "pause_reason": pause_reason,
                "equity_invariant_ok": equity_invariant_ok,
                "overallocated": not equity_invariant_ok and positions_value > equity,
                "total_equity": equity,
                "cash_balance": cash_balance,
                "positions_value": positions_value,
                "available_balance": cash_balance,
                "total_open_risk_usd": round(total_risk, 2),
                "total_open_risk_pct": round(risk_pct, 4),
                "max_risk_pct": max_risk_pct,
                "risk_cap_remaining_pct": max(0, max_risk_pct - risk_pct),
                "position_risks": position_risks,
            },
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
    except Exception as e:
        logger.exception(f"Error getting risk metrics: {e}")
        raise HTTPException(status_code=500, detail=str(e)) from e


@router.get("/invariants")
async def check_invariants() -> dict[str, Any]:
    """
    Check all system invariants and return status.
    Used for monitoring and debugging.

    Dashboard fix: Use SQLite (portfolio_engine_positions) as canonical.
    Integration writes there; API must read shared truth, not stale engine state.
    """
    try:
        engine = get_portfolio_engine()
        sqlite_positions = await _read_positions_for_risk_from_sqlite()
        sqlite_symbols = {p["symbol"] for p in sqlite_positions}
        sqlite_count = len(sqlite_positions)

        # Run invariant check (engine state; may be stale in multi-process)
        is_valid = await engine._validate_invariants("api_check")
        memory_positions = set(engine.open_positions.keys())

        # Position data from SQLite (matches positions table right after buys/sells)
        return {
            "success": True,
            "data": {
                "all_invariants_pass": is_valid,
                "total_violations": engine.invariant_violations,
                "engine_positions": list(memory_positions),
                "canonical_positions": list(sqlite_symbols),
                "positions_match": memory_positions == sqlite_symbols,
                "position_count": sqlite_count,
                "max_positions": 10,
                "under_limit": sqlite_count <= 10,
                "canonical_source": "portfolio_engine_positions",
            },
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
    except Exception as e:
        logger.exception(f"Error checking invariants: {e}")
        raise HTTPException(status_code=500, detail=str(e)) from e


@router.post("/initialize")
async def initialize_engine(_: None = Depends(require_admin_key)) -> dict[str, Any]:
    """
    Initialize or re-initialize the portfolio engine from database.
    Call this after restarts or to recover from errors.
    """
    try:
        engine = await initialize_portfolio_engine(force=True)

        return {
            "success": True,
            "message": "Portfolio engine initialized from database",
            "data": {
                "open_positions": len(engine.open_positions),
                "cash_balance": engine.cash_balance,
                "principal": engine.principal,
            },
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
    except Exception as e:
        logger.exception(f"Error initializing engine: {e}")
        raise HTTPException(status_code=500, detail=str(e)) from e


@router.get("/explain/{trade_id}")
async def get_trade_explanation(trade_id: str) -> dict[str, Any]:
    """
    Get full explanation for a specific trade.
    Shows why the trade was entered and exited.
    """
    try:
        engine = get_portfolio_engine()

        if trade_id in engine.trade_explanations:
            explanation = engine.trade_explanations[trade_id].to_dict()
            return {
                "success": True,
                "data": explanation,
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }
        else:
            return {
                "success": False,
                "error": f"Trade {trade_id} not found in explanations",
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }
    except Exception as e:
        logger.exception(f"Error getting trade explanation: {e}")
        raise HTTPException(status_code=500, detail=str(e)) from e


@router.get("/debug/adoption")
async def get_adoption_debug_info() -> dict[str, Any]:
    """
    DEBUG ENDPOINT: Get adoption snapshot for verification.

    Returns:
    - Portfolio snapshot (cash, equity, principal, risk)
    - Positions snapshot (symbol, qty, entry, stops)
    - DB path and invariant status

    Use this to verify:
    - /api/portfolio-engine/status shows correct non-zero equity
    - /api/portfolio-engine/positions matches /api/paper-trading/status positions
    - Invariants pass immediately on startup
    """
    try:
        engine = get_portfolio_engine()
        debug_info = engine.get_adoption_debug_info()

        # Also get canonical source info for comparison
        canonical_positions = await engine._get_canonical_positions()

        return {
            "success": True,
            "adoption_snapshot": debug_info,
            "canonical_positions": {
                "source": "PaperTradingService.positions",
                "symbols": list(canonical_positions.keys()),
                "quantities": canonical_positions,
            },
            "match_check": {
                "engine_symbols": debug_info["symbols"],
                "canonical_symbols": list(canonical_positions.keys()),
                "match": set(debug_info["symbols"]) == set(canonical_positions.keys()),
            },
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
    except Exception as e:
        logger.exception(f"Error getting adoption debug info: {e}")
        raise HTTPException(status_code=500, detail=str(e)) from e


# =============================================================================
# ELITE HARDENING ENDPOINTS (Items 1-7)
# =============================================================================


@router.post("/control")
async def set_kill_switch(mode: str, reason: str = "", _: None = Depends(require_admin_key)) -> dict[str, Any]:
    """
    ITEM 1: Kill switch control endpoint.

    Modes:
    - PAUSE_ALL: Block all BUYs and SELLs (engine keeps running but executes nothing)
    - PAUSE_BUYS: Block BUYs only, allow SELLs (including deleverage and normal exits)
    - RESUME: Normal operation

    Persists across restarts.
    """
    try:
        engine = get_portfolio_engine()
        result = await engine.set_kill_switch(mode, reason)

        return {
            "success": result.get("success", False),
            "data": result,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
    except Exception as e:
        logger.exception(f"Error setting kill switch: {e}")
        raise HTTPException(status_code=500, detail=str(e)) from e


@router.get("/control")
async def get_kill_switch_status() -> dict[str, Any]:
    """Get current kill switch status"""
    try:
        engine = get_portfolio_engine()
        status = engine.get_kill_switch_status()

        return {
            "success": True,
            "data": status,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
    except Exception as e:
        logger.exception(f"Error getting kill switch status: {e}")
        raise HTTPException(status_code=500, detail=str(e)) from e


@router.post("/sync-from-binance")
async def force_sync_from_binance(_: None = Depends(require_admin_key)) -> dict[str, Any]:
    """
    Force re-sync from Binance US (LIVE mode only).
    Use when dashboard shows wrong balance/positions after a clear or disconnect.
    """
    try:
        engine = get_portfolio_engine()
        if not getattr(engine, "_live_execution_enabled", False):
            return {
                "success": False,
                "message": "LIVE_EXECUTION disabled - sync from Binance only applies in live mode",
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }
        live_svc = getattr(engine, "_live_service", None)
        if not live_svc:
            return {
                "success": False,
                "message": "Live trading service not initialized",
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }
        pre_cash = engine.cash_balance
        pre_positions = len(engine.open_positions)
        pre_equity = engine._total_equity

        balance_result = await live_svc.get_balance("binanceus", force_refresh=True)
        if balance_result.get("status") != "success":
            return {
                "success": False,
                "message": f"Binance balance fetch failed: {balance_result.get('error', 'unknown')}",
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }
        total_balances = balance_result.get("balance", {}).get("total", {}) or {}
        free_balances = balance_result.get("balance", {}).get("free", {}) or {}
        exchange_usdt = float(free_balances.get("USDT", 0) or 0)
        await engine.sync_cash_from_exchange(exchange_usdt, "FORCE_SYNC")
        await engine.run_live_reconcile(total_balances, free_balances=free_balances, snapshot_ts=balance_result.get("fetched_at"))

        return {
            "success": True,
            "message": "Synced from Binance US",
            "before": {"cash": pre_cash, "positions": pre_positions, "equity": pre_equity},
            "after": {
                "cash": engine.cash_balance,
                "positions": len(engine.open_positions),
                "equity": engine._total_equity,
            },
            "positions": [p.symbol for p in engine.open_positions.values()],
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
    except Exception as e:
        logger.exception("Force Binance sync failed: %s", e)
        raise HTTPException(status_code=500, detail=str(e)) from e


@router.post("/sync")
async def sync_from_paper_trading(_: None = Depends(require_admin_key)) -> dict[str, Any]:
    """
    Force re-sync portfolio engine from Paper Trading Service.

    Use this when positions/balances are out of sync.
    In live mode, prefer POST /sync-from-binance to re-pull from Binance.
    """
    try:
        engine = get_portfolio_engine()

        # LIVE: if Binance-connected, run live reconcile first to import exchange positions
        if getattr(engine, "_live_execution_enabled", False) and getattr(engine, "_live_service", None):
            live_svc = engine._live_service
            balance_result = await live_svc.get_balance("binanceus", force_refresh=True)
            if balance_result.get("status") == "success":
                total_balances = balance_result.get("balance", {}).get("total", {}) or {}
                free_balances = balance_result.get("balance", {}).get("free", {}) or {}
                exchange_usdt = float(free_balances.get("USDT", 0) or 0)
                await engine.sync_cash_from_exchange(exchange_usdt, "SYNC_LIVE")
                await engine.run_live_reconcile(total_balances, free_balances=free_balances, snapshot_ts=balance_result.get("fetched_at"))
                return {
                    "success": True,
                    "message": "Re-synced from Binance US (live mode)",
                    "cash": engine.cash_balance,
                    "positions": len(engine.open_positions),
                    "equity": engine._total_equity,
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                }
            # Fall through to paper adopt if Binance fetch failed
        # CRITICAL: Ensure database schema exists before any operations
        engine._ensure_db_schema()

        # Store pre-sync state
        pre_cash = engine.cash_balance
        pre_positions = len(engine.open_positions)
        pre_equity = engine._total_equity

        # Re-adopt from canonical sources
        await engine.adopt_from_portfolios_table()
        await engine.adopt_from_positions_table()

        # Compute risk
        engine._compute_total_open_risk()

        # Validate
        await engine._validate_invariants("manual_sync")

        return {
            "success": True,
            "message": "Re-synced from Paper Trading Service",
            "before": {
                "cash_balance": pre_cash,
                "positions_count": pre_positions,
                "total_equity": pre_equity,
            },
            "after": {
                "cash_balance": engine.cash_balance,
                "positions_count": len(engine.open_positions),
                "total_equity": engine._total_equity,
                "positions_value": engine._positions_value,
            },
            "positions": [{"symbol": p.symbol, "qty": p.quantity, "entry": p.entry_price} for p in engine.open_positions.values()],
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
    except Exception as e:
        logger.exception(f"Error syncing portfolio engine: {e}")
        raise HTTPException(status_code=500, detail=str(e)) from e


async def _refresh_dashboard_canonical() -> dict[str, Any]:
    """Rebuild the dashboard snapshot. Callers with a cached payload must not wait on this."""
    cached = _DASHBOARD_CANONICAL_CACHE.get("payload")
    async with _DASHBOARD_CANONICAL_LOCK:
        cached = _DASHBOARD_CANONICAL_CACHE.get("payload")
        if cached and (time.time() - float(_DASHBOARD_CANONICAL_CACHE.get("at") or 0.0)) < _DASHBOARD_CANONICAL_TTL_SEC:
            return cached
        try:
            from backend.services.portfolio_engine import ensure_portfolio_engine_readable

            engine = await ensure_portfolio_engine_readable()

            await _ensure_engine_positions_match_sqlite(engine, allow_mutations=False)
            payload = await engine.build_dashboard_canonical_snapshot()
            from backend.services.market_data_readiness_probe import market_data_dashboard_meta_async

            md_meta = await market_data_dashboard_meta_async()
            md_meta_readiness_fields = md_meta.copy()
            md_meta_readiness_fields["ai_can_act"] = None  # Lite meta only; probe endpoint authorizes counts
            md_meta_readiness_fields["dashboard_note"] = "Call GET /api/portfolio-engine/market-data-readiness for full live Binance checks."

            from backend.services.verified_paper_authority import apply_dashboard_authority

            merged = apply_dashboard_authority(dict(payload), DATABASE_PATH)
            merged["market_data_readiness_dashboard"] = md_meta_readiness_fields

            response = {
                "success": True,
                "data": merged,
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }
            _DASHBOARD_CANONICAL_CACHE["at"] = time.time()
            _DASHBOARD_CANONICAL_CACHE["payload"] = response
            return response
        except Exception as e:
            if cached:
                return cached
            logger.exception("Error building dashboard canonical snapshot: %s", e)
            raise HTTPException(status_code=500, detail=str(e)) from e


def _schedule_dashboard_canonical_refresh() -> None:
    global _DASHBOARD_CANONICAL_REFRESH
    task = _DASHBOARD_CANONICAL_REFRESH
    if task is not None and not task.done():
        return
    _DASHBOARD_CANONICAL_REFRESH = asyncio.create_task(_refresh_dashboard_canonical())


@router.get("/dashboard-canonical")
async def get_dashboard_canonical() -> dict[str, Any]:
    """
    Single coherent snapshot for the dashboard: positions, sleeves, PnL, risk, trades, scoreboard, daily stats.
    All panels should use this path to avoid split-brain between SQLite rows and empty engine memory.
    A stale cached snapshot is returned immediately so a slow rebuild cannot trip the dashboard timeout.
    """
    cached = _DASHBOARD_CANONICAL_CACHE.get("payload")
    if cached and (time.time() - float(_DASHBOARD_CANONICAL_CACHE.get("at") or 0.0)) < _DASHBOARD_CANONICAL_TTL_SEC:
        return cached
    if cached:
        _schedule_dashboard_canonical_refresh()
        return cached
    return await _refresh_dashboard_canonical()


@router.get("/market-data-readiness")
async def get_market_data_readiness() -> dict[str, Any]:
    """
    Live Binance.US visibility probe (DAY_TRADE_SYMBOLS only).

    Intended for dashboards and smoke tests; performs multiple REST fetches per symbol.
    """
    try:
        from backend.services.market_data_readiness_probe import probe_market_data_readiness

        data = await probe_market_data_readiness()
        return {
            "success": bool(data.get("success")),
            "data": data,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
    except Exception as e:
        logger.exception("market-data-readiness probe failed: %s", e)
        raise HTTPException(status_code=500, detail=str(e)) from e


@router.get("/execution-protection")
async def get_execution_protection() -> dict[str, Any]:
    """Protected limit execution config + last preflight telemetry."""
    try:
        engine = get_portfolio_engine()
        return {
            "success": True,
            "data": engine.get_execution_protection_state(),
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
    except Exception as e:
        logger.exception("Error getting execution protection state: %s", e)
        raise HTTPException(status_code=500, detail=str(e)) from e


@router.get("/trading-economics")
async def get_trading_economics_endpoint() -> dict[str, Any]:
    """Canonical fee/cost model for dashboard (Binance.US Advanced Spot)."""
    try:
        from backend.config.binance_us_fee_schedule import verify_top_four_pairs
        from backend.config.trading_economics import get_trading_economics_display
        from backend.services.fill_fee_audit import bnb_fee_discount_status, config_fee_override_locations

        display = get_trading_economics_display()
        verification = await asyncio.to_thread(verify_top_four_pairs)
        return {
            "success": True,
            "data": {
                **display,
                "bnb_fee_discount": bnb_fee_discount_status(),
                "fee_override_locations": config_fee_override_locations(),
                "binance_us_verification": verification,
            },
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
    except Exception as e:
        logger.exception("Error getting trading economics: %s", e)
        raise HTTPException(status_code=500, detail=str(e)) from e


@router.get("/fill-fee-audit")
async def get_fill_fee_audit(limit: int = 25) -> dict[str, Any]:
    """Recent fill-fee accounting audit rows (expected vs actual on SELL)."""
    try:
        from backend.services.fill_fee_audit import ensure_fill_fee_audit_table

        ensure_fill_fee_audit_table()
        lim = max(1, min(int(limit), 200))

        def _fetch() -> list[dict[str, Any]]:
            conn = sqlite3.connect(DATABASE_PATH, timeout=3)
            conn.row_factory = sqlite3.Row
            try:
                rows = conn.execute(
                    """
                    SELECT id, ts, trade_id, symbol, mode,
                           expected_fee_usd, actual_fee_usd,
                           expected_spread_slippage_usd, realized_slippage_usd,
                           net_pnl_after_actual_fees, fee_delta_usd, slippage_delta_usd,
                           fee_from_exchange, audit_json
                    FROM portfolio_engine_fill_fee_audit
                    ORDER BY id DESC LIMIT ?
                    """,
                    (lim,),
                ).fetchall()
                return [dict(r) for r in rows]
            finally:
                conn.close()

        data = await asyncio.to_thread(_fetch)
        return {"success": True, "data": data, "count": len(data)}
    except Exception as e:
        logger.exception("Error getting fill-fee audit: %s", e)
        raise HTTPException(status_code=500, detail=str(e)) from e


@router.get("/health-pack")
async def get_health_pack(decisions: int = 50, rejects: int = 50, errors: int = 50) -> dict[str, Any]:
    """
    ITEM 2: Comprehensive health pack snapshot.

    Returns:
    - Ledger snapshot (principal/cash/positions_value/equity/pnls/account_status)
    - Open positions (full per-position state)
    - Risk metrics (open risk, cap, invariant status)
    - Last N decisions
    - Last N rejects
    - Uptime + last restart timestamp
    """
    try:
        engine = get_portfolio_engine()
        health_pack = await engine.get_health_pack(decisions, rejects, errors)

        return {
            "success": True,
            "data": health_pack,
        }
    except Exception as e:
        logger.exception(f"Error getting health pack: {e}")
        raise HTTPException(status_code=500, detail=str(e)) from e


@router.get("/closes")
async def get_position_close_ledger(limit: int = 50) -> dict[str, Any]:
    """Read the canonical position close ledger.

    Returns the most recent N rows from ``position_close_ledger`` (single
    source of truth for post-sell cooldowns). Each row covers exactly one
    closure event:

    * ``close_reason = AI_TP1`` / ``AI_TAKE_PROFIT_FULL`` -> AI net-profit sell.
    * ``close_reason = MANUAL``                          -> operator sell.
    * ``close_reason = HUMAN_MANUAL_SELL``               -> human closed on
      Binance.US; ``realized_profit_unknown=true`` when the fill could not
      be recovered from the exchange.
    * ``close_reason = DUST_WRITEOFF``                   -> dust cleanup.

    ``cooldown_until`` is epoch seconds; new buys on the symbol are blocked
    until that time regardless of close reason.
    """
    try:
        if limit < 1:
            limit = 50
        limit = min(limit, 500)
        engine = get_portfolio_engine()
        rows = engine.get_position_close_ledger(limit=limit)
        return {
            "success": True,
            "data": rows,
            "count": len(rows),
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
    except Exception as e:
        logger.exception(f"Error getting position close ledger: {e}")
        raise HTTPException(status_code=500, detail=str(e)) from e


@router.get("/audit")
async def get_audit_trail(limit: int = 200) -> dict[str, Any]:
    """
    ITEM 3: Get immutable execution audit trail.

    Returns append-only audit records with:
    - Pre/post ledger snapshots
    - Position digests
    - Invariant status
    - Entry/exit reasons
    """
    try:
        if limit < 1:
            limit = 200
        limit = min(limit, 1000)

        engine = get_portfolio_engine()
        records = await engine._get_recent_audit(limit)

        return {
            "success": True,
            "records": records,
            "count": len(records),
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
    except Exception as e:
        logger.exception(f"Error getting audit trail: {e}")
        raise HTTPException(status_code=500, detail=str(e)) from e


@router.get("/audit/export")
async def export_audit(hours: int = 24) -> dict[str, Any]:
    """
    Export audit records for last N hours (for download/reporting).
    """
    try:
        if hours < 1:
            hours = 24
        hours = min(hours, 168)

        engine = get_portfolio_engine()
        records = await engine.get_audit_export(hours)

        return {
            "success": True,
            "hours": hours,
            "records": records,
            "count": len(records),
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
    except Exception as e:
        logger.exception(f"Error exporting audit: {e}")
        raise HTTPException(status_code=500, detail=str(e)) from e


@router.get("/audit/{audit_id}")
async def get_audit_record(audit_id: int) -> dict[str, Any]:
    """Get single audit record by ID with full details"""
    try:
        engine = get_portfolio_engine()
        record = await engine.get_audit_by_id(audit_id)

        if not record:
            raise HTTPException(status_code=404, detail=f"Audit record {audit_id} not found")

        return {
            "success": True,
            "record": record,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.exception(f"Error getting audit record: {e}")
        raise HTTPException(status_code=500, detail=str(e)) from e


@router.get("/regime")
async def get_regime_status() -> dict[str, Any]:
    """
    ITEM 4: Get current regime guardrail status.

    Shows active guards:
    - VOL_SPIKE: Volatility spike reduction
    - SPREAD_SPIKE: Symbol-level spread blocks
    - DRAWDOWN_GUARD: Equity drawdown protection
    - CHURN_GUARD: Fee/slippage churn protection
    """
    try:
        engine = get_portfolio_engine()
        from backend.services.portfolio_engine import is_portfolio_engine_initialized

        if not is_portfolio_engine_initialized():
            await initialize_portfolio_engine()
        await engine.sync_regime_label_from_redis(force=True)
        status = engine.get_regime_status()

        # Extract regime and confidence from state
        state = status.get("state", {})
        regime = state.get("regime", "unknown")

        # Get confidence from regime state if available
        confidence = getattr(engine._regime_state, "confidence", 0.0) if hasattr(engine._regime_state, "confidence") else 0.0

        return {
            "success": True,
            "data": {
                **status,
                "regime": regime,
                "confidence": confidence,
            },
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
    except Exception as e:
        logger.exception(f"Error getting regime status: {e}")
        raise HTTPException(status_code=500, detail=str(e)) from e


@router.get("/orders")
async def get_pending_orders() -> dict[str, Any]:
    """
    ITEM 6: Get pending orders (for partial fill simulation).
    """
    try:
        engine = get_portfolio_engine()
        orders = await engine.get_pending_orders()

        return {
            "success": True,
            "orders": orders,
            "count": len(orders),
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
    except Exception as e:
        logger.exception(f"Error getting pending orders: {e}")
        raise HTTPException(status_code=500, detail=str(e)) from e


@router.get("/scoreboard")
async def get_scoreboard(days: int = 7) -> dict[str, Any]:
    """
    ITEM 7: Get validation scoreboard for last N days.

    Metrics:
    - trades, win_rate, expectancy_R
    - profit_factor, max_drawdown
    - fees_paid, slippage_cost, churn_ratio
    - PASS/FAIL status with reasons
    """
    try:
        if days < 1:
            days = 7
        days = min(days, 90)

        engine = get_portfolio_engine()
        scoreboard = await engine.get_scoreboard(days)

        return {
            "success": True,
            "data": scoreboard,
        }
    except Exception as e:
        logger.exception(f"Error getting scoreboard: {e}")
        raise HTTPException(status_code=500, detail=str(e)) from e


@router.get("/scoreboard/today")
async def get_scoreboard_today() -> dict[str, Any]:
    """Get today's scoreboard only (read-only — writer updates rows in integration loop)."""
    try:
        engine = get_portfolio_engine()

        # Writer owns scoreboard upserts; GET is SELECT-only.
        today = await engine.get_scoreboard_today()
        if isinstance(today, dict) and today.get("status") == "SQLITE_BUSY":
            raise HTTPException(
                status_code=503,
                detail={"error": "sqlite_busy", "message": "database is locked"},
            )

        return {
            "success": True,
            "data": today,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
    except HTTPException:
        raise
    except sqlite3.OperationalError as e:
        if is_locked_error(e):
            raise HTTPException(
                status_code=503,
                detail={"error": "sqlite_busy", "message": "database is locked"},
            ) from e
        logger.exception("Error getting today's scoreboard: %s", e)
        raise HTTPException(status_code=500, detail=str(e)) from e
    except Exception as e:
        logger.exception(f"Error getting today's scoreboard: {e}")
        raise HTTPException(status_code=500, detail=str(e)) from e


@router.get("/rejects")
async def get_recent_rejects(limit: int = 50) -> dict[str, Any]:
    """
    ITEM 2 (supplement): Get recent rejected trade attempts.

    Shows why trades were blocked with:
    - Filter name (KILL_SWITCH, REGIME_GUARD, etc.)
    - Candidate scores
    - Ledger snapshot at rejection time
    """
    try:
        if limit < 1:
            limit = 50
        limit = min(limit, 500)

        engine = get_portfolio_engine()
        rejects = list(await engine._get_recent_rejects(limit))
        try:
            with sqlite3.connect(f"file:{DATABASE_PATH}?mode=ro", uri=True, timeout=3) as conn:
                conn.row_factory = sqlite3.Row
                for r in conn.execute(
                    "SELECT symbol, cycle_ts, result, closest, unmet_json FROM day_v2_decisions WHERE result != 'FILLED' ORDER BY id DESC LIMIT ?",
                    (limit,),
                ):
                    ts_iso = datetime.fromtimestamp(float(r["cycle_ts"] or 0), tz=timezone.utc).isoformat() if r["cycle_ts"] else ""
                    res_str = str(r["result"] or "REJECTED")
                    filter_n = "DAY_V2_ENTRY" if res_str.startswith("REJECTED:") else "DAY_V2_SIGNAL"
                    reason_s = res_str.replace("REJECTED:", "")
                    if r["closest"]:
                        reason_s = f"{reason_s} ({r['closest']})"
                    rejects.append(
                        {
                            "ts": ts_iso,
                            "symbol": r["symbol"],
                            "side": "BUY",
                            "filter_name": filter_n,
                            "reason": reason_s,
                        }
                    )
            rejects.sort(key=lambda x: str(x.get("ts") or x.get("timestamp") or ""), reverse=True)
            rejects = rejects[:limit]
        except Exception:
            pass

        return {
            "success": True,
            "rejects": rejects,
            "count": len(rejects),
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
    except Exception as e:
        logger.exception(f"Error getting rejects: {e}")
        raise HTTPException(status_code=500, detail=str(e)) from e


# =============================================================================
# OPERATOR CONSOLE ENDPOINTS (Phase A)
# =============================================================================


@router.get("/execution-mode")
async def get_execution_mode_status() -> dict[str, Any]:
    """
    Get execution mode status (EXECUTION_MODE + LIVE_TRADES_ALLOWED).
    Used by dashboard switch.
    """
    try:
        from backend.services.execution_mode_service import get_execution_status

        status = await get_execution_status()
        return {"success": True, "data": status}
    except Exception as e:
        logger.exception("Error getting execution mode: %s", e)
        raise HTTPException(status_code=500, detail=str(e)) from e


@router.get("/verified-paper")
async def get_verified_paper_status() -> dict[str, Any]:
    """Paper-only account; historic live exposure and P&L stay separate."""
    from backend.services.verified_paper_execution import status

    return {"success": True, "data": await asyncio.to_thread(status, DATABASE_PATH)}


@router.get("/autonomous-research")
async def get_autonomous_research_endpoint() -> dict[str, Any]:
    """Read-only status of autonomous strategy discovery, purged validation, regime & counterfactual learning."""
    from pathlib import Path

    from backend.services.autonomous_research.discovery_and_evolution import get_autonomous_research_status

    paper_db = Path(DATABASE_PATH).resolve().with_name("verified_paper_execution.db")
    data = await asyncio.to_thread(
        get_autonomous_research_status,
        str(DATABASE_PATH),
        str(paper_db) if paper_db.is_file() else None,
    )
    return {"success": True, "data": data}


def _write_env_vars(updates: dict) -> None:
    """Read .env, update/append key=value lines, write back."""
    env_path = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), ".env")
    try:
        with open(env_path) as f:
            lines = f.readlines()
    except FileNotFoundError:
        lines = []
    result = []
    found: set[str] = set()
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("#") or "=" not in stripped:
            result.append(line)
            continue
        key = stripped.split("=", 1)[0].strip()
        if key in updates:
            result.append(f"{key}={updates[key]}\n")
            found.add(key)
        else:
            result.append(line)
    for key, val in updates.items():
        if key not in found:
            result.append(f"{key}={val}\n")
    with open(env_path, "w") as f:
        f.writelines(result)


@router.post("/execution-mode")
async def set_execution_mode(
    request: Request,
    payload: dict[str, Any],
    _: None = Depends(require_admin_key),
) -> dict[str, Any]:
    """
    Set execution mode. Body: { "mode": "paper"|"live", "live_trades_allowed": bool }.

    - mode=paper: write paper flags to .env, return restart_required
    - mode=live: validate API keys, write live flags to .env, return restart_required

    Switching TO live requires ADMIN_TOKEN authentication.
    The upfront check_live_readiness() gate is intentionally removed — it required
    LIVE_EXECUTION=true at process start, creating a chicken-and-egg deadlock when
    starting from a paper boot.  Env flags are validated here directly instead.
    """
    try:
        mode = (payload.get("mode") or "").strip().lower()

        going_live = mode == "live"
        if going_live:
            from backend.middleware.security import AdminAuthMiddleware

            if not AdminAuthMiddleware.verify_admin_token(request):
                raise HTTPException(
                    status_code=401,
                    detail="Unauthorized - ADMIN_TOKEN required to enable live trading",
                    headers={"WWW-Authenticate": "Bearer"},
                )

            # Validate required secrets exist in the environment
            missing = [k for k in ("BINANCE_API_KEY", "BINANCE_SECRET_KEY", "ADMIN_TOKEN") if not os.getenv(k)]
            if missing:
                return {
                    "success": False,
                    "error": f"Missing required env vars: {', '.join(missing)}",
                    "status": "validation_failed",
                }

            _write_env_vars(
                {
                    "TRADING_MODE": "live",
                    "MYSTIC_TRADING_MODE": "live",
                    "LIVE_EXECUTION": "true",
                    "LIVE_TRADES_ALLOWED": "true",
                    "FULL_LIVE_CONFIRMED": "true",
                    "EXECUTION_MODE": "live",
                }
            )
            logger.info("Execution mode: live flags written to .env (restart required)")
            return {
                "success": True,
                "status": "restart_required",
                "message": ("Live flags written to .env. Service must restart to activate real order placement. Use /api/system/restart to apply."),
            }

        if mode == "paper":
            _write_env_vars(
                {
                    "TRADING_MODE": "paper",
                    "MYSTIC_TRADING_MODE": "paper",
                    "LIVE_EXECUTION": "false",
                    "LIVE_TRADES_ALLOWED": "false",
                    "FULL_LIVE_CONFIRMED": "false",
                    "EXECUTION_MODE": "paper",
                }
            )
            logger.info("Execution mode: paper flags written to .env (restart required)")
            return {
                "success": True,
                "status": "restart_required",
                "message": ("Paper flags written to .env. Service must restart to deactivate live orders. Use /api/system/restart to apply."),
            }

        # Fallback: unknown mode
        return {"success": False, "error": f"Unknown mode '{mode}'. Use 'paper' or 'live'."}

    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Error setting execution mode: %s", e)
        raise HTTPException(status_code=500, detail=str(e)) from e


@router.get("/operator-config")
async def get_operator_config_endpoint() -> dict[str, Any]:
    """Dashboard: read max positions, live caps, sizing, kill switch."""
    try:
        from backend.services.operator_config_service import get_operator_config

        data = await get_operator_config()
        return {"success": True, "data": data}
    except Exception as e:
        logger.exception("Error getting operator config: %s", e)
        raise HTTPException(status_code=500, detail=str(e)) from e


@router.get("/live-readiness")
async def get_live_readiness() -> dict[str, Any]:
    """Read-only live readiness probe for operator dashboard (no secrets)."""
    try:
        from backend.services.live_readiness_service import build_live_readiness_report

        data = await build_live_readiness_report()
        return {
            "success": True,
            "data": data,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
    except Exception as e:
        logger.exception("Error building live readiness report: %s", e)
        raise HTTPException(status_code=500, detail=str(e)) from e


@router.get("/trade/{trade_id:path}")
async def get_trade_drilldown(trade_id: str) -> dict[str, Any]:
    """Read-only single-trade drill-down packet."""
    try:
        from backend.services.trade_drilldown_service import build_trade_drilldown

        data = build_trade_drilldown(trade_id)
        if not data.get("found"):
            raise HTTPException(status_code=404, detail=data.get("error") or "trade not found")
        return {
            "success": True,
            "data": data,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Error building trade drilldown for %s: %s", trade_id, e)
        raise HTTPException(status_code=500, detail=str(e)) from e


def _model_governance_status(symbol: str) -> dict[str, Any]:
    try:
        from pathlib import Path

        from backend.services.ai_model_registry import symbol_status
        from backend.services.live_strategy_contracts import per_coin_artifact_file
        from backend.utils.path_helpers import ensure_model_directories

        bus = symbol.upper().replace("/", "")
        bus = bus if bus.endswith("USDT") else f"{bus}USDT"
        active_dir = Path(ensure_model_directories()["active"])
        return symbol_status("day", bus, per_coin_artifact_file(active_dir, "day", bus))
    except Exception as exc:
        return {"error": type(exc).__name__}


def _build_model_panel_sync() -> dict[str, Any]:
    """Blocking model-panel build. Runs sklearn inference over every holdout row
    for all four symbols and reads a multi-gigabyte SQLite file, so it must never
    execute on the event loop."""
    try:
        from backend.database_schema import DATABASE_PATH
        from backend.services.ai_market_diagnostics import build_model_freshness_report
        from backend.services.ai_model_behavior_diagnostics import build_model_behavior_report

        behavior = build_model_behavior_report(DATABASE_PATH)
        freshness = build_model_freshness_report(DATABASE_PATH)
        symbols = behavior.get("symbols") if isinstance(behavior, dict) else {}
        promo_events: dict[str, dict[str, Any]] = {}
        try:
            import sqlite3

            conn = sqlite3.connect(DATABASE_PATH)
            try:
                cur = conn.cursor()
                cur.execute(
                    """
                    SELECT symbol, event_type, reason, created_at
                    FROM ai_model_promotion_events
                    ORDER BY id DESC
                    LIMIT 40
                    """
                )
                for sym, evt, reason, ts in cur.fetchall():
                    key = str(sym or "").upper()
                    if key not in promo_events:
                        promo_events[key] = {"last_event_type": evt, "last_event_reason": reason, "last_event_at": ts}
            finally:
                conn.close()
        except Exception:
            pass

        per_symbol = []
        if isinstance(symbols, dict):
            for sym, meta in symbols.items():
                if not isinstance(meta, dict):
                    continue
                pe = promo_events.get(str(sym).upper(), {})
                active_path = meta.get("active_path")
                trained_at = None
                if active_path:
                    try:
                        from pathlib import Path

                        p = Path(str(active_path))
                        if p.exists():
                            trained_at = datetime.fromtimestamp(p.stat().st_mtime, tz=timezone.utc).isoformat()
                    except Exception:
                        trained_at = None
                per_symbol.append(
                    {
                        "symbol": sym,
                        "active_model_path": active_path,
                        "active_model_trained_at": trained_at,
                        "active_accuracy": meta.get("active_artifact_accuracy_stored"),
                        "candidate_accuracy": meta.get("candidate_artifact_accuracy_stored"),
                        "holdout_sample_count": meta.get("holdout_sample_count"),
                        "holdout_low_confidence": meta.get("holdout_low_confidence"),
                        "candidate_always_buy": meta.get("candidate_always_buy"),
                        "candidate_always_hold": meta.get("candidate_always_hold"),
                        "promotion_rejection_reason": pe.get("last_event_reason") or meta.get("holdout_tie_explanation"),
                        "active_holdout_pac": meta.get("active_holdout_pac"),
                        "candidate_holdout_pac": meta.get("candidate_holdout_pac"),
                        "feature_version": meta.get("feature_version"),
                        "feature_dim": meta.get("feature_dim"),
                        "last_promotion_event": pe.get("last_event_at") if pe.get("last_event_type") in ("promote", "promoted") else None,
                        "last_rejection_event": pe.get("last_event_at") if pe.get("last_event_type") in ("reject", "rejected") else None,
                        # Model diversity / calibration provenance (see ai_blended_classifier.py,
                        # ai_training_pipeline.py, ai_feature_importance_diagnostics.py).
                        "blend_status": meta.get("active_blend_status"),
                        "rf_val_acc": meta.get("active_rf_val_acc"),
                        "gbm_val_acc": meta.get("active_gbm_val_acc"),
                        "blend_w_rf": meta.get("active_blend_w_rf"),
                        "blend_w_gbm": meta.get("active_blend_w_gbm"),
                        "confidence_calibrated": meta.get("active_confidence_calibrated"),
                        "feature_importance_weakest": meta.get("active_feature_importance_weakest"),
                        "governance": _model_governance_status(str(sym)),
                    }
                )
        return {
            "success": True,
            "data": {
                "per_symbol": per_symbol,
                "model_freshness": freshness,
                "model_behavior_summary": behavior.get("summary") if isinstance(behavior, dict) else None,
            },
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
    except Exception as e:
        logger.exception("Error building model panel: %s", e)
        raise


_MODEL_PANEL_TTL_SEC = 300.0
_model_panel_cache: tuple[float, dict[str, Any]] | None = None
_model_panel_lock = asyncio.Lock()


@router.get("/model-panel")
async def get_model_panel() -> dict[str, Any]:
    """Read-only model/learning visibility per top-4 symbol (no auto-promotion).

    The dashboard polls this on every background cycle. The build takes minutes,
    so it is offloaded to a worker thread, served from a TTL cache, and guarded
    by a single-flight lock; concurrent pollers share one build instead of
    stacking copies of it.
    """
    global _model_panel_cache

    def _fresh() -> dict[str, Any] | None:
        cached = _model_panel_cache
        if cached and (time.monotonic() - cached[0]) < _MODEL_PANEL_TTL_SEC:
            return cached[1]
        return None

    hit = _fresh()
    if hit is not None:
        return hit

    async with _model_panel_lock:
        hit = _fresh()
        if hit is not None:
            return hit
        try:
            payload = await asyncio.to_thread(_build_model_panel_sync)
        except Exception as e:
            logger.exception("Error building model panel: %s", e)
            raise HTTPException(status_code=500, detail=str(e)) from e
        _model_panel_cache = (time.monotonic(), payload)
        return payload


@router.get("/ai-signals-panel")
async def get_ai_signals_panel() -> dict[str, Any]:
    """Read-only per-symbol snapshot of the live DAY ranking/trust signals added
    this session — model disagreement, chart pattern, cross-sectional standing,
    setup/execution nudges, meta-labeling trust — sourced from each symbol's most
    recent ai_candidate_snapshots row. These are decision-cycle signals (recomputed
    every DAY signal loop), distinct from /model-panel's per-artifact training
    diagnostics. Advisory/diagnostic only — never gates a trade."""
    try:
        per_symbol: list[dict[str, Any]] = []
        with sqlite3.connect(DATABASE_PATH, timeout=5) as conn:
            conn.row_factory = sqlite3.Row
            for sym in TRADING_SYMBOLS:
                ccxt_sym = sym if "/" in sym else (f"{sym[:-4]}/USDT" if sym.endswith("USDT") else sym)
                v2_row = conn.execute(
                    """
                    SELECT symbol, setup, regime, evaluated_at, economic_json, features_json
                    FROM adaptive_candidate_markouts
                    WHERE engine_id = 'DAY_V2' AND symbol IN (?, ?)
                    ORDER BY id DESC
                    LIMIT 1
                    """,
                    (sym, ccxt_sym),
                ).fetchone()
                if v2_row is not None and v2_row["evaluated_at"]:
                    import json as _json

                    eco = {}
                    with contextlib.suppress(Exception):
                        eco = _json.loads(v2_row["economic_json"] or "{}")
                    exp_net = float(eco.get("entry_expected_policy_net") if eco.get("entry_expected_policy_net") is not None else eco.get("expected_net_edge") or 0.0)
                    continuation_net = eco.get("continuation_terminal_net")
                    as_of_iso = datetime.fromtimestamp(float(v2_row["evaluated_at"]), tz=timezone.utc).isoformat()
                    per_symbol.append(
                        {
                            "symbol": sym,
                            "available": True,
                            "as_of": as_of_iso,
                            "decision": "QUALIFIED" if exp_net > 0 else "NO_NET_EDGE",
                            "confidence": eco.get("confidence_weight"),
                            "day_route_regime": v2_row["regime"] or None,
                            "chart_pattern_label": v2_row["setup"] or None,
                            "chart_pattern_score": round(exp_net * 1e4, 2),
                            "model_disagreement": eco.get("uncertainty"),
                            "cross_sectional_rank_delta": eco.get("executable_objective_edge"),
                            "setup_score": round(exp_net * 1e4, 2),
                            "entry_expected_policy_net": exp_net,
                            "continuation_terminal_net": continuation_net,
                            "entry_policy_version": eco.get("entry_policy_version"),
                            "execution_rank_delta": eco.get("size_effect"),
                            "meta_trust_multiplier": eco.get("size_mult"),
                        }
                    )
                    continue
                row = conn.execute(
                    """
                    SELECT symbol, ts_utc, decision, confidence, day_route_regime,
                           chart_pattern_label, chart_pattern_score, model_disagreement,
                           cross_sectional_rank_delta, setup_score, execution_rank_delta,
                           meta_trust_multiplier
                    FROM ai_candidate_snapshots
                    WHERE strategy_id = 'day' AND symbol IN (?, ?)
                    ORDER BY epoch_ms DESC
                    LIMIT 1
                    """,
                    (sym, ccxt_sym),
                ).fetchone()
                if row is None:
                    per_symbol.append({"symbol": sym, "available": False})
                    continue
                per_symbol.append(
                    {
                        "symbol": sym,
                        "available": True,
                        "as_of": row["ts_utc"],
                        "decision": row["decision"],
                        "confidence": row["confidence"],
                        "day_route_regime": row["day_route_regime"] or None,
                        "chart_pattern_label": row["chart_pattern_label"] or None,
                        "chart_pattern_score": row["chart_pattern_score"],
                        "model_disagreement": row["model_disagreement"],
                        "cross_sectional_rank_delta": row["cross_sectional_rank_delta"],
                        "setup_score": row["setup_score"],
                        "execution_rank_delta": row["execution_rank_delta"],
                        "meta_trust_multiplier": row["meta_trust_multiplier"],
                    }
                )
        return {
            "success": True,
            "data": {"per_symbol": per_symbol},
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
    except Exception as e:
        logger.exception("Error building AI signals panel: %s", e)
        raise HTTPException(status_code=500, detail=str(e)) from e


@router.post("/operator-config")
async def set_operator_config_endpoint(request: Request, payload: dict[str, Any]) -> dict[str, Any]:
    """Dashboard: update limits (ADMIN_TOKEN required)."""
    try:
        from backend.middleware.security import AdminAuthMiddleware
        from backend.services.operator_config_service import set_operator_config

        if not AdminAuthMiddleware.verify_admin_token(request):
            raise HTTPException(
                status_code=401,
                detail="Unauthorized - ADMIN_TOKEN required to update operator config",
                headers={"WWW-Authenticate": "Bearer"},
            )

        data = await set_operator_config(payload)
        return {"success": True, "data": data}
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Error setting operator config: %s", e)
        raise HTTPException(status_code=500, detail=str(e)) from e


@router.get("/operator-status")
async def get_operator_status() -> dict[str, Any]:
    """
    Single-glance operator status for dashboard.

    Returns compact JSON with:
    - mode: PAPER/LIVE
    - kill_switch: RESUME/PAUSE_BUYS/PAUSE_ALL
    - account_status: HEALTHY/OVERALLOCATED/etc
    - cash_balance, positions_value, total_equity
    - open_positions_count, open_risk_pct
    - last_trade with time_since

    Dashboard fix: cash_balance, total_equity, positions_value, open_positions_count,
    account_status, trading_paused come from SQLite (portfolio_engine_ledger +
    portfolio_engine_positions) when available. Integration writes there; API must
    read shared truth, not stale in-memory engine state.
    """
    try:
        engine = get_portfolio_engine()

        # Auto-initialize if needed
        from backend.services.portfolio_engine import is_portfolio_engine_initialized

        if not is_portfolio_engine_initialized():
            await initialize_portfolio_engine()

        status = await engine.get_operator_status()

        # Read canonical values from SQLite (integration writes here; avoids stale API engine state)
        sqlite_data = await _read_operator_status_from_sqlite()
        if sqlite_data:
            status.update(sqlite_data)
            from backend.services.canonical_failsafe_equity import decide_account_failsafe, load_canonical_nle_snapshot
            from backend.services.circuit_breaker_service import read_persisted_entry_control
            from backend.services.operator_account_status import account_operator_labels

            status.update(account_operator_labels(live_client_present=bool(status.get("live_service_connected"))))
            principal = float(sqlite_data.get("principal") or 0)
            persisted = read_persisted_entry_control(DATABASE_PATH)
            status["requested_kill_mode"] = persisted.get("requested_kill_mode")
            status["requested_kill_reason"] = persisted.get("requested_kill_reason")
            status["equity_circuit_breaker_active"] = bool(persisted.get("equity_circuit_breaker_active"))
            status["daily_loss_freeze_active"] = bool(persisted.get("daily_loss_freeze_active"))
            status["entry_control_updated_at"] = persisted.get("updated_at")
            nle_snap = engine._canonical_nle_snapshot or load_canonical_nle_snapshot(DATABASE_PATH)
            fs = decide_account_failsafe(nle_snap, principal)
            if fs.get("tripped"):
                reason = f"ACCOUNT_FAILSAFE equity=${float(fs.get('nle') or 0):.2f} principal=${principal:.2f} — MANUAL POSITION REVIEW REQUIRED"
                status["kill_switch"] = "PAUSE_BUYS"
                status["kill_switch_reason"] = reason
                status["failsafe_active"] = True
                status["day_entry_enabled"] = False
                status["effective_entry_permitted"] = False
                status["effective_entry_state"] = "PAUSE"
                status["active_breaker"] = "account_failsafe"
                status["blocking_reason"] = reason
                status["no_trade_reason"] = reason
            elif not persisted.get("entry_permitted"):
                reason = str(persisted.get("blocking_reason") or "entry_blocked")
                status["kill_switch"] = "PAUSE_BUYS"
                status["kill_switch_reason"] = reason
                status["day_entry_enabled"] = False
                status["effective_entry_permitted"] = False
                status["effective_entry_state"] = "PAUSE"
                status["active_breaker"] = persisted.get("active_breaker")
                status["blocking_reason"] = reason
                status["no_trade_reason"] = reason
            else:
                status["effective_entry_permitted"] = True if status.get("effective_entry_permitted") is None else status.get("effective_entry_permitted")
                status["effective_entry_state"] = status.get("effective_entry_state") or "RESUME"

        try:
            from backend.services.day_position_health import load_health

            day_health = await asyncio.to_thread(load_health)
            if day_health:
                status["day_position_health"] = day_health
        except Exception:
            pass

        # PAPER mode: Use SQLite-only path for consistency (no Redis override)
        # LIVE mode: Could add live balance cross-check here if needed
        if status.get("mode") == "PAPER":
            # Remove binance_total_usdt if it exists (paper mode should not show live balance)
            status.pop("binance_total_usdt", None)
            # SQLite is the single source of truth for PAPER mode
            # Do NOT override cash_balance or total_equity from Redis
        elif status.get("mode") == "LIVE":
            # In LIVE mode, optionally cross-check with Binance if needed
            # For now, use SQLite as canonical source
            pass

        from backend.services.verified_paper_authority import apply_status_authority

        status = await asyncio.to_thread(apply_status_authority, status, DATABASE_PATH)
        return {
            "success": True,
            "data": status,
            "canonical_source": status.get("authoritative_book") or "portfolio_engine_ledger",
        }
    except Exception as e:
        logger.exception(f"Error getting operator status: {e}")
        raise HTTPException(status_code=500, detail=str(e)) from e


@router.get("/daily-performance-snapshot")
async def get_daily_performance_snapshot() -> dict[str, Any]:
    """
    Daily performance snapshot: SELL distribution, exit types, hold-time percentiles, churn rate.
    Tracks whether the churn fix holds over time.
    """
    try:
        from backend.services.daily_performance_snapshot import compute_snapshot

        snapshot = compute_snapshot()
        return {"success": True, "data": snapshot}
    except Exception as e:
        logger.exception("Error getting daily performance snapshot: %s", e)
        raise HTTPException(status_code=500, detail=str(e)) from e


@router.get("/day-health")
async def get_day_position_health() -> dict[str, Any]:
    """
    Trapped-position and idle-capital telemetry (observation only — no auto-sell/rotation).
    """
    try:
        from backend.services.day_position_health import load_health
        from backend.services.verified_paper_authority import apply_day_health_authority

        payload = await asyncio.to_thread(load_health)
        if payload is None:
            return {"success": True, "data": None, "note": "no_telemetry_yet"}
        payload = await asyncio.to_thread(apply_day_health_authority, payload, DATABASE_PATH)
        if payload.get("authoritative_book") == "verified_paper":
            return {"success": True, "data": payload}
        try:
            engine = get_portfolio_engine()
            cap = engine.get_trading_capability_status()
            payload = dict(payload)
            payload["failsafe_active"] = bool(cap.get("failsafe_active"))
            payload["day_entry_enabled"] = bool(cap.get("day_entry_enabled"))
            if cap.get("failsafe_active") or not cap.get("day_entry_enabled"):
                reason = str(cap.get("no_trade_reason") or cap.get("kill_switch_reason") or "")
                if reason:
                    payload["capital_idle_reason"] = reason
        except Exception:
            pass
        return {"success": True, "data": payload}
    except Exception as e:
        logger.exception("Error getting day position health: %s", e)
        raise HTTPException(status_code=500, detail=str(e)) from e


@router.get("/latency")
async def get_latency_metrics() -> dict[str, Any]:
    """
    Get latency and data freshness metrics.

    Returns:
    - market_data_age_seconds per symbol
    - decision_to_execution_ms (rolling avg/p95)
    - health flags: STALE_DATA, HIGH_LATENCY, OK
    """
    try:
        engine = get_portfolio_engine()
        latency = await engine.get_latency_metrics()

        return {
            "success": True,
            "data": latency,
        }
    except Exception as e:
        logger.exception(f"Error getting latency metrics: {e}")
        raise HTTPException(status_code=500, detail=str(e)) from e


@router.get("/invariants-detail")
async def get_invariants_detail() -> dict[str, Any]:
    """
    Get detailed invariants status with exact numeric values.
    Dashboard fix: Override position_limit and no_stacking with SQLite data.
    """
    try:
        engine = get_portfolio_engine()
        invariants = engine.get_invariants_status()
        lots = await asyncio.to_thread(_read_position_lots_from_sqlite_sync)
        if lots is not None:
            overridden = strategy_slot_invariants((lot.symbol, lot) for lot in lots)
            invariants.update(overridden)
            failed = [key for key in invariants.get("snapshot_failed_keys", []) if key not in overridden]
            failed += [key for key, check in overridden.items() if not check["ok"]]
            invariants["snapshot_failed_keys"] = failed
            invariants["snapshot_failed_count"] = len(failed)
            invariants["all_ok"] = not failed

        return {
            "success": True,
            "data": invariants,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
    except Exception as e:
        logger.exception(f"Error getting invariants detail: {e}")
        raise HTTPException(status_code=500, detail=str(e)) from e


@router.get("/snapshot")
async def get_snapshot() -> dict[str, Any]:
    """
    Get full snapshot for reporting (ledger + scoreboard + last trades).
    """
    try:
        engine = get_portfolio_engine()
        snapshot = await engine.get_snapshot()

        return {
            "success": True,
            "data": snapshot,
        }
    except Exception as e:
        logger.exception(f"Error getting snapshot: {e}")
        raise HTTPException(status_code=500, detail=str(e)) from e


@router.get("/calibration")
async def get_calibration_metrics() -> dict[str, Any]:
    """
     Get profitability calibration metrics for 50-100 trade observation window.
    Read-only. Used by calibration_report.py script.
    """
    try:
        import os

        from backend.services.profitability_diagnostics import get_profitability_diagnostics

        diag = get_profitability_diagnostics()
        trades = list(diag._closed_trades)
        n = len(trades)
        if n < 10:
            return {
                "success": True,
                "data": {
                    "trade_count": n,
                    "recommendation": "HOLD",
                    "reason": "Insufficient trades. Collect 50+ then re-run calibration_report.py.",
                },
            }

        wins = [t for t in trades if t.net_pnl_pct > 0]
        losses = [t for t in trades if t.net_pnl_pct < 0]
        wr = len(wins) / n * 100 if n else 0
        avg_win = sum(t.net_pnl_pct for t in wins) / len(wins) if wins else 0.0
        avg_loss_mag = abs(sum(t.net_pnl_pct for t in losses) / len(losses)) if losses else 0.0
        exp = (len(wins) / n * avg_win) - (len(losses) / n * avg_loss_mag) if n else 0.0
        sum_w = sum(t.net_pnl_pct for t in wins)
        sum_l = abs(sum(t.net_pnl_pct for t in losses))
        pf = sum_w / sum_l if sum_l > 0 else (99.99 if sum_w > 0 else 1.0)
        miss = diag.get_missed_counts()
        total_opps = n + sum(miss.values())
        spread_pct = (miss.get("spread", 0) / total_opps * 100) if total_opps > 0 else 0
        low_vol_pct = (miss.get("low_vol", 0) / total_opps * 100) if total_opps > 0 else 0
        fees_avg = sum(t.fees_paid_pct for t in trades) / n
        slip_avg = sum(t.slippage_pct for t in trades) / n
        gross_profit = sum(t.gross_pnl_pct for t in trades if t.gross_pnl_pct > 0)
        cost_as_gross = (sum(t.fees_paid_pct + t.slippage_pct for t in trades) / gross_profit * 100) if gross_profit > 0 else 0
        dd = ((diag._equity_peak - diag._last_equity) / diag._equity_peak * 100) if diag._equity_peak > 0 else 0

        by_sym: dict[str, list] = {}
        for t in trades:
            by_sym.setdefault(t.symbol, []).append(t)
        sym_stats = []
        for s, ts in by_sym.items():
            sym_short = s.split("/")[0]
            ts_last = ts[-100:]
            sym_n = len(ts_last)
            sym_wins = [t for t in ts_last if t.net_pnl_pct > 0]
            sym_losses = [t for t in ts_last if t.net_pnl_pct < 0]
            sym_avg_loss = abs(sum(t.net_pnl_pct for t in sym_losses) / len(sym_losses)) if sym_losses else 0
            sym_exp = (
                ((len(sym_wins) / sym_n * sum(t.net_pnl_pct for t in sym_wins) / len(sym_wins) if sym_wins else 0) - (len(sym_losses) / sym_n * sym_avg_loss if sym_losses else 0)) if sym_n else 0
            )
            sym_stats.append((sym_short, sym_exp, sym_avg_loss))
        sym_stats.sort(key=lambda x: x[1], reverse=True)

        return {
            "success": True,
            "data": {
                "expectancy": round(exp, 3),
                "profit_factor": round(min(pf, 99.99), 2),
                "win_rate": round(wr, 1),
                "instant_stop_rate": round((diag._instant_stop_count / n * 100), 1),
                "spread_skips_pct": round(spread_pct, 1),
                "low_vol_skips_pct": round(low_vol_pct, 1),
                "cooldown_skips": miss.get("cooldown", 0),
                "confidence_override": "ON" if os.getenv("MIN_CONFIDENCE_OVERRIDE") else "OFF",
                "drawdown": round(dd, 1),
                "max_drawdown": round(diag._max_drawdown_pct, 1),
                "top_symbols": [s[0] for s in sym_stats[:3]],
                "worst_symbols": [s[0] for s in sym_stats[-3:]],
                "avg_cost_per_trade_pct": round(fees_avg + slip_avg, 3),
                "cost_as_pct_gross": round(cost_as_gross, 1),
                "trade_count": n,
            },
        }
    except Exception as e:
        logger.exception(f"Error getting calibration: {e}")
        raise HTTPException(status_code=500, detail=str(e)) from e


@router.get("/profit-system-diagnostics")
async def get_profit_system_diagnostics_endpoint() -> dict[str, Any]:
    """Unified diagnostics for ranking, exits, memory, sleeves and model state."""
    try:
        from backend.services.profit_system_diagnostics import get_profit_system_diagnostics

        return {"success": True, "data": get_profit_system_diagnostics()}
    except Exception as e:
        logger.exception(f"Error building profit-system diagnostics: {e}")
        raise HTTPException(status_code=500, detail=str(e)) from e


@router.get("/learning-status")
async def get_learning_status(limit: int = 20) -> dict[str, Any]:
    """Single read surface for the trade-learning sink.

    Exposes the unified ``trade_learning_outcomes`` table plus aggregate
    good/bad counts so the dashboard, the engine, and any future trainer
    all read the same numbers.

    No data is invented: if the table is empty the response reports zero
    rows and ``ai_has_enough_data=false`` so the dashboard can show "AI is
    still gathering data" without falling back to fake values.
    """
    try:
        import json as _json

        from backend.services.trade_learning_writer import (
            TABLE_NAME as LEARNING_TABLE,
        )
        from backend.services.trade_learning_writer import (
            read_recent_learning_rows,
        )
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"learning writer unavailable: {e}") from e

    safe_limit = max(1, min(int(limit or 20), 200))
    try:
        rows = read_recent_learning_rows(limit=safe_limit)
    except Exception as e:
        logger.exception("read_recent_learning_rows failed: %s", e)
        rows = []

    good_count = 0
    bad_count = 0
    last_good: dict[str, Any] | None = None
    last_bad: dict[str, Any] | None = None
    sanitized: list[dict[str, Any]] = []
    for row in rows:
        extra_raw = row.get("extra_json") or "{}"
        try:
            extra = _json.loads(extra_raw) if isinstance(extra_raw, str) else dict(extra_raw)
        except Exception:
            extra = {}
        is_good = bool(extra.get("good_trade"))
        is_bad = bool(extra.get("bad_trade"))
        if is_good:
            good_count += 1
            last_good = last_good or {"symbol": row.get("symbol"), "exit_timestamp": row.get("exit_timestamp"), "net_profit_usd": row.get("net_profit_usd")}
        if is_bad:
            bad_count += 1
            last_bad = last_bad or {"symbol": row.get("symbol"), "exit_timestamp": row.get("exit_timestamp"), "close_reason": row.get("close_reason")}
        sanitized.append(
            {
                "id": row.get("id"),
                "symbol": row.get("symbol"),
                "mode": row.get("mode"),
                "close_reason": row.get("close_reason"),
                "entry_timestamp": row.get("entry_timestamp"),
                "exit_timestamp": row.get("exit_timestamp"),
                "exit_price": row.get("exit_price"),
                "net_profit_usd": row.get("net_profit_usd"),
                "net_profit_pct": row.get("net_profit_pct"),
                "manual_sell_flag": bool(row.get("manual_sell_flag")),
                "dust_remaining_qty": row.get("dust_remaining_qty"),
                "realized_profit_unknown": bool(row.get("realized_profit_unknown")),
                "good_trade": is_good,
                "bad_trade": is_bad,
                "lesson": extra.get("lesson"),
                "source": extra.get("source"),
            }
        )

    total_rows = 0
    last_written: str | None = None
    storage_connected = False
    try:
        with sqlite3.connect(DATABASE_PATH, timeout=2) as conn:
            cur = conn.execute(f"SELECT COUNT(*) FROM {LEARNING_TABLE}")
            total_rows = int(cur.fetchone()[0] or 0)
            cur = conn.execute(f"SELECT written_at_utc FROM {LEARNING_TABLE} ORDER BY id DESC LIMIT 1")
            row = cur.fetchone()
            last_written = row[0] if row else None
            storage_connected = True
    except Exception as e:
        logger.warning("learning_status: storage probe failed: %s", e)

    return {
        "success": True,
        "data": {
            "storage_connected": storage_connected,
            "table": LEARNING_TABLE,
            "total_rows": total_rows,
            "last_written_at_utc": last_written,
            "good_trade_count_recent": good_count,
            "bad_trade_count_recent": bad_count,
            "last_good_recent": last_good,
            "last_bad_recent": last_bad,
            "ai_has_enough_data": total_rows >= 5,
            "rows": sanitized,
        },
    }
