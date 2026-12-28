"""Read-only live SCALP_V2 views for the /api/scalp dashboard endpoints.

Live SCALP_V2 runs inside the portfolio engine integration and books into
paper_trades / portfolio_engine_positions under engine_id='SCALP_V2'. The
retired paper runner's scalp_paper_* tables and Redis snapshot are no longer
written, so nothing here reads them.
"""

from __future__ import annotations

import sqlite3
import time
from collections import Counter
from contextlib import closing
from datetime import datetime, timezone
from types import SimpleNamespace
from typing import Any

from backend.services.binance_scalp.scalp_attribution_report import _fee_burden_bucket, _hold_bucket, _rollup
from backend.services.scalp_v2.loss_breaker import _CLOSED_SELLS

ENGINE_ID = "SCALP_V2"


def _connect_ro(db_path: str) -> sqlite3.Connection:
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=5)
    conn.row_factory = sqlite3.Row
    return conn


def _epoch(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        pass
    try:
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.timestamp()


def _realized(conn: sqlite3.Connection, extra_sql: str = "", params: tuple = ()) -> dict[str, Any]:
    row = conn.execute(
        f"SELECT COUNT(*), COALESCE(SUM(pnl), 0), SUM(CASE WHEN pnl > 0 THEN 1 ELSE 0 END), SUM(CASE WHEN pnl < 0 THEN 1 ELSE 0 END) {_CLOSED_SELLS} {extra_sql}",
        params,
    ).fetchone()
    return {"sells": int(row[0] or 0), "realized_pnl_usd": round(float(row[1] or 0.0), 6), "wins": int(row[2] or 0), "losses": int(row[3] or 0)}


def _setup_by_opportunity(conn: sqlite3.Connection) -> dict[str, str]:
    try:
        return {str(r[0]): str(r[1] or "") for r in conn.execute("SELECT opportunity_id, setup_family FROM scalp_v2_opportunities")}
    except sqlite3.OperationalError:
        return {}


def open_lots(conn: sqlite3.Connection) -> list[dict[str, Any]]:
    """Slot-consuming SCALP_V2 lots (dust and protected inventory excluded)."""
    from backend.services.protected_external_inventory import consumes_strategy_slot

    rows = conn.execute(
        "SELECT symbol, engine_id, status, quantity, entry_price, entry_time, scalp_opportunity_id FROM portfolio_engine_positions WHERE engine_id = ? AND quantity > 0",
        (ENGINE_ID,),
    ).fetchall()
    return [dict(r) for r in rows if consumes_strategy_slot(SimpleNamespace(**dict(r)))]


def latest_cycle(conn: sqlite3.Connection) -> dict[str, Any]:
    try:
        cycle_ts = conn.execute("SELECT MAX(cycle_ts) FROM scalp_v2_decisions").fetchone()[0]
    except sqlite3.OperationalError:
        cycle_ts = None
    if cycle_ts is None:
        return {"cycle_ts": None, "decisions": []}
    rows = conn.execute("SELECT symbol, result, reason FROM scalp_v2_decisions WHERE cycle_ts = ? ORDER BY id", (cycle_ts,)).fetchall()
    return {"cycle_ts": float(cycle_ts), "decisions": [dict(r) for r in rows]}


def _cycle_verdict(decisions: list[dict[str, Any]]) -> tuple[str | None, str | None]:
    results = [str(d.get("result") or "") for d in decisions]
    if "FILLED" in results:
        overall = "FILLED"
    elif "FAILED" in results:
        overall = "FAILED"
    else:
        overall = "NO_ENTRY" if results else None
    reasons = Counter(str(d.get("reason") or "") for d in decisions if str(d.get("result") or "").startswith("REJECTED:"))
    return overall, (reasons.most_common(1)[0][0] if reasons else None)


def _paper_account_breaker_active(path) -> bool:
    """Read-only copy of the verified-paper account pause. Does not move the high-water mark."""
    try:
        from backend.config.trading_economics import TAKER_FEE
        from backend.services.circuit_breaker_service import EQUITY_CIRCUIT_BREAKER_FRACTION, account_failsafe_tripped
        from backend.services.verified_paper_execution import _connect, _iso

        with _connect(path, read_only=True) as db:
            account = db.execute("SELECT * FROM paper_account WHERE id=1").fetchone()
            if account is None:
                return True
            value = db.execute("SELECT COALESCE(SUM(mark*quantity*(1-?)),0) FROM paper_positions", (TAKER_FEE,)).fetchone()[0]
            equity = float(account["cash"]) + float(value)
            high = max(equity, float(account["high"] or 0.0))
            daily = db.execute("SELECT COALESCE(SUM(pnl),0) FROM paper_trades WHERE timestamp>=?", (_iso(time.time())[:10],)).fetchone()[0]
        return bool(daily <= -0.025 * equity or equity <= high * EQUITY_CIRCUIT_BREAKER_FRACTION or account_failsafe_tripped(equity, account["principal"]))
    except Exception:
        return True


def live_status(db_path: str, redis_client: Any) -> dict[str, Any]:
    from backend.services.binance_scalp.config import get_scalp_config
    from backend.services.binance_scalp.structural_mode import live_entry_enabled
    from backend.services.task_health_monitor import CRITICAL_TASK_THRESHOLDS_SEC, SCALP_V2_LIVE_LOOP_TASK, heartbeat_age, read_heartbeat_sync
    from backend.services.two_engine_claim import SCALP_MAX_OPEN_POSITIONS

    beat_hash = read_heartbeat_sync(SCALP_V2_LIVE_LOOP_TASK, redis_client) or {}
    age = heartbeat_age(beat_hash)
    threshold = CRITICAL_TASK_THRESHOLDS_SEC[SCALP_V2_LIVE_LOOP_TASK]
    active = age is not None and age <= threshold
    halt_reason = str(beat_hash.get("halt_reason") or "")
    try:
        mode = get_scalp_config().resolved_structural_mode()
    except Exception as exc:
        mode = f"REFUSED:{type(exc).__name__}"
    live_armed = live_entry_enabled(mode)

    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    by_sym_pnl: dict[str, dict[str, Any]] = {}
    total_fees_usd = 0.0
    from backend.services.verified_paper_execution import enabled as _vp_enabled
    from backend.services.verified_paper_execution import ledger_path as _vp_ledger_path

    last_candidate = None
    vp_active = bool(not live_armed and _vp_enabled())
    vp_path = _vp_ledger_path(db_path) if vp_active else None
    if vp_active and vp_path is not None and vp_path.is_file():
        with closing(_connect_ro(str(vp_path))) as vp_conn:
            from backend.services.verified_paper_reporting import completed_scan

            vp_conn.execute("BEGIN")
            scan = completed_scan(vp_conn)
            r_td = vp_conn.execute(
                "SELECT COUNT(*), COALESCE(SUM(pnl), 0), SUM(CASE WHEN pnl > 0 THEN 1 ELSE 0 END), SUM(CASE WHEN pnl < 0 THEN 1 ELSE 0 END) "
                "FROM paper_trades WHERE engine_id = 'SCALP_V2' AND side = 'SELL' AND substr(timestamp, 1, 10) = ?",
                (today,),
            ).fetchone()
            pnl_today = {"sells": int(r_td[0] or 0), "realized_pnl_usd": round(float(r_td[1] or 0.0), 6), "wins": int(r_td[2] or 0), "losses": int(r_td[3] or 0)}
            r_all = vp_conn.execute(
                "SELECT COUNT(*), COALESCE(SUM(pnl), 0), SUM(CASE WHEN pnl > 0 THEN 1 ELSE 0 END), SUM(CASE WHEN pnl < 0 THEN 1 ELSE 0 END) "
                "FROM paper_trades WHERE engine_id = 'SCALP_V2' AND side = 'SELL'",
            ).fetchone()
            pnl_all = {"sells": int(r_all[0] or 0), "realized_pnl_usd": round(float(r_all[1] or 0.0), 6), "wins": int(r_all[2] or 0), "losses": int(r_all[3] or 0)}
            lots = [
                dict(r)
                for r in vp_conn.execute(
                    "SELECT symbol, engine_id, quantity, entry_price, opened AS entry_time, opportunity AS scalp_opportunity_id "
                    "FROM paper_positions WHERE engine_id = 'SCALP_V2' AND COALESCE(dust, 0) = 0 AND quantity > 0"
                )
            ]
            total_fees_usd = float(vp_conn.execute("SELECT COALESCE(SUM(fee), 0) FROM paper_trades WHERE engine_id = 'SCALP_V2'").fetchone()[0] or 0.0)
            for r_s in vp_conn.execute("SELECT symbol, COUNT(*), COALESCE(SUM(pnl), 0) FROM paper_trades WHERE engine_id = 'SCALP_V2' AND side = 'SELL' GROUP BY symbol"):
                by_sym_pnl[str(r_s[0] or "")] = {"sells": int(r_s[1] or 0), "net": round(float(r_s[2] or 0.0), 4)}
            max_dec = vp_conn.execute("SELECT MAX(decision_at) FROM paper_decisions WHERE engine_id = 'SCALP_V2'").fetchone()[0]
            if max_dec is not None:
                vp_decs = [
                    {
                        "symbol": str(r[0]),
                        "result": "FILLED" if str(r[1]) == "PAPER_FILLED" else f"REJECTED:{r[1]}",
                        "reason": None if str(r[1]) == "PAPER_FILLED" else str(r[1]),
                    }
                    for r in vp_conn.execute("SELECT symbol, result FROM paper_decisions WHERE engine_id = 'SCALP_V2' AND decision_at = ?", (max_dec,))
                ]
                cycle = {"cycle_ts": float(max_dec), "decisions": vp_decs}
            else:
                cycle = {"cycle_ts": None, "decisions": []}
            last_candidate = cycle if max_dec is not None else None
            if scan and (max_dec is None or max_dec < scan):
                cycle = {"cycle_ts": scan, "decisions": []}
        mode = "VERIFIED_PAPER"
    else:
        with closing(_connect_ro(db_path)) as conn:
            pnl_today = _realized(conn, "AND date(timestamp) = ?", (today,))
            pnl_all = _realized(conn)
            lots = open_lots(conn)
            cycle = latest_cycle(conn)
            try:
                for r_s in conn.execute(f"SELECT REPLACE(symbol, '/', '') AS sym, COUNT(*), COALESCE(SUM(pnl), 0), COALESCE(SUM(fees_paid), 0) {_CLOSED_SELLS} GROUP BY sym"):
                    by_sym_pnl[str(r_s[0] or "")] = {"sells": int(r_s[1] or 0), "net": round(float(r_s[2] or 0.0), 4)}
                    total_fees_usd += float(r_s[3] or 0.0)
            except sqlite3.OperationalError:
                pass

    now_ts = time.time()
    symbols_diag: dict[str, dict[str, Any]] = {}
    tape_diag: dict[str, dict[str, Any]] = {}
    for sym in ("BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT"):
        base = sym.replace("USDT", "")
        spread_pct = None
        book_age = None
        book_src = "ws_orderbook"
        tape_age = None
        if redis_client is not None and hasattr(redis_client, "hgetall"):
            try:
                ob = redis_client.hgetall(f"orderbook:{base}") or redis_client.hgetall(f"orderbook:{sym}") or {}
                dec = {(k.decode() if isinstance(k, bytes) else str(k)): (v.decode() if isinstance(v, bytes) else str(v)) for k, v in ob.items()} if isinstance(ob, dict) else {}
                bid = float(dec.get("bid") or dec.get("best_bid") or 0.0)
                ask = float(dec.get("ask") or dec.get("best_ask") or 0.0)
                if bid > 0 and ask >= bid:
                    spread_pct = (ask - bid) / ((ask + bid) / 2.0)
                ts_ob = float(dec.get("timestamp") or dec.get("ts") or 0.0)
                if ts_ob > 1e12:
                    ts_ob /= 1000.0
                if ts_ob > 0:
                    book_age = round(max(0.0, now_ts - ts_ob), 2)
            except Exception:
                pass
            if hasattr(redis_client, "xrevrange"):
                try:
                    entries = redis_client.xrevrange(f"scalp:tape:{sym}", count=1)
                    if entries:
                        entry_id = entries[0][0]
                        eid_str = entry_id.decode() if isinstance(entry_id, bytes) else str(entry_id)
                        ms = int(eid_str.split("-")[0])
                        tape_age = round(max(0.0, now_ts - ms / 1000.0), 2)
                except Exception:
                    pass
        tape_info = {"age_sec": tape_age if tape_age is not None else book_age, "fresh": (tape_age if tape_age is not None else (book_age or 999.0)) <= 60.0}
        tape_diag[sym] = tape_info
        symbols_diag[sym] = {
            "symbol": sym,
            "book_source": book_src,
            "orderbook_age_sec": book_age,
            "spread_pct": spread_pct,
            "tape": tape_info,
        }

    entry_capable = bool(live_armed or vp_active)
    if vp_active and vp_path is not None and not _paper_account_breaker_active(vp_path):
        cycle = {
            **cycle,
            "decisions": [d for d in cycle["decisions"] if str(d.get("reason") or "") != "PAPER_ACCOUNT_BREAKER"],
        }
    verdict_decisions = cycle["decisions"]
    if not active:
        op_mode, blocked = "runner_dead", ("SCALP_V2_LOOP_HEARTBEAT_STALE" if age is not None else "SCALP_V2_LOOP_NEVER_BEAT")
    elif not entry_capable:
        op_mode, blocked = "entry_disarmed", f"STRUCTURAL_MODE_{mode}"
    elif halt_reason:
        op_mode, blocked = "breaker_halt", halt_reason
    elif len(lots) >= SCALP_MAX_OPEN_POSITIONS:
        op_mode, blocked = "max_open_positions_reached", "SCALP_MAX_OPEN_POSITIONS"
    else:
        op_mode, blocked = "entry_scan_active", None
    overall, top_blocker = _cycle_verdict(verdict_decisions)
    if vp_active and cycle["cycle_ts"] and not verdict_decisions:
        overall = "BLOCKED" if blocked else "NO_ENTRY"
        top_blocker = blocked
    out: dict[str, Any] = {
        "runner_active": active,
        "engine": "scalp",
        "engine_id": ENGINE_ID,
        "source": "scalp_v2_verified_paper" if vp_active else "scalp_v2_live",
        "loop_heartbeat_age_sec": round(age, 1) if age is not None else None,
        "loop_heartbeat_threshold_sec": threshold,
        "structural_mode": mode,
        "scalp_live": live_armed,
        "scalp_paper_enabled": vp_active,
        "structural_shadow": False,
        "paper_shadow": False,
        "adaptive_authority": "ACTIVE_PAPER" if vp_active else ("LIVE" if live_armed else "DISABLED"),
        "entry_armed": bool(active and entry_capable and not halt_reason),
        "open_scalp_positions": len(lots),
        "max_open_positions": SCALP_MAX_OPEN_POSITIONS,
        "pnl_summary": {"engine": "scalp", "today": pnl_today, "all_time": pnl_all, "open_positions": len(lots)},
        "operational_summary": {"operational_mode": op_mode, "entry_blocked_reason": blocked},
        "overall_decision": overall,
        "top_blocker": top_blocker,
        "last_candidate_cycle": last_candidate,
        "latest_cycle": {
            "cycle_ts": cycle["cycle_ts"],
            "age_sec": round(time.time() - cycle["cycle_ts"], 1) if cycle["cycle_ts"] is not None else None,
            "decisions": cycle["decisions"],
        },
        "structural_breaker": {
            "status": "OPEN" if halt_reason else "CLOSED",
            "reason": halt_reason or None,
            "recovery_until": str(beat_hash.get("halt_until") or "") or None,
        },
        "fill_model": "SIMULATED_PROTECTED_IOC" if vp_active else "LIVE_EXECUTABLE_BOOK",
        "fee_model_verified": True,
        "symbols": symbols_diag,
        "tape": tape_diag,
        "structural_stats": {
            "fees_usd": round(total_fees_usd, 4),
            "by_symbol": by_sym_pnl,
        },
    }
    if not active:
        out["note"] = "SCALP_V2 entry loop heartbeat is stale or missing (runs inside start_portfolio_engine_integration.py)."
    return out


def _verified_paper_scalp_db(db_path: str) -> str | None:
    from pathlib import Path

    from backend.services.verified_paper_execution import enabled as vp_enabled
    from backend.services.verified_paper_execution import ledger_path

    if not vp_enabled():
        return None
    vp = ledger_path(db_path)
    return str(vp) if vp.is_file() and vp.stat().st_size > 0 else None


def live_positions(db_path: str) -> dict[str, Any]:
    from backend.config.trading_economics import TAKER_FEE, canonical_roundtrip_cost_pct
    from backend.services.exact_policy_capture import executable_book

    now = time.time()
    cost = canonical_roundtrip_cost_pct()
    with closing(_connect_ro(db_path)) as conn:
        lots = open_lots(conn)
        setups = _setup_by_opportunity(conn)
    if not lots:
        vp_db = _verified_paper_scalp_db(db_path)
        if vp_db:
            with closing(_connect_ro(vp_db)) as vconn:
                vrows = vconn.execute(
                    "SELECT symbol, setup, opportunity, opened, quantity, entry_price, remaining_entry_fee, mark FROM paper_positions WHERE engine_id = ? AND COALESCE(dust, 0) = 0",
                    (ENGINE_ID,),
                ).fetchall()
            vp_positions = []
            vp_unreal = 0.0
            for r in vrows:
                qty = float(r["quantity"] or 0.0)
                epx = float(r["entry_price"] or 0.0)
                mk = float(r["mark"] or epx)
                efee = float(r["remaining_entry_fee"] or 0.0)
                basis = qty * epx + efee
                net_usd = qty * (mk * (1.0 - float(TAKER_FEE)) - epx) - efee
                net_pct = (net_usd / basis) if basis > 0 else 0.0
                vp_unreal += net_usd
                opened_ep = float(r["opened"] or 0.0)
                vp_positions.append(
                    {
                        "symbol": r["symbol"],
                        "setup": r["setup"],
                        "quantity": qty,
                        "entry_price": epx,
                        "entry_time_epoch": opened_ep,
                        "hold_seconds": round(max(0.0, now - opened_ep), 1) if opened_ep else None,
                        "status": "OPEN",
                        "lifecycle_state": "ACTIVE_PAPER",
                        "lifecycle_reason": "SCALP_V2_MANAGED_CONTINUATION",
                        "next_exit_trigger": "CONTINUATION_NEGATIVE_OR_HORIZON",
                        "executable_net_pct": round(net_pct, 6),
                        "executable_net_pnl_usd": round(net_usd, 4),
                        "opportunity_id": r["opportunity"],
                    }
                )
            return {
                "engine": "scalp",
                "engine_id": ENGINE_ID,
                "mode": "paper",
                "open_count": len(vp_positions),
                "positions": vp_positions,
                "ledger": {"unrealized_pnl": round(vp_unreal, 4)},
            }
    positions = []
    total_unreal_usd = 0.0
    for lot in lots:
        entry_epoch = _epoch(lot.get("entry_time"))
        qty = float(lot["quantity"] or 0.0)
        entry_px = float(lot["entry_price"] or 0.0)
        bid, _ask = executable_book(str(lot["symbol"] or ""))
        mark_px = float(bid) if (bid and bid > 0) else entry_px
        net_pct = ((mark_px - entry_px) / entry_px - cost) if entry_px > 0 else 0.0
        net_usd = net_pct * qty * entry_px
        total_unreal_usd += net_usd
        positions.append(
            {
                "symbol": lot["symbol"],
                "setup": setups.get(str(lot.get("scalp_opportunity_id") or "")) or None,
                "quantity": qty,
                "entry_price": entry_px,
                "entry_time_epoch": entry_epoch,
                "hold_seconds": round(max(0.0, now - entry_epoch), 1) if entry_epoch else None,
                "status": lot["status"],
                "lifecycle_state": lot["status"] or "ACTIVE",
                "lifecycle_reason": "SCALP_V2_VALUE_MODEL",
                "next_exit_trigger": "CONTINUATION_NEGATIVE",
                "executable_net_pct": round(net_pct, 6),
                "executable_net_pnl_usd": round(net_usd, 4),
                "opportunity_id": lot.get("scalp_opportunity_id"),
            }
        )
    return {
        "engine": "scalp",
        "engine_id": ENGINE_ID,
        "open_count": len(positions),
        "positions": positions,
        "ledger": {"unrealized_pnl": round(total_unreal_usd, 4)},
    }


def live_trades(db_path: str, *, limit: int, days: int | None = None) -> dict[str, Any]:
    sql = (
        "SELECT trade_id, symbol, side, quantity, price, fees_paid, pnl, pnl_pct, exit_reason, created_at, timestamp, counts_toward_realized "
        "FROM paper_trades WHERE engine_id = ? AND COALESCE(is_synthetic, 0) = 0"
    )
    params: list[Any] = [ENGINE_ID]
    if days is not None:
        sql += " AND julianday(timestamp) >= julianday('now', ?)"
        params.append(f"-{int(days)} days")
    sql += " ORDER BY id DESC LIMIT ?"
    params.append(int(limit))
    vp_db = _verified_paper_scalp_db(db_path)
    rows = []
    if not vp_db:
        with closing(_connect_ro(db_path)) as conn:
            rows = conn.execute(sql, params).fetchall()
    if not rows:
        if vp_db:
            vp_sql = "SELECT id, symbol, setup, side, quantity, price, fee, pnl, exit_reason, timestamp, counts_toward_realized FROM paper_trades WHERE engine_id = ? AND COALESCE(is_synthetic, 0) = 0"
            vp_params: list[Any] = [ENGINE_ID]
            if days is not None:
                vp_sql += " AND julianday(timestamp) >= julianday('now', ?)"
                vp_params.append(f"-{int(days)} days")
            vp_sql += " ORDER BY id DESC LIMIT ?"
            vp_params.append(int(limit))
            with closing(_connect_ro(vp_db)) as vconn:
                vrows = vconn.execute(vp_sql, vp_params).fetchall()
            vp_trades = []
            for r in vrows:
                notional = float(r["quantity"] or 0.0) * float(r["price"] or 0.0)
                pnl_u = r["pnl"]
                vp_trades.append(
                    {
                        "trade_id": f"vpaper-{r['id']}",
                        "symbol": r["symbol"],
                        "setup": r["setup"],
                        "side": r["side"],
                        "quantity": r["quantity"],
                        "price": r["price"],
                        "notional": round(notional, 6),
                        "fee_usd": r["fee"],
                        "pnl_usd": pnl_u,
                        "pnl_pct": round(float(pnl_u) / notional, 6) if (pnl_u is not None and notional > 0) else None,
                        "exit_reason": r["exit_reason"],
                        "created_at": r["timestamp"],
                        "timestamp": r["timestamp"],
                        "counts_toward_realized": r["counts_toward_realized"],
                    }
                )
            return {"engine": "scalp", "engine_id": ENGINE_ID, "mode": "paper", "count": len(vp_trades), "trades": vp_trades}
    trades = [
        {
            "trade_id": r["trade_id"],
            "symbol": r["symbol"],
            "side": r["side"],
            "quantity": r["quantity"],
            "price": r["price"],
            "notional": round(float(r["quantity"] or 0.0) * float(r["price"] or 0.0), 6),
            "fee_usd": r["fees_paid"],
            "pnl_usd": r["pnl"],
            "pnl_pct": r["pnl_pct"],
            "exit_reason": r["exit_reason"],
            "created_at": r["created_at"],
            "timestamp": r["timestamp"],
            "counts_toward_realized": r["counts_toward_realized"],
        }
        for r in rows
    ]
    return {"engine": "scalp", "engine_id": ENGINE_ID, "count": len(trades), "trades": trades}


def live_scoreboard(db_path: str, *, days: int) -> dict[str, Any]:
    vp_db = _verified_paper_scalp_db(db_path)
    rows = []
    if not vp_db:
        with closing(_connect_ro(db_path)) as conn:
            rows = conn.execute(
                "SELECT date(timestamp) AS day, COUNT(*) AS trades, SUM(CASE WHEN pnl > 0 THEN 1 ELSE 0 END) AS wins, "
                f"SUM(CASE WHEN pnl < 0 THEN 1 ELSE 0 END) AS losses, ROUND(SUM(pnl), 6) AS net_pnl {_CLOSED_SELLS} "
                "GROUP BY date(timestamp) ORDER BY day DESC LIMIT ?",
                (int(days),),
            ).fetchall()
    if not rows:
        if vp_db:
            with closing(_connect_ro(vp_db)) as vconn:
                rows = vconn.execute(
                    "SELECT date(timestamp) AS day, COUNT(*) AS trades, SUM(CASE WHEN pnl > 0 THEN 1 ELSE 0 END) AS wins, "
                    "SUM(CASE WHEN pnl < 0 THEN 1 ELSE 0 END) AS losses, ROUND(SUM(pnl), 6) AS net_pnl "
                    "FROM paper_trades WHERE engine_id = ? AND UPPER(side) = 'SELL' AND COALESCE(counts_toward_realized, 1) = 1 AND COALESCE(is_synthetic, 0) = 0 "
                    "GROUP BY date(timestamp) ORDER BY day DESC LIMIT ?",
                    (ENGINE_ID, int(days)),
                ).fetchall()
    return {"engine": "scalp", "engine_id": ENGINE_ID, "days": days, "rows": [dict(r) for r in rows]}


def live_closed_sell_count(db_path: str) -> int:
    vp_db = _verified_paper_scalp_db(db_path)
    cnt = 0
    if not vp_db:
        with closing(_connect_ro(db_path)) as conn:
            cnt = int(conn.execute(f"SELECT COUNT(*) {_CLOSED_SELLS}").fetchone()[0])
    if cnt == 0:
        if vp_db:
            with closing(_connect_ro(vp_db)) as vconn:
                cnt = int(
                    vconn.execute(
                        "SELECT COUNT(*) FROM paper_trades WHERE engine_id = ? AND UPPER(side) = 'SELL' AND COALESCE(counts_toward_realized, 1) = 1 AND COALESCE(is_synthetic, 0) = 0",
                        (ENGINE_ID,),
                    ).fetchone()[0]
                )
    return cnt


def live_attribution(db_path: str, *, days: int | None = None) -> dict[str, Any]:
    window_sql, params = ("AND julianday(timestamp) >= julianday('now', ?)", (f"-{int(days)} days",)) if days is not None else ("", ())
    vp_db = _verified_paper_scalp_db(db_path)
    sells = []
    buys: dict[str, list[float]] = {}
    setups = {}
    if not vp_db:
        with closing(_connect_ro(db_path)) as conn:
            sells = conn.execute(
                f"SELECT trade_id, symbol, pnl, exit_reason, regime, hold_time_seconds, fees_paid, scalp_opportunity_id {_CLOSED_SELLS} {window_sql} ORDER BY id DESC",
                params,
            ).fetchall()
            for r in conn.execute("SELECT scalp_opportunity_id, fees_paid, quantity, price FROM paper_trades WHERE engine_id = ? AND upper(side) = 'BUY'", (ENGINE_ID,)):
                acc = buys.setdefault(str(r[0] or ""), [0.0, 0.0])
                acc[0] += float(r[1] or 0.0)
                acc[1] += float(r[2] or 0.0) * float(r[3] or 0.0)
            setups = _setup_by_opportunity(conn)
    rows = []
    if not sells:
        if vp_db:
            with closing(_connect_ro(vp_db)) as vconn:
                vp_sells = vconn.execute(
                    "SELECT id, symbol, setup, pnl, exit_reason, fee, filled, opportunity "
                    "FROM paper_trades WHERE engine_id = ? AND UPPER(side) = 'SELL' "
                    f"AND COALESCE(counts_toward_realized, 1) = 1 AND COALESCE(is_synthetic, 0) = 0 {window_sql} "
                    "ORDER BY id DESC",
                    (ENGINE_ID, *params),
                ).fetchall()
                vp_buys: dict[str, tuple[float, float, float]] = {}
                for b in vconn.execute(
                    "SELECT opportunity, fee, quantity, price, filled FROM paper_trades WHERE engine_id = ? AND UPPER(side) = 'BUY'",
                    (ENGINE_ID,),
                ):
                    opp_b = str(b[0] or "")
                    prev_f, prev_n, prev_t = vp_buys.get(opp_b, (0.0, 0.0, float(b[4] or 0.0)))
                    vp_buys[opp_b] = (
                        prev_f + float(b[1] or 0.0),
                        prev_n + float(b[2] or 0.0) * float(b[3] or 0.0),
                        min(prev_t, float(b[4] or prev_t)),
                    )
                has_chain = vconn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='paper_execution_chain'").fetchone() is not None
                regimes_by_opp: dict[str, str] = {}
                if has_chain:
                    import json as _json

                    for cr in vconn.execute("SELECT opportunity, entry_context_json FROM paper_execution_chain WHERE engine_id = ?", (ENGINE_ID,)):
                        try:
                            cobj = _json.loads(cr[1] or "{}")
                            regimes_by_opp[str(cr[0] or "")] = str(cobj.get("regime_primary") or cobj.get("mtf_state") or "unknown")
                        except Exception:
                            pass
            for vs in vp_sells:
                opp_s = str(vs["opportunity"] or "")
                bfee, bnot, btime = vp_buys.get(opp_s, (0.0, 0.0, 0.0))
                hold_s = max(0.0, float(vs["filled"] or 0.0) - btime) if btime > 0 else None
                cbur = (bfee + float(vs["fee"] or 0.0)) / bnot if bnot > 0 else None
                rows.append(
                    {
                        "trade_id": f"vpaper-{vs['id']}",
                        "symbol": vs["symbol"],
                        "pnl_usd": float(vs["pnl"] or 0.0),
                        "exit_reason": vs["exit_reason"] or "unknown",
                        "setup": vs["setup"] or "unknown",
                        "regime": regimes_by_opp.get(opp_s) or "unknown",
                        "hold_bucket": _hold_bucket(hold_s),
                        "fee_burden_bucket": _fee_burden_bucket(cbur),
                    }
                )
    for s in sells:
        opp = str(s["scalp_opportunity_id"] or "")
        buy_fee, buy_notional = buys.get(opp, (0.0, 0.0)) if opp else (0.0, 0.0)
        cost_burden = (buy_fee + float(s["fees_paid"] or 0.0)) / buy_notional if buy_notional > 0 else None
        rows.append(
            {
                "trade_id": s["trade_id"],
                "symbol": s["symbol"],
                "pnl_usd": float(s["pnl"] or 0.0),
                "exit_reason": s["exit_reason"] or "unknown",
                "setup": setups.get(opp) or "unknown",
                "regime": s["regime"] or "unknown",
                "hold_bucket": _hold_bucket(s["hold_time_seconds"]),
                "fee_burden_bucket": _fee_burden_bucket(cost_burden),
            }
        )
    return {
        "engine": "scalp",
        "engine_id": ENGINE_ID,
        "days": days,
        "closed_sells": len(rows),
        "total_net_pnl_usd": round(sum(r["pnl_usd"] for r in rows), 4),
        "by_symbol": _rollup(rows, "symbol"),
        "by_setup": _rollup(rows, "setup"),
        "by_regime": _rollup(rows, "regime"),
        "by_exit_reason": _rollup(rows, "exit_reason"),
        "by_hold_bucket": _rollup(rows, "hold_bucket"),
        "by_fee_burden": _rollup(rows, "fee_burden_bucket"),
    }


__all__ = [
    "live_attribution",
    "live_closed_sell_count",
    "live_positions",
    "live_scoreboard",
    "live_status",
    "live_trades",
]
