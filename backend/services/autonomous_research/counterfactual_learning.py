"""Causally Valid Learning from Confirmed Paper Executions, Forecast Errors & Counterfactuals.

Satisfies Requirement 9:
  - Distinguishes confirmed paper executions (`outcome_source = 'PAPER_BROKER_CONFIRMED'`) from
    simulated counterfactual resolutions (`outcome_source = 'COUNTERFACTUAL_SIMULATED'`).
  - Never manufactures broker fills or writes unconfirmed closes into `paper_trades`.
  - Resolves forward net returns (marked at observed executable bid from `decision_book_tape` first,
    or strictly closed 1m bars with honest fees + half-spread fallback) for:
      1. Rejected / capacity-skipped / breaker-held opportunities in `paper_decisions`
      2. Periodic `HOLD` bar states when no candidate fired (`paper_hold_observations`)
  - Tracks forecast error (`realized_net - predicted_expected_net`) on confirmed round-trip closes
    (`paper_forecast_error_log`) so `_paper_priority` shrinks systematic over-optimism or pessimism
    per `(engine_id, setup, regime)` without introducing hard trading vetoes.
"""

from __future__ import annotations

import json
import math
import sqlite3
import time
from typing import Any

from backend.services.paper_position_management import verified_horizon_seconds

HYPOTHETICAL_NOTIONAL = 62.5
ADJUSTMENT_CAP = 0.00035
SIZE_EXECUTABLE_BASIS = "size_executable_quote"
OBSERVED_QUOTE_BASIS = "observed_quote_mark"
HOLD_LEARNING_LINEAGE = "size_executable_hold_v1"

COUNTERFACTUAL_SCHEMA = """
CREATE TABLE IF NOT EXISTS paper_counterfactual_outcomes (
    opportunity TEXT PRIMARY KEY,
    engine_id TEXT NOT NULL,
    symbol TEXT NOT NULL,
    setup TEXT NOT NULL,
    decision_result TEXT NOT NULL,
    decision_at REAL NOT NULL,
    horizon_sec INTEGER NOT NULL,
    resolved_at REAL NOT NULL,
    counterfactual_net_return REAL NOT NULL,
    price_basis TEXT NOT NULL,
    outcome_source TEXT NOT NULL DEFAULT 'COUNTERFACTUAL_SIMULATED'
        CHECK(outcome_source = 'COUNTERFACTUAL_SIMULATED')
);
CREATE INDEX IF NOT EXISTS idx_paper_cf_lookup
    ON paper_counterfactual_outcomes(engine_id, setup, symbol, resolved_at);

CREATE TABLE IF NOT EXISTS paper_hold_observations (
    hold_id TEXT PRIMARY KEY,
    engine_id TEXT NOT NULL,
    symbol TEXT NOT NULL,
    bar_open_ts INTEGER NOT NULL,
    regime_label TEXT,
    ref_price REAL NOT NULL,
    horizon_sec INTEGER NOT NULL,
    resolved_at REAL,
    counterfactual_net_return REAL,
    price_basis TEXT,
    outcome_source TEXT NOT NULL DEFAULT 'COUNTERFACTUAL_SIMULATED'
        CHECK(outcome_source = 'COUNTERFACTUAL_SIMULATED')
);
CREATE INDEX IF NOT EXISTS idx_paper_hold_unres
    ON paper_hold_observations(resolved_at, bar_open_ts);

CREATE TABLE IF NOT EXISTS paper_forecast_error_log (
    opportunity TEXT PRIMARY KEY,
    engine_id TEXT NOT NULL,
    symbol TEXT NOT NULL,
    setup TEXT NOT NULL,
    regime_label TEXT,
    exit_reason TEXT,
    predicted_net REAL,
    realized_net REAL NOT NULL,
    forecast_error REAL,
    mfe_pct REAL,
    mae_pct REAL,
    hold_seconds REAL,
    closed_at REAL NOT NULL,
    outcome_source TEXT NOT NULL DEFAULT 'PAPER_BROKER_CONFIRMED'
        CHECK(outcome_source = 'PAPER_BROKER_CONFIRMED')
);
CREATE INDEX IF NOT EXISTS idx_paper_ferr_lookup
    ON paper_forecast_error_log(engine_id, setup, closed_at);
"""


def ensure_counterfactual_tables(conn: sqlite3.Connection) -> None:
    conn.executescript(COUNTERFACTUAL_SCHEMA)
    cols = {str(row[1]) for row in conn.execute("PRAGMA table_info(paper_forecast_error_log)")}
    if "forecast_lineage" not in cols:
        conn.execute("ALTER TABLE paper_forecast_error_log ADD COLUMN forecast_lineage TEXT")
    if "horizon_counterfactual_net" not in cols:
        conn.execute("ALTER TABLE paper_forecast_error_log ADD COLUMN horizon_counterfactual_net REAL")
    if "model_digest" not in cols:
        conn.execute("ALTER TABLE paper_forecast_error_log ADD COLUMN model_digest TEXT")
    for table in ("paper_counterfactual_outcomes", "paper_hold_observations"):
        existing = {str(row[1]) for row in conn.execute(f"PRAGMA table_info({table})")}
        if "original_net_return" not in existing:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN original_net_return REAL")
        if "original_price_basis" not in existing:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN original_price_basis TEXT")
        if "original_resolved_at" not in existing:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN original_resolved_at REAL")
        if "label_at" not in existing:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN label_at REAL")


def record_bar_hold_observation(
    paper_db_path: str,
    *,
    engine_id: str,
    symbol: str,
    bar_open_ts: int,
    ref_price: float,
    regime_label: str = "",
) -> bool:
    """Record a HOLD state when no signal fired, for forward counterfactual resolution.

    DAY observations stay on the 15-minute grid. SCALP observations are accepted
    on the 5-minute grid so a five-minute opportunity is not dropped.
    """
    step = 300 if str(engine_id).upper() == "SCALP_V2" else 900
    if int(bar_open_ts) % step != 0 or not (math.isfinite(ref_price) and ref_price > 0):
        return False
    norm = str(symbol or "").strip().upper().replace("-", "").replace("/", "")
    hold_id = f"HOLD:{engine_id}:{norm}:{int(bar_open_ts)}"
    h_sec = verified_horizon_seconds(engine_id)
    try:
        conn = sqlite3.connect(str(paper_db_path), timeout=5.0)
        try:
            ensure_counterfactual_tables(conn)
            with conn:
                cur = conn.execute(
                    """
                    INSERT OR IGNORE INTO paper_hold_observations (
                        hold_id, engine_id, symbol, bar_open_ts, regime_label,
                        ref_price, horizon_sec, outcome_source
                    ) VALUES (?,?,?,?,?,?,?,'COUNTERFACTUAL_SIMULATED')
                    """,
                    (hold_id, str(engine_id), norm, int(bar_open_ts), str(regime_label or ""), float(ref_price), int(h_sec)),
                )
                return cur.rowcount > 0
        finally:
            conn.close()
    except sqlite3.Error:
        return False


def record_confirmed_forecast_error(
    conn: sqlite3.Connection,
    *,
    opportunity: str,
    engine_id: str,
    symbol: str,
    setup: str,
    regime_label: str,
    exit_reason: str,
    predicted_net: float | None,
    realized_net: float,
    mfe_pct: float | None,
    mae_pct: float | None,
    hold_seconds: float,
    closed_at: float,
) -> None:
    """Record confirmed paper round-trip outcome + forecast error (`realized_net - predicted_net`)."""
    ensure_counterfactual_tables(conn)
    pred_val = float(predicted_net) if (predicted_net is not None and math.isfinite(float(predicted_net))) else None
    ferr = (float(realized_net) - pred_val) if pred_val is not None else None
    conn.execute(
        """
        INSERT OR REPLACE INTO paper_forecast_error_log (
            opportunity, engine_id, symbol, setup, regime_label, exit_reason,
            predicted_net, realized_net, forecast_error, mfe_pct, mae_pct,
            hold_seconds, closed_at, outcome_source, forecast_lineage
        ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,'PAPER_BROKER_CONFIRMED',?)
        """,
        (
            str(opportunity),
            str(engine_id),
            str(symbol),
            str(setup),
            str(regime_label or "unknown"),
            str(exit_reason or ""),
            pred_val,
            float(realized_net),
            ferr,
            float(mfe_pct) if (mfe_pct is not None and math.isfinite(float(mfe_pct))) else None,
            float(mae_pct) if (mae_pct is not None and math.isfinite(float(mae_pct))) else None,
            max(0.0, float(hold_seconds)),
            float(closed_at),
            "paired_decision_time" if pred_val is not None else "missing_forecast",
        ),
    )


def _decision_time_forecasts(conn: sqlite3.Connection) -> dict[str, list[tuple[int, float]]]:
    found: dict[str, list[tuple[int, float]]] = {}
    tables = {str(row[0]) for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    if "paper_entry_priority" not in tables:
        return found
    for decision_at, raw in conn.execute("SELECT decision_at, forecasts_json FROM paper_entry_priority"):
        try:
            blob = json.loads(raw or "{}")
        except json.JSONDecodeError:
            continue
        if not isinstance(blob, dict):
            continue
        for opp, meta in blob.items():
            if not isinstance(meta, dict) or "expected_net" not in meta:
                continue
            try:
                net = float(meta["expected_net"])
                stamp = int(decision_at)
            except (TypeError, ValueError):
                continue
            if math.isfinite(net):
                found.setdefault(str(opp), []).append((stamp, net))
    return found


def _forecast_available_before_fill(
    stamps: list[tuple[int, float]],
    decision_at: float | None,
    filled_at: float | None,
) -> float | None:
    """Use the expected_net from the decision bar only when that bar is not after the fill."""
    if decision_at is not None:
        exact = [net for stamp, net in stamps if stamp == int(decision_at)]
        if exact and (filled_at is None or int(decision_at) <= float(filled_at) + 1.0):
            return exact[-1]
    if filled_at is None:
        return None
    eligible = [(stamp, net) for stamp, net in stamps if stamp <= float(filled_at) + 1.0]
    if not eligible:
        return None
    return max(eligible)[1]


def backfill_authoritative_forecasts(conn: sqlite3.Connection) -> int:
    """Set predictions from the decision-time priority JSON. Clear any that were not yet known."""
    ensure_counterfactual_tables(conn)
    tables = {str(row[0]) for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    if "paper_forecast_error_log" not in tables:
        return 0
    known = _decision_time_forecasts(conn)
    decisions: dict[str, float | None] = {}
    fills: dict[str, float | None] = {}
    if "paper_decisions" in tables:
        for opp, decision_at in conn.execute("SELECT opportunity, decision_at FROM paper_decisions"):
            decisions[str(opp)] = float(decision_at) if decision_at is not None else None
    if "paper_trades" in tables:
        for opp, filled in conn.execute("SELECT opportunity, min(filled) FROM paper_trades WHERE side='BUY' GROUP BY opportunity"):
            fills[str(opp)] = float(filled) if filled is not None else None
    updated = 0
    rows = conn.execute("SELECT opportunity, realized_net, predicted_net, forecast_lineage FROM paper_forecast_error_log").fetchall()
    for opp, realized, current, lineage in rows:
        if realized is None:
            continue
        chosen = _forecast_available_before_fill(known.get(str(opp), []), decisions.get(str(opp)), fills.get(str(opp)))
        if chosen is None:
            if current is None and lineage == "missing_forecast":
                continue
            conn.execute(
                """
                UPDATE paper_forecast_error_log
                SET predicted_net=NULL, forecast_error=NULL, forecast_lineage='missing_forecast'
                WHERE opportunity=?
                """,
                (str(opp),),
            )
            updated += 1
            continue
        if current is not None and abs(float(current) - chosen) <= 1e-12:
            if lineage != "paired_decision_time":
                conn.execute(
                    "UPDATE paper_forecast_error_log SET forecast_lineage='paired_decision_time' WHERE opportunity=?",
                    (str(opp),),
                )
                updated += 1
            continue
        conn.execute(
            """
            UPDATE paper_forecast_error_log
            SET predicted_net=?, forecast_error=?, forecast_lineage='paired_decision_time'
            WHERE opportunity=?
            """,
            (chosen, float(realized) - chosen, str(opp)),
        )
        updated += 1
    return updated


def forecast_lineage_counts(conn: sqlite3.Connection) -> dict[str, int]:
    """Separate paired forecasts from rows that closed without a decision-time prediction."""
    ensure_counterfactual_tables(conn)
    row = conn.execute(
        """
        SELECT
            COUNT(*) AS rows,
            SUM(predicted_net IS NOT NULL AND realized_net IS NOT NULL) AS paired,
            SUM(predicted_net IS NULL AND realized_net IS NOT NULL) AS missing_forecast
        FROM paper_forecast_error_log
        """
    ).fetchone()
    return {
        "forecast_rows": int(row[0] or 0),
        "paired_forecasts": int(row[1] or 0),
        "missing_forecasts": int(row[2] or 0),
    }


def _entry_ref_price(market_db_path: str, symbol: str, decision_ts: float) -> float | None:
    """Close of the last 1m bar that had already closed at the decision.

    A candle whose close is after ``decision_ts`` is ignored. This is an
    approximate reference, not an executable ask.
    """
    from backend.services.day_v2.lifecycle_sim import ohlcv_bars_1m

    moment = float(decision_ts)
    try:
        bars = ohlcv_bars_1m(market_db_path, symbol, moment - 180.0, moment + 1.0)
    except (OSError, sqlite3.Error):
        return None
    best_px = None
    best_close = -1.0
    for opened, _op, _hi, _lo, cl in bars:
        close_t = float(opened) + 60.0
        if close_t <= moment and cl > 0 and close_t >= best_close:
            best_px = float(cl)
            best_close = close_t
    return best_px


def _quote_net(entry: float, bid: float, *, quantity: float, entry_fee: float) -> float | None:
    """Net return from a displayed ask to a later displayed bid, after both taker fees."""
    from backend.config.trading_economics import TAKER_FEE

    basis = quantity * entry + max(0.0, entry_fee)
    proceeds = quantity * bid
    net = proceeds - proceeds * float(TAKER_FEE) - basis
    if basis <= 0 or not math.isfinite(net):
        return None
    return net / basis


def _hypothetical_outcome(
    market_db_path: str,
    *,
    symbol: str,
    decision_ts: float,
    horizon_sec: int,
    before: float,
) -> tuple[float, float, str] | None:
    """Hypothetical long return.

    ``size_executable_quote`` requires the displayed ask and bid quantities to
    cover the probe. ``observed_quote_mark`` is the same prices without that
    size. Neither is a confirmed fill. Candle prices stay approximate.
    """
    from backend.config.trading_economics import TAKER_FEE
    from backend.services.decision_book_tape import observed_decision_ask, observed_quote_bid_depth
    from backend.services.paper_position_management import horizon_mark_return, horizon_quote_return

    quote = observed_decision_ask(market_db_path, symbol, float(decision_ts))
    target = float(decision_ts) + int(horizon_sec)
    window_end = min(float(before), target + 90.0)
    depth = None
    if quote is not None and target < float(before):
        depth = observed_quote_bid_depth(market_db_path, symbol, target, window_end)
    if quote is not None and depth is not None and float(depth["ts"]) < float(before):
        entry = float(quote["ask"])
        quantity = HYPOTHETICAL_NOTIONAL / entry
        entry_fee = HYPOTHETICAL_NOTIONAL * float(TAKER_FEE)
        net = _quote_net(entry, float(depth["bid"]), quantity=quantity, entry_fee=entry_fee)
        if net is not None:
            entry_qty = float(quote["ask_qty"])
            exit_qty = float(depth["bid_qty"])
            size_ok = math.isfinite(entry_qty) and math.isfinite(exit_qty) and entry_qty >= quantity and exit_qty >= quantity
            basis = SIZE_EXECUTABLE_BASIS if size_ok else OBSERVED_QUOTE_BASIS
            return float(net), float(depth["ts"]), basis
    entry = None if quote is None else float(quote["ask"])
    entry_source = OBSERVED_QUOTE_BASIS if entry is not None else "approximate_1m_close"
    if entry is None:
        entry = _entry_ref_price(market_db_path, symbol, float(decision_ts))
    if entry is None or entry <= 0:
        return None
    quantity = HYPOTHETICAL_NOTIONAL / entry
    entry_fee = HYPOTHETICAL_NOTIONAL * float(TAKER_FEE)
    args = {
        "symbol": symbol,
        "entry_time": float(decision_ts),
        "entry_price": entry,
        "quantity": quantity,
        "entry_fee": entry_fee,
        "horizon_sec": int(horizon_sec),
        "before": float(before),
    }
    quoted_exit = horizon_quote_return(market_db_path, **args)
    if quoted_exit is not None:
        net, label_ts = quoted_exit
        basis = OBSERVED_QUOTE_BASIS if entry_source == OBSERVED_QUOTE_BASIS else "approximate_entry_observed_exit"
        return float(net), float(label_ts), basis
    closed_exit = horizon_mark_return(market_db_path, **args)
    if closed_exit is None:
        return None
    net, label_ts = closed_exit
    return float(net), float(label_ts), "approximate_1m_close"


def resolve_verified_paper_counterfactuals(
    paper_db_path: str,
    market_db_path: str,
    *,
    now_ts: float | None = None,
    max_batch: int = 80,
) -> dict[str, int]:
    """Causally resolve matured rejected/skipped decisions & HOLD observations without touching `paper_trades`."""
    moment = float(now_ts if now_ts is not None else time.time())
    resolved_decisions = 0
    resolved_holds = 0
    backfilled_errors = 0

    try:
        pconn = sqlite3.connect(str(paper_db_path), timeout=10.0)
        pconn.row_factory = sqlite3.Row
    except sqlite3.Error:
        return {"resolved_decisions": 0, "resolved_holds": 0, "backfilled_errors": 0}

    try:
        ensure_counterfactual_tables(pconn)
        with pconn:
            backfill_authoritative_forecasts(pconn)
        tables = {str(r[0]) for r in pconn.execute("SELECT name FROM sqlite_master WHERE type='table'")}

        # 1. Backfill any confirmed paper closes missing from `paper_forecast_error_log`
        if {"paper_trades", "paper_execution_chain"} <= tables:
            unlogged = pconn.execute(
                """
                SELECT c.opportunity, c.engine_id, c.symbol, c.setup, c.closed_at, c.entry_context_json
                FROM paper_execution_chain c
                LEFT JOIN paper_forecast_error_log f ON f.opportunity = c.opportunity
                WHERE c.chain_status = 'ROUND_TRIP_CLOSED' AND c.closed_at IS NOT NULL AND f.opportunity IS NULL
                ORDER BY c.closed_at DESC LIMIT ?
                """,
                (int(max_batch),),
            ).fetchall()
            with pconn:
                for row in unlogged:
                    opp = str(row["opportunity"])
                    legs = pconn.execute(
                        "SELECT side, quantity, price, fee, pnl, filled, exit_reason FROM paper_trades WHERE opportunity=? AND COALESCE(is_synthetic,0)=0 ORDER BY filled, id",
                        (opp,),
                    ).fetchall()
                    if len(legs) < 2 or str(legs[0]["side"]) != "BUY":
                        continue
                    b_qty = float(legs[0]["quantity"] or 0.0)
                    s_qty = sum(float(x["quantity"] or 0.0) for x in legs[1:] if str(x["side"]) == "SELL")
                    if b_qty <= 0 or s_qty <= 0:
                        continue
                    basis = (b_qty * float(legs[0]["price"] or 0.0) + float(legs[0]["fee"] or 0.0)) * (s_qty / b_qty)
                    if basis <= 0:
                        continue
                    net_usd = sum(float(x["pnl"] or 0.0) for x in legs[1:] if str(x["side"]) == "SELL")
                    realized_pct = net_usd / basis
                    ctx = {}
                    if row["entry_context_json"]:
                        try:
                            ctx = json.loads(row["entry_context_json"])
                        except ValueError:
                            ctx = {}
                    pred_net = ctx.get("expected_net")
                    st_row = pconn.execute("SELECT mfe, mae FROM paper_position_state WHERE opportunity=?", (opp,)).fetchone() if "paper_position_state" in tables else None
                    record_confirmed_forecast_error(
                        pconn,
                        opportunity=opp,
                        engine_id=str(row["engine_id"]),
                        symbol=str(row["symbol"]),
                        setup=str(row["setup"]),
                        regime_label=str(ctx.get("regime_primary") or ctx.get("mtf_state") or "unknown"),
                        exit_reason=str(legs[-1]["exit_reason"] or ""),
                        predicted_net=float(pred_net) if pred_net is not None else None,
                        realized_net=realized_pct,
                        mfe_pct=float(st_row["mfe"]) if (st_row and st_row["mfe"] is not None) else None,
                        mae_pct=float(st_row["mae"]) if (st_row and st_row["mae"] is not None) else None,
                        hold_seconds=max(0.0, float(row["closed_at"]) - float(legs[0]["filled"] or row["closed_at"])),
                        closed_at=float(row["closed_at"]),
                    )
                    backfilled_errors += 1

        # 2. Resolve matured non-filled opportunities in `paper_decisions`
        if "paper_decisions" in tables:
            pending_decs = pconn.execute(
                """
                SELECT opportunity, engine_id, symbol, setup, decision_at, result FROM (
                    SELECT d.opportunity, d.engine_id, d.symbol, d.setup, d.decision_at, d.result
                    FROM paper_decisions d
                    LEFT JOIN paper_counterfactual_outcomes cf ON cf.opportunity = d.opportunity
                    WHERE d.result != 'PAPER_FILLED'
                      AND cf.opportunity IS NULL
                      AND d.decision_at <= ?
                    ORDER BY d.decision_at ASC
                    LIMIT ?
                )
                UNION
                SELECT opportunity, engine_id, symbol, setup, decision_at, result FROM (
                    SELECT d.opportunity, d.engine_id, d.symbol, d.setup, d.decision_at, d.result
                    FROM paper_decisions d
                    LEFT JOIN paper_counterfactual_outcomes cf ON cf.opportunity = d.opportunity
                    WHERE d.result != 'PAPER_FILLED'
                      AND cf.opportunity IS NULL
                      AND d.decision_at <= ?
                    ORDER BY d.decision_at DESC
                    LIMIT ?
                )
                """,
                (moment - 1860.0, max(1, int(max_batch) // 2), moment - 1860.0, max(1, int(max_batch) // 2)),
            ).fetchall()

            to_insert: list[tuple[Any, ...]] = []
            for drow in pending_decs:
                eng = str(drow["engine_id"] or "DAY_V2")
                h_sec = verified_horizon_seconds(eng)
                dec_ts = float(drow["decision_at"] or 0.0)
                if dec_ts <= 0 or (dec_ts + h_sec + 60.0) > moment:
                    continue
                sym = str(drow["symbol"] or "")
                marked = _hypothetical_outcome(
                    market_db_path,
                    symbol=sym,
                    decision_ts=dec_ts,
                    horizon_sec=h_sec,
                    before=moment,
                )
                if marked is None:
                    continue
                cf_net, label_ts, basis_tag = marked
                to_insert.append(
                    (
                        str(drow["opportunity"]),
                        eng,
                        sym,
                        str(drow["setup"] or ""),
                        str(drow["result"] or ""),
                        dec_ts,
                        int(h_sec),
                        float(label_ts),
                        float(cf_net),
                        basis_tag,
                        float(label_ts),
                    )
                )
            if to_insert:
                with pconn:
                    pconn.executemany(
                        """
                        INSERT OR IGNORE INTO paper_counterfactual_outcomes (
                            opportunity, engine_id, symbol, setup, decision_result,
                            decision_at, horizon_sec, resolved_at, counterfactual_net_return,
                            price_basis, label_at, outcome_source
                        ) VALUES (?,?,?,?,?,?,?,?,?,?,?,'COUNTERFACTUAL_SIMULATED')
                        """,
                        to_insert,
                    )
                resolved_decisions = len(to_insert)

        # 3. Resolve matured `HOLD` bar observations
        pending_holds = pconn.execute(
            """
            SELECT hold_id, engine_id, symbol, bar_open_ts, ref_price, horizon_sec FROM (
                SELECT hold_id, engine_id, symbol, bar_open_ts, ref_price, horizon_sec
                FROM paper_hold_observations
                WHERE resolved_at IS NULL AND (bar_open_ts + 60 + horizon_sec) < ?
                ORDER BY bar_open_ts ASC
                LIMIT ?
            )
            UNION
            SELECT hold_id, engine_id, symbol, bar_open_ts, ref_price, horizon_sec FROM (
                SELECT hold_id, engine_id, symbol, bar_open_ts, ref_price, horizon_sec
                FROM paper_hold_observations
                WHERE resolved_at IS NULL AND (bar_open_ts + 60 + horizon_sec) < ?
                ORDER BY bar_open_ts DESC
                LIMIT ?
            )
            """,
            (moment, max(1, int(max_batch) // 2), moment, max(1, int(max_batch) // 2)),
        ).fetchall()
        hold_updates: list[tuple[float, float, str, str]] = []
        for hrow in pending_holds:
            entry_ts = float(hrow["bar_open_ts"]) + 60.0
            marked = _hypothetical_outcome(
                market_db_path,
                symbol=str(hrow["symbol"]),
                decision_ts=entry_ts,
                horizon_sec=int(hrow["horizon_sec"]),
                before=moment,
            )
            if marked is None:
                continue
            cf_net, label_ts, basis_tag = marked
            hold_updates.append((float(label_ts), float(cf_net), basis_tag, float(label_ts), str(hrow["hold_id"])))
        if hold_updates:
            with pconn:
                pconn.executemany(
                    """
                    UPDATE paper_hold_observations
                    SET resolved_at=?, counterfactual_net_return=?, price_basis=?, label_at=?
                    WHERE hold_id=?
                    """,
                    hold_updates,
                )
            resolved_holds = len(hold_updates)
        with pconn:
            rebuild_counterfactual_targets(pconn, market_db_path, limit=max(1, int(max_batch)))
            stamp_counterfactual_availability(pconn, market_db_path, limit=max(1, int(max_batch)))
    except sqlite3.Error:
        pass
    finally:
        pconn.close()

    return {
        "resolved_decisions": resolved_decisions,
        "resolved_holds": resolved_holds,
        "backfilled_errors": backfilled_errors,
    }


def rebuild_counterfactual_targets(conn: sqlite3.Connection, market_db_path: str, *, limit: int = 200) -> int:
    """Copy the stored target aside, then recompute it from a causal entry.

    Rows already preserved are left unchanged. Paper cash and fills are not touched.
    """
    ensure_counterfactual_tables(conn)
    conn.row_factory = sqlite3.Row
    updated = 0
    specs = (
        (
            "paper_counterfactual_outcomes",
            "opportunity",
            """
            SELECT opportunity, engine_id, symbol, decision_at, horizon_sec, resolved_at,
                   counterfactual_net_return, price_basis
            FROM paper_counterfactual_outcomes
            WHERE original_net_return IS NULL
            ORDER BY decision_at ASC
            LIMIT ?
            """,
        ),
        (
            "paper_hold_observations",
            "hold_id",
            """
            SELECT hold_id, engine_id, symbol, bar_open_ts + 60.0 AS decision_at, horizon_sec, resolved_at,
                   counterfactual_net_return, price_basis
            FROM paper_hold_observations
            WHERE resolved_at IS NOT NULL AND original_net_return IS NULL
            ORDER BY bar_open_ts ASC
            LIMIT ?
            """,
        ),
    )
    for table, key_name, query in specs:
        rows = conn.execute(query, (int(limit),)).fetchall()
        for row in rows:
            marked = _hypothetical_outcome(
                market_db_path,
                symbol=str(row["symbol"]),
                decision_ts=float(row["decision_at"]),
                horizon_sec=int(row["horizon_sec"]),
                before=float(row["decision_at"]) + int(row["horizon_sec"]) + 120.0,
            )
            if marked is None:
                conn.execute(
                    f"""
                    UPDATE {table}
                    SET original_net_return=?, original_price_basis=?, original_resolved_at=COALESCE(original_resolved_at, resolved_at),
                        label_at=resolved_at, price_basis='preserved_unrebuilt'
                    WHERE {key_name}=? AND original_net_return IS NULL
                    """,
                    (row["counterfactual_net_return"], row["price_basis"], row[key_name]),
                )
                continue
            net, label, basis = marked
            conn.execute(
                f"""
                UPDATE {table}
                SET original_net_return=?, original_price_basis=?, original_resolved_at=COALESCE(original_resolved_at, resolved_at),
                    label_at=?, counterfactual_net_return=?, price_basis=?
                WHERE {key_name}=? AND original_net_return IS NULL
                """,
                (row["counterfactual_net_return"], row["price_basis"], float(label), float(net), basis, row[key_name]),
            )
            updated += 1
    return updated


def stamp_counterfactual_availability(conn: sqlite3.Connection, market_db_path: str, *, limit: int = 200) -> int:
    """Record the observation time of an already stored target without moving the original clock.

    Learning reads ``label_at``. A corrected exit print that is later than the
    stored resolution cannot be used before that print existed.
    """
    ensure_counterfactual_tables(conn)
    conn.row_factory = sqlite3.Row
    updated = 0
    specs = (
        (
            "paper_counterfactual_outcomes",
            "opportunity",
            """
            SELECT opportunity, symbol, decision_at, horizon_sec, resolved_at, price_basis
            FROM paper_counterfactual_outcomes
            WHERE label_at IS NULL
            ORDER BY decision_at ASC
            LIMIT ?
            """,
        ),
        (
            "paper_hold_observations",
            "hold_id",
            """
            SELECT hold_id, symbol, bar_open_ts + 60.0 AS decision_at, horizon_sec, resolved_at, price_basis
            FROM paper_hold_observations
            WHERE resolved_at IS NOT NULL AND label_at IS NULL
            ORDER BY bar_open_ts ASC
            LIMIT ?
            """,
        ),
    )
    for table, key_name, query in specs:
        rows = conn.execute(query, (int(limit),)).fetchall()
        for row in rows:
            marked = _hypothetical_outcome(
                market_db_path,
                symbol=str(row["symbol"]),
                decision_ts=float(row["decision_at"]),
                horizon_sec=int(row["horizon_sec"]),
                before=float(row["decision_at"]) + int(row["horizon_sec"]) + 120.0,
            )
            label = float(row["resolved_at"]) if marked is None else float(marked[1])
            basis = row["price_basis"] if marked is None else marked[2]
            conn.execute(
                f"""
                UPDATE {table}
                SET original_resolved_at=COALESCE(original_resolved_at, resolved_at), label_at=?, price_basis=?
                WHERE {key_name}=? AND label_at IS NULL
                """,
                (label, basis, row[key_name]),
            )
            updated += 1
    return updated


def _adjustment_meta() -> dict[str, Any]:
    return {
        "confirmed_samples": 0,
        "counterfactual_samples": 0,
        "hold_samples": 0,
        "mean_forecast_error": 0.0,
        "cf_mean_net": 0.0,
        "hold_mean_net": 0.0,
        "confirmed_contribution": 0.0,
        "counterfactual_contribution": 0.0,
        "hold_contribution": 0.0,
        "unbounded_adjustment": 0.0,
        "capped_adjustment": 0.0,
        "adjustment_cap": ADJUSTMENT_CAP,
        "cap_applied": False,
        "hold_lineage": HOLD_LEARNING_LINEAGE,
        "learning_clock": "label_at",
    }


def get_counterfactual_forecast_adjustment(
    paper_db_path: str | None,
    *,
    engine_id: str,
    symbol: str,
    setup: str,
    before_epoch: float,
) -> tuple[float, dict[str, Any]]:
    """Compute strictly causal adaptive forecast calibration.

    Confirmed fills, size-executable missed candidates, and size-executable HOLD
    observations stay separate. A quote mark is not a fill. The sum is capped at
    ±3.5 bps. An outcome is visible only once its label time is before the decision.
    """
    meta = _adjustment_meta()
    if not paper_db_path:
        return 0.0, meta
    try:
        conn = sqlite3.connect(f"file:{paper_db_path}?mode=ro", uri=True, timeout=3.0)
    except sqlite3.Error:
        return 0.0, meta
    try:
        tables = {str(r[0]) for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        confirmed_component = 0.0
        cf_component = 0.0
        hold_component = 0.0
        if "paper_forecast_error_log" in tables:
            rows = conn.execute(
                """
                SELECT forecast_error, realized_net FROM paper_forecast_error_log
                WHERE engine_id=? AND setup=? AND closed_at < ? AND outcome_source='PAPER_BROKER_CONFIRMED'
                ORDER BY closed_at DESC LIMIT 40
                """,
                (str(engine_id), str(setup), float(before_epoch)),
            ).fetchall()
            ferrs = [float(r[0]) for r in rows if r[0] is not None and math.isfinite(float(r[0]))]
            meta["confirmed_samples"] = len(rows)
            if len(ferrs) >= 3:
                mean_err = sum(ferrs) / len(ferrs)
                meta["mean_forecast_error"] = round(mean_err, 6)
                shrink = len(ferrs) / (len(ferrs) + 8.0)
                confirmed_component = 0.35 * shrink * mean_err

        clock = "COALESCE(label_at, resolved_at)"
        if "paper_counterfactual_outcomes" in tables:
            cf_rows = conn.execute(
                f"""
                SELECT counterfactual_net_return FROM paper_counterfactual_outcomes
                WHERE engine_id=? AND setup=? AND symbol=? AND {clock} < ?
                  AND outcome_source='COUNTERFACTUAL_SIMULATED'
                  AND price_basis=?
                ORDER BY {clock} DESC LIMIT 50
                """,
                (str(engine_id), str(setup), str(symbol), float(before_epoch), SIZE_EXECUTABLE_BASIS),
            ).fetchall()
            cf_vals = [float(r[0]) for r in cf_rows if r[0] is not None and math.isfinite(float(r[0]))]
            meta["counterfactual_samples"] = len(cf_vals)
            if len(cf_vals) >= 5:
                cf_mean = sum(cf_vals) / len(cf_vals)
                meta["cf_mean_net"] = round(cf_mean, 6)
                cf_shrink = len(cf_vals) / (len(cf_vals) + 15.0)
                cf_component = 0.20 * cf_shrink * cf_mean

        if "paper_hold_observations" in tables:
            hold_rows = conn.execute(
                f"""
                SELECT counterfactual_net_return FROM paper_hold_observations
                WHERE engine_id=? AND symbol=? AND {clock} < ?
                  AND price_basis=?
                  AND outcome_source='COUNTERFACTUAL_SIMULATED'
                  AND counterfactual_net_return IS NOT NULL
                ORDER BY {clock} DESC LIMIT 50
                """,
                (str(engine_id), str(symbol).upper().replace("-", "").replace("/", ""), float(before_epoch), SIZE_EXECUTABLE_BASIS),
            ).fetchall()
            hold_vals = [float(r[0]) for r in hold_rows if r[0] is not None and math.isfinite(float(r[0]))]
            meta["hold_samples"] = len(hold_vals)
            if len(hold_vals) >= 5:
                hold_mean = sum(hold_vals) / len(hold_vals)
                meta["hold_mean_net"] = round(hold_mean, 6)
                hold_shrink = len(hold_vals) / (len(hold_vals) + 15.0)
                hold_component = 0.20 * hold_shrink * hold_mean

        unbounded = confirmed_component + cf_component + hold_component
        bounded = float(max(-ADJUSTMENT_CAP, min(ADJUSTMENT_CAP, unbounded)))
        meta["confirmed_contribution"] = round(confirmed_component, 6)
        meta["counterfactual_contribution"] = round(cf_component, 6)
        meta["hold_contribution"] = round(hold_component, 6)
        meta["unbounded_adjustment"] = round(unbounded, 6)
        meta["capped_adjustment"] = round(bounded, 6)
        meta["cap_applied"] = abs(unbounded) - ADJUSTMENT_CAP > 1e-12
        return bounded, meta
    except sqlite3.Error:
        return 0.0, meta
    finally:
        conn.close()
