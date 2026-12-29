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
CUMULATIVE_TOP5_BASIS = "cumulative_top5_mark"
HOLD_LEARNING_LINEAGE = "size_executable_hold_v1"
EXECUTION_REVISION = 2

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
        if "available_at" not in existing:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN available_at REAL")
        if "prior_net_return" not in existing:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN prior_net_return REAL")
        if "prior_price_basis" not in existing:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN prior_price_basis TEXT")
        if "prior_label_at" not in existing:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN prior_label_at REAL")
        if "execution_revision" not in existing:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN execution_revision INTEGER")
        if "learning_provenance_json" not in existing:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN learning_provenance_json TEXT")
        if table == "paper_hold_observations" and "evaluated_at" not in existing:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN evaluated_at REAL")


def record_bar_hold_observation(
    paper_db_path: str,
    *,
    engine_id: str,
    symbol: str,
    bar_open_ts: int,
    ref_price: float,
    regime_label: str = "",
    evaluated_at: float | None = None,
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
                        ref_price, horizon_sec, evaluated_at, outcome_source
                    ) VALUES (?,?,?,?,?,?,?,?,'COUNTERFACTUAL_SIMULATED')
                    """,
                    (
                        hold_id,
                        str(engine_id),
                        norm,
                        int(bar_open_ts),
                        str(regime_label or ""),
                        float(ref_price),
                        int(h_sec),
                        float(bar_open_ts) + 60.0 if evaluated_at is None else float(evaluated_at),
                    ),
                )
                return cur.rowcount > 0
        finally:
            conn.close()
    except sqlite3.Error:
        return False


def sealed_forecast_digest(
    conn: sqlite3.Connection,
    opportunity: str,
    engine_id: str,
    symbol: str,
    predicted_net: float | None,
) -> str | None:
    """Attribute a forecast only to its exact sealed and filled decision.

    A chain digest alone is not sufficient: the original priority record and
    entry context must agree on the forecast, identity and pre-fill clocks.
    Older incomplete evidence remains unknown.
    """
    if predicted_net is None or not math.isfinite(predicted_net):
        return None
    try:
        row = conn.execute(
            """
            SELECT c.model_digest, c.prediction_id, c.sealed_forecast_at,
                   c.decision_at, c.entry_context_json, t.filled,
                   p.recorded_at, p.forecasts_json
            FROM paper_execution_chain c
            JOIN paper_trades t ON t.id=c.entry_fill_id
              AND t.opportunity=c.opportunity AND t.engine_id=c.engine_id
              AND t.symbol=c.symbol AND t.side='BUY'
              AND COALESCE(t.is_synthetic,0)=0 AND t.mode='paper'
            JOIN paper_entry_priority p ON p.engine_id=c.engine_id AND p.decision_at=c.decision_at
            WHERE c.opportunity=? AND c.engine_id=? AND c.symbol=?
              AND c.chain_status='ROUND_TRIP_CLOSED'
            """,
            (opportunity, engine_id, symbol),
        ).fetchone()
        if row is None:
            return None
        digest, prediction_id, sealed, decision, raw_ctx, filled, recorded, raw_pr = row
        if not isinstance(digest, str) or not digest or not prediction_id:
            return None
        times = tuple(float(x) for x in (sealed, decision, recorded, filled))
        if not all(math.isfinite(x) for x in times):
            return None
        if not times[0] <= times[1] <= times[2] <= times[3]:
            return None
        context = json.loads(raw_ctx)
        priority = json.loads(raw_pr).get(opportunity)
        if not isinstance(context, dict) or not isinstance(priority, dict):
            return None
        for meta in (context, priority):
            if meta.get("model_digest") != digest or meta.get("prediction_id") != prediction_id:
                return None
            net = float(meta.get("expected_net"))
            if not math.isfinite(net) or not math.isclose(net, predicted_net, rel_tol=0, abs_tol=1e-12):
                return None
        return digest
    except (sqlite3.Error, TypeError, ValueError, AttributeError):
        return None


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
    digest = sealed_forecast_digest(conn, opportunity, engine_id, symbol, pred_val)
    conn.execute(
        """
        INSERT OR REPLACE INTO paper_forecast_error_log (
            opportunity, engine_id, symbol, setup, regime_label, exit_reason,
            predicted_net, realized_net, forecast_error, mfe_pct, mae_pct,
            hold_seconds, closed_at, outcome_source, forecast_lineage, model_digest
        ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,'PAPER_BROKER_CONFIRMED',?,?)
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
            digest,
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
    rows = conn.execute("SELECT opportunity, realized_net, predicted_net, forecast_lineage, engine_id, symbol, model_digest FROM paper_forecast_error_log").fetchall()
    for opp, realized, current, lineage, engine_id, symbol, current_digest in rows:
        if realized is None:
            continue
        chosen = _forecast_available_before_fill(known.get(str(opp), []), decisions.get(str(opp)), fills.get(str(opp)))
        if chosen is None:
            if current is None and lineage == "missing_forecast" and current_digest is None:
                continue
            conn.execute(
                """
                UPDATE paper_forecast_error_log
                SET predicted_net=NULL, forecast_error=NULL, forecast_lineage='missing_forecast', model_digest=NULL
                WHERE opportunity=?
                """,
                (str(opp),),
            )
            updated += 1
            continue
        digest = sealed_forecast_digest(conn, str(opp), str(engine_id), str(symbol), chosen)
        if current is not None and abs(float(current) - chosen) <= 1e-12:
            # Preserve a previously recorded identity if not independently
            # recoverable; only add a missing or exactly proven identity.
            recovered = digest if digest is not None else current_digest
            if lineage != "paired_decision_time" or recovered != current_digest:
                conn.execute(
                    "UPDATE paper_forecast_error_log SET forecast_lineage='paired_decision_time', model_digest=? WHERE opportunity=?",
                    (recovered, str(opp)),
                )
                updated += 1
            continue
        conn.execute(
            """
            UPDATE paper_forecast_error_log
            SET predicted_net=?, forecast_error=?, forecast_lineage='paired_decision_time', model_digest=?
            WHERE opportunity=?
            """,
            (chosen, float(realized) - chosen, digest, str(opp)),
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


def _clean_levels(levels, *, buy: bool) -> list[tuple[float, float]]:
    # Never sort or coalesce malformed/duplicate levels into apparent depth.
    rows: list[tuple[float, float]] = []
    if not isinstance(levels, (list, tuple)):
        return []
    for level in levels[:5]:
        try:
            price, qty = float(level[0]), float(level[1])
        except (TypeError, ValueError, IndexError, KeyError, OverflowError):
            return []
        if not (price > 0 and qty > 0 and math.isfinite(price) and math.isfinite(qty)):
            return []
        if rows and (price <= rows[-1][0] if buy else price >= rows[-1][0]):
            return []
        rows.append((price, qty))
    return rows


def _walk_quote_notional(levels, notional: float) -> tuple[float, float] | None:
    """Average ask and base quantity bought with ``notional`` quote currency."""
    rows = _clean_levels(levels, buy=True)
    if not rows or notional <= 0:
        return None
    remaining = float(notional)
    base = 0.0
    spent = 0.0
    for price, qty in rows:
        take = min(remaining, price * qty)
        base += take / price
        spent += take
        remaining -= take
        if remaining <= 1e-8:
            break
    if remaining > 1e-6 or base <= 0:
        return None
    return spent / base, base


def _walk_base_quantity(levels, base_qty: float) -> float | None:
    """Average bid received for selling ``base_qty``."""
    rows = _clean_levels(levels, buy=False)
    if not rows or base_qty <= 0:
        return None
    remaining = float(base_qty)
    proceeds = 0.0
    for price, qty in rows:
        take = min(remaining, qty)
        proceeds += take * price
        remaining -= take
        if remaining <= 1e-12:
            break
    if remaining > 1e-8 or proceeds <= 0:
        return None
    return proceeds / float(base_qty)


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
    timing: dict | None = None,
) -> tuple[float, float, str] | None:
    """Hypothetical long return.

    ``size_executable_quote`` walks stored price levels on both sides for the
    probe notional. Cumulative five-level size without those prices is
    ``cumulative_top5_mark`` and is not an executable fill. A touch quote that
    cannot cover the probe is ``observed_quote_mark``.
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
        ask_levels = quote.get("ask_levels") or []
        bid_levels = depth.get("bid_levels") or []
        if ask_levels and bid_levels:
            walked = _walk_quote_notional(ask_levels, HYPOTHETICAL_NOTIONAL)
            exit_px = _walk_base_quantity(bid_levels, walked[1]) if walked is not None else None
            if walked is not None and exit_px is not None and walked[0] + 1e-8 >= entry and exit_px <= float(depth["bid"]) + 1e-8:
                net = _quote_net(walked[0], exit_px, quantity=walked[1], entry_fee=entry_fee)
                if net is not None:
                    if timing is not None:
                        timing.update(
                            {
                                "entry_reference_at": float(decision_ts),
                                "entry_quote_at": quote.get("ts"),
                                "entry_book_age_sec": quote.get("book_age_sec"),
                                "exit_quote_at": float(depth["ts"]),
                                "exit_book_age_sec": depth.get("book_age_sec"),
                                "entry_avg_ask": walked[0],
                                "quantity": walked[1],
                                "exit_avg_bid": exit_px,
                                "entry_fee": entry_fee,
                                "fee_rate": float(TAKER_FEE),
                            }
                        )
                    return float(net), float(depth["ts"]), SIZE_EXECUTABLE_BASIS
            touch = _quote_net(entry, float(depth["bid"]), quantity=quantity, entry_fee=entry_fee)
            if touch is not None:
                return float(touch), float(depth["ts"]), OBSERVED_QUOTE_BASIS
        touch = _quote_net(entry, float(depth["bid"]), quantity=quantity, entry_fee=entry_fee)
        if touch is not None:
            ask_qty = float(quote.get("ask_qty") or float("nan"))
            bid_qty = float(depth.get("bid_qty") or float("nan"))
            aggregate_covers = math.isfinite(ask_qty) and math.isfinite(bid_qty) and ask_qty * entry >= HYPOTHETICAL_NOTIONAL and bid_qty >= quantity
            basis = CUMULATIVE_TOP5_BASIS if aggregate_covers else OBSERVED_QUOTE_BASIS
            return float(touch), float(depth["ts"]), basis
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


def entry_quote_time(signal_ts: float, evaluated_at: float | None, *, fresh_sec: float = 30.0) -> float:
    """Entry clock for a simulated round trip.

    An on-time evaluation keeps the signal close. A late evaluation cannot use
    an ask that was already gone before Mystic looked.
    """
    signal = float(signal_ts)
    evaluated = signal if evaluated_at is None else float(evaluated_at)
    if evaluated > signal + float(fresh_sec):
        return evaluated
    return signal


def _receipt_entry_time(signal: float, observed, priority=None) -> float:
    """New resolutions use the latest original observation/forecast receipt.

    The historical entry_quote_time helper remains unchanged for archived
    version reconstruction; no preexisting label is rewritten here.
    """
    clocks = [signal]
    for raw in (observed, priority):
        try:
            clock = float(raw)
        except (TypeError, ValueError, OverflowError):
            continue
        if math.isfinite(clock) and clock > 0:
            clocks.append(clock)
    return max(clocks)


def _priority_receipt(conn, opportunity, engine, signal):
    try:
        row = conn.execute(
            "SELECT recorded_at,forecasts_json FROM paper_entry_priority WHERE engine_id=? AND decision_at=?",
            (engine, signal),
        ).fetchone()
        if row is None:
            return None
        forecasts = json.loads(row[1])
        clock = float(row[0])
        meta = forecasts.get(opportunity) if isinstance(forecasts, dict) else None
        return clock if isinstance(meta, dict) and math.isfinite(clock) and clock >= signal else None
    except (sqlite3.Error, ValueError, TypeError, OverflowError):
        return None


def _new_receipt_provenance(net, basis, label, available, *, timing, observed, priority):
    def valid(raw):
        try:
            c = float(raw)
            return c if math.isfinite(c) and c > 0 else None
        except (TypeError, ValueError, OverflowError):
            return None

    timing = {k: (v if isinstance(v, (int, float)) and math.isfinite(v) else None) for k, v in timing.items()}
    return json.dumps(
        [
            {
                "version": EXECUTION_REVISION,
                "role": "current",
                "net_return": net,
                "price_basis": basis,
                "label_at": label,
                "available_at": available,
                "quote_clock": {"version": 1, "observed_at": valid(observed), "priority_recorded_at": valid(priority), **timing},
            },
            # New rows already use the evaluation receipt. Historical late-clock
            # correction must not replace this forecast-aware observation clock.
            {"version": EXECUTION_REVISION, "role": "evaluation_clock", "observed_at": valid(observed), "priority_recorded_at": valid(priority)},
        ],
        allow_nan=False,
    )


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
            decision_cols = {str(row[1]) for row in pconn.execute("PRAGMA table_info(paper_decisions)")}
            observed_sql = "d.observed_at" if "observed_at" in decision_cols else "NULL"
            pending_decs = pconn.execute(
                f"""
                SELECT opportunity, engine_id, symbol, setup, decision_at, observed_at, result FROM (
                    SELECT d.opportunity, d.engine_id, d.symbol, d.setup, d.decision_at, {observed_sql} AS observed_at, d.result
                    FROM paper_decisions d
                    LEFT JOIN paper_counterfactual_outcomes cf ON cf.opportunity = d.opportunity
                    WHERE d.result != 'PAPER_FILLED'
                      AND cf.opportunity IS NULL
                      AND d.decision_at <= ?
                    ORDER BY d.decision_at ASC
                    LIMIT ?
                )
                UNION
                SELECT opportunity, engine_id, symbol, setup, decision_at, observed_at, result FROM (
                    SELECT d.opportunity, d.engine_id, d.symbol, d.setup, d.decision_at, {observed_sql} AS observed_at, d.result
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
            _release_read(pconn)

            to_insert: list[tuple[Any, ...]] = []
            for drow in pending_decs:
                eng = str(drow["engine_id"] or "DAY_V2")
                h_sec = verified_horizon_seconds(eng)
                signal_ts = float(drow["decision_at"] or 0.0)
                try:
                    evaluated = drow["observed_at"]
                except (IndexError, KeyError):
                    evaluated = None
                priority = _priority_receipt(pconn, str(drow["opportunity"]), eng, signal_ts)
                dec_ts = _receipt_entry_time(signal_ts, evaluated, priority)
                if not math.isfinite(signal_ts) or signal_ts <= 0 or (dec_ts + h_sec + 60.0) > moment:
                    continue
                sym = str(drow["symbol"] or "")
                timing = {"entry_reference_at": dec_ts}
                marked = _hypothetical_outcome(
                    market_db_path,
                    symbol=sym,
                    decision_ts=dec_ts,
                    horizon_sec=h_sec,
                    before=moment,
                    timing=timing,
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
                        signal_ts,
                        int(h_sec),
                        float(label_ts),
                        float(cf_net),
                        basis_tag,
                        float(label_ts),
                        float(moment),
                        EXECUTION_REVISION,
                        _new_receipt_provenance(float(cf_net), basis_tag, float(label_ts), float(moment), timing=timing, observed=evaluated, priority=priority),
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
                            price_basis, label_at, available_at, execution_revision, learning_provenance_json,
                            original_net_return, original_price_basis, original_resolved_at, outcome_source
                        ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,'COUNTERFACTUAL_SIMULATED')
                        """,
                        to_insert,
                    )
                resolved_decisions = len(to_insert)

        # 3. Resolve matured `HOLD` bar observations
        pending_holds = pconn.execute(
            """
            SELECT hold_id, engine_id, symbol, bar_open_ts, ref_price, horizon_sec, evaluated_at FROM (
                SELECT hold_id, engine_id, symbol, bar_open_ts, ref_price, horizon_sec, evaluated_at
                FROM paper_hold_observations
                WHERE resolved_at IS NULL AND (bar_open_ts + 60 + horizon_sec) < ?
                ORDER BY bar_open_ts ASC
                LIMIT ?
            )
            UNION
            SELECT hold_id, engine_id, symbol, bar_open_ts, ref_price, horizon_sec, evaluated_at FROM (
                SELECT hold_id, engine_id, symbol, bar_open_ts, ref_price, horizon_sec, evaluated_at
                FROM paper_hold_observations
                WHERE resolved_at IS NULL AND (bar_open_ts + 60 + horizon_sec) < ?
                ORDER BY bar_open_ts DESC
                LIMIT ?
            )
            """,
            (moment, max(1, int(max_batch) // 2), moment, max(1, int(max_batch) // 2)),
        ).fetchall()
        _release_read(pconn)
        hold_updates: list[tuple[Any, ...]] = []
        for hrow in pending_holds:
            signal_ts = float(hrow["bar_open_ts"]) + 60.0
            try:
                evaluated = hrow["evaluated_at"]
            except (IndexError, KeyError):
                evaluated = None
            entry_ts = _receipt_entry_time(signal_ts, evaluated)
            if entry_ts + int(hrow["horizon_sec"]) + 60.0 > moment:
                continue
            timing = {"entry_reference_at": entry_ts}
            marked = _hypothetical_outcome(
                market_db_path,
                symbol=str(hrow["symbol"]),
                decision_ts=entry_ts,
                horizon_sec=int(hrow["horizon_sec"]),
                before=moment,
                timing=timing,
            )
            if marked is None:
                continue
            cf_net, label_ts, basis_tag = marked
            hold_updates.append(
                (
                    float(label_ts),
                    float(cf_net),
                    basis_tag,
                    float(label_ts),
                    float(moment),
                    EXECUTION_REVISION,
                    _new_receipt_provenance(float(cf_net), basis_tag, float(label_ts), float(moment), timing=timing, observed=evaluated, priority=None),
                    float(cf_net),
                    basis_tag,
                    float(label_ts),
                    str(hrow["hold_id"]),
                )
            )
        if hold_updates:
            with pconn:
                pconn.executemany(
                    """
                    UPDATE paper_hold_observations
                    SET resolved_at=?, counterfactual_net_return=?, price_basis=?, label_at=?, available_at=?, execution_revision=?, learning_provenance_json=?,
                        original_net_return=?, original_price_basis=?, original_resolved_at=?
                    WHERE hold_id=? AND resolved_at IS NULL
                    """,
                    hold_updates,
                )
            resolved_holds = len(hold_updates)
        with pconn:
            rebuild_counterfactual_targets(pconn, market_db_path, limit=max(1, int(max_batch)))
            reconcile_counterfactual_execution(pconn, market_db_path, limit=max(1, int(max_batch)), migrated_at=moment)
            stamp_learning_provenance(pconn, limit=max(1, int(max_batch)))
            correct_late_evaluation_evidence(pconn, market_db_path, limit=max(1, int(max_batch)), migrated_at=moment)
            record_stored_provenance(pconn, limit=max(1, int(max_batch)))
    except sqlite3.Error:
        pass
    finally:
        pconn.close()

    return {
        "resolved_decisions": resolved_decisions,
        "resolved_holds": resolved_holds,
        "backfilled_errors": backfilled_errors,
    }


def _release_read(conn: sqlite3.Connection) -> None:
    """End a deferred read so a slow market lookup does not block paper writes."""
    conn.commit()


def _evaluated_entry_ts(row: sqlite3.Row) -> float:
    signal = float(row["decision_at"])
    try:
        evaluated = row["evaluated_at"]
    except (IndexError, KeyError):
        evaluated = None
    return entry_quote_time(signal, None if evaluated is None else float(evaluated))


def _observation_select(conn: sqlite3.Connection, table: str) -> str:
    if table == "paper_hold_observations":
        return """
            SELECT hold_id, engine_id, symbol, bar_open_ts + 60.0 AS decision_at, evaluated_at,
                   horizon_sec, resolved_at, label_at, counterfactual_net_return, price_basis
            FROM paper_hold_observations
        """
    observed = "NULL"
    if conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='paper_decisions'").fetchone():
        columns = {str(item[1]) for item in conn.execute("PRAGMA table_info(paper_decisions)")}
        if "observed_at" in columns:
            observed = "(SELECT observed_at FROM paper_decisions d WHERE d.opportunity = paper_counterfactual_outcomes.opportunity)"
    return f"""
        SELECT opportunity, engine_id, symbol, decision_at, {observed} AS evaluated_at,
               horizon_sec, resolved_at, label_at, counterfactual_net_return, price_basis
        FROM paper_counterfactual_outcomes
    """


def rebuild_counterfactual_targets(conn: sqlite3.Connection, market_db_path: str, *, limit: int = 200) -> int:
    """Copy the stored target aside, then recompute it from a causal entry.

    Rows already preserved are left unchanged. Paper cash and fills are not touched.
    A late evaluation is repriced at the evaluation clock, not the earlier signal close.
    """
    ensure_counterfactual_tables(conn)
    conn.row_factory = sqlite3.Row
    updated = 0
    specs = (
        (
            "paper_counterfactual_outcomes",
            "opportunity",
            f"""
            {_observation_select(conn, "paper_counterfactual_outcomes")}
            WHERE original_net_return IS NULL
            ORDER BY decision_at ASC
            LIMIT ?
            """,
        ),
        (
            "paper_hold_observations",
            "hold_id",
            f"""
            {_observation_select(conn, "paper_hold_observations")}
            WHERE resolved_at IS NOT NULL AND original_net_return IS NULL
            ORDER BY decision_at ASC
            LIMIT ?
            """,
        ),
    )
    for table, key_name, query in specs:
        rows = conn.execute(query, (int(limit),)).fetchall()
        _release_read(conn)
        for row in rows:
            decision_ts = _evaluated_entry_ts(row)
            marked = _hypothetical_outcome(
                market_db_path,
                symbol=str(row["symbol"]),
                decision_ts=decision_ts,
                horizon_sec=int(row["horizon_sec"]),
                before=decision_ts + int(row["horizon_sec"]) + 120.0,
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
                _release_read(conn)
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
            _release_read(conn)
            updated += 1
    return updated


def reconcile_counterfactual_execution(
    conn: sqlite3.Connection,
    market_db_path: str,
    *,
    limit: int = 200,
    migrated_at: float | None = None,
) -> int:
    """Recompute return, basis, and label together. Keep the earlier record.

    ``label_at`` is the market observation. ``available_at`` is the resolver or
    migration clock, when the learner received the record. Original provenance
    is left in place. The values being replaced are copied into ``prior_*`` once.
    """
    ensure_counterfactual_tables(conn)
    conn.row_factory = sqlite3.Row
    moment = float(time.time() if migrated_at is None else migrated_at)
    updated = 0
    specs = (
        (
            "paper_counterfactual_outcomes",
            "opportunity",
            f"""
            {_observation_select(conn, "paper_counterfactual_outcomes")}
            WHERE COALESCE(execution_revision, 0) < ?
            ORDER BY decision_at ASC
            LIMIT ?
            """,
        ),
        (
            "paper_hold_observations",
            "hold_id",
            f"""
            {_observation_select(conn, "paper_hold_observations")}
            WHERE resolved_at IS NOT NULL AND COALESCE(execution_revision, 0) < ?
            ORDER BY decision_at ASC
            LIMIT ?
            """,
        ),
    )
    for table, key_name, query in specs:
        rows = conn.execute(query, (EXECUTION_REVISION, int(limit))).fetchall()
        _release_read(conn)
        for row in rows:
            decision_ts = _evaluated_entry_ts(row)
            marked = _hypothetical_outcome(
                market_db_path,
                symbol=str(row["symbol"]),
                decision_ts=decision_ts,
                horizon_sec=int(row["horizon_sec"]),
                before=decision_ts + int(row["horizon_sec"]) + 120.0,
            )
            observed = float(row["label_at"]) if row["label_at"] is not None else float(row["resolved_at"])
            if marked is None:
                net = row["counterfactual_net_return"]
                label = observed
                basis = row["price_basis"] or "preserved_unrebuilt"
            else:
                net, label, basis = marked
            available = moment
            existing_prov = conn.execute(
                f"SELECT learning_provenance_json FROM {table} WHERE {key_name}=?",
                (row[key_name],),
            ).fetchone()
            provenance = None
            if existing_prov and existing_prov[0]:
                try:
                    history = json.loads(existing_prov[0])
                except json.JSONDecodeError:
                    history = []
                if not isinstance(history, list):
                    history = []
                history.append(
                    {
                        "version": EXECUTION_REVISION,
                        "role": "reconciled",
                        "net_return": net,
                        "price_basis": basis,
                        "label_at": float(label),
                        "available_at": available,
                    }
                )
                provenance = json.dumps(history)
            conn.execute(
                f"""
                UPDATE {table}
                SET prior_net_return=COALESCE(prior_net_return, ?),
                    prior_price_basis=COALESCE(prior_price_basis, ?),
                    prior_label_at=COALESCE(prior_label_at, ?),
                    counterfactual_net_return=?,
                    price_basis=?,
                    label_at=?,
                    available_at=?,
                    execution_revision=?,
                    learning_provenance_json=COALESCE(?, learning_provenance_json)
                WHERE {key_name}=? AND COALESCE(execution_revision, 0) < ?
                """,
                (
                    row["counterfactual_net_return"],
                    row["price_basis"],
                    observed,
                    net,
                    basis,
                    float(label),
                    available,
                    EXECUTION_REVISION,
                    provenance,
                    row[key_name],
                    EXECUTION_REVISION,
                ),
            )
            _release_read(conn)
            updated += 1
    return updated


def _same_recorded(left, right) -> bool:
    if left is None or right is None:
        return left is None and right is None
    try:
        return math.isclose(float(left), float(right), rel_tol=0.0, abs_tol=1e-12)
    except (TypeError, ValueError):
        return left == right


def _provenance_entries(raw: str | None) -> list:
    if not raw:
        return []
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        return []
    return parsed if isinstance(parsed, list) else []


def _append_provenance(conn: sqlite3.Connection, table: str, key_name: str, key, entry: dict) -> None:
    current = conn.execute(f"SELECT learning_provenance_json FROM {table} WHERE {key_name}=?", (key,)).fetchone()
    history = _provenance_entries(None if current is None else current[0])
    history.append(entry)
    conn.execute(f"UPDATE {table} SET learning_provenance_json=? WHERE {key_name}=?", (json.dumps(history), key))


def record_stored_provenance(conn: sqlite3.Connection, *, limit: int = 200) -> int:
    """Append the stored outcome when provenance still describes an older value.

    The outcome, label clock, and availability time are not changed.
    """
    ensure_counterfactual_tables(conn)
    conn.row_factory = sqlite3.Row
    updated = 0
    specs = (
        (
            "paper_counterfactual_outcomes",
            "opportunity",
            """
            SELECT opportunity, counterfactual_net_return, price_basis, label_at, available_at, learning_provenance_json
            FROM paper_counterfactual_outcomes
            WHERE learning_provenance_json IS NOT NULL
            ORDER BY decision_at ASC
            """,
        ),
        (
            "paper_hold_observations",
            "hold_id",
            """
            SELECT hold_id, counterfactual_net_return, price_basis, label_at, available_at, learning_provenance_json
            FROM paper_hold_observations
            WHERE resolved_at IS NOT NULL AND learning_provenance_json IS NOT NULL
            ORDER BY bar_open_ts ASC
            """,
        ),
    )
    for table, key_name, query in specs:
        for row in conn.execute(query).fetchall():
            history = _provenance_entries(row["learning_provenance_json"])
            current = next((item for item in reversed(history) if item.get("role") == "current"), None)
            if current is None:
                continue
            nets_match = _same_recorded(current.get("net_return"), row["counterfactual_net_return"])
            clocks_match = _same_recorded(current.get("available_at"), row["available_at"])
            if nets_match and current.get("price_basis") == row["price_basis"] and clocks_match:
                continue
            _append_provenance(
                conn,
                table,
                key_name,
                row[key_name],
                {
                    "version": len(history),
                    "role": "current",
                    "net_return": row["counterfactual_net_return"],
                    "price_basis": row["price_basis"],
                    "label_at": row["label_at"],
                    "available_at": row["available_at"],
                },
            )
            updated += 1
            if updated >= int(limit):
                return updated
    return updated


LATE_WITHOUT_ENTRY_QUOTE = "late_evaluation_without_entry_quote"


def correct_late_evaluation_evidence(conn: sqlite3.Connection, market_db_path: str, *, limit: int = 40, migrated_at: float | None = None) -> int:
    """Move a preserved late evaluation onto the evaluation clock.

    The original observation stays. A missing evaluation-time book is not
    replaced with an invented price; that row stops being executable evidence.
    ``available_at`` becomes this correction, so earlier decisions cannot see it.
    """
    ensure_counterfactual_tables(conn)
    conn.row_factory = sqlite3.Row
    moment = float(time.time() if migrated_at is None else migrated_at)
    updated = 0
    decision_clock = "NULL"
    if conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='paper_decisions'").fetchone():
        columns = {str(item[1]) for item in conn.execute("PRAGMA table_info(paper_decisions)")}
        if "observed_at" in columns:
            decision_clock = "(SELECT observed_at FROM paper_decisions d WHERE d.opportunity = paper_counterfactual_outcomes.opportunity)"
    jobs = (
        (
            "paper_counterfactual_outcomes",
            "opportunity",
            f"""
            SELECT opportunity, symbol, decision_at AS signal_ts, {decision_clock} AS evaluated_at,
                   horizon_sec, counterfactual_net_return, price_basis, label_at, available_at
            FROM paper_counterfactual_outcomes
            WHERE price_basis=? AND {decision_clock} > decision_at + 30
              AND ifnull(learning_provenance_json, '') NOT LIKE '%"role": "evaluation_clock"%'
            ORDER BY decision_at ASC
            LIMIT ?
            """,
        ),
        (
            "paper_hold_observations",
            "hold_id",
            """
            SELECT hold_id, symbol, bar_open_ts + 60.0 AS signal_ts, evaluated_at,
                   horizon_sec, counterfactual_net_return, price_basis, label_at, available_at
            FROM paper_hold_observations
            WHERE price_basis=? AND evaluated_at IS NOT NULL AND evaluated_at > bar_open_ts + 90
              AND ifnull(learning_provenance_json, '') NOT LIKE '%"role": "evaluation_clock"%'
            ORDER BY bar_open_ts ASC
            LIMIT ?
            """,
        ),
    )
    for table, key_name, query in jobs:
        rows = conn.execute(query, (SIZE_EXECUTABLE_BASIS, int(limit))).fetchall()
        _release_read(conn)
        for row in rows:
            signal = float(row["signal_ts"])
            evaluated = row["evaluated_at"]
            if evaluated is None:
                continue
            entry_ts = entry_quote_time(signal, float(evaluated))
            if entry_ts <= signal + 30.0:
                continue
            horizon = int(row["horizon_sec"])
            late = _hypothetical_outcome(
                market_db_path,
                symbol=str(row["symbol"]),
                decision_ts=entry_ts,
                horizon_sec=horizon,
                before=entry_ts + horizon + 120.0,
            )
            stored = row["counterfactual_net_return"]
            if late is not None and late[2] == SIZE_EXECUTABLE_BASIS and stored is not None and math.isclose(float(stored), float(late[0]), abs_tol=1e-6):
                _append_provenance(
                    conn,
                    table,
                    key_name,
                    row[key_name],
                    {
                        "version": "evaluation_clock",
                        "role": "evaluation_clock",
                        "net_return": stored,
                        "price_basis": row["price_basis"],
                        "label_at": row["label_at"],
                        "available_at": row["available_at"],
                    },
                )
                _release_read(conn)
                continue
            if late is not None and late[2] == SIZE_EXECUTABLE_BASIS:
                net, label, basis = float(late[0]), float(late[1]), late[2]
            else:
                net, label, basis = stored, None, LATE_WITHOUT_ENTRY_QUOTE
            conn.execute(
                f"""
                UPDATE {table}
                SET prior_net_return=COALESCE(prior_net_return, ?),
                    prior_price_basis=COALESCE(prior_price_basis, ?),
                    prior_label_at=COALESCE(prior_label_at, label_at),
                    counterfactual_net_return=?,
                    price_basis=?,
                    label_at=COALESCE(?, label_at),
                    available_at=?
                WHERE {key_name}=? AND price_basis=?
                """,
                (stored, row["price_basis"], net, basis, label, moment, row[key_name], SIZE_EXECUTABLE_BASIS),
            )
            _append_provenance(
                conn,
                table,
                key_name,
                row[key_name],
                {
                    "version": "evaluation_clock",
                    "role": "evaluation_clock",
                    "net_return": net,
                    "price_basis": basis,
                    "label_at": label if label is not None else row["label_at"],
                    "available_at": moment,
                },
            )
            _release_read(conn)
            updated += 1
    return updated


def stamp_learning_provenance(conn: sqlite3.Connection, *, limit: int = 200) -> int:
    """Record original, prior, and current values once. Does not change the outcome."""
    ensure_counterfactual_tables(conn)
    conn.row_factory = sqlite3.Row
    updated = 0
    specs = (
        (
            "paper_counterfactual_outcomes",
            "opportunity",
            """
            SELECT opportunity, original_net_return, original_price_basis, original_resolved_at,
                   prior_net_return, prior_price_basis, prior_label_at,
                   counterfactual_net_return, price_basis, label_at, available_at, execution_revision
            FROM paper_counterfactual_outcomes
            WHERE learning_provenance_json IS NULL
            ORDER BY decision_at ASC
            LIMIT ?
            """,
        ),
        (
            "paper_hold_observations",
            "hold_id",
            """
            SELECT hold_id, original_net_return, original_price_basis, original_resolved_at,
                   prior_net_return, prior_price_basis, prior_label_at,
                   counterfactual_net_return, price_basis, label_at, available_at, execution_revision
            FROM paper_hold_observations
            WHERE resolved_at IS NOT NULL AND learning_provenance_json IS NULL
            ORDER BY bar_open_ts ASC
            LIMIT ?
            """,
        ),
    )
    for table, key_name, query in specs:
        rows = conn.execute(query, (int(limit),)).fetchall()
        for row in rows:
            versions = []
            if row["original_net_return"] is not None or row["original_price_basis"] is not None:
                versions.append(
                    {
                        "version": 0,
                        "role": "original",
                        "net_return": row["original_net_return"],
                        "price_basis": row["original_price_basis"],
                        "clock": row["original_resolved_at"],
                    }
                )
            if row["prior_net_return"] is not None or row["prior_price_basis"] is not None:
                versions.append(
                    {
                        "version": 1,
                        "role": "prior",
                        "net_return": row["prior_net_return"],
                        "price_basis": row["prior_price_basis"],
                        "clock": row["prior_label_at"],
                    }
                )
            versions.append(
                {
                    "version": int(row["execution_revision"] or 0),
                    "role": "current",
                    "net_return": row["counterfactual_net_return"],
                    "price_basis": row["price_basis"],
                    "label_at": row["label_at"],
                    "available_at": row["available_at"],
                }
            )
            conn.execute(
                f"UPDATE {table} SET learning_provenance_json=? WHERE {key_name}=? AND learning_provenance_json IS NULL",
                (json.dumps(versions), row[key_name]),
            )
            updated += 1
    return updated


def stamp_counterfactual_availability(conn: sqlite3.Connection, market_db_path: str, *, limit: int = 200) -> int:
    """Compatibility wrapper. The consistent recompute is ``reconcile_counterfactual_execution``."""
    return reconcile_counterfactual_execution(conn, market_db_path, limit=limit)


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
        "learning_clock": "available_at",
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
            meta["paired_error_samples"] = len(ferrs)
            if len(ferrs) >= 3:
                mean_err = sum(ferrs) / len(ferrs)
                meta["mean_forecast_error"] = round(mean_err, 6)
                shrink = len(ferrs) / (len(ferrs) + 8.0)
                confirmed_component = 0.35 * shrink * mean_err

        clock = "available_at"
        fresh = "available_at IS NOT NULL AND (label_at IS NULL OR available_at > label_at)"
        if "paper_counterfactual_outcomes" in tables:
            cf_rows = conn.execute(
                f"""
                SELECT counterfactual_net_return FROM paper_counterfactual_outcomes
                WHERE engine_id=? AND setup=? AND symbol=? AND {clock} < ?
                  AND {fresh}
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
                  AND {fresh}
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
