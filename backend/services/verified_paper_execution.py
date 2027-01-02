"""Verified-alpha decision engine. Paper simulates fills. Live uses the same decisions and sends the exchange order only when live flags are armed."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import math
import os
import sqlite3
import time
from contextlib import closing
from contextvars import ContextVar
from datetime import datetime, timezone
from decimal import ROUND_FLOOR, Decimal
from pathlib import Path
from statistics import median
from types import SimpleNamespace

from backend.config.protected_execution import ORDERBOOK_MISSING, ORDERBOOK_STALE, PROTECTED_LIMIT_ALLOW_PARTIAL
from backend.config.trading_economics import taker_fee_for
from backend.config.trading_mode import TradingMode, TradingModeError, resolve_trading_mode
from backend.services.circuit_breaker_service import read_persisted_entry_control
from backend.services.day_v2.live_exit_evaluator import evaluate_day_v2_exit
from backend.services.day_v2.ranking import clamp_to_sleeve
from backend.services.execution_adapter import PaperExecutionAdapter
from backend.services.paper_learning_contract import (
    BTC_PAPER_EXIT_SETUP,
    FORECAST_SPEC,
    MTF_CONTEXT_SCALES,
    PAPER_POSTERIOR,
    PAPER_SERIES,
    canonical_prediction_id,
    venue_step_size,
)
from backend.services.protected_limit_execution import FRESHNESS_FRESH, _fetch_order_book, assess_book_freshness, run_protected_preflight
from backend.services.scalp_v2.executable_edge import edge_at_order_boundary, tape_ask_floor
from backend.services.scalp_v2.exit_evaluator import evaluate_scalp_v2_exit
from backend.services.two_engine_capital import compute_snapshot, scalp_order_notional
from backend.services.verified_alpha_signals import (
    VERIFIED_MAX_CONCURRENT_PER_ENGINE,
    _parse_ts_epoch,
    evaluate_day_verified_signals,
    evaluate_paper_btc_signals,
    evaluate_scalp_scan,
    evaluate_scalp_verified_signals,
    is_symbol_on_verified_cooldown,
    verified_alpha_only_enabled,
    verified_scalp_executable_edge,
)

DAY = "DAY_V2"
SCALP = "SCALP_V2"
logger = logging.getLogger(__name__)
_TRANSIENT_ENTRY_RESULTS = frozenset(
    {
        ORDERBOOK_MISSING,
        ORDERBOOK_STALE,
        "STALE_ASK_OR_MISSING_FILTERS",
        "NO_FRESH_ARRIVAL_BOOK",
        "NO_ARRIVAL_BOOK_ID",
    }
)


def _entry_decision_seals_opportunity(result: str | None, prior_decision_at=None, current_decision_at=None) -> bool:
    """A fill permanently consumes an opportunity. A non-fill seals only this 15m bucket.

    DAY structure IDs are symbol+setup+anchor, so the same setup can reappear on a
    later 15m close. Cooldown, capacity, and other non-fill decisions stay retryable
    after that later close. Repeats of the same 15m bucket on later minutes stay sealed.
    """
    if str(result or "") == "PAPER_FILLED":
        return True
    if prior_decision_at is None or current_decision_at is None:
        return False
    try:
        return int(float(prior_decision_at) // 900) == int(float(current_decision_at) // 900)
    except (TypeError, ValueError):
        return False


_DEFAULT_LEARNING_DB = "/home/mystic/mystic_research/prediction_ledger.adaptive.db"
SCHEMA = """
CREATE TABLE IF NOT EXISTS paper_account(id INTEGER PRIMARY KEY CHECK(id=1), principal REAL, cash REAL, high REAL, started REAL, heartbeat REAL, last_bar INTEGER);
CREATE TABLE IF NOT EXISTS paper_positions(
    engine_id TEXT, symbol TEXT, setup TEXT, opportunity TEXT UNIQUE, opened REAL, quantity REAL, entry_price REAL,
    remaining_entry_fee REAL, mark REAL, low REAL, dust INTEGER DEFAULT 0, exit_reason TEXT,
    PRIMARY KEY(engine_id, symbol, opportunity)
);
CREATE TABLE IF NOT EXISTS paper_trades(
    id INTEGER PRIMARY KEY, engine_id TEXT, symbol TEXT, setup TEXT, side TEXT, quantity REAL, price REAL, fee REAL,
    timestamp TEXT, submitted REAL, filled REAL, opportunity TEXT, exit_reason TEXT, pnl REAL,
    counts_toward_realized INTEGER DEFAULT 1, is_synthetic INTEGER DEFAULT 0, mode TEXT DEFAULT 'paper',
    code_sha TEXT
);
CREATE TABLE IF NOT EXISTS paper_code_epochs(
    code_sha TEXT PRIMARY KEY, started_at REAL NOT NULL, recorded_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_verified_paper_trades_opportunity_side ON paper_trades(opportunity,side);
CREATE INDEX IF NOT EXISTS idx_verified_paper_trades_engine_id ON paper_trades(engine_id,id);
CREATE INDEX IF NOT EXISTS idx_verified_paper_trades_side_filled ON paper_trades(side,filled);
CREATE TABLE IF NOT EXISTS paper_decisions(
    opportunity TEXT PRIMARY KEY, engine_id TEXT, symbol TEXT, setup TEXT, decision_at REAL, observed_at REAL, result TEXT
);
CREATE TABLE IF NOT EXISTS paper_entry_priority(
    engine_id TEXT NOT NULL, decision_at INTEGER NOT NULL, recorded_at REAL NOT NULL, policy TEXT NOT NULL,
    structural_json TEXT NOT NULL, chosen_json TEXT NOT NULL, forecasts_json TEXT NOT NULL,
    PRIMARY KEY(engine_id,decision_at)
);
CREATE TABLE IF NOT EXISTS paper_engine_scans(
    engine_id TEXT NOT NULL,
    bar_open INTEGER NOT NULL,
    evaluated_at REAL NOT NULL,
    reason TEXT NOT NULL,
    qualified_json TEXT NOT NULL,
    evidence_json TEXT NOT NULL,
    PRIMARY KEY(engine_id, bar_open)
);
CREATE TABLE IF NOT EXISTS paper_execution_chain(
    opportunity TEXT PRIMARY KEY,
    prediction_id TEXT NOT NULL,
    decision_id TEXT NOT NULL,
    engine_id TEXT NOT NULL,
    strategy TEXT NOT NULL,
    symbol TEXT NOT NULL,
    setup TEXT NOT NULL,
    decision_at INTEGER NOT NULL,
    sealed_forecast_at REAL,
    model_digest TEXT,
    decision_result TEXT NOT NULL,
    entry_order_id TEXT,
    entry_fill_id INTEGER,
    exit_order_ids_json TEXT NOT NULL DEFAULT '[]',
    exit_fill_ids_json TEXT NOT NULL DEFAULT '[]',
    chain_status TEXT NOT NULL,
    closed_at REAL,
    learning_id TEXT,
    entry_context_json TEXT
);
"""


def _flag_on(name: str) -> bool:
    return os.getenv(name, "").strip().lower() in {"true", "1", "yes", "on"}


def _flag_off(name: str) -> bool:
    return os.getenv(name, "").strip().lower() in {"", "false", "0", "no", "off"}


def _learning_mode() -> TradingMode:
    try:
        return resolve_trading_mode()
    except TradingModeError:
        return TradingMode.PAPER


def decision_engine_enabled() -> bool:
    """Same verified decision engine for paper and live. Execution mode is separate."""
    if os.getenv("MYSTIC_VERIFIED_PAPER_ENABLED", "").lower() not in {"true", "1"}:
        return False
    return verified_alpha_only_enabled()


def live_orders_allowed(engine: str | None = None) -> bool:
    """Exchange orders stay off unless live mode and the matching live flags are armed."""
    try:
        mode = resolve_trading_mode()
    except TradingModeError:
        return False
    if mode is not TradingMode.LIVE:
        return False
    if not (_flag_on("LIVE_EXECUTION") and _flag_on("LIVE_TRADES_ALLOWED") and _flag_on("FULL_LIVE_CONFIRMED")):
        return False
    if str(engine or "").upper() == "SCALP_V2":
        return _flag_on("SCALP_LIVE") and _flag_on("SCALP_LIVE_ARMED")
    return True


def enabled() -> bool:
    """Paper-ledger authority for the dashboard. Live mode does not use this book."""
    if not decision_engine_enabled():
        return False
    try:
        mode = resolve_trading_mode()
    except TradingModeError:
        return False
    return mode is TradingMode.PAPER and all(_flag_off(k) for k in ("LIVE_EXECUTION", "LIVE_TRADES_ALLOWED", "FULL_LIVE_CONFIRMED", "SCALP_LIVE", "SCALP_LIVE_ARMED"))


def ledger_path(market_path) -> Path:
    return Path(market_path).resolve().with_name("verified_paper_execution.db")


def _connect(path, *, read_only=False):
    conn = sqlite3.connect(f"{path.as_uri()}?mode=ro" if read_only else path, uri=read_only, timeout=5)
    conn.row_factory = sqlite3.Row
    if not read_only:
        conn.execute("PRAGMA synchronous=FULL")
    return closing(conn)


def _write_once(path, fn, timeout):
    conn = sqlite3.connect(path, timeout=timeout)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("PRAGMA synchronous=FULL")
        with conn:
            conn.execute("BEGIN IMMEDIATE")
            return fn(conn)
    finally:
        conn.close()


async def _paper_transaction(path, fn, *, timeout=0.2, attempts=3):
    """Run one ledger transaction off the event loop.

    A locked file fails quickly and yields between attempts, so one position
    cannot freeze the portfolio loop or the positions behind it.
    """
    delay = 0.02
    for attempt in range(attempts):
        try:
            # A cancelled coroutine must not release its account lock while a
            # worker still owns an in-flight ledger transaction.
            writer = asyncio.create_task(asyncio.to_thread(_write_once, path, fn, timeout))
            try:
                return await asyncio.shield(writer)
            except asyncio.CancelledError:
                try:
                    await writer
                except Exception:
                    logger.warning("PAPER_TRANSACTION_CANCELLED_WRITE_FAILED", exc_info=True)
                raise
        except sqlite3.OperationalError as exc:
            if "locked" not in str(exc).lower() or attempt == attempts - 1:
                raise
            await asyncio.sleep(delay)
            delay *= 2
    return None


def _iso(ts):
    return datetime.fromtimestamp(ts, timezone.utc).isoformat()


def _valid_amount(qty, price, filters):
    return qty > 0 and price > 0 and qty >= filters.min_qty and qty * price >= filters.min_notional


def _floor(qty, step):
    if not (math.isfinite(qty) and math.isfinite(step)) or qty <= 0:
        return 0.0
    if step <= 0:
        return float(qty)
    try:
        q = Decimal(str(qty))
        s = Decimal(str(step))
        if s <= 0:
            return float(qty)
        # Compensate IEEE-754 multi-level sum ULP drift (e.g. 114.19999999999999 / 0.1)
        # while strictly flooring any genuine sub-step fraction.
        n = (q / s + Decimal("1e-9")).quantize(Decimal("1"), rounding=ROUND_FLOOR)
        return float(n * s)
    except Exception:
        from backend.services.portfolio_engine import PortfolioEngine

        return PortfolioEngine._floor_to_step(None, qty, step)


def _book_liquidity(levels) -> float | None:
    """Sum the visible size on the first five book levels. None when the book has no size."""
    total = 0.0
    seen = 0
    for level in list(levels or [])[:5]:
        try:
            qty = float(level[1])
        except (TypeError, ValueError, IndexError):
            continue
        if qty > 0 and math.isfinite(qty):
            total += qty
            seen += 1
    return total if seen else None


def _depth_fill(levels, qty, limit, filters, used, *, buy):
    """Walk only executable levels; account for already consumed displayed size."""
    takes = []
    taken_total = 0.0
    for price, size in levels:
        if not (math.isfinite(price) and math.isfinite(size) and price > 0 and size > 0):
            continue
        if (buy and price > limit) or (not buy and price < limit):
            break
        remaining = max(0.0, qty - taken_total)
        take = min(remaining, max(0.0, size - used.get(price, 0.0)))
        if take:
            takes.append((price, take))
            taken_total += take
        if qty - taken_total <= 1e-12:
            break
    executed = _floor(min(qty, taken_total), filters.step_size)
    if not executed or (buy and not PROTECTED_LIMIT_ALLOW_PARTIAL and executed < qty - 1e-12):
        return None
    left = executed
    gross = 0.0
    allocated = []
    for price, size in takes:
        n = min(left, size)
        if not n:
            break
        gross += n * price
        left -= n
        allocated.append((price, n))
    return (executed, gross / executed, allocated) if _valid_amount(executed, gross / executed, filters) else None


def _prior_venue_latency(market_path):
    now = time.time()
    latencies = {"BUY": [], "SELL": []}
    with _connect(Path(market_path).resolve(), read_only=True) as db:
        if not db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='live_exchange_fills'").fetchone():
            return {}
        for r in db.execute("""
            SELECT side,event_ts_submitted,event_ts_exchange,event_ts_recorded
            FROM live_exchange_fills WHERE executed_qty>0 AND event_ts_submitted IS NOT NULL ORDER BY id DESC LIMIT 1000
        """):
            side = r[0]
            submit, fill, ready = map(_parse_ts_epoch, r[1:])
            if side in latencies and 0 < submit <= fill <= ready < now:
                latencies[side].append(fill - submit)
    return {side: median(samples) for side, samples in latencies.items() if samples}


_AUTOMATIC_ENTRY_PAUSES = frozenset(
    {
        "CIRCUIT_BREAKER:DAILY_LOSS_FREEZE",
        "CIRCUIT_BREAKER:EQUITY_CIRCUIT_BREAKER",
        "CIRCUIT_BREAKER:ACCOUNT_FAILSAFE",
    }
)


def _operator_blocks(market_path):
    """An explicit operator stop suspends paper entries. Financial breakers do not."""
    try:
        controls = read_persisted_entry_control(str(market_path))
    except (OSError, sqlite3.Error, TypeError, ValueError):
        return False
    if controls.get("read_failed"):
        return False
    reason = str(controls.get("requested_kill_reason") or "")
    head = reason.partition(" ")[0]
    mode = str(controls.get("requested_kill_mode") or "RESUME")
    if mode == "RESUME":
        return False
    if mode == "PAUSE_BUYS" and (head in _AUTOMATIC_ENTRY_PAUSES or str(controls.get("pause_reason") or "") == "circuit_breaker_active"):
        return False
    return mode in {"PAUSE_BUYS", "PAUSE_ALL", "PAUSE_ALL_ENTRIES"}


def _lookup_sealed_forecast(path: Path, strategy: str | None, symbol: str, decision: int) -> tuple[float | None, str | None, dict | None]:
    """Nonblocking read of pre-decision sealed forecast metadata for identity tracing."""
    if not strategy or not path.is_file():
        return None, None, None
    base = symbol.upper().replace("/", "").replace("-", "").removesuffix("USDT")
    try:
        with closing(sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True, timeout=0)) as db:
            row = db.execute(
                """
                SELECT observed_committed_at, model_json, model_digest FROM adaptive_predecision
                WHERE specification=? AND strategy=? AND symbol=? AND decision_at=?
                  AND features_closed_at=decision_at-60 AND calculated_at>=features_closed_at
                  AND calculated_at<=observed_committed_at AND observed_committed_at<decision_at
                """,
                (FORECAST_SPEC, strategy, base, int(decision)),
            ).fetchone()
            if row is None or not row[2]:
                return None, None, None
            parsed = json.loads(row[1]) if row[1] else {}
            return float(row[0]), str(row[2]), parsed if isinstance(parsed, dict) else {}
    except (sqlite3.Error, TypeError, ValueError):
        return None, None, None


def _causal_mtf_dict_from_vec(sym_mtf: dict | None) -> tuple[dict, float]:
    if not isinstance(sym_mtf, dict):
        return {}, 0.0
    vec = sym_mtf.get("vector")
    rs1 = float(vec[0]) if isinstance(vec, (list, tuple)) and len(vec) >= 8 else 0.0
    rs4 = float(vec[1]) if isinstance(vec, (list, tuple)) and len(vec) >= 8 else 0.0
    rs24 = float(vec[2]) if isinstance(vec, (list, tuple)) and len(vec) >= 8 else 0.0
    htf = float(sym_mtf.get("htf_trend_score") or (vec[3] if isinstance(vec, (list, tuple)) and len(vec) >= 8 else 0.0))
    eff4 = float(sym_mtf.get("trend_efficiency_4h") or (vec[4] if isinstance(vec, (list, tuple)) and len(vec) >= 8 else 0.0))
    bsell = float(sym_mtf.get("broad_selling_pressure") if sym_mtf.get("broad_selling_pressure") is not None else ((vec[5] + 0.5) if isinstance(vec, (list, tuple)) and len(vec) >= 8 else 0.35))
    wick = float(vec[6]) if isinstance(vec, (list, tuple)) and len(vec) >= 8 else 0.0
    raw_delta = (
        max(-0.015, min(0.015, rs1 * 1.5))
        + max(-0.012, min(0.012, rs4 * 0.9))
        + max(-0.012, min(0.012, htf * 0.015))
        + max(-0.008, min(0.008, eff4 * 0.010))
        + max(-0.006, min(0.006, wick * 0.010))
        - max(0.0, bsell - 0.45) * 0.015
    )
    live_delta = round(max(-0.06, min(0.06, raw_delta)), 4)
    ctx = {
        "mtf_state": sym_mtf.get("mtf_state") or "consolidation",
        "relative_state": sym_mtf.get("relative_state") or "inline",
        "continuation_state": sym_mtf.get("continuation_state") or "neutral",
        "rs_short_1h": rs1,
        "rs_medium_4h": rs4,
        "rs_long_24h": rs24,
        "htf_trend_score": htf,
        "broad_selling_pressure": bsell,
        "trend_efficiency_4h": eff4,
        "live_context_adjustment": live_delta,
    }
    return ctx, round(max(-0.009, min(0.009, live_delta * 0.15)), 6)


def _resolve_causal_mtf_context(
    symbol: str,
    decision: int,
    *,
    sealed_mtf: dict | None = None,
    market_mtf_map: dict[str, dict] | None = None,
) -> tuple[dict, float]:
    """Return `(context_dict, mtf_expected_net_adj)` strictly causal at `decision` (`t <= decision`)."""
    try:
        from backend.services.market_role_intelligence import fetch_role_context_dict_from_redis, get_cached_role_context

        rctx = fetch_role_context_dict_from_redis(symbol)
        if rctx is None:
            cached = get_cached_role_context(symbol)
            if cached is not None:
                rctx = cached.to_dict()
        if isinstance(rctx, dict):
            comp_at = float(rctx.get("computed_at") or 0.0)
            if 0.0 < comp_at <= float(decision) and (float(decision) - comp_at) <= 300.0:
                live_delta = float(rctx.get("live_context_adjustment") or 0.0)
                return rctx, round(max(-0.009, min(0.009, live_delta * 0.15)), 6)
    except Exception:
        pass
    if isinstance(sealed_mtf, dict) and sealed_mtf:
        return _causal_mtf_dict_from_vec(sealed_mtf)
    base = symbol.upper().replace("/", "").replace("-", "").removesuffix("USDT")
    if isinstance(market_mtf_map, dict) and base in market_mtf_map:
        return _causal_mtf_dict_from_vec(market_mtf_map[base])
    return {}, 0.0


def current_paper_code_sha() -> str:
    from backend.services.strategy_version import current_code_sha

    return str(current_code_sha() or "unknown")[:40]


def _ensure_code_epoch(db) -> str:
    """Open a fresh reading epoch when the running code SHA changes.

    Prior fills stay on the ledger for cash and accounting. They are not
    stamped with the new SHA, so they cannot be read as current-code results.
    """
    sha = current_paper_code_sha()
    cols = {r[1] for r in db.execute("PRAGMA table_info(paper_trades)")}
    if "code_sha" not in cols:
        db.execute("ALTER TABLE paper_trades ADD COLUMN code_sha TEXT")
    db.execute(
        """
        CREATE TABLE IF NOT EXISTS paper_code_epochs(
            code_sha TEXT PRIMARY KEY, started_at REAL NOT NULL, recorded_at TEXT NOT NULL
        )
        """
    )
    now = time.time()
    db.execute(
        "INSERT OR IGNORE INTO paper_code_epochs(code_sha, started_at, recorded_at) VALUES (?,?,?)",
        (sha, now, _iso(now)),
    )
    return sha


def _trade_code_sha(db) -> str:
    cols = {r[1] for r in db.execute("PRAGMA table_info(paper_trades)")}
    if "code_sha" not in cols:
        return ""
    return current_paper_code_sha()


def _entry_vector(raw, keys):
    """A partial or damaged receipt must never become a zero-filled training vector."""
    if not isinstance(raw, dict):
        return None
    try:
        values = tuple(float(raw[k]) for k in keys)
    except (KeyError, ValueError, TypeError, OverflowError):
        return None
    return values if all(math.isfinite(x) for x in values) else None


def _entry_receipts(db, before, sha):
    # Use only feature snapshots recorded with the original priority, before
    # the first BUY. Later training-row repairs cannot alter these inputs.
    try:
        rows = db.execute(
            """
            SELECT c.opportunity,c.engine_id,c.symbol,c.model_digest,c.prediction_id,
                   p.forecasts_json
            FROM paper_execution_chain c
            JOIN paper_entry_priority p ON p.engine_id=c.engine_id AND p.decision_at=c.decision_at
            JOIN paper_trades b ON b.id=c.entry_fill_id AND b.opportunity=c.opportunity
              AND b.engine_id=c.engine_id AND b.symbol=c.symbol
            WHERE c.chain_status='ROUND_TRIP_CLOSED' AND c.closed_at<?
              AND b.code_sha=? AND b.mode='paper' AND b.is_synthetic=0 AND b.side='BUY'
              AND c.decision_at<=p.recorded_at AND p.recorded_at<=b.filled
        """,
            (before, sha),
        )
    except sqlite3.OperationalError:
        return {}
    receipts = {}
    for opp, engine, symbol, digest, prediction, raw in rows:
        try:
            meta = json.loads(raw).get(opp)
        except (ValueError, TypeError, AttributeError):
            continue
        if not isinstance(meta, dict) or not digest or meta.get("model_digest") != digest:
            continue
        if prediction and meta.get("prediction_id") == prediction:
            receipts[opp, engine, symbol] = meta
    return receipts


def _closed_paper_roundtrips(paper_path: Path | None, before: float, market_path: Path | None = None) -> list[dict]:
    """Read-only scan of completed paper round-trips closed strictly before `before`."""
    if paper_path is None or not paper_path.is_file():
        return []
    out: list[dict] = []
    try:
        with _connect(paper_path.resolve(), read_only=True) as db:
            tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            if not {"paper_trades", "paper_decisions"} <= tables:
                return []
            pos_map = {}
            if "paper_positions" in tables:
                pcols = {r[1] for r in db.execute("PRAGMA table_info(paper_positions)")}
                if {"opportunity", "dust", "quantity", "exit_reason"} <= pcols:
                    for pr in db.execute("SELECT opportunity, dust, quantity, exit_reason FROM paper_positions"):
                        pos_map[str(pr[0])] = (int(pr[1] or 0), float(pr[2] or 0.0), str(pr[3] or ""))
                elif "opportunity" in pcols:
                    for pr in db.execute("SELECT opportunity FROM paper_positions"):
                        pos_map[str(pr[0])] = (0, 1.0, "")
            fills: dict[str, list[tuple]] = {}
            trade_cols = {r[1] for r in db.execute("PRAGMA table_info(paper_trades)")}
            sha_sql = ", code_sha" if "code_sha" in trade_cols else ", NULL"
            current_sha = current_paper_code_sha()
            receipts = _entry_receipts(db, before, current_sha)
            conditions = []
            if "mode" in trade_cols:
                conditions.append("mode='paper'")
            if "is_synthetic" in trade_cols:
                conditions.append("is_synthetic=0")
            if "counts_toward_realized" in trade_cols:
                conditions.append("(side='BUY' OR counts_toward_realized=1)")
            where = " WHERE " + " AND ".join(conditions) if conditions else ""
            for leg in db.execute(f"SELECT opportunity, side, quantity, price, fee, filled, pnl, engine_id, symbol, setup{sha_sql} FROM paper_trades{where} ORDER BY filled, id"):
                fills.setdefault(str(leg[0]), []).append(tuple(leg))
            from backend.services.paper_position_management import STRUCTURE_SETUPS, counts_for_fixed_horizon

            q_dec = "SELECT opportunity, engine_id, symbol, setup, decision_at, observed_at FROM paper_decisions WHERE result='PAPER_FILLED' AND decision_at<? ORDER BY decision_at, opportunity"
            for drow in db.execute(q_dec, (before,)):
                opp = str(drow[0])
                legs = fills.get(opp) or []
                if len(legs) < 2 or legs[0][1] != "BUY":
                    continue
                if any(x[7:10] != tuple(drow[1:4]) or x[1] != "SELL" for x in legs[1:]):
                    continue
                if legs[0][7:10] != tuple(drow[1:4]):
                    continue
                buy_sha = str(legs[0][10] or "") if len(legs[0]) > 10 else ""
                if buy_sha != current_sha:
                    continue
                last_fill = float(legs[-1][5] or 0.0)
                if not (0.0 < last_fill < float(before)):
                    continue
                sym = str(drow[2] or "")
                sold_qty = sum(float(x[2] or 0.0) for x in legs[1:] if x[1] == "SELL")
                buy_qty = float(legs[0][2] or 0.0)
                if buy_qty <= 0.0 or sold_qty <= 0.0:
                    continue
                if opp in pos_map:
                    is_dust, rqty, rexit = pos_map[opp]
                    step = venue_step_size(sym)
                    if not (is_dust and rexit and 0.0 <= rqty <= max(step * 1.01, buy_qty * 1e-4)):
                        continue
                elif not math.isclose(sold_qty, buy_qty, rel_tol=1e-6, abs_tol=1e-9):
                    continue
                full_basis = buy_qty * float(legs[0][3] or 0.0) + float(legs[0][4] or 0.0)
                basis = full_basis * (sold_qty / buy_qty)
                if basis <= 0.0:
                    continue
                net_usd = sum(float(x[6] or 0.0) for x in legs[1:] if x[1] == "SELL")
                setup_raw = str(drow[3] or "")
                strat = PAPER_SERIES.get(setup_raw) or (setup_raw if setup_raw.startswith("AUTO_") else None)
                if not strat:
                    continue
                net_return = net_usd / basis
                closed_at = last_fill
                price_basis = "executable_fill"
                # Cash P&L is the training target. A later horizon mark is kept
                # beside it for research and is never substituted for the fill.
                horizon_net = None
                horizon_basis = None
                structure_policy = str(drow[1]) == DAY and (setup_raw in STRUCTURE_SETUPS or setup_raw.startswith("AUTO_"))
                if not structure_policy and market_path is not None and not counts_for_fixed_horizon(db, opp):
                    from backend.services.paper_position_management import horizon_mark_return, horizon_quote_return, verified_horizon_seconds

                    horizon_args = {
                        "symbol": sym,
                        "entry_time": float(legs[0][5] or 0.0),
                        "entry_price": float(legs[0][3] or 0.0),
                        "quantity": buy_qty,
                        "entry_fee": float(legs[0][4] or 0.0),
                        "horizon_sec": verified_horizon_seconds(str(drow[1] or "")),
                        "before": float(before),
                    }
                    rebuilt = horizon_quote_return(str(market_path), **horizon_args)
                    basis_name = "observed_bid_mark"
                    if rebuilt is None:
                        rebuilt = horizon_mark_return(str(market_path), **horizon_args)
                        basis_name = "approximate_1m_close"
                    if rebuilt is not None:
                        horizon_net = float(rebuilt[0])
                        horizon_basis = basis_name
                out.append(
                    {
                        "opportunity": opp,
                        "engine_id": str(drow[1] or ""),
                        "symbol": sym.upper().replace("/", "").replace("-", "").removesuffix("USDT"),
                        "strategy": strat,
                        "decision_at": float(drow[4] or 0.0),
                        "closed_at": closed_at,
                        "net_return": net_return,
                        "price_basis": price_basis,
                        "horizon_counterfactual_net": horizon_net,
                        "horizon_price_basis": horizon_basis,
                        "entry_receipt": receipts.get((opp, drow[1], drow[2])) or {},
                    }
                )
    except (sqlite3.Error, TypeError, ValueError):
        return []
    out.sort(key=lambda r: (r["closed_at"], r["opportunity"]))
    return out


_BASE_SCALES: tuple[float, ...] = (0.01, 0.01, 0.03, 0.01, 0.01, 0.03, 0.01, 0.0001, 2.0, 0.002, 0.005, 0.01, 0.01)


class _OnlineRidgePosterior:
    """Self-contained conjugate ridge posterior identical to `incremental_posterior.Posterior`."""

    def __init__(self, baseline: float, scales: tuple[float, ...], ridge: float = 25.0, cost: float = 0.00066):
        import numpy as np

        self._np = np
        self.scales = np.asarray(scales, dtype=np.float64)
        self.baseline = float(baseline)
        self.precision = np.diag([1.0, *([float(ridge)] * len(scales))])
        self.information = np.zeros(len(scales) + 1, dtype=np.float64)
        self.squares = 0.0
        self.alpha = 2.0
        self.beta = float(cost) ** 2
        self.count = 0

    def _design(self, x):
        np = self._np
        return np.r_[1.0, np.tanh(np.asarray(x, dtype=np.float64) / self.scales)]

    def update(self, x, net: float) -> None:
        np = self._np
        z = self._design(x)
        y = float(net) - self.baseline
        self.precision += np.outer(z, z)
        self.information += z * y
        self.squares += y * y
        self.count += 1

    def predict(self, x) -> tuple[float, float]:
        np = self._np
        z = self._design(x)
        coeff = np.linalg.solve(self.precision, self.information)
        dof = 2.0 * self.alpha + self.count
        residual = max(0.0, self.squares - float(self.information @ coeff))
        variance = (self.beta + residual / 2.0) / (dof / 2.0 - 1.0)
        leverage = float(z @ np.linalg.solve(self.precision, z))
        est = self.baseline + float(z @ coeff)
        pred_sd = float(np.sqrt(max(1e-12, variance * (1.0 + leverage))))
        return est, pred_sd


def _ema_1d(arr: list[float], period: int) -> float:
    if not arr:
        return 0.0
    k = 2.0 / (period + 1.0)
    val = float(arr[0])
    for v in arr[1:]:
        val = float(v) * k + val * (1.0 - k)
    return val


def _closed_interval_ohlcv(db: sqlite3.Connection, sym: str, interval: str, bar_sec: int, as_of_epoch: float, limit: int) -> list[tuple[float, float, float, float, float, float]]:
    variants = (f"{sym}-USDT", f"{sym}/USDT", f"{sym}USDT")
    probe = db.execute("SELECT ts FROM feature_ohlcv WHERE symbol IN (?,?,?) AND interval=? ORDER BY ts DESC LIMIT 1", (*variants, interval)).fetchone()
    if probe is None:
        return []
    sample = probe[0]
    if isinstance(sample, (int, float)):
        bound: float | str = float(as_of_epoch) * 1000.0 if float(sample) > 1e12 else float(as_of_epoch)
    elif "T" in str(sample)[:13]:
        bound = datetime.fromtimestamp(float(as_of_epoch), tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.999999Z")
    else:
        bound = datetime.fromtimestamp(float(as_of_epoch), tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S.999999")
    rows = db.execute(
        "SELECT ts, open, high, low, close, volume FROM feature_ohlcv WHERE symbol IN (?,?,?) AND interval=? AND ts<=? ORDER BY ts DESC LIMIT ?",
        (*variants, interval, bound, int(limit) + 4),
    ).fetchall()
    by_ts: dict[int, tuple[float, float, float, float, float, float]] = {}
    for raw_ts, op, hi, lo, cl, vol in rows:
        t_open = _parse_ts_epoch(raw_ts)
        if t_open <= 0.0 or (t_open + bar_sec) > float(as_of_epoch):
            continue
        try:
            of, hf, lf, cf, vf = float(op), float(hi), float(lo), float(cl), float(vol or 0.0)
        except (TypeError, ValueError):
            continue
        if math.isfinite(cf) and cf > 0.0 and math.isfinite(vf) and vf >= 0.0:
            by_ts[round(t_open)] = (t_open, of, hf, lf, cf, vf)
    return [by_ts[k] for k in sorted(by_ts)][-limit:]


def _causal_mtf_from_db(db: sqlite3.Connection, as_of_epoch: float) -> dict[str, dict]:
    """Self-contained causal MTF snapshot (`open_ts + bar_sec <= as_of_epoch`) across BTC/ETH/SOL/XRP."""
    import numpy as np

    if db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='feature_ohlcv'").fetchone() is None:
        return {}
    if db.execute("SELECT 1 FROM feature_ohlcv WHERE interval IN ('15m','1h','4h') LIMIT 1").fetchone() is None:
        return {}
    syms = ("BTC", "ETH", "SOL", "XRP")
    series: dict[str, dict[str, list]] = {}
    for sym in syms:
        s1h = _closed_interval_ohlcv(db, sym, "1h", 3600, as_of_epoch, 80)
        if len(s1h) < 6:
            return {}
        series[sym] = {
            "15m": _closed_interval_ohlcv(db, sym, "15m", 900, as_of_epoch, 28),
            "1h": s1h,
            "4h": _closed_interval_ohlcv(db, sym, "4h", 14400, as_of_epoch, 30),
            "1d": _closed_interval_ohlcv(db, sym, "1d", 86400, as_of_epoch, 25),
        }
    above_4h = 0.0
    rets_24h: list[float] = []
    dds_72h: list[float] = []
    for sym in syms:
        c1 = [r[4] for r in series[sym]["1h"]]
        h1 = [r[2] for r in series[sym]["1h"]]
        c4 = [r[4] for r in series[sym]["4h"]]
        e4_21 = _ema_1d(c4, min(21, len(c4))) if len(c4) >= 5 else _ema_1d(c1[::4] or c1, min(21, len(c1[::4] or c1)))
        if e4_21 > 0 and c1[-1] >= e4_21:
            above_4h += 1.0
        rets_24h.append((c1[-1] / c1[-25] - 1.0) if len(c1) >= 25 and c1[-25] > 0 else (c1[-1] / c1[0] - 1.0))
        hi72 = max(h1[-min(len(h1), 72) :])
        dds_72h.append((c1[-1] / hi72 - 1.0) if hi72 > 0 else 0.0)
    breadth_4h = above_4h / 4.0
    broad_sell = 0.35 * max(0.0, min(1.0, -float(np.mean(rets_24h)) / 0.08)) + 0.35 * max(0.0, min(1.0, -float(np.mean(dds_72h)) / 0.12)) + 0.30 * (1.0 - breadth_4h)
    btc_c1 = [r[4] for r in series["BTC"]["1h"]]
    btc_1h = (btc_c1[-1] / btc_c1[-2] - 1.0) if len(btc_c1) >= 2 and btc_c1[-2] > 0 else 0.0
    btc_4h = (btc_c1[-1] / btc_c1[-5] - 1.0) if len(btc_c1) >= 5 and btc_c1[-5] > 0 else 0.0
    btc_24h = (btc_c1[-1] / btc_c1[-25] - 1.0) if len(btc_c1) >= 25 and btc_c1[-25] > 0 else (btc_c1[-1] / btc_c1[0] - 1.0)

    out: dict[str, dict] = {}
    for sym in syms:
        s15, s1h, s4h, s1d = series[sym]["15m"], series[sym]["1h"], series[sym]["4h"], series[sym]["1d"]
        c1, h1, l1, v1 = [r[4] for r in s1h], [r[2] for r in s1h], [r[3] for r in s1h], [r[5] for r in s1h]
        last_c = c1[-1]
        ret_1h = (c1[-1] / c1[-2] - 1.0) if len(c1) >= 2 and c1[-2] > 0 else 0.0
        ret_4h = (c1[-1] / c1[-5] - 1.0) if len(c1) >= 5 and c1[-5] > 0 else 0.0
        ret_24h = (c1[-1] / c1[-25] - 1.0) if len(c1) >= 25 and c1[-25] > 0 else (c1[-1] / c1[0] - 1.0)
        rs_1h = 0.0 if sym == "BTC" else (ret_1h - btc_1h)
        rs_4h = 0.0 if sym == "BTC" else (ret_4h - btc_4h)
        rs_24h = 0.0 if sym == "BTC" else (ret_24h - btc_24h)
        e1_9, e1_21 = _ema_1d(c1, 9), _ema_1d(c1, 21)
        c4 = [r[4] for r in s4h] if len(s4h) >= 6 else (c1[::4] or c1)
        e4_9, e4_21 = _ema_1d(c4, min(9, len(c4))), _ema_1d(c4, min(21, len(c4)))
        d1_term = 0.0
        if len(s1d) >= 5:
            cd = [r[4] for r in s1d]
            ed21 = _ema_1d(cd, min(21, len(cd)))
            if ed21 > 0:
                d1_term = math.tanh((cd[-1] / ed21 - 1.0) * 12.0)
        htf_struct = 0.40 * math.tanh(((last_c / e1_21 - 1.0) if e1_21 > 0 else 0.0) * 35.0) + 0.40 * math.tanh(((e4_9 / e4_21 - 1.0) if e4_21 > 0 else 0.0) * 28.0) + 0.20 * d1_term
        if len(s15) >= 17:
            c15, h15, l15, v15 = [r[4] for r in s15[-17:]], [r[2] for r in s15[-17:]], [r[3] for r in s15[-17:]], [r[5] for r in s15[-17:]]
            ret_15m = (c15[-1] / c15[-2] - 1.0) if c15[-2] > 0 else 0.0
            path4 = float(np.sum(np.abs(np.diff(c15))))
            eff_4h = (c15[-1] - c15[0]) / path4 if path4 > 1e-12 else 0.0
            wick_abs = (c15[-1] - l15[-1]) / max(h15[-1] - l15[-1], last_c * 1e-4) - 0.5
            vol_comp = math.tanh((float(np.mean(np.array(h15[-4:]) - np.array(l15[-4:]))) / max(float(np.mean(np.array(h15) - np.array(l15))), 1e-9)) - 1.0)
            v_mean = float(np.mean(v15[:-1])) if len(v15) > 1 else 0.0
            vol_surge = min(5.0, v15[-1] / v_mean) if v_mean > 0 else 1.0
        else:
            ret_15m = ret_1h * 0.35
            win = min(len(c1), 5)
            path4 = float(np.sum(np.abs(np.diff(c1[-win:])))) if win >= 2 else 0.0
            eff_4h = (c1[-1] - c1[-win]) / path4 if path4 > 1e-12 else 0.0
            wick_abs = (c1[-1] - l1[-1]) / max(h1[-1] - l1[-1], last_c * 1e-4) - 0.5
            vol_comp = math.tanh(((h1[-1] - l1[-1]) / max(float(np.mean(np.array(h1[-min(12, len(h1)) :]) - np.array(l1[-min(12, len(l1)) :]))), 1e-9)) - 1.0)
            v_mean = float(np.mean(v1[-min(24, len(v1)) :])) if v1 else 0.0
            vol_surge = min(5.0, v1[-1] / v_mean) if v_mean > 0 else 1.0
        hi72 = max(h1[-min(len(h1), 72) :])
        dd72 = (last_c / hi72 - 1.0) if hi72 > 0 else 0.0
        if (ret_1h <= -0.025 or ret_4h <= -0.045) and vol_surge >= 1.4:
            mtf_state = "capitulation"
        elif broad_sell >= 0.50 and (ret_15m > 0.002 or ret_1h > 0.004) and last_c < e4_21:
            mtf_state = "countertrend_rebound"
        elif dd72 <= -0.04 and last_c >= e1_21 and e1_9 >= e1_21 * 0.999 and ret_4h > 0.0 and breadth_4h >= 0.5:
            mtf_state = "genuine_recovery"
        elif abs(eff_4h) < 0.22 and abs(htf_struct) < 0.32:
            mtf_state = "consolidation"
        elif htf_struct <= -0.22 and broad_sell >= 0.42:
            mtf_state = "sustained_downtrend"
        elif htf_struct >= 0.22 and broad_sell < 0.45 and breadth_4h >= 0.5:
            mtf_state = "sustained_uptrend"
        else:
            mtf_state = "consolidation"
        rs_blend = 0.35 * rs_1h + 0.45 * rs_4h + 0.20 * rs_24h
        if sym == "BTC":
            rel_state = "inline"
        else:
            rel_state = "relative_strength" if rs_blend >= 0.004 else ("relative_weakness" if rs_blend <= -0.004 else "inline")
        if abs(ret_4h) >= 0.035 and vol_comp > 0.35 and abs(eff_4h) < 0.35:
            cont_state = "trend_exhaustion"
        elif abs(eff_4h) >= 0.30 and abs(htf_struct) >= 0.22 and (eff_4h * htf_struct) > 0:
            cont_state = "trend_continuation"
        else:
            cont_state = "neutral"
        vec = (float(rs_1h), float(rs_4h), float(rs_24h), float(htf_struct), float(eff_4h), float(broad_sell - 0.5), float(wick_abs), float(vol_comp))
        if np.isfinite(vec).all():
            out[sym] = {
                "vector": vec,
                "mtf_state": mtf_state,
                "relative_state": rel_state,
                "continuation_state": cont_state,
                "broad_selling_pressure": round(broad_sell, 4),
                "htf_trend_score": round(htf_struct, 4),
                "trend_efficiency_4h": round(eff_4h, 4),
            }
    return out


_RT_FEATURE_CACHE: dict[tuple[str, int, str, int], tuple[tuple[float, ...], tuple[float, ...]]] = {}


def _inline_causal_paper_models(
    signals,
    decision: int,
    *,
    market_path: Path | None,
    closed_roundtrips: list[dict],
    market_mtf_map: dict[str, dict],
) -> dict[str, dict]:
    """Compute strictly causal pre-decision MTF + paper-outcome posteriors inline (`t <= decision - 60`)."""
    from backend.research.prospective_collector import STRATEGY_FIXED_FORECAST, _extract_feature_dict, _load_bars
    from backend.research.prospective_ledger import FROZEN_SPEC

    base_keys = tuple(FROZEN_SPEC["features"])
    combined_scales = _BASE_SCALES + MTF_CONTEXT_SCALES
    ridge_val = float(FROZEN_SPEC["ridge_lambda"]) * 2.5
    cost_val = float(FROZEN_SPEC["training_cost_bps"]) / 1e4
    mtf_keys = tuple(str(i) for i in range(len(MTF_CONTEXT_SCALES)))
    recorded = {}
    for rt in closed_roundtrips:
        receipt = rt.get("entry_receipt") or {}
        recorded[rt["opportunity"]] = (
            _entry_vector(receipt.get("training_features"), base_keys),
            _entry_vector(receipt.get("training_mtf"), mtf_keys),
        )
    bars_1m = {}
    mtf_by_grid: dict[int, dict[str, dict]] = {}
    resolved_mkt = ""
    mkt_ino = 0

    if market_path is not None and market_path.is_file() and market_path.stat().st_size > 0:
        try:
            mp = market_path.resolve()
            st_info = mp.stat()
            resolved_mkt = str(mp)
            mkt_ino = int(st_info.st_ino)
            uncached_rts = [
                r
                for r in closed_roundtrips
                if r["decision_at"] > 0 and None in recorded[r["opportunity"]] and (resolved_mkt, mkt_ino, str(r["opportunity"]), round(r["decision_at"])) not in _RT_FEATURE_CACHE
            ]
            need_sig_bars = any(not (isinstance(getattr(s, "frozen_features", None), dict) and all(k in s.frozen_features for k in base_keys)) for s in signals)
            if uncached_rts or need_sig_bars:
                with _connect(mp, read_only=True) as mdb:
                    has_ohlcv = mdb.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='feature_ohlcv'").fetchone() is not None
                    if has_ohlcv:
                        min_dec = min([int(decision), *[int(r["decision_at"]) for r in uncached_rts]]) if uncached_rts else int(decision)
                        bars_1m = _load_bars(mdb, since_epoch=max(0, min_dec - 4500), until_epoch=int(decision) - 60)
                        for r in uncached_rts:
                            grid = int(math.floor(max(0.0, r["decision_at"] - 60.0) / 900.0) * 900)
                            if grid > 0 and grid not in mtf_by_grid:
                                mtf_by_grid[grid] = _causal_mtf_from_db(mdb, float(grid))
        except Exception:
            bars_1m = {}

    from backend.services.autonomous_research.discovery_and_evolution import get_promoted_strategy_prior

    strat_posts: dict[str, _OnlineRidgePosterior] = {}
    strat_ids: dict[str, list[str]] = {}
    eng_posts: dict[str, _OnlineRidgePosterior] = {
        DAY: _OnlineRidgePosterior(STRATEGY_FIXED_FORECAST.get("DAY", 0.0), combined_scales, ridge_val, cost_val),
        SCALP: _OnlineRidgePosterior(STRATEGY_FIXED_FORECAST.get("SCALP_LAG", 0.0), combined_scales, ridge_val, cost_val),
    }
    eng_ids: dict[str, list[str]] = {DAY: [], SCALP: []}

    def _get_strat_post(st: str) -> _OnlineRidgePosterior:
        if st not in strat_posts:
            prior = STRATEGY_FIXED_FORECAST.get(st, 0.0)
            if st.startswith("AUTO_") and resolved_mkt:
                auto_prior, _ = get_promoted_strategy_prior(resolved_mkt, st)
                prior = auto_prior
            strat_posts[st] = _OnlineRidgePosterior(prior, combined_scales, ridge_val, cost_val)
            strat_ids[st] = []
        return strat_posts[st]

    zero_bx = (0.0,) * len(base_keys)
    zero_mx = (0.0,) * len(MTF_CONTEXT_SCALES)
    for rt in closed_roundtrips:
        st = rt["strategy"]
        eng = rt["engine_id"]
        sym = rt["symbol"]
        dec_key = round(rt["decision_at"])
        cache_key = (resolved_mkt, mkt_ino, str(rt["opportunity"]), dec_key) if resolved_mkt else None
        cached_pair = _RT_FEATURE_CACHE.get(cache_key) if cache_key is not None else None
        if cached_pair is not None:
            bx, mx = cached_pair
        else:
            bopen = dec_key - 60
            fd = _extract_feature_dict(bars_1m, sym, bopen) if bars_1m and bopen > 0 else None
            bx = tuple(float(fd[k]) for k in base_keys) if fd is not None else zero_bx
            grid = int(math.floor(max(0.0, float(bopen)) / 900.0) * 900)
            m_entry = (mtf_by_grid.get(grid) or {}).get(sym)
            mx = tuple(m_entry["vector"]) if isinstance(m_entry, dict) and m_entry.get("vector") is not None else zero_mx
            if cache_key is not None and (bx != zero_bx or mx != zero_mx):
                if len(_RT_FEATURE_CACHE) > 8192:
                    _RT_FEATURE_CACHE.clear()
                _RT_FEATURE_CACHE[cache_key] = (bx, mx)
        saved_bx, saved_mx = recorded[rt["opportunity"]]
        bx, mx = saved_bx or bx, saved_mx or mx
        sp = _get_strat_post(st)
        sp.update(bx + mx, float(rt["net_return"]))
        strat_ids[st].append(rt["opportunity"])
        if eng in eng_posts:
            eng_posts[eng].update(bx + mx, float(rt["net_return"]))
            eng_ids[eng].append(rt["opportunity"])

    computed: dict[str, dict] = {}
    for sig in signals:
        raw_setup = str(getattr(sig, "setup", "") or "")
        st = PAPER_SERIES.get(raw_setup) or (raw_setup if raw_setup.startswith("AUTO_") else "DAY")
        eng = getattr(sig, "engine_id", None) or (DAY if "DAY" in st else SCALP)
        base_sym = sig.symbol.upper().replace("/", "").replace("-", "").removesuffix("USDT")
        ff = getattr(sig, "frozen_features", None)
        if isinstance(ff, dict) and all(k in ff for k in base_keys):
            bx = tuple(float(ff[k]) for k in base_keys)
        else:
            fd_now = _extract_feature_dict(bars_1m, base_sym, int(decision) - 60) if bars_1m else None
            bx = tuple(float(fd_now[k]) for k in base_keys) if fd_now is not None else (0.0,) * len(base_keys)
        m_now = market_mtf_map.get(base_sym)
        mx = tuple(m_now["vector"]) if isinstance(m_now, dict) and m_now.get("vector") is not None else (0.0,) * len(MTF_CONTEXT_SCALES)
        sp = _get_strat_post(st)
        ep = eng_posts.get(eng, sp)
        if sp.count > 0:
            est, pred_sd = sp.predict(bx + mx)
            used_ids = list(strat_ids[st])
            arm = "mtf_inline_strategy"
        elif ep.count > 0:
            est, pred_sd = ep.predict(bx + mx)
            used_ids = list(eng_ids.get(eng, []))
            arm = "mtf_inline_engine_pooled"
        else:
            est, pred_sd = sp.predict(bx + mx)
            used_ids = []
            arm = "mtf_inline_prior"
        digest_src = json.dumps([st, base_sym, int(decision), used_ids], separators=(",", ":")).encode()
        computed[sig.opportunity_id] = {
            "estimate": float(est),
            "predictive_sd": float(pred_sd),
            "n": len(used_ids),
            "training_ids": used_ids,
            "active_arm": arm,
            "sealed_at": float(decision) - 0.001,
            "model_digest": hashlib.sha256(digest_src).hexdigest()[:32],
            "mtf_context": m_now,
        }
    return computed


def _continuation_rank_adjustment(market_path, sig, decision: float) -> float | None:
    """Entry-state continuation advantage from the same reader the exit uses.

    ``None`` means this setup has no forecast. A number is the expected price
    change. The rank uses only the part of that change that is worse than the
    posterior already assumes, so the two forecasts are not added together.
    """
    if market_path is None or not Path(market_path).is_file() or Path(market_path).stat().st_size <= 0:
        return None
    try:
        from backend.config.trading_economics import taker_fee_for
        from backend.services.paper_position_management import continuation_terminal

        cost = 2.0 * float(taker_fee_for(str(getattr(sig, "symbol", "") or ""), float(decision)))
        price = float(getattr(sig, "close_price", 0.0) or 0.0)
        if not math.isfinite(price) or price <= 0:
            price = 1.0
        terminal = continuation_terminal(
            str(market_path),
            engine_id=str(getattr(sig, "engine_id", "") or ""),
            symbol=str(getattr(sig, "symbol", "") or ""),
            setup=str(getattr(sig, "setup", "") or ""),
            entry=price,
            mark=price,
            unrealized_net=-cost,
            mfe=0.0,
            mae=0.0,
            high_water=price,
            age_sec=0.0,
            now=float(decision),
        )
    except Exception:
        return None
    if terminal is None:
        return None
    try:
        advantage = float(terminal) + cost
    except (TypeError, ValueError):
        return None
    return advantage if math.isfinite(advantage) else None


def _stored_adaptive_expected_net(path, engine: str, sig) -> float | None:
    """Read the adaptive forecast sealed for this opportunity."""
    bar_close = getattr(sig, "bar_close_ts", None)
    opp = getattr(sig, "opportunity_id", None)
    if bar_close is None or not opp:
        return None
    try:
        with _connect(path, read_only=True) as db:
            row = db.execute(
                "SELECT forecasts_json FROM paper_entry_priority WHERE engine_id=? AND decision_at=?",
                (engine, round(float(bar_close))),
            ).fetchone()
    except (sqlite3.Error, TypeError, ValueError):
        return None
    if row is None or not row[0]:
        return None
    try:
        meta = (json.loads(row[0]) or {}).get(opp) or {}
        value = meta.get("expected_net")
        net = float(value)
    except (TypeError, ValueError, json.JSONDecodeError):
        return None
    return net if math.isfinite(net) else None


def _ranking_budget_sec(decision: float, *, now: float | None = None) -> float:
    """Keep ranking inside the 180s order window, with time left to submit fills."""
    stamp = time.time() if now is None else float(now)
    remaining = float(decision) + 180.0 - stamp
    return min(40.0, max(8.0, remaining - 35.0))


def _paper_priority(path, signals, decision, *, market_path: Path | None = None, paper_path: Path | None = None, residual=None, deadline: float | None = None):
    """Score and order every paper candidate. The score is an input, not a buy or hold veto."""
    if not signals:
        return "ADAPTIVE_PAPER_PRIORITY", signals, {}

    sealed_rows: dict[str, tuple[float, str, dict, dict]] = {}
    if path is not None and Path(path).is_file():
        try:
            with closing(sqlite3.connect(f"{Path(path).resolve().as_uri()}?mode=ro", uri=True, timeout=5)) as db:
                for sig in signals:
                    strategy = PAPER_SERIES.get(sig.setup)
                    symbol = sig.symbol.upper().replace("/", "").replace("-", "").removesuffix("USDT")
                    row = db.execute(
                        """
                        SELECT observed_committed_at,model_json,model_digest FROM adaptive_predecision
                        WHERE specification=? AND strategy=? AND symbol=? AND decision_at=?
                          AND features_closed_at=decision_at-60 AND calculated_at>=features_closed_at
                          AND calculated_at<=observed_committed_at AND observed_committed_at<decision_at
                        """,
                        (FORECAST_SPEC, strategy, symbol, decision),
                    ).fetchone()
                    if row is None or not row[2]:
                        continue
                    try:
                        full_model = json.loads(row[1])
                        model = full_model[PAPER_POSTERIOR]
                        n, weight_ids = model["n"], model["training_ids"]
                        estimate, uncertainty = float(model["estimate"]), float(model["predictive_sd"])
                        if not isinstance(n, int) or not isinstance(weight_ids, list) or not (n == len(weight_ids) and n >= 0):
                            continue
                        if not (math.isfinite(estimate) and math.isfinite(uncertainty) and uncertainty > 0):
                            continue
                    except (KeyError, TypeError, ValueError, OverflowError):
                        continue
                    sealed_rows[sig.opportunity_id] = (float(row[0]), str(row[2]), full_model, model)
        except sqlite3.Error:
            sealed_rows = {}

    market_mtf_map: dict[str, dict] = {}
    if market_path is not None and Path(market_path).is_file():
        try:
            with _connect(Path(market_path).resolve(), read_only=True) as mdb:
                market_mtf_map = _causal_mtf_from_db(mdb, float(decision) - 60.0)
        except Exception:
            market_mtf_map = {}

    if deadline is not None and time.time() >= float(deadline):
        return "ADAPTIVE_PAPER_PRIORITY", list(signals), {}

    closed_rts = _closed_paper_roundtrips(
        Path(paper_path) if paper_path is not None else None,
        float(decision),
        Path(market_path) if market_path is not None else None,
    )
    missing_sigs = [sig for sig in signals if sig.opportunity_id not in sealed_rows]
    inline_models = (
        _inline_causal_paper_models(
            missing_sigs,
            int(decision),
            market_path=Path(market_path) if market_path is not None else None,
            closed_roundtrips=closed_rts,
            market_mtf_map=market_mtf_map,
        )
        if missing_sigs
        else {}
    )
    if deadline is not None and time.time() >= float(deadline):
        return "ADAPTIVE_PAPER_PRIORITY", list(signals), {}

    from backend.services.autonomous_research.counterfactual_learning import (
        _adjustment_meta,
        get_counterfactual_forecast_adjustment,
    )
    from backend.services.autonomous_research.regime_intelligence import classify_causal_regime, compute_regime_entry_adjustment
    from backend.services.market_role_outcome_learner import get_active_paper_role_adjustment

    mkt_ready = market_path is not None and Path(market_path).is_file() and Path(market_path).stat().st_size > 0
    pap_ready = paper_path is not None and Path(paper_path).is_file() and Path(paper_path).stat().st_size > 0
    regime_cache: dict[str, object] = {}
    day_context_cache: dict[str, object] = {}
    role_dbs = [p for p in (paper_path, market_path) if p is not None]
    audit = {}
    for sig in signals:
        if deadline is not None and time.time() >= float(deadline):
            return "ADAPTIVE_PAPER_PRIORITY", list(signals), audit
        strategy = str(PAPER_SERIES.get(sig.setup) or sig.setup)
        eng_id = str(getattr(sig, "engine_id", "") or (DAY if "DAY" in strategy else SCALP))
        eng_family = "day" if ("DAY" in strategy or eng_id == DAY) else "scalp"
        pred_id = canonical_prediction_id(strategy, sig.symbol, int(decision))

        if sig.opportunity_id in sealed_rows:
            sealed_at, model_digest, full_model, model = sealed_rows[sig.opportunity_id]
            posterior_est = float(model["estimate"])
            uncertainty = float(model["predictive_sd"])
            train_ids = list(model["training_ids"])
            active_arm = str(model.get("active_arm") or "mtf_integrated")
            sealed_mtf = full_model.get("mtf_context") if isinstance(full_model.get("mtf_context"), dict) else None
            mtf_est = model.get("mtf_estimate")
            if mtf_est is not None and math.isfinite(float(mtf_est)) and (len(train_ids) > 0 or model.get("engine_mtf_estimate") is not None):
                posterior_est = float(mtf_est) if len(train_ids) > 0 else float(model.get("engine_mtf_estimate") or mtf_est)
            # Fold any paper trades that closed after `sealed_at` and strictly before `decision`
            known_ids = set(train_ids)
            fresh_rts = [r for r in closed_rts if r["engine_id"] == eng_id and r["strategy"] == strategy and r["opportunity"] not in known_ids and sealed_at < r["closed_at"] < decision]
            for fr in fresh_rts:
                step_w = 1.0 / (len(train_ids) + 6.0)
                posterior_est = (1.0 - step_w) * posterior_est + step_w * float(fr["net_return"])
                train_ids.append(fr["opportunity"])
            n = len(train_ids)
            forecast_source = "sealed_adaptive_predecision"
        else:
            inl = inline_models[sig.opportunity_id]
            posterior_est = float(inl["estimate"])
            uncertainty = float(inl["predictive_sd"])
            n = int(inl["n"])
            sealed_at = float(inl["sealed_at"])
            model_digest = str(inl["model_digest"])
            active_arm = str(inl["active_arm"])
            sealed_mtf = inl.get("mtf_context") if isinstance(inl.get("mtf_context"), dict) else None
            mtf_est = posterior_est
            forecast_source = "inline_causal_posterior"

        mtf_ctx, mtf_live_adj = _resolve_causal_mtf_context(
            sig.symbol,
            int(decision),
            sealed_mtf=sealed_mtf,
            market_mtf_map=market_mtf_map,
        )
        role_learned_adj, role_samples = get_active_paper_role_adjustment(role_dbs, sig.symbol, eng_family, mtf_ctx, before_epoch=float(decision)) if role_dbs else (0.0, 0)
        regime_snap = None
        if mkt_ready:
            if sig.symbol not in regime_cache:
                regime_cache[sig.symbol] = classify_causal_regime(str(Path(market_path).resolve()), sig.symbol, float(decision) - 60.0)
            regime_snap = regime_cache[sig.symbol]
        regime_adj = compute_regime_entry_adjustment(regime_snap, setup=sig.setup, engine_id=eng_id) if regime_snap is not None else 0.0
        cf_adj, cf_meta = (
            get_counterfactual_forecast_adjustment(
                str(Path(paper_path).resolve()),
                engine_id=eng_id,
                symbol=sig.symbol,
                setup=sig.setup,
                before_epoch=float(decision),
            )
            if pap_ready
            else (0.0, _adjustment_meta())
        )
        continuation_adv = _continuation_rank_adjustment(market_path, sig, float(decision))
        # Only a continuation that is worse than the posterior moves the rank.
        # Adding the whole advantage would count the expected return twice.
        continuation_pull = 0.0
        if continuation_adv is not None:
            continuation_pull = min(0.0, float(continuation_adv) - float(posterior_est))
        expected_net = float(posterior_est) + float(mtf_live_adj) + float(role_learned_adj) + float(regime_adj) + float(cf_adj) + continuation_pull
        entry_delta, entry_samples = (0.0, 0)
        if residual is not None:
            entry_delta, entry_samples = residual.adjustment(eng_id, "BUY_actual", sig.symbol, sig.setup, getattr(regime_snap, "primary_label", None), float(decision))
            expected_net += entry_delta
        day_context = None
        context_tilt = 0.0
        calibration_adj = 0.0
        if eng_id == DAY and market_path is not None:
            from backend.services.day_intraday_context import (
                day_context_rank_tilt,
                read_day_intraday_context,
            )

            if sig.symbol not in day_context_cache:
                day_context_cache[sig.symbol] = read_day_intraday_context(str(market_path), sig.symbol, as_of=float(decision))
            day_context = day_context_cache[sig.symbol]
            context_tilt = day_context_rank_tilt(day_context)
            # Confirmed forecast error is already in counterfactual_adjustment.
            expected_net = float(expected_net) + float(context_tilt)
            from backend.services.adaptive_learning import day_size_mult

            risk = max(float(getattr(sig, "atr_15m", 0.0) or 0.0) / max(float(getattr(sig, "close_price", 0.0) or 0.0), 1e-12), 0.00066)
            size_mult = day_size_mult(expected_net, risk)
        else:
            size_mult = 1.0

        entry_audit = {
            "prediction_id": pred_id,
            "training_features": getattr(sig, "frozen_features", None) if isinstance(getattr(sig, "frozen_features", None), dict) else None,
            "training_mtf": {str(i): x for i, x in enumerate((sealed_mtf or {}).get("vector") or [])},
            "expected_net": expected_net,
            "active_entry_residual": entry_delta,
            "active_entry_samples": entry_samples,
            "day_context_tilt": context_tilt,
            "forecast_calibration_adjustment": calibration_adj,
            "day_size_mult": size_mult,
            "day_intraday_context": day_context,
            "posterior_estimate": posterior_est,
            "mtf_live_adjustment": mtf_live_adj,
            "role_learned_adjustment": role_learned_adj,
            "role_learned_samples": role_samples,
            "regime_adjustment": regime_adj,
            "regime_primary": getattr(regime_snap, "primary_label", None),
            "counterfactual_adjustment": cf_adj,
            "confirmed_forecast_error_samples": int(cf_meta.get("paired_error_samples") or 0),
            "confirmed_contribution": float(cf_meta.get("confirmed_contribution") or 0.0),
            "counterfactual_samples": int(cf_meta.get("counterfactual_samples") or 0),
            "counterfactual_contribution": float(cf_meta.get("counterfactual_contribution") or 0.0),
            "hold_learning_samples": int(cf_meta.get("hold_samples") or 0),
            "hold_learning_contribution": float(cf_meta.get("hold_contribution") or 0.0),
            "hold_learning_lineage": cf_meta.get("hold_lineage"),
            "adjustment_before_cap": float(cf_meta.get("unbounded_adjustment") or 0.0),
            "adjustment_after_cap": float(cf_adj),
            "adjustment_cap": float(cf_meta.get("adjustment_cap") or 0.00035),
            "adjustment_cap_applied": bool(cf_meta.get("cap_applied")),
            "continuation_advantage": continuation_adv,
            "continuation_rank_pull": continuation_pull,
            "predictive_sd": uncertainty,
            "n": n,
            "sealed_at": sealed_at,
            "model_digest": model_digest,
            "economic_authority": "ACTIVE_PAPER",
            "active_arm": active_arm,
            "forecast_source": forecast_source,
        }
        if mtf_est is not None:
            entry_audit["mtf_estimate"] = mtf_est
        if mtf_ctx.get("mtf_state"):
            entry_audit["mtf_state"] = mtf_ctx["mtf_state"]
            entry_audit["relative_state"] = mtf_ctx.get("relative_state")
            entry_audit["continuation_state"] = mtf_ctx.get("continuation_state")
        audit[sig.opportunity_id] = entry_audit

    ranked = sorted(
        signals,
        key=lambda sig: (
            -audit[sig.opportunity_id]["expected_net"],
            -float(getattr(sig, "score", 0.0) or 0.0),
        ),
    )
    return "ADAPTIVE_PAPER_PRIORITY", ranked, audit


class VerifiedPaper:
    def __init__(self, market_path, *, cash=None, latency=None, compare=False, _baseline_path=None):
        self.market = Path(market_path).resolve()
        self.path = _baseline_path or ledger_path(self.market)
        if self.path.is_symlink() or (self.path.exists() and self.market.exists() and self.path.samefile(self.market)):
            raise ValueError("paper ledger must not alias market/live data")
        seed = float(cash if cash is not None else os.environ.get("MYSTIC_PAPER_START_CASH", os.environ.get("PAPER_TRADING_INITIAL_BALANCE", "10000")))
        if not math.isfinite(seed) or seed <= 0:
            raise ValueError("paper starting cash must be positive")
        self.latency = _prior_venue_latency(self.market) if latency is None else latency
        self.learning = Path(os.getenv("MYSTIC_PAPER_LEARNING_DB", _DEFAULT_LEARNING_DB))
        self.filters = PaperExecutionAdapter()
        # One mutation lock per account, not per whole decision bar. Entries
        # prepare/rank outside it; exit passes can acquire it between candidates.
        self.lock = asyncio.Lock()
        self.entry_lock = asyncio.Lock()
        self.exit_lock = asyncio.Lock()
        self.comparison_init_lock = asyncio.Lock()
        self.background_quote_capture = False
        self.engine = None
        self._receipt_queue: asyncio.Queue | None = None
        self._receipt_worker: asyncio.Task | None = None
        self.used = {}
        self.last_exit_check = {}
        self.comparison = None
        self.compare = compare
        self.structural = _baseline_path is not None
        self._shared_input_context = ContextVar("verified_paper_shared_inputs", default=None)
        self._arrival_receipts = ContextVar("verified_paper_arrival_receipts", default=None)
        with _connect(self.path) as db, db:
            # These files previously used rollback journals. Dashboard and
            # comparison reads could block a protective write at commit.
            # Preserve FULL synchronous durability; WAL permits concurrent readers.
            journal = db.execute("PRAGMA journal_mode=WAL").fetchone()[0]
            if str(journal).lower() != "wal":
                raise sqlite3.OperationalError(f"verified paper ledger WAL unavailable: {journal}")
            db.execute("PRAGMA synchronous=FULL")
            db.executescript(SCHEMA)
            from backend.services.paper_position_management import ensure_position_tables

            ensure_position_tables(db)
            _ensure_code_epoch(db)
            cols = {r[1] for r in db.execute("PRAGMA table_info(paper_execution_chain)")}
            if "entry_context_json" not in cols:
                db.execute("ALTER TABLE paper_execution_chain ADD COLUMN entry_context_json TEXT")
            db.execute("INSERT OR IGNORE INTO paper_account VALUES (1,?,?,?,?,NULL,NULL)", (seed, seed, seed, time.time()))
            from backend.services.verified_paper_authority import reconcile_execution_chains

            reconcile_execution_chains(db)
            if not self.structural:
                try:
                    _backfill_paper_entry_learning_context(db, self.market)
                except Exception:
                    logger.warning("PAPER_ENTRY_LEARNING_BACKFILL_FAILED", exc_info=True)

        self.residual = None
        if not self.structural:
            from backend.services.autonomous_research.paper_policy_review import ActiveResidual

            self.residual = ActiveResidual(self.path, self.market)
            self.residual.refresh()

    @property
    def _shared_inputs(self):
        return self._shared_input_context.get()

    @_shared_inputs.setter
    def _shared_inputs(self, value):
        self._shared_input_context.set(value)

    async def _market_input(self, fn, *args, **kwargs):
        if self._shared_inputs is not None:
            return await self._shared_inputs.get(fn, *args, **kwargs)
        return await fn(*args, **kwargs)

    async def _shared_book(self, symbol, *, priority):
        return await self._market_input(_fetch_order_book, symbol, priority=priority)

    async def _comparison_runner(self):
        if self.compare and self.comparison is None:
            async with self.comparison_init_lock:
                if self.comparison is None:
                    try:
                        from backend.services.paper_policy_comparison import PaperPolicyComparison

                        # Seed/restore from a coherent account, once. Never
                        # initialize two comparison ledgers concurrently.
                        async with self.lock:
                            seed = asyncio.create_task(asyncio.to_thread(PaperPolicyComparison, self))
                            try:
                                self.comparison = await asyncio.shield(seed)
                            except asyncio.CancelledError:
                                self.comparison = await seed
                                raise
                    except Exception:
                        logger.exception("PAPER_COMPARISON_INIT_FAILED")
        return self.comparison

    @staticmethod
    def _positions(db):
        return list(db.execute("SELECT * FROM paper_positions ORDER BY opened,opportunity"))

    @staticmethod
    def _equity(db):
        account = db.execute("SELECT * FROM paper_account").fetchone()
        rows = db.execute("SELECT symbol, mark, quantity FROM paper_positions").fetchall()
        value = 0.0
        for row in rows:
            value += float(row["mark"] or 0.0) * float(row["quantity"] or 0.0) * (1.0 - float(taker_fee_for(row["symbol"])))
        return account, account["cash"] + value

    def _budget(self, db, positions, engine, symbol, ask, atr, filters, cfg):
        from backend.services.portfolio_engine import PortfolioEngine

        account, equity = self._equity(db)
        d = {
            (p["engine_id"], p["symbol"]): SimpleNamespace(
                engine_id=p["engine_id"],
                quantity=p["quantity"],
                entry_price=p["entry_price"],
                entry_fee=p["remaining_entry_fee"],
                status="DUST_PENDING" if p["dust"] else "ACTIVE",
            )
            for p in positions
            if not p["dust"]
        }
        snapshot = compute_snapshot(str(self.path), equity, account["cash"], d)
        sleeve = snapshot.for_engine(engine)
        if engine == DAY:
            sizing = SimpleNamespace(
                _available_balance=account["cash"],
                _assert_min_notional_logged=False,
                _symbol_constraints={symbol: {"qty_step": filters.step_size, "min_notional": filters.min_notional}},
                _effective_min_notional=lambda: PortfolioEngine._effective_min_notional(None),
                _floor_to_step=_floor,
            )
            sizing._below_decision_min_notional = lambda s, q, p: PortfolioEngine._below_decision_min_notional(sizing, s, q, p)
            qty, _, _ = PortfolioEngine.calculate_position_size(sizing, symbol, equity, atr or ask * 0.01, ask)
            qty = clamp_to_sleeve(qty, ask, sleeve.remaining_budget)
        else:
            qty = scalp_order_notional(snapshot, slots=VERIFIED_MAX_CONCURRENT_PER_ENGINE, emergency_max_notional=cfg.scalp_live_max_notional or 0) / ask
        return qty, min(account["cash"], sleeve.remaining_budget)

    def _pause(self, db, _now):
        """Record a higher equity mark. Paper entries are not paused."""
        account, equity = self._equity(db)
        stored_high = float(account["high"] or 0.0)
        high = max(float(equity), stored_high)
        db.execute(
            "UPDATE paper_account SET high=? WHERE id=1 AND (high IS NULL OR ? > high)",
            (high, high),
        )
        return ""

    def _scalp_paused(self, _cfg, _now):
        """Paper SCALP is never halted by the loss breaker."""
        return False

    async def _live_fill(self, symbol, side, qty, limit, filters):
        """Live orders stay closed until the live position book is the writer.

        The decision, preflight, and learning path are already shared. Sending an
        exchange order while this ledger is still the paper book would record a
        real fill as a simulated position.
        """
        del symbol, side, qty, limit, filters
        return None, "LIVE_BOOK_NOT_WIRED"

    async def _try_fill(self, symbol, side, qty, reference, filters, *, budget=math.inf, boundary=None, submit_deadline=None, engine_id=None):
        buy = side == "BUY"
        preflight_kwargs = {"fetch_book": self._shared_book} if self._shared_inputs is not None else {}
        pre = await run_protected_preflight(
            symbol=symbol,
            side=side,
            quantity=qty,
            reference_price=reference,
            live_capable=True,
            paper_book=True,
            mandatory_exit=not buy,
            allow_chunk=not buy,
            **preflight_kwargs,
        )
        missing_book = getattr(pre, "reject_reason", None) in {ORDERBOOK_MISSING, ORDERBOOK_STALE} or getattr(pre, "book_age_sec", None) is None
        if (not pre.passed or getattr(pre, "book_age_sec", None) is None) and missing_book:
            await asyncio.sleep(0.25)
            pre = await run_protected_preflight(
                symbol=symbol,
                side=side,
                quantity=qty,
                reference_price=reference,
                live_capable=True,
                paper_book=True,
                mandatory_exit=not buy,
                allow_chunk=not buy,
                **preflight_kwargs,
            )
        if not pre.passed or pre.book_age_sec is None:
            return None, pre.reject_reason or "NO_VERIFIED_PREFLIGHT"
        if boundary is not None and not await boundary(pre):
            return None, "EDGE_DECAYED_AT_ORDER"
        limit = pre.protected_limit_price
        qty = min(qty, pre.executable_qty)
        if buy:
            qty = min(qty, budget / (limit * (1 + taker_fee_for(symbol))))
        qty = _floor(qty, filters.step_size)
        if not _valid_amount(qty, limit, filters):
            return None, "VENUE_MINIMUM"
        if side not in self.latency:
            return None, "NO_OBSERVED_VENUE_LATENCY"
        if submit_deadline is not None and time.time() > float(submit_deadline):
            return None, "EVALUATED_AFTER_ORDER_WINDOW"
        if live_orders_allowed(engine_id):
            return await self._live_fill(symbol, side, qty, limit, filters)
        submitted = time.time()
        await asyncio.sleep(self.latency[side])
        book = await self._shared_book(symbol, priority="entry" if buy else "exit")
        if not book or not book.bids or not book.asks:
            return None, "NO_FRESH_ARRIVAL_BOOK"
        observed_at = time.time()
        freshness = assess_book_freshness(symbol, book, now=observed_at)
        if freshness["freshness_result"] != FRESHNESS_FRESH:
            return None, "NO_FRESH_ARRIVAL_BOOK"
        identity = book.last_update_id
        if identity is None:
            return None, "NO_ARRIVAL_BOOK_ID"
        key = symbol, side
        previous, used = self.used.get(key, (None, {}))
        if identity != previous:
            used = {}
        execution = _depth_fill(book.asks if buy else book.bids, qty, limit, filters, used, buy=buy)
        if execution is None:
            return None, "PAPER_IOC_UNFILLED"
        qty, price, allocated = execution
        for px, size in allocated:
            used[px] = used.get(px, 0.0) + size
        self.used[key] = identity, used
        # Arrival books are observations, not committed fills. Never write a
        # comparison-arm fill or a fill before the primary ledger commits.
        # The confirmed-fill backfill reads only the primary paper ledger.
        if not self.structural:
            receipt = {
                "symbol": symbol,
                "ts": observed_at,
                "bid": float(book.bids[0][0]),
                "ask": float(book.asks[0][0]),
                "role": "quote",
                "source": "paper_executable_quote",
                "bid_qty": _book_liquidity(book.bids),
                "ask_qty": _book_liquidity(book.asks),
                "bid_levels": book.bids,
                "ask_levels": book.asks,
                "book_age_sec": (float(freshness["book_age_ms"]) / 1000.0 if freshness.get("book_age_ms") is not None else None),
            }
            pending = self._arrival_receipts.get()
            if pending is not None:
                pending.append(receipt)
            else:
                try:
                    from backend.services.decision_book_tape import record_paper_executable

                    await asyncio.to_thread(record_paper_executable, str(self.market), **receipt)
                except Exception:
                    logger.debug("EXECUTABLE_ARRIVAL_RECORD_FAILED", exc_info=True)
        return (qty, price, qty * price * taker_fee_for(symbol, observed_at), submitted, observed_at), ""

    @staticmethod
    def _trade(db, engine, symbol, setup, side, opportunity, fill, *, reason=None, pnl=None) -> int:
        qty, price, fee, submitted, filled = fill
        cur = db.execute(
            """
            INSERT INTO paper_trades(engine_id,symbol,setup,side,quantity,price,fee,timestamp,submitted,filled,opportunity,exit_reason,pnl,code_sha)
            VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)
        """,
            (engine, symbol, setup, side, qty, price, fee, _iso(filled), submitted, filled, opportunity, reason, pnl, _trade_code_sha(db)),
        )
        return int(cur.lastrowid or 0)

    async def _record_universe_quotes(self, *, captured: set[str] | None = None, capture_minute: int | None = None) -> int:
        """Store fresh books; retry only missing symbols in a scheduler minute."""
        stored = 0
        for symbol in ("BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT"):
            if captured is not None and symbol in captured:
                continue
            try:
                book = await asyncio.wait_for(self._shared_book(symbol, priority="exit"), timeout=4)
            except Exception:
                logger.debug("EXECUTABLE_QUOTE_BOOK_FAILED symbol=%s", symbol, exc_info=True)
                continue
            if not book or not getattr(book, "bids", None) or not getattr(book, "asks", None):
                continue
            try:
                from backend.services.decision_book_tape import record_paper_executable

                observed_at = time.time()
                freshness = assess_book_freshness(symbol, book, now=observed_at)
                if freshness["freshness_result"] != FRESHNESS_FRESH:
                    continue
                if await asyncio.to_thread(
                    record_paper_executable,
                    str(self.market),
                    symbol=symbol,
                    ts=observed_at,
                    bid=float(book.bids[0][0]),
                    ask=float(book.asks[0][0]),
                    role="quote",
                    source="paper_executable_quote",
                    bid_qty=_book_liquidity(book.bids),
                    ask_qty=_book_liquidity(book.asks),
                    bid_levels=book.bids,
                    ask_levels=book.asks,
                    book_age_sec=freshness["book_age_ms"] / 1000.0,
                ):
                    stored += 1
                    if captured is not None and (capture_minute is None or int(observed_at // 60) == capture_minute):
                        captured.add(symbol)
            except Exception:
                logger.debug("EXECUTABLE_QUOTE_RECORD_FAILED symbol=%s", symbol, exc_info=True)
        return stored if captured is None else len(captured)

    async def entries(self, bar, resolve_ask, cfg, *, evaluated_at: float | None = None):
        async with self.entry_lock:
            if not decision_engine_enabled() or not await asyncio.to_thread(self._bar_due, bar):
                return True
            from backend.services.verified_alpha_signals import synchronized_bar_ready

            ready = await asyncio.to_thread(synchronized_bar_ready, str(self.market), int(bar))
            if ready is False:
                for _ in range(20):
                    await asyncio.sleep(0.4)
                    ready = await asyncio.to_thread(synchronized_bar_ready, str(self.market), int(bar))
                    if ready is not False:
                        break
            if ready is False:
                return False
            comparison = await self._comparison_runner()
            if comparison is None:
                await self._entries(bar, resolve_ask, cfg, evaluated_at=evaluated_at)
                return True
            blocked, candidates = await self._entry_inputs(bar)
            await comparison.entries(bar, resolve_ask, cfg, blocked, candidates, evaluated_at=evaluated_at)
            return True

    async def _entry_inputs(self, bar):
        from backend.services.day_v2.config import DAY_V2_ENABLED

        blocked = await asyncio.to_thread(_operator_blocks, self.market)
        as_of = float(bar) + 60.0
        day_close = int(as_of) % 900 == 0
        btc = await asyncio.to_thread(evaluate_paper_btc_signals, str(self.market), bar, now_ts=as_of)
        candidates = {}
        scan_rows: dict[str, dict] = {}
        for engine, evaluator in ((DAY, evaluate_day_verified_signals), (SCALP, evaluate_scalp_verified_signals)):
            if engine == DAY and not DAY_V2_ENABLED:
                continue
            if engine == DAY and not day_close:
                candidates[DAY] = []
                scan_rows[DAY] = {
                    "engine_id": DAY,
                    "reason": "WAITING_FOR_15M_CLOSE",
                    "qualified": [],
                    "clock": "15m",
                    "horizons": ["15m", "1h", "2h", "4h", "6h", "12h", "24h"],
                }
                continue
            if engine == SCALP:
                scanned = await asyncio.to_thread(evaluate_scalp_scan, str(self.market), now_ts=as_of)
                signals = list(scanned.get("signals") or [])
                scan_rows[engine] = dict(scanned.get("evidence") or {})
                scan_rows[engine]["clock"] = "1m"
                scan_rows[engine]["inputs"] = ["1m", "5m", "spread", "tape", "recent_volume"]
            else:
                signals = await asyncio.to_thread(evaluator, str(self.market), now_ts=as_of)
                scan_rows[engine] = {
                    "engine_id": engine,
                    "reason": "QUALIFIED" if signals else "NO_QUALIFYING_OPPORTUNITY",
                    "qualified": [getattr(sig, "symbol", "") for sig in signals],
                    "clock": "15m",
                    "lead_lag": [{"symbol": getattr(sig, "symbol", ""), "setup": getattr(sig, "setup", ""), "detail": getattr(sig, "detail", "")} for sig in signals],
                }
            signals = [sig for sig in signals if sig.bar_open_ts == bar]
            if engine in btc and (engine != DAY or day_close):
                signals.append(btc[engine])
            candidates[engine] = signals
        self._pending_scan_rows = scan_rows
        self._pending_scan_bar = int(bar)
        if DAY in candidates and day_close:
            from backend.services.paper_position_management import discovery_day_signals, structure_day_signals

            present = {getattr(sig, "opportunity_id", None) for sig in candidates[DAY]}
            structure = await asyncio.to_thread(structure_day_signals, str(self.market), int(bar), now_ts=as_of)
            discovery = await asyncio.to_thread(discovery_day_signals, str(self.market), int(bar), now_ts=as_of)
            for extra in (*structure, *discovery):
                if extra.opportunity_id not in present:
                    candidates[DAY].append(extra)
                    present.add(extra.opportunity_id)
            day_scan = scan_rows.setdefault(DAY, {"engine_id": DAY})
            day_scan["qualified"] = [getattr(sig, "symbol", "") for sig in candidates[DAY]]
            day_scan["reason"] = "QUALIFIED" if candidates[DAY] else "NO_QUALIFYING_OPPORTUNITY"
            day_scan["clock"] = "15m"
            day_scan["inputs"] = ["15m", "1h", "4h"]
            day_scan["source_tape"] = ["1m"]
            day_scan["horizons"] = ["15m", "1h", "2h", "4h", "6h", "12h", "24h"]
            day_scan["structure"] = [{"symbol": getattr(sig, "symbol", ""), "setup": getattr(sig, "setup", ""), "detail": getattr(sig, "detail", "")} for sig in structure]
            day_scan["discovery"] = [{"symbol": getattr(sig, "symbol", ""), "setup": getattr(sig, "setup", ""), "detail": getattr(sig, "detail", "")} for sig in discovery]
            try:
                from backend.services.verified_alpha_signals import DAY_BTC_15M_MIN_RET, _day_closed_15m_bars, expected_last_closed_open, htf_series_is_current

                btc_15 = _day_closed_15m_bars(str(self.market), "BTCUSDT", as_of=as_of, limit=4)
                last_open = float(btc_15[-1][0]) if btc_15 else None
                day_scan["btc_15m_open"] = last_open
                day_scan["btc_15m_current"] = bool(last_open is not None and htf_series_is_current(last_open, as_of, 900))
                day_scan["expected_15m_open"] = expected_last_closed_open(as_of, 900)
                if len(btc_15) >= 2 and float(btc_15[-2][4]) > 0.0:
                    day_scan["btc_15m_ret"] = float(btc_15[-1][4]) / float(btc_15[-2][4]) - 1.0
                    day_scan["btc_15m_gate"] = float(DAY_BTC_15M_MIN_RET)
            except Exception:
                logger.debug("DAY_SCAN_EVIDENCE_FAILED", exc_info=True)
        if self.market.is_file() and self.market.stat().st_size > 0:
            from backend.services.autonomous_research.discovery_and_evolution import evaluate_active_autonomous_signals

            for eng_key in list(candidates.keys()):
                present_ids = {getattr(sig, "opportunity_id", None) for sig in candidates[eng_key]}
                auto_sigs = await asyncio.to_thread(
                    evaluate_active_autonomous_signals,
                    str(self.market),
                    engine_id=eng_key,
                    bar_open_ts=int(bar),
                )
                for auto_sig in auto_sigs:
                    if auto_sig.opportunity_id not in present_ids:
                        candidates[eng_key].append(auto_sig)
                        present_ids.add(auto_sig.opportunity_id)
        return blocked, candidates

    def _record_engine_scans(self, bar: int) -> None:
        rows = getattr(self, "_pending_scan_rows", None) or {}
        if not rows:
            return
        now = time.time()

        def _write(db):
            for engine, evidence in rows.items():
                db.execute(
                    """
                    INSERT OR REPLACE INTO paper_engine_scans
                    (engine_id, bar_open, evaluated_at, reason, qualified_json, evidence_json)
                    VALUES (?,?,?,?,?,?)
                    """,
                    (
                        str(engine),
                        int(bar),
                        now,
                        str((evidence or {}).get("reason") or "NO_QUALIFYING_OPPORTUNITY"),
                        json.dumps((evidence or {}).get("qualified") or []),
                        json.dumps(evidence or {}, default=str),
                    ),
                )

        try:
            with _connect(self.path) as db, db:
                _write(db)
        except sqlite3.Error:
            logger.debug("PAPER_ENGINE_SCAN_WRITE_FAILED bar=%s", bar, exc_info=True)

    def _bar_due(self, bar):
        with _connect(self.path, read_only=True) as db:
            acct = db.execute("SELECT started,last_bar FROM paper_account").fetchone()
        return (acct["last_bar"] is None or bar > acct["last_bar"]) and bar + 60 > acct["started"]

    def _undecided_signals(self, signals):
        opp_ids = [s.opportunity_id for s in signals if hasattr(s, "opportunity_id")]
        if not opp_ids:
            return signals
        placeholders = ",".join("?" for _ in opp_ids)
        with _connect(self.path, read_only=True) as db:
            prior = {
                r[0]: (r[1], r[2])
                for r in db.execute(
                    f"SELECT opportunity, result, decision_at FROM paper_decisions WHERE opportunity IN ({placeholders})",
                    opp_ids,
                )
            }
        kept = []
        for sig in signals:
            if not hasattr(sig, "opportunity_id"):
                kept.append(sig)
                continue
            row = prior.get(sig.opportunity_id)
            if row is None or not _entry_decision_seals_opportunity(row[0], row[1], getattr(sig, "bar_close_ts", None)):
                kept.append(sig)
        return kept

    async def _entries(self, bar, resolve_ask, cfg, *, inputs=None, evaluated_at: float | None = None):
        if not decision_engine_enabled() or not await asyncio.to_thread(self._bar_due, bar):
            return
        if not self.structural and not self.background_quote_capture:
            await self._record_universe_quotes()
        blocked, candidates = await self._entry_inputs(bar) if inputs is None else inputs
        await asyncio.to_thread(self._record_engine_scans, int(bar))
        for engine, structural in candidates.items():
            signals = await asyncio.to_thread(self._undecided_signals, structural)
            if len(signals) >= 1 and not self.structural:
                signals = await asyncio.to_thread(self._decision_order, engine, bar + 60, signals)
            for sig in signals:
                # Serialize sizing, simulated depth use and the durable fill,
                # but give an already waiting exit pass the next lock turn.
                receipts = []
                token = self._arrival_receipts.set(receipts)
                try:
                    async with self.lock:
                        await self._candidate(
                            engine,
                            sig,
                            resolve_ask,
                            cfg,
                            blocked,
                            allow_orders=evaluated_at is None or float(evaluated_at) <= float(bar) + 60.0 + 180.0,
                            submit_deadline=None if evaluated_at is None else float(sig.bar_close_ts) + 180.0,
                        )
                finally:
                    self._arrival_receipts.reset(token)
                    await self._submit_exit_receipts(receipts)
            cadence = 300 if engine == SCALP else 900
            if not self.structural and int(bar) % cadence == 0 and self.market.is_file() and self.market.stat().st_size > 0:
                emitted_syms = {str(getattr(s, "symbol", "")) for s in structural}
                if len(emitted_syms) < 4:
                    from backend.services.autonomous_research.counterfactual_learning import record_bar_hold_observation
                    from backend.services.verified_alpha_signals import _load_closed_1m_bars

                    for hsym in ("BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT"):
                        if hsym in emitted_syms:
                            continue
                        hbars = await asyncio.to_thread(_load_closed_1m_bars, str(self.market), hsym, limit=2, as_of=float(bar + 60))
                        if hbars and hbars[-1][4] > 0:
                            await asyncio.to_thread(
                                record_bar_hold_observation,
                                str(self.path),
                                engine_id=engine,
                                symbol=hsym,
                                bar_open_ts=int(bar),
                                ref_price=float(hbars[-1][4]),
                                evaluated_at=time.time(),
                            )
        async with self.lock:
            await _paper_transaction(
                self.path,
                lambda db: db.execute("UPDATE paper_account SET last_bar=? WHERE id=1 AND (last_bar IS NULL OR last_bar<?)", (bar, bar)),
            )

    def _decision_order(self, engine, decision, signals):
        if not all(hasattr(sig, "opportunity_id") and hasattr(sig, "symbol") and hasattr(sig, "setup") for sig in signals):
            return signals
        ids = [sig.opportunity_id for sig in signals]
        with _connect(self.path, read_only=True) as db:
            previous = db.execute("SELECT chosen_json FROM paper_entry_priority WHERE engine_id=? AND decision_at=?", (engine, decision)).fetchone()
        if previous:
            remaining = {sig.opportunity_id: sig for sig in signals}
            ordered = [remaining.pop(key) for key in json.loads(previous[0]) if key in remaining]
            return ordered + list(remaining.values())
        deadline = time.time() + _ranking_budget_sec(float(decision))
        try:
            mode, ordered, forecasts = _paper_priority(
                self.learning,
                signals,
                decision,
                market_path=self.market,
                paper_path=self.path,
                residual=self.residual,
                deadline=deadline,
            )
        except TypeError:
            mode, ordered, forecasts = _paper_priority(self.learning, signals, decision)
        if time.time() >= deadline:
            ordered = list(signals)
        with _connect(self.path) as db, db:
            db.execute(
                "INSERT OR IGNORE INTO paper_entry_priority VALUES (?,?,?,?,?,?,?)",
                (engine, decision, time.time(), mode, json.dumps(ids), json.dumps([sig.opportunity_id for sig in ordered]), json.dumps(forecasts)),
            )
        return ordered

    async def _candidate(self, engine, sig, resolve_ask, cfg, blocked, *, allow_orders: bool = True, submit_deadline=None):
        def _read_candidate():
            with _connect(self.path, read_only=True) as db:
                prior = db.execute("SELECT result, decision_at FROM paper_decisions WHERE opportunity=?", (sig.opportunity_id,)).fetchone()
                if prior is not None and _entry_decision_seals_opportunity(prior[0], prior[1], getattr(sig, "bar_close_ts", None)):
                    return None
                return self._positions(db)

        positions = await asyncio.to_thread(_read_candidate)
        if positions is None:
            return
        active = [p for p in positions if p["engine_id"] == engine and not p["dust"]]
        now = time.time()
        result = "PAPER_OPERATOR_PAUSE" if blocked else ""
        if not result and (len(active) >= VERIFIED_MAX_CONCURRENT_PER_ENGINE or any(p["symbol"] == sig.symbol for p in active)):
            result = "PAPER_ENGINE_CAPACITY_OR_SYMBOL_OPEN"
        if not result and is_symbol_on_verified_cooldown(str(self.path), engine, sig.symbol, now_ts=now, mode="paper"):
            result = "PAPER_VERIFIED_COOLDOWN"
        fill = None
        sizing_context = {}
        if not result and not allow_orders:
            result = "EVALUATED_AFTER_ORDER_WINDOW"
        if not result:
            ask, age = await self._market_input(resolve_ask, sig.symbol)
            filters = await self._market_input(self.filters.get_symbol_filters, sig.symbol)
            if ask <= 0 or age is None or age > 30 or filters is None or filters.step_size <= 0:
                result = "STALE_ASK_OR_MISSING_FILTERS"
            else:

                def _read_budget():
                    with _connect(self.path, read_only=True) as db:
                        return self._budget(db, positions, engine, sig.symbol, ask, sig.atr_15m, filters, cfg)

                qty, budget = await asyncio.to_thread(_read_budget)
                base_qty = qty
                if engine == DAY and not self.structural:
                    expected_net = _stored_adaptive_expected_net(self.path, engine, sig)
                    if expected_net is not None and ask > 0:
                        from backend.services.adaptive_learning import day_size_mult

                        risk = max(float(sig.atr_15m or 0.0) / ask, 0.00066)
                        sized = _floor(qty * day_size_mult(expected_net, risk), filters.step_size)
                        min_notional = max(10.0, float(filters.min_notional or 0.0))
                        if qty * ask >= min_notional and sized * ask < min_notional:
                            sized = _floor(min_notional / ask, filters.step_size)
                            if sized * ask < min_notional:
                                sized = qty
                        qty = sized
                sizing_context = {
                    "decision_ask": ask,
                    "ask_age_seconds": age,
                    "available_budget": budget,
                    "requested_qty": qty,
                    "base_qty": base_qty,
                    "requested_size_ratio": qty / base_qty if base_qty > 0 else None,
                }
                if qty * ask < max(10, filters.min_notional):
                    result = "PAPER_BELOW_MINIMUM"
                else:

                    async def boundary(pre):
                        if engine != SCALP:
                            return True
                        stamp = time.time()
                        from backend.config.protected_execution import ORDERBOOK_MAX_AGE_SEC
                        from backend.services.day_order_flow_tape import read_tape

                        tape = await asyncio.to_thread(read_tape, sig.symbol, since_ts=stamp - ORDERBOOK_MAX_AGE_SEC)
                        floor = tape_ask_floor(tape, now=stamp, window_sec=ORDERBOOK_MAX_AGE_SEC)
                        edge = edge_at_order_boundary(
                            verified_scalp_executable_edge(),
                            arm_price=ask,
                            best_ask=max(pre.best_ask, floor or 0),
                            spread_pct=pre.spread_pct,
                            impact_pct=pre.price_impact_pct,
                        )
                        return edge is not None

                    use_boundary = boundary if (engine == SCALP or not self.structural) else None
                    fill, result = await self._try_fill(
                        sig.symbol,
                        "BUY",
                        qty,
                        ask,
                        filters,
                        budget=budget,
                        boundary=use_boundary,
                        submit_deadline=submit_deadline,
                        engine_id=engine,
                    )

        # A missing or stale book is a transient market-data miss. Sealing it
        # would burn the opportunity for the rest of the 15m bucket.
        if not fill and result in _TRANSIENT_ENTRY_RESULTS:
            return

        decision_epoch = round(float(sig.bar_close_ts))
        strategy = PAPER_SERIES.get(sig.setup) or sig.setup
        pred_id = canonical_prediction_id(str(strategy), sig.symbol, decision_epoch)
        sealed_at, model_digest, sealed_model = await asyncio.to_thread(_lookup_sealed_forecast, self.learning, PAPER_SERIES.get(sig.setup), sig.symbol, decision_epoch)
        decision_outcome = "PAPER_FILLED" if fill else result

        entry_ctx_dict: dict = {}
        if fill and not self.structural:
            try:
                sealed_mtf = sealed_model.get("mtf_context") if isinstance(sealed_model, dict) and isinstance(sealed_model.get("mtf_context"), dict) else None
                market_mtf = {}
                if sealed_mtf is None and self.market.is_file():

                    def _market_context():
                        with _connect(self.market, read_only=True) as mdb:
                            return _causal_mtf_from_db(mdb, float(decision_epoch) - 60.0)

                    market_mtf = await asyncio.to_thread(_market_context)
                ctx_dict, _ = _resolve_causal_mtf_context(sig.symbol, decision_epoch, sealed_mtf=sealed_mtf, market_mtf_map=market_mtf)
                if ctx_dict:
                    entry_ctx_dict.update(ctx_dict)
            except Exception:
                entry_ctx_dict = {}

        def _commit_candidate(db):
            nonlocal sealed_at, model_digest
            if not self.structural:
                pr_row = db.execute("SELECT forecasts_json FROM paper_entry_priority WHERE engine_id=? AND decision_at=?", (engine, decision_epoch)).fetchone()
                if pr_row and pr_row[0]:
                    pr_meta = (json.loads(pr_row[0]) or {}).get(sig.opportunity_id) or {}
                    if model_digest is None:
                        sealed_at = pr_meta.get("sealed_at", sealed_at)
                        model_digest = pr_meta.get("model_digest", model_digest)
                    if pr_meta:
                        for f_key in (
                            "expected_net",
                            "active_entry_residual",
                            "active_entry_samples",
                            "predictive_sd",
                            "n",
                            "mtf_live_adjustment",
                            "confirmed_forecast_error_samples",
                            "confirmed_contribution",
                            "counterfactual_contribution",
                            "hold_learning_contribution",
                            "posterior_estimate",
                            "continuation_advantage",
                            "continuation_rank_pull",
                            "role_learned_adjustment",
                            "regime_adjustment",
                            "regime_primary",
                            "counterfactual_adjustment",
                            "forecast_source",
                            "active_arm",
                            "day_context_tilt",
                            "forecast_calibration_adjustment",
                            "day_size_mult",
                            "day_intraday_context",
                            "mtf_state",
                            "htf_trend_score",
                            "rs_short_1h",
                            "rs_medium_4h",
                            "rs_long_24h",
                        ):
                            if f_key in pr_meta and f_key not in entry_ctx_dict:
                                entry_ctx_dict[f_key] = pr_meta[f_key]
                    if model_digest and "model_digest" not in entry_ctx_dict:
                        entry_ctx_dict["model_digest"] = model_digest
                    if pred_id and "prediction_id" not in entry_ctx_dict:
                        entry_ctx_dict["prediction_id"] = pred_id
            frozen = getattr(sig, "frozen_features", None)
            if isinstance(frozen, dict) and frozen:
                entry_ctx_dict["frozen_features"] = dict(frozen)
            entry_ctx_dict.update(sizing_context)
            entry_ctx_dict["setup"] = sig.setup
            entry_ctx_dict["atr_15m"] = float(getattr(sig, "atr_15m", 0.0) or 0.0)
            flow = _entry_flow_bar(self.market, sig.symbol, float(sig.bar_close_ts or now))
            if flow:
                entry_ctx_dict["order_flow_bar"] = flow
            entry_ctx_json = json.dumps(entry_ctx_dict, separators=(",", ":"), default=str) if entry_ctx_dict else None
            prior = db.execute("SELECT result, decision_at FROM paper_decisions WHERE opportunity=?", (sig.opportunity_id,)).fetchone()
            if prior is not None and _entry_decision_seals_opportunity(prior[0], prior[1], getattr(sig, "bar_close_ts", None)):
                return
            if prior is not None:
                db.execute("DELETE FROM paper_decisions WHERE opportunity=?", (sig.opportunity_id,))
            db.execute(
                "INSERT INTO paper_decisions VALUES (?,?,?,?,?,?,?)",
                (
                    sig.opportunity_id,
                    engine,
                    sig.symbol,
                    sig.setup,
                    sig.bar_close_ts,
                    now,
                    decision_outcome,
                ),
            )
            entry_order_id = None
            entry_fill_id = None
            chain_status = "DECISION_NOT_FUNDED"
            if fill:
                qty, price, fee, _, stamp = fill
                db.execute("UPDATE paper_account SET cash=cash-? WHERE id=1", (qty * price + fee,))
                db.execute(
                    "INSERT INTO paper_positions VALUES (?,?,?,?,?,?,?,?,?,?,0,NULL)",
                    (
                        engine,
                        sig.symbol,
                        sig.setup,
                        sig.opportunity_id,
                        stamp,
                        qty,
                        price,
                        fee,
                        price,
                        price,
                    ),
                )
                entry_fill_id = self._trade(db, engine, sig.symbol, sig.setup, "BUY", sig.opportunity_id, fill)
                entry_order_id = f"paper-buy:{pred_id}:{entry_fill_id}"
                chain_status = "ENTRY_FILLED"
                if not self.structural:
                    from backend.services.paper_position_management import stamp_position

                    stamp_position(
                        db,
                        opportunity=sig.opportunity_id,
                        engine_id=engine,
                        symbol=sig.symbol,
                        setup=sig.setup,
                        entry_price=price,
                        opened=stamp,
                        atr_15m=float(getattr(sig, "atr_15m", 0.0) or 0.0),
                        frozen=getattr(sig, "frozen_features", None) if isinstance(getattr(sig, "frozen_features", None), dict) else None,
                    )
            db.execute(
                """
                INSERT OR REPLACE INTO paper_execution_chain(
                    opportunity, prediction_id, decision_id, engine_id, strategy, symbol, setup,
                    decision_at, sealed_forecast_at, model_digest, decision_result,
                    entry_order_id, entry_fill_id, exit_order_ids_json, exit_fill_ids_json,
                    chain_status, closed_at, learning_id, entry_context_json
                ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,'[]','[]',?,NULL,NULL,?)
                """,
                (
                    sig.opportunity_id,
                    pred_id,
                    pred_id,
                    engine,
                    str(strategy),
                    sig.symbol,
                    sig.setup,
                    decision_epoch,
                    sealed_at,
                    model_digest,
                    decision_outcome,
                    entry_order_id,
                    entry_fill_id,
                    chain_status,
                    entry_ctx_json,
                ),
            )

        await _paper_transaction(self.path, _commit_candidate)

    async def exits(self, intervals):
        async with self.exit_lock:
            if not decision_engine_enabled():
                return
            comparison = await self._comparison_runner()
            if comparison is None:
                await self._exits(intervals)
            else:
                await comparison.exits(intervals)

    async def _exits(self, intervals):
        # Independent scheduler, same per-account mutation lock. No overlap
        # with an in-flight candidate, and no wait for entry feature/rank work.
        receipts = []
        token = self._arrival_receipts.set(receipts)
        try:
            async with self.lock:
                await self._exits_locked(intervals, receipts)
        finally:
            self._arrival_receipts.reset(token)
            # This is causal evidence captured at the real observation clock,
            # not an invented fill. Store it even if an exit write was locked.
            await self._submit_exit_receipts(receipts)

    async def _submit_exit_receipts(self, receipts):
        if not receipts:
            return
        from backend.services.decision_book_tape import record_paper_executable

        if not self.background_quote_capture:
            for receipt in receipts:
                try:
                    await asyncio.to_thread(record_paper_executable, str(self.market), **receipt)
                except Exception:
                    logger.warning("PAPER_RECEIPT_WRITE_FAILED", exc_info=True)
            return
        # Exactly one bounded writer for this account's receipt stream.
        # Backpressure happens only AFTER protective decisions and never
        # inside the account lock. No unbounded per-quote task creation.
        if self._receipt_queue is None:
            self._receipt_queue = asyncio.Queue(maxsize=128)
        if self._receipt_worker is None or self._receipt_worker.done():
            self._receipt_worker = asyncio.create_task(self._write_exit_receipts())
        for receipt in receipts:
            await self._receipt_queue.put(receipt)

    async def _write_exit_receipts(self):
        from backend.services.decision_book_tape import record_paper_executable

        queue = self._receipt_queue
        assert queue is not None
        while True:
            receipt = await queue.get()
            try:
                stored = False
                for attempt in range(3):
                    stored = await asyncio.to_thread(record_paper_executable, str(self.market), **receipt)
                    if stored:
                        break
                    await asyncio.sleep(0.05 * (attempt + 1))
                if not stored:
                    logger.warning("PAPER_EXIT_RECEIPT_NOT_WRITTEN symbol=%s opportunity=%s", receipt["symbol"], receipt.get("opportunity", ""))
            except Exception:
                logger.warning("PAPER_EXIT_RECEIPT_WRITE_FAILED", exc_info=True)
            finally:
                queue.task_done()

    async def stop_receipt_writer(self):
        if self._receipt_queue is not None:
            await self._receipt_queue.join()
        if self._receipt_worker is not None:
            self._receipt_worker.cancel()
            try:
                await self._receipt_worker
            except asyncio.CancelledError:
                pass
            self._receipt_worker = None

    async def _exits_locked(self, intervals, receipts):
        if not decision_engine_enabled():
            return

        def _read_positions():
            with _connect(self.path, read_only=True) as db:
                return self._positions(db)

        positions = await asyncio.to_thread(_read_positions)
        now = time.time()
        due = {p["engine_id"] for p in positions if now - self.last_exit_check.get(p["engine_id"], 0) >= intervals[p["engine_id"]]}
        cache = {}
        locked_engines: set[str] = set()
        for p in positions:
            if p["engine_id"] not in due:
                continue
            symbol = p["symbol"]
            if symbol not in cache:
                cache[symbol] = await self._shared_book(symbol, priority="exit")
            book = cache[symbol]
            if not book or not book.bids or not book.asks:
                locked_engines.add(p["engine_id"])
                continue
            observed_at = time.time()
            freshness = assess_book_freshness(symbol, book, now=observed_at)
            if freshness["freshness_result"] != FRESHNESS_FRESH:
                locked_engines.add(p["engine_id"])
                continue
            receipts.append(
                {
                    "symbol": symbol,
                    "ts": observed_at,
                    "bid": float(book.bids[0][0]),
                    "ask": float(book.asks[0][0]),
                    "role": "quote",
                    "engine": p["engine_id"],
                    "opportunity": p["opportunity"],
                    "source": "paper_executable_quote",
                    "bid_qty": _book_liquidity(book.bids),
                    "ask_qty": _book_liquidity(book.asks),
                    "bid_levels": tuple(tuple(level) for level in book.bids),
                    "ask_levels": tuple(tuple(level) for level in book.asks),
                    "book_age_sec": freshness["book_age_ms"] / 1000.0,
                }
            )
            mark = book.bids[0][0]
            low = min(mark, p["low"])
            try:
                if mark != p["mark"] or low != p["low"]:
                    await _paper_transaction(
                        self.path,
                        lambda db, mark=mark, low=low, opportunity=p["opportunity"]: db.execute(
                            "UPDATE paper_positions SET mark=?,low=? WHERE opportunity=?",
                            (mark, low, opportunity),
                        ),
                    )
                if not p["dust"]:
                    # Date the decision at its own observed book, not the
                    # beginning of a potentially long multi-position cycle.
                    await self._exit(p, mark, low, observed_at)
            except sqlite3.OperationalError as exc:
                if "locked" not in str(exc).lower():
                    raise
                logger.warning("PAPER_EXIT_DB_LOCKED symbol=%s opportunity=%s", symbol, p["opportunity"])
                locked_engines.add(p["engine_id"])
                continue
        for engine in due:
            if engine not in locked_engines:
                self.last_exit_check[engine] = now
        if due or now - getattr(self, "last_heartbeat", 0) >= min(intervals.values()):
            try:
                await _paper_transaction(
                    self.path,
                    lambda db: (self._pause(db, now), db.execute("UPDATE paper_account SET heartbeat=? WHERE id=1", (time.time(),))),
                )
            except sqlite3.OperationalError as exc:
                if "locked" not in str(exc).lower():
                    raise
                logger.warning("PAPER_HEARTBEAT_DB_LOCKED")
            else:
                self.last_heartbeat = now

    async def _exit(self, p, mark, low, now):
        from backend.services.paper_position_management import (
            MANAGED_LIFECYCLES,
            continuation_terminal,
            load_state,
            paper_hold_extremes,
            record_decision,
            structure_catastrophic_exit_allowed,
            structure_intact_hold_terminal,
            structure_learned_exit_terminal,
            update_excursion,
        )

        engine, symbol, setup, price = p["engine_id"], p["symbol"], p["setup"], p["entry_price"]
        exit_setup = BTC_PAPER_EXIT_SETUP.get(setup, setup)
        cost = 2 * taker_fee_for(symbol, now)
        prior_net = None
        observed_high, observed_low = mark, low
        prior_state = await _paper_transaction(self.path, lambda db: load_state(db, p["opportunity"]))
        if prior_state:
            observed_high, observed_low = await asyncio.to_thread(
                paper_hold_extremes,
                str(self.market),
                symbol,
                opened=float(p["opened"] or now),
                now=float(now),
                mark=float(mark),
                high_water=float(prior_state.get("high_water") or price),
                low_water=float(prior_state.get("low_water") or price),
            )
            low = min(float(low), float(observed_low)) if float(observed_low or 0.0) > 0 else low

        def _touch(db):
            touched = update_excursion(
                db,
                p["opportunity"],
                mark,
                price,
                cost,
                observed_high=observed_high,
                observed_low=observed_low,
            )
            prev = db.execute(
                "SELECT unrealized_net FROM paper_position_decisions WHERE opportunity=? AND evaluated_at<=? ORDER BY evaluated_at DESC LIMIT 1",
                (p["opportunity"], float(now) - 4.0),
            ).fetchone()
            regime = None
            if self.residual is not None:
                context_row = db.execute("SELECT entry_context_json FROM paper_execution_chain WHERE opportunity=?", (p["opportunity"],)).fetchone()
                if context_row and context_row[0]:
                    try:
                        regime = json.loads(context_row[0]).get("regime_primary")
                    except (ValueError, TypeError, AttributeError):
                        pass
            return touched, float(prev[0]) if prev and prev[0] is not None else None, regime

        state, prior_net, regime = await _paper_transaction(self.path, _touch)
        managed = bool(state and state.get("lifecycle") in MANAGED_LIFECYCLES)
        highest = float(state["high_water"]) if managed else price
        atr = float(state["atr_15m"] or 0.0) if managed else 0.0
        atr_1h = float(state["atr_1h"] or 0.0) if managed else 0.0
        anchor = float(state["anchor"] or 0.0) if managed else 0.0
        objective = float(state["objective"] or 0.0) if managed else 0.0
        # Same subtraction form as evaluate_day_v2_exit. The division form can
        # sit a few ulps lower, and a preserved terminal set equal to that net
        # then sells on the next comparison.
        unrealized = ((mark - price) / price - cost) if price > 0 else 0.0
        terminal = None
        hold_delta, hold_samples = 0.0, 0
        if managed:
            terminal = await asyncio.to_thread(
                continuation_terminal,
                str(self.market),
                engine_id=engine,
                symbol=symbol,
                setup=setup,
                entry=price,
                mark=mark,
                unrealized_net=unrealized,
                mfe=float(state["mfe"] or 0.0),
                mae=float(state["mae"] or 0.0),
                high_water=highest,
                age_sec=max(0.0, now - float(p["opened"] or now)),
                now=now,
                prev_net=prior_net,
            )
            if self.residual is not None and terminal is not None:
                delta, hold_samples = self.residual.adjustment(engine, "HOLD", symbol, setup, regime, now)
                # Convert incremental return on current liquidation to entry-price units.
                hold_delta = delta * (mark / price) * (1.0 - cost / 2)
                terminal += hold_delta
            if engine == DAY:
                from backend.services.day_intraday_context import day_multihour_hold_terminal, read_day_intraday_context

                context = await asyncio.to_thread(read_day_intraday_context, str(self.market), symbol, as_of=now)

                def day_terminal(value):
                    return day_multihour_hold_terminal(
                        context,
                        unrealized_net=unrealized,
                        terminal=value,
                        mfe=float(state["mfe"] or 0.0),
                        roundtrip_cost=cost,
                    )

                original = day_terminal(terminal - hold_delta) if hold_delta else None
                terminal = day_terminal(terminal)
                if original is not None and terminal is not None:
                    hold_delta = terminal - original
                terminal = structure_intact_hold_terminal(
                    str((state or {}).get("lifecycle") or ""),
                    mark=mark,
                    anchor=anchor,
                    unrealized_net=unrealized,
                    terminal=terminal,
                )
            await _paper_transaction(
                self.path,
                lambda db, terminal=terminal, opportunity=p["opportunity"]: db.execute(
                    "UPDATE paper_position_state SET continuation_net=? WHERE opportunity=?",
                    (terminal, opportunity),
                ),
            )
        if engine == DAY:
            outcome = evaluate_day_v2_exit(
                engine_id=engine,
                entry_price=price,
                current_price=mark,
                bar_low=low,
                highest_price=highest,
                atr_at_entry=atr,
                structural_anchor=anchor,
                target_price=objective,
                entry_time=p["opened"],
                estimated_roundtrip_cost=cost,
                setup=exit_setup,
                atr_1h_at_entry=atr_1h,
                objective_structural=objective,
                expected_terminal_net=structure_learned_exit_terminal(
                    str((state or {}).get("lifecycle") or ""),
                    max(0.0, now - float(p["opened"] or now)),
                    terminal,
                ),
                now=now,
            )
            if (
                outcome
                and outcome.get("reason") == "DAY_V2_CATASTROPHIC_PROTECTION"
                and not structure_catastrophic_exit_allowed(
                    str((state or {}).get("lifecycle") or ""),
                    max(0.0, now - float(p["opened"] or now)),
                )
            ):
                outcome = None
        else:
            pos = SimpleNamespace(engine_id=engine, entry_price=price, entry_thesis=exit_setup, highest_price=highest)
            outcome = evaluate_scalp_v2_exit(
                position=pos,
                current_price=mark,
                net_pnl_pct=unrealized,
                hold_minutes=(now - p["opened"]) / 60,
                bar_low=low,
                symbol=symbol,
                expected_terminal_net=terminal if managed else None,
            )
        reason = p["exit_reason"] or ((outcome or {}).get("reason") if (outcome or {}).get("action") == "sell" else None)
        if managed and not self.structural:
            await _paper_transaction(
                self.path,
                lambda db: record_decision(
                    db,
                    opportunity=p["opportunity"],
                    now=now,
                    action="sell" if reason else "hold",
                    reason=str(reason or (outcome or {}).get("reason") or "HOLD"),
                    unrealized_net=unrealized,
                    continuation_net=terminal,
                    lifecycle=str(state["lifecycle"]),
                    features={
                        "mark": mark,
                        "active_hold_residual": hold_delta,
                        "active_hold_samples": hold_samples,
                        "high_water": highest,
                        "low_water": float(state["low_water"] or mark),
                        "anchor": anchor,
                        "objective": objective,
                        "mfe": float(state["mfe"] or 0.0),
                        "mae": float(state["mae"] or 0.0),
                        "feature_ts": float(state["feature_ts"] or 0.0),
                    },
                ),
            )
        if not reason:
            return
        filters = await self._market_input(self.filters.get_symbol_filters, symbol)
        if filters is None or filters.step_size <= 0:
            return
        qty = _floor(p["quantity"], filters.step_size)
        await _paper_transaction(
            self.path,
            lambda db: db.execute(
                "UPDATE paper_positions SET exit_reason=?,dust=? WHERE opportunity=?",
                (reason, int(not _valid_amount(qty, mark, filters)), p["opportunity"]),
            ),
        )
        if not _valid_amount(qty, mark, filters):
            return
        fill, _ = await self._try_fill(symbol, "SELL", qty, mark, filters, engine_id=engine)
        if not fill:
            return
        sold, px, fee, _, exit_filled = fill
        entry_fee = p["remaining_entry_fee"] * sold / p["quantity"]
        net = sold * (px - price) - fee - entry_fee
        left = max(0, p["quantity"] - sold)

        def _settle(db):
            closed = False
            pnl_pct = None
            pnl_usd = None
            gross_pct = None
            exit_px = None
            context = None
            sell_fill_id = self._trade(db, engine, symbol, setup, "SELL", p["opportunity"], fill, reason=reason, pnl=net)
            db.execute("UPDATE paper_account SET cash=cash+? WHERE id=1", (sold * px - fee,))
            if left <= filters.step_size * 1e-8:
                db.execute("DELETE FROM paper_positions WHERE opportunity=?", (p["opportunity"],))
                closed = True
            else:
                dust_left = not _valid_amount(_floor(left, filters.step_size), mark, filters)
                db.execute(
                    "UPDATE paper_positions SET quantity=?,remaining_entry_fee=?,dust=? WHERE opportunity=?",
                    (
                        left,
                        max(0, p["remaining_entry_fee"] - entry_fee),
                        int(dust_left),
                        p["opportunity"],
                    ),
                )
                closed = bool(dust_left and left <= filters.step_size * 1.01)
            chain = db.execute(
                "SELECT prediction_id, exit_order_ids_json, exit_fill_ids_json, entry_context_json FROM paper_execution_chain WHERE opportunity=?",
                (p["opportunity"],),
            ).fetchone()
            if closed and not self.structural:
                legs = list(db.execute("SELECT side, quantity, price, fee, pnl FROM paper_trades WHERE opportunity=? ORDER BY filled, id", (p["opportunity"],)))
                if len(legs) >= 2 and legs[0]["side"] == "BUY" and legs[0]["quantity"] > 0:
                    s_qty = sum(float(x["quantity"]) for x in legs[1:] if x["side"] == "SELL")
                    b_basis = (float(legs[0]["quantity"]) * float(legs[0]["price"]) + float(legs[0]["fee"])) * (s_qty / float(legs[0]["quantity"]))
                    if b_basis > 0 and s_qty > 0:
                        sell_value = sum(float(x["quantity"]) * float(x["price"]) for x in legs[1:] if x["side"] == "SELL")
                        pnl_usd = sum(float(x["pnl"] or 0.0) for x in legs[1:] if x["side"] == "SELL")
                        exit_px = sell_value / s_qty
                        pnl_pct = pnl_usd / b_basis
                        gross_pct = exit_px / float(legs[0]["price"]) - 1.0
            if chain is not None:
                pred_id = str(chain["prediction_id"])
                exit_orders = json.loads(chain["exit_order_ids_json"] or "[]")
                exit_fills = json.loads(chain["exit_fill_ids_json"] or "[]")
                exit_orders.append(f"paper-sell:{pred_id}:{sell_fill_id}")
                exit_fills.append(sell_fill_id)
                db.execute(
                    """
                    UPDATE paper_execution_chain
                    SET exit_order_ids_json=?, exit_fill_ids_json=?, chain_status=?,
                        closed_at=CASE WHEN ? THEN ? ELSE closed_at END,
                        learning_id=CASE WHEN ? THEN ? ELSE learning_id END
                    WHERE opportunity=?
                    """,
                    (
                        json.dumps(exit_orders),
                        json.dumps(exit_fills),
                        "ROUND_TRIP_CLOSED" if closed else "EXIT_PARTIAL",
                        int(closed),
                        exit_filled,
                        int(closed),
                        f"paper-learn:{pred_id}:{p['opportunity']}",
                        p["opportunity"],
                    ),
                )
            if chain is not None and chain["entry_context_json"]:
                context = str(chain["entry_context_json"])
            return closed, pnl_pct, pnl_usd, gross_pct, exit_px, context

        fully_closed, tot_pnl_pct, tot_pnl_usd, tot_gross_pct, avg_exit_price, ctx_snap = await _paper_transaction(self.path, _settle)
        if fully_closed and not self.structural and tot_pnl_pct is not None:
            _record_paper_close_learning(
                market_path=self.market,
                engine=engine,
                symbol=symbol,
                setup=setup,
                opportunity=str(p["opportunity"]),
                opened=float(p["opened"] or exit_filled),
                closed=float(exit_filled),
                entry_price=float(price),
                exit_price=float(avg_exit_price),
                quantity=float(p["quantity"] or 0.0),
                net_usd=float(tot_pnl_usd),
                net_pct=float(tot_pnl_pct),
                reason=str(reason or ""),
                context=ctx_snap,
                mfe=float(state["mfe"]) if (managed and state and state.get("mfe") is not None) else None,
                mae=(float(state["mae"]) if (managed and state and state.get("mae") is not None) else (max(0.0, (price - low) / price) if price > 0 and low > 0 else None)),
            )
        if fully_closed and not self.structural and tot_pnl_pct is not None:
            try:
                from datetime import datetime, timezone
                from pathlib import Path

                from backend.services.ai_outcome_training_writer import entry_features_at_open, record_outcome_training_row

                market_file = Path(self.market)
                if not market_file.is_file() or market_file.stat().st_size <= 0:
                    raise RuntimeError("market ledger is not ready")
                opened_iso = datetime.fromtimestamp(float(p["opened"]), timezone.utc).isoformat()
                parsed_ctx = json.loads(ctx_snap) if ctx_snap else {}
                close_mfe = float(state["mfe"]) if (managed and state and state.get("mfe") is not None) else None
                close_mae = float(state["mae"]) if (managed and state and state.get("mae") is not None) else (max(0.0, (price - low) / price) if price > 0 and low > 0 else None)
                strategy_id = "day" if engine == DAY else "scalp"
                entry_feats = entry_features_at_open(str(self.market), symbol, opened_iso, strategy_id="day") if strategy_id == "day" else None
                trade_features = _trade_learning_features(parsed_ctx, entry_feats)
                record_outcome_training_row(
                    symbol=symbol,
                    opened_at_utc=opened_iso,
                    closed_at_utc=datetime.fromtimestamp(float(exit_filled), timezone.utc).isoformat(),
                    hold_seconds=max(0.0, float(exit_filled) - float(p["opened"] or exit_filled)),
                    entry_price=float(price),
                    exit_price=float(avg_exit_price),
                    net_profit_usd=float(tot_pnl_usd),
                    net_profit_pct=float(tot_pnl_pct),
                    gross_pnl_pct=float(tot_gross_pct),
                    close_reason=str(reason or ""),
                    strategy_id=strategy_id,
                    features_json=None if not entry_feats else str(entry_feats["features_json"]),
                    context_json=json.dumps(
                        {
                            "_feature_version": int(entry_feats["feature_version"] or 5) if entry_feats else None,
                            "feature_version": int(entry_feats["feature_version"] or 5) if entry_feats else None,
                            "feature_dim": int(entry_feats["feature_dim"] or 0) or None if entry_feats else None,
                            "decision_id": entry_feats.get("decision_id") if entry_feats else None,
                            "entry_features_from_inference": bool(entry_feats),
                            "setup": setup,
                            "engine_id": engine,
                            "mfe_pct": close_mfe,
                            "mae_pct": close_mae,
                            "trade_features": trade_features,
                        },
                        separators=(",", ":"),
                    ),
                    explainability={
                        "setup_type": setup,
                        "entry_thesis": setup,
                        "mfe_pct": close_mfe,
                        "mae_pct": close_mae,
                        "day_route_regime": parsed_ctx.get("regime_primary") or parsed_ctx.get("mtf_state") or parsed_ctx.get("market_regime"),
                        "raw_exit_reason": str(reason or ""),
                        "exit_trigger": str(reason or ""),
                        "canonical_exit_reason": _paper_recorded_exit_reason(str(reason or "")),
                    },
                    db_path=str(self.market),
                )
            except Exception:
                logger.warning("PAPER_TRAINING_ROW_WRITE_FAILED opportunity=%s", p.get("opportunity"), exc_info=True)
        if fully_closed and not self.structural and managed and tot_pnl_pct is not None:
            from backend.services.paper_position_management import record_managed_outcome

            with _connect(self.path) as db, db:
                record_managed_outcome(
                    db,
                    opportunity=p["opportunity"],
                    engine_id=engine,
                    symbol=symbol,
                    setup=setup,
                    lifecycle=str(state["lifecycle"]),
                    realized_net=float(tot_pnl_pct),
                    hold_seconds=max(0.0, float(exit_filled) - float(p["opened"] or exit_filled)),
                    exit_reason=str(reason),
                    now=now,
                )
        if fully_closed and not self.structural and tot_pnl_pct is not None:
            try:
                from backend.services.autonomous_research.counterfactual_learning import record_confirmed_forecast_error

                parsed_c = json.loads(ctx_snap) if ctx_snap else {}
                pred_net = parsed_c.get("expected_net")
                with _connect(self.path) as db, db:
                    record_confirmed_forecast_error(
                        db,
                        opportunity=p["opportunity"],
                        engine_id=engine,
                        symbol=symbol,
                        setup=setup,
                        regime_label=str(parsed_c.get("regime_primary") or parsed_c.get("mtf_state") or "unknown"),
                        exit_reason=str(reason or ""),
                        predicted_net=float(pred_net) if pred_net is not None else None,
                        realized_net=float(tot_pnl_pct),
                        mfe_pct=float(state["mfe"]) if (managed and state and state.get("mfe") is not None) else None,
                        mae_pct=max(0.0, (price - low) / price) if price > 0 and low > 0 else None,
                        hold_seconds=max(0.0, float(exit_filled) - float(p["opened"] or exit_filled)),
                        closed_at=float(exit_filled),
                    )
            except Exception:
                logger.debug("PAPER_FORECAST_ERROR_LOG_SKIPPED", exc_info=True)
        if fully_closed and not self.structural and tot_pnl_pct is not None and ctx_snap:
            try:
                from backend.services.market_role_outcome_learner import record_trade_outcome

                parsed_ctx = json.loads(ctx_snap)
                if parsed_ctx.get("mtf_state") or parsed_ctx.get("market_regime"):
                    record_trade_outcome(
                        str(self.path),
                        trade_id=f"paper-close:{p['opportunity']}",
                        buy_trade_id=p["opportunity"],
                        symbol=symbol,
                        strategy="day" if engine == DAY else "scalp",
                        realized_pnl_pct=float(tot_pnl_pct),
                        hold_seconds=max(0, round(float(exit_filled) - float(p["opened"]))),
                        exit_reason=str(reason),
                        mfe_pct=float(state["mfe"]) if (managed and state and state.get("mfe") is not None) else None,
                        mae_pct=max(0.0, (price - low) / price) if price > 0 and low > 0 else None,
                        market_regime=str(parsed_ctx.get("mtf_state") or parsed_ctx.get("market_regime") or "unknown"),
                        context_snapshot_json=ctx_snap,
                        execution_mode="paper",
                    )
            except Exception:
                logger.debug("PAPER_EXIT_ROLE_OUTCOME_SKIPPED", exc_info=True)
        if fully_closed and self.residual is not None:
            self.residual.refresh()


def _entry_decision_ask(market_path, symbol: str, as_of: float) -> float | None:
    """Last executable ask at or just before the decision. Learning and slippage only."""
    path = Path(market_path)
    if not path.is_file() or not as_of:
        return None
    stamp = datetime.fromtimestamp(float(as_of), timezone.utc).isoformat()
    floor = datetime.fromtimestamp(float(as_of) - 180.0, timezone.utc).isoformat()
    try:
        with sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=5) as conn:
            row = conn.execute(
                """
                SELECT best_ask FROM decision_book_tape
                WHERE symbol=? AND book_source='paper_executable_quote'
                  AND best_ask>0 AND ts_utc<=? AND ts_utc>=?
                ORDER BY ts_utc DESC LIMIT 1
                """,
                (str(symbol or "").replace("/", "").upper(), stamp, floor),
            ).fetchone()
    except sqlite3.Error:
        return None
    if row is None:
        return None
    try:
        ask = float(row[0])
    except (TypeError, ValueError):
        return None
    return ask if math.isfinite(ask) and ask > 0 else None


def _restore_execution_inputs(ctx: dict, *, buy, market_path, symbol: str, as_of: float) -> bool:
    """Put the quoted ask and base size on historical chains so capital and slippage can be measured."""
    changed = False
    if ctx.get("decision_ask") in (None, "", 0, 0.0):
        ask = _entry_decision_ask(market_path, symbol, as_of)
        if ask:
            ctx["decision_ask"] = ask
            changed = True
    if buy is None:
        return changed
    try:
        qty = float(buy["quantity"] or 0.0)
    except (TypeError, ValueError, KeyError):
        return changed
    if qty <= 0:
        return changed
    if ctx.get("requested_qty") in (None, "", 0, 0.0):
        ctx["requested_qty"] = qty
        changed = True
    if ctx.get("base_qty") in (None, "", 0, 0.0):
        try:
            mult = float(ctx.get("day_size_mult") or 1.0)
        except (TypeError, ValueError):
            mult = 1.0
        if math.isfinite(mult) and mult > 0:
            ctx["base_qty"] = qty / mult
            ctx["requested_size_ratio"] = qty / float(ctx["base_qty"])
            ctx["size_reconstructed"] = True
            changed = True
    return changed


def _backfill_paper_entry_learning_context(paper_db, market_path) -> int:
    """Restore causal entry features onto historical paper chains and training rows."""
    updated = 0
    try:
        rows = list(
            paper_db.execute(
                """
                SELECT opportunity, symbol, setup, decision_at, entry_context_json
                FROM paper_execution_chain
                """
            )
        )
    except sqlite3.Error:
        return 0
    states = {}
    try:
        for state in paper_db.execute("SELECT opportunity, setup, lifecycle, thesis, anchor, objective, atr_15m, atr_1h, feature_ts FROM paper_position_state"):
            states[str(state["opportunity"])] = state
    except sqlite3.Error:
        states = {}
    buys = {}
    try:
        for buy in paper_db.execute("SELECT opportunity, quantity, price, filled FROM paper_trades WHERE side='BUY'"):
            buys[str(buy["opportunity"] or "")] = buy
    except sqlite3.Error:
        buys = {}
    forecasts: dict[str, dict] = {}
    try:
        for row in paper_db.execute("SELECT forecasts_json FROM paper_entry_priority"):
            try:
                payload = json.loads(row["forecasts_json"] or "{}")
            except (TypeError, ValueError, json.JSONDecodeError):
                continue
            if isinstance(payload, dict):
                for opportunity, meta in payload.items():
                    if isinstance(meta, dict):
                        forecasts[str(opportunity)] = meta
    except sqlite3.Error:
        forecasts = {}
    for row in rows:
        opportunity = str(row["opportunity"] or "")
        try:
            ctx = json.loads(row["entry_context_json"] or "{}")
        except (TypeError, ValueError, json.JSONDecodeError):
            ctx = {}
        if not isinstance(ctx, dict):
            ctx = {}
        changed = False
        setup = str(row["setup"] or ctx.get("setup") or "")
        if setup and ctx.get("setup") != setup:
            ctx["setup"] = setup
            changed = True
        meta = forecasts.get(opportunity) or {}
        for key in (
            "day_intraday_context",
            "mtf_state",
            "htf_trend_score",
            "expected_net",
            "active_entry_residual",
            "active_entry_samples",
            "forecast_calibration_adjustment",
            "day_size_mult",
            "rs_short_1h",
            "rs_medium_4h",
            "rs_long_24h",
        ):
            if ctx.get(key) is None and meta.get(key) is not None:
                ctx[key] = meta[key]
                changed = True
        state = states.get(opportunity)
        if state is not None:
            if not ctx.get("atr_15m") and state["atr_15m"]:
                ctx["atr_15m"] = float(state["atr_15m"])
                changed = True
            if not ctx.get("frozen_features"):
                frozen = {
                    "pm_lifecycle": state["lifecycle"],
                    "pm_anchor": state["anchor"],
                    "pm_objective": state["objective"],
                    "pm_atr": state["atr_15m"],
                    "pm_atr_1h": state["atr_1h"],
                    "pm_feature_ts": state["feature_ts"],
                    "pm_thesis": state["thesis"] or setup,
                }
                if any(frozen[key] not in (None, "", 0, 0.0) for key in ("pm_anchor", "pm_objective", "pm_atr")):
                    ctx["frozen_features"] = frozen
                    changed = True
        if not ctx.get("order_flow_bar"):
            flow = _entry_flow_bar(market_path, str(row["symbol"] or ""), float(row["decision_at"] or 0.0))
            if flow:
                ctx["order_flow_bar"] = flow
                changed = True
        if _restore_execution_inputs(
            ctx,
            buy=buys.get(opportunity),
            market_path=market_path,
            symbol=str(row["symbol"] or ""),
            as_of=float(row["decision_at"] or 0.0),
        ):
            changed = True
        if not changed:
            continue
        paper_db.execute(
            "UPDATE paper_execution_chain SET entry_context_json=? WHERE opportunity=?",
            (json.dumps(ctx, separators=(",", ":"), default=str), opportunity),
        )
        updated += 1
    _backfill_training_trade_features(market_path, paper_db)
    return updated


def _backfill_training_trade_features(market_path, paper_db) -> None:
    """Copy restored paper entry features onto DAY/SCALP training rows."""
    path = Path(market_path)
    if not path.is_file() or path.stat().st_size <= 0:
        return
    closes = {}
    try:
        for row in paper_db.execute(
            """
            SELECT t.opportunity, t.symbol, t.engine_id, t.timestamp, t.exit_reason, c.entry_context_json
            FROM paper_trades t
            JOIN paper_execution_chain c ON c.opportunity = t.opportunity
            WHERE UPPER(t.side)='SELL'
            """
        ):
            closes[(str(row["symbol"]), str(row["timestamp"]))] = row
    except sqlite3.Error as exc:
        logger.warning("PAPER_TRAINING_FEATURE_BACKFILL_FAILED err=%s", exc)
        return
    if not closes:
        return
    last_error = None
    for attempt in range(6):
        try:
            with sqlite3.connect(str(path), timeout=15) as market:
                market.row_factory = sqlite3.Row
                market.execute("PRAGMA busy_timeout=15000")
                exists = market.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='ai_outcome_training_rows'").fetchone()
                if exists is None:
                    return
                for row in market.execute("SELECT id, symbol, closed_at_utc, strategy_id, context_json FROM ai_outcome_training_rows"):
                    strategy = str(row["strategy_id"] or "").strip().lower()
                    if strategy not in {"day", "scalp"}:
                        continue
                    symbol = str(row["symbol"] or "").replace("/", "").replace("-", "")
                    stamp = str(row["closed_at_utc"] or "")
                    match = None
                    for (close_symbol, close_stamp), close in closes.items():
                        if close_symbol.replace("/", "").replace("-", "") != symbol:
                            continue
                        if close_stamp == stamp or close_stamp[:19] == stamp[:19]:
                            match = close
                            break
                    if match is None:
                        continue
                    try:
                        ctx = json.loads(row["context_json"] or "{}")
                    except (TypeError, ValueError, json.JSONDecodeError):
                        ctx = {}
                    if not isinstance(ctx, dict):
                        ctx = {}
                    existing = ctx.get("trade_features") if isinstance(ctx.get("trade_features"), dict) else {}
                    if existing.get("frozen_features") and existing.get("order_flow_bar") and existing.get("setup"):
                        continue
                    try:
                        parsed = json.loads(match["entry_context_json"] or "{}")
                    except (TypeError, ValueError, json.JSONDecodeError):
                        parsed = {}
                    features = _trade_learning_features(parsed if isinstance(parsed, dict) else {}, None)
                    if not features:
                        continue
                    merged = dict(existing)
                    merged.update(features)
                    ctx["setup"] = ctx.get("setup") or parsed.get("setup")
                    ctx["engine_id"] = ctx.get("engine_id") or match["engine_id"]
                    ctx["trade_features"] = merged
                    market.execute(
                        "UPDATE ai_outcome_training_rows SET context_json=? WHERE id=?",
                        (json.dumps(ctx, separators=(",", ":"), default=str), int(row["id"])),
                    )
                _repair_paper_training_exit_labels(market, closes)
                market.commit()
            return
        except sqlite3.Error as exc:
            last_error = exc
            time.sleep(0.4 * (attempt + 1))
    if last_error is not None:
        logger.warning("PAPER_TRAINING_FEATURE_BACKFILL_FAILED err=%s", last_error)


def _paper_recorded_exit_reason(reason: str) -> str:
    """Map a verified-paper engine trigger to the shared learning/reporting label."""
    from backend.services.day_v2.live_exit_evaluator import day_v2_recorded_exit_reason
    from backend.services.scalp_v2.exit_evaluator import scalp_v2_recorded_exit_reason

    trigger = str(reason or "").strip()
    return scalp_v2_recorded_exit_reason(trigger) or day_v2_recorded_exit_reason(trigger) or trigger


def _repair_paper_training_exit_labels(market, closes) -> None:
    """Restore DAY/SCALP training labels that defaulted to NET_PROFIT_EXIT / FEATURE_HEALTH_WEAK."""
    from backend.services.day_outcome_attribution import classify_outcome_reason

    cols = {str(r[1]) for r in market.execute("PRAGMA table_info(ai_outcome_training_rows)")}
    if "score_components_json" not in cols:
        return
    for row in market.execute(
        """
        SELECT id, symbol, closed_at_utc, strategy_id, context_json, score_components_json, net_pnl_pct, hold_seconds
        FROM ai_outcome_training_rows
        """
    ):
        strategy = str(row["strategy_id"] or "").strip().lower()
        if strategy not in {"day", "scalp"}:
            continue
        symbol = str(row["symbol"] or "").replace("/", "").replace("-", "")
        stamp = str(row["closed_at_utc"] or "")
        match = None
        for (close_symbol, close_stamp), close in closes.items():
            if close_symbol.replace("/", "").replace("-", "") != symbol:
                continue
            if close_stamp == stamp or close_stamp[:19] == stamp[:19]:
                match = close
                break
        if match is None:
            continue
        sell_reason = ""
        try:
            sell_reason = str(match["exit_reason"] or "")
        except (IndexError, KeyError):
            sell_reason = ""
        if not sell_reason:
            continue
        try:
            score = json.loads(row["score_components_json"] or "{}")
        except (TypeError, ValueError, json.JSONDecodeError):
            score = {}
        if not isinstance(score, dict):
            score = {}
        canonical = _paper_recorded_exit_reason(sell_reason)
        try:
            ctx = json.loads(row["context_json"] or "{}")
        except (TypeError, ValueError, json.JSONDecodeError):
            ctx = {}
        if not isinstance(ctx, dict):
            ctx = {}
        explain = {
            "setup_type": ctx.get("setup") or score.get("setup_type"),
            "entry_thesis": ctx.get("setup") or score.get("entry_thesis"),
            "mfe_pct": ctx.get("mfe_pct"),
            "mae_pct": ctx.get("mae_pct"),
            "raw_exit_reason": sell_reason,
            "canonical_exit_reason": canonical,
            "day_route_regime": score.get("day_route_regime"),
        }
        attribution = classify_outcome_reason(
            explainability=explain,
            net_profit_pct=row["net_pnl_pct"],
            close_reason=sell_reason,
            hold_seconds=row["hold_seconds"],
        )
        already = score.get("canonical_exit_reason") == canonical and score.get("raw_exit_reason") == sell_reason and score.get("outcome_attribution_reason") == attribution
        if already:
            continue
        score["close_reason"] = sell_reason
        score["exit_reason_raw"] = sell_reason
        score["raw_exit_reason"] = sell_reason
        score["exit_reason_canonical"] = canonical
        score["canonical_exit_reason"] = canonical
        score["outcome_attribution_reason"] = attribution
        market.execute(
            "UPDATE ai_outcome_training_rows SET score_components_json=? WHERE id=?",
            (json.dumps(score, separators=(",", ":"), default=str), int(row["id"])),
        )


def _entry_flow_bar(market_path, symbol: str, as_of: float) -> dict | None:
    """Latest closed 15m flow bar at or before the decision. Learning context only."""
    path = Path(market_path)
    if not path.is_file() or path.stat().st_size <= 0:
        return None
    bus = str(symbol or "").replace("/", "").upper()
    try:
        with sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=5) as conn:
            conn.row_factory = sqlite3.Row
            row = conn.execute(
                """
                SELECT bar_open_epoch, trade_count, imbalance, notional_imbalance, cvd_qty, coverage_sec, flow_version
                FROM day_order_flow_bars
                WHERE symbol=? AND bar_sec=900 AND bar_open_epoch<=?
                ORDER BY bar_open_epoch DESC
                LIMIT 1
                """,
                (bus, int(as_of) - 900),
            ).fetchone()
    except sqlite3.Error:
        return None
    if row is None:
        return None
    return dict(row)


def _trade_learning_features(parsed: dict | None, entry_feats: dict | None) -> dict:
    """Indicators the verified engine actually used, plus the DAY 145 vector when present."""
    ctx = parsed if isinstance(parsed, dict) else {}
    out = {
        "setup": ctx.get("setup"),
        "atr_15m": ctx.get("atr_15m"),
        "frozen_features": ctx.get("frozen_features"),
        "mtf_state": ctx.get("mtf_state") or ctx.get("market_regime") or ctx.get("regime_primary"),
        "day_intraday_context": ctx.get("day_intraday_context"),
        "order_flow_bar": ctx.get("order_flow_bar"),
        "expected_net": ctx.get("expected_net"),
        "active_entry_residual": ctx.get("active_entry_residual"),
        "forecast_calibration_adjustment": ctx.get("forecast_calibration_adjustment"),
        "day_size_mult": ctx.get("day_size_mult"),
        "decision_ask": ctx.get("decision_ask"),
        "requested_size_ratio": ctx.get("requested_size_ratio"),
        "rs_1h": ctx.get("rs_1h"),
        "rs_4h": ctx.get("rs_4h"),
        "rs_24h": ctx.get("rs_24h"),
        "htf_trend_score": ctx.get("htf_trend_score"),
    }
    if entry_feats and entry_feats.get("features_json"):
        out["day_feature_dim"] = entry_feats.get("feature_dim")
        out["day_feature_version"] = entry_feats.get("feature_version")
    return {key: value for key, value in out.items() if value is not None}


def _record_paper_close_learning(
    *,
    market_path: str | Path,
    engine: str,
    symbol: str,
    setup: str,
    opportunity: str,
    opened: float,
    closed: float,
    entry_price: float,
    exit_price: float,
    quantity: float,
    net_usd: float,
    net_pct: float,
    reason: str,
    context: str | None,
    mfe: float | None,
    mae: float | None,
) -> None:
    """Write the shared learning sink and adaptive close update for a verified-paper exit."""
    try:
        from backend.services.strategy_version import DAY_STRATEGY_VERSION, SCALP_STRATEGY_VERSION
        from backend.services.trade_learning_writer import TradeLearningRecord, record_trade_outcome

        parsed = json.loads(context) if context else {}
        regime = str(parsed.get("regime_primary") or parsed.get("mtf_state") or parsed.get("market_regime") or "")
        good = float(net_usd) > 0.0
        record_trade_outcome(
            TradeLearningRecord(
                symbol=symbol,
                entry_timestamp=float(opened),
                exit_timestamp=float(closed),
                entry_price=float(entry_price),
                exit_price=float(exit_price),
                quantity=float(quantity),
                net_profit_usd=float(net_usd),
                net_profit_pct=float(net_pct),
                hold_seconds=max(0.0, float(closed) - float(opened)),
                close_reason=str(reason or ""),
                event_key=f"paper-close:{opportunity}",
                extra={
                    "good_trade": good,
                    "bad_trade": not good,
                    "lesson": "ai_captured_net_profit" if good else "ai_sell_did_not_realize_net_profit",
                    "source": str(reason or ""),
                    "setup": setup,
                    "engine_id": engine,
                    "mfe_pct": mfe,
                    "mae_pct": mae,
                    "regime": regime,
                },
                indicators_at_entry=_trade_learning_features(parsed, None),
                rank_data={
                    "setup": setup,
                    "engine_id": engine,
                    "expected_net": parsed.get("expected_net"),
                    "day_intraday_context": parsed.get("day_intraday_context"),
                },
            ),
            db_path=str(market_path),
            mode_override=_learning_mode(),
        )
        from backend.services.adaptive_learning import learn_from_close

        learn_from_close(
            str(market_path),
            engine=engine,
            symbol=symbol,
            setup=setup,
            regime=regime,
            strategy_version=DAY_STRATEGY_VERSION if engine == DAY else SCALP_STRATEGY_VERSION,
            net_pct=float(net_pct),
            mfe_pct=mfe,
            mae_pct=mae,
            hold_min=max(0.0, float(closed) - float(opened)) / 60.0,
            continuation=None,
            version_current=True,
            is_dust=False,
            entered_at=float(opened),
            now=float(closed),
            opportunity_id=opportunity,
            exit_reason=str(reason or ""),
            close_key=f"paper-close:{opportunity}",
        )
    except Exception:
        logger.warning("PAPER_CLOSE_LEARNING_SKIPPED opportunity=%s", opportunity, exc_info=True)


def backfill_paper_learning_outcomes(market_path: str | Path) -> int:
    """Write missing trade_learning_outcomes rows for verified-paper sells already closed."""
    path = ledger_path(market_path)
    if not path.is_file():
        return 0
    written = 0
    with _connect(path, read_only=True) as db:
        sells = db.execute(
            """
            SELECT s.engine_id, s.symbol, s.setup, s.opportunity, s.quantity, s.price, s.filled, s.pnl, s.exit_reason,
                   b.price AS entry_price, b.filled AS opened
            FROM paper_trades s
            LEFT JOIN paper_trades b ON b.opportunity=s.opportunity AND b.side='BUY'
            WHERE s.side='SELL' AND COALESCE(s.counts_toward_realized,1)=1 AND COALESCE(s.is_synthetic,0)=0
            ORDER BY s.filled
            """
        ).fetchall()
        contexts = {}
        if db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='paper_execution_chain'").fetchone():
            for row in db.execute("SELECT opportunity, entry_context_json FROM paper_execution_chain"):
                contexts[str(row["opportunity"] or "")] = row["entry_context_json"]
    from backend.services.trade_learning_writer import TABLE_NAME

    existing: set[str] = set()
    market = Path(market_path)
    if market.is_file():
        with sqlite3.connect(f"file:{market}?mode=ro", uri=True, timeout=5) as conn:
            if conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (TABLE_NAME,)).fetchone():
                cols = {str(r[1]) for r in conn.execute(f"PRAGMA table_info({TABLE_NAME})")}
                if "event_key" in cols:
                    existing = {str(r[0]) for r in conn.execute(f"SELECT event_key FROM {TABLE_NAME} WHERE event_key IS NOT NULL")}
    for row in sells:
        opportunity = str(row["opportunity"] or "")
        key = f"paper-close:{opportunity}"
        if not opportunity or key in existing:
            continue
        entry = float(row["entry_price"] or 0.0)
        qty = float(row["quantity"] or 0.0)
        pnl = float(row["pnl"] or 0.0)
        notional = qty * entry
        _record_paper_close_learning(
            market_path=market_path,
            engine=str(row["engine_id"]),
            symbol=str(row["symbol"]),
            setup=str(row["setup"] or ""),
            opportunity=opportunity,
            opened=float(row["opened"] or row["filled"] or 0.0),
            closed=float(row["filled"] or 0.0),
            entry_price=entry,
            exit_price=float(row["price"] or 0.0),
            quantity=qty,
            net_usd=pnl,
            net_pct=(pnl / notional) if notional > 0 else 0.0,
            reason=str(row["exit_reason"] or ""),
            context=contexts.get(opportunity),
            mfe=None,
            mae=None,
        )
        written += 1
        existing.add(key)
    return written


def status(market_path):
    path = ledger_path(market_path)
    is_enabled = enabled()
    if not path.is_file():
        return {
            "enabled": is_enabled,
            "mode": "paper",
            "real_orders_disabled": is_enabled,
            "adaptive_authority": "ACTIVE_PAPER",
            "shadow_mode": False,
            "tradable_assets": ["BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT"],
            "initialized": False,
        }
    with _connect(path, read_only=True) as db:
        account, equity = VerifiedPaper._equity(db)
        priority_exists = db.execute("SELECT 1 FROM sqlite_master WHERE name='paper_entry_priority'").fetchone()
        chain_exists = db.execute("SELECT 1 FROM sqlite_master WHERE name='paper_execution_chain'").fetchone()
        role_exists = db.execute("SELECT 1 FROM sqlite_master WHERE name='market_role_trade_outcomes'").fetchone()
        counts = {}
        for engine in (DAY, SCALP):
            eng_family = "day" if engine == DAY else "scalp"
            trades = dict(
                db.execute(
                    """
                SELECT count(*) fills,COALESCE(SUM(pnl),0) realized,COALESCE(SUM(fee),0) fees,COALESCE(SUM(side='BUY'),0) buys
                FROM paper_trades WHERE engine_id=?
            """,
                    (engine,),
                ).fetchone()
            )
            unrealized = 0.0
            for pos in db.execute("SELECT symbol, quantity, mark, entry_price, remaining_entry_fee FROM paper_positions WHERE engine_id=?", (engine,)):
                fee = float(taker_fee_for(pos["symbol"]))
                unrealized += float(pos["quantity"] or 0.0) * (float(pos["mark"] or 0.0) * (1.0 - fee) - float(pos["entry_price"] or 0.0)) - float(pos["remaining_entry_fee"] or 0.0)
            latest_priority = db.execute("SELECT decision_at, policy FROM paper_entry_priority WHERE engine_id=? ORDER BY decision_at DESC LIMIT 1", (engine,)).fetchone() if priority_exists else None
            last_shadow_row = (
                db.execute(
                    "SELECT COALESCE(MAX(decision_at), 0) FROM paper_entry_priority WHERE engine_id=? AND policy='ADAPTIVE_SHADOW_STRUCTURAL_FALLBACK'",
                    (engine,),
                ).fetchone()
                if priority_exists
                else None
            )
            last_shadow_at = int(last_shadow_row[0] or 0) if last_shadow_row else 0
            active_priority_since_cutover = (
                db.execute(
                    "SELECT count(*) FROM paper_entry_priority WHERE engine_id=? AND decision_at>? AND policy='ADAPTIVE_PAPER_PRIORITY'",
                    (engine, last_shadow_at),
                ).fetchone()[0]
                if priority_exists
                else 0
            )
            seen_role_tids: set[str] = set()
            for role_db_path in (path, Path(market_path).resolve()):
                if not role_db_path.is_file():
                    continue
                try:
                    with _connect(role_db_path, read_only=True) as rdb:
                        if rdb.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='market_role_trade_outcomes'").fetchone() is None:
                            continue
                        for r_tid in rdb.execute(
                            "SELECT trade_id FROM market_role_trade_outcomes WHERE execution_mode='paper' AND strategy=? AND trade_id LIKE 'paper-close:%'",
                            (eng_family,),
                        ):
                            if r_tid[0]:
                                seen_role_tids.add(str(r_tid[0]))
                except sqlite3.Error:
                    continue
            if seen_role_tids:
                learned_outcomes = len(seen_role_tids)
            elif role_exists:
                learned_outcomes = db.execute(
                    "SELECT count(*) FROM market_role_trade_outcomes WHERE execution_mode='paper' AND strategy=?",
                    (eng_family,),
                ).fetchone()[0]
            else:
                learned_outcomes = 0
            counts[engine] = trades | {
                "unrealized": unrealized,
                "decisions": dict(db.execute("SELECT result,count(*) FROM paper_decisions WHERE engine_id=? GROUP BY result", (engine,))),
                "btc_decisions": dict(db.execute("SELECT result,count(*) FROM paper_decisions WHERE engine_id=? AND symbol='BTCUSDT' GROUP BY result", (engine,))),
                "priority": dict(db.execute("SELECT policy,count(*) FROM paper_entry_priority WHERE engine_id=? GROUP BY policy", (engine,))) if priority_exists else {},
                "active_priority_since_cutover": active_priority_since_cutover,
                "shadow_fallbacks_active": 0,
                "latest_priority_policy": latest_priority[1] if latest_priority else None,
                "latest_priority_decision_at": latest_priority[0] if latest_priority else None,
                "paper_role_learned_outcomes": learned_outcomes,
                "adaptive_reorders": db.execute(
                    "SELECT count(*) FROM paper_entry_priority WHERE engine_id=? AND policy='ADAPTIVE_PAPER_PRIORITY' AND structural_json<>chosen_json",
                    (engine,),
                ).fetchone()[0]
                if priority_exists
                else 0,
            }
        chain_summary = dict(db.execute("SELECT chain_status, count(*) FROM paper_execution_chain GROUP BY chain_status").fetchall()) if chain_exists else {}
        from backend.services.paper_policy_comparison import comparison_status
        from backend.services.verified_paper_authority import read_verified_paper_view

        authority = read_verified_paper_view(market_path) or {}

        return {
            "enabled": is_enabled,
            "mode": "paper",
            "real_orders_disabled": is_enabled,
            "adaptive_authority": "ACTIVE_PAPER",
            "shadow_mode": False,
            "tradable_assets": ["BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT"],
            "initialized": True,
            "execution": "SIMULATED_PROTECTED_IOC",
            "principal": account["principal"],
            "cash": account["cash"],
            "equity": equity,
            "realized_pnl": authority.get("realized_pnl"),
            "high_water_mark": authority.get("high_water_mark"),
            "drawdown_fraction": authority.get("drawdown_fraction"),
            "entry_permitted": authority.get("entry_permitted"),
            "entry_block": authority.get("entry_block"),
            "entry_recovery": authority.get("entry_recovery"),
            "heartbeat": account["heartbeat"],
            "last_bar": account["last_bar"],
            "engines": counts,
            "positions": [dict(p) for p in VerifiedPaper._positions(db)],
            "decision_identity": chain_summary,
            "policy_comparison": comparison_status(path),
            "engine_scans": authority.get("engine_scans") or {},
        }
