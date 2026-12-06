"""Forward-only verified-alpha paper execution. No authenticated order transport."""

from __future__ import annotations

import asyncio
import json
import logging
import math
import os
import sqlite3
import time
from contextlib import closing
from datetime import datetime, timezone
from decimal import ROUND_FLOOR, Decimal
from pathlib import Path
from statistics import median
from types import SimpleNamespace

from backend.config.protected_execution import PROTECTED_LIMIT_ALLOW_PARTIAL
from backend.config.trading_economics import TAKER_FEE
from backend.config.trading_mode import TradingMode, TradingModeError, resolve_trading_mode
from backend.services.circuit_breaker_service import EQUITY_CIRCUIT_BREAKER_FRACTION, account_failsafe_tripped, read_persisted_entry_control
from backend.services.day_v2.live_exit_evaluator import evaluate_day_v2_exit
from backend.services.day_v2.ranking import clamp_to_sleeve
from backend.services.execution_adapter import PaperExecutionAdapter
from backend.services.paper_learning_contract import (
    BTC_PAPER_EXIT_SETUP,
    FORECAST_SPEC,
    PAPER_POSTERIOR,
    PAPER_SERIES,
    canonical_prediction_id,
)
from backend.services.protected_limit_execution import FRESHNESS_FRESH, _fetch_order_book, assess_book_freshness, run_protected_preflight
from backend.services.scalp_v2.executable_edge import edge_at_order_boundary, tape_ask_floor
from backend.services.scalp_v2.exit_evaluator import evaluate_scalp_v2_exit
from backend.services.scalp_v2.loss_breaker import _evaluate as evaluate_scalp_loss_breaker
from backend.services.sqlite_large_table_retention import disk_blocks_new_entries
from backend.services.two_engine_capital import compute_snapshot, get_capital_shares, scalp_order_notional
from backend.services.verified_alpha_signals import (
    DAY_LEAD_LAG_CATASTROPHIC_PCT,
    SCALP_VERIFIED_CATASTROPHIC_PCT,
    VERIFIED_MAX_CONCURRENT_PER_ENGINE,
    _parse_ts_epoch,
    evaluate_day_verified_signals,
    evaluate_paper_btc_signals,
    evaluate_scalp_verified_signals,
    is_symbol_on_verified_cooldown,
    verified_alpha_only_enabled,
    verified_scalp_executable_edge,
)

DAY = "DAY_V2"
SCALP = "SCALP_V2"
logger = logging.getLogger(__name__)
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
    counts_toward_realized INTEGER DEFAULT 1, is_synthetic INTEGER DEFAULT 0, mode TEXT DEFAULT 'paper'
);
CREATE TABLE IF NOT EXISTS paper_decisions(
    opportunity TEXT PRIMARY KEY, engine_id TEXT, symbol TEXT, setup TEXT, decision_at REAL, observed_at REAL, result TEXT
);
CREATE TABLE IF NOT EXISTS paper_entry_priority(
    engine_id TEXT NOT NULL, decision_at INTEGER NOT NULL, recorded_at REAL NOT NULL, policy TEXT NOT NULL,
    structural_json TEXT NOT NULL, chosen_json TEXT NOT NULL, forecasts_json TEXT NOT NULL,
    PRIMARY KEY(engine_id,decision_at)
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


def enabled() -> bool:
    if os.getenv("MYSTIC_VERIFIED_PAPER_ENABLED", "").lower() not in {"true", "1"}:
        return False
    try:
        mode = resolve_trading_mode()
    except TradingModeError:
        return False
    return (
        mode is TradingMode.PAPER
        and verified_alpha_only_enabled()
        and all(os.getenv(k, "").strip().lower() in {"", "false", "0", "no", "off"} for k in ("LIVE_EXECUTION", "LIVE_TRADES_ALLOWED", "FULL_LIVE_CONFIRMED", "SCALP_LIVE", "SCALP_LIVE_ARMED"))
    )


def ledger_path(market_path) -> Path:
    return Path(market_path).resolve().with_name("verified_paper_execution.db")


def _connect(path, *, read_only=False):
    conn = sqlite3.connect(f"{path.as_uri()}?mode=ro" if read_only else path, uri=read_only, timeout=5)
    conn.row_factory = sqlite3.Row
    return closing(conn)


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


def _operator_blocks(market_path):
    controls = read_persisted_entry_control(str(market_path))
    reason = str(controls["requested_kill_reason"])
    # The live financial breakers cannot measure this separate paper account.
    # Explicit operator stops and operational pauses still block paper entries.
    if controls.get("read_failed"):
        return True
    if controls.get("trading_paused_persisted") and controls.get("pause_reason") != "circuit_breaker_active":
        return True
    if controls["requested_kill_mode"] == "RESUME":
        return False
    return controls["requested_kill_mode"] != "PAUSE_BUYS" or reason.partition(" ")[0] not in {
        "CIRCUIT_BREAKER:DAILY_LOSS_FREEZE",
        "CIRCUIT_BREAKER:EQUITY_CIRCUIT_BREAKER",
        "CIRCUIT_BREAKER:ACCOUNT_FAILSAFE",
    }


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


def _paper_priority(path, signals, decision):
    """Use only the exact, pre-decision paper forecasts; never veto a signal.

    Unvalidated adaptive models (`economic_authority == 'SHADOW_ONLY'`) record full
    pre-decision forecasts for continuous economic evaluation while preserving
    structural order until net shared-capital economic lift is proven positive.
    """
    audit = {}
    if not path.is_file():
        return "STRUCTURAL_NO_FORECAST", signals, audit
    try:
        with closing(sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True, timeout=0)) as db:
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
                    if not isinstance(n, int) or not isinstance(weight_ids, list) or not (n == len(weight_ids) and n > 0):
                        continue
                    if not (math.isfinite(estimate) and math.isfinite(uncertainty) and uncertainty > 0):
                        continue
                except (KeyError, TypeError, ValueError, OverflowError):
                    continue
                pred_id = canonical_prediction_id(str(strategy), sig.symbol, int(decision))
                entry_audit = {
                    "prediction_id": pred_id,
                    "expected_net": estimate,
                    "predictive_sd": uncertainty,
                    "n": n,
                    "sealed_at": row[0],
                    "model_digest": row[2],
                }
                if "economic_authority" in model:
                    entry_audit["economic_authority"] = model["economic_authority"]
                if "active_arm" in model:
                    entry_audit["active_arm"] = model["active_arm"]
                if "mtf_estimate" in model:
                    entry_audit["mtf_estimate"] = model["mtf_estimate"]
                if isinstance(full_model.get("mtf_context"), dict):
                    entry_audit["mtf_state"] = full_model["mtf_context"].get("mtf_state")
                audit[sig.opportunity_id] = entry_audit
    except sqlite3.Error:
        return "STRUCTURAL_NO_FORECAST", signals, {}
    comparable = signals
    if len(audit) != len(signals):
        # A cold-start BTC trial must not disable the existing altcoin
        # comparison or jump ahead of the structural order without a score.
        comparable = [sig for sig in signals if sig.setup not in BTC_PAPER_EXIT_SETUP]
        if len(comparable) < 2 or any(sig.opportunity_id not in audit for sig in comparable):
            return "STRUCTURAL_INCOMPLETE_FORECASTS", signals, audit
    if any(audit[sig.opportunity_id].get("economic_authority") == "SHADOW_ONLY" for sig in comparable):
        return "ADAPTIVE_SHADOW_STRUCTURAL_FALLBACK", signals, audit
    ranked = sorted(comparable, key=lambda sig: -audit[sig.opportunity_id]["expected_net"])
    return "ADAPTIVE_PAPER_PRIORITY", ranked + [sig for sig in signals if sig not in comparable], audit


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
        self.lock = asyncio.Lock()
        self.used = {}
        self.last_exit_check = {}
        self.comparison = None
        self.compare = compare
        self.structural = _baseline_path is not None
        self._shared_inputs = None
        with _connect(self.path) as db, db:
            db.executescript(SCHEMA)
            cols = {r[1] for r in db.execute("PRAGMA table_info(paper_execution_chain)")}
            if "entry_context_json" not in cols:
                db.execute("ALTER TABLE paper_execution_chain ADD COLUMN entry_context_json TEXT")
            db.execute("INSERT OR IGNORE INTO paper_account VALUES (1,?,?,?,?,NULL,NULL)", (seed, seed, seed, time.time()))
        if not self.structural and self.market.is_file() and self.market.stat().st_size > 0:
            try:
                from backend.services.market_role_outcome_learner import sync_historical_outcomes_to_role_learner

                sync_historical_outcomes_to_role_learner(str(self.market), str(self.path))
            except Exception:
                logger.debug("PAPER_ROLE_LEARNER_SYNC_SKIPPED", exc_info=True)

    async def _market_input(self, fn, *args, **kwargs):
        if self._shared_inputs is not None:
            return await self._shared_inputs.get(fn, *args, **kwargs)
        return await fn(*args, **kwargs)

    async def _shared_book(self, symbol, *, priority):
        return await self._market_input(_fetch_order_book, symbol, priority=priority)

    async def _comparison_runner(self):
        if self.compare and self.comparison is None:
            try:
                from backend.services.paper_policy_comparison import PaperPolicyComparison

                self.comparison = await asyncio.to_thread(PaperPolicyComparison, self)
            except Exception:
                logger.exception("PAPER_COMPARISON_INIT_FAILED")
        return self.comparison

    @staticmethod
    def _positions(db):
        return list(db.execute("SELECT * FROM paper_positions ORDER BY opened,opportunity"))

    @staticmethod
    def _equity(db):
        account = db.execute("SELECT * FROM paper_account").fetchone()
        value = db.execute("SELECT COALESCE(SUM(mark*quantity*(1-?)),0) FROM paper_positions", (TAKER_FEE,)).fetchone()[0]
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

    def _pause(self, db, now):
        account, equity = self._equity(db)
        high = max(equity, account["high"])
        db.execute("UPDATE paper_account SET high=? WHERE id=1", (high,))
        daily = db.execute("SELECT COALESCE(SUM(pnl),0) FROM paper_trades WHERE timestamp>=?", (_iso(now)[:10],)).fetchone()[0]
        if daily <= -0.025 * equity or equity <= high * EQUITY_CIRCUIT_BREAKER_FRACTION or account_failsafe_tripped(equity, account["principal"]):
            return "PAPER_ACCOUNT_BREAKER"
        return ""

    def _scalp_paused(self, cfg, now):
        try:
            with _connect(self.path) as db, db:
                # Count a completed lot once, including all its partial exits.
                db.execute("""
                    CREATE TEMP VIEW paper_trades AS
                    SELECT min(t.id) id,t.engine_id,'SELL' side,sum(t.pnl) pnl,max(t.timestamp) timestamp,
                           1 counts_toward_realized,0 is_synthetic
                    FROM main.paper_trades t LEFT JOIN main.paper_positions p USING(opportunity)
                    WHERE t.side='SELL' AND (p.opportunity IS NULL OR p.dust=1)
                    GROUP BY t.engine_id,t.opportunity
                """)
                principal = db.execute("SELECT principal FROM paper_account").fetchone()[0]
                return evaluate_scalp_loss_breaker(
                    db,
                    principal=principal * get_capital_shares()[1],
                    daily_loss_limit_pct=cfg.daily_loss_limit_pct,
                    max_consec=cfg.max_consecutive_losses,
                    recovery_sec=cfg.breaker_recovery_sec,
                    epoch=cfg.circuit_breaker_epoch,
                    now=datetime.fromtimestamp(now, timezone.utc),
                ).halt
        except (sqlite3.Error, ValueError):
            return True

    async def _try_fill(self, symbol, side, qty, reference, filters, *, budget=math.inf, boundary=None):
        buy = side == "BUY"
        pre = await run_protected_preflight(
            symbol=symbol,
            side=side,
            quantity=qty,
            reference_price=reference,
            live_capable=True,
            mandatory_exit=not buy,
            allow_chunk=not buy,
            **({"fetch_book": self._shared_book} if self._shared_inputs is not None else {}),
        )
        if not pre.passed or pre.book_age_sec is None:
            return None, pre.reject_reason or "NO_VERIFIED_PREFLIGHT"
        if boundary is not None and not await boundary(pre):
            return None, "EDGE_DECAYED_AT_ORDER"
        limit = pre.protected_limit_price
        qty = min(qty, pre.executable_qty)
        if buy:
            qty = min(qty, budget / (limit * (1 + TAKER_FEE)))
        qty = _floor(qty, filters.step_size)
        if not _valid_amount(qty, limit, filters):
            return None, "VENUE_MINIMUM"
        if side not in self.latency:
            return None, "NO_OBSERVED_VENUE_LATENCY"
        submitted = time.time()
        await asyncio.sleep(self.latency[side])
        book = await self._shared_book(symbol, priority="entry" if buy else "exit")
        if not book or not book.bids or not book.asks or assess_book_freshness(symbol, book)["freshness_result"] != FRESHNESS_FRESH:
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
        return (qty, price, qty * price * TAKER_FEE, submitted, time.time()), ""

    @staticmethod
    def _trade(db, engine, symbol, setup, side, opportunity, fill, *, reason=None, pnl=None) -> int:
        qty, price, fee, submitted, filled = fill
        cur = db.execute(
            """
            INSERT INTO paper_trades(engine_id,symbol,setup,side,quantity,price,fee,timestamp,submitted,filled,opportunity,exit_reason,pnl)
            VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)
        """,
            (engine, symbol, setup, side, qty, price, fee, _iso(filled), submitted, filled, opportunity, reason, pnl),
        )
        return int(cur.lastrowid or 0)

    async def entries(self, bar, resolve_ask, cfg):
        async with self.lock:
            if not enabled() or not self._bar_due(bar):
                return
            comparison = await self._comparison_runner()
            if comparison is None:
                await self._entries(bar, resolve_ask, cfg)
                return
            blocked, candidates = await self._entry_inputs(bar)
            await comparison.entries(bar, resolve_ask, cfg, blocked, candidates)

    async def _entry_inputs(self, bar):
        from backend.services.day_v2.config import DAY_V2_ENABLED

        blocked = await asyncio.to_thread(_operator_blocks, self.market)
        btc = await asyncio.to_thread(evaluate_paper_btc_signals, str(self.market), bar)
        candidates = {}
        for engine, evaluator in ((DAY, evaluate_day_verified_signals), (SCALP, evaluate_scalp_verified_signals)):
            if engine == DAY and not DAY_V2_ENABLED:
                continue
            signals = await asyncio.to_thread(evaluator, str(self.market))
            signals = [sig for sig in signals if sig.bar_open_ts == bar]
            if engine in btc:
                signals.append(btc[engine])
            candidates[engine] = signals
        return blocked, candidates

    def _bar_due(self, bar):
        with _connect(self.path) as db:
            acct = db.execute("SELECT started,last_bar FROM paper_account").fetchone()
        return (acct["last_bar"] is None or bar > acct["last_bar"]) and bar + 60 > acct["started"]

    async def _entries(self, bar, resolve_ask, cfg, *, inputs=None):
        if not enabled() or not self._bar_due(bar):
            return
        blocked, candidates = await self._entry_inputs(bar) if inputs is None else inputs
        for engine, structural in candidates.items():
            signals = structural
            if len(signals) > 1 and not self.structural:
                signals = await asyncio.to_thread(self._decision_order, engine, bar + 60, signals)
            for sig in signals:
                await self._candidate(engine, sig, resolve_ask, cfg, blocked)
        with _connect(self.path) as db, db:
            db.execute("UPDATE paper_account SET last_bar=? WHERE id=1", (bar,))

    def _decision_order(self, engine, decision, signals):
        ids = [sig.opportunity_id for sig in signals]
        with _connect(self.path) as db, db:
            previous = db.execute("SELECT chosen_json FROM paper_entry_priority WHERE engine_id=? AND decision_at=?", (engine, decision)).fetchone()
            if previous:
                remaining = {sig.opportunity_id: sig for sig in signals}
                ordered = [remaining.pop(key) for key in json.loads(previous[0]) if key in remaining]
                return ordered + list(remaining.values())
            mode, ordered, forecasts = _paper_priority(self.learning, signals, decision)
            db.execute(
                "INSERT INTO paper_entry_priority VALUES (?,?,?,?,?,?,?)",
                (engine, decision, time.time(), mode, json.dumps(ids), json.dumps([sig.opportunity_id for sig in ordered]), json.dumps(forecasts)),
            )
        return ordered

    async def _candidate(self, engine, sig, resolve_ask, cfg, blocked):
        with _connect(self.path) as db:
            if db.execute("SELECT 1 FROM paper_decisions WHERE opportunity=?", (sig.opportunity_id,)).fetchone():
                return
            positions = self._positions(db)
        active = [p for p in positions if p["engine_id"] == engine and not p["dust"]]
        now = time.time()
        result = "PAPER_OPERATOR_PAUSE" if blocked else ""
        if not result:
            with _connect(self.path) as db, db:
                result = self._pause(db, now)
            if not result and engine == SCALP and self._scalp_paused(cfg, now):
                result = "PAPER_SCALP_BREAKER"
        if not result and disk_blocks_new_entries(str(self.path))[0]:
            result = "PAPER_DISK_PRESSURE"
        if not result and engine == DAY:
            from backend.services.portfolio_engine import MAX_TOTAL_OPEN_RISK_PCT

            risk = sum(p["quantity"] * p["entry_price"] * (DAY_LEAD_LAG_CATASTROPHIC_PCT if p["engine_id"] == DAY else SCALP_VERIFIED_CATASTROPHIC_PCT) for p in positions if not p["dust"])
            with _connect(self.path) as db:
                _, eq = self._equity(db)
            if risk >= eq * MAX_TOTAL_OPEN_RISK_PCT:
                result = "PAPER_RISK_CAP"
        if not result and (len(active) >= VERIFIED_MAX_CONCURRENT_PER_ENGINE or any(p["symbol"] == sig.symbol for p in active)):
            result = "PAPER_ENGINE_CAPACITY_OR_SYMBOL_OPEN"
        if not result and is_symbol_on_verified_cooldown(str(self.path), engine, sig.symbol, mode="paper"):
            result = "PAPER_VERIFIED_COOLDOWN"
        fill = None
        if not result:
            ask, age = await self._market_input(resolve_ask, sig.symbol)
            filters = await self._market_input(self.filters.get_symbol_filters, sig.symbol)
            if ask <= 0 or age is None or age > 30 or filters is None or filters.step_size <= 0:
                result = "STALE_ASK_OR_MISSING_FILTERS"
            else:
                with _connect(self.path) as db:
                    qty, budget = self._budget(db, positions, engine, sig.symbol, ask, sig.atr_15m, filters, cfg)
                if qty * ask < max(10, filters.min_notional):
                    result = "PAPER_BELOW_MINIMUM"
                else:

                    async def boundary(pre):
                        from backend.config.protected_execution import ORDERBOOK_MAX_AGE_SEC
                        from backend.services.day_order_flow_tape import read_tape

                        stamp = time.time()
                        tape = await asyncio.to_thread(read_tape, sig.symbol, since_ts=stamp - ORDERBOOK_MAX_AGE_SEC)
                        floor = tape_ask_floor(tape, now=stamp, window_sec=ORDERBOOK_MAX_AGE_SEC)
                        edge = edge_at_order_boundary(
                            verified_scalp_executable_edge(),
                            arm_price=ask,
                            best_ask=max(pre.best_ask, floor or 0),
                            spread_pct=pre.spread_pct,
                            impact_pct=pre.price_impact_pct,
                        )
                        return edge is not None and edge["eligible"]

                    fill, result = await self._try_fill(sig.symbol, "BUY", qty, ask, filters, budget=budget, boundary=boundary if engine == SCALP else None)

        decision_epoch = round(float(sig.bar_close_ts))
        strategy = PAPER_SERIES.get(sig.setup) or sig.setup
        pred_id = canonical_prediction_id(str(strategy), sig.symbol, decision_epoch)
        sealed_at, model_digest, _ = _lookup_sealed_forecast(self.learning, PAPER_SERIES.get(sig.setup), sig.symbol, decision_epoch)
        decision_outcome = "PAPER_FILLED" if fill else result

        with _connect(self.path) as db, db:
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
            entry_ctx_json = None
            if fill and not self.structural:
                try:
                    from backend.services.market_role_intelligence import get_cached_role_context

                    rctx = get_cached_role_context(sig.symbol)
                    if rctx is not None:
                        entry_ctx_json = json.dumps(rctx.to_dict(), separators=(",", ":"), default=str)
                except Exception:
                    entry_ctx_json = None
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

    async def exits(self, intervals):
        async with self.lock:
            if not enabled():
                return
            comparison = await self._comparison_runner()
            if comparison is None:
                await self._exits(intervals)
            else:
                await comparison.exits(intervals)

    async def _exits(self, intervals):
        if not enabled():
            return
        with _connect(self.path) as db:
            positions = self._positions(db)
        now = time.time()
        due = {p["engine_id"] for p in positions if now - self.last_exit_check.get(p["engine_id"], 0) >= intervals[p["engine_id"]]}
        cache = {}
        for p in positions:
            if p["engine_id"] not in due:
                continue
            symbol = p["symbol"]
            if symbol not in cache:
                cache[symbol] = await self._shared_book(symbol, priority="exit")
            book = cache[symbol]
            if not book or not book.bids or not book.asks or assess_book_freshness(symbol, book)["freshness_result"] != FRESHNESS_FRESH:
                continue
            mark = book.bids[0][0]
            low = min(mark, p["low"])
            with _connect(self.path) as db, db:
                db.execute("UPDATE paper_positions SET mark=?,low=? WHERE opportunity=?", (mark, low, p["opportunity"]))
            if not p["dust"]:
                await self._exit(p, mark, low, now)
        for engine in due:
            self.last_exit_check[engine] = now
        if due or now - getattr(self, "last_heartbeat", 0) >= min(intervals.values()):
            with _connect(self.path) as db, db:
                self._pause(db, now)
                db.execute("UPDATE paper_account SET heartbeat=? WHERE id=1", (time.time(),))
            self.last_heartbeat = now

    async def _exit(self, p, mark, low, now):
        engine, symbol, setup, price = p["engine_id"], p["symbol"], p["setup"], p["entry_price"]
        exit_setup = BTC_PAPER_EXIT_SETUP.get(setup, setup)
        if engine == DAY:
            outcome = evaluate_day_v2_exit(
                engine_id=engine,
                entry_price=price,
                current_price=mark,
                bar_low=low,
                highest_price=price,
                atr_at_entry=0,
                structural_anchor=0,
                target_price=0,
                entry_time=p["opened"],
                estimated_roundtrip_cost=2 * TAKER_FEE,
                setup=exit_setup,
                now=now,
            )
        else:
            pos = SimpleNamespace(engine_id=engine, entry_price=price, entry_thesis=exit_setup)
            outcome = evaluate_scalp_v2_exit(
                position=pos,
                current_price=mark,
                net_pnl_pct=mark / price - 1 - 2 * TAKER_FEE,
                hold_minutes=(now - p["opened"]) / 60,
                bar_low=low,
                symbol=symbol,
            )
        reason = p["exit_reason"] or ((outcome or {}).get("reason") if (outcome or {}).get("action") == "sell" else None)
        if not reason:
            return
        filters = await self._market_input(self.filters.get_symbol_filters, symbol)
        if filters is None or filters.step_size <= 0:
            return
        qty = _floor(p["quantity"], filters.step_size)
        with _connect(self.path) as db, db:
            db.execute("UPDATE paper_positions SET exit_reason=?,dust=? WHERE opportunity=?", (reason, int(not _valid_amount(qty, mark, filters)), p["opportunity"]))
        if not _valid_amount(qty, mark, filters):
            return
        fill, _ = await self._try_fill(symbol, "SELL", qty, mark, filters)
        if not fill:
            return
        sold, px, fee, _, exit_filled = fill
        entry_fee = p["remaining_entry_fee"] * sold / p["quantity"]
        net = sold * (px - price) - fee - entry_fee
        left = max(0, p["quantity"] - sold)
        is_dust_rem = False
        with _connect(self.path) as db, db:
            sell_fill_id = self._trade(db, engine, symbol, setup, "SELL", p["opportunity"], fill, reason=reason, pnl=net)
            db.execute("UPDATE paper_account SET cash=cash+? WHERE id=1", (sold * px - fee,))
            if left <= filters.step_size * 1e-8:
                db.execute("DELETE FROM paper_positions WHERE opportunity=?", (p["opportunity"],))
                fully_closed = True
            else:
                is_dust_rem = not _valid_amount(_floor(left, filters.step_size), mark, filters)
                db.execute(
                    "UPDATE paper_positions SET quantity=?,remaining_entry_fee=?,dust=? WHERE opportunity=?",
                    (
                        left,
                        max(0, p["remaining_entry_fee"] - entry_fee),
                        int(is_dust_rem),
                        p["opportunity"],
                    ),
                )
                fully_closed = bool(is_dust_rem and left <= filters.step_size * 1.01)
            chain = db.execute(
                "SELECT prediction_id, exit_order_ids_json, exit_fill_ids_json, entry_context_json FROM paper_execution_chain WHERE opportunity=?",
                (p["opportunity"],),
            ).fetchone()
            tot_pnl_pct = None
            if fully_closed and not self.structural:
                legs = list(db.execute("SELECT side, quantity, price, fee, pnl FROM paper_trades WHERE opportunity=? ORDER BY filled, id", (p["opportunity"],)))
                if len(legs) >= 2 and legs[0]["side"] == "BUY" and legs[0]["quantity"] > 0:
                    s_qty = sum(float(x["quantity"]) for x in legs[1:] if x["side"] == "SELL")
                    b_basis = (float(legs[0]["quantity"]) * float(legs[0]["price"]) + float(legs[0]["fee"])) * (s_qty / float(legs[0]["quantity"]))
                    if b_basis > 0:
                        tot_pnl_pct = sum(float(x["pnl"] or 0.0) for x in legs[1:] if x["side"] == "SELL") / b_basis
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
                        "ROUND_TRIP_CLOSED" if fully_closed else "EXIT_PARTIAL",
                        int(fully_closed),
                        exit_filled,
                        int(fully_closed),
                        f"paper-learn:{pred_id}:{p['opportunity']}",
                        p["opportunity"],
                    ),
                )
        if fully_closed and not self.structural and tot_pnl_pct is not None and self.market.is_file() and self.market.stat().st_size > 0:
            try:
                from backend.services.market_role_outcome_learner import (
                    record_trade_outcome,
                    sync_historical_outcomes_to_role_learner,
                )

                ctx_snap = str(chain["entry_context_json"]) if (chain is not None and chain["entry_context_json"]) else None
                if ctx_snap:
                    parsed_ctx = json.loads(ctx_snap)
                    record_trade_outcome(
                        str(self.market),
                        trade_id=f"paper-close:{p['opportunity']}",
                        buy_trade_id=p["opportunity"],
                        symbol=symbol,
                        strategy="day" if engine == DAY else "scalp",
                        realized_pnl_pct=float(tot_pnl_pct),
                        hold_seconds=max(0, round(float(exit_filled) - float(p["opened"]))),
                        exit_reason=str(reason),
                        mfe_pct=None,
                        mae_pct=max(0.0, (price - low) / price) if price > 0 and low > 0 else None,
                        market_regime=str(parsed_ctx.get("mtf_state") or parsed_ctx.get("market_regime") or "unknown"),
                        context_snapshot_json=ctx_snap,
                        execution_mode="paper",
                    )
                else:
                    sync_historical_outcomes_to_role_learner(str(self.market), str(self.path))
            except Exception:
                logger.debug("PAPER_EXIT_ROLE_OUTCOME_SKIPPED", exc_info=True)


def status(market_path):
    path = ledger_path(market_path)
    if not path.is_file():
        return {"enabled": enabled(), "mode": "paper", "initialized": False}
    with _connect(path, read_only=True) as db:
        account, equity = VerifiedPaper._equity(db)
        priority_exists = db.execute("SELECT 1 FROM sqlite_master WHERE name='paper_entry_priority'").fetchone()
        chain_exists = db.execute("SELECT 1 FROM sqlite_master WHERE name='paper_execution_chain'").fetchone()
        counts = {}
        for engine in (DAY, SCALP):
            trades = dict(
                db.execute(
                    """
                SELECT count(*) fills,COALESCE(SUM(pnl),0) realized,COALESCE(SUM(fee),0) fees,COALESCE(SUM(side='BUY'),0) buys
                FROM paper_trades WHERE engine_id=?
            """,
                    (engine,),
                ).fetchone()
            )
            unrealized = db.execute(
                "SELECT COALESCE(SUM(quantity*(mark*(1-?)-entry_price)-remaining_entry_fee),0) FROM paper_positions WHERE engine_id=?",
                (TAKER_FEE, engine),
            ).fetchone()[0]
            counts[engine] = trades | {
                "unrealized": unrealized,
                "decisions": dict(db.execute("SELECT result,count(*) FROM paper_decisions WHERE engine_id=? GROUP BY result", (engine,))),
                "btc_decisions": dict(db.execute("SELECT result,count(*) FROM paper_decisions WHERE engine_id=? AND symbol='BTCUSDT' GROUP BY result", (engine,))),
                "priority": dict(db.execute("SELECT policy,count(*) FROM paper_entry_priority WHERE engine_id=? GROUP BY policy", (engine,))) if priority_exists else {},
                "adaptive_reorders": db.execute(
                    "SELECT count(*) FROM paper_entry_priority WHERE engine_id=? AND policy='ADAPTIVE_PAPER_PRIORITY' AND structural_json<>chosen_json",
                    (engine,),
                ).fetchone()[0]
                if priority_exists
                else 0,
            }
        chain_summary = dict(db.execute("SELECT chain_status, count(*) FROM paper_execution_chain GROUP BY chain_status").fetchall()) if chain_exists else {}
        from backend.services.paper_policy_comparison import comparison_status

        return {
            "enabled": enabled(),
            "mode": "paper",
            "initialized": True,
            "execution": "SIMULATED_PROTECTED_IOC",
            "principal": account["principal"],
            "cash": account["cash"],
            "equity": equity,
            "heartbeat": account["heartbeat"],
            "last_bar": account["last_bar"],
            "engines": counts,
            "positions": [dict(p) for p in VerifiedPaper._positions(db)],
            "decision_identity": chain_summary,
            "policy_comparison": comparison_status(path),
        }
