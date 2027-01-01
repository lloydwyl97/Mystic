"""Forward paper policy comparison. Neither comparison arm can submit real orders."""

from __future__ import annotations

import asyncio
import json
import logging
import math
import sqlite3
import time

from backend.config.trading_economics import TAKER_FEE
from backend.services.verified_paper_execution import DAY, SCALP, VerifiedPaper, _connect

log = logging.getLogger(__name__)
ENGINES = (DAY, SCALP)
_MISSING_EXECUTION = {
    "STALE_ASK_OR_MISSING_FILTERS",
    "ORDERBOOK_MISSING",
    "ORDERBOOK_STALE",
    "NO_VERIFIED_PREFLIGHT",
    "NO_OBSERVED_VENUE_LATENCY",
    "NO_FRESH_ARRIVAL_BOOK",
    "NO_ARRIVAL_BOOK_ID",
}
_SCHEMA = """
CREATE TABLE IF NOT EXISTS policy_seed (
    id INTEGER PRIMARY KEY CHECK(id=1), seeded_at REAL NOT NULL, last_bar INTEGER,
    last_fill INTEGER NOT NULL, seed_json TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS policy_pairs (
    bar INTEGER PRIMARY KEY, observed_at REAL NOT NULL, coverage_gaps INTEGER NOT NULL,
    adaptive_json TEXT NOT NULL, structural_json TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS policy_episodes (
    engine_id TEXT NOT NULL, decision_at INTEGER NOT NULL, candidates_json TEXT NOT NULL,
    disposition TEXT NOT NULL, net_delta REAL, PRIMARY KEY(engine_id,decision_at)
);
CREATE INDEX IF NOT EXISTS idx_policy_pending ON policy_episodes(disposition) WHERE disposition='pending_close';
CREATE INDEX IF NOT EXISTS idx_policy_pending_all ON policy_episodes(disposition) WHERE disposition IN ('pending_close','intersection_pending_close');
"""


def _baseline_path(primary):
    return primary.with_name("verified_paper_structural.db")


def _measure(db, after_fill):
    account, equity = VerifiedPaper._equity(db)
    sleeves = {}
    for engine in ENGINES:
        realized, notional, fees = db.execute(
            """SELECT coalesce(sum(pnl), 0), coalesce(sum(quantity*price), 0), coalesce(sum(fee), 0)
               FROM paper_trades WHERE engine_id=? AND id>?""",
            (engine, after_fill),
        ).fetchone()
        unrealized = db.execute(
            "SELECT coalesce(sum(quantity*(mark*(1-?)-entry_price)-remaining_entry_fee),0) FROM paper_positions WHERE engine_id=?",
            (TAKER_FEE, engine),
        ).fetchone()[0]
        sleeves[engine] = {"realized": realized, "unrealized": unrealized, "turnover": notional, "fees": fees}
    return {"equity": equity, "cash": account["cash"], "engines": sleeves}


class SharedMarketInputs:
    """Share overlapping reads, never reuse a completed read at a later order boundary."""

    def __init__(self):
        self.tasks = {}

    async def get(self, fn, *args, **kwargs):
        key = (fn, args, tuple(sorted(kwargs.items())))
        task = self.tasks.get(key)
        if task is None or task.done():
            task = asyncio.create_task(fn(*args, **kwargs))
            self.tasks[key] = task
        try:
            return await asyncio.shield(task)
        finally:
            if task.done() and self.tasks.get(key) is task:
                self.tasks.pop(key)


class PaperPolicyComparison:
    def __init__(self, primary):
        self.primary = primary
        path = _baseline_path(primary.path)
        if path.is_symlink() or (path.exists() and any(p.exists() and path.samefile(p) for p in (primary.path, primary.market))):
            raise ValueError("structural ledger must not alias primary or market data")
        # A missing seed means no comparison ever committed. Clone cash, risk
        # state, inventory, cooldowns and loss history together before the fork.
        with _connect(path) as target:
            target.executescript(_SCHEMA)
            if target.execute("SELECT 1 FROM policy_seed").fetchone() is None:
                with _connect(primary.path, read_only=True) as source:
                    source.backup(target)
                target.executescript(_SCHEMA)
                last_fill = target.execute("SELECT coalesce(max(id),0) FROM paper_trades").fetchone()[0]
                last_bar = target.execute("SELECT last_bar FROM paper_account").fetchone()[0]
                last_bar = last_bar if last_bar is not None else int(time.time()) // 60 * 60 - 60
                with target:
                    target.execute("INSERT INTO policy_seed VALUES (1,?,?,?,?)", (time.time(), last_bar, last_fill, json.dumps(_measure(target, last_fill))))
            else:
                with _connect(primary.path, read_only=True) as adaptive_ro, target:
                    _reconcile_existing_episodes(adaptive_ro, target)
        self.baseline = VerifiedPaper(primary.market, cash=1, latency=primary.latency, _baseline_path=path)
        self.baseline.filters = primary.filters
        self.baseline.background_quote_capture = primary.background_quote_capture
        self.baseline.last_exit_check = primary.last_exit_check.copy()
        self._baseline_exit_task: asyncio.Task | None = None
        self._baseline_entry_lock = asyncio.Lock()
        self._baseline_entry_tasks: set[asyncio.Task] = set()

    async def _paired(self, primary_call, baseline_call):
        shared = SharedMarketInputs()
        self.primary._shared_inputs = self.baseline._shared_inputs = shared
        try:
            adaptive, structural = await asyncio.gather(primary_call, baseline_call, return_exceptions=True)
        finally:
            self.primary._shared_inputs = self.baseline._shared_inputs = None
        if isinstance(adaptive, BaseException):
            raise adaptive
        if isinstance(structural, Exception):
            log.error("PAPER_STRUCTURAL_ARM_FAILED", exc_info=(type(structural), structural, structural.__traceback__))
        return structural

    async def entries(self, bar, resolve_ask, cfg, blocked, candidates, *, evaluated_at=None):
        inputs = blocked, candidates
        if self.primary.background_quote_capture:
            # Production bars must finish on the authoritative book. The
            # research arm and checkpoint stay ordered, but they cannot hold
            # the 1m paper scan.
            await self.primary._entries(bar, resolve_ask, cfg, inputs=inputs, evaluated_at=evaluated_at)
            task = asyncio.create_task(self._baseline_entries(bar, resolve_ask, cfg, inputs, evaluated_at, candidates))
            self._baseline_entry_tasks.add(task)
            task.add_done_callback(self._baseline_entry_tasks.discard)
            task.add_done_callback(self._report_baseline_entries)
            return
        await self._paired(
            self.primary._entries(bar, resolve_ask, cfg, inputs=inputs, evaluated_at=evaluated_at),
            self.baseline._entries(bar, resolve_ask, cfg, inputs=inputs, evaluated_at=evaluated_at),
        )
        await self._checkpoint_bar(bar, candidates)

    async def _baseline_entries(self, bar, resolve_ask, cfg, inputs, evaluated_at, candidates):
        async with self._baseline_entry_lock:
            try:
                await self.baseline._entries(bar, resolve_ask, cfg, inputs=inputs, evaluated_at=evaluated_at)
            except Exception:
                log.exception("PAPER_STRUCTURAL_ARM_FAILED")
            await self._checkpoint_bar(bar, candidates)

    @staticmethod
    def _report_baseline_entries(task):
        if task.cancelled():
            return
        exc = task.exception()
        if exc is not None:
            log.error("PAPER_STRUCTURAL_ENTRY_FAILED", exc_info=(type(exc), exc, exc.__traceback__))

    async def _checkpoint_bar(self, bar, candidates):
        try:
            # Only the structural account is written by the checkpoint.
            # Serialize its short write phase with that account's execution;
            # the authoritative account remains available for protective exits.
            async with self.baseline.lock:
                checkpoint = asyncio.create_task(asyncio.to_thread(self._checkpoint, bar, candidates))
                try:
                    await asyncio.shield(checkpoint)
                except asyncio.CancelledError:
                    try:
                        await checkpoint
                    except Exception:
                        log.exception("PAPER_COMPARISON_CANCELLED_CHECKPOINT_FAILED")
                    raise
        except Exception:
            log.exception("PAPER_COMPARISON_CHECKPOINT_FAILED")

    async def exits(self, intervals):
        if not self.primary.background_quote_capture:
            # Standalone/replay callers retain the paired completion contract.
            await self._paired(self.primary._exits(intervals), self.baseline._exits(intervals))
            return
        # In production the research comparison must never make the active
        # paper account wait for a slow structural exit or checkpoint.
        shared = SharedMarketInputs()

        async def arm(runner):
            previous = runner._shared_inputs
            runner._shared_inputs = shared
            try:
                await runner._exits(intervals)
            finally:
                runner._shared_inputs = previous

        if self._baseline_exit_task is None or self._baseline_exit_task.done():
            self._baseline_exit_task = asyncio.create_task(arm(self.baseline))
            self._baseline_exit_task.add_done_callback(self._report_baseline_exit)
        await arm(self.primary)

    @staticmethod
    def _report_baseline_exit(task):
        if task.cancelled():
            return
        exc = task.exception()
        if exc is not None:
            log.error("PAPER_STRUCTURAL_EXIT_FAILED", exc_info=(type(exc), exc, exc.__traceback__))

    async def stop_exit_worker(self):
        task = self._baseline_exit_task
        if task is None:
            return
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
        except Exception:
            # The done callback has already retained the failure evidence.
            pass
        finally:
            self._baseline_exit_task = None

    def _checkpoint(self, bar, candidates):
        with _connect(self.baseline.path) as structural, _connect(self.primary.path, read_only=True) as adaptive:
            adaptive.execute("BEGIN")
            seed = structural.execute("SELECT * FROM policy_seed").fetchone()
            initial = json.loads(seed["seed_json"])
            prior = structural.execute("SELECT * FROM policy_pairs ORDER BY bar DESC LIMIT 1").fetchone()
            after = prior["bar"] if prior else seed["last_bar"]
            keys = {s.opportunity_id for signals in candidates.values() for s in signals}
            marks = []
            gaps = 0
            for db, arm in ((adaptive, "adaptive_json"), (structural, "structural_json")):
                last_bar = db.execute("SELECT last_bar FROM paper_account").fetchone()[0]
                bar_keys = {key for key in keys if not _decided_before(db, key, bar + 60)}
                decisions = _decisions(db, bar_keys)
                gaps += int(last_bar != bar)
                gaps += sum(key not in decisions or decisions[key] in _MISSING_EXECUTION for key in bar_keys)
                marks.append(json.dumps(_metrics(initial, _measure(db, seed["last_fill"]), json.loads(prior[arm]) if prior else None)))
            with structural:
                _update_episodes(adaptive, structural, after, bar)
                structural.execute("INSERT OR IGNORE INTO policy_pairs VALUES (?,?,?,?,?)", (bar, time.time(), gaps, *marks))


def _decided_before(db, opportunity, decision_at) -> bool:
    row = db.execute("SELECT decision_at FROM paper_decisions WHERE opportunity=?", (opportunity,)).fetchone()
    return bool(row is not None and row[0] is not None and round(float(row[0])) < int(decision_at))


def _decisions_at(db, opportunities, decision_at):
    out = {}
    for key in opportunities:
        row = db.execute("SELECT result, decision_at FROM paper_decisions WHERE opportunity=?", (key,)).fetchone()
        if row is not None and (row[1] is None or round(float(row[1])) == int(decision_at)):
            out[key] = row[0]
    return out


def _decisions(db, opportunities):
    return {key: row[0] for key in opportunities if (row := db.execute("SELECT result FROM paper_decisions WHERE opportunity=?", (key,)).fetchone()) is not None}


def _bought(db, decisions):
    return {key: sum(r[0] for r in db.execute("SELECT quantity FROM paper_trades WHERE opportunity=? AND side='BUY'", (key,))) for key, result in decisions.items() if result == "PAPER_FILLED"}


def _resolved_net(db, funded):
    from backend.services.paper_learning_contract import venue_step_size

    total = 0.0
    pos_cols = {r[1] for r in db.execute("PRAGMA table_info(paper_positions)")}
    has_dust_cols = {"quantity", "dust", "exit_reason", "symbol"} <= pos_cols
    for key, qty in funded.items():
        pos_row = (
            db.execute("SELECT quantity, dust, exit_reason, symbol FROM paper_positions WHERE opportunity=?", (key,)).fetchone()
            if has_dust_cols
            else db.execute("SELECT 1 FROM paper_positions WHERE opportunity=?", (key,)).fetchone()
        )
        basis, sold, returned, reported = db.execute(
            """SELECT sum(CASE WHEN side='BUY' THEN quantity*price+fee ELSE 0 END),
                      sum(CASE WHEN side='SELL' THEN quantity ELSE 0 END),
                      sum(CASE WHEN side='SELL' THEN quantity*price-fee ELSE 0 END), sum(pnl)
               FROM paper_trades WHERE opportunity=?""",
            (key,),
        ).fetchone()
        if pos_row is not None:
            if not has_dust_cols or not pos_row["dust"] or not pos_row["exit_reason"]:
                return None  # Genuine partial exits and active inventory do not complete a round trip.
            rem_qty = float(pos_row["quantity"] or 0.0)
            step = venue_step_size(pos_row["symbol"])
            if not (
                qty > 0
                and sold
                and basis
                and reported is not None
                and rem_qty >= 0
                and rem_qty <= max(step * 1.01, qty * 1e-4)
                and math.isclose(sold + rem_qty, qty, rel_tol=1e-8, abs_tol=1e-9)
                and math.isclose(returned - basis * (sold / qty), reported, abs_tol=1e-6)
            ):
                return None
            total += reported
            continue
        if not (qty > 0 and basis and reported is not None and math.isclose(sold, qty, rel_tol=1e-8, abs_tol=1e-12) and math.isclose(returned - basis, reported, abs_tol=1e-7)):
            return None
        total += reported
    return total


def _evaluate_episode_row(adaptive, structural, engine, decision, candidates):
    raw_keys = list(dict.fromkeys(json.loads(candidates)))
    a = _decisions_at(adaptive, raw_keys, decision)
    b = _decisions_at(structural, raw_keys, decision)
    undecided = {
        k
        for k in raw_keys
        if adaptive.execute("SELECT 1 FROM paper_decisions WHERE opportunity=?", (k,)).fetchone() is None
        or structural.execute("SELECT 1 FROM paper_decisions WHERE opportunity=?", (k,)).fetchone() is None
    }
    eval_keys = [k for k in raw_keys if k in a or k in b or k in undecided]
    if not eval_keys:
        structural.execute("DELETE FROM policy_episodes WHERE engine_id=? AND decision_at=?", (engine, decision))
        return
    complete = [k for k in eval_keys if k in a and k in b and a[k] not in _MISSING_EXECUTION and b[k] not in _MISSING_EXECUTION]
    outcome, delta = "execution_evidence_missing", None
    if complete:
        prefix = "intersection_" if len(complete) < len(eval_keys) else ""
        decided_a = {k: a[k] for k in complete}
        decided_b = {k: b[k] for k in complete}
        a_bought, b_bought = _bought(adaptive, decided_a), _bought(structural, decided_b)
        if all(qty > 0 for qty in (*a_bought.values(), *b_bought.values())):
            if a_bought.keys() == b_bought.keys() and all(math.isclose(qty, b_bought[key], rel_tol=1e-8, abs_tol=1e-12) for key, qty in a_bought.items()):
                outcome = prefix + "same_funding"
            else:
                net_a, net_b = _resolved_net(adaptive, a_bought), _resolved_net(structural, b_bought)
                if net_a is None or net_b is None:
                    outcome = prefix + "pending_close"
                else:
                    outcome, delta = prefix + "closed_changed_batches", net_a - net_b
    structural.execute(
        """INSERT INTO policy_episodes VALUES (?,?,?,?,?)
           ON CONFLICT(engine_id,decision_at) DO UPDATE SET candidates_json=excluded.candidates_json,disposition=excluded.disposition,net_delta=excluded.net_delta""",
        (engine, decision, json.dumps(eval_keys), outcome, delta),
    )


def _reconcile_existing_episodes(adaptive, structural):
    rows = list(structural.execute("SELECT engine_id, decision_at, candidates_json FROM policy_episodes ORDER BY decision_at ASC"))
    for engine, decision, candidates in rows:
        _evaluate_episode_row(adaptive, structural, engine, decision, candidates)


def _update_episodes(adaptive, structural, after_bar, through_bar):
    rows = list(structural.execute("SELECT engine_id,decision_at,candidates_json FROM policy_episodes WHERE disposition IN ('pending_close','intersection_pending_close')"))
    rows.extend(
        adaptive.execute(
            """SELECT engine_id, decision_at, structural_json FROM paper_entry_priority
           WHERE decision_at>? AND decision_at<=? AND policy='ADAPTIVE_PAPER_PRIORITY' AND chosen_json<>structural_json""",
            (after_bar + 60, through_bar + 60),
        )
    )
    for engine, decision, candidates in rows:
        _evaluate_episode_row(adaptive, structural, engine, decision, candidates)


def _metrics(seed, latest, previous):
    prev = previous or {}
    high = max(prev.get("peak_equity_usd", seed["equity"]), latest["equity"])
    drawdown = max(prev.get("max_drawdown_usd", 0.0), high - latest["equity"])
    path = {}
    for engine in ENGINES:
        baseline = seed["engines"][engine]["unrealized"]
        row = latest["engines"][engine]
        contribution = row["realized"] + row["unrealized"] - baseline
        prior = prev.get("engines", {}).get(engine, {})
        peak = max(prior.get("peak_contribution_usd", 0.0), contribution)
        path[engine] = row | {"net_change_usd": contribution, "max_drawdown_usd": max(prior.get("max_drawdown_usd", 0.0), peak - contribution), "peak_contribution_usd": peak}
    return latest | {"engines": path, "net_change_usd": latest["equity"] - seed["equity"], "max_drawdown_usd": drawdown, "peak_equity_usd": high}


def comparison_status(primary_path):
    path = _baseline_path(primary_path)
    if not path.is_file():
        return {"status": "NOT_STARTED"}
    try:
        with _connect(path, read_only=True) as structural:
            structural.execute("BEGIN")
            seed = structural.execute("SELECT * FROM policy_seed").fetchone()
            if seed is None:
                return {"status": "NOT_STARTED"}
            initial = json.loads(seed["seed_json"])
            last = structural.execute("SELECT * FROM policy_pairs ORDER BY bar DESC LIMIT 1").fetchone()
            a, b = (json.loads(last[arm]) if last else _metrics(initial, initial, None) for arm in ("adaptive_json", "structural_json"))
            bars, gaps = structural.execute("SELECT count(*), coalesce(sum(coverage_gaps),0) FROM policy_pairs").fetchone()
            skipped = max(0, (last["bar"] - seed["last_bar"]) // 60 - bars) if last else 0
            funding = {}
            for engine in ENGINES:
                count, same, missing, pending, done, delta = structural.execute(
                    """SELECT count(*),
                              count(*) FILTER(WHERE disposition IN ('same_funding','intersection_same_funding')),
                              count(*) FILTER(WHERE disposition='execution_evidence_missing'),
                              count(*) FILTER(WHERE disposition IN ('pending_close','intersection_pending_close')),
                              count(*) FILTER(WHERE disposition IN ('closed_changed_batches','intersection_closed_changed_batches')),
                              sum(net_delta)
                       FROM policy_episodes WHERE engine_id=?""",
                    (engine,),
                ).fetchone()
                funding[engine] = {
                    "reordered_batches": count,
                    "funding_changed": pending + done,
                    "same_funding": same,
                    "pending_close": pending,
                    "execution_evidence_missing": missing,
                    "closed_changed_batches": done,
                    "closed_batch_net_delta_usd": delta,
                }
            return {
                "status": "FORWARD_PAPER_COMPARISON",
                "inference": "DESCRIPTIVE_ONLY",
                "seeded_at": seed["seeded_at"],
                "seed_equity_usd": initial["equity"],
                "paired_bars": bars,
                "last_paired_bar": last["bar"] if last else None,
                "unobserved_minutes": skipped,
                "execution_evidence_gaps": gaps,
                "adaptive": a,
                "structural": b,
                "marked_net_delta_usd": a["net_change_usd"] - b["net_change_usd"],
                "by_engine": {engine: funding[engine] | {"marked_net_delta_usd": a["engines"][engine]["net_change_usd"] - b["engines"][engine]["net_change_usd"]} for engine in ENGINES},
            }
    except sqlite3.Error:
        log.exception("PAPER_COMPARISON_READ_FAILED")
        return {"status": "COMPARISON_STATE_UNAVAILABLE"}
