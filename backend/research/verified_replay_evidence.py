"""Observed-depth counterfactuals; neither quotes nor modeled fills are broker outcomes."""

from __future__ import annotations

import json
import math
import sqlite3
import time
from bisect import bisect_left, bisect_right
from collections import defaultdict
from contextlib import closing
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from statistics import median

from backend.research.adaptive_cycle import ENGINE, VERSION, _digest, _json, _read_only, _symbol
from backend.research.adaptive_predecision import predecision_scores
from backend.research.prospective_collector import SETUP_TO_STRATEGY, STRATEGY_HORIZON_MIN, STRATEGY_STOP_PCT, _parse_epoch
from backend.research.prospective_ledger import assert_research_path
from backend.research.verified_replay import Candidate, CoverageGap, Execution, ReplaySpec, compare
from backend.services.book_queue_capture import CHUNK_SEC, STALE_GAP_MS, load_chunks
from backend.services.protected_limit_execution import (
    MANDATORY_EXIT_MAX_IMPACT_PCT,
    MANDATORY_EXIT_MAX_SPREAD_PCT,
    MAX_ORDERBOOK_PRICE_IMPACT_PCT,
    ORDERBOOK_MAX_AGE_SEC,
    PROTECTED_LIMIT_ALLOW_PARTIAL,
    effective_max_orderbook_spread_pct,
)
from backend.services.two_engine_capital import get_capital_shares

SAFE_TO_REPLAY = {
    "PROSPECTIVE_ELIGIBLE_AT_DECISION",
    "PROSPECTIVE_BLOCKED_ENGINE_CAPACITY",
    "PROSPECTIVE_BLOCKED_SYMBOL_OPEN",
    "PROSPECTIVE_BLOCKED_COOLDOWN",
    "PROSPECTIVE_BLOCKED_MIN_NOTIONAL",
}
SCHEMA = """
CREATE TABLE IF NOT EXISTS verified_replay_results(
    evidence_digest TEXT PRIMARY KEY, created_at REAL NOT NULL, results_json TEXT NOT NULL
)
"""
REPLAY_VERSION = 3


@dataclass(frozen=True)
class Calibration:
    fee: float
    order_to_fill: float
    n: int


def _calibrate(broker: sqlite3.Connection, cutoff: float) -> dict[str, Calibration]:
    """Use only venue observations recorded before the start of the replay."""
    data = defaultdict(list)
    if not broker.execute("SELECT 1 FROM sqlite_master WHERE name='live_exchange_fills'").fetchone():
        return {}
    for r in broker.execute("""
        SELECT symbol, side, event_ts_submitted, event_ts_exchange, event_ts_recorded,
               cost_quote, fee_amount, fee_asset, avg_fill_price
        FROM live_exchange_fills
        WHERE executed_qty>0 AND fee_from_exchange=1
    """):
        sub, fill, ready = (_parse_epoch(r[k]) for k in ("event_ts_submitted", "event_ts_exchange", "event_ts_recorded"))
        if not (0 < sub <= fill <= ready < cutoff and r["cost_quote"] and r["cost_quote"] > 0 and r["fee_amount"] is not None):
            continue
        asset = str(r["fee_asset"] or "").upper()
        if asset == "USDT":
            fee = r["fee_amount"]
        elif asset == _symbol(r["symbol"]) and r["avg_fill_price"]:
            fee = r["fee_amount"] * r["avg_fill_price"]
        else:
            continue
        if 0 <= fee < r["cost_quote"]:
            data[str(r["side"]).upper()].append((fee / r["cost_quote"], fill - sub))
    return {side: Calibration(median(f for f, _ in xs), median(s for _, s in xs), len(xs)) for side, xs in data.items()}


def _walk(levels, quantity, limit, *, buy, used):
    remaining = quantity
    taken = []
    for price, size in levels:
        if (buy and price > limit) or (not buy and price < limit):
            break
        qty = min(remaining, max(0.0, size - used.get(price, 0.0)))
        if qty:
            taken.append((price, qty))
            remaining -= qty
        if remaining <= 1e-12:
            break
    total = sum(q for _, q in taken)
    return total, sum(p * q for p, q in taken), taken


class DepthVenue:
    """Conservative IOC model with no assumed queue fills, fallback or stale quote fills."""

    def __init__(self, path: str, calibration: dict[str, Calibration], preflight_delay: dict[str, float], horizon_submit_delay: dict[str, float] | None = None):
        self.path = path
        self.calibration = calibration
        self.preflight_delay = preflight_delay
        self.horizon_submit_delay = horizon_submit_delay or {}
        self._chunk = lru_cache(maxsize=12)(self._chunk)
        self._trigger = lru_cache(maxsize=4096)(self._trigger)

    def _chunk(self, symbol, start):
        rows = load_chunks(self.path, symbol, start, start + CHUNK_SEC)
        return [r["ts"] for r in rows], rows

    def _quote(self, symbol, when, *, after):
        bucket = math.floor(when / CHUNK_SEC) * CHUNK_SEC
        tolerance = min(STALE_GAP_MS / 1000, ORDERBOOK_MAX_AGE_SEC)
        for start in (bucket, bucket + CHUNK_SEC if after else bucket - CHUNK_SEC):
            clock, rows = self._chunk(symbol, start)
            i = bisect_left(clock, when) if after else bisect_right(clock, when) - 1
            if 0 <= i < len(rows) and abs(clock[i] - when) <= tolerance:
                row = rows[i]
                if row["bids"] and row["asks"]:
                    return row
        raise CoverageGap("missing usable depth near order")

    def _order(self, candidate, when, amount, *, buy, depleted):
        side = "BUY" if buy else "SELL"
        calibration = self.calibration.get(side)
        if calibration is None:
            raise CoverageGap("missing prior venue cost/latency observations")
        symbol = candidate.symbol
        pre = self._quote(symbol, when, after=False)
        bids, asks = pre["bids"], pre["asks"]
        bid, ask = bids[0][0], asks[0][0]
        if not 0 < bid <= ask:
            raise CoverageGap("invalid depth snapshot")
        spread = (ask - bid) / ((ask + bid) / 2)
        cap = float(MAX_ORDERBOOK_PRICE_IMPACT_PCT if buy else min(MAX_ORDERBOOK_PRICE_IMPACT_PCT, MANDATORY_EXIT_MAX_IMPACT_PCT))
        max_spread = effective_max_orderbook_spread_pct(live_capable=True) if buy else MANDATORY_EXIT_MAX_SPREAD_PCT
        if spread > max_spread:
            return None
        reference = ask if buy else bid
        worst_cap = reference * (1 + cap if buy else 1 - cap)
        # Including the highest payable price and fees protects the common book
        # from spending cash that was not available at order arrival.
        quantity = amount / (worst_cap * (1 + calibration.fee)) if buy else amount
        qty, _, levels = _walk(asks if buy else bids, quantity, worst_cap, buy=buy, used={})
        if not qty or (buy and not PROTECTED_LIMIT_ALLOW_PARTIAL and qty < quantity - 1e-12):
            return None
        pad = reference * (1 + cap / 2 if buy else 1 - cap / 2)
        limit = max(levels[-1][0], pad) if buy else min(levels[-1][0], pad)
        live = self._quote(symbol, when + calibration.order_to_fill, after=True)
        key = symbol, side, live["ts"]
        used = depleted.get(key, {})
        got, gross, taken = _walk(live["asks"] if buy else live["bids"], quantity, limit, buy=buy, used=used)
        if got <= 0:
            return None
        for price, size in taken:
            used[price] = used.get(price, 0) + size
        depleted[key] = used
        return Execution(live["ts"], gross / got, got, calibration.fee)

    def entry(self, candidate, max_notional, depleted):
        delay = self.preflight_delay.get(candidate.engine)
        if delay is None:
            raise CoverageGap("missing prior signal-to-submit observations")
        return self._order(candidate, candidate.time + delay, max_notional, buy=True, depleted=depleted)

    def _trigger(self, symbol, setup, filled, price):
        cutoff = filled + STRATEGY_HORIZON_MIN[setup] * 60
        stop = price * (1 - STRATEGY_STOP_PCT[setup])
        first = math.floor(filled / CHUNK_SEC) * CHUNK_SEC
        last = filled
        for start in range(first, math.floor(cutoff / CHUNK_SEC) * CHUNK_SEC + CHUNK_SEC, CHUNK_SEC):
            clock, rows = self._chunk(symbol, start)
            for ts, row in zip(clock, rows, strict=True):
                if ts < filled or ts > cutoff:
                    continue
                if ts - last > STALE_GAP_MS / 1000 or not row["bids"]:
                    raise CoverageGap("unobserved stop path")
                last = ts
                if row["bids"][0][0] <= stop:
                    return ts
        if cutoff - last > STALE_GAP_MS / 1000:
            raise CoverageGap("unobserved horizon")
        return cutoff

    def exit(self, candidate, entry, depleted):
        when = self._trigger(candidate.symbol, candidate.setup, entry.filled_at, entry.price)
        if when == entry.filled_at + STRATEGY_HORIZON_MIN[candidate.setup] * 60:
            delay = self.horizon_submit_delay.get(candidate.engine)
            if delay is None:
                raise CoverageGap("missing prior horizon-to-submit observations")
            when += delay
        return self._order(candidate, when, entry.quantity, buy=False, depleted=depleted)


def run_paired_validation(trading_path, ledger_path, state_path, *, force_baseline=False, start_after=None):
    """Evaluate matured forecasts on the observed candidate set; never certify a shadow fill."""
    state_path = assert_research_path(Path(state_path))
    if state_path in {Path(trading_path).resolve(), Path(ledger_path).resolve()} or any(state_path.samefile(p) for p in (trading_path, ledger_path)):
        raise ValueError("paired results cannot write to an input database")
    with closing(_read_only(ledger_path)) as ledger, closing(sqlite3.connect(state_path, timeout=5)) as state:
        state.executescript(SCHEMA)
        rows = [
            dict(r)
            for r in ledger.execute("""
                SELECT p.prediction_id, p.strategy, p.symbol, p.decision_time_utc,
                       p.event_emitted_at_utc, p.features_json, p.execution_provenance, p.outcome_status
                FROM research_predictions p WHERE p.authority='DIAGNOSTIC_ONLY'
                ORDER BY p.decision_time_utc,p.prediction_id
            """)
            if r["strategy"] in ENGINE
        ]
        if not rows:
            return {"status": "NO_MATURE_CANDIDATES"}
        raw_forecasts = predecision_scores(state, rows)
        candidate_clock = [_parse_epoch(r["decision_time_utc"]) for r in rows if r["prediction_id"] in raw_forecasts]
        if not candidate_clock and not force_baseline:
            return {"status": "NO_MATURE_PRE_DECISION_RANKING_FORECASTS"}
        start_cutoff = start_after if start_after is not None else (min(candidate_clock) if candidate_clock and not force_baseline else _parse_epoch(rows[0]["decision_time_utc"]))
        rows = [r for r in rows if _parse_epoch(r["decision_time_utc"]) >= start_cutoff]
        initial_pending = min((_parse_epoch(r["decision_time_utc"]) for r in rows if r["outcome_status"] == "PENDING"), default=math.inf)
        rows = [r for r in rows if r["outcome_status"] == "RESOLVED" and _parse_epoch(r["decision_time_utc"]) < initial_pending]
        if not rows:
            return {"status": "NO_MATURE_CANDIDATES"}
        latest = state.execute("SELECT max(id) FROM adaptive_cycles WHERE version=?", (VERSION,)).fetchone()[0]
        attributions = {
            pid: (status, json.loads(outcome) if outcome else None)
            for pid, status, outcome in state.execute("SELECT prediction_id,status,broker_outcome_json FROM adaptive_attributions WHERE cycle_id=?", (latest,))
        }
        row_keys = {r["prediction_id"]: (ENGINE[r["strategy"]], _parse_epoch(r["decision_time_utc"])) for r in rows}
        forecasts = {pid: score for pid, (_, score, _) in raw_forecasts.items() if pid in row_keys}
        incomplete = [pid for pid, (status, _) in attributions.items() if pid in row_keys and status in {"AWAITING_VERIFIED_CLOSE", "NO_BROKER_ID", "AMBIGUOUS"}]
        if not forecasts and not force_baseline:
            return {"status": "NO_MATURE_PRE_DECISION_RANKING_FORECASTS"}
        candidates = []
        snapshots = []
        raw_times = []
        for r in rows:
            meta = _json(r["features_json"])
            snapshot = (meta.get("spool_decision_snapshot") or {}).get("input_snapshot") or {}
            decision = _parse_epoch(r["decision_time_utc"])
            raw_times.append(decision)
            if not decision or r["execution_provenance"] not in SAFE_TO_REPLAY or meta.get("setup") not in STRATEGY_HORIZON_MIN or meta.get("signal_score") is None:
                continue
            if snapshot.get("equity_usd") and snapshot.get("available_cash_usd"):
                snapshots.append((decision, float(snapshot["equity_usd"]), float(snapshot["available_cash_usd"])))
            notional = snapshot.get("notional_usd")
            pid = r["prediction_id"]
            candidates.append(
                Candidate(pid, ENGINE[r["strategy"]], _symbol(r["symbol"]), meta["setup"], decision, float(meta["signal_score"]), forecasts.get(pid), float(notional) if notional else None)
            )
        result = {
            "status": "NO_VALIDATED_PROFITABILITY",
            "model": "RECORDED_DEPTH_IOC_SIMULATION_ONLY",
            "opportunity_population": "RECORDED_PREDICTIONS_WITH_REPLAYABLE_DISPOSITIONS",
            "start_utc_epoch": min(raw_times),
            "end_utc_epoch": max(raw_times),
            "candidate_count": len(candidates),
            "excluded_candidates": len(rows) - len(candidates),
            "pre_decision_adaptive_scores": len(forecasts),
            "genuine_completed_comparisons": {"DAY_V2": 0, "SCALP_V2": 0},
            "modeled_adaptive_net_delta_usd": {"DAY_V2": None, "SCALP_V2": None},
            "broker_forecasts_reconciled": {
                engine: sum(
                    1
                    for pid, (status, outcome) in attributions.items()
                    if status == "BROKER_RECONCILED" and pid in forecasts and row_keys[pid][0] == engine and row_keys[pid][1] <= (outcome["submit"] or outcome["filled"])
                )
                for engine in ("DAY_V2", "SCALP_V2")
            },
            "unresolved_broker_evidence": len(incomplete),
            "limitations": [
                "No authenticated alternate venue fills; no simulated resting or fallback fills.",
                "Opening inventory is not reconstructed; initial cash is a scenario seed.",
                "Orders use recorded notional requests, not a reconstruction of historical sizing inputs.",
                "Trigger path uses recorded executable bids. Partial exits without a verified complete path remain open in the replay.",
            ],
        }
        with closing(_read_only(trading_path)) as broker:
            depth_watermark = (
                tuple(
                    broker.execute(
                        """
                SELECT count(*),coalesce(max(id),0),coalesce(sum(usable),0) FROM book_queue_chunks
                WHERE chunk_start>=? AND chunk_start<=?
            """,
                        (math.floor(start_cutoff / CHUNK_SEC) * CHUNK_SEC - CHUNK_SEC, max(raw_times) + 3600 + CHUNK_SEC),
                    ).fetchone()
                )
                if broker.execute("SELECT 1 FROM sqlite_master WHERE name='book_queue_chunks'").fetchone()
                else (0, 0, 0)
            )
            evidence = _digest(
                [
                    REPLAY_VERSION,
                    rows,
                    {pid: raw_forecasts[pid] for pid in forecasts},
                    {pid: attributions[pid] for pid in row_keys if pid in attributions},
                    start_cutoff,
                    force_baseline,
                    depth_watermark,
                ]
            )
            prior = state.execute("SELECT results_json FROM verified_replay_results WHERE evidence_digest=?", (evidence,)).fetchone()
            if prior:
                return json.loads(prior[0]) | {"unchanged": True}
            calibration = _calibrate(broker, start_cutoff)
            # Decision-to-submit distributions must be known before the evaluation
            # starts. No submission timestamps are inferred from fill timestamps.
            timing = defaultdict(list)
            for r in broker.execute("""
                SELECT p.engine_id,p.entry_bar_timestamp,f.event_ts_submitted,f.event_ts_recorded
                FROM live_exchange_fills f JOIN paper_trades p ON p.trade_id=f.mystic_trade_id
                WHERE f.side='BUY' AND p.side='BUY' AND lower(p.mode)='live'
            """):
                open_bar, submit, ready = (_parse_epoch(r[k]) for k in ("entry_bar_timestamp", "event_ts_submitted", "event_ts_recorded"))
                if open_bar > 0 and 0 <= submit - (open_bar + 60) < CHUNK_SEC and submit <= ready < start_cutoff:
                    timing[r["engine_id"]].append(submit - (open_bar + 60))
            # SCALP's venue rows lack a submission clock. Its filled lifecycle
            # records a local attempt start; require the exact BUY venue order.
            for r in ledger.execute("""
                SELECT setup,base_sym,decision_epoch,order_submitted_at_utc,staged_at_utc,exchange_order_id
                FROM staged_spool_order_events
                WHERE disposition='ORDER_FILLED' AND exchange_order_id IS NOT NULL
            """):
                decision, sub, available = r["decision_epoch"], _parse_epoch(r["order_submitted_at_utc"]), _parse_epoch(r["staged_at_utc"])
                if ENGINE.get(SETUP_TO_STRATEGY.get(r["setup"])) != "SCALP_V2" or not (decision <= sub <= available < start_cutoff and sub - decision < CHUNK_SEC):
                    continue
                fill = broker.execute(
                    """
                    SELECT symbol,event_ts_exchange,event_ts_recorded FROM live_exchange_fills
                    WHERE side='BUY' AND exchange_order_id=?
                """,
                    (r["exchange_order_id"],),
                ).fetchall()
                if (
                    len(fill) == 1
                    and _symbol(fill[0]["symbol"]) == _symbol(r["base_sym"])
                    and sub <= _parse_epoch(fill[0]["event_ts_exchange"]) <= _parse_epoch(fill[0]["event_ts_recorded"]) < start_cutoff
                ):
                    timing["SCALP_V2"].append(sub - decision)
            horizon_delays = defaultdict(list)
            for r in broker.execute("""
                SELECT l.engine_id,l.setup,b.event_ts_exchange AS entered,s.event_ts_submitted,s.event_ts_recorded
                FROM trade_learning_outcomes l
                JOIN live_exchange_fills s ON l.event_key='live-close:'||s.exchange_order_id AND s.side='SELL'
                JOIN live_exchange_fills b ON b.mystic_trade_id=s.mystic_trade_id AND b.side='BUY'
                WHERE lower(l.mode)='live' AND l.close_reason IN ('DAY_V2_VERIFIED_HORIZON_EXIT','SCALP_V2_VERIFIED_HORIZON_EXIT')
            """):
                if r["setup"] not in STRATEGY_HORIZON_MIN:
                    continue
                entered, sub, ready = (_parse_epoch(r[k]) for k in ("entered", "event_ts_submitted", "event_ts_recorded"))
                delay = sub - entered - STRATEGY_HORIZON_MIN[r["setup"]] * 60
                if entered > 0 and delay >= 0 and sub <= ready < start_cutoff:
                    horizon_delays[r["engine_id"]].append(delay)
        preflight = {engine: median(xs) for engine, xs in timing.items()}
        horizon_submit = {engine: median(xs) for engine, xs in horizon_delays.items()}
        result["calibration"] = {side: vars(value) for side, value in calibration.items()}
        result["depth_chunk_coverage"] = {"chunks": depth_watermark[0], "usable": depth_watermark[2]}
        result["preflight_samples"] = {engine: len(xs) for engine, xs in timing.items()}
        result["horizon_latency_samples"] = {engine: len(xs) for engine, xs in horizon_delays.items()}
        if snapshots and candidates and depth_watermark[2]:
            start, equity, cash = min(snapshots)
            day, scalp = get_capital_shares()
            spec = ReplaySpec(cash, equity, day, scalp)
            result["scenario_seed"] = {"timestamp": start, "cash_usd": cash, "equity_usd": equity, "day_share": day, "scalp_share": scalp}
            result["paired"] = compare([candidate for candidate in candidates if candidate.time >= start], spec, DepthVenue(str(trading_path), calibration, preflight, horizon_submit))
            if not incomplete and result["paired"]["structural"]["coverage_complete"]:
                result["complete_simulated_outcomes"] = result["paired"]["structural"]["resolved_executions"]
            for engine, arm in (("DAY_V2", "adaptive_day"), ("SCALP_V2", "adaptive_scalp")):
                baseline = result["paired"]["structural"]
                alternative = result["paired"][arm]
                if (
                    not incomplete
                    and baseline["coverage_complete"]
                    and alternative["coverage_complete"]
                    and result["broker_forecasts_reconciled"][engine]
                    and baseline["by_engine"][engine]["trade_count"]
                    and alternative["by_engine"][engine]["trade_count"]
                ):
                    n = alternative["adaptive_groups"].get("ranked", 0)
                    result["genuine_completed_comparisons"][engine] = n
                    if n:
                        result["status"] = "COMPARISONS_COMPLETED_PAPER_EVALUATION"
                        result["modeled_adaptive_net_delta_usd"][engine] = alternative["by_engine"][engine]["realized_pnl"] - baseline["by_engine"][engine]["realized_pnl"]
        else:
            result["reason"] = "NO_USABLE_DEPTH" if not depth_watermark[2] else "NO_RECORDED_CAPITAL_SNAPSHOT"
        with state:
            state.execute("INSERT OR IGNORE INTO verified_replay_results VALUES (?,?,?)", (evidence, time.time(), json.dumps(result, allow_nan=False)))
        return result | {"unchanged": False}
