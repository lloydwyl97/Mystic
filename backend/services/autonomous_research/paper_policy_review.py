"""Separate chronological research on actual entries, executable holds and missed signals.

Every candidate uses the existing decision-time estimate as its prior.
Only earlier, available, disjoint outcomes inform the residual fit. No orders.
"""

from __future__ import annotations

from collections import defaultdict
from statistics import fmean

from backend.services.two_engine_capital import get_capital_shares
from backend.services.verified_alpha_signals import VERIFIED_MAX_CONCURRENT_PER_ENGINE


def _residual_fit(history, row):
    # Exclusive pools avoid counting the same outcome as both broad and local.
    pools = defaultdict(list)
    for p in history:
        same_symbol = p["symbol"] == row["symbol"]
        same_context = p.get("setup") == row.get("setup") and p.get("regime") == row.get("regime")
        pools[int(same_symbol) + 2 * int(same_context)].append(p["target"] - p["incumbent"])
    correction = 0.0
    for level in range(4):
        residuals = pools[level]
        # A continuous ridge prior, never a sample-count trade restriction.
        correction = (sum(residuals) + 8 * correction) / (len(residuals) + 8)
    return row["incumbent"] + correction


def score(rows, *, reserved_from=None):
    """At the reservation boundary stop consuming labels from the evaluation interval."""
    ordered = sorted(rows, key=lambda r: (r["decision"], r["id"]))
    if len({r["engine"] for r in ordered}) > 1:
        raise ValueError("Separate DAY and SCALP histories are required")
    scored = []
    for row in ordered:
        if reserved_from is not None and row["decision"] < reserved_from:
            continue
        cutoff = reserved_from if reserved_from is not None else row["decision"]
        prior, free = [], {}
        for p in ordered:
            if p["decision"] >= cutoff:
                break
            if not p["decision"] < p["label"] < p["available"] < cutoff:
                continue
            if p["decision"] < free.get(p["symbol"], 0):
                continue
            prior.append(p)
            free[p["symbol"]] = p["label"]
        scored.append(dict(row, candidate=_residual_fit(prior, row), history=len(prior)))
    return scored


def metrics(rows):
    if not rows:
        return {"n": 0}

    def error(r, key):
        return abs(r[key] - r["target"])

    days = defaultdict(list)
    for r in rows:
        days[int(r["decision"] // 86400)].append(error(r, "incumbent") - error(r, "candidate"))
    daily = [fmean(block) for block in days.values()]
    return {
        "n": len(rows),
        "with_history": sum(r["history"] > 0 for r in rows),
        "days": len(days),
        "improved_days": sum(d > 0 for d in daily),
        "worst_day_error_reduction_bp": min(daily) * 10000,
        "daily_error_reduction_bp": fmean(daily) * 10000,
        "mae_bp": {key: 10000 * fmean(error(r, key) for r in rows) for key in ("base", "incumbent", "candidate")},
        "mean_outcome_bp": 10000 * fmean(r["target"] for r in rows),
        "cash_or_immediate_exit_increment_bp": 0.0,
    }


def account(rows, principal, *, rerank=False):
    """Reorder only simultaneous observed fills. Preserve actual size and actual net proceeds."""
    shares = dict(zip(("DAY_V2", "SCALP_V2"), get_capital_shares(), strict=True))
    cash = peak = principal
    realized = drawdown = 0.0
    active, accepted = [], []
    skips = defaultdict(int)

    def settle(at):
        nonlocal cash, peak, realized, drawdown
        for pos in sorted(active[:], key=lambda r: (r["exit"], r["id"])):
            if pos["exit"] > at:
                break
            cash += pos["proceeds"]
            realized += pos["proceeds"] - pos["cost"]
            peak = max(peak, principal + realized)
            drawdown = max(drawdown, peak - principal - realized)
            active.remove(pos)

    for r in sorted(rows, key=lambda r: (r["entry"], -r["candidate"] if rerank else 0, r["id"])):
        settle(r["entry"])
        sleeve = [p for p in active if p["engine"] == r["engine"]]
        budget = shares[r["engine"]] * (principal + realized)
        if any(p["symbol"] == r["symbol"] for p in sleeve):
            skips["duplicate_in_engine"] += 1
        elif len(sleeve) >= VERIFIED_MAX_CONCURRENT_PER_ENGINE:
            skips["slots"] += 1
        elif r["cost"] > cash + 1e-9:
            skips["cash"] += 1
        elif sum(p["cost"] for p in sleeve) + r["cost"] > budget + 1e-9:
            skips["sleeve"] += 1
        else:
            active.append(r)
            accepted.append(r)
            cash -= r["cost"]
    settle(float("inf"))
    losses = sum(max(0, r["cost"] - r["proceeds"]) for r in accepted)
    return {
        "entries": len(accepted),
        "skips": dict(skips),
        "realized": realized,
        "equity": cash,
        "closed_drawdown": drawdown,
        "cash_baseline": principal,
        "profit_factor": (realized + losses) / losses if losses else None,
        "reconciliation_residual": cash - principal - realized,
    }


def review(cohorts, principal, *, reserved_from=None):
    result, entries = {}, []
    for engine, heads in cohorts.items():
        result[engine] = {}
        for head in ("BUY_actual", "HOLD", "BUY_unfilled_receipt_qualified"):
            scored = score(heads.get(head, []), reserved_from=reserved_from)
            if head == "BUY_actual":
                entries.extend(scored)
            report = metrics(scored)
            for field in ("symbol", "setup", "regime"):
                groups = defaultdict(list)
                for row in scored:
                    groups[row.get(field) or "unknown"].append(row)
                report[field] = {k: metrics(group) for k, group in groups.items()}
            result[engine][head] = report
    return {
        "per_engine": result,
        "reserved_from": reserved_from,
        "observed": account(entries, principal),
        "simultaneous_rerank": account(entries, principal, rerank=True),
        "qualification": "Observed closed positions only. Current sleeve settings, closed equity, no inferred fills. "
        "HOLD compares subsequent proceeds to displayed liquidation. Unfilled samples are simulated.",
    }


def buy_hold_marks(market, start, end, principal):
    """Equal dollars at the first and last qualifying displayed books in the window."""
    import json
    from datetime import datetime, timezone

    from backend.config.trading_economics import taker_fee_for
    from backend.services.autonomous_research.verified_quote_capture import _five_levels

    symbols = ("BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT")
    allocation = principal / len(symbols)

    def stamp(t):
        return datetime.fromtimestamp(t, timezone.utc).isoformat()

    def book(symbol, entry):
        lo, hi = (start, min(start + 90, end)) if entry else (max(start, end - 90), end)
        order = "ASC" if entry else "DESC"
        for row in market.execute(
            f"""
            SELECT ts_utc, levels_json, best_bid, best_ask FROM decision_book_tape
            WHERE symbol=? AND book_source='paper_executable_quote' AND ts_utc>=? AND ts_utc<?
              AND book_age_sec BETWEEN 0 AND 5 AND best_bid>0 AND best_ask>=best_bid
            ORDER BY ts_utc {order},id {order}
        """,
            (symbol, stamp(lo), stamp(hi)),
        ):
            try:
                data = json.loads(row["levels_json"])
                asks = _five_levels(data["asks"], bids=False)
                bids = _five_levels(data["bids"], bids=True)
                t = datetime.fromisoformat(row["ts_utc"]).timestamp()
                if asks and bids and lo <= t < hi and asks[0][0] == row["best_ask"] and bids[0][0] == row["best_bid"]:
                    return t, asks if entry else bids
            except (TypeError, KeyError, ValueError, OverflowError):
                continue
        return None

    values = {}
    for sym in symbols:
        first, last = book(sym, True), book(sym, False)
        if not first or not last or first[0] >= last[0]:
            continue
        dollars = allocation / (1 + taker_fee_for(sym, first[0]))
        qty = 0.0
        for price, size in first[1]:
            take = min(dollars / price, size)
            qty += take
            dollars -= take * price
            if dollars <= 1e-9:
                break
        if dollars > 1e-9:
            continue
        proceeds = 0.0
        for price, size in last[1]:
            take = min(qty, size)
            proceeds += take * price
            qty -= take
            if qty <= 1e-12:
                break
        if qty <= 1e-12:
            values[sym] = {
                "entry": first[0],
                "exit": last[0],
                "net": proceeds * (1 - taker_fee_for(sym, last[0])) - allocation,
            }
    return {
        "per_coin": values,
        "start": start,
        "end": end,
        "equal_weight_net": sum(v["net"] for v in values.values()) if len(values) == 4 else None,
        "basis": "Fractional displayed-depth benchmark with taker fees. Missing books remain unpriced.",
    }


class ActiveResidual:
    """One account's completed paper outcomes, refreshed away from protective exits."""

    def __init__(self, ledger, market):
        import threading

        self.ledger = ledger
        self.market = market
        self._lock = threading.Lock()
        self._busy = self._pending = False
        self._history = {}

    def refresh(self):
        import threading

        with self._lock:
            if self._busy:
                self._pending = True
                return
            self._busy = True
        threading.Thread(target=self._update, name="paper-residual", daemon=True).start()

    def _update(self):
        import logging
        import time
        from contextlib import closing

        log = logging.getLogger(__name__)
        while True:
            try:
                from backend.services.autonomous_research.verified_action_economics import _open, collect

                with closing(_open(self.ledger)) as db, closing(_open(self.market)) as market:
                    db.execute("BEGIN")
                    cohorts, _ = collect(db, market, time.time(), actual_only=True)
                history = {}
                for engine, heads in cohorts.items():
                    for head in ("BUY_actual", "HOLD"):
                        history[engine, head] = tuple(sorted(heads[head], key=lambda x: (x["decision"], x["id"])))
                self._history = history
                log.info("ACTIVE_PAPER_RESIDUAL samples=%s", {k: len(v) for k, v in history.items()})
            except Exception:
                log.warning("ACTIVE_PAPER_RESIDUAL_REFRESH_FAILED", exc_info=True)
            with self._lock:
                if not self._pending:
                    self._busy = False
                    return
                self._pending = False

    def adjustment(self, engine, head, symbol, setup, regime, before):
        prior, free = [], {}
        for p in self._history.get((engine, head), ()):
            if not p["decision"] < p["label"] < p["available"] < before:
                continue
            if p["decision"] < free.get(p["symbol"], 0):
                continue
            prior.append(p)
            free[p["symbol"]] = p["label"]
        return _residual_fit(prior, {"symbol": symbol, "setup": setup, "regime": regime, "incumbent": 0.0}), len(prior)
