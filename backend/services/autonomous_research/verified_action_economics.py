"""Verified PAPER economics: causal, matched evidence, no order authority.

Actual selected entries, unfilled modeled paths, and conditional continuation
are deliberately separate. A displayed depth walk is not a broker fill.
UTC-day walk-forward folds use only prior materialized, nonoverlapping labels.
No candidate may be promoted by this report.
"""

from __future__ import annotations

import argparse
import json
import math
import sqlite3
from collections import Counter
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from backend.services.autonomous_research.counterfactual_learning import sealed_forecast_digest
from backend.services.autonomous_research.verified_quote_capture import (
    SOURCE as WS_QUOTE_SOURCE,
)
from backend.services.autonomous_research.verified_quote_capture import (
    _five_levels,
    qualified_metadata,
)

ENGINES = ("DAY_V2", "SCALP_V2")
SYMBOLS = ("BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT")
ENTRY_FEATURES = (
    "posterior_estimate",
    "mtf_live_adjustment",
    "role_learned_adjustment",
    "regime_adjustment",
    "counterfactual_adjustment",
    "continuation_rank_pull",
)
# Fixed before reading outcomes. This is a research checkpoint, never an exit rule.
CHECKPOINT = {"DAY_V2": 300.0, "SCALP_V2": 120.0}
HORIZON = {"DAY_V2": 3600, "SCALP_V2": 1800}
FOLLOWTHROUGH_SINCE = "2026-12-24T15:07:30+00:00"
FOLLOWTHROUGH_MAX_GAP = 45.0  # sampling coverage, not an execution limit
FOLLOWTHROUGH_END_GRACE = 30.0  # first observed terminal book, within existing horizon
MAX_AGE = 5.0  # existing default cap; historical quote was already freshness-qualified
MIN_PRIOR = 24  # research identification only, never an entry gate
RIDGE = 10.0
UTC = timezone.utc


def _num(v: Any) -> float | None:
    try:
        value = float(v)
        return value if math.isfinite(value) else None
    except (TypeError, ValueError):
        return None


def _clock(v: Any) -> float | None:
    if isinstance(v, str):
        try:
            d = datetime.fromisoformat(v.replace("Z", "+00:00"))
            return d.timestamp() if d.tzinfo is not None else None
        except ValueError:
            return None
    return _num(v)


def _iso(t: float) -> str:
    return datetime.fromtimestamp(t, UTC).isoformat()


def _day(t: float) -> str:
    return _iso(t)[:10]


def _open(path: Path) -> sqlite3.Connection:
    c = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=5)
    c.row_factory = sqlite3.Row
    c.execute("PRAGMA query_only=ON")
    return c


def _features(meta: dict, fields: tuple[str, ...]) -> list[float] | None:
    vals = [_num(meta.get(k)) for k in fields]
    return [float(x) for x in vals if x is not None] if all(x is not None for x in vals) else None


def _fit(train: list[dict], test: list[dict]) -> list[float]:
    x = np.asarray([r["features"] for r in train], dtype=float)
    y = np.asarray([r["target"] for r in train], dtype=float)
    mean, scale = x.mean(axis=0), x.std(axis=0)
    scale = np.where(scale > 1e-9, scale, 1.0)
    z = (x - mean) / scale
    beta = np.linalg.solve(z.T @ z + RIDGE * np.eye(z.shape[1]), z.T @ (y - y.mean()))
    return [float(v) for v in (np.asarray([r["features"] for r in test]) - mean) / scale @ beta + y.mean()]


def _stats(rows: list[dict], prediction: str) -> dict:
    if not rows:
        return {"evaluated": 0, "actions": 0, "mae_bps": None, "net_opportunity_bps": None, "action_expectancy_bps": None, "profit_factor": None, "wins": 0, "losses": 0}
    p = np.asarray([r[prediction] for r in rows], dtype=float)
    y = np.asarray([r["target"] for r in rows], dtype=float)
    action = p > 0
    rtn = y[action]
    losses = -float(rtn[rtn < 0].sum())
    return {
        "evaluated": len(rows),
        "actions": int(action.sum()),
        "mae_bps": float(abs(p - y).mean() * 10000) if prediction not in ("always", "cash", "base") else (float(abs(p - y).mean() * 10000) if prediction == "base" else None),
        "net_opportunity_bps": float(np.where(action, y, 0).mean() * 10000),
        "action_expectancy_bps": float(rtn.mean() * 10000) if len(rtn) else None,
        "profit_factor": float(rtn[rtn > 0].sum()) / losses if losses else None,
        "wins": int((rtn > 0).sum()),
        "losses": int((rtn < 0).sum()),
    }


def walk_forward(rows: list[dict], *, fixed_day_start: bool = False) -> tuple[dict, list[dict]]:
    scored: list[dict] = []
    max_prior = 0
    # Purge overlapping training intervals within each symbol; no repeated
    # position labels. All training labels must have actually become available.
    for day in sorted({_day(r["decision"]) for r in rows}):
        test = [r for r in rows if _day(r["decision"]) == day]
        first = datetime.fromisoformat(day).replace(tzinfo=UTC).timestamp() if fixed_day_start else min(r["decision"] for r in test)
        eligible = sorted((r for r in rows if r["available"] < first and _day(r["decision"]) < day), key=lambda r: (r["decision"], r["id"]))
        free_at: dict[str, float] = {}
        train: list[dict] = []
        for r in eligible:
            if r["decision"] < free_at.get(r["symbol"], -math.inf):
                continue
            train.append(r)
            free_at[r["symbol"]] = r["label"]
        max_prior = max(max_prior, len(train))
        if len(train) < MIN_PRIOR or len({_day(r["decision"]) for r in train}) < 2:
            continue
        mean = float(np.mean([r["target"] for r in train]))
        for r, pred in zip(test, _fit(train, test), strict=True):
            scored.append(dict(r, calibrated=pred, past_mean=mean, always=1.0, cash=0.0))
    return summarize_scored(rows, scored, max_prior), scored


def summarize_scored(rows: list[dict], scored: list[dict], max_prior: int) -> dict:
    keys = ("incumbent", "base", "calibrated", "past_mean", "always", "cash")
    report = {
        "eligible": len(rows),
        "max_prior_nonoverlap": max_prior,
        "scored": len(scored),
        "scored_days": len({_day(r["decision"]) for r in scored}),
        "metrics": {k: _stats(scored, k) for k in keys},
    }
    # Descriptive uncertainty from whole UTC days, not independent ticks.
    means = {}
    for day in sorted({_day(r["decision"]) for r in scored}):
        group = [r for r in scored if _day(r["decision"]) == day]
        means[day] = float(np.mean([(r["target"] if r["calibrated"] > 0 else 0.0) - (r["target"] if r["incumbent"] > 0 else 0.0) for r in group]))
    deltas = list(means.values())
    report["calibrated_minus_incumbent_daily_mean_bps"] = float(np.mean(deltas) * 10000) if deltas else None
    report["calibrated_minus_incumbent_daily_lower_bps"] = float((np.mean(deltas) - 3 * np.std(deltas, ddof=1) / np.sqrt(len(deltas))) * 10000) if len(deltas) >= 2 else None
    report["per_coin"] = {sym: {k: _stats([r for r in scored if r["symbol"] == sym], k) for k in keys} for sym in SYMBOLS}
    return report


def _depth_value(raw: str, qty: float) -> float | None:
    """Walk strictly ordered displayed bid levels for full quantity."""
    if not math.isfinite(qty) or qty <= 0:
        return None
    try:
        bids = json.loads(raw)["bids"]
        if not isinstance(bids, list) or not bids:
            return None
        remaining, gross, prior = qty, 0.0, math.inf
        for level in bids:
            price, size = map(float, level[:2])
            if not all(math.isfinite(x) for x in (price, size)) or not 0 < price < prior or size <= 0:
                return None
            take = min(remaining, size)
            gross += price * take
            remaining -= take
            prior = price
            if remaining <= max(1e-12, qty * 1e-9):
                return gross
    except (TypeError, ValueError, KeyError, IndexError):
        return None
    return None


def _closed_legs(conn: sqlite3.Connection, r: sqlite3.Row):
    legs = conn.execute(
        "SELECT id,side,engine_id,symbol,quantity,price,fee,filled,pnl,mode,is_synthetic,counts_toward_realized FROM paper_trades WHERE opportunity=? ORDER BY filled,id", (r["opportunity"],)
    ).fetchall()
    if len(legs) < 2 or legs[0]["side"] != "BUY" or any(x["side"] != "SELL" for x in legs[1:]):
        return None
    if any(x["engine_id"] != r["engine_id"] or x["symbol"] != r["symbol"] or x["mode"] != "paper" or x["is_synthetic"] or not x["counts_toward_realized"] for x in legs):
        return None
    values = [[_num(x[k]) for k in ("quantity", "price", "fee", "filled")] for x in legs]
    if any(any(v is None for v in row) or row[0] <= 0 or row[1] <= 0 or row[2] < 0 for row in values):
        return None
    qty, price, fee, bought = values[0]
    if not math.isclose(sum(v[0] for v in values[1:]), qty, rel_tol=1e-8, abs_tol=1e-10):
        return None
    if not all(bought <= v[3] <= r["closed_at"] + 1e-5 for v in values[1:]):
        return None
    costs = qty * price + fee
    proceeds = sum(v[0] * v[1] - v[2] for v in values[1:])
    realized = _num(r["realized_net"])
    if realized is None or not math.isclose((proceeds - costs) / costs, realized, rel_tol=1e-6, abs_tol=1e-7):
        return None
    return qty, price, fee, bought, costs, proceeds, values[1][3], values[-1][3]


def _continuation(conn, market, r, base, legs, counts):
    qty, price, fee, bought, cost, proceeds, first_sell, _last_sell = legs
    # One predeclared management observation; do not cherry-pick the most
    # profitable quote/decision. Prior partial exits or a protective SELL at
    # that checkpoint are excluded, not overridden.
    point = conn.execute(
        "SELECT * FROM paper_position_decisions WHERE opportunity=? AND evaluated_at>=? ORDER BY evaluated_at,bucket,action,reason LIMIT 1",
        (r["opportunity"], bought + CHECKPOINT[r["engine_id"]]),
    ).fetchone()
    if point is None or point["action"] != "hold" or point["evaluated_at"] >= first_sell:
        counts["continuation_no_predeclared_hold"] += 1
        return None
    stamp = float(point["evaluated_at"])
    if stamp - (bought + CHECKPOINT[r["engine_id"]]) > 120.0:
        counts["continuation_missing_checkpoint"] += 1
        return None
    # The production recorder uses exactly the position opportunity + book
    # observation timestamp. Do not use a nearby later print.
    identity = f"paper_executable_quote|{r['opportunity']}|quote|{_iso(stamp)}"
    q = market.execute(
        "SELECT ts_utc,book_age_sec,levels_json,best_bid,best_ask FROM decision_book_tape WHERE symbol=? AND book_source='paper_executable_quote' AND extras_json=? AND engine=? ORDER BY id LIMIT 1",
        (r["symbol"], identity, r["engine_id"]),
    ).fetchone()
    if q is None:
        counts["continuation_missing_exact_quote"] += 1
        return None
    clock, age = _clock(q["ts_utc"]), _num(q["book_age_sec"])
    if clock is None or abs(clock - stamp) > 1e-5 or age is None or not 0 <= age <= MAX_AGE:
        counts["continuation_invalid_quote"] += 1
        return None
    gross = _depth_value(q["levels_json"], qty)
    if gross is None:
        counts["continuation_insufficient_depth"] += 1
        return None
    # Use the fee rate observed on the actual entry, fixed at this point; no
    # new entry fee on the HOLD vs SELL comparison.
    liquidation = gross * (1 - fee / (qty * price))
    bid, ask = _num(q["best_bid"]), _num(q["best_ask"])
    if liquidation <= 0 or bid is None or ask is None or not 0 < bid <= ask:
        counts["continuation_invalid_quote"] += 1
        return None
    try:
        features = json.loads(point["features_json"])
        mark, high, low = (_num(features.get(k)) for k in ("mark", "high_water", "low_water"))
    except (ValueError, TypeError, AttributeError):
        return None
    terminal, unreal = _num(point["continuation_net"]), _num(point["unrealized_net"])
    if any(v is None for v in (mark, high, low, terminal, unreal)) or not math.isclose(mark, bid, rel_tol=1e-8):
        counts["continuation_missing_features"] += 1
        return None
    if min(mark, high, low) <= 0:
        return None
    baseline = (cost + qty * price * terminal - liquidation) / liquidation
    return dict(
        base,
        decision=stamp,
        target=(proceeds - liquidation) / liquidation,
        incumbent=baseline,
        applied_hold_residual=(_num(features.get("active_hold_residual")) or 0.0) * qty * price / liquidation,
        base=0.0,
        features=[baseline, unreal, mark / high - 1, mark / low - 1, (ask - bid) / ask],
        liquidation=liquidation,
        actual_exit_proceeds=proceeds,
        actual_cost=cost,
    )


def _receipt_qualified_unfilled(r, clocks, target) -> bool:
    """Require original clock/depth receipts for a new simulated label.

    Older labels remain descriptive; never manufacture a missing receipt.
    """
    try:
        history = json.loads(r["learning_provenance_json"])
        if not isinstance(history, list):
            return False
        current = next((v for v in reversed(history) if isinstance(v, dict) and v.get("role") == "current"), None)
        if current is None or current.get("price_basis") != "size_executable_quote":
            return False
        signal, recorded, observed, label, available = clocks
        if _num(current.get("label_at")) != label or _num(current.get("available_at")) != available or _num(current.get("net_return")) != target:
            return False
        q = current.get("quote_clock")
        if not isinstance(q, dict) or q.get("version") != 1:
            return False
        if _num(q.get("observed_at")) != observed or _num(q.get("priority_recorded_at")) != recorded:
            return False
        ref, entry, age, exit_, exit_age, ask, qty, bid, fee, rate = (
            _num(q.get(k))
            for k in ("entry_reference_at", "entry_quote_at", "entry_book_age_sec", "exit_quote_at", "exit_book_age_sec", "entry_avg_ask", "quantity", "exit_avg_bid", "entry_fee", "fee_rate")
        )
        if None in (ref, entry, age, exit_, exit_age, ask, qty, bid, fee, rate):
            return False
        horizon = r["horizon_sec"]
        if (
            ref != max(signal, recorded, observed)
            or not 0 <= ref - entry <= 30
            or not 0 <= age + ref - entry <= 30
            or age < 0
            or not 0 <= exit_age <= 30
            or exit_ != label
            or not ref + horizon <= label <= ref + horizon + 90
            or not min(ask, qty, bid) > 0
            or not 0 <= rate < 1
            or fee < 0
        ):
            return False
        cost = ask * qty + fee
        if not math.isfinite(cost) or cost <= 0:
            return False
        return math.isclose(fee, ask * qty * rate, rel_tol=1e-7, abs_tol=1e-8) and math.isclose((bid * qty * (1 - rate) - cost) / cost, target, rel_tol=1e-7, abs_tol=1e-9)
    except (ValueError, TypeError, KeyError, IndexError, OverflowError):
        return False


def collect(paper: sqlite3.Connection, market: sqlite3.Connection, as_of: float, *, actual_only: bool = False) -> tuple[dict, dict]:
    rows = {engine: {h: [] for h in ("BUY_actual", "BUY_unfilled", "BUY_unfilled_receipt_qualified", "HOLD")} for engine in ENGINES}
    rejects = {engine: Counter() for engine in ENGINES}
    actual = paper.execute(
        """SELECT f.*,c.decision_at,c.sealed_forecast_at,p.recorded_at,p.forecasts_json,
                 r.created_at AS available,c.closed_at AS chain_close
           FROM paper_forecast_error_log f JOIN paper_execution_chain c
             ON c.opportunity=f.opportunity AND c.engine_id=f.engine_id AND c.symbol=f.symbol
           JOIN paper_entry_priority p ON p.engine_id=c.engine_id AND p.decision_at=c.decision_at
           LEFT JOIN market_role_trade_outcomes r ON r.trade_id='paper-close:'||f.opportunity AND r.buy_trade_id=f.opportunity
           WHERE f.closed_at<? AND f.forecast_lineage='paired_decision_time'
             AND c.chain_status='ROUND_TRIP_CLOSED' AND f.outcome_source='PAPER_BROKER_CONFIRMED'""",
        (as_of,),
    ).fetchall()
    for r in actual:
        eng, sym = r["engine_id"], r["symbol"]
        if eng not in ENGINES or sym not in SYMBOLS:
            continue
        counter = rejects[eng]
        decision, available, label = _clock(r["recorded_at"]), _clock(r["available"]), _clock(r["closed_at"])
        if None in (decision, available, label) or not decision < label < available < as_of or abs(label - r["chain_close"]) > 1e-5:
            counter["actual_unverified_availability"] += 1
            continue
        pred = _num(r["predicted_net"])
        if sealed_forecast_digest(paper, r["opportunity"], eng, sym, pred) is None:
            counter["actual_unverified_seal"] += 1
            continue
        meta = json.loads(r["forecasts_json"])[r["opportunity"]]
        feat = _features(meta, ENTRY_FEATURES)
        legs = _closed_legs(paper, r)
        if feat is None or legs is None:
            counter["actual_incomplete_features_or_fill_legs"] += 1
            continue
        _qty, _price, _fee, bought, cost, proceeds, _first_sell, last_sell = legs
        if decision > bought:
            counter["actual_future_priority"] += 1
            continue
        base = {
            "id": r["opportunity"],
            "symbol": sym,
            "setup": r["setup"],
            "regime": meta.get("regime_primary"),
            "engine": eng,
            "decision": decision,
            "label": label,
            "available": available,
            "target": (proceeds - cost) / cost,
            "incumbent": pred,
            "base": feat[0],
            "features": feat,
            "cost": cost,
            "proceeds": proceeds,
            "entry": bought,
            "exit": last_sell,
        }
        rows[eng]["BUY_actual"].append(base)
        hold = _continuation(paper, market, r, base, legs, counter)
        if hold is not None:
            rows[eng]["HOLD"].append(hold)
        if actual_only:
            # Learn the correction against the original forecast so a deployed
            # correction is not counted a second time on subsequent updates.
            base["incumbent"] -= _num(meta.get("active_entry_residual")) or 0.0
            if hold is not None:
                hold["incumbent"] -= hold["applied_hold_residual"]
    if actual_only:
        return rows, {k: dict(v) for k, v in rejects.items()}
    unfilled = paper.execute(
        """SELECT o.*,p.recorded_at,p.forecasts_json,d.observed_at FROM paper_counterfactual_outcomes o
           JOIN paper_entry_priority p ON p.engine_id=o.engine_id AND p.decision_at=o.decision_at
           JOIN paper_decisions d ON d.opportunity=o.opportunity AND d.engine_id=o.engine_id
             AND d.symbol=o.symbol AND d.decision_at=o.decision_at AND d.result=o.decision_result
           WHERE d.result!='PAPER_FILLED'
             AND NOT EXISTS (SELECT 1 FROM paper_trades t WHERE t.opportunity=o.opportunity
                 AND t.side='BUY' AND t.mode='paper' AND t.is_synthetic=0)
             AND o.price_basis='size_executable_quote' AND o.execution_revision>=2 AND o.available_at<?""",
        (as_of,),
    ).fetchall()
    for r in unfilled:
        eng, sym = r["engine_id"], r["symbol"]
        if eng not in ENGINES or sym not in SYMBOLS:
            continue
        try:
            meta = json.loads(r["forecasts_json"]).get(r["opportunity"])
            feat = _features(meta, ENTRY_FEATURES) if isinstance(meta, dict) else None
            clocks = [_clock(r[k]) for k in ("decision_at", "recorded_at", "observed_at", "label_at", "available_at")]
            sealed = _clock(meta.get("sealed_at")) if isinstance(meta, dict) else None
            if (
                None in clocks
                or sealed is None
                or not sealed <= clocks[0] <= clocks[1]
                or not clocks[0] <= clocks[2]
                or not max(clocks[1], clocks[2]) < clocks[3] < clocks[4] < as_of
                or feat is None
                or not meta.get("model_digest")
                or r["horizon_sec"] != HORIZON[eng]
            ):
                rejects[eng]["unfilled_unverified_forecast_or_clock"] += 1
                continue
            target, pred = _num(r["counterfactual_net_return"]), _num(meta["expected_net"])
            if target is None or pred is None:
                continue
            row = {
                "id": r["opportunity"],
                "symbol": sym,
                "setup": r["setup"],
                "regime": meta.get("regime_primary"),
                "engine": eng,
                "decision": max(clocks[1], clocks[2]),
                "label": clocks[3],
                "available": clocks[4],
                "target": target,
                "incumbent": pred,
                "base": feat[0],
                "features": feat,
            }
            if _receipt_qualified_unfilled(r, clocks, target):
                rows[eng]["BUY_unfilled_receipt_qualified"].append(row)
            else:
                # Retain legacy observations for diagnosis, not proof.
                rows[eng]["BUY_unfilled"].append(row)
                rejects[eng]["legacy_unfilled_without_exact_receipt"] += 1
        except (ValueError, TypeError, KeyError):
            rejects[eng]["unfilled_unverified_forecast_or_clock"] += 1
    return rows, {k: dict(v) for k, v in rejects.items()}


def _exit_followthrough(paper, market, base, counts, as_of):
    """Conditional post-learned-SELL quote mark; never a fill or complete policy."""
    engine, symbol, opp = base["engine"], base["symbol"], base["id"]
    legs = paper.execute(
        "SELECT side,engine_id,symbol,quantity,price,fee,filled,exit_reason,mode,is_synthetic,counts_toward_realized FROM paper_trades WHERE opportunity=? ORDER BY filled,id",
        (opp,),
    ).fetchall()
    # No partial recovery or protective exit substitution.
    reason = engine + "_LEARNED_CONTINUATION"
    if not legs or legs[-1]["side"] != "SELL" or legs[-1]["exit_reason"] != reason:
        counts["not_learned_sell"] += 1
        return None
    if (
        len(legs) != 2
        or legs[0]["side"] != "BUY"
        or any(x["engine_id"] != engine or x["symbol"] != symbol or x["mode"] != "paper" or x["is_synthetic"] or not x["counts_toward_realized"] for x in legs)
    ):
        counts["not_single_verified_round_trip"] += 1
        return None
    buy, sell = legs
    qty, price, fee, bought, sold = (_num(x) for x in (buy["quantity"], buy["price"], buy["fee"], buy["filled"], sell["filled"]))
    sell_qty = _num(sell["quantity"])
    if (
        None in (qty, price, fee, bought, sold, sell_qty)
        or qty <= 0
        or price <= 0
        or fee < 0
        or not math.isclose(qty, sell_qty, rel_tol=1e-8, abs_tol=1e-10)
        or not math.isclose(bought, base["entry"], abs_tol=1e-5, rel_tol=0)
        or not math.isclose(sold, base["exit"], abs_tol=1e-5, rel_tol=0)
    ):
        counts["invalid_actual_fill"] += 1
        return None
    decision = paper.execute(
        "SELECT * FROM paper_position_decisions WHERE opportunity=? AND action='sell' AND reason=? AND evaluated_at<=? ORDER BY evaluated_at DESC,bucket DESC LIMIT 1",
        (opp, reason, sold),
    ).fetchone()
    if decision is None:
        counts["missing_sell_decision"] += 1
        return None
    stamp = _num(decision["evaluated_at"])
    if stamp is None or not bought <= stamp <= sold or sold - stamp > 30:
        counts["sell_decision_clock_mismatch"] += 1
        return None
    target = stamp + CHECKPOINT[engine]
    deadline = min(bought + HORIZON[engine], target + FOLLOWTHROUGH_END_GRACE)
    if target > deadline:
        counts["outside_existing_horizon"] += 1
        return None
    if deadline >= as_of or base["available"] >= as_of:
        counts["not_mature"] += 1
        return None
    # Independent market-wide book sampler only, no later position-selected
    # observations or structural comparator fill. First terminal quote, not best.
    quotes = list(
        market.execute(
            """SELECT ts_utc,book_age_sec,levels_json,best_bid,best_ask,extras_json,book_source
           FROM decision_book_tape WHERE symbol=? AND book_source='paper_executable_quote'
             AND engine='' AND selected_action='quote' AND ts_utc>=? AND ts_utc<=?
           ORDER BY ts_utc,id""",
            (symbol, _iso(stamp), _iso(deadline)),
        )
    )
    # Dedicated research tape: no existing active feature reader sees these
    # added records. Old databases without the new table retain old semantics.
    if market.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='verified_ws_quote_tape'").fetchone():
        quotes.extend(
            market.execute(
                """SELECT ts_utc,book_age_sec,levels_json,best_bid,best_ask,extras_json,book_source
               FROM verified_ws_quote_tape WHERE symbol=? AND book_source=?
                 AND engine='' AND selected_action='quote' AND ts_utc>=? AND ts_utc<=?
               ORDER BY ts_utc,id""",
                (symbol, WS_QUOTE_SOURCE, _iso(stamp), _iso(deadline)),
            )
        )
        quotes.sort(key=lambda q: (q["ts_utc"], q["book_source"]))
    proceeds = base["proceeds"]
    if not math.isfinite(proceeds) or proceeds <= 0:
        counts["invalid_actual_proceeds"] += 1
        return None
    rate = fee / (qty * price)
    previous, terminal, minimum, maximum, n = stamp, None, proceeds, proceeds, 0
    try:
        features = json.loads(decision["features_json"])
    except (TypeError, ValueError):
        features = {}
    anchor = _num(features.get("anchor")) if isinstance(features, dict) else None
    anchor = anchor if anchor is not None and anchor > 0 else None
    anchor_crossed = False
    path_flags = set()
    ws_last_id, ws_samples = 0, 0
    for q in quotes:
        clock, age = _clock(q["ts_utc"]), _num(q["book_age_sec"])
        bid, ask = _num(q["best_bid"]), _num(q["best_ask"])
        if clock is None or not previous <= clock <= deadline:
            counts["invalid_quote_clock"] += 1
            return None
        is_terminal = clock >= target
        if clock - previous > FOLLOWTHROUGH_MAX_GAP:
            path_flags.add("sampling_gap")
        previous = clock
        source_valid = False
        if age is not None and q["book_source"] == WS_QUOTE_SOURCE:
            update_id = qualified_metadata(q["extras_json"], symbol=symbol, observed=clock, age=age, last_id=ws_last_id)
            try:
                levels = json.loads(q["levels_json"])
                bids = _five_levels(levels.get("bids"), bids=True)
                asks = _five_levels(levels.get("asks"), bids=False)
                source_valid = update_id is not None and bids is not None and asks is not None and bids[0][0] == bid and asks[0][0] == ask
            except (ValueError, TypeError, AttributeError):
                source_valid = False
            if source_valid:
                ws_last_id = update_id
        elif q["book_source"] == "paper_executable_quote":
            source_valid = q["extras_json"] == f"paper_executable_quote||quote|{_iso(clock)}"
        if age is None or not 0 <= age <= MAX_AGE or bid is None or ask is None or not 0 < bid <= ask or not source_valid:
            if is_terminal:
                counts["terminal_invalid_quote"] += 1
                return None
            path_flags.add("invalid_intermediate_quote")
            continue
        gross = _depth_value(q["levels_json"], qty)
        try:
            top = _num(json.loads(q["levels_json"])["bids"][0][0])
        except (ValueError, TypeError, IndexError, KeyError):
            top = None
        if gross is None or top is None or not math.isclose(top, bid, rel_tol=1e-8, abs_tol=1e-12) or gross > bid * qty * (1 + 1e-8):
            if is_terminal:
                counts["terminal_insufficient_or_invalid_full_depth"] += 1
                return None
            path_flags.add("intermediate_depth")
            continue
        value = gross * (1 - rate)
        if not math.isfinite(value) or value <= 0:
            if is_terminal:
                counts["invalid_terminal_liquidation"] += 1
                return None
            path_flags.add("invalid_intermediate_liquidation")
            continue
        n += 1
        ws_samples += int(q["book_source"] == WS_QUOTE_SOURCE)
        minimum = min(minimum, value)
        maximum = max(maximum, value)
        anchor_crossed |= anchor is not None and bid < anchor
        if is_terminal:
            terminal = value
            break
    if terminal is None:
        counts["missing_terminal_quote"] += 1
        return None
    counts["usable_terminal"] += 1
    counts["complete_sampled_path" if not path_flags else "terminal_only"] += 1
    for flag in path_flags:
        counts["terminal_only_" + flag] += 1
    return {
        "decision": stamp,
        "symbol": symbol,
        "incremental_net_bps": 10000 * (terminal - proceeds) / proceeds,
        "incremental_net_usd": terminal - proceeds,
        "observed_min_bps": 10000 * (minimum - proceeds) / proceeds,
        "observed_max_bps": 10000 * (maximum - proceeds) / proceeds,
        "sample_count": n,
        "ws_sample_count": ws_samples,
        "anchor_observable": anchor is not None,
        "observed_bid_below_anchor": anchor_crossed,
        "path_complete": not path_flags,
    }


def _followthrough_stats(rows):
    def summarize(group):
        n = len(group)
        return {
            "observed": n,
            "complete_sampled_paths": sum(r["path_complete"] for r in group),
            "terminal_only": sum(not r["path_complete"] for r in group),
            "with_certified_ws_samples": sum(r.get("ws_sample_count", 0) > 0 for r in group),
            "certified_ws_sample_count": sum(r.get("ws_sample_count", 0) for r in group),
            "mean_incremental_net_bps": float(np.mean([r["incremental_net_bps"] for r in group])) if n else None,
            "mean_sampled_downside_bps": float(np.mean([r["observed_min_bps"] for r in group])) if n else None,
            "positive": sum(r["incremental_net_bps"] > 0 for r in group),
            "negative": sum(r["incremental_net_bps"] < 0 for r in group),
            "observed_bid_below_anchor": sum(r["observed_bid_below_anchor"] for r in group),
            "anchor_observable": sum(r["anchor_observable"] for r in group),
        }

    return {
        **summarize(rows),
        "complete_sampled_path_subset": summarize([r for r in rows if r["path_complete"]]),
        "per_coin": {symbol: summarize([r for r in rows if r["symbol"] == symbol]) for symbol in SYMBOLS},
        "per_utc_day": {day: summarize([r for r in rows if _day(r["decision"]) == day]) for day in sorted({_day(r["decision"]) for r in rows})},
    }


def evaluate_exit_followthrough(paper, market, cohorts, as_of):
    cutoff = _clock(FOLLOWTHROUGH_SINCE)
    result = {}
    for engine, heads in cohorts.items():
        counts = Counter()
        rows = []
        for base in heads["BUY_actual"]:
            row = _exit_followthrough(paper, market, base, counts, as_of)
            if row is not None:
                rows.append(row)
        result[engine] = {
            "coverage": dict(counts),
            "development": _followthrough_stats([r for r in rows if r["decision"] < cutoff]),
            "prospective": _followthrough_stats([r for r in rows if r["decision"] >= cutoff]),
        }
    return {
        "prospective_since": FOLLOWTHROUGH_SINCE,
        "qualification": (
            "conditional learned-sell followthrough quote marks, not fills or complete policy; sampled path cannot establish protective or structural exit eligibility; no hypothetical trade credited"
        ),
        "benchmark": "actual net sale proceeds versus full-size first sampled bid-depth mark after fixed checkpoint, fee counted once; no trade authority",
        "coverage_qualification": "terminal-only marks never validate an executable path; sampled downside and anchor breaches cannot establish absence of protective exits",
        "checkpoint_seconds": CHECKPOINT,
        "existing_horizon_seconds": HORIZON,
        "per_engine": result,
        "promotion_supported": False,
        "authority_changed": False,
    }


def sequential_observed_cohort(rows: list[dict], prediction: str, principal: float) -> dict:
    """Fixed observed notional and realized liquidation; not a complete policy.
    Missing opportunities and alternative fills cannot be inferred.
    """
    cash = principal
    positions: list[dict] = []
    total, peak, dd, entries, skipped = 0.0, principal, 0.0, 0, 0
    for r in sorted(rows, key=lambda r: (r["entry"], r["id"])):
        for pos in sorted(positions[:], key=lambda p: p["exit"]):
            if pos["exit"] <= r["entry"]:
                cash += pos["proceeds"]
                total += pos["proceeds"] - pos["cost"]
                positions.remove(pos)
                peak = max(peak, principal + total)
                dd = max(dd, peak - (principal + total))
        if r[prediction] <= 0:
            continue
        if r["cost"] > cash + 1e-9 or any(p["symbol"] == r["symbol"] for p in positions):
            skipped += 1
            continue
        # Existing eight-slot (four per engine), per-engine half sleeve is
        # applied conservatively on closed-equity capital, never future marks.
        engine_pos = [p for p in positions if p["engine"] == r["engine"]]
        if len(engine_pos) >= 4 or sum(p["cost"] for p in engine_pos) + r["cost"] > (principal + total) / 2 + 1e-9:
            skipped += 1
            continue
        positions.append(r)
        cash -= r["cost"]
        entries += 1
    for pos in sorted(positions, key=lambda p: p["exit"]):
        cash += pos["proceeds"]
        total += pos["proceeds"] - pos["cost"]
        peak = max(peak, principal + total)
        dd = max(dd, peak - (principal + total))
    return {
        "entries": entries,
        "capacity_skips": skipped,
        "closed_equity": round(cash, 4),
        "net_usd": round(total, 4),
        "closed_equity_drawdown": round(dd, 4),
        "reconciliation_residual": round(cash - principal - total, 9),
    }


def evaluate(paper_path: Path, market_path: Path, as_of: float, prospective_since: float | None = None) -> dict:
    from backend.services.autonomous_research.paper_policy_review import buy_hold_marks, review

    with closing(_open(paper_path)) as paper, closing(_open(market_path)) as market:
        paper.execute("BEGIN")
        principal = float(paper.execute("SELECT principal FROM paper_account WHERE id=1").fetchone()[0])
        cohorts, rejects = collect(paper, market, as_of)
        followthrough = evaluate_exit_followthrough(paper, market, cohorts, as_of)
        starts = [r["decision"] for heads in cohorts.values() for r in heads["BUY_actual"]
                  if prospective_since is None or r["decision"] >= prospective_since]
        start = prospective_since if prospective_since is not None else min(starts, default=None)
        benchmark = None
        if start is not None and market.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='decision_book_tape'"
        ).fetchone():
            benchmark = buy_hold_marks(market, start, as_of, principal)

    report, scored_actual, scored_fresh_actual, prospective = {}, [], [], {}
    for engine, heads in cohorts.items():
        report[engine] = {}
        prospective[engine] = {}
        for head, rows in heads.items():
            report[engine][head], scored = walk_forward(rows)
            if head == "BUY_actual":
                scored_actual.extend(scored)
            if prospective_since is not None:
                # Fixed midnight training cutoff cannot drift when delayed outcomes
                # arrive or the first eligible observation changes.
                full, fixed = walk_forward(rows, fixed_day_start=True)
                fresh = [r for r in rows if r["decision"] >= prospective_since]
                fresh_scored = [r for r in fixed if r["decision"] >= prospective_since]
                prospective[engine][head] = summarize_scored(fresh, fresh_scored, full["max_prior_nonoverlap"])
                if head == "BUY_actual":
                    scored_fresh_actual.extend(fresh_scored)
    return {
        "as_of": _iso(as_of),
        "qualification": "development_only_matched_selected_observations_not_full_policy",
        "promotion_supported": False,
        "authority_changed": False,
        "benchmark_qualification": "incumbent and base are diagnostic forecast-sign actions; always is the observed selected cohort action, not full incumbent; cash/immediate sale is zero",
        "prospective_since": _iso(prospective_since) if prospective_since is not None else None,
        "prospective_qualification": "frozen evaluator; fresh decisions only; fixed UTC-day start training cutoff; matured observed cohorts, not full-policy prospective P&L",
        "prospective_per_engine": prospective if prospective_since is not None else None,
        "early_sell_followthrough": followthrough,
        "buy_hold_marks": benchmark,
        "residual_review": review(cohorts, principal, reserved_from=prospective_since),
        "rejects": rejects,
        "per_engine": report,
        "observed_entry_cohort_account": {k: sequential_observed_cohort(scored_actual, k, principal) for k in ("incumbent", "base", "calibrated", "past_mean", "always", "cash")},
        "prospective_observed_entry_cohort_account": {k: sequential_observed_cohort(scored_fresh_actual, k, principal) for k in ("incumbent", "base", "calibrated", "past_mean", "always", "cash")}
        if scored_fresh_actual
        else None,
        "continuation_qualification": "first fixed hold checkpoint, hypothetical full displayed bid liquidation vs actual subsequent sale; no passive or guaranteed fill",
        "unfilled_qualification": (
            "BUY_unfilled is legacy descriptive-only; BUY_unfilled_receipt_qualified requires original forecast/evaluation and full displayed-price receipts; "
            "neither represents actual eligible orders or guaranteed fills"
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paper-db", required=True, type=Path)
    parser.add_argument("--market-db", required=True, type=Path)
    parser.add_argument("--as-of", required=True)
    parser.add_argument("--prospective-since")
    args = parser.parse_args()
    at = _clock(args.as_of)
    if at is None:
        parser.error("as-of requires an explicit time zone")
    since = _clock(args.prospective_since) if args.prospective_since else None
    if args.prospective_since and (since is None or since > at):
        parser.error("prospective-since requires an explicit time zone and cannot exceed as-of")
    print(json.dumps(evaluate(args.paper_db, args.market_db, at, since), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
