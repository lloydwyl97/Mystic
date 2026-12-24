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
        "SELECT id,side,quantity,price,fee,filled,pnl,mode,is_synthetic,counts_toward_realized FROM paper_trades WHERE opportunity=? ORDER BY filled,id", (r["opportunity"],)
    ).fetchall()
    if len(legs) < 2 or legs[0]["side"] != "BUY" or any(x["side"] != "SELL" for x in legs[1:]):
        return None
    if any(x["mode"] != "paper" or x["is_synthetic"] or not x["counts_toward_realized"] for x in legs):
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
        base=0.0,
        features=[baseline, unreal, mark / high - 1, mark / low - 1, (ask - bid) / ask],
        liquidation=liquidation,
        actual_exit_proceeds=proceeds,
        actual_cost=cost,
    )


def collect(paper: sqlite3.Connection, market: sqlite3.Connection, as_of: float) -> tuple[dict, dict]:
    rows = {engine: {h: [] for h in ("BUY_actual", "BUY_unfilled", "HOLD")} for engine in ENGINES}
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
    unfilled = paper.execute(
        """SELECT o.*,p.recorded_at,p.forecasts_json,d.observed_at FROM paper_counterfactual_outcomes o
           JOIN paper_entry_priority p ON p.engine_id=o.engine_id AND p.decision_at=o.decision_at
           JOIN paper_decisions d ON d.opportunity=o.opportunity AND d.engine_id=o.engine_id
           WHERE o.price_basis='size_executable_quote' AND o.execution_revision>=2 AND o.available_at<?""",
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
            rows[eng]["BUY_unfilled"].append(
                {
                    "id": r["opportunity"],
                    "symbol": sym,
                    "engine": eng,
                    "decision": max(clocks[1], clocks[2]),
                    "label": clocks[3],
                    "available": clocks[4],
                    "target": target,
                    "incumbent": pred,
                    "base": feat[0],
                    "features": feat,
                }
            )
        except (ValueError, TypeError, KeyError):
            rejects[eng]["unfilled_unverified_forecast_or_clock"] += 1
    return rows, {k: dict(v) for k, v in rejects.items()}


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
    with closing(_open(paper_path)) as paper, closing(_open(market_path)) as market:
        paper.execute("BEGIN")
        principal = float(paper.execute("SELECT principal FROM paper_account WHERE id=1").fetchone()[0])
        cohorts, rejects = collect(paper, market, as_of)
    report, scored_actual, prospective = {}, [], {}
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
    return {
        "as_of": _iso(as_of),
        "qualification": "development_only_matched_selected_observations_not_full_policy",
        "promotion_supported": False,
        "authority_changed": False,
        "benchmark_qualification": "incumbent and base are diagnostic forecast-sign actions; always is the observed selected cohort action, not full incumbent; cash/immediate sale is zero",
        "prospective_since": _iso(prospective_since) if prospective_since is not None else None,
        "prospective_qualification": "frozen evaluator; fresh decisions only; fixed UTC-day start training cutoff; matured observed cohorts, not full-policy prospective P&L",
        "prospective_per_engine": prospective if prospective_since is not None else None,
        "rejects": rejects,
        "per_engine": report,
        "observed_entry_cohort_account": {k: sequential_observed_cohort(scored_actual, k, principal) for k in ("incumbent", "base", "calibrated", "past_mean", "always", "cash")},
        "continuation_qualification": "first fixed hold checkpoint, hypothetical full displayed bid liquidation vs actual subsequent sale; no passive or guaranteed fill",
        "unfilled_qualification": "observed size-executable modeled paths, including capacity-ineligible candidates, not actual eligible orders",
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
