"""Verified paper attribution. Never read the retired portfolio trade table."""

from __future__ import annotations

import json
import math
import time
from collections import defaultdict
from statistics import fmean


def _number(value):
    try:
        x = float(value)
        return x if math.isfinite(x) else None
    except (ValueError, TypeError, OverflowError):
        return None


def _object(raw):
    try:
        value = json.loads(raw or "{}")
        return value if isinstance(value, dict) else {}
    except (TypeError, ValueError):
        return {}


def _mean(values):
    valid = [v for v in values if v is not None and math.isfinite(v)]
    return fmean(valid) if valid else None


def _read_rounds(db, before):
    # Aggregate all sell legs before joining any per-decision observations.
    sql = """
    WITH exits AS (
        SELECT opportunity,engine_id,symbol,sum(pnl) pnl,sum(quantity) sold,
               sum(fee) fees,count(*) legs,min(filled) first_sell,max(filled) last_sell
        FROM paper_trades
        WHERE side='SELL' AND mode='paper' AND is_synthetic=0 AND counts_toward_realized=1
          AND filled < ?
        GROUP BY opportunity,engine_id,symbol HAVING count(pnl)=count(*)
    )
    SELECT c.opportunity,c.engine_id,c.symbol,c.setup,c.decision_at,c.closed_at,
           c.entry_context_json,c.model_digest,c.prediction_id,c.sealed_forecast_at,
           b.filled,b.price,b.quantity,b.fee,b.code_sha,e.pnl,e.sold,e.fees,e.legs,e.first_sell,e.last_sell,
           p.recorded_at,p.forecasts_json,f.regime_label,f.exit_reason,f.forecast_lineage,
           f.predicted_net,f.model_digest AS forecast_digest
    FROM paper_execution_chain c
    JOIN exits e USING(opportunity,engine_id,symbol)
    JOIN paper_trades b ON b.id=c.entry_fill_id AND b.opportunity=c.opportunity
      AND b.engine_id=c.engine_id AND b.symbol=c.symbol AND b.side='BUY'
      AND b.is_synthetic=0 AND b.mode='paper'
    LEFT JOIN paper_entry_priority p ON p.engine_id=c.engine_id AND p.decision_at=c.decision_at
    LEFT JOIN paper_forecast_error_log f ON f.opportunity=c.opportunity AND f.engine_id=c.engine_id
      AND f.symbol=c.symbol AND f.setup=c.setup AND f.outcome_source='PAPER_BROKER_CONFIRMED'
    WHERE c.chain_status='ROUND_TRIP_CLOSED' AND c.closed_at < ?
    ORDER BY c.decision_at,c.opportunity
    """
    for r in db.execute(sql, (before, before)):
        if any(_number(r[k]) is None for k in ("quantity", "sold", "price", "fee", "fees", "pnl", "first_sell", "filled")):
            continue
        if not (r["quantity"] > 0 and 0 < r["sold"] <= r["quantity"] * 1.000001 and r["price"] > 0 and r["fee"] >= 0 and r["fees"] >= 0 and r["first_sell"] >= r["filled"]):
            continue
        entry_fee = r["fee"] * r["sold"] / r["quantity"]
        cost = r["sold"] * r["price"] + entry_fee
        ctx = _object(r["entry_context_json"])
        meta = _object(r["forecasts_json"]).get(r["opportunity"])
        meta = meta if isinstance(meta, dict) else {}
        pred = _number(r["predicted_net"])
        paired = (
            pred is not None
            and r["forecast_lineage"] == "paired_decision_time"
            and r["model_digest"]
            and r["model_digest"] == r["forecast_digest"]
            and r["sealed_forecast_at"] is not None
            and r["recorded_at"] is not None
            and r["sealed_forecast_at"] <= r["decision_at"] <= r["recorded_at"] <= r["filled"]
            and all(m.get("prediction_id") == r["prediction_id"] and m.get("model_digest") == r["model_digest"] and _number(m.get("expected_net")) == pred for m in (meta, ctx))
        )
        ask = _number(ctx.get("decision_ask"))
        base = _number(ctx.get("base_qty"))
        yield {
            "opportunity": r["opportunity"],
            "engine": r["engine_id"],
            "symbol": r["symbol"],
            "setup": r["setup"],
            "regime": r["regime_label"] or "unknown",
            "exit": r["exit_reason"] or "unknown",
            "version": r["code_sha"] or "unknown",
            "decision": r["decision_at"],
            "opened": r["filled"],
            "first_sell": r["first_sell"],
            "closed": max(r["closed_at"], r["last_sell"]),
            "pred": pred if paired else None,
            "net": r["pnl"] / cost,
            "pnl": r["pnl"],
            "basis": cost,
            "fees": r["fees"] + entry_fee,
            "legs": r["legs"],
            "sd": _number(meta.get("predictive_sd")),
            "size": r["quantity"] / base if base and base > 0 else None,
            "slippage": r["price"] / ask - 1 if ask and ask > 0 else None,
            "prior": _number(meta.get("posterior_estimate")) if paired else None,
            "components": {
                k: _number(meta.get(k))
                for k in (
                    "mtf_live_adjustment",
                    "role_learned_adjustment",
                    "regime_adjustment",
                    "counterfactual_adjustment",
                    "continuation_rank_pull",
                    "day_context_tilt",
                    "forecast_calibration_adjustment",
                )
            },
        }


def _hold_evidence(db, rows):
    # Equal weight per position. Compare one first hold with its later outcome.
    # A mark is an estimate, never booked proceeds or a guaranteed execution.
    for r in rows:
        hold = db.execute(
            """
            SELECT unrealized_net,continuation_net FROM paper_position_decisions
            WHERE opportunity=? AND action='hold' AND evaluated_at>=? AND evaluated_at<?
              AND unrealized_net IS NOT NULL AND continuation_net IS NOT NULL
            ORDER BY evaluated_at,bucket,reason LIMIT 1
        """,
            (r["opportunity"], r["opened"], r["first_sell"]),
        ).fetchone()
        if hold is not None and all(_number(v) is not None for v in hold):
            r["hold_delta"] = r["net"] - hold[0]
            r["hold_error"] = r["net"] - hold[1]


def _summary(rows):
    paired = [r for r in rows if r["pred"] is not None]
    losses = -sum(min(0, r["pnl"]) for r in rows)
    gains = sum(max(0, r["pnl"]) for r in rows)
    basis = sum(r["basis"] for r in rows)
    net = gains - losses
    return {
        "n": len(rows),
        "fills": sum(r["legs"] for r in rows),
        "paired": len(paired),
        "wins": sum(r["pnl"] > 0 for r in rows),
        "pnl": net,
        "fees": sum(r["fees"] for r in rows),
        "profit_factor": gains / losses if losses else None,
        "net_per_dollar": net / basis if basis else None,
        "avg_net_pct": _mean(r["net"] for r in rows),
        "forecast": _mean(r["pred"] for r in paired),
        "actual": _mean(r["net"] for r in paired),
        "bias": _mean(r["pred"] - r["net"] for r in paired),
        "mae": _mean(abs(r["pred"] - r["net"]) for r in paired),
        "hold_n": sum("hold_delta" in r for r in rows),
        "hold_delta": _mean(r.get("hold_delta") for r in rows),
        "hold_error": _mean(r.get("hold_error") for r in rows),
        "size_n": sum(r["size"] is not None for r in rows),
        "slippage": _mean(r["slippage"] for r in rows),
        "slippage_n": sum(r["slippage"] is not None for r in rows),
        "duration": _mean((r["closed"] - r["opened"]) / 60 for r in rows),
    }


def _groups(rows, key):
    groups = defaultdict(list)
    for r in rows:
        groups[str(key(r))].append(r)
    return {k: _summary(v) for k, v in sorted(groups.items())}


def _learning(rows):
    paired = [r for r in rows if r["pred"] is not None and r["prior"] is not None]

    # Compare sealed components on identical actual decisions. No re-ranking.
    def gain(r, value):
        return abs(value - r["net"]) - abs(r["pred"] - r["net"])

    effects = {}
    for name in paired[0]["components"] if paired else ():
        sample = [r for r in paired if r["components"][name] not in (None, 0)]
        effects[name] = {
            "n": len(sample),
            "error_reduction": _mean(gain(r, r["pred"] - r["components"][name]) for r in sample),
        }
    return {
        "n": len(paired),
        "error_reduction": _mean(gain(r, r["prior"]) for r in paired),
        "components": effects,
    }


def _missed(db, before):
    from backend.services.autonomous_research.verified_action_economics import (
        HORIZON,
        _receipt_qualified_unfilled,
    )

    groups = defaultdict(list)
    for r in db.execute(
        """
        SELECT x.*,p.recorded_at,d.observed_at
        FROM paper_counterfactual_outcomes x
        JOIN paper_decisions d USING(opportunity,engine_id,symbol,setup,decision_at)
        JOIN paper_entry_priority p ON p.engine_id=x.engine_id AND p.decision_at=x.decision_at
        WHERE x.price_basis='size_executable_quote' AND x.outcome_source='COUNTERFACTUAL_SIMULATED'
          AND x.available_at < ? AND x.execution_revision>=2 AND x.label_at<x.available_at
          AND d.result=x.decision_result AND d.result!='PAPER_FILLED'
          AND NOT EXISTS (SELECT 1 FROM paper_trades t WHERE t.opportunity=x.opportunity
                          AND t.side='BUY' AND t.is_synthetic=0 AND t.mode='paper')
    """,
        (before,),
    ):
        clocks = [_number(r[k]) for k in ("decision_at", "recorded_at", "observed_at", "label_at", "available_at")]
        target = _number(r["counterfactual_net_return"])
        if None in clocks or target is None or r["horizon_sec"] != HORIZON.get(r["engine_id"]):
            continue
        if clocks[0] > min(clocks[1:3]) or max(clocks[1:3]) >= clocks[3]:
            continue
        if _receipt_qualified_unfilled(r, clocks, target):
            groups[r["engine_id"], r["symbol"], r["setup"], r["decision_result"]].append(target)
    return [{"engine_id": e, "symbol": s, "setup": k, "decision_result": d, "n": len(v), "avg_net": fmean(v)} for (e, s, k, d), v in sorted(groups.items())]


def calibration(market_path):
    from backend.services.verified_paper_execution import _connect, ledger_path

    with _connect(ledger_path(market_path), read_only=True) as db:
        db.execute("BEGIN")
        before = time.time()
        rows = list(_read_rounds(db, before))
        _hold_evidence(db, rows)
        missed = _missed(db, before)
        scans = {}
        for engine in ("DAY_V2", "SCALP_V2"):
            last = db.execute(
                """
                SELECT bar_open,evaluated_at,reason,evidence_json FROM paper_engine_scans
                WHERE engine_id=? ORDER BY bar_open DESC LIMIT 1
            """,
                (engine,),
            ).fetchone()
            if last:
                evidence = _object(last["evidence_json"])
                scans[engine] = {
                    "evaluated": last["evaluated_at"],
                    "reason": last["reason"],
                    "btc_5m": _number(evidence.get("btc_5m_ret")),
                    "symbols": {sym: v.get("reason") for sym, v in (evidence.get("symbols") or {}).items() if isinstance(v, dict)} if isinstance(evidence.get("symbols"), dict) else {},
                }
        counts = dict(
            db.execute(
                """
            SELECT engine_id,count(*) FROM paper_execution_chain
            WHERE chain_status='ROUND_TRIP_CLOSED' AND closed_at<? GROUP BY engine_id
        """,
                (before,),
            ).fetchall()
        )
    report = {"book": "verified_paper", "as_of": before, "engines": {}, "details": {}, "missed_simulated": missed, "latest_scans": scans}
    for engine in ("DAY_V2", "SCALP_V2"):
        subset = [r for r in rows if r["engine"] == engine]
        by_symbol = _groups(subset, lambda r: r["symbol"])
        report["engines"][engine] = by_symbol
        details = {
            "total": _summary(subset),
            "learning": _learning(subset),
            "closed_chains": counts.get(engine, 0),
        }
        for field in ("setup", "exit", "regime", "version"):
            details[field] = _groups(subset, lambda r, field=field: r[field])
        details["size"] = _groups([r for r in subset if r["size"] is not None], lambda r: "below base" if r["size"] < 0.9 else "above base" if r["size"] > 1.1 else "near base")
        details["forecast_sign"] = _groups([r for r in subset if r["pred"] is not None], lambda r: "positive" if r["pred"] > 0 else "nonpositive")
        details["uncertainty"] = _groups(
            [r for r in subset if r["pred"] is not None and r["sd"] is not None and r["sd"] > 0], lambda r: "within 1 SD" if abs(r["pred"] - r["net"]) <= r["sd"] else "outside 1 SD"
        )
        report["details"][engine] = details
    return report
