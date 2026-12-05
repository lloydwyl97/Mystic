"""Forward-only adaptive forecasts, generated one minute ahead of the decision bar."""

from __future__ import annotations

import hashlib
import json
import math
import sqlite3
import time
from collections import defaultdict
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from backend.research.adaptive_cycle import BASE, ENGINE, SYMBOLS, VERSION, _digest, _learner, _read_only, _symbol, _vector
from backend.research.prospective_collector import DEFAULT_SPOOL_DIR, SETUP_TO_STRATEGY, STRATEGY_FIXED_FORECAST, _extract_feature_dict, _load_bars, _parse_epoch
from backend.research.prospective_ledger import DEFAULT_PATH, MODEL_VERSION, assert_research_path
from backend.services.paper_learning_contract import BTC_PAPER_ENGINES, FORECAST_SCHEMA, FORECAST_SPEC, PAPER_POSTERIOR, PAPER_SERIES

LEGACY_SPEC = "next_closed_minute_ohlcv_v1"
SPEC = FORECAST_SPEC
BROKER = "BROKER_EXECUTION"
UNFUNDED = "UNFUNDED_COUNTERFACTUAL"
SIMULATED = "EXECUTABLE_DEPTH_SIMULATION"
PAPER = PAPER_POSTERIOR
PAPER_ENGINES = ENGINE | BTC_PAPER_ENGINES
PAPER_FIXED_FORECAST = STRATEGY_FIXED_FORECAST | dict.fromkeys(BTC_PAPER_ENGINES, 0.0)
SCHEMA = (
    FORECAST_SCHEMA
    + """
CREATE TABLE IF NOT EXISTS adaptive_forward_resolutions (
    specification TEXT NOT NULL, prediction_id TEXT NOT NULL, provenance TEXT NOT NULL,
    evidence_digest TEXT NOT NULL, observed_at REAL NOT NULL, result_json TEXT NOT NULL,
    PRIMARY KEY (specification, prediction_id, provenance, evidence_digest)
);
CREATE TABLE IF NOT EXISTS adaptive_forward_cycles (
    specification TEXT NOT NULL, decision_at INTEGER NOT NULL, observed_at REAL NOT NULL,
    report_json TEXT NOT NULL, PRIMARY KEY (specification, decision_at)
);
"""
)


def _check_path(trading, ledger, state) -> Path:
    target = assert_research_path(Path(state))
    for source in (Path(trading).resolve(), Path(ledger).resolve()):
        if target == source or (target.exists() and source.exists() and target.samefile(source)):
            raise ValueError("predecision state must not alias an input database")
    return target


def _table(db, name):
    return db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (name,)).fetchone() is not None


def _recover_spool_vintages(directory, targets, before):
    """Recover exact OHLCV snapshots omitted from the prediction ledger."""
    data = defaultdict(set)
    if directory is None:
        return data
    directory = Path(directory)
    dates = {datetime.fromtimestamp(stamp, tz=timezone.utc).strftime("%Y%m%d") for _, t in targets if math.isfinite(t) and t > 60 for stamp in (t - 60, t)}
    for day in sorted(dates):
        source = directory / f"decisions_{day}.jsonl"
        if not source.is_file():
            continue
        with source.open(encoding="utf-8", errors="replace") as stream:
            for line in stream:
                if not line.endswith("\n"):
                    continue
                try:
                    event = json.loads(line)
                    if not isinstance(event, dict) or event.get("event_kind") != "DECISION_CAPTURED" or event.get("authority") != "DIAGNOSTIC_ONLY":
                        continue
                    strategy = SETUP_TO_STRATEGY.get(event.get("setup"))
                    if not strategy or ENGINE[strategy] != event.get("engine_id"):
                        continue
                    closed = _parse_epoch(event.get("decision_time_utc"))
                    target = (_symbol(event.get("symbol")), closed + 60)
                    if target not in targets or _parse_epoch(event.get("decision_epoch")) != closed:
                        continue
                    snapshot = event["input_snapshot"]
                    emitted = _parse_epoch(event["event_emitted_at_utc"])
                    durable = _parse_epoch(event["spool_persisted_at_utc"])
                    if not 0 < closed <= emitted <= durable < min(before, closed + 60):
                        continue
                    if not isinstance(snapshot, dict) or snapshot.get("frozen_model_version") != MODEL_VERSION:
                        continue
                    if _parse_epoch(snapshot.get("signal_bar_close_ts")) != closed or _parse_epoch(snapshot.get("signal_bar_open_ts")) != closed - 60:
                        continue
                    packed = json.dumps(snapshot, sort_keys=True, separators=(",", ":")).encode()
                    if hashlib.sha256(packed).hexdigest()[:32] != event.get("input_snapshot_sha256"):
                        continue
                    vector = tuple(float(snapshot["frozen_features"][k]) for k in BASE)
                    if np.isfinite(vector).all():
                        data[target].add(vector)
                except (KeyError, TypeError, ValueError):
                    continue
    return data


def _attributions(store, before):
    if not _table(store, "adaptive_cycles"):
        return {}
    latest = store.execute("SELECT id FROM adaptive_cycles WHERE version=? AND observed_at<? ORDER BY id DESC LIMIT 1", (VERSION, before)).fetchone()
    if not latest:
        return {}
    return {
        pid: (status, json.loads(outcome) if outcome else None)
        for pid, outcome, status in store.execute("SELECT prediction_id,broker_outcome_json,status FROM adaptive_attributions WHERE cycle_id=?", (latest[0],))
    }


def _sealed(store, r, specifications=(SPEC,)):
    target = _parse_epoch(r["decision_time_utc"])
    return store.execute(
        f"""
        SELECT features_json, observed_committed_at, estimate, model_json, model_digest
        FROM adaptive_predecision
        WHERE specification IN ({",".join("?" for _ in specifications)}) AND strategy=? AND symbol=? AND decision_at=?
          AND features_closed_at=decision_at-60 AND calculated_at>=features_closed_at
          AND calculated_at<=observed_committed_at AND observed_committed_at<decision_at
        ORDER BY observed_committed_at DESC LIMIT 1
        """,
        (*specifications, r["strategy"], _symbol(r["symbol"]), target),
    ).fetchone()


def _vintages(rows, targets, before, spool_dir):
    vintage = defaultdict(set)
    for r in rows:
        closed = _parse_epoch(r["decision_time_utc"])
        seen = _parse_epoch(r["submitted_at_utc"])
        if 0 < closed <= seen < min(before, closed + 60) and (x := _vector(r, "ohlcv")) is not None:
            vintage[_symbol(r["symbol"]), closed + 60].add(x)
    for key, values in _recover_spool_vintages(spool_dir, targets, before).items():
        vintage[key].update(values)
    return vintage


def _prior_input(store, row, vintage):
    captured = _sealed(store, row, (SPEC, LEGACY_SPEC))
    if captured:
        return json.loads(captured[0])
    values = vintage[_symbol(row["symbol"]), _parse_epoch(row["decision_time_utc"])]
    return list(next(iter(values))) if len(values) == 1 else None


def _training(store, ledger, before, spool_dir=None):
    """Train only on the exact feature vintage generated by this forward contract."""
    data = defaultdict(list)
    if not Path(ledger).is_file():
        return data
    owners = {pid: o for pid, (status, o) in _attributions(store, before).items() if status == "BROKER_RECONCILED"}
    if not owners:
        return data
    with closing(_read_only(ledger)) as source:
        rows = list(
            source.execute("""
            SELECT prediction_id,strategy,symbol,decision_time_utc,submitted_at_utc,event_emitted_at_utc,features_json
            FROM research_predictions WHERE authority='DIAGNOSTIC_ONLY'
        """)
        )
        targets = {(_symbol(r["symbol"]), _parse_epoch(r["decision_time_utc"])) for r in rows if r["prediction_id"] in owners}
        vintage = _vintages(rows, targets, before, spool_dir)
        for r in rows:
            if r["prediction_id"] not in owners or not 0 < _parse_epoch(r["submitted_at_utc"]) < before:
                continue
            outcome = owners[r["prediction_id"]]
            if not 0 < outcome["ready"] < before or outcome["cost_basis"] <= 0:
                continue
            target = _parse_epoch(r["decision_time_utc"])
            x = _prior_input(store, r, vintage)
            # An earlier immutable snapshot can bootstrap training; never
            # backdate a forecast or reconstruct its input from mutable OHLCV.
            if x is not None and target <= (outcome["submit"] or outcome["filled"]):
                data[r["strategy"]].append((r["prediction_id"], x, outcome["net_usd"] / outcome["cost_basis"]))
    for values in data.values():
        values.sort(key=lambda t: t[0])
    return data


def _counterfactuals(store, ledger, before, spool_dir):
    """Keep cost-adjusted OHLCV paths in a separate, non-executable learner."""
    data = defaultdict(list)
    if not Path(ledger).is_file():
        return data, {}
    with closing(_read_only(ledger)) as source:
        rows = list(
            source.execute("""
            SELECT p.*, e.effective_resolved_provenance
            FROM research_predictions p JOIN effective_research_predictions e USING(prediction_id)
            WHERE p.authority='DIAGNOSTIC_ONLY' ORDER BY p.decision_time_utc,p.prediction_id
        """)
        )
    cfg = _attributions(store, before)
    unfunded = [
        r
        for r in rows
        if r["strategy"] in ENGINE
        and _symbol(r["symbol"]) in SYMBOLS
        and r["outcome_status"] == "RESOLVED"
        and r["effective_resolved_provenance"] == UNFUNDED
        and r["prediction_id"] not in cfg
        and 0 < _parse_epoch(r["submitted_at_utc"]) < before
        and 0 < _parse_epoch(r["decision_time_utc"]) < _parse_epoch(r["outcome_resolved_at_utc"]) < before
        and r["realized_net"] is not None
        and math.isfinite(r["realized_net"])
    ]
    targets = {(_symbol(r["symbol"]), _parse_epoch(r["decision_time_utc"])) for r in unfunded}
    vintage = _vintages(rows, targets, before, spool_dir)
    counts = defaultdict(lambda: {"audited": 0, "missing_prior_input": 0, "overlap": 0})
    last_end = defaultdict(float)
    for r in unfunded:
        strategy = r["strategy"]
        counts[strategy]["audited"] += 1
        x = _prior_input(store, r, vintage)
        if x is None:
            counts[strategy]["missing_prior_input"] += 1
        elif _parse_epoch(r["decision_time_utc"]) < last_end[strategy]:
            counts[strategy]["overlap"] += 1
        else:
            last_end[strategy] = _parse_epoch(r["outcome_resolved_at_utc"])
            data[strategy].append((r["prediction_id"], x, r["realized_net"]))
    return data, counts


def _simulated(store, before):
    if not _table(store, "verified_replay_results"):
        return {}
    row = store.execute(
        """
        SELECT results_json FROM verified_replay_results
        WHERE created_at<? AND json_type(results_json,'$.complete_simulated_outcomes')='array'
        ORDER BY created_at DESC,rowid DESC LIMIT 1
    """,
        (before,),
    ).fetchone()
    if not row:
        return {}
    return {
        outcome["prediction_id"]: outcome["net_return"] for outcome in json.loads(row[0])["complete_simulated_outcomes"] if 0 < outcome["closed_at"] < before and math.isfinite(outcome["net_return"])
    }


def _simulation_training(store, ledger, before, spool_dir, outcomes):
    data = defaultdict(list)
    if not outcomes:
        return data
    with closing(_read_only(ledger)) as source:
        rows = list(source.execute("SELECT * FROM research_predictions WHERE authority='DIAGNOSTIC_ONLY'"))
    targets = {(_symbol(r["symbol"]), _parse_epoch(r["decision_time_utc"])) for r in rows if r["prediction_id"] in outcomes}
    vintage = _vintages(rows, targets, before, spool_dir)
    for r in rows:
        pid = r["prediction_id"]
        if pid in outcomes and r["strategy"] in ENGINE and 0 < _parse_epoch(r["submitted_at_utc"]) < before and (x := _prior_input(store, r, vintage)) is not None:
            data[r["strategy"]].append((pid, x, outcomes[pid]))
    for examples in data.values():
        examples.sort(key=lambda t: t[0])
    return data


def _paper_evidence(store, paper, before):
    """Reconcile the forward executor by immutable opportunity, not by nearest trade."""
    training = defaultdict(list)
    review = defaultdict(lambda: defaultdict(int))
    records = defaultdict(list)
    if not paper.is_file():
        return training, {}
    with closing(_read_only(paper)) as source:
        source.execute("BEGIN")
        fills = defaultdict(list)
        for leg in source.execute("""
            SELECT side,quantity,price,fee,submitted,filled,pnl,engine_id,symbol,setup,mode,opportunity
            FROM paper_trades ORDER BY filled,id
        """):
            fills[leg["opportunity"]].append(tuple(leg)[:-1])
        for row in source.execute(
            """
            SELECT d.opportunity, d.engine_id, d.symbol, d.setup, d.decision_at, d.observed_at,
                   p.opportunity IS NOT NULL AS inventory_remains
            FROM paper_decisions d LEFT JOIN paper_positions p USING(opportunity)
            WHERE d.result='PAPER_FILLED' AND d.observed_at<?
            ORDER BY d.observed_at, d.opportunity
        """,
            (before,),
        ):
            opportunity, engine, symbol, setup, decision, observed, inventory = row
            strategy = PAPER_SERIES.get(setup)
            symbol = _symbol(symbol)
            if strategy is None or PAPER_ENGINES[strategy] != engine or symbol not in SYMBOLS or (strategy in BTC_PAPER_ENGINES) != (symbol == "BTC"):
                continue
            counts = review[strategy]
            counts["entries"] += 1
            sealed = _sealed(store, {"strategy": strategy, "symbol": symbol, "decision_time_utc": decision})
            if not sealed or not 0 < sealed[1] < decision <= observed < before:
                counts["no_causal_forecast"] += 1
                continue
            if inventory:  # Includes dust and partially closed lots.
                counts["awaiting_full_close"] += 1
                continue
            legs = fills[opportunity]
            if len(legs) < 2:
                counts["awaiting_full_close"] += 1
                continue
            if (
                legs[0][0] != "BUY"
                or any(leg[0] != "SELL" for leg in legs[1:])
                or any(
                    leg[7] != engine
                    or _symbol(leg[8]) != symbol
                    or leg[9:] != (setup, "paper")
                    or not all(isinstance(x, (int, float)) and math.isfinite(x) for x in leg[1:6])
                    or not (observed <= leg[4] <= leg[5] < before and leg[1] > 0 and leg[2] > 0 and leg[3] >= 0)
                    for leg in legs
                )
                or any(leg[4] < legs[0][5] for leg in legs[1:])
                or not math.isclose(legs[0][1], sum(leg[1] for leg in legs[1:]), rel_tol=1e-8, abs_tol=1e-12)
            ):
                counts["unreconciled_fills"] += 1
                continue
            basis = legs[0][1] * legs[0][2] + legs[0][3]
            net = sum(qty * price - fee for _, qty, price, fee, *_ in legs[1:]) - basis
            if any(not isinstance(leg[6], (int, float)) or not math.isfinite(leg[6]) for leg in legs[1:]) or not math.isclose(net, sum(leg[6] for leg in legs[1:]), abs_tol=1e-7):
                counts["unreconciled_fills"] += 1
                continue
            vector = json.loads(sealed[0])
            if len(vector) != len(BASE) or not np.isfinite(vector).all():
                counts["no_causal_forecast"] += 1
                continue
            training[strategy].append((opportunity, vector, net / basis))
            counts["learned_examples"] += 1
            model = json.loads(sealed[3]).get(PAPER)
            if model is not None and opportunity not in model["training_ids"]:
                record = {
                    "strategy": strategy,
                    "engine": engine,
                    "symbol": symbol,
                    "decision_at": decision,
                    "sealed_at": sealed[1],
                    "closed_at": legs[-1][5],
                    "net_usd": net,
                    "observed_net": net / basis,
                    "cost_basis": basis,
                    "adaptive_net": model["estimate"],
                    "structural_net": PAPER_FIXED_FORECAST[strategy],
                    "prior_only": not model["training_ids"],
                }
                store.execute(
                    "INSERT OR IGNORE INTO adaptive_forward_resolutions VALUES (?,?,?,?,?,?)",
                    (SPEC, opportunity, PAPER, _digest(record), before, json.dumps(record)),
                )
                records[strategy].append(record)
            else:
                counts["training_only_no_paper_forecast"] += 1
    for strategy, matched in records.items():
        learned = [r for r in matched if not r["prior_only"]]
        review[strategy].update(
            {
                "resolved_paper_forecasts": len(matched),
                "resolved_learned_forecasts": len(learned),
                "matched_paper_book_net_usd": sum(r["net_usd"] for r in matched),
                "adaptive_mae_bps": float(np.mean([abs(r["adaptive_net"] - r["observed_net"]) for r in learned]) * 1e4) if learned else None,
                "structural_mae_bps": float(np.mean([abs(r["structural_net"] - r["observed_net"]) for r in learned]) * 1e4) if learned else None,
            }
        )
    return training, {strategy: dict(counts) for strategy, counts in review.items()}


def _resolution_report(store, ledger, before, simulated):
    """Resolve immutable predictions by exact strategy/symbol/minute and broker attribution."""
    if not Path(ledger).is_file():
        return {}
    attrs = _attributions(store, before)
    report = defaultdict(lambda: defaultdict(list))
    with closing(_read_only(ledger)) as source:
        rows = source.execute("""
            SELECT p.*, e.effective_resolved_provenance
            FROM research_predictions p JOIN effective_research_predictions e USING(prediction_id)
            WHERE p.authority='DIAGNOSTIC_ONLY'
        """)
        for r in rows:
            strategy, pid = r["strategy"], r["prediction_id"]
            if strategy not in ENGINE or not 0 < _parse_epoch(r["submitted_at_utc"]) < before:
                continue
            forecast = _sealed(store, r)
            if not forecast or forecast[2] is None or forecast[4] is None:
                continue
            decision = _parse_epoch(r["decision_time_utc"])
            status, outcome = attrs.get(pid, (None, None))
            models = json.loads(forecast[3])
            labels = []
            if status == "BROKER_RECONCILED" and decision <= (outcome["submit"] or outcome["filled"]) and 0 < outcome["ready"] < before and outcome["cost_basis"] > 0:
                labels.append((BROKER, outcome["net_usd"] / outcome["cost_basis"], forecast[2], models["broker_training_ids"]))
            elif (
                status is None
                and r["outcome_status"] == "RESOLVED"
                and r["effective_resolved_provenance"] == UNFUNDED
                and decision < _parse_epoch(r["outcome_resolved_at_utc"]) < before
                and r["realized_net"] is not None
            ):
                labels.append((UNFUNDED, r["realized_net"], models["unfunded"]["estimate"], models["unfunded"]["training_ids"]))
            if pid in simulated:
                depth = models[SIMULATED]
                labels.append((SIMULATED, simulated[pid], depth["estimate"], depth["training_ids"]))
            fixed = r["fixed_forecast"] if r["fixed_forecast"] is not None else STRATEGY_FIXED_FORECAST[strategy]
            for provenance, actual, learned, training_ids in labels:
                if not math.isfinite(actual) or pid in training_ids:
                    continue
                record = {
                    "strategy": strategy,
                    "observed_net": actual,
                    "adaptive_net": learned,
                    "structural_net": fixed,
                    "decision_at": decision,
                    "sealed_at": forecast[1],
                    "prior_only": not training_ids,
                    "broker_outcome": outcome if provenance == BROKER else None,
                }
                store.execute("INSERT OR IGNORE INTO adaptive_forward_resolutions VALUES (?,?,?,?,?,?)", (SPEC, pid, provenance, _digest(record), before, json.dumps(record)))
                report[strategy][provenance].append(record)
    return {
        strategy: {
            provenance: {
                "resolved": len(records),
                "learned_forecasts": sum(not r["prior_only"] for r in records),
                "adaptive_mae_bps": float(np.mean([abs(r["adaptive_net"] - r["observed_net"]) for r in records]) * 1e4),
                "structural_mae_bps": float(np.mean([abs(r["structural_net"] - r["observed_net"]) for r in records]) * 1e4),
                "broker_net_usd": sum(r["broker_outcome"]["net_usd"] for r in records) if provenance == BROKER else None,
            }
            for provenance, records in populations.items()
        }
        for strategy, populations in report.items()
    }


def issue_predecision(trading, ledger, state, *, clock=time.time, spool_dir=None, paper_path=None):
    """Freeze visible bars for the next decision; a second transaction seals the commit."""
    target = _check_path(trading, ledger, state)
    paper = Path(paper_path).resolve() if paper_path is not None else Path(trading).resolve().with_name("verified_paper_execution.db")
    if target == paper or (target.exists() and paper.exists() and target.samefile(paper)):
        raise ValueError("predecision state must not alias the paper ledger")
    started = clock()
    closed = math.floor(started / 60) * 60
    decision = closed + 60
    target.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(target, timeout=5)) as store:
        store.executescript(SCHEMA)
        with closing(_read_only(trading)) as db:
            bars = _load_bars(db, since_epoch=closed - 5400, until_epoch=closed - 60) if _table(db, "feature_ohlcv") else {}
        features = {}
        for symbol in sorted(SYMBOLS):
            values = _extract_feature_dict(bars, symbol, closed - 60)
            if values is not None:
                vector = tuple(values[k] for k in BASE)
                if np.isfinite(vector).all():
                    features[symbol] = vector
        if spool_dir is None and Path(ledger).resolve() == DEFAULT_PATH:
            spool_dir = DEFAULT_SPOOL_DIR
        training = _training(store, ledger, started, spool_dir)
        proxies, proxy_counts = _counterfactuals(store, ledger, started, spool_dir)
        simulated_outcomes = _simulated(store, started)
        depth_training = _simulation_training(store, ledger, started, spool_dir, simulated_outcomes)
        issued = []
        with store:
            paper_training, paper_report = _paper_evidence(store, paper, started)
            resolved = _resolution_report(store, ledger, started, simulated_outcomes)
            cohorts = PAPER_ENGINES if paper.is_file() else ENGINE
            for strategy in cohorts:
                btc_trial = strategy in BTC_PAPER_ENGINES
                if btc_trial and "BTC" not in features:
                    continue
                train = training.get(strategy, [])
                proxy = proxies.get(strategy, [])
                depth = depth_training.get(strategy, [])
                paper_examples = paper_training[strategy]
                ids = [t[0] for t in train]
                proxy_ids = [t[0] for t in proxy]
                digest = _digest([SPEC, strategy, train, proxy, depth, paper_examples])
                # BTC starts with the existing neutral 0% prior; neither
                # altcoin labels nor the verified SCALP forecast transfer.
                prior = "DAY" if btc_trial else strategy
                broker_learner, shadow_learner, depth_learner = (_learner(prior) for _ in range(3))
                paper_learner = _learner(prior)
                for learner, examples in ((broker_learner, train), (shadow_learner, proxy), (depth_learner, depth), (paper_learner, paper_examples)):
                    for _, x, net in examples:
                        learner.update(x, net)
                for symbol, x in ({"BTC": features["BTC"]} if btc_trial else features).items():
                    estimate, model = broker_learner.predict(x)
                    shadow, shadow_model = shadow_learner.predict(x)
                    simulated, depth_model = depth_learner.predict(x)
                    paper_estimate, paper_model = paper_learner.predict(x)
                    model["broker_training_ids"] = ids
                    model["unfunded"] = shadow_model | {"estimate": shadow, "training_ids": proxy_ids}
                    model[SIMULATED] = depth_model | {"estimate": simulated, "training_ids": [t[0] for t in depth]}
                    model[PAPER] = paper_model | {"estimate": paper_estimate, "training_ids": [t[0] for t in paper_examples]}
                    calculated = clock()
                    if not closed <= calculated < decision:
                        continue
                    result = store.execute(
                        """
                        INSERT INTO adaptive_predecision VALUES (?,?,?,?,?,?,NULL,?,?,?,?,?)
                        ON CONFLICT DO NOTHING
                        RETURNING rowid
                    """,
                        (SPEC, strategy, symbol, decision, closed, calculated, json.dumps(x), estimate, json.dumps(model), json.dumps(ids), digest),
                    ).fetchone()
                    if result:
                        issued.append(result[0])
        # A crash before this observation leaves an unsealed input. A restart
        # never retroactively certifies such an input or changes an issued score.
        sealed = clock()
        if sealed < decision and issued:
            with store:
                store.executemany("UPDATE adaptive_predecision SET observed_committed_at=? WHERE rowid=? AND observed_committed_at IS NULL", [(sealed, rid) for rid in issued])
        report = {
            "decision_at": decision,
            "inputs": len(issued) if sealed < decision else 0,
            "issued": sum(
                1
                for (value,) in store.execute(
                    """
                SELECT estimate FROM adaptive_predecision
                WHERE specification=? AND decision_at=? AND observed_committed_at<decision_at
            """,
                    (SPEC, decision),
                )
                if value is not None
            ),
            "training_counts": {strategy: len(training[strategy]) for strategy in ENGINE},
            "unfunded_training_counts": {strategy: len(proxies[strategy]) for strategy in ENGINE},
            "depth_simulation_training_counts": {strategy: len(depth_training[strategy]) for strategy in ENGINE},
            "paper_training_counts": {strategy: len(paper_training[strategy]) for strategy in cohorts},
            "paper_forward_comparison": paper_report,
            "paper_incremental_profitability": None,
            "unfunded_audit": dict(proxy_counts),
            "forward_outcome_comparisons": resolved,
        }
        with store:
            if issued or not features:
                store.execute("INSERT OR IGNORE INTO adaptive_forward_cycles VALUES (?,?,?,?)", (SPEC, decision, started, json.dumps(report)))
        return report


def predecision_scores(store, rows):
    """Only sealed, genuinely adaptive scores may enter the paired replay."""
    if not _table(store, "adaptive_predecision"):
        return {}
    found = {}
    for r in rows:
        decision = _parse_epoch(r["decision_time_utc"])
        score = store.execute(
            """
            SELECT observed_committed_at,estimate,model_digest FROM adaptive_predecision
            WHERE specification=? AND strategy=? AND symbol=? AND decision_at=?
              AND features_closed_at=decision_at-60 AND calculated_at>=features_closed_at
              AND calculated_at<=observed_committed_at AND observed_committed_at<decision_at
              AND estimate IS NOT NULL AND model_digest IS NOT NULL
              AND json_array_length(training_ids_json)>0
        """,
            (SPEC, r["strategy"], _symbol(r["symbol"]), decision),
        ).fetchone()
        if score:
            found[r["prediction_id"]] = score
    return found
