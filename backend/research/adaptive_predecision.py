"""Forward-only adaptive forecasts, separated broker outcome learning, and continuous economic context evaluation."""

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

from backend.research.adaptive_cycle import (
    BASE,
    BASE_SCALES,
    ENGINE,
    SYMBOLS,
    VERSION,
    _broker_records,
    _digest,
    _learner,
    _read_only,
    _symbol,
    _vector,
)
from backend.research.incremental_posterior import Posterior
from backend.research.prospective_collector import (
    DEFAULT_SPOOL_DIR,
    SETUP_TO_STRATEGY,
    STRATEGY_FIXED_FORECAST,
    _extract_feature_dict,
    _load_bars,
    _parse_epoch,
)
from backend.research.prospective_ledger import DEFAULT_PATH, FROZEN_SPEC, MODEL_VERSION, assert_research_path
from backend.services.paper_learning_contract import (
    BROKER_OUTCOME_POSTERIOR,
    BTC_PAPER_ENGINES,
    COUNTERFACTUAL_POSTERIOR,
    FORECAST_SCHEMA,
    FORECAST_SPEC,
    MTF_CONTEXT_FEATURES,
    MTF_CONTEXT_SCALES,
    PAPER_POSTERIOR,
    PAPER_SERIES,
    canonical_prediction_id,
    venue_step_size,
)

LEGACY_SPEC = "next_closed_minute_ohlcv_v1"
SPEC = FORECAST_SPEC
BROKER = "BROKER_EXECUTION"
UNFUNDED = "UNFUNDED_COUNTERFACTUAL"
SIMULATED = "EXECUTABLE_DEPTH_SIMULATION"
PAPER = PAPER_POSTERIOR
PAPER_ENGINES = ENGINE | BTC_PAPER_ENGINES
PAPER_FIXED_FORECAST = STRATEGY_FIXED_FORECAST | dict.fromkeys(BTC_PAPER_ENGINES, 0.0)
COMBINED_SCALES = BASE_SCALES + MTF_CONTEXT_SCALES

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
CREATE TABLE IF NOT EXISTS broker_outcome_learning (
    buy_id TEXT PRIMARY KEY,
    engine_id TEXT NOT NULL,
    strategy TEXT NOT NULL,
    symbol TEXT NOT NULL,
    setup TEXT NOT NULL,
    submit_at REAL NOT NULL,
    filled_at REAL NOT NULL,
    ready_at REAL NOT NULL,
    signal_bar_open INTEGER NOT NULL,
    feature_provenance TEXT NOT NULL,
    base_features_json TEXT NOT NULL,
    mtf_features_json TEXT,
    mtf_state TEXT,
    relative_state TEXT,
    continuation_state TEXT,
    net_usd REAL NOT NULL,
    cost_basis REAL NOT NULL,
    net_return REAL NOT NULL,
    close_orders_json TEXT NOT NULL,
    residual_ref TEXT,
    recorded_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS economic_context_evaluations (
    cohort TEXT NOT NULL,
    engine_id TEXT NOT NULL,
    observed_at REAL NOT NULL,
    sample_count INTEGER NOT NULL,
    base_mae_bps REAL,
    mtf_mae_bps REAL,
    structural_mae_bps REAL,
    mtf_vs_base_lift_bps REAL,
    mtf_vs_structural_lift_bps REAL,
    shared_capital_net_delta_usd REAL,
    context_improves_decisions INTEGER NOT NULL,
    authority_status TEXT NOT NULL,
    details_json TEXT NOT NULL,
    PRIMARY KEY (cohort, engine_id)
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


def _mtf_learner(strategy: str) -> Posterior:
    prior = PAPER_FIXED_FORECAST.get(strategy, 0.0)
    return Posterior(prior, COMBINED_SCALES, float(FROZEN_SPEC["ridge_lambda"]) * 2.5, float(FROZEN_SPEC["training_cost_bps"]) / 1e4)


def _ema_1d(arr: list[float], period: int) -> float:
    if not arr:
        return 0.0
    k = 2.0 / (period + 1.0)
    val = float(arr[0])
    for v in arr[1:]:
        val = float(v) * k + val * (1.0 - k)
    return val


def _load_closed_interval_series(
    db: sqlite3.Connection,
    symbol: str,
    interval: str,
    bar_sec: int,
    *,
    as_of_epoch: float,
    limit: int,
) -> list[tuple[float, float, float, float, float, float]]:
    """Load strictly closed OHLCV bars (`open_ts + bar_sec <= as_of_epoch`) for `symbol` and `interval`."""
    variants = (f"{symbol}-USDT", f"{symbol}/USDT", f"{symbol}USDT")
    probe = db.execute(
        "SELECT ts FROM feature_ohlcv WHERE symbol IN (?,?,?) AND interval=? ORDER BY ts DESC LIMIT 1",
        (*variants, interval),
    ).fetchone()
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
        """
        SELECT ts, open, high, low, close, volume
        FROM feature_ohlcv
        WHERE symbol IN (?,?,?) AND interval=? AND ts<=?
        ORDER BY ts DESC LIMIT ?
        """,
        (*variants, interval, bound, int(limit) + 4),
    ).fetchall()
    by_ts: dict[int, tuple[float, float, float, float, float, float]] = {}
    for raw_ts, op, hi, lo, cl, vol in rows:
        t_open = _parse_epoch(raw_ts)
        if t_open <= 0.0 or (t_open + bar_sec) > float(as_of_epoch):
            continue
        try:
            of, hf, lf, cf, vf = float(op), float(hi), float(lo), float(cl), float(vol or 0.0)
        except (TypeError, ValueError):
            continue
        if math.isfinite(cf) and cf > 0.0 and math.isfinite(vf) and vf >= 0.0:
            by_ts[round(t_open)] = (t_open, of, hf, lf, cf, vf)
    return [by_ts[k] for k in sorted(by_ts)][-limit:]


def _causal_mtf_snapshot(db: sqlite3.Connection, as_of_epoch: float) -> dict[str, dict[str, object]]:
    """Compute strictly causal integrated multi-timeframe intelligence at `as_of_epoch`."""
    if not _table(db, "feature_ohlcv"):
        return {}
    has_htf = db.execute("SELECT 1 FROM feature_ohlcv WHERE interval IN ('15m','1h','4h') LIMIT 1").fetchone()
    if has_htf is None:
        return {}

    series: dict[str, dict[str, list[tuple[float, float, float, float, float, float]]]] = {}
    for sym in sorted(SYMBOLS):
        s15 = _load_closed_interval_series(db, sym, "15m", 900, as_of_epoch=as_of_epoch, limit=28)
        s1h = _load_closed_interval_series(db, sym, "1h", 3600, as_of_epoch=as_of_epoch, limit=80)
        s4h = _load_closed_interval_series(db, sym, "4h", 14400, as_of_epoch=as_of_epoch, limit=30)
        s1d = _load_closed_interval_series(db, sym, "1d", 86400, as_of_epoch=as_of_epoch, limit=25)
        if len(s1h) < 6:
            return {}
        series[sym] = {"15m": s15, "1h": s1h, "4h": s4h, "1d": s1d}

    # Universe-wide 4h breadth, 24h return, and 72h drawdown
    above_4h = 0.0
    rets_24h: list[float] = []
    dds_72h: list[float] = []
    for sym in sorted(SYMBOLS):
        c1 = [r[4] for r in series[sym]["1h"]]
        h1 = [r[2] for r in series[sym]["1h"]]
        c4 = [r[4] for r in series[sym]["4h"]]
        e4_21 = _ema_1d(c4, min(21, len(c4))) if len(c4) >= 5 else _ema_1d(c1[::4] or c1, min(21, len(c1[::4] or c1)))
        if e4_21 > 0 and c1[-1] >= e4_21:
            above_4h += 1.0
        r24 = (c1[-1] / c1[-25] - 1.0) if len(c1) >= 25 and c1[-25] > 0 else (c1[-1] / c1[0] - 1.0)
        rets_24h.append(r24)
        hi72 = max(h1[-min(len(h1), 72) :])
        dds_72h.append((c1[-1] / hi72 - 1.0) if hi72 > 0 else 0.0)

    breadth_4h = above_4h / float(len(SYMBOLS))
    univ_ret_24h = float(np.mean(rets_24h))
    univ_dd_72h = float(np.mean(dds_72h))
    broad_sell = 0.35 * max(0.0, min(1.0, -univ_ret_24h / 0.08)) + 0.35 * max(0.0, min(1.0, -univ_dd_72h / 0.12)) + 0.30 * (1.0 - breadth_4h)

    btc_c1 = [r[4] for r in series["BTC"]["1h"]]
    btc_1h = (btc_c1[-1] / btc_c1[-2] - 1.0) if len(btc_c1) >= 2 and btc_c1[-2] > 0 else 0.0
    btc_4h = (btc_c1[-1] / btc_c1[-5] - 1.0) if len(btc_c1) >= 5 and btc_c1[-5] > 0 else 0.0
    btc_24h = (btc_c1[-1] / btc_c1[-25] - 1.0) if len(btc_c1) >= 25 and btc_c1[-25] > 0 else (btc_c1[-1] / btc_c1[0] - 1.0)

    out: dict[str, dict[str, object]] = {}
    for sym in sorted(SYMBOLS):
        s15 = series[sym]["15m"]
        s1h = series[sym]["1h"]
        s4h = series[sym]["4h"]
        s1d = series[sym]["1d"]
        c1 = [r[4] for r in s1h]
        h1 = [r[2] for r in s1h]
        l1 = [r[3] for r in s1h]
        v1 = [r[5] for r in s1h]
        last_c = c1[-1]
        ret_1h = (c1[-1] / c1[-2] - 1.0) if len(c1) >= 2 and c1[-2] > 0 else 0.0
        ret_4h = (c1[-1] / c1[-5] - 1.0) if len(c1) >= 5 and c1[-5] > 0 else 0.0
        ret_24h = (c1[-1] / c1[-25] - 1.0) if len(c1) >= 25 and c1[-25] > 0 else (c1[-1] / c1[0] - 1.0)
        rs_1h = 0.0 if sym == "BTC" else (ret_1h - btc_1h)
        rs_4h = 0.0 if sym == "BTC" else (ret_4h - btc_4h)
        rs_24h = 0.0 if sym == "BTC" else (ret_24h - btc_24h)

        e1_9 = _ema_1d(c1, 9)
        e1_21 = _ema_1d(c1, 21)
        c4 = [r[4] for r in s4h] if len(s4h) >= 6 else (c1[::4] or c1)
        e4_9 = _ema_1d(c4, min(9, len(c4)))
        e4_21 = _ema_1d(c4, min(21, len(c4)))
        d1_term = 0.0
        if len(s1d) >= 5:
            cd = [r[4] for r in s1d]
            ed21 = _ema_1d(cd, min(21, len(cd)))
            if ed21 > 0:
                d1_term = math.tanh((cd[-1] / ed21 - 1.0) * 12.0)
        htf_struct = 0.40 * math.tanh(((last_c / e1_21 - 1.0) if e1_21 > 0 else 0.0) * 35.0) + 0.40 * math.tanh(((e4_9 / e4_21 - 1.0) if e4_21 > 0 else 0.0) * 28.0) + 0.20 * d1_term

        if len(s15) >= 17:
            c15 = [r[4] for r in s15[-17:]]
            h15 = [r[2] for r in s15[-17:]]
            l15 = [r[3] for r in s15[-17:]]
            v15 = [r[5] for r in s15[-17:]]
            ret_15m = (c15[-1] / c15[-2] - 1.0) if c15[-2] > 0 else 0.0
            path4 = float(np.sum(np.abs(np.diff(c15))))
            eff_4h = (c15[-1] - c15[0]) / path4 if path4 > 1e-12 else 0.0
            wick_abs = (c15[-1] - l15[-1]) / max(h15[-1] - l15[-1], last_c * 1e-4) - 0.5
            r_rec = float(np.mean(np.array(h15[-4:]) - np.array(l15[-4:])))
            r_bas = float(np.mean(np.array(h15) - np.array(l15)))
            vol_comp = math.tanh((r_rec / max(r_bas, 1e-9)) - 1.0)
            v_mean = float(np.mean(v15[:-1])) if len(v15) > 1 else 0.0
            vol_surge = min(5.0, v15[-1] / v_mean) if v_mean > 0 else 1.0
        else:
            ret_15m = ret_1h * 0.35
            win = min(len(c1), 5)
            path4 = float(np.sum(np.abs(np.diff(c1[-win:])))) if win >= 2 else 0.0
            eff_4h = (c1[-1] - c1[-win]) / path4 if path4 > 1e-12 else 0.0
            wick_abs = (c1[-1] - l1[-1]) / max(h1[-1] - l1[-1], last_c * 1e-4) - 0.5
            r_rec = h1[-1] - l1[-1]
            r_bas = float(np.mean(np.array(h1[-min(12, len(h1)) :]) - np.array(l1[-min(12, len(l1)) :])))
            vol_comp = math.tanh((r_rec / max(r_bas, 1e-9)) - 1.0)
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

        if sym == "BTC":
            rel_state = "inline"
        else:
            rs_comp = 0.35 * rs_1h + 0.45 * rs_4h + 0.20 * rs_24h
            rel_state = "relative_strength" if rs_comp >= 0.004 else ("relative_weakness" if rs_comp <= -0.004 else "inline")

        if abs(ret_4h) >= 0.035 and vol_comp > 0.35 and abs(eff_4h) < 0.35:
            cont_state = "trend_exhaustion"
        elif abs(eff_4h) >= 0.30 and abs(htf_struct) >= 0.22 and (eff_4h * htf_struct) > 0:
            cont_state = "trend_continuation"
        else:
            cont_state = "neutral"

        vec = (
            float(rs_1h),
            float(rs_4h),
            float(rs_24h),
            float(htf_struct),
            float(eff_4h),
            float(broad_sell - 0.5),
            float(wick_abs),
            float(vol_comp),
        )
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


def _recover_spool_exact_bar(directory, targets, before):
    """Recover verified spool snapshots emitted at `bar_close <= submit` for broker outcome learning."""
    data: dict[tuple[str, str, int], tuple[float, ...]] = {}
    if directory is None or not targets:
        return data
    directory = Path(directory)
    dates = {datetime.fromtimestamp(bar_open + 60, tz=timezone.utc).strftime("%Y%m%d") for _, _, bar_open in targets if bar_open > 0}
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
                    closed = round(_parse_epoch(event.get("decision_time_utc")))
                    bar_open = closed - 60
                    key = (strategy, _symbol(event.get("symbol")), bar_open)
                    if key not in targets:
                        continue
                    snapshot = event["input_snapshot"]
                    emitted = _parse_epoch(event["event_emitted_at_utc"])
                    durable = _parse_epoch(event["spool_persisted_at_utc"])
                    if not 0 < closed <= emitted <= durable < before:
                        continue
                    if not isinstance(snapshot, dict) or snapshot.get("frozen_model_version") != MODEL_VERSION:
                        continue
                    packed = json.dumps(snapshot, sort_keys=True, separators=(",", ":")).encode()
                    if hashlib.sha256(packed).hexdigest()[:32] != event.get("input_snapshot_sha256"):
                        continue
                    vec = tuple(float(snapshot["frozen_features"][k]) for k in BASE)
                    if np.isfinite(vec).all():
                        data[key] = vec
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
    """Train pre-decision forecast posterior only on exact t-60 forward contract vintages."""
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
            if x is not None and target <= (outcome["submit"] or outcome["filled"]):
                data[r["strategy"]].append((r["prediction_id"], x, outcome["net_usd"] / outcome["cost_basis"]))
    for values in data.values():
        values.sort(key=lambda t: t[0])
    return data


def _sync_broker_outcome_learning(store: sqlite3.Connection, trading_path: str | Path, spool_dir: Path | None, before: float) -> tuple[dict[str, list], dict]:
    """Separate outcome-based learning from completed broker executions from pre-decision forecast evaluation.

    Incorporates every legitimate completed broker round-trip whose provenance is proven by
    venue fills (`live_exchange_fills`), `strategy_order_intents`, `paper_trades`, and
    `trade_learning_outcomes`, using strictly causal pre-submission features (`open_ts + 60 <= submit_ts`)
    without fabricating missing features, historical predictions, or decision links.
    """
    tpath = Path(trading_path)
    if not tpath.is_file():
        return defaultdict(list), {"total_incorporated": 0, "by_strategy": {}, "dec3_4_incorporated": 0}

    existing_ids = {r[0] for r in store.execute("SELECT buy_id FROM broker_outcome_learning WHERE ready_at<?", (before,))}
    with closing(_read_only(tpath)) as db:
        buys, outcomes = _broker_records(db)
        eligible = []
        for buy in buys:
            bid = buy["buy_id"]
            out = outcomes.get(bid)
            if out is None or not (0 < out.ready < before) or out.cost_basis <= 0 or bid in existing_ids:
                continue
            sub_ts = out.submit if out.submit > 0 else out.filled
            if sub_ts <= 0:
                continue
            eb = _parse_epoch(buy.get("entry_bar_timestamp"))
            bar_open = round(eb) if (eb > 0 and eb + 60.0 <= sub_ts) else int(math.floor((sub_ts - 60.0) / 60.0) * 60)
            strategy = SETUP_TO_STRATEGY.get(buy["setup"])
            sym = _symbol(buy["symbol"])
            if strategy and sym in SYMBOLS and bar_open > 0:
                eligible.append((buy, out, strategy, sym, bar_open, sub_ts))

        if eligible and _table(db, "feature_ohlcv"):
            spool_targets = {(st, sym, bopen) for _, _, st, sym, bopen, _ in eligible}
            spool_exact = _recover_spool_exact_bar(spool_dir, spool_targets, before)
            min_open = min(x[4] for x in eligible)
            max_open = max(x[4] for x in eligible)
            bars_1m = _load_bars(db, since_epoch=min_open - 4200, until_epoch=max_open)
            new_rows = []
            for buy, out, st, sym, bopen, sub_ts in eligible:
                if (st, sym, bopen) in spool_exact and bopen + 60.0 <= sub_ts:
                    base_vec = spool_exact[(st, sym, bopen)]
                    prov = "VERIFIED_DECISION_SPOOL_SNAPSHOT"
                else:
                    fd = _extract_feature_dict(bars_1m, sym, bopen)
                    if fd is None or bopen + 60.0 > sub_ts:
                        continue
                    base_vec = tuple(float(fd[k]) for k in BASE)
                    if not np.isfinite(base_vec).all():
                        continue
                    prov = "CAUSAL_CLOSED_OHLCV_PRE_SUBMISSION"
                mtf_pack = _causal_mtf_snapshot(db, bopen + 60.0)
                sym_mtf = mtf_pack.get(sym) if mtf_pack else None
                mtf_vec = sym_mtf["vector"] if sym_mtf else None
                new_rows.append(
                    (
                        buy["buy_id"],
                        buy["engine_id"],
                        st,
                        sym,
                        buy["setup"],
                        float(sub_ts),
                        float(out.filled),
                        float(out.ready),
                        int(bopen),
                        prov,
                        json.dumps(base_vec),
                        json.dumps(mtf_vec) if mtf_vec is not None else None,
                        sym_mtf["mtf_state"] if sym_mtf else None,
                        sym_mtf["relative_state"] if sym_mtf else None,
                        sym_mtf["continuation_state"] if sym_mtf else None,
                        float(out.net_usd),
                        float(out.cost_basis),
                        float(out.net),
                        json.dumps(list(out.close_orders)),
                        out.residual_conversion_ref,
                        float(before),
                    )
                )
            if new_rows:
                store.executemany(
                    "INSERT OR IGNORE INTO broker_outcome_learning VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    new_rows,
                )

    persisted = list(
        store.execute(
            """
            SELECT buy_id, engine_id, strategy, symbol, submit_at, ready_at, feature_provenance,
                   base_features_json, mtf_features_json, mtf_state, net_usd, cost_basis, net_return, residual_ref
            FROM broker_outcome_learning
            WHERE ready_at < ?
            ORDER BY ready_at ASC, buy_id ASC
            """,
            (before,),
        )
    )
    by_strat: dict[str, list] = defaultdict(list)
    by_strat_summary: dict[str, dict] = {}
    dec3_4_count = 0
    dec3_start = datetime(2026, 12, 3, 0, 0, tzinfo=timezone.utc).timestamp()
    dec5_start = datetime(2026, 12, 5, 0, 0, tzinfo=timezone.utc).timestamp()
    for r in persisted:
        bid, _eng, st, _sym, sub_at, rdy_at, _prov, bjson, mjson, mstate, nusd, _cbasis, nret, _res_ref = r
        bx = json.loads(bjson)
        mx = json.loads(mjson) if mjson else None
        by_strat[st].append((bid, bx, mx, float(nret), float(nusd), float(sub_at), float(rdy_at), mstate))
        if dec3_start <= float(rdy_at) < dec5_start or dec3_start <= float(sub_at) < dec5_start:
            dec3_4_count += 1

    for st in ENGINE:
        items = by_strat.get(st, [])
        by_strat_summary[st] = {
            "completed_outcomes": len(items),
            "with_mtf_context": sum(1 for it in items if it[2] is not None),
            "net_usd": round(sum(it[4] for it in items), 6),
            "mean_net_bps": round(float(np.mean([it[3] for it in items]) * 1e4), 2) if items else None,
        }
    summary = {
        "separation_contract": "BROKER_OUTCOMES_SEPARATED_FROM_SEALED_PREDECISION_EVALUATION",
        "total_incorporated": len(persisted),
        "dec3_4_incorporated": dec3_4_count,
        "total_net_usd": round(sum(float(r[10]) for r in persisted), 6),
        "by_strategy": by_strat_summary,
    }
    return by_strat, summary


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
            data[strategy].append((r["prediction_id"], x, r["realized_net"], _symbol(r["symbol"]), _parse_epoch(r["decision_time_utc"])))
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


def _fixed_horizon_seconds(strategy: str) -> int:
    """Original verified contract. DAY is 60 minutes. SCALP is 30 minutes."""
    return 1800 if str(strategy).startswith("SCALP") else 3600


def _horizon_mark_net(market_db, symbol: str, entry_time: float, entry_price: float, quantity: float, entry_fee: float, horizon_sec: int, before: float) -> tuple[float, float] | None:
    """Net return of holding the entry fill to the fixed horizon, from a closed 1m bar.

    The early exit price is not used. The bar must already be closed before ``before``.
    """
    from backend.config.trading_economics import TAKER_FEE

    moment = float(entry_time) + int(horizon_sec)
    if not (market_db and entry_price > 0 and quantity > 0 and moment < float(before)):
        return None
    path = Path(market_db)
    if not path.is_file():
        return None
    with closing(_read_only(path)) as db:
        if not _table(db, "feature_ohlcv"):
            return None
        bars = _load_closed_interval_series(db, symbol, "1m", 60, as_of_epoch=min(float(before), moment + 60.0), limit=3)
    close = None
    label_time = None
    for opened, _op, _hi, _lo, px, _vol in bars:
        if opened <= moment < opened + 60.0 and px > 0:
            close = float(px)
            label_time = float(opened + 60.0)
    if close is None or label_time is None:
        return None
    basis = quantity * entry_price + max(0.0, float(entry_fee))
    proceeds = quantity * close
    net = proceeds - proceeds * float(TAKER_FEE) - basis
    if basis <= 0 or not math.isfinite(net):
        return None
    return net, label_time


def _paper_evidence(store, paper, before, *, mtf_lookup=None, market_path=None):
    """Reconcile the forward executor by immutable opportunity, including completed sub-step dust lots."""
    training = defaultdict(list)
    mtf_training = defaultdict(list)
    review = defaultdict(lambda: defaultdict(int))
    records = defaultdict(list)
    if not paper.is_file():
        return training, mtf_training, {}
    with closing(_read_only(paper)) as source:
        source.execute("BEGIN")
        pos_cols = {r[1] for r in source.execute("PRAGMA table_info(paper_positions)")} if _table(source, "paper_positions") else set()
        has_dust_cols = {"quantity", "dust", "exit_reason"} <= pos_cols
        pos_select = (
            "p.opportunity IS NOT NULL AS inventory_remains, COALESCE(p.dust, 0) AS is_dust, p.quantity AS rem_qty, p.exit_reason AS rem_exit"
            if has_dust_cols
            else "p.opportunity IS NOT NULL AS inventory_remains, 0 AS is_dust, NULL AS rem_qty, NULL AS rem_exit"
        )
        fills = defaultdict(list)
        for leg in source.execute("""
            SELECT side,quantity,price,fee,submitted,filled,pnl,engine_id,symbol,setup,mode,opportunity
            FROM paper_trades ORDER BY filled,id
        """):
            fills[leg["opportunity"]].append(tuple(leg)[:-1])
        for row in source.execute(
            f"""
            SELECT d.opportunity, d.engine_id, d.symbol, d.setup, d.decision_at, d.observed_at,
                   {pos_select}
            FROM paper_decisions d LEFT JOIN paper_positions p USING(opportunity)
            WHERE d.result='PAPER_FILLED' AND d.observed_at<?
            ORDER BY d.observed_at, d.opportunity
        """,
            (before,),
        ):
            opportunity, engine, raw_symbol, setup, decision, observed, inventory, is_dust, rem_qty, rem_exit = row
            strategy = PAPER_SERIES.get(setup)
            symbol = _symbol(raw_symbol)
            if strategy is None or PAPER_ENGINES[strategy] != engine or symbol not in SYMBOLS or (strategy in BTC_PAPER_ENGINES) != (symbol == "BTC"):
                continue
            counts = review[strategy]
            horizon_mark = False
            if _table(source, "paper_position_state"):
                lifecycle_row = source.execute("SELECT lifecycle FROM paper_position_state WHERE opportunity=?", (opportunity,)).fetchone()
                lifecycle = str(lifecycle_row[0] or "") if lifecycle_row else ""
                if "managed" in lifecycle:
                    if lifecycle == "day_structure_managed_v1":
                        counts["managed_lifecycle_excluded"] += 1
                        continue
                    reasons = {str(item[0] or "") for item in source.execute("SELECT exit_reason FROM paper_trades WHERE opportunity=? AND side='SELL'", (opportunity,))}
                    if not reasons & {"DAY_V2_VERIFIED_HORIZON_EXIT", "SCALP_V2_VERIFIED_HORIZON_EXIT"}:
                        horizon_mark = True
            counts["entries"] += 1
            sealed = _sealed(store, {"strategy": strategy, "symbol": symbol, "decision_time_utc": decision})
            if not sealed or not 0 < sealed[1] < decision <= observed < before:
                counts["no_causal_forecast"] += 1
                continue
            legs = fills[opportunity]
            if inventory and not (is_dust and rem_exit and len(legs) >= 2):
                counts["awaiting_full_close"] += 1
                continue
            if len(legs) < 2:
                counts["awaiting_full_close"] += 1
                continue
            sold_qty = sum(leg[1] for leg in legs[1:])
            step_sz = venue_step_size(symbol)
            dust_ok = False
            if inventory:
                rq = float(rem_qty or 0.0)
                dust_ok = bool(sold_qty > 0 and rq >= 0.0 and rq <= max(step_sz * 1.01, legs[0][1] * 1e-4) and math.isclose(sold_qty + rq, legs[0][1], rel_tol=1e-8, abs_tol=1e-9))
                if not dust_ok:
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
                or (not dust_ok and not math.isclose(legs[0][1], sold_qty, rel_tol=1e-8, abs_tol=1e-12))
            ):
                counts["unreconciled_fills"] += 1
                continue
            full_buy_basis = legs[0][1] * legs[0][2] + legs[0][3]
            basis = full_buy_basis * (sold_qty / legs[0][1]) if dust_ok else full_buy_basis
            net = sum(qty * price - fee for _, qty, price, fee, *_ in legs[1:]) - basis
            tol = 1e-6 if dust_ok else 1e-7
            if basis <= 0 or any(not isinstance(leg[6], (int, float)) or not math.isfinite(leg[6]) for leg in legs[1:]) or not math.isclose(net, sum(leg[6] for leg in legs[1:]), abs_tol=tol):
                counts["unreconciled_fills"] += 1
                continue
            label_time = legs[-1][5]
            if horizon_mark:
                rebuilt = _horizon_mark_net(
                    market_path,
                    symbol,
                    float(legs[0][5]),
                    float(legs[0][2]),
                    float(legs[0][1]),
                    float(legs[0][3]),
                    _fixed_horizon_seconds(strategy),
                    before,
                )
                if rebuilt is None:
                    counts["fixed_horizon_pending"] += 1
                    continue
                net, label_time = rebuilt
                counts["fixed_horizon_reconstructed"] += 1
            vector = json.loads(sealed[0])
            if len(vector) != len(BASE) or not np.isfinite(vector).all():
                counts["no_causal_forecast"] += 1
                continue
            training[strategy].append((opportunity, vector, net / basis))
            sealed_models = json.loads(sealed[3])
            mtf_ctx = sealed_models.get("mtf_context")
            mtf_vec = mtf_ctx.get("vector") if isinstance(mtf_ctx, dict) else None
            mtf_state = mtf_ctx.get("mtf_state") if isinstance(mtf_ctx, dict) else None
            if mtf_vec is None and mtf_lookup is not None:
                fallback_mtf = mtf_lookup(float(decision)).get(symbol)
                if fallback_mtf is not None:
                    mtf_vec = fallback_mtf["vector"]
                    mtf_state = fallback_mtf["mtf_state"]
            mtf_training[strategy].append((opportunity, vector, mtf_vec, net / basis, net, label_time, mtf_state))
            counts["learned_examples"] += 1
            if dust_ok:
                counts["dust_reconciled_examples"] += 1
            model = sealed_models.get(PAPER)
            if model is not None and opportunity not in model["training_ids"]:
                record = {
                    "strategy": strategy,
                    "engine": engine,
                    "symbol": symbol,
                    "prediction_id": canonical_prediction_id(strategy, symbol, int(decision)),
                    "decision_at": decision,
                    "sealed_at": sealed[1],
                    "closed_at": label_time,
                    "net_usd": net,
                    "observed_net": net / basis,
                    "cost_basis": basis,
                    "adaptive_net": model["estimate"],
                    "mtf_net": model.get("mtf_estimate"),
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
    return training, mtf_training, {strategy: dict(counts) for strategy, counts in review.items()}


def _resolution_report(store, ledger, before, simulated, *, spec_filter=(SPEC,)):
    """Resolve immutable predictions by exact strategy/symbol/minute and broker attribution."""
    if not Path(ledger).is_file():
        return {}
    attrs = _attributions(store, before)
    report = defaultdict(lambda: defaultdict(list))
    spec_tag = spec_filter[0]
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
            forecast = _sealed(store, r, spec_filter)
            if not forecast or forecast[2] is None or forecast[4] is None:
                continue
            decision = _parse_epoch(r["decision_time_utc"])
            status, outcome = attrs.get(pid, (None, None))
            models = json.loads(forecast[3])
            labels = []
            if status == "BROKER_RECONCILED" and decision <= (outcome["submit"] or outcome["filled"]) and 0 < outcome["ready"] < before and outcome["cost_basis"] > 0:
                labels.append((BROKER, outcome["net_usd"] / outcome["cost_basis"], forecast[2], models.get("broker_training_ids", [])))
            elif (
                status is None
                and r["outcome_status"] == "RESOLVED"
                and r["effective_resolved_provenance"] == UNFUNDED
                and decision < _parse_epoch(r["outcome_resolved_at_utc"]) < before
                and r["realized_net"] is not None
            ):
                unfunded_m = models.get("unfunded") or {"estimate": forecast[2], "training_ids": []}
                labels.append((UNFUNDED, r["realized_net"], unfunded_m["estimate"], unfunded_m.get("training_ids", [])))
            if pid in simulated and SIMULATED in models:
                depth = models[SIMULATED]
                labels.append((SIMULATED, simulated[pid], depth["estimate"], depth.get("training_ids", [])))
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
                store.execute("INSERT OR IGNORE INTO adaptive_forward_resolutions VALUES (?,?,?,?,?,?)", (spec_tag, pid, provenance, _digest(record), before, json.dumps(record)))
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


def _sequential_context_eval(examples: list[tuple[str, list[float], list[float] | None, float, str]]) -> dict:
    """Strictly chronological prequential evaluation: predict before updating on each closed trade."""
    base_models = {st: _learner(st if st in STRATEGY_FIXED_FORECAST else "DAY") for st in PAPER_ENGINES}
    mtf_models = {st: _mtf_learner(st) for st in PAPER_ENGINES}
    errs_struct: list[float] = []
    errs_base: list[float] = []
    errs_mtf: list[float] = []
    lift_mtf_vs_base: list[float] = []
    lift_mtf_vs_struct: list[float] = []

    for st, bx, mx, y, _ in examples:
        fixed = PAPER_FIXED_FORECAST.get(st, 0.0)
        b_lr = base_models[st]
        m_lr = mtf_models[st]
        if b_lr.count > 0 and mx is not None and m_lr.count > 0:
            b_est, _ = b_lr.predict(bx)
            m_est, _ = m_lr.predict(tuple(bx) + tuple(mx))
            errs_struct.append(abs(fixed - y))
            errs_base.append(abs(b_est - y))
            errs_mtf.append(abs(m_est - y))
            # Economic alignment score: signed forecast alignment with realized net return after fees
            lift_mtf_vs_base.append((1.0 if m_est > b_est else (-1.0 if m_est < b_est else 0.0)) * y)
            lift_mtf_vs_struct.append((1.0 if m_est > fixed else (-1.0 if m_est < fixed else 0.0)) * y)
        b_lr.update(bx, y)
        if mx is not None:
            m_lr.update(tuple(bx) + tuple(mx), y)

    n = len(errs_mtf)
    if n == 0:
        return {
            "evaluated": 0,
            "base_mae_bps": None,
            "mtf_mae_bps": None,
            "structural_mae_bps": None,
            "mtf_vs_base_lift_bps": None,
            "mtf_vs_structural_lift_bps": None,
            "improves_over_base": False,
        }
    b_mae = float(np.mean(errs_base) * 1e4)
    m_mae = float(np.mean(errs_mtf) * 1e4)
    s_mae = float(np.mean(errs_struct) * 1e4)
    l_base = float(np.mean(lift_mtf_vs_base) * 1e4)
    l_struct = float(np.mean(lift_mtf_vs_struct) * 1e4)
    return {
        "evaluated": n,
        "base_mae_bps": round(b_mae, 2),
        "mtf_mae_bps": round(m_mae, 2),
        "structural_mae_bps": round(s_mae, 2),
        "mtf_vs_base_lift_bps": round(l_base, 2),
        "mtf_vs_structural_lift_bps": round(l_struct, 2),
        "improves_over_base": bool(m_mae < b_mae or l_base > 0.0),
    }


def _read_shared_capital_comparison(paper: Path) -> dict | None:
    """Read paired forward paper comparison strictly via read-only SQLite (zero runtime imports)."""
    structural_db = paper.with_name("verified_paper_structural.db")
    if not structural_db.is_file():
        return None
    try:
        with closing(_read_only(structural_db)) as sdb:
            if not (_table(sdb, "policy_seed") and _table(sdb, "policy_pairs") and _table(sdb, "policy_episodes")):
                return None
            seed = sdb.execute("SELECT seed_json FROM policy_seed WHERE id=1").fetchone()
            if seed is None:
                return None
            initial = json.loads(seed[0])
            last = sdb.execute("SELECT adaptive_json, structural_json FROM policy_pairs ORDER BY bar DESC LIMIT 1").fetchone()
            bars = int(sdb.execute("SELECT count(*) FROM policy_pairs").fetchone()[0])
            if last is not None:
                a_mark = json.loads(last[0])
                b_mark = json.loads(last[1])
            else:
                a_mark = b_mark = initial | {"net_change_usd": 0.0, "engines": {e: {"net_change_usd": 0.0} for e in ("DAY_V2", "SCALP_V2")}}
            by_engine = {}
            for eng in ("DAY_V2", "SCALP_V2"):
                cnt, closed_cnt, delta_sum = sdb.execute(
                    """
                    SELECT count(*),
                           count(*) FILTER(WHERE disposition='closed_changed_batches'),
                           sum(net_delta)
                    FROM policy_episodes WHERE engine_id=?
                    """,
                    (eng,),
                ).fetchone()
                a_eng = float((a_mark.get("engines", {}).get(eng) or {}).get("net_change_usd", 0.0))
                b_eng = float((b_mark.get("engines", {}).get(eng) or {}).get("net_change_usd", 0.0))
                by_engine[eng] = {
                    "reordered_batches": int(cnt or 0),
                    "closed_changed_batches": int(closed_cnt or 0),
                    "closed_batch_net_delta_usd": float(delta_sum) if delta_sum is not None else None,
                    "marked_net_delta_usd": a_eng - b_eng,
                }
            return {
                "status": "FORWARD_PAPER_COMPARISON",
                "paired_bars": bars,
                "marked_net_delta_usd": float(a_mark.get("net_change_usd", 0.0)) - float(b_mark.get("net_change_usd", 0.0)),
                "by_engine": by_engine,
            }
    except Exception:
        return None


def _evaluate_and_persist_economics(
    store: sqlite3.Connection,
    *,
    observed_at: float,
    broker_by_strat: dict[str, list],
    paper_mtf_by_strat: dict[str, list],
    counterfactual_by_strat: dict[str, list],
    shared_cap_comparison: dict | None,
) -> tuple[dict, dict[str, str]]:
    """Continuously evaluate whether MTF market context improves DAY and SCALP decisions across isolated cohorts."""
    out: dict[str, dict] = {"broker": {}, "paper": {}, "counterfactual": {}}
    paper_authority_by_engine: dict[str, str] = {}

    for engine_id in ("DAY_V2", "SCALP_V2"):
        eng_strats = [st for st, eng in PAPER_ENGINES.items() if eng == engine_id]

        # 1. Broker cohort (completed venue executions, strictly separated)
        b_items = []
        state_pnl: dict[str, list[float]] = defaultdict(list)
        for st in eng_strats:
            for bid, bx, mx, nret, _nusd, _sub, rdy, mstate in broker_by_strat.get(st, []):
                b_items.append((rdy, st, bx, mx, nret, bid))
                if mstate:
                    state_pnl[mstate].append(nret)
        b_items.sort(key=lambda z: (z[0], z[5]))
        b_eval = _sequential_context_eval([(st, bx, mx, nret, bid) for _, st, bx, mx, nret, bid in b_items])
        b_eval["by_mtf_state_bps"] = {k: {"n": len(v), "mean_net_bps": round(float(np.mean(v) * 1e4), 2)} for k, v in sorted(state_pnl.items())}
        out["broker"][engine_id] = b_eval

        # 2. Paper cohort (forward paper executions + shared-capital structural comparison)
        p_items = []
        p_state_pnl: dict[str, list[float]] = defaultdict(list)
        for st in eng_strats:
            for item in paper_mtf_by_strat.get(st, []):
                opp, bx, mx, nret, _nusd, closed_at = item[:6]
                mstate = item[6] if len(item) > 6 else None
                p_items.append((closed_at, st, bx, mx, nret, opp))
                if mstate:
                    p_state_pnl[mstate].append(nret)
        p_items.sort(key=lambda z: (z[0], z[5]))
        p_eval = _sequential_context_eval([(st, bx, mx, nret, opp) for _, st, bx, mx, nret, opp in p_items])
        p_eval["by_mtf_state_bps"] = {k: {"n": len(v), "mean_net_bps": round(float(np.mean(v) * 1e4), 2)} for k, v in sorted(p_state_pnl.items())}
        sc_delta = None
        sc_closed_delta = None
        sc_closed_batches = 0
        if shared_cap_comparison and "by_engine" in shared_cap_comparison:
            eng_cmp = shared_cap_comparison["by_engine"].get(engine_id, {})
            sc_delta = eng_cmp.get("marked_net_delta_usd")
            sc_closed_delta = eng_cmp.get("closed_batch_net_delta_usd")
            sc_closed_batches = int(eng_cmp.get("closed_changed_batches") or 0)
        p_eval["shared_capital_marked_delta_usd"] = round(float(sc_delta), 6) if sc_delta is not None else None
        p_eval["shared_capital_closed_batch_delta_usd"] = round(float(sc_closed_delta), 6) if sc_closed_delta is not None else None
        p_eval["shared_capital_closed_batches"] = sc_closed_batches

        # Structural comparison is preserved strictly for economic performance measurement only.
        # Paper adaptive intelligence has full active decision authority (no SHADOW_ONLY or waiting gate).
        auth_status = "ACTIVE_PAPER"
        paper_authority_by_engine[engine_id] = auth_status
        p_eval["authority_status"] = auth_status
        out["paper"][engine_id] = p_eval

        # 3. Counterfactual cohort (strictly non-executable)
        c_items = []
        c_state_pnl: dict[str, list[float]] = defaultdict(list)
        for st in eng_strats:
            for item in counterfactual_by_strat.get(st, []):
                pid, bx, mx, nret, ts = item[:5]
                mstate = item[5] if len(item) > 5 else None
                c_items.append((ts, st, bx, mx, nret, pid))
                if mstate:
                    c_state_pnl[mstate].append(nret)
        c_items.sort(key=lambda z: (z[0], z[5]))
        c_eval = _sequential_context_eval([(st, bx, mx, nret, pid) for _, st, bx, mx, nret, pid in c_items])
        c_eval["by_mtf_state_bps"] = {k: {"n": len(v), "mean_net_bps": round(float(np.mean(v) * 1e4), 2)} for k, v in sorted(c_state_pnl.items())}
        c_eval["authority_status"] = "DIAGNOSTIC_ONLY"
        out["counterfactual"][engine_id] = c_eval

        for cohort_name, ev, s_delta, auth in (
            ("broker", b_eval, None, "DIAGNOSTIC_ONLY"),
            ("paper", p_eval, sc_delta, auth_status),
            ("counterfactual", c_eval, None, "DIAGNOSTIC_ONLY"),
        ):
            store.execute(
                """
                INSERT INTO economic_context_evaluations VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)
                ON CONFLICT(cohort, engine_id) DO UPDATE SET
                  observed_at=excluded.observed_at,
                  sample_count=excluded.sample_count,
                  base_mae_bps=excluded.base_mae_bps,
                  mtf_mae_bps=excluded.mtf_mae_bps,
                  structural_mae_bps=excluded.structural_mae_bps,
                  mtf_vs_base_lift_bps=excluded.mtf_vs_base_lift_bps,
                  mtf_vs_structural_lift_bps=excluded.mtf_vs_structural_lift_bps,
                  shared_capital_net_delta_usd=excluded.shared_capital_net_delta_usd,
                  context_improves_decisions=excluded.context_improves_decisions,
                  authority_status=excluded.authority_status,
                  details_json=excluded.details_json
                """,
                (
                    cohort_name,
                    engine_id,
                    float(observed_at),
                    int(ev["evaluated"]),
                    ev["base_mae_bps"],
                    ev["mtf_mae_bps"],
                    ev["structural_mae_bps"],
                    ev["mtf_vs_base_lift_bps"],
                    ev["mtf_vs_structural_lift_bps"],
                    float(s_delta) if s_delta is not None else None,
                    int(bool(ev["improves_over_base"])),
                    auth,
                    json.dumps(ev, sort_keys=True),
                ),
            )
    return out, paper_authority_by_engine


def _ledger_broker_forecast_evaluation(store, ledger, before):
    """Evaluate research_predictions broker-reconciled forecasts strictly stratified by timing provenance."""
    if not Path(ledger).is_file():
        return {}
    attrs = _attributions(store, before)
    buckets: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    with closing(_read_only(ledger)) as source:
        for r in source.execute("SELECT * FROM research_predictions WHERE authority='DIAGNOSTIC_ONLY'"):
            pid, strategy = r["prediction_id"], r["strategy"]
            if strategy not in ENGINE or not 0 < _parse_epoch(r["submitted_at_utc"]) < before:
                continue
            status, outcome = attrs.get(pid, (None, None))
            if status != "BROKER_RECONCILED" or not outcome or not 0 < outcome["ready"] < before or outcome["cost_basis"] <= 0:
                continue
            obs = float(outcome["net_usd"]) / float(outcome["cost_basis"])
            p_net = r["predicted_net"]
            f_net = r["fixed_forecast"] if r["fixed_forecast"] is not None else STRATEGY_FIXED_FORECAST[strategy]
            e_net = r["adaptive_ewma_net"]
            if p_net is None or not math.isfinite(float(p_net)):
                continue
            timing_cls = str(r["forecast_timing_class"] or "UNCLASSIFIED")
            buckets[timing_cls][strategy].append(
                {
                    "obs": obs,
                    "net_usd": float(outcome["net_usd"]),
                    "pred": float(p_net),
                    "fixed": float(f_net),
                    "ewma": float(e_net) if e_net is not None and math.isfinite(float(e_net)) else None,
                }
            )
    out = {}
    for tcls, by_st in sorted(buckets.items()):
        out[tcls] = {}
        for st, items in sorted(by_st.items()):
            ewmas = [abs(x["ewma"] - x["obs"]) for x in items if x["ewma"] is not None]
            out[tcls][st] = {
                "resolved": len(items),
                "broker_net_usd": round(float(sum(x["net_usd"] for x in items)), 6),
                "frozen_model_mae_bps": round(float(np.mean([abs(x["pred"] - x["obs"]) for x in items]) * 1e4), 2),
                "ewma_mae_bps": round(float(np.mean(ewmas) * 1e4), 2) if ewmas else None,
                "structural_mae_bps": round(float(np.mean([abs(x["fixed"] - x["obs"]) for x in items]) * 1e4), 2),
            }
    return out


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
            live_mtf_by_sym = _causal_mtf_snapshot(db, float(closed))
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
        proxies_raw, proxy_counts = _counterfactuals(store, ledger, started, spool_dir)
        proxies = {st: [(pid, x, net) for pid, x, net, _, _ in items] for st, items in proxies_raw.items()}
        simulated_outcomes = _simulated(store, started)
        depth_training = _simulation_training(store, ledger, started, spool_dir, simulated_outcomes)
        shared_cap_cmp = _read_shared_capital_comparison(paper)
        issued = []
        with store:
            broker_outcomes_by_strat, broker_learning_summary = _sync_broker_outcome_learning(store, trading, spool_dir, started)
            with closing(_read_only(trading)) as mtf_db:
                _mtf_cache: dict[int, dict[str, dict[str, object]]] = {}

                def _mtf_at(ts_epoch: float) -> dict[str, dict[str, object]]:
                    grid = int(math.floor(float(ts_epoch) / 900.0) * 900)
                    if grid not in _mtf_cache:
                        _mtf_cache[grid] = _causal_mtf_snapshot(mtf_db, float(grid))
                    return _mtf_cache[grid]

                paper_training, paper_mtf_training, paper_report = _paper_evidence(store, paper, started, mtf_lookup=_mtf_at, market_path=trading)
                cf_for_econ = {
                    st: [
                        (
                            pid,
                            x,
                            (m["vector"] if (m := _mtf_at(float(dt)).get(sym)) is not None else None),
                            net,
                            dt,
                            (m["mtf_state"] if m is not None else None),
                        )
                        for pid, x, net, sym, dt in items
                    ]
                    for st, items in proxies_raw.items()
                }
            resolved = _resolution_report(store, ledger, started, simulated_outcomes, spec_filter=(SPEC,))
            legacy_resolved = _ledger_broker_forecast_evaluation(store, ledger, started)
            econ_report, paper_auth_by_eng = _evaluate_and_persist_economics(
                store,
                observed_at=started,
                broker_by_strat=broker_outcomes_by_strat,
                paper_mtf_by_strat=paper_mtf_training,
                counterfactual_by_strat=cf_for_econ,
                shared_cap_comparison=shared_cap_cmp,
            )
            cohorts = PAPER_ENGINES if paper.is_file() else ENGINE
            engine_mtf_posts = {}
            for eng_key in ("DAY_V2", "SCALP_V2"):
                prior_key = "DAY" if eng_key == "DAY_V2" else "SCALP_LAG"
                epost = _mtf_learner(prior_key)
                eng_examples = []
                for st_k, eng_v in PAPER_ENGINES.items():
                    if eng_v == eng_key:
                        for item in paper_mtf_training.get(st_k, []):
                            if item[2] is not None:
                                eng_examples.append((item[5], item[0], item[1], item[2], item[3]))
                eng_examples.sort(key=lambda z: (z[0], z[1]))
                for _, _opp, bx, mx, nret in eng_examples:
                    epost.update(tuple(bx) + tuple(mx), nret)
                engine_mtf_posts[eng_key] = epost

            for strategy in cohorts:
                btc_trial = strategy in BTC_PAPER_ENGINES
                if btc_trial and "BTC" not in features:
                    continue
                train = training.get(strategy, [])
                proxy = proxies.get(strategy, [])
                depth = depth_training.get(strategy, [])
                paper_examples = paper_training[strategy]
                paper_mtf_examples = paper_mtf_training.get(strategy, [])
                broker_full = broker_outcomes_by_strat.get(strategy, [])
                ids = [t[0] for t in train]
                proxy_ids = [t[0] for t in proxy]
                digest = _digest([SPEC, strategy, train, proxy, depth, paper_examples, [(b[0], b[3]) for b in broker_full]])
                prior = "DAY" if btc_trial else strategy
                broker_learner, shadow_learner, depth_learner = (_learner(prior) for _ in range(3))
                paper_learner = _learner(prior)
                paper_mtf_post = _mtf_learner(strategy)
                broker_outcome_post = _learner(prior)
                broker_mtf_post = _mtf_learner(strategy)
                for learner, examples in ((broker_learner, train), (shadow_learner, proxy), (depth_learner, depth), (paper_learner, paper_examples)):
                    for _, x, net in examples:
                        learner.update(x, net)
                for item in paper_mtf_examples:
                    bx, mx, nret = item[1], item[2], item[3]
                    if mx is not None:
                        paper_mtf_post.update(tuple(bx) + tuple(mx), nret)
                for _bid, bx, mx, nret, _nusd, _sub, _rdy, _mst in broker_full:
                    broker_outcome_post.update(bx, nret)
                    if mx is not None:
                        broker_mtf_post.update(tuple(bx) + tuple(mx), nret)

                eng_id = PAPER_ENGINES[strategy]
                eng_mtf_post = engine_mtf_posts[eng_id]
                eng_auth = paper_auth_by_eng.get(eng_id, "ACTIVE_PAPER")

                for symbol, x in ({"BTC": features["BTC"]} if btc_trial else features).items():
                    estimate, model = broker_learner.predict(x)
                    shadow, shadow_model = shadow_learner.predict(x)
                    simulated, depth_model = depth_learner.predict(x)
                    paper_base_est, paper_model = paper_learner.predict(x)
                    bo_est, bo_model = broker_outcome_post.predict(x)

                    sym_mtf = live_mtf_by_sym.get(symbol)
                    mtf_vec = sym_mtf["vector"] if sym_mtf else None
                    paper_mtf_est = None
                    eng_mtf_est = None
                    bo_mtf_est = None
                    if mtf_vec is not None:
                        paper_mtf_est, _ = paper_mtf_post.predict(tuple(x) + tuple(mtf_vec))
                        eng_mtf_est, _ = eng_mtf_post.predict(tuple(x) + tuple(mtf_vec))
                        bo_mtf_est, _ = broker_mtf_post.predict(tuple(x) + tuple(mtf_vec))

                    if mtf_vec is not None and paper_mtf_post.count > 0 and paper_mtf_est is not None:
                        chosen_paper_est = paper_mtf_est
                        active_arm = "mtf_integrated"
                    elif mtf_vec is not None and eng_mtf_post.count > 0 and eng_mtf_est is not None:
                        chosen_paper_est = eng_mtf_est if paper_learner.count == 0 else (0.5 * paper_base_est + 0.5 * eng_mtf_est)
                        active_arm = "mtf_engine_pooled"
                    elif mtf_vec is not None and paper_mtf_est is not None:
                        chosen_paper_est = paper_mtf_est if paper_learner.count == 0 else (0.5 * paper_base_est + 0.5 * paper_mtf_est)
                        active_arm = "mtf_integrated"
                    else:
                        chosen_paper_est = paper_base_est
                        active_arm = "base_ohlcv"

                    paper_payload = paper_model | {
                        "estimate": chosen_paper_est,
                        "base_estimate": paper_base_est,
                        "mtf_estimate": paper_mtf_est,
                        "engine_mtf_estimate": eng_mtf_est,
                        "active_arm": active_arm,
                        "economic_authority": eng_auth,
                        "training_ids": [t[0] for t in paper_examples],
                    }

                    model["prediction_id"] = canonical_prediction_id(strategy, symbol, decision)
                    model["broker_training_ids"] = ids
                    model["unfunded"] = shadow_model | {"estimate": shadow, "training_ids": proxy_ids}
                    model[SIMULATED] = depth_model | {"estimate": simulated, "training_ids": [t[0] for t in depth]}
                    model[PAPER] = paper_payload
                    model[BROKER_OUTCOME_POSTERIOR] = bo_model | {
                        "estimate": bo_est,
                        "mtf_estimate": bo_mtf_est,
                        "training_ids": [b[0] for b in broker_full],
                    }
                    model[COUNTERFACTUAL_POSTERIOR] = {
                        "unfunded_estimate": shadow,
                        "depth_simulated_estimate": simulated,
                    }
                    if sym_mtf is not None:
                        model["mtf_context"] = {
                            "vector": list(mtf_vec),
                            "mtf_state": sym_mtf["mtf_state"],
                            "relative_state": sym_mtf["relative_state"],
                            "continuation_state": sym_mtf["continuation_state"],
                            "broad_selling_pressure": sym_mtf["broad_selling_pressure"],
                            "htf_trend_score": sym_mtf["htf_trend_score"],
                            "trend_efficiency_4h": sym_mtf["trend_efficiency_4h"],
                        }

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
        sealed = clock()
        if sealed < decision and issued:
            with store:
                store.executemany("UPDATE adaptive_predecision SET observed_committed_at=? WHERE rowid=? AND observed_committed_at IS NULL", [(sealed, rid) for rid in issued])
        paper_inc_profit = None
        if shared_cap_cmp is not None:
            paper_inc_profit = {
                "paired_bars": shared_cap_cmp.get("paired_bars"),
                "marked_net_delta_usd": shared_cap_cmp.get("marked_net_delta_usd"),
                "by_engine": shared_cap_cmp.get("by_engine"),
                "authority_by_engine": paper_auth_by_eng,
            }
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
            "broker_outcome_learning": broker_learning_summary,
            "unfunded_training_counts": {strategy: len(proxies.get(strategy, [])) for strategy in ENGINE},
            "depth_simulation_training_counts": {strategy: len(depth_training[strategy]) for strategy in ENGINE},
            "paper_training_counts": {strategy: len(paper_training[strategy]) for strategy in cohorts},
            "paper_forward_comparison": paper_report,
            "paper_incremental_profitability": paper_inc_profit,
            "economic_context_evaluation": econ_report,
            "unfunded_audit": dict(proxy_counts),
            "forward_outcome_comparisons": resolved,
            "legacy_forward_outcome_comparisons": legacy_resolved,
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
