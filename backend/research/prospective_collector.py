"""External diagnostic collector for prospective research predictions.

Reads the trading database exclusively in read-only URI mode (`mode=ro`) and
persists predictions, outcomes, and health telemetry only to
`/home/mystic/mystic_research/prediction_ledger.db`.

Causality and isolation invariants:
- Never imports or invokes order placement, position sizing, ranking, exits,
  portfolio engine runtime, or production learning writers.
- Never opens the trading database with write permissions.
- Fits `research_ridge_continuous_v1` exclusively on funded historical signals
  with `end_t <= FREEZE_EPOCH` (`2026-11-30T17:20:00+00:00`, pinned weight
  digest `EXPECTED_WEIGHTS_SHA256`) so prospective observations never retrain
  or alter the frozen artifact across restarts.
- Evaluates every bar in a short missed-bar window strictly at `as_of =
  bar_close_ts` (`open + 60s`), never `now_ts`, so late collector polls can
  never leak post-decision bars or finalized flow aggregates that were not yet
  available at `decision_ts`.
- Distinguishes `GENUINE_PRE_EXECUTION_FORECAST` (`submitted_at <= order_submit`
  or no live order yet) from `DELAYED_DECISION_RECONSTRUCTION_POST_EXECUTION`
  when live order submission occurred before collector capture.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import sqlite3
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from backend.research.hyperliquid_collector import DEFAULT_DERIVATIVES_DB, causal_derivatives_asof
from backend.research.hyperliquid_ws_collector import causal_ws_flow_asof
from backend.research.prospective_ledger import (
    DEFAULT_PATH,
    FROZEN_SPEC,
    MODEL_DIGEST,
    MODEL_VERSION,
    assert_research_path,
    audit_prospective_net_integrity,
    classify_forecast_timing,
    feature_availability,
    mark_spool_event_consumed,
    record_collector_heartbeat,
    resolve,
    stage_spool_order_event,
    submit,
    verify_unique_executed_trade_attribution,
)
from backend.research.prospective_ledger import (
    connect as ledger_connect,
)
from backend.services.verified_alpha_signals import (
    DAY_LEAD_LAG_CATASTROPHIC_PCT,
    DAY_LEAD_LAG_MAX_HOLD_MIN,
    DAY_VERIFIED_LEAD_LAG_SETUP,
    SCALP_VERIFIED_BASELINE_COST_PCT,
    SCALP_VERIFIED_CAPITULATION_SETUP,
    SCALP_VERIFIED_CATASTROPHIC_PCT,
    SCALP_VERIFIED_EXPECTED_NET_PCT,
    SCALP_VERIFIED_LEAD_LAG_SETUP,
    SCALP_VERIFIED_MAX_HOLD_MIN,
    VERIFIED_MAX_CONCURRENT_PER_ENGINE,
    VERIFIED_SIGNAL_COOLDOWN_SEC,
    VerifiedAlphaSignal,
    evaluate_day_verified_signals,
    evaluate_scalp_verified_signals,
    is_symbol_on_verified_cooldown,
)

logger = logging.getLogger(__name__)

FREEZE_EPOCH = datetime.fromisoformat(str(FROZEN_SPEC["frozen_before_utc"])).timestamp()
FEATURES: tuple[str, ...] = tuple(FROZEN_SPEC["features"])
RIDGE_LAMBDA = float(FROZEN_SPEC["ridge_lambda"])
MIN_TRAIN = int(FROZEN_SPEC["min_train"])
BASELINE_COST = float(SCALP_VERIFIED_BASELINE_COST_PCT)
FLOW_BAR_SEC = 900
RECENT_SCAN_BARS = 3

DEFAULT_WEIGHTS_PATH = Path("/home/mystic/mystic_research/frozen_ridge_v1.json")
DEFAULT_HEALTH_PATH = Path("/home/mystic/mystic_research/collector_health.json")
DEFAULT_SPOOL_DIR = Path("/home/mystic/mystic_research/decision_spool")
DEFAULT_SPOOL_HEALTH_PATH = Path("/home/mystic/mystic_research/decision_spool_health.json")
TARGETS: tuple[str, ...] = ("net", "gross", "converge", "reversal", "persist_y", "net_pos", "mae")

SETUP_TO_STRATEGY = {
    DAY_VERIFIED_LEAD_LAG_SETUP: "DAY",
    SCALP_VERIFIED_LEAD_LAG_SETUP: "SCALP_LAG",
    SCALP_VERIFIED_CAPITULATION_SETUP: "SCALP_CAP",
}

STRATEGY_FIXED_FORECAST = {
    "DAY": 0.0,
    "SCALP_LAG": float(SCALP_VERIFIED_EXPECTED_NET_PCT),
    "SCALP_CAP": float(SCALP_VERIFIED_EXPECTED_NET_PCT),
}

STRATEGY_HORIZON_MIN = {
    DAY_VERIFIED_LEAD_LAG_SETUP: int(DAY_LEAD_LAG_MAX_HOLD_MIN),
    SCALP_VERIFIED_LEAD_LAG_SETUP: int(SCALP_VERIFIED_MAX_HOLD_MIN),
    SCALP_VERIFIED_CAPITULATION_SETUP: int(SCALP_VERIFIED_MAX_HOLD_MIN),
}

STRATEGY_STOP_PCT = {
    DAY_VERIFIED_LEAD_LAG_SETUP: float(DAY_LEAD_LAG_CATASTROPHIC_PCT),
    SCALP_VERIFIED_LEAD_LAG_SETUP: float(SCALP_VERIFIED_CATASTROPHIC_PCT),
    SCALP_VERIFIED_CAPITULATION_SETUP: float(SCALP_VERIFIED_CATASTROPHIC_PCT),
}


@dataclass(frozen=True)
class FrozenStrategyModels:
    strategy: str
    train_count: int
    heads: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]
    means: dict[str, float]


def _iso_utc(epoch_sec: float) -> str:
    return datetime.fromtimestamp(float(epoch_sec), tz=timezone.utc).isoformat()


def _parse_epoch(raw: Any) -> float:
    if isinstance(raw, (int, float)):
        val = float(raw)
        return val / 1000.0 if val > 1e12 else val
    text = str(raw or "").strip()
    if not text:
        return 0.0
    try:
        val = float(text)
        return val / 1000.0 if val > 1e12 else val
    except ValueError:
        pass
    try:
        if len(text) >= 19 and text[10] == " " and "+" not in text and "Z" not in text:
            return datetime.strptime(text[:19], "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc).timestamp()
        dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.timestamp()
    except ValueError:
        return 0.0


def _open_trading_ro(trading_db_path: str | Path) -> sqlite3.Connection:
    resolved = Path(trading_db_path).expanduser().resolve()
    conn = sqlite3.connect(f"file:{resolved}?mode=ro", uri=True, timeout=10.0)
    conn.row_factory = sqlite3.Row
    return conn


def _ret(book: dict[int, tuple[float, float, float, float, float]], t: int, minutes: int) -> float | None:
    a = book.get(t)
    b = book.get(t - minutes * 60)
    if not a or not b or b[3] <= 0.0:
        return None
    return a[3] / b[3] - 1.0


def _healthy_btc(btc: dict[int, tuple[float, float, float, float, float]], t: int) -> bool:
    if t not in btc or (t - 60) not in btc:
        return False
    return sum(1 for k in range(30) if (bar := btc.get(t - k * 60)) and bar[4] > 0.0) >= 5


def _extract_feature_dict(
    bars: dict[str, dict[int, tuple[float, float, float, float, float]]],
    base_sym: str,
    bar_open_ts: int,
) -> dict[str, float] | None:
    """Extract strictly closed-bar features using only bars with ``open <= bar_open_ts``."""
    btc = bars.get("BTC", {})
    book = bars.get(base_sym, {})
    bar = book.get(bar_open_ts)
    if bar is None or bar_open_ts not in btc:
        return None
    b5, b15, b60 = _ret(btc, bar_open_ts, 5), _ret(btc, bar_open_ts, 15), _ret(btc, bar_open_ts, 60)
    a5, a15, a60 = _ret(book, bar_open_ts, 5), _ret(book, bar_open_ts, 15), _ret(book, bar_open_ts, 60)
    if None in (b5, b15, b60, a5, a15, a60):
        return None
    vols = [book[bar_open_ts - k * 60][4] for k in range(30) if (bar_open_ts - k * 60) in book]
    rel = bar[4] / (sum(vols) / len(vols)) if vols and sum(vols) > 0.0 else 1.0
    closes = [book[bar_open_ts - k * 60][3] for k in range(31) if (bar_open_ts - k * 60) in book]
    rets = [closes[i] / closes[i + 1] - 1.0 for i in range(len(closes) - 1) if closes[i + 1] > 0.0]
    vol30 = math.sqrt(sum(x * x for x in rets) / len(rets)) if rets else 0.0
    rng = (bar[1] - bar[2]) / bar[3] if bar[3] > 0.0 else 0.0
    assert b5 is not None and b15 is not None and b60 is not None
    assert a5 is not None and a15 is not None and a60 is not None
    return {
        "b5": float(b5),
        "b15": float(b15),
        "b60": float(b60),
        "a5": float(a5),
        "a15": float(a15),
        "a60": float(a60),
        "accel": float(b5 - b15),
        "persist": float(b5 * b15),
        "relvol": float(rel),
        "vol30": float(vol30),
        "range": float(rng),
        "rs5": float(a5 - b5),
        "rs15": float(a15 - b15),
    }


def _load_bars(
    conn: sqlite3.Connection,
    *,
    since_epoch: float | None = None,
    until_epoch: float | None = None,
    include_subsecond_at_until: bool = True,
) -> dict[str, dict[int, tuple[float, float, float, float, float]]]:
    out: dict[str, dict[int, tuple[float, float, float, float, float]]] = {}
    clauses = ["symbol=?", "interval='1m'"]
    tail: list[Any] = []
    if since_epoch is not None:
        clauses.append("ts>=?")
        tail.append(datetime.fromtimestamp(float(since_epoch), tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S"))
    if until_epoch is not None:
        clauses.append("ts<=?")
        until_str = datetime.fromtimestamp(float(until_epoch), tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
        if include_subsecond_at_until:
            # Production `feature_ohlcv.ts` uses `YYYY-MM-DD HH:MM:SS.000000` (26 chars);
            # without `.999999`, lexicographical `ts <= 'YYYY-MM-DD HH:MM:SS'` drops the
            # exact `until_epoch` candle (`ep <= int(until_epoch)` still enforces integer ceiling).
            until_str = f"{until_str}.999999"
        tail.append(until_str)
    where_sql = " AND ".join(clauses)
    for base, sym in (("BTC", "BTC-USDT"), ("ETH", "ETH-USDT"), ("SOL", "SOL-USDT"), ("XRP", "XRP-USDT")):
        book: dict[int, tuple[float, float, float, float, float]] = {}
        for ts, op, hi, lo, cl, vol in conn.execute(
            f"SELECT ts, open, high, low, close, volume FROM feature_ohlcv WHERE {where_sql} ORDER BY ts",
            (sym, *tail),
        ):
            ep = int(_parse_epoch(ts))
            if ep > 0 and (until_epoch is None or ep <= int(until_epoch)):
                book[ep] = (float(op), float(hi), float(lo), float(cl), float(vol or 0.0))
        out[base] = book
    return out


def _simulate_path(
    bars: dict[str, dict[int, tuple[float, float, float, float, float]]],
    base_sym: str,
    entry_t: int,
    entry_px: float,
    horizon_min: int,
    stop_pct: float,
) -> dict[str, float | int]:
    book = bars[base_sym]
    btc = bars["BTC"]
    mae = 0.0
    mfe = 0.0
    mfe_min = 0.0
    mae_min = 0.0
    first_pos_min: float | None = None
    exit_px = entry_px
    exit_step = horizon_min
    for k in range(horizon_min + 1):
        bar = book.get(entry_t + k * 60)
        if bar is None:
            continue
        adv = max(0.0, (entry_px - bar[2]) / entry_px)
        if bar[2] <= entry_px * (1.0 - stop_pct):
            if stop_pct >= mae:
                mae = stop_pct
                mae_min = float(k)
            exit_px = entry_px * (1.0 - stop_pct)
            exit_step = k
            break
        fav = max(0.0, (bar[1] - entry_px) / entry_px)
        if fav > mfe:
            mfe = fav
            mfe_min = float(k)
        if adv > mae:
            mae = adv
            mae_min = float(k)
        if first_pos_min is None and (bar[3] / entry_px - 1.0 - BASELINE_COST) > 0.0:
            first_pos_min = float(k)
        exit_px = bar[3]
    be = btc.get(entry_t)
    bx = btc.get(entry_t + horizon_min * 60)
    btc_ret = (bx[3] / be[3] - 1.0) if be and bx and be[3] > 0.0 else 0.0
    gross = exit_px / entry_px - 1.0
    net = gross - BASELINE_COST
    hold_min = max(1.0, float(exit_step))
    return {
        "gross": float(gross),
        "net": float(net),
        "mae": float(mae),
        "mfe": float(mfe),
        "mfe_min": float(mfe_min),
        "mae_min": float(mae_min),
        "first_pos_min": first_pos_min,
        "hold_min": float(exit_step),
        "return_per_dollar_min": float(net / hold_min),
        "profit_per_cap_min": float((0.25 * net) / hold_min),
        "btc_hold": float(btc_ret),
        "persist_y": 1 if btc_ret > 0.0 else 0,
        "converge": 1 if gross > btc_ret else 0,
        "reversal": 1 if btc_ret < 0.0 else 0,
        "net_pos": 1 if net > 0.0 else 0,
        "exit_step": int(exit_step),
        "end_t": entry_t + horizon_min * 60,
    }


def _ridge_fit(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mean = x.mean(axis=0)
    std = x.std(axis=0)
    std[std < 1e-12] = 1.0
    z = (x - mean) / std
    design = np.column_stack([np.ones(len(x)), z])
    pen = RIDGE_LAMBDA * np.eye(design.shape[1])
    pen[0, 0] = 0.0
    beta = np.linalg.lstsq(design.T @ design + pen, design.T @ y, rcond=None)[0]
    return mean, std, beta


def _ridge_predict_one(head: tuple[np.ndarray, np.ndarray, np.ndarray], row_vec: np.ndarray) -> float:
    mean, std, beta = head
    z = (row_vec - mean) / std
    design = np.concatenate([[1.0], z])
    return float(design @ beta)


def fit_frozen_models(trading_db_path: str | Path) -> dict[str, FrozenStrategyModels]:
    """Fit frozen ridge heads strictly on funded pre-freeze non-overlapping signals.

    Hard boundary: bars loaded only through ``FREEZE_EPOCH`` (`2026-11-30T17:20:00Z`),
    and every training outcome must satisfy ``end_t <= FREEZE_EPOCH`` so zero post-freeze
    candles or labels can ever enter the training set even if recomputed from scratch.
    """
    conn = _open_trading_ro(trading_db_path)
    try:
        bars = _load_bars(conn, until_epoch=FREEZE_EPOCH, include_subsecond_at_until=False)
    finally:
        conn.close()

    btc = bars.get("BTC", {})
    times = [t for t in sorted(btc) if t <= int(FREEZE_EPOCH)]
    if not times:
        return {}

    taken: list[dict[str, Any]] = []
    for engine_mode, horizon, stop in (("DAY", 60, 0.025), ("SCALP", 30, 0.030)):
        openpos: list[dict[str, Any]] = []
        last_entry = dict.fromkeys(("ETH", "SOL", "XRP"), -(10**18))
        for t in times:
            if t < times[0] + 3600:
                continue
            still = []
            for pos in openpos:
                bar = bars[pos["sym"]].get(t)
                if bar is None:
                    still.append(pos)
                    continue
                held = (t - pos["entry_t"]) / 60.0
                if bar[2] <= pos["entry_px"] * (1.0 - stop) or held >= horizon:
                    continue
                still.append(pos)
            openpos = still
            if not _healthy_btc(btc, t):
                continue
            b5, b15 = _ret(btc, t, 5), _ret(btc, t, 15)
            held_syms = {p["sym"] for p in openpos}
            cands: list[tuple[float, dict[str, Any]]] = []
            for sym in ("ETH", "SOL", "XRP"):
                book = bars[sym]
                bar, nxt = book.get(t), book.get(t + 60)
                if bar is None or bar[4] <= 0.0 or nxt is None:
                    continue
                feats = _extract_feature_dict(bars, sym, t)
                if feats is None:
                    continue
                if engine_mode == "DAY":
                    a15 = feats["a15"]
                    if b15 is None or b15 < 0.006 or (b15 - a15) < 0.003:
                        continue
                    cands.append((b15 - a15, {"sym": sym, "t": t, "strategy": "DAY", "entry_t": t + 60, "entry_px": nxt[0], "feats": feats}))
                else:
                    a60, a5 = feats["a60"], feats["a5"]
                    cap = -a60 if a60 <= -0.03 else None
                    lag5 = (b5 - a5) if b5 is not None and b5 >= 0.005 and (b5 - a5) >= 0.0025 else None
                    if cap is None and lag5 is None:
                        continue
                    if cap is not None and (lag5 is None or cap >= lag5):
                        cands.append((cap, {"sym": sym, "t": t, "strategy": "SCALP_CAP", "entry_t": t + 60, "entry_px": nxt[0], "feats": feats}))
                    else:
                        assert lag5 is not None
                        cands.append((lag5, {"sym": sym, "t": t, "strategy": "SCALP_LAG", "entry_t": t + 60, "entry_px": nxt[0], "feats": feats}))
            cands.sort(key=lambda item: item[0], reverse=True)
            for _score, pos in cands:
                if pos["sym"] in held_syms or (t - last_entry[pos["sym"]]) < 1800 or len(openpos) >= 2:
                    continue
                if pos["entry_t"] + horizon * 60 > int(FREEZE_EPOCH):
                    continue
                outcome = _simulate_path(bars, pos["sym"], pos["entry_t"], pos["entry_px"], horizon, stop)
                if int(outcome["end_t"]) > int(FREEZE_EPOCH):
                    continue
                pos.update(outcome)
                openpos.append(pos)
                held_syms.add(pos["sym"])
                last_entry[pos["sym"]] = t
                taken.append(pos)

    models: dict[str, FrozenStrategyModels] = {}
    for strategy in ("DAY", "SCALP_LAG", "SCALP_CAP"):
        rows = [r for r in taken if r["strategy"] == strategy]
        rows.sort(key=lambda r: (r["t"], r["sym"]))
        indep: list[dict[str, Any]] = []
        last_end = -(10**18)
        for r in rows:
            if int(r["entry_t"]) >= last_end:
                indep.append(r)
                last_end = int(r["end_t"])
        if len(indep) < MIN_TRAIN:
            continue
        from backend.services.training_sample_eligibility import sample_is_fit_eligible

        indep = [row for row in indep if sample_is_fit_eligible(row)]
        if len(indep) < MIN_TRAIN:
            continue
        x = np.array([[float(r["feats"][f]) for f in FEATURES] for r in indep], dtype=float)
        heads: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        means: dict[str, float] = {}
        for target in TARGETS:
            y = np.array([float(r[target]) for r in indep], dtype=float)
            heads[target] = _ridge_fit(x, y)
            means[target] = float(y.mean())
        models[strategy] = FrozenStrategyModels(strategy=strategy, train_count=len(indep), heads=heads, means=means)
    return models


def _weights_digest(strategies_dict: dict[str, Any]) -> str:
    canonical = json.dumps(strategies_dict, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(canonical).hexdigest()[:32]


def load_or_fit_frozen_models(
    trading_db_path: str | Path,
    weights_path: str | Path = DEFAULT_WEIGHTS_PATH,
    *,
    allow_fit_if_missing: bool = True,
) -> dict[str, FrozenStrategyModels]:
    """Load cached frozen model weights; refuse silent rebuild if artifact is corrupt."""
    target = assert_research_path(Path(weights_path))
    if target.exists():
        payload = json.loads(target.read_text())
        if payload.get("model_digest") != MODEL_DIGEST or not isinstance(payload.get("strategies"), dict):
            raise RuntimeError(f"frozen artifact digest mismatch in {target}")
        expected_w = payload.get("weights_digest")
        computed_w = _weights_digest(payload["strategies"])
        if expected_w and computed_w != expected_w:
            raise RuntimeError(f"frozen artifact weights tampered in {target}")
        if not expected_w:
            payload["weights_digest"] = computed_w
            tmp = target.with_suffix(".tmp")
            tmp.write_text(json.dumps(payload, indent=2))
            tmp.replace(target)
        loaded: dict[str, FrozenStrategyModels] = {}
        for strat, item in payload["strategies"].items():
            heads = {
                t: (
                    np.array(item["heads"][t]["mean"], dtype=float),
                    np.array(item["heads"][t]["std"], dtype=float),
                    np.array(item["heads"][t]["beta"], dtype=float),
                )
                for t in TARGETS
                if t in item.get("heads", {})
            }
            if len(heads) == len(TARGETS):
                loaded[strat] = FrozenStrategyModels(
                    strategy=strat,
                    train_count=int(item.get("train_count", 0)),
                    heads=heads,
                    means={k: float(v) for k, v in item.get("means", {}).items()},
                )
        if not loaded:
            raise RuntimeError(f"frozen artifact {target} contained no valid strategies")
        return loaded

    if not allow_fit_if_missing:
        raise FileNotFoundError(f"frozen weights cache missing: {target}")

    fitted = fit_frozen_models(trading_db_path)
    if fitted:
        target.parent.mkdir(parents=True, exist_ok=True)
        strategies_payload = {
            strat: {
                "train_count": bundle.train_count,
                "means": bundle.means,
                "heads": {
                    t: {
                        "mean": bundle.heads[t][0].tolist(),
                        "std": bundle.heads[t][1].tolist(),
                        "beta": bundle.heads[t][2].tolist(),
                    }
                    for t in TARGETS
                },
            }
            for strat, bundle in fitted.items()
        }
        serial = {
            "model_version": MODEL_VERSION,
            "model_digest": MODEL_DIGEST,
            "weights_digest": _weights_digest(strategies_payload),
            "frozen_before_utc": FROZEN_SPEC["frozen_before_utc"],
            "strategies": strategies_payload,
        }
        tmp = target.with_suffix(".tmp")
        tmp.write_text(json.dumps(serial, sort_keys=True))
        tmp.replace(target)
    return fitted


def _closed_flow_provenance(conn: sqlite3.Connection, decision_ts: float) -> tuple[str, dict[str, Any]]:
    """Inspect latest closed 15m BTC flow bar strictly causal at ``decision_ts``.

    Crucial causality guard: finalized order-flow values (`imbalance`, `trade_count`)
    are ONLY exposed in `causal_flow_values` when `first_finalized_at_utc <= decision_ts`
    AND no post-decision aggregate revision occurred (`last_aggregate_revised_at_utc`
    is NULL or `<= decision_ts`). Otherwise `causal_flow_values` is `None` so no
    prediction or feature consumer can read post-decision finalized aggregates.
    """
    target_max_open = int(decision_ts) - FLOW_BAR_SEC
    try:
        cols = {row[1] for row in conn.execute("PRAGMA table_info(day_order_flow_bars)")}
        if not cols:
            return "ABSENT", {}
        sel_first = "first_available_at_utc" if "first_available_at_utc" in cols else "NULL AS first_available_at_utc"
        sel_fin = "first_finalized_at_utc" if "first_finalized_at_utc" in cols else "NULL AS first_finalized_at_utc"
        sel_rev_cnt = "finalized_revision_count" if "finalized_revision_count" in cols else "0 AS finalized_revision_count"
        sel_rev_ts = "last_aggregate_revised_at_utc" if "last_aggregate_revised_at_utc" in cols else "NULL AS last_aggregate_revised_at_utc"
        row = conn.execute(
            f"""
            SELECT bar_open_epoch, bar_sec, imbalance, notional_imbalance, trade_count,
                   updated_at_utc, {sel_first}, {sel_fin}, {sel_rev_cnt}, {sel_rev_ts}
            FROM day_order_flow_bars
            WHERE symbol='BTCUSDT' AND bar_open_epoch<=?
            ORDER BY bar_open_epoch DESC
            LIMIT 1
            """,
            (target_max_open,),
        ).fetchone()
    except sqlite3.Error:
        return "ABSENT", {}
    if row is None:
        return "ABSENT", {}

    bar_open = int(row["bar_open_epoch"])
    bar_close = bar_open + int(row["bar_sec"] or FLOW_BAR_SEC)
    if (decision_ts - bar_close) > FLOW_BAR_SEC:
        return "ABSENT", {}

    decision_iso = _iso_utc(decision_ts)
    first_avail = row["first_available_at_utc"]
    first_fin = row["first_finalized_at_utc"]
    last_rev = row["last_aggregate_revised_at_utc"]
    rev_cnt = int(row["finalized_revision_count"] or 0)

    avail_label = feature_availability(
        first_avail,
        observed=True,
        first_finalized_at=first_fin,
        decision_time_utc=decision_iso,
        last_revised_at=last_rev,
    )
    causal_usable = avail_label == "VERIFIED_FINALIZED_BEFORE_DECISION"
    meta: dict[str, Any] = {
        "btc_flow_bar_open_utc": _iso_utc(bar_open),
        "btc_flow_bar_close_utc": _iso_utc(bar_close),
        "btc_flow_first_available_at_utc": first_avail,
        "btc_flow_first_finalized_at_utc": first_fin,
        "btc_flow_finalized_revision_count": rev_cnt,
        "btc_flow_last_aggregate_revised_at_utc": last_rev,
        "btc_flow_updated_at_utc": row["updated_at_utc"],
        "causal_at_decision": causal_usable,
        "causal_flow_values": (
            {
                "imbalance": float(row["imbalance"]),
                "notional_imbalance": float(row["notional_imbalance"]),
                "trade_count": int(row["trade_count"]),
            }
            if causal_usable
            else None
        ),
    }
    return avail_label, meta


def _adaptive_ewma_net_asof(
    conn: sqlite3.Connection,
    engine_id: str,
    setup: str,
    symbol_slash: str,
    decision_ts: float,
) -> float | None:
    """Return adaptive EWMA strictly causal at ``decision_ts`` (`updated_at <= decision_ts`).

    `adaptive_learning._norm_symbol` strips separators (`ETHUSDT`), while synthetic
    fixtures may store `ETH/USDT`; match both forms and filter `updated_at` causally.
    """
    sym_compact = str(symbol_slash or "").upper().replace("/", "").replace("-", "")
    try:
        rows = conn.execute(
            """
            SELECT ewma, updated_at
            FROM adaptive_metric_state
            WHERE engine_id=? AND setup=? AND symbol IN (?, ?) AND metric='trade_net'
            ORDER BY updated_at DESC
            LIMIT 10
            """,
            (engine_id, setup, sym_compact, symbol_slash),
        ).fetchall()
    except sqlite3.Error:
        return None
    for row in rows:
        if row is None or row[0] is None:
            continue
        upd = _parse_epoch(row[1])
        if upd <= 0.0 or upd <= decision_ts:
            return float(row[0])
    return None


def _paper_trades_live_clause(conn: sqlite3.Connection) -> str:
    """Filter out `mode='paper'` rows when `paper_trades.mode` exists while allowing NULL in synthetic fixtures."""
    try:
        cols = {row[1] for row in conn.execute("PRAGMA table_info(paper_trades)")}
    except sqlite3.Error:
        return ""
    if "mode" in cols:
        return " AND UPPER(COALESCE(NULLIF(TRIM(mode),''),'LIVE'))='LIVE'"
    return ""


def _ensure_ts_udf(conn: sqlite3.Connection) -> None:
    try:
        conn.create_function("mystic_ts_epoch", 1, _parse_epoch, deterministic=True)
    except sqlite3.Error:
        pass


def _open_engine_positions_asof(conn: sqlite3.Connection, engine_id: str, decision_ts: float) -> dict[str, float]:
    """Return ``{symbol: open_notional_usd}`` for ``engine_id`` strictly at ``decision_ts``.

    Zero age cutoff: a legitimately open position of any age (7d, 30d, 180d+) remains open.
    Reconstructs lots chronologically across LIVE rows using durable ``trade_id`` and
    ``entry_timestamp`` identities, exact partial-closure base-quantity deductions
    (retiring sub-$5 exchange fee dust while keeping >= $5 partial lots open), false-manual-sell
    filtering, cross-engine legacy exits (``LEGACY_DAY_LIVE``, ``LEGACY_EXIT_ONLY``),
    administrative clears, and inventory-oversell sweeps.
    """
    _ensure_ts_udf(conn)
    live_clause = _paper_trades_live_clause(conn)
    eng_up = str(engine_id or "").upper()
    legacy_sell_engs = {"LEGACY_DAY_LIVE", "LEGACY_EXIT_ONLY", ""}
    admin_exits = {"ADMIN_POSITION_CLEAR", "STALE_PRE_CORRECTION_POSITION_CLEAR"}
    lots_by_sym: dict[str, list[dict[str, Any]]] = {}
    try:
        cols = {r[1] for r in conn.execute("PRAGMA table_info(paper_trades)")}
        sel_tid = "COALESCE(trade_id,'') AS tid" if "trade_id" in cols else "'' AS tid"
        sel_exit = "COALESCE(exit_reason,'') AS exit_reason" if "exit_reason" in cols else "'' AS exit_reason"
        sel_ets = "COALESCE(entry_timestamp,'') AS entry_ts" if "entry_timestamp" in cols else "'' AS entry_ts"
        rows = conn.execute(
            f"""
            SELECT symbol, side, quantity, price, UPPER(COALESCE(engine_id,'')) AS eng,
                   timestamp AS raw_ts, mystic_ts_epoch(timestamp) AS ts_ep,
                   {sel_tid}, {sel_exit}, {sel_ets}
            FROM paper_trades
            WHERE mystic_ts_epoch(timestamp) > 0.0
              AND mystic_ts_epoch(timestamp) <= ?{live_clause}
            ORDER BY ts_ep ASC, rowid ASC
            """,
            (float(decision_ts),),
        ).fetchall()
        for r in rows:
            sym = str(r[0] or "").strip().upper().replace("-", "/")
            if not sym:
                continue
            if "/" not in sym and sym.endswith("USDT"):
                sym = f"{sym[:-4]}/USDT"
            side = str(r[1] or "").upper()
            qty = float(r[2] or 0.0)
            px = float(r[3] or 0.0)
            row_eng = str(r[4] or "")
            raw_ts = str(r[5] or "")
            ts_ep = float(r[6] or 0.0)
            tid = str(r[7] or "")
            exit_rsn = str(r[8] or "")
            exit_rsn_up = exit_rsn.upper()
            entry_ts_str = str(r[9] or "")
            if qty <= 0.0 or px <= 0.0:
                continue
            if side == "BUY":
                lots_by_sym.setdefault(sym, []).append(
                    {
                        "eng": row_eng,
                        "tid": tid,
                        "raw_ts": raw_ts,
                        "ts_ep": ts_ep,
                        "px": px,
                        "rem_qty": qty,
                    }
                )
            elif side == "SELL":
                if "false_human_manual_sell" in exit_rsn.lower() or tid.startswith("reconcile_manual_sell_"):
                    continue
                sym_lots = lots_by_sym.get(sym)
                if not sym_lots:
                    continue
                is_cross_or_admin = (row_eng in legacy_sell_engs) or (exit_rsn_up in admin_exits)
                is_oversell_sweep = "oversell" in exit_rsn.lower()
                rem_sell = qty

                def _can_match_lot(
                    lot: dict[str, Any],
                    _s_eng: str = row_eng,
                    _cross: bool = is_cross_or_admin,
                ) -> bool:
                    return float(lot["rem_qty"]) > 1e-9 and (lot["eng"] == _s_eng or _cross or lot["eng"] in legacy_sell_engs)

                if tid:
                    for lot in sym_lots:
                        if rem_sell <= 1e-9:
                            break
                        if _can_match_lot(lot) and lot["tid"] and lot["tid"] == tid:
                            take = min(float(lot["rem_qty"]), rem_sell)
                            lot["rem_qty"] = float(lot["rem_qty"]) - take
                            rem_sell -= take

                if rem_sell > 1e-9 and entry_ts_str:
                    ets_ep = _parse_epoch(entry_ts_str)
                    for lot in sym_lots:
                        if rem_sell <= 1e-9:
                            break
                        if _can_match_lot(lot) and (lot["raw_ts"] == entry_ts_str or (ets_ep > 0.0 and abs(float(lot["ts_ep"]) - ets_ep) <= 2.0)):
                            take = min(float(lot["rem_qty"]), rem_sell)
                            lot["rem_qty"] = float(lot["rem_qty"]) - take
                            rem_sell -= take

                if rem_sell > 1e-9:
                    for lot in sym_lots:
                        if rem_sell <= 1e-9:
                            break
                        if float(lot["rem_qty"]) > 1e-9 and lot["eng"] == row_eng:
                            take = min(float(lot["rem_qty"]), rem_sell)
                            lot["rem_qty"] = float(lot["rem_qty"]) - take
                            rem_sell -= take

                if rem_sell > 1e-9 and (is_cross_or_admin or is_oversell_sweep):
                    for lot in sym_lots:
                        if rem_sell <= 1e-9:
                            break
                        if float(lot["rem_qty"]) > 1e-9:
                            take = min(float(lot["rem_qty"]), rem_sell)
                            lot["rem_qty"] = float(lot["rem_qty"]) - take
                            rem_sell -= take

                lots_by_sym[sym] = [lot for lot in sym_lots if float(lot["rem_qty"]) > 1e-9 and (float(lot["rem_qty"]) * float(lot["px"])) >= 5.0]
    except sqlite3.Error:
        return {}
    out: dict[str, float] = {}
    for sym, sym_lots in lots_by_sym.items():
        eng_notional = sum(float(lot["rem_qty"]) * float(lot["px"]) for lot in sym_lots if lot["eng"] == eng_up and (float(lot["rem_qty"]) * float(lot["px"])) >= 5.0)
        if eng_notional > 0.0:
            out[sym] = eng_notional
    return out


def _causal_cooldown_active_asof(
    conn: sqlite3.Connection,
    engine_id: str,
    base_sym: str,
    decision_ts: float,
    cooldown_sec: float,
) -> bool:
    """Strictly causal cooldown check (`mystic_ts_epoch(timestamp) <= decision_ts`, LIVE rows only).

    Prevents a live BUY executed 1-5s *after* `decision_ts` (or a `mode='paper'` row, or >5 future
    trades in historical backfills) from distorting eligibility at `decision_ts`.
    """
    _ensure_ts_udf(conn)
    variants = (f"{base_sym}/USDT", f"{base_sym}-USDT", f"{base_sym}USDT")
    live_clause = _paper_trades_live_clause(conn)
    try:
        row = conn.execute(
            f"""
            SELECT mystic_ts_epoch(timestamp) AS ts_ep
            FROM paper_trades
            WHERE UPPER(COALESCE(engine_id,''))=?
              AND symbol IN (?,?,?)
              AND mystic_ts_epoch(timestamp) > 0.0
              AND mystic_ts_epoch(timestamp) <= ?{live_clause}
            ORDER BY ts_ep DESC, rowid DESC
            LIMIT 1
            """,
            (engine_id.upper(), *variants, float(decision_ts)),
        ).fetchone()
    except sqlite3.Error:
        return False
    if not row or row[0] is None:
        return False
    ep = float(row[0])
    return 0.0 < ep <= decision_ts and (decision_ts - ep) < float(cooldown_sec)


def _provisional_provenance_asof(
    conn: sqlite3.Connection,
    trading_db_path: str,
    sig: VerifiedAlphaSignal,
    decision_ts: float,
) -> str:
    """Reconstruct funding eligibility strictly at ``decision_ts`` using historical LIVE trades."""
    _ = trading_db_path
    base_sym = sig.symbol[:-4] if sig.symbol.endswith("USDT") else sig.symbol
    symbol_slash = f"{base_sym}/USDT"
    open_map = _open_engine_positions_asof(conn, sig.engine_id, decision_ts)
    open_syms = set(open_map.keys())

    if symbol_slash in open_syms:
        return "PROSPECTIVE_BLOCKED_SYMBOL_OPEN"
    if len(open_syms) >= VERIFIED_MAX_CONCURRENT_PER_ENGINE:
        return "PROSPECTIVE_BLOCKED_ENGINE_CAPACITY"
    if _causal_cooldown_active_asof(conn, sig.engine_id, base_sym, decision_ts, VERIFIED_SIGNAL_COOLDOWN_SEC):
        return "PROSPECTIVE_BLOCKED_COOLDOWN"
    return "PROSPECTIVE_ELIGIBLE_AT_DECISION"


def _decision_capital_allocation_asof(
    conn: sqlite3.Connection,
    sig: VerifiedAlphaSignal,
    decision_ts: float,
    provenance: str,
) -> dict[str, float | None]:
    """Compute read-only actual decision-time capital allocation vs the nominal 0.25 slot assumption.

    Never alters live sizing or ranking. Distinguishes `assumed_slot_alloc_frac = 0.25`
    (50% engine sleeve / 2 concurrent slots) from actual decision-time sizing under
    Mystic's live ATR/sleeve/slot caps (`actual_decision_alloc_frac`).
    """
    assumed_frac = 0.25
    eq_usd: float | None = None
    cash_usd: float | None = None
    try:
        cols = {row[1] for row in conn.execute("PRAGMA table_info(portfolio_engine_ledger)")}
        if "total_equity" in cols:
            sel_cash = "cash_balance" if "cash_balance" in cols else "total_equity"
            row = conn.execute(f"SELECT total_equity, {sel_cash} FROM portfolio_engine_ledger WHERE id=1").fetchone()
            if row is not None and row[0] is not None and float(row[0]) > 0.0:
                eq_usd = float(row[0])
                cash_usd = float(row[1]) if row[1] is not None else eq_usd
    except sqlite3.Error:
        eq_usd = None

    if eq_usd is None or eq_usd <= 0.0:
        return {
            "assumed_slot_alloc_frac": assumed_frac,
            "decision_equity_usd": None,
            "decision_sleeve_remaining_usd": None,
            "actual_decision_notional_usd": None,
            "actual_decision_alloc_frac": None,
        }

    open_map = _open_engine_positions_asof(conn, sig.engine_id, decision_ts)
    used_sleeve_usd = sum(open_map.values())
    open_slots = len(open_map)
    sleeve_budget_usd = 0.50 * eq_usd
    sleeve_rem_usd = max(0.0, sleeve_budget_usd - used_sleeve_usd)
    avail_cash = max(0.0, cash_usd if cash_usd is not None else sleeve_rem_usd)

    if provenance != "PROSPECTIVE_ELIGIBLE_AT_DECISION" or open_slots >= VERIFIED_MAX_CONCURRENT_PER_ENGINE:
        return {
            "assumed_slot_alloc_frac": assumed_frac,
            "decision_equity_usd": round(eq_usd, 6),
            "decision_sleeve_remaining_usd": round(sleeve_rem_usd, 6),
            "actual_decision_notional_usd": 0.0,
            "actual_decision_alloc_frac": 0.0,
        }

    if sig.engine_id.upper() == "DAY_V2":
        close_px = max(1e-9, float(sig.close_price or 0.0))
        atr = max(0.0, float(sig.atr_15m or 0.0))
        raw_stop_pct = (2.0 * atr / close_px) if atr > 0.0 else 0.02
        stop_pct = min(0.15, max(0.01, raw_stop_pct))
        risk_sized_usd = (eq_usd * 0.01) / stop_pct
        cap_single_usd = eq_usd * 0.27
        target_notional = min(risk_sized_usd, cap_single_usd, sleeve_rem_usd, avail_cash)
    else:
        rem_slots = max(1, VERIFIED_MAX_CONCURRENT_PER_ENGINE - open_slots)
        slot_share_usd = sleeve_rem_usd / float(rem_slots)
        target_notional = min(slot_share_usd, 250.0, sleeve_rem_usd, avail_cash)

    actual_notional = max(0.0, float(target_notional))
    if actual_notional < 10.0:
        actual_notional = 0.0
    actual_frac = actual_notional / eq_usd if eq_usd > 0.0 else 0.0
    return {
        "assumed_slot_alloc_frac": assumed_frac,
        "decision_equity_usd": round(eq_usd, 6),
        "decision_sleeve_remaining_usd": round(sleeve_rem_usd, 6),
        "actual_decision_notional_usd": round(actual_notional, 6),
        "actual_decision_alloc_frac": round(actual_frac, 8),
    }


def _consume_spool_index(
    ledger_conn: sqlite3.Connection,
    spool_dir: Path | str | None,
    spool_health_path: Path | str | None = None,
) -> tuple[dict[tuple[str, str, int], dict[str, Any]], dict[str, Any]]:
    """Idempotently consume background decision spool JSONL files without touching trading runtime."""
    index: dict[tuple[str, str, int], dict[str, Any]] = {}
    stats: dict[str, Any] = {
        "spool_files_scanned": 0,
        "spool_events_seen": 0,
        "spool_events_newly_consumed": 0,
        "spool_events_duplicate_skipped": 0,
        "spool_corrupt_lines": 0,
        "spool_incomplete_trailing_lines": 0,
        "emitter_overflow_drop_count": 0,
        "emitter_invalid_drop_count": 0,
        "emitter_write_failure_count": 0,
    }
    if spool_health_path is not None:
        hp = assert_research_path(Path(spool_health_path))
        if hp.exists():
            try:
                hdata = json.loads(hp.read_text())
                stats["emitter_overflow_drop_count"] = int(hdata.get("overflow_drop_count") or 0)
                stats["emitter_invalid_drop_count"] = int(hdata.get("invalid_drop_count") or 0)
                stats["emitter_write_failure_count"] = int(hdata.get("write_failure_count") or 0)
            except (OSError, ValueError, TypeError):
                pass
    try:
        for srow in ledger_conn.execute("SELECT * FROM staged_spool_order_events").fetchall():
            bucket = index.setdefault((str(srow["setup"]), str(srow["base_sym"]), int(srow["decision_epoch"])), {})
            bucket["order_outcome"] = str(srow["disposition"] or "")
            if srow["order_submitted_at_utc"]:
                bucket["order_submitted_at_utc"] = str(srow["order_submitted_at_utc"])
            if srow["order_filled_at_utc"]:
                bucket["order_filled_at_utc"] = str(srow["order_filled_at_utc"])
            for ik in ("decision_id", "opportunity_id", "intent_id", "client_order_id", "exchange_order_id", "mystic_trade_id"):
                if srow[ik]:
                    bucket[ik] = str(srow[ik])
    except sqlite3.Error:
        pass
    if spool_dir is None:
        return index, stats
    sdir = assert_research_path(Path(spool_dir))
    if not sdir.exists():
        return index, stats

    already_consumed: set[str] = {str(r[0]) for r in ledger_conn.execute("SELECT event_id FROM consumed_spool_events").fetchall()}
    seen_event_ids_in_pass: set[str] = set()

    for fp in sorted(sdir.glob("decisions_*.jsonl")):
        if not fp.is_file():
            continue
        stats["spool_files_scanned"] += 1
        try:
            raw_lines = fp.read_text(encoding="utf-8", errors="replace").splitlines(keepends=True)
        except OSError:
            continue
        for raw_ln in raw_lines:
            if not raw_ln.endswith("\n"):
                if raw_ln.strip():
                    stats["spool_incomplete_trailing_lines"] += 1
                continue
            ln = raw_ln.strip()
            if not ln:
                continue
            try:
                ev = json.loads(ln)
            except ValueError:
                stats["spool_corrupt_lines"] += 1
                continue
            ev_id = str(ev.get("event_id") or "")
            ev_kind = str(ev.get("event_kind") or "")
            setup = str(ev.get("setup") or "")
            sym_raw = str(ev.get("symbol") or "").upper().replace("/", "").replace("-", "")
            base_sym = sym_raw[:-4] if sym_raw.endswith("USDT") else sym_raw
            dec_ep = int(float(ev.get("decision_epoch") or _parse_epoch(ev.get("decision_time_utc")) or 0))
            if not ev_id or not setup or not base_sym or dec_ep <= 0:
                continue
            stats["spool_events_seen"] += 1
            dkey = f"{setup}|{base_sym}|{dec_ep}"
            is_already = ev_id in already_consumed or ev_id in seen_event_ids_in_pass
            seen_event_ids_in_pass.add(ev_id)

            bucket = index.setdefault((setup, base_sym, dec_ep), {})
            ident = ev.get("identities") if isinstance(ev.get("identities"), dict) else {}
            if ev_kind == "DECISION_CAPTURED":
                if is_already:
                    stats["spool_events_duplicate_skipped"] += 1
                else:
                    bucket.setdefault("_pending_decision_events", []).append((ev_id, ev_kind, dkey))
                prev_disp = str(bucket.get("disposition") or "")
                new_disp = str(ev.get("disposition") or "")
                if not prev_disp or new_disp == "PROSPECTIVE_ELIGIBLE_AT_DECISION":
                    bucket["disposition"] = new_disp
                    bucket["engine_id"] = str(ev.get("engine_id") or "")
                    bucket["strategy"] = str(ev.get("strategy") or "")
                    bucket["block_reason"] = str(ev.get("block_reason") or "")
                    bucket["event_emitted_at_utc"] = ev.get("event_emitted_at_utc")
                    bucket["spool_persisted_at_utc"] = ev.get("spool_persisted_at_utc")
                    bucket["input_snapshot_sha256"] = ev.get("input_snapshot_sha256")
                    bucket["input_snapshot"] = ev.get("input_snapshot")
                    for ik in ("decision_id", "opportunity_id", "intent_id", "reservation_id", "client_order_id"):
                        if ident.get(ik):
                            bucket[ik] = str(ident[ik])
            elif ev_kind == "ORDER_LIFECYCLE":
                if is_already:
                    stats["spool_events_duplicate_skipped"] += 1
                else:
                    with ledger_conn:
                        stage_spool_order_event(ledger_conn, ev, decision_key=dkey, commit=False)
                        if mark_spool_event_consumed(ledger_conn, ev_id, ev_kind, dkey, commit=False):
                            stats["spool_events_newly_consumed"] += 1
                            already_consumed.add(ev_id)
                bucket["order_outcome"] = str(ev.get("disposition") or "")
                if ev.get("order_submitted_at_utc"):
                    bucket["order_submitted_at_utc"] = str(ev["order_submitted_at_utc"])
                if ev.get("order_filled_at_utc"):
                    bucket["order_filled_at_utc"] = str(ev["order_filled_at_utc"])
                for ik in ("decision_id", "opportunity_id", "intent_id", "client_order_id", "exchange_order_id", "mystic_trade_id"):
                    if ident.get(ik):
                        bucket[ik] = str(ident[ik])
            elif is_already:
                stats["spool_events_duplicate_skipped"] += 1
    return index, stats


def _order_timing_near_decision(
    conn: sqlite3.Connection,
    engine_id: str,
    base_sym: str,
    decision_ts: float,
    captured_ts: float,
    *,
    provenance: str = "PROSPECTIVE_ELIGIBLE_AT_DECISION",
    spool_entry: dict[str, Any] | None = None,
) -> tuple[str, str, str | None, str | None]:
    """Audit order submission/fill timestamps strictly on or after ``decision_ts`` vs forecast calculation timestamp."""
    emitted_iso = str(spool_entry["event_emitted_at_utc"]) if (spool_entry and spool_entry.get("event_emitted_at_utc")) else None
    forecast_iso = _iso_utc(captured_ts)
    if str(provenance or "").startswith("PROSPECTIVE_BLOCKED_"):
        cap_cls, fc_cls = classify_forecast_timing(
            forecast_calculated_at_utc=forecast_iso,
            event_emitted_at_utc=emitted_iso,
            order_submitted_at_utc=None,
            order_filled_at_utc=None,
            execution_provenance=provenance,
        )
        return cap_cls, fc_cls, None, None
    _ensure_ts_udf(conn)
    variants = (f"{base_sym}/USDT", f"{base_sym}-USDT", f"{base_sym}USDT")
    hi_ep = float(decision_ts) + 65.0
    order_sub_iso: str | None = str(spool_entry["order_submitted_at_utc"]) if (spool_entry and spool_entry.get("order_submitted_at_utc")) else None
    order_fill_iso: str | None = str(spool_entry["order_filled_at_utc"]) if (spool_entry and spool_entry.get("order_filled_at_utc")) else None
    live_clause = _paper_trades_live_clause(conn)
    try:
        pref_tid = str(spool_entry.get("mystic_trade_id") or "") if spool_entry else ""
        buy = None
        if pref_tid:
            buy = conn.execute(
                "SELECT trade_id, timestamp FROM paper_trades WHERE side='BUY' AND trade_id=? LIMIT 1",
                (pref_tid,),
            ).fetchone()
        if buy is None:
            buy = conn.execute(
                f"""
                SELECT trade_id, timestamp
                FROM paper_trades
                WHERE side='BUY' AND UPPER(COALESCE(engine_id,''))=?
                  AND symbol IN (?,?,?)
                  AND mystic_ts_epoch(timestamp) >= ?
                  AND mystic_ts_epoch(timestamp) <= ?{live_clause}
                ORDER BY mystic_ts_epoch(timestamp) ASC, rowid ASC
                LIMIT 1
                """,
                (engine_id, *variants, float(decision_ts) - 1e-6, hi_ep),
            ).fetchone()
        if buy is not None:
            tid = str(buy["trade_id"] or "")
            pt_ep = _parse_epoch(buy["timestamp"])
            if pt_ep > 0.0 and not order_fill_iso:
                order_fill_iso = _iso_utc(pt_ep)
            cols = {r[1] for r in conn.execute("PRAGMA table_info(live_exchange_fills)")}
            if cols and tid:
                lf = conn.execute(
                    "SELECT event_ts_submitted, event_ts_exchange FROM live_exchange_fills WHERE mystic_trade_id=? LIMIT 1",
                    (tid,),
                ).fetchone()
                if lf is not None:
                    sub_ep = _parse_epoch(lf["event_ts_submitted"])
                    ex_ep = _parse_epoch(lf["event_ts_exchange"])
                    if sub_ep > 0.0:
                        order_sub_iso = _iso_utc(sub_ep)
                    if ex_ep > 0.0:
                        order_fill_iso = _iso_utc(ex_ep)
    except sqlite3.Error:
        pass

    cap_cls, fc_cls = classify_forecast_timing(
        forecast_calculated_at_utc=forecast_iso,
        event_emitted_at_utc=emitted_iso,
        order_submitted_at_utc=order_sub_iso,
        order_filled_at_utc=order_fill_iso,
        execution_provenance=provenance,
    )
    return cap_cls, fc_cls, order_sub_iso, order_fill_iso


def _predict_signal(
    models: dict[str, FrozenStrategyModels],
    strategy: str,
    feats: dict[str, float],
) -> dict[str, float]:
    vec = np.array([float(feats[f]) for f in FEATURES], dtype=float)
    bundle = models.get(strategy)
    if bundle is None:
        return {
            "predicted_net": STRATEGY_FIXED_FORECAST[strategy],
            "predicted_gross": STRATEGY_FIXED_FORECAST[strategy] + BASELINE_COST,
            "p_converge": 0.5,
            "p_reversal": 0.5,
            "p_persist": 0.5,
            "p_positive_net": 0.5,
            "predicted_mae": 0.005,
        }
    raw = {t: _ridge_predict_one(bundle.heads[t], vec) for t in TARGETS}
    return {
        "predicted_net": float(raw["net"]),
        "predicted_gross": float(raw["gross"]),
        "p_converge": float(min(0.999, max(0.001, raw["converge"]))),
        "p_reversal": float(min(0.999, max(0.001, raw["reversal"]))),
        "p_persist": float(min(0.999, max(0.001, raw["persist_y"]))),
        "p_positive_net": float(min(0.999, max(0.001, raw["net_pos"]))),
        "predicted_mae": float(max(0.0, raw["mae"])),
    }


def reproduce_frozen_forecast_from_snapshot(
    snapshot_or_event: dict[str, Any],
    *,
    strategy: str | None = None,
    models: dict[str, FrozenStrategyModels] | None = None,
    weights_path: str | Path = DEFAULT_WEIGHTS_PATH,
    trading_db_path: str | Path | None = None,
) -> dict[str, float]:
    """Reproduce ``research_ridge_continuous_v1`` forecast strictly from an emitted ``input_snapshot``.

    Requires zero trading-DB OHLCV queries when ``frozen_features`` are present in the immutable snapshot.
    """
    if "input_snapshot" in snapshot_or_event and isinstance(snapshot_or_event["input_snapshot"], dict):
        snap = snapshot_or_event["input_snapshot"]
        eff_strategy = str(strategy or snapshot_or_event.get("strategy") or SETUP_TO_STRATEGY.get(str(snapshot_or_event.get("setup") or ""), ""))
    else:
        snap = snapshot_or_event
        eff_strategy = str(strategy or "")
    if not eff_strategy:
        raise ValueError("strategy is required to reproduce frozen forecast")
    raw_feats = snap.get("frozen_features")
    if not isinstance(raw_feats, dict) or any(f not in raw_feats for f in FEATURES):
        raise ValueError("input_snapshot does not contain complete frozen_features")
    feats = {f: float(raw_feats[f]) for f in FEATURES}
    active_models = models
    if active_models is None:
        wp = assert_research_path(Path(weights_path))
        if wp.exists():
            active_models = load_or_fit_frozen_models(
                trading_db_path or Path("/nonexistent_ro_db"),
                weights_path=wp,
                allow_fit_if_missing=False,
            )
        elif trading_db_path is not None:
            active_models = fit_frozen_models(trading_db_path)
        else:
            active_models = {}
    return _predict_signal(active_models, eff_strategy, feats)


def _strategy_to_engine_and_horizon(strategy: str) -> tuple[str, int, float]:
    if strategy == "DAY":
        return "DAY_V2", int(DAY_LEAD_LAG_MAX_HOLD_MIN), float(DAY_LEAD_LAG_CATASTROPHIC_PCT)
    return "SCALP_V2", int(SCALP_VERIFIED_MAX_HOLD_MIN), float(SCALP_VERIFIED_CATASTROPHIC_PCT)


def _match_live_execution(
    conn: sqlite3.Connection,
    engine_id: str,
    base_sym: str,
    decision_epoch: float,
    now_ts: float,
    *,
    claimed_trade_ids: set[str] | None = None,
) -> tuple[str, dict[str, Any] | None]:
    """Match actual live execution strictly on or after ``decision_epoch`` without double-counting."""
    _ensure_ts_udf(conn)
    variants = (f"{base_sym}/USDT", f"{base_sym}-USDT", f"{base_sym}USDT")
    hi_ep = float(decision_epoch) + 65.0
    live_clause = _paper_trades_live_clause(conn)
    claimed = claimed_trade_ids or set()
    try:
        cols = {r[1] for r in conn.execute("PRAGMA table_info(paper_trades)")}
        sel_diag = "diagnostics_json" if "diagnostics_json" in cols else "NULL AS diagnostics_json"
        sel_exit = "exit_reason" if "exit_reason" in cols else "NULL AS exit_reason"
        sel_oid = "order_id" if "order_id" in cols else "NULL AS order_id"
        buys = conn.execute(
            f"""
            SELECT trade_id, timestamp, quantity, price, fees_paid, {sel_diag}, {sel_oid}
            FROM paper_trades
            WHERE side='BUY' AND UPPER(COALESCE(engine_id,''))=?
              AND symbol IN (?,?,?)
              AND mystic_ts_epoch(timestamp) >= ?
              AND mystic_ts_epoch(timestamp) <= ?{live_clause}
            ORDER BY mystic_ts_epoch(timestamp) ASC, rowid ASC
            LIMIT 10
            """,
            (engine_id, *variants, float(decision_epoch) - 1e-6, hi_ep),
        ).fetchall()
    except sqlite3.Error:
        return "NONE", None
    buy = None
    buy_tid = ""
    buy_oid = ""
    buy_ts = 0.0
    for cand in buys:
        c_tid = str(cand["trade_id"] or "")
        c_ts = _parse_epoch(cand["timestamp"])
        if c_ts < (decision_epoch - 1e-6):
            continue
        if c_tid and c_tid in claimed:
            continue
        buy = cand
        buy_tid = c_tid
        buy_oid = str(cand["order_id"] or "")
        buy_ts = c_ts
        break
    if buy is None:
        return "NONE", None
    buy_px = float(buy["price"] or 0.0)
    buy_qty = float(buy["quantity"] or 0.0)
    buy_fee = float(buy["fees_paid"] or 0.0)
    if buy_px <= 0.0 or buy_qty <= 0.0:
        return "NONE", None
    partial_flag = 0
    raw_diag = buy["diagnostics_json"]
    if raw_diag and ("partial" in str(raw_diag).lower() or "incomplete" in str(raw_diag).lower()):
        partial_flag = 1

    ord_sub_iso: str | None = None
    ord_fill_iso: str | None = _iso_utc(buy_ts) if buy_ts > 0.0 else None
    try:
        lf_cols = {r[1] for r in conn.execute("PRAGMA table_info(live_exchange_fills)")}
        if lf_cols and buy_tid:
            lf = conn.execute(
                "SELECT event_ts_submitted, event_ts_exchange FROM live_exchange_fills WHERE mystic_trade_id=? LIMIT 1",
                (buy_tid,),
            ).fetchone()
            if lf is not None:
                s_ep = _parse_epoch(lf["event_ts_submitted"])
                e_ep = _parse_epoch(lf["event_ts_exchange"])
                if s_ep > 0.0:
                    ord_sub_iso = _iso_utc(s_ep)
                if e_ep > 0.0:
                    ord_fill_iso = _iso_utc(e_ep)
    except sqlite3.Error:
        pass

    has_entry_ts_col = "entry_timestamp" in cols
    if has_entry_ts_col:
        sells = conn.execute(
            f"""
            SELECT trade_id, timestamp, quantity, price, fees_paid, pnl_usd_net, {sel_exit}, {sel_oid}
            FROM paper_trades
            WHERE side='SELL' AND UPPER(COALESCE(engine_id,''))=?
              AND symbol IN (?,?,?)
              AND timestamp>?{live_clause}
              AND (trade_id=? OR entry_timestamp=? OR entry_timestamp IS NULL)
            ORDER BY CASE WHEN trade_id=? OR entry_timestamp=? THEN 0 ELSE 1 END, timestamp ASC
            LIMIT 1
            """,
            (engine_id, *variants, str(buy["timestamp"]), buy_tid, str(buy["timestamp"]), buy_tid, str(buy["timestamp"])),
        ).fetchall()
    else:
        sells = conn.execute(
            f"""
            SELECT trade_id, timestamp, quantity, price, fees_paid, pnl_usd_net, {sel_exit}, {sel_oid}
            FROM paper_trades
            WHERE side='SELL' AND UPPER(COALESCE(engine_id,''))=?
              AND symbol IN (?,?,?)
              AND timestamp>?{live_clause}
            ORDER BY timestamp ASC
            LIMIT 1
            """,
            (engine_id, *variants, str(buy["timestamp"])),
        ).fetchall()
    if not sells:
        return "OPEN_LIVE_POSITION", {"buy_trade_id": buy_tid}
    sell = sells[0]
    sell_tid = str(sell["trade_id"] or "")
    sell_oid = str(sell["order_id"] or "")
    if sell_tid and sell_tid in claimed:
        return "NONE", None
    sell_ts = _parse_epoch(sell["timestamp"])
    if sell_ts <= 0.0 or sell_ts > now_ts:
        return "OPEN_LIVE_POSITION", {"buy_trade_id": buy_tid}
    sell_px = float(sell["price"] or 0.0)
    sell_qty = float(sell["quantity"] or 0.0)
    sell_fee = float(sell["fees_paid"] or 0.0)
    dust_qty = max(0.0, buy_qty - sell_qty)
    sold_notional = sell_qty * buy_px if sell_qty > 0.0 else buy_qty * buy_px
    gross = (sell_px / buy_px - 1.0) if buy_px > 0.0 else 0.0
    total_fees_usd = buy_fee + sell_fee
    gross_usd = (sell_px - buy_px) * sell_qty
    pnl_usd = sell["pnl_usd_net"]
    realized_usd: float
    if pnl_usd is not None and sold_notional > 0.0:
        cand_usd = float(pnl_usd)
        # Guard against any historical row where gross PnL was stored into pnl_usd_net despite positive fees
        if total_fees_usd > 1e-6 and abs(cand_usd - gross_usd) <= 1e-6:
            realized_usd = gross_usd - total_fees_usd
        else:
            realized_usd = cand_usd
        net = realized_usd / sold_notional
    else:
        net = gross - (total_fees_usd / sold_notional if sold_notional > 0.0 else BASELINE_COST)
        realized_usd = net * sold_notional
    total_eq_usd: float | None = None
    try:
        eq_row = conn.execute("SELECT total_equity FROM portfolio_engine_ledger WHERE id=1").fetchone()
        if eq_row is not None and eq_row[0] is not None and float(eq_row[0]) > 0.0:
            total_eq_usd = float(eq_row[0])
    except sqlite3.Error:
        total_eq_usd = None
    return (
        "CLOSED_LIVE_TRADE",
        {
            "buy_ts": buy_ts,
            "sell_ts": sell_ts,
            "buy_px": buy_px,
            "sold_notional": float(sold_notional),
            "pnl_usd": float(realized_usd),
            "account_equity_usd": total_eq_usd,
            "gross": float(gross),
            "net": float(net),
            "fees_usd": float(total_fees_usd),
            "dust_qty": float(dust_qty),
            "partial_fill": int(partial_flag),
            "exit_reason": str(sell["exit_reason"] or "LIVE_SELL"),
            "trade_id": str(sell_tid or buy_tid or ""),
            "buy_trade_id": buy_tid,
            "sell_trade_id": sell_tid,
            "buy_order_id": buy_oid or None,
            "sell_order_id": sell_oid or None,
            "order_submitted_at_utc": ord_sub_iso,
            "order_filled_at_utc": ord_fill_iso,
            "outcome_time_utc": _iso_utc(sell_ts),
        },
    )


def _resolve_pending_rows(
    trading_conn: sqlite3.Connection,
    ledger_conn: sqlite3.Connection,
    now_ts: float,
) -> tuple[int, str | None]:
    pending = ledger_conn.execute("SELECT * FROM research_predictions WHERE outcome_status='PENDING' ORDER BY decision_time_utc ASC").fetchall()
    if not pending:
        return 0, None
    claimed_trade_ids: set[str] = set()
    for r in ledger_conn.execute(
        """
        SELECT p.resolved_trade_id, p.resolved_buy_trade_id
        FROM research_predictions p
        WHERE p.resolved_execution_provenance = 'LIVE_EXECUTED'
          AND NOT EXISTS (
              SELECT 1 FROM prediction_attribution_corrections c
              WHERE c.prediction_id = p.prediction_id
                AND c.invalidates_live_execution = 1
          )
        """
    ).fetchall():
        if r[0]:
            claimed_trade_ids.add(str(r[0]))
        if r[1]:
            claimed_trade_ids.add(str(r[1]))
    earliest_decision = min(_parse_epoch(r["decision_time_utc"]) for r in pending)
    bars = _load_bars(trading_conn, since_epoch=max(0.0, earliest_decision - 3600.0), until_epoch=now_ts)
    btc = bars.get("BTC", {})
    resolved_count = 0
    last_res_utc: str | None = None

    for row in pending:
        strategy = str(row["strategy"])
        base_sym = str(row["symbol"]).replace("/USDT", "").replace("-USDT", "").replace("USDT", "")
        decision_epoch = _parse_epoch(row["decision_time_utc"])
        engine_id, horizon_min, stop_pct = _strategy_to_engine_and_horizon(strategy)
        prov_at_dec = str(row["execution_provenance"] or "")
        if prov_at_dec.startswith("PROSPECTIVE_BLOCKED_"):
            live_state, live_info = "NONE", None
        else:
            live_state, live_info = _match_live_execution(
                trading_conn,
                engine_id,
                base_sym,
                decision_epoch,
                now_ts,
                claimed_trade_ids=claimed_trade_ids,
            )
        if live_state == "OPEN_LIVE_POSITION":
            if live_info and live_info.get("buy_trade_id"):
                claimed_trade_ids.add(str(live_info["buy_trade_id"]))
            continue

        book = bars.get(base_sym, {})
        if live_state == "CLOSED_LIVE_TRADE" and live_info is not None:
            for cid in (live_info.get("trade_id"), live_info.get("buy_trade_id"), live_info.get("sell_trade_id")):
                if cid:
                    claimed_trade_ids.add(str(cid))
            buy_ts = float(live_info["buy_ts"])
            sell_ts = float(live_info["sell_ts"])
            entry_min = int(buy_ts // 60) * 60
            end_min = int(sell_ts // 60) * 60
            # Strictly exclude the entry candle (which can include pre-entry prints)
            # and the exit candle (which can include post-exit prints).
            first_interior_min = (int(buy_ts) // 60 + 1) * 60
            last_interior_open = (int(sell_ts) // 60) * 60 - 60
            entry_px = float(live_info["buy_px"])
            gross = float(live_info["gross"])
            net = float(live_info["net"])
            sell_fav = max(0.0, gross)
            sell_adv = max(0.0, -gross)
            hold_min = max(0.01, (sell_ts - buy_ts) / 60.0)
            sold_notional = max(1e-9, float(live_info.get("sold_notional") or entry_px))
            fee_pct = float(live_info["fees_usd"]) / sold_notional if sold_notional > 0 else BASELINE_COST
            interior_mfe = 0.0
            interior_mae = 0.0
            mae_min: float | None = 0.0 if sell_adv <= 1e-12 else hold_min
            first_pos_min: float | None = None
            if first_interior_min <= last_interior_open:
                for m in range(first_interior_min, last_interior_open + 60, 60):
                    b = book.get(m)
                    if b is not None and entry_px > 0.0:
                        fav = max(0.0, (b[1] - entry_px) / entry_px)
                        adv = max(0.0, (entry_px - b[2]) / entry_px)
                        interior_mfe = max(interior_mfe, fav)
                        if adv > interior_mae:
                            interior_mae = adv
                            mae_min = None  # coarse 1m OHLCV bar; do not fabricate sub-minute timestamp
                        if first_pos_min is None and (b[3] / entry_px - 1.0 - fee_pct) > 0.0:
                            first_pos_min = max(0.0, (float(m + 60) - buy_ts) / 60.0)
            if first_pos_min is None and net > 0.0:
                first_pos_min = hold_min

            mfe = max(sell_fav, interior_mfe)
            mae = max(sell_adv, interior_mae)
            mfe_min_out: float | None = None
            mfe_timing_src = "UNAVAILABLE"

            # Check exact live excursion & timing provenance recorded by portfolio_engine at close
            cand_tids = [t for t in (str(live_info.get("buy_trade_id") or ""), str(live_info.get("trade_id") or "")) if t]
            if cand_tids:
                try:
                    tlo_cols = {r[1] for r in trading_conn.execute("PRAGMA table_info(trade_learning_outcomes)")}
                    if {"indicators_while_holding_json", "extra_json"}.issubset(tlo_cols):
                        ph = ",".join("?" for _ in cand_tids)
                        tlo_row = trading_conn.execute(
                            f"""
                            SELECT indicators_while_holding_json, extra_json
                            FROM trade_learning_outcomes
                            WHERE json_valid(COALESCE(extra_json,''))=1
                              AND json_extract(extra_json, '$.trade_id') IN ({ph})
                            ORDER BY id DESC LIMIT 1
                            """,
                            tuple(cand_tids),
                        ).fetchone()
                        if tlo_row is not None:
                            iwh_d = json.loads(tlo_row[0] or "{}") if tlo_row[0] else {}
                            ext_d = json.loads(tlo_row[1] or "{}") if tlo_row[1] else {}
                            if iwh_d.get("mfe_pct") is not None:
                                mfe = max(mfe, 0.0, float(iwh_d["mfe_pct"]))
                            if iwh_d.get("mae_pct") is not None:
                                mae = max(mae, abs(float(iwh_d["mae_pct"])))
                            src_val = str(ext_d.get("mfe_timing_source") or "")
                            peak_val = ext_d.get("mfe_peak_min")
                            if src_val in ("EXACT_TRADE_TAPE", "EXACT_BOOK_MARK", "ENTRY_FILL") and peak_val is not None:
                                mfe_min_out = min(hold_min, max(0.0, float(peak_val)))
                                mfe_timing_src = src_val
                            elif src_val == "APPROXIMATE_1M_CANDLE":
                                mfe_min_out = None
                                mfe_timing_src = "APPROXIMATE_1M_CANDLE"
                except (sqlite3.Error, ValueError, TypeError):
                    pass

            if mfe_min_out is None and mfe_timing_src == "UNAVAILABLE":
                if mfe <= 1e-12:
                    mfe_min_out = 0.0
                    mfe_timing_src = "ZERO_EXCURSION_AT_ENTRY"
                elif sell_fav >= mfe - 1e-12 and sell_fav > interior_mfe + 1e-12:
                    mfe_min_out = hold_min
                    mfe_timing_src = "EXACT_EXIT_FILL"
                else:
                    # Positive MFE observed only from coarse interior 1m OHLCV candles:
                    # never fabricate an exact sub-minute timestamp.
                    mfe_min_out = None
                    mfe_timing_src = "APPROXIMATE_1M_CANDLE_INTERIOR"

            be = btc.get(entry_min)
            bx = btc.get(end_min)
            btc_ret = (bx[3] / be[3] - 1.0) if (be and bx and be[3] > 0.0) else 0.0
            out_utc = str(live_info["outcome_time_utc"])
            eq_val = float(live_info["account_equity_usd"]) if (live_info.get("account_equity_usd") and float(live_info["account_equity_usd"]) > 0.0) else None
            realized_alloc = (sold_notional / eq_val) if eq_val is not None else None
            acct_ret_eq_min = float(float(live_info["pnl_usd"]) / (eq_val * hold_min)) if eq_val is not None else float((0.25 * net) / hold_min)
            resolve(
                ledger_conn,
                str(row["prediction_id"]),
                {
                    "outcome_time_utc": out_utc,
                    "realized_net": net,
                    "realized_gross": gross,
                    "realized_converge": 1 if gross > btc_ret else 0,
                    "realized_reversal": 1 if btc_ret < 0.0 else 0,
                    "realized_mae": float(mae),
                    "realized_btc_return": float(btc_ret),
                    "resolved_execution_provenance": "LIVE_EXECUTED",
                    "resolved_trade_id": str(live_info["trade_id"]),
                    "resolved_buy_trade_id": live_info.get("buy_trade_id") or None,
                    "resolved_buy_order_id": live_info.get("buy_order_id"),
                    "resolved_sell_order_id": live_info.get("sell_order_id"),
                    "resolved_order_submitted_at_utc": live_info.get("order_submitted_at_utc"),
                    "resolved_order_filled_at_utc": live_info.get("order_filled_at_utc"),
                    "resolved_exit_reason": str(live_info["exit_reason"]),
                    "resolved_fees_usd": float(live_info["fees_usd"]),
                    "resolved_dust_qty": float(live_info["dust_qty"]),
                    "resolved_partial_fill": int(live_info["partial_fill"]),
                    "realized_hold_min": float(hold_min),
                    "realized_mfe": float(mfe),
                    "realized_mfe_min": mfe_min_out,
                    "realized_mfe_timing_source": mfe_timing_src,
                    "realized_mae_min": (float(min(mae_min, hold_min)) if mae_min is not None else None),
                    "realized_first_pos_min": first_pos_min,
                    "realized_alloc_frac": realized_alloc,
                    "realized_return_per_dollar_min": float(net / hold_min),
                    "realized_usd_per_pos_min": float(float(live_info["pnl_usd"]) / hold_min),
                    "realized_account_ret_per_eq_min": acct_ret_eq_min,
                    "realized_profit_per_cap_min": acct_ret_eq_min,
                },
            )
            resolved_count += 1
            last_res_utc = out_utc
            continue

        bar_open = int(decision_epoch) - 60
        entry_t = bar_open + 60
        horizon_end_close = entry_t + horizon_min * 60 + 60
        if now_ts < horizon_end_close:
            continue
        nxt = book.get(entry_t)
        end_bar = book.get(entry_t + horizon_min * 60)
        if nxt is None or end_bar is None or nxt[0] <= 0.0:
            continue
        sim = _simulate_path(bars, base_sym, entry_t, float(nxt[0]), horizon_min, stop_pct)
        out_utc = _iso_utc(horizon_end_close)
        sim_reason = "COUNTERFACTUAL_STOP" if int(sim["exit_step"]) < horizon_min else "COUNTERFACTUAL_HORIZON"
        resolve(
            ledger_conn,
            str(row["prediction_id"]),
            {
                "outcome_time_utc": out_utc,
                "realized_net": float(sim["net"]),
                "realized_gross": float(sim["gross"]),
                "realized_converge": int(sim["converge"]),
                "realized_reversal": int(sim["reversal"]),
                "realized_mae": float(sim["mae"]),
                "realized_btc_return": float(sim["btc_hold"]),
                "resolved_execution_provenance": "UNFUNDED_COUNTERFACTUAL",
                "resolved_trade_id": None,
                "resolved_exit_reason": sim_reason,
                "resolved_fees_usd": None,
                "resolved_dust_qty": 0.0,
                "resolved_partial_fill": 0,
                "realized_hold_min": float(sim["hold_min"]),
                "realized_mfe": float(sim["mfe"]),
                "realized_mfe_min": float(sim["mfe_min"]),
                "realized_mfe_timing_source": "COUNTERFACTUAL_1M_BAR_INDEX",
                "realized_mae_min": float(sim["mae_min"]),
                "realized_first_pos_min": sim["first_pos_min"],
                "realized_alloc_frac": 0.25,
                "realized_return_per_dollar_min": float(sim["return_per_dollar_min"]),
                "realized_usd_per_pos_min": None,
                "realized_account_ret_per_eq_min": float(sim["profit_per_cap_min"]),
                "realized_profit_per_cap_min": float(sim["profit_per_cap_min"]),
            },
        )
        resolved_count += 1
        last_res_utc = out_utc

    return resolved_count, last_res_utc


def _candidate_decision_closes(
    trading_conn: sqlite3.Connection,
    moment: float,
    *,
    scan_bars: int = RECENT_SCAN_BARS,
) -> list[float]:
    """Identify up to ``scan_bars`` closed BTC 1m boundaries ``<= moment``."""
    _ensure_ts_udf(trading_conn)
    n_bars = max(1, int(scan_bars))
    lookback = max(600.0, float(n_bars + 4) * 60.0)
    lo_ep = max(0.0, float(moment) - lookback)
    hi_open_ep = float(moment) - 60.0
    opens: list[int] = []
    for (ts,) in trading_conn.execute(
        """
        SELECT ts FROM feature_ohlcv
        WHERE symbol='BTC-USDT' AND interval='1m'
          AND mystic_ts_epoch(ts) >= ?
          AND mystic_ts_epoch(ts) <= ?
        ORDER BY mystic_ts_epoch(ts) DESC
        LIMIT ?
        """,
        (lo_ep, hi_open_ep, n_bars + 2),
    ):
        ep = int(_parse_epoch(ts))
        if ep > 0 and (ep + 60) <= moment:
            opens.append(ep)
    if not opens:
        return [moment]
    return [float(op + 60) for op in sorted(set(opens))[-n_bars:]]


def write_health_snapshot(
    health_path: str | Path,
    payload: dict[str, Any],
) -> None:
    target = assert_research_path(Path(health_path))
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, sort_keys=True))
    tmp.replace(target)


def run_collection_cycle(
    *,
    trading_db_path: str | Path,
    ledger_path: str | Path = DEFAULT_PATH,
    health_path: str | Path | None = DEFAULT_HEALTH_PATH,
    derivatives_db_path: str | Path = DEFAULT_DERIVATIVES_DB,
    spool_dir: str | Path | None = None,
    spool_health_path: str | Path | None = None,
    now_ts: float | None = None,
    models: dict[str, FrozenStrategyModels] | None = None,
    recent_scan_bars: int = RECENT_SCAN_BARS,
) -> dict[str, Any]:
    """Execute one strictly causal prospective capture + resolution pass."""
    moment = float(now_ts if now_ts is not None else time.time())
    ledger_target = assert_research_path(Path(ledger_path))
    if Path(trading_db_path).expanduser().resolve() == ledger_target:
        raise ValueError("ledger_path must differ from trading_db_path")

    eff_spool_dir: Path | str | None = spool_dir
    eff_spool_health: Path | str | None = spool_health_path
    if eff_spool_dir is None and ledger_target == assert_research_path(DEFAULT_PATH):
        eff_spool_dir = DEFAULT_SPOOL_DIR
    if eff_spool_health is None and ledger_target == assert_research_path(DEFAULT_PATH):
        eff_spool_health = DEFAULT_SPOOL_HEALTH_PATH

    active_models = models if models is not None else fit_frozen_models(trading_db_path)
    trading_conn = _open_trading_ro(trading_db_path)
    ledger_conn = ledger_connect(ledger_target)
    inserted = duplicate = skipped_expired = 0
    seen_signals = 0
    try:
        spool_index, spool_stats = _consume_spool_index(ledger_conn, eff_spool_dir, eff_spool_health)
        eval_close_set = set(_candidate_decision_closes(trading_conn, moment, scan_bars=recent_scan_bars))
        for (_sp_setup, _sp_base, sp_dec_ep), sp_bkt in spool_index.items():
            if sp_bkt.get("_pending_decision_events"):
                eval_close_set.add(float(sp_dec_ep))
        eval_closes = sorted(eval_close_set)
        seen_keys: set[tuple[str, str, int]] = set()
        all_sigs: list[VerifiedAlphaSignal] = []
        for close_ts in eval_closes:
            for sig in (
                *evaluate_day_verified_signals(str(trading_db_path), now_ts=close_ts),
                *evaluate_scalp_verified_signals(str(trading_db_path), now_ts=close_ts),
            ):
                key = (sig.setup, sig.symbol, int(sig.bar_close_ts))
                if key not in seen_keys:
                    seen_keys.add(key)
                    all_sigs.append(sig)
        # Recover any unconsumed DECISION_CAPTURED spool event whose snapshot carries frozen_features
        # even if recent OHLCV scan did not emit it (e.g. after a collector restart).
        for (sp_setup, sp_base, sp_dec_ep), sp_bkt in sorted(spool_index.items(), key=lambda kv: kv[0][2]):
            if not sp_bkt.get("_pending_decision_events"):
                continue
            sym_usdt = f"{sp_base}USDT"
            key = (sp_setup, sym_usdt, int(sp_dec_ep))
            if key in seen_keys:
                continue
            snap = sp_bkt.get("input_snapshot") if isinstance(sp_bkt.get("input_snapshot"), dict) else {}
            sp_eng = str(sp_bkt.get("engine_id") or ("DAY_V2" if sp_setup == DAY_VERIFIED_LEAD_LAG_SETUP else "SCALP_V2"))
            seen_keys.add(key)
            all_sigs.append(
                VerifiedAlphaSignal(
                    engine_id=sp_eng,
                    symbol=sym_usdt,
                    setup=sp_setup,
                    score=float(snap.get("signal_score") or 0.0),
                    bar_open_ts=int(snap.get("signal_bar_open_ts") or (sp_dec_ep - 60)),
                    bar_close_ts=int(sp_dec_ep),
                    close_price=float(snap.get("close_price") or 0.0),
                    atr_15m=float(snap.get("atr_15m") or 0.0),
                    detail=str(snap.get("detail") or ""),
                    opportunity_id=str(sp_bkt.get("opportunity_id") or f"{sp_eng}_{sym_usdt}_{sp_dec_ep}"),
                    frozen_features=(dict(snap["frozen_features"]) if isinstance(snap.get("frozen_features"), dict) else None),
                )
            )
        seen_signals = len(all_sigs)

        for sig in all_sigs:
            strategy = SETUP_TO_STRATEGY.get(sig.setup)
            if strategy is None:
                continue
            horizon_sec = STRATEGY_HORIZON_MIN[sig.setup] * 60
            decision_ts = float(sig.bar_close_ts)
            base_sym = sig.symbol[:-4] if sig.symbol.endswith("USDT") else sig.symbol
            spool_entry = spool_index.get((sig.setup, base_sym, int(decision_ts)))
            pending_dec_evs: list[tuple[str, str, str]] = list((spool_entry or {}).get("_pending_decision_events") or [])
            if moment >= (decision_ts + horizon_sec) and not pending_dec_evs:
                skipped_expired += 1
                continue
            # Strictly load bars closed at or before sig.bar_open_ts (no post-decision bars!)
            bars_asof = _load_bars(
                trading_conn,
                since_epoch=max(0.0, decision_ts - 5400.0),
                until_epoch=float(sig.bar_open_ts),
            )
            feats = _extract_feature_dict(bars_asof, base_sym, int(sig.bar_open_ts))
            if feats is None and spool_entry and isinstance(spool_entry.get("input_snapshot"), dict):
                raw_ff = spool_entry["input_snapshot"].get("frozen_features")
                if isinstance(raw_ff, dict) and all(f in raw_ff for f in FEATURES):
                    feats = {f: float(raw_ff[f]) for f in FEATURES}
            if feats is None and isinstance(sig.frozen_features, dict) and all(f in sig.frozen_features for f in FEATURES):
                feats = {f: float(sig.frozen_features[f]) for f in FEATURES}
            if feats is None:
                continue
            spool_entry = spool_index.get((sig.setup, base_sym, int(decision_ts)))
            flow_avail, flow_meta = _closed_flow_provenance(trading_conn, decision_ts)
            forecast_calc_ep = float(now_ts if now_ts is not None else time.time())
            preds = _predict_signal(active_models, strategy, feats)
            forecast_calc_iso = _iso_utc(forecast_calc_ep)
            symbol_slash = f"{base_sym}/USDT"
            ewma_net = _adaptive_ewma_net_asof(trading_conn, sig.engine_id, sig.setup, symbol_slash, decision_ts)
            prov = str(spool_entry["disposition"]) if (spool_entry and spool_entry.get("disposition")) else _provisional_provenance_asof(trading_conn, str(trading_db_path), sig, decision_ts)
            timing_cls, fc_timing_cls, ord_sub_utc, ord_fill_utc = _order_timing_near_decision(
                trading_conn,
                sig.engine_id,
                base_sym,
                decision_ts,
                forecast_calc_ep,
                provenance=prov,
                spool_entry=spool_entry,
            )
            submit_iso = _iso_utc(float(now_ts if now_ts is not None else time.time()))
            decision_iso = _iso_utc(decision_ts)
            capture_latency = max(0.0, forecast_calc_ep - decision_ts)
            emitted_utc = str(spool_entry["event_emitted_at_utc"]) if (spool_entry and spool_entry.get("event_emitted_at_utc")) else None
            persisted_utc = str(spool_entry["spool_persisted_at_utc"]) if (spool_entry and spool_entry.get("spool_persisted_at_utc")) else None
            asof_parts = [
                f"signal_bar_open={_iso_utc(sig.bar_open_ts)}",
                f"signal_bar_close={decision_iso}",
                f"event_emitted_at={emitted_utc or 'NOT_EMITTED'}",
                f"spool_persisted_at={persisted_utc or 'NOT_SPOOLED'}",
                f"forecast_calculated_at={forecast_calc_iso}",
                f"captured_at={submit_iso}",
                f"capture_latency_s={capture_latency:.3f}",
            ]
            if flow_meta:
                asof_parts.append(f"btc_flow_open={flow_meta['btc_flow_bar_open_utc']}")
                asof_parts.append(f"btc_flow_close={flow_meta['btc_flow_bar_close_utc']}")
                asof_parts.append(f"btc_flow_first_available={flow_meta['btc_flow_first_available_at_utc'] or 'UNVERIFIED'}")
                asof_parts.append(f"btc_flow_first_finalized={flow_meta['btc_flow_first_finalized_at_utc'] or 'UNFINALIZED'}")
            horizon_min = float(STRATEGY_HORIZON_MIN[sig.setup])
            pos_ret_per_dollar_min = float(preds["predicted_net"]) / horizon_min
            alloc_ctx = _decision_capital_allocation_asof(trading_conn, sig, decision_ts, prov)
            slot_alloc_frac = float(alloc_ctx["assumed_slot_alloc_frac"] or 0.25)
            acct_ret_per_eq_min = (slot_alloc_frac * float(preds["predicted_net"])) / horizon_min
            actual_alloc_frac = alloc_ctx["actual_decision_alloc_frac"]
            actual_acct_ret_per_eq_min = (float(actual_alloc_frac) * float(preds["predicted_net"])) / horizon_min if actual_alloc_frac is not None else None
            turnover_score = pos_ret_per_dollar_min
            risk_turnover_score = turnover_score / max(float(preds["predicted_mae"]), 1e-6)
            btc_ws_flow = causal_ws_flow_asof(decision_ts, derivatives_db_path=derivatives_db_path, coin="BTC")
            fol_ws_flow = causal_ws_flow_asof(decision_ts, derivatives_db_path=derivatives_db_path, coin=base_sym)
            asof_parts.append(f"hl_ws_btc_avail={btc_ws_flow.get('availability', 'ABSENT')}")
            asof_parts.append(f"hl_ws_btc_first_finalized={btc_ws_flow.get('first_finalized_available_at_utc') or 'UNFINALIZED'}")
            asof_parts.append(f"hl_ws_fol_avail={fol_ws_flow.get('availability', 'ABSENT')}")
            asof_parts.append(f"hl_ws_fol_first_finalized={fol_ws_flow.get('first_finalized_available_at_utc') or 'UNFINALIZED'}")
            deriv_ctx = {
                "btc": causal_derivatives_asof(decision_ts, derivatives_db_path=derivatives_db_path, coin="BTC"),
                "follower": causal_derivatives_asof(decision_ts, derivatives_db_path=derivatives_db_path, coin=base_sym),
                "btc_ws_continuous_flow": btc_ws_flow,
                "follower_ws_continuous_flow": fol_ws_flow,
            }
            feature_record = {
                "setup": sig.setup,
                "engine_id": sig.engine_id,
                "signal_score": float(sig.score),
                "close_price": float(sig.close_price),
                "atr_15m": float(sig.atr_15m),
                "detail": sig.detail,
                "predicted_hold_min": horizon_min,
                "slot_alloc_frac": slot_alloc_frac,
                "assumed_slot_alloc_frac": slot_alloc_frac,
                "assumed_account_return_per_eq_min": acct_ret_per_eq_min,
                "decision_equity_usd": alloc_ctx["decision_equity_usd"],
                "decision_sleeve_remaining_usd": alloc_ctx["decision_sleeve_remaining_usd"],
                "actual_decision_notional_usd": alloc_ctx["actual_decision_notional_usd"],
                "actual_decision_alloc_frac": actual_alloc_frac,
                "actual_pred_account_return_per_eq_min": actual_acct_ret_per_eq_min,
                "pos_return_per_dollar_min": pos_ret_per_dollar_min,
                "account_return_per_eq_min": acct_ret_per_eq_min,
                "unit_convention": {
                    "predicted_net": "decimal_fraction",
                    "horizon_min": "minutes",
                    "pos_return_per_dollar_min": "decimal_fraction_per_min",
                    "account_return_per_eq_min": "decimal_equity_fraction_per_min",
                },
                "turnover_score": turnover_score,
                "risk_turnover_score": risk_turnover_score,
                "ohlcv_features": feats,
                "order_flow_context": flow_meta,
                "derivatives_context": deriv_ctx,
                "spool_decision_snapshot": (
                    {
                        "input_snapshot_sha256": spool_entry.get("input_snapshot_sha256"),
                        "input_snapshot": spool_entry.get("input_snapshot"),
                        "block_reason": spool_entry.get("block_reason"),
                    }
                    if spool_entry
                    else None
                ),
            }
            orig_did = str((spool_entry or {}).get("decision_id") or sig.opportunity_id)
            opp_id = str((spool_entry or {}).get("opportunity_id") or sig.opportunity_id)
            intent_id = str((spool_entry or {}).get("intent_id") or "") or None
            client_oid = str((spool_entry or {}).get("client_order_id") or "") or None
            exch_oid = str((spool_entry or {}).get("exchange_order_id") or "") or None
            with ledger_conn:
                status = submit(
                    ledger_conn,
                    {
                        "original_decision_id": orig_did,
                        "opportunity_id": opp_id,
                        "intent_id": intent_id,
                        "client_order_id": client_oid,
                        "exchange_order_id": exch_oid,
                        "population": "PROSPECTIVE_LIVE_OBSERVATION",
                        "model_version": MODEL_VERSION,
                        "model_digest": MODEL_DIGEST,
                        "strategy": strategy,
                        "symbol": base_sym,
                        "decision_time_utc": decision_iso,
                        "event_emitted_at_utc": emitted_utc,
                        "spool_persisted_at_utc": persisted_utc,
                        "forecast_calculated_at_utc": forecast_calc_iso,
                        "submitted_at_utc": submit_iso,
                        "capture_latency_sec": capture_latency,
                        "capture_timing_class": timing_cls,
                        "forecast_timing_class": fc_timing_cls,
                        "order_submitted_at_utc": ord_sub_utc,
                        "order_filled_at_utc": ord_fill_utc,
                        "feature_asof_utc": ";".join(asof_parts),
                        "feature_availability": flow_avail,
                        "features_json": json.dumps(feature_record, sort_keys=True, separators=(",", ":")),
                        "predicted_net": preds["predicted_net"],
                        "predicted_gross": preds["predicted_gross"],
                        "p_converge": preds["p_converge"],
                        "p_reversal": preds["p_reversal"],
                        "p_persist": preds["p_persist"],
                        "p_positive_net": preds["p_positive_net"],
                        "predicted_mae": preds["predicted_mae"],
                        "fixed_forecast": STRATEGY_FIXED_FORECAST[strategy],
                        "adaptive_ewma_net": ewma_net,
                        "execution_provenance": prov,
                    },
                    commit=False,
                )
                # Transactional invariant: mark DECISION_CAPTURED spool events consumed ONLY
                # inside the same SQLite transaction after durable research_predictions exists.
                for ev_id, ev_kind, dkey in pending_dec_evs:
                    if mark_spool_event_consumed(ledger_conn, ev_id, ev_kind, dkey, commit=False):
                        spool_stats["spool_events_newly_consumed"] += 1
                if spool_entry and pending_dec_evs:
                    spool_entry["_pending_decision_events"] = []
            if status == "inserted":
                inserted += 1
            elif status == "duplicate":
                duplicate += 1

        resolved, last_res_utc = _resolve_pending_rows(trading_conn, ledger_conn, moment)
        uniq_check = verify_unique_executed_trade_attribution(ledger_conn)
        net_audit = audit_prospective_net_integrity(ledger_conn)
        now_iso = _iso_utc(moment)
        record_collector_heartbeat(
            ledger_conn,
            {
                "last_run_at_utc": now_iso,
                "last_success_at_utc": now_iso,
                "last_resolution_at_utc": last_res_utc,
                "last_status": "OK",
                "consecutive_failures": 0,
                "failure_inc": 0,
                "last_error": None,
            },
        )
        hb_row = ledger_conn.execute("SELECT * FROM collector_heartbeat WHERE id=1").fetchone()
        totals = ledger_conn.execute(
            "SELECT COUNT(*), SUM(CASE WHEN outcome_status='PENDING' THEN 1 ELSE 0 END), SUM(CASE WHEN outcome_status='RESOLVED' THEN 1 ELSE 0 END) FROM research_predictions"
        ).fetchone()
        integrity_ok = ledger_conn.execute("PRAGMA quick_check").fetchone()[0] == "ok"
    finally:
        trading_conn.close()
        ledger_conn.close()

    summary = {
        "status": "OK",
        "captured_at_utc": _iso_utc(moment),
        "signals_seen": seen_signals,
        "inserted": inserted,
        "duplicate": duplicate,
        "skipped_expired": skipped_expired,
        "resolved": resolved,
        "ledger_total": int(totals[0] or 0),
        "ledger_pending": int(totals[1] or 0),
        "ledger_resolved": int(totals[2] or 0),
        "unique_executed_trade_attribution_ok": bool(uniq_check["unique_invariant_ok"]),
        "net_integrity_ok": bool(net_audit["net_integrity_ok"]),
        "spool_telemetry": spool_stats,
        "db_integrity_ok": bool(integrity_ok),
        "db_size_bytes": ledger_target.stat().st_size if ledger_target.exists() else 0,
        "last_success_at_utc": hb_row["last_success_at_utc"] if hb_row else _iso_utc(moment),
        "last_resolution_at_utc": hb_row["last_resolution_at_utc"] if hb_row else None,
        "consecutive_failures": int(hb_row["consecutive_failures"] or 0) if hb_row else 0,
        "total_runs": int(hb_row["total_runs"] or 0) if hb_row else 1,
        "total_failures": int(hb_row["total_failures"] or 0) if hb_row else 0,
    }
    if health_path is not None:
        write_health_snapshot(health_path, summary)
    return summary


__all__ = [
    "DEFAULT_HEALTH_PATH",
    "DEFAULT_WEIGHTS_PATH",
    "FEATURES",
    "FREEZE_EPOCH",
    "FrozenStrategyModels",
    "fit_frozen_models",
    "load_or_fit_frozen_models",
    "reproduce_frozen_forecast_from_snapshot",
    "run_collection_cycle",
    "write_health_snapshot",
]
