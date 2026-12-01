"""External diagnostic collector for prospective research predictions.

Reads the trading database exclusively in read-only URI mode (`mode=ro`) and
persists predictions and resolved outcomes only to
`/home/mystic/mystic_research/prediction_ledger.db`.

Isolation invariants:
- Never imports or invokes order placement, position sizing, ranking, exits,
  portfolio engine runtime, or production learning writers.
- Never opens the trading database with write permissions.
- Fits `research_ridge_continuous_v1` exclusively on funded historical signals
  with `end_t <= FREEZE_EPOCH` (2026-11-30T17:20:00+00:00) so prospective
  observations never retrain the frozen model.
- Submits predictions only for active/recent verified signals whose outcome
  horizon has NOT yet elapsed (`now_ts < decision_ts + horizon_sec`), never
  manufacturing retrospective predictions as prospective.
- Resolves pending predictions only after actual live trade closure or full
  horizon completion, separating `LIVE_EXECUTED` from `UNFUNDED_COUNTERFACTUAL`.
"""

from __future__ import annotations

import json
import logging
import math
import sqlite3
import time
from bisect import bisect_right
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from backend.research.prospective_ledger import (
    DEFAULT_PATH,
    FROZEN_SPEC,
    MODEL_DIGEST,
    MODEL_VERSION,
    assert_research_path,
    feature_availability,
    resolve,
    submit,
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

DEFAULT_WEIGHTS_PATH = Path("/home/mystic/mystic_research/frozen_ridge_v1.json")
TARGETS: tuple[str, ...] = ("net", "gross", "converge", "reversal", "persist_y", "net_pos", "mae")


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


def _load_bars(conn: sqlite3.Connection, *, until_epoch: float | None = None) -> dict[str, dict[int, tuple[float, float, float, float, float]]]:
    out: dict[str, dict[int, tuple[float, float, float, float, float]]] = {}
    where = "WHERE symbol=? AND interval='1m'"
    params_tail: tuple[Any, ...] = ()
    if until_epoch is not None:
        cutoff_str = datetime.fromtimestamp(float(until_epoch), tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
        where += " AND ts<=?"
        params_tail = (cutoff_str,)
    for base, sym in (("BTC", "BTC-USDT"), ("ETH", "ETH-USDT"), ("SOL", "SOL-USDT"), ("XRP", "XRP-USDT")):
        book: dict[int, tuple[float, float, float, float, float]] = {}
        for ts, op, hi, lo, cl, vol in conn.execute(
            f"SELECT ts, open, high, low, close, volume FROM feature_ohlcv {where} ORDER BY ts",
            (sym, *params_tail),
        ):
            ep = int(_parse_epoch(ts))
            if ep > 0:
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
    exit_px = entry_px
    for k in range(horizon_min + 1):
        bar = book.get(entry_t + k * 60)
        if bar is None:
            continue
        mae = max(mae, (entry_px - bar[2]) / entry_px)
        if bar[2] <= entry_px * (1.0 - stop_pct):
            exit_px = entry_px * (1.0 - stop_pct)
            break
        exit_px = bar[3]
    be = btc.get(entry_t)
    bx = btc.get(entry_t + horizon_min * 60)
    btc_ret = (bx[3] / be[3] - 1.0) if be and bx and be[3] > 0.0 else 0.0
    gross = exit_px / entry_px - 1.0
    net = gross - BASELINE_COST
    return {
        "gross": float(gross),
        "net": float(net),
        "mae": float(mae),
        "btc_hold": float(btc_ret),
        "persist_y": 1 if btc_ret > 0.0 else 0,
        "converge": 1 if gross > btc_ret else 0,
        "reversal": 1 if btc_ret < 0.0 else 0,
        "net_pos": 1 if net > 0.0 else 0,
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
    """Fit frozen ridge heads strictly on funded pre-freeze non-overlapping signals."""
    conn = _open_trading_ro(trading_db_path)
    try:
        bars = _load_bars(conn, until_epoch=FREEZE_EPOCH + 7200.0)
    finally:
        conn.close()

    btc = bars.get("BTC", {})
    times = [t for t in sorted(btc) if t <= FREEZE_EPOCH]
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
                outcome = _simulate_path(bars, pos["sym"], pos["entry_t"], pos["entry_px"], horizon, stop)
                if int(outcome["end_t"]) > FREEZE_EPOCH:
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
        x = np.array([[float(r["feats"][f]) for f in FEATURES] for r in indep], dtype=float)
        heads: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        means: dict[str, float] = {}
        for target in TARGETS:
            y = np.array([float(r[target]) for r in indep], dtype=float)
            heads[target] = _ridge_fit(x, y)
            means[target] = float(y.mean())
        models[strategy] = FrozenStrategyModels(strategy=strategy, train_count=len(indep), heads=heads, means=means)
    return models


def load_or_fit_frozen_models(
    trading_db_path: str | Path,
    weights_path: str | Path = DEFAULT_WEIGHTS_PATH,
) -> dict[str, FrozenStrategyModels]:
    """Load cached frozen model weights keyed by ``MODEL_DIGEST``, or fit once and persist."""
    target = assert_research_path(Path(weights_path))
    if target.exists():
        try:
            payload = json.loads(target.read_text())
            if payload.get("model_digest") == MODEL_DIGEST and isinstance(payload.get("strategies"), dict):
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
                if loaded:
                    return loaded
        except (OSError, ValueError, KeyError, TypeError):
            logger.warning("frozen model cache unreadable; refitting", exc_info=True)

    fitted = fit_frozen_models(trading_db_path)
    if fitted:
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            serial = {
                "model_version": MODEL_VERSION,
                "model_digest": MODEL_DIGEST,
                "frozen_before_utc": FROZEN_SPEC["frozen_before_utc"],
                "strategies": {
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
                },
            }
            tmp = target.with_suffix(".tmp")
            tmp.write_text(json.dumps(serial, sort_keys=True))
            tmp.replace(target)
        except OSError:
            logger.warning("frozen model cache write skipped", exc_info=True)
    return fitted


def _load_recent_bars(conn: sqlite3.Connection, since_epoch: float) -> dict[str, dict[int, tuple[float, float, float, float, float]]]:
    cutoff = datetime.fromtimestamp(float(since_epoch), tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    out: dict[str, dict[int, tuple[float, float, float, float, float]]] = {}
    for base, sym in (("BTC", "BTC-USDT"), ("ETH", "ETH-USDT"), ("SOL", "SOL-USDT"), ("XRP", "XRP-USDT")):
        book: dict[int, tuple[float, float, float, float, float]] = {}
        for ts, op, hi, lo, cl, vol in conn.execute(
            "SELECT ts, open, high, low, close, volume FROM feature_ohlcv WHERE symbol=? AND interval='1m' AND ts>=? ORDER BY ts",
            (sym, cutoff),
        ):
            ep = int(_parse_epoch(ts))
            if ep > 0:
                book[ep] = (float(op), float(hi), float(lo), float(cl), float(vol or 0.0))
        out[base] = book
    return out


def _closed_flow_provenance(conn: sqlite3.Connection, decision_ts: float) -> tuple[str, dict[str, Any]]:
    """Inspect latest closed 15m BTC order-flow bar at or before ``decision_ts``."""
    target_max_open = int(decision_ts) - FLOW_BAR_SEC
    try:
        cols = {row[1] for row in conn.execute("PRAGMA table_info(day_order_flow_bars)")}
        if not cols:
            return "ABSENT", {}
        has_first = "first_available_at_utc" in cols
        select_first = "first_available_at_utc" if has_first else "NULL AS first_available_at_utc"
        row = conn.execute(
            f"""
            SELECT bar_open_epoch, bar_sec, imbalance, notional_imbalance, trade_count,
                   updated_at_utc, {select_first}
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
    first_avail = row["first_available_at_utc"]
    verified_before_decision = False
    if first_avail:
        fa_epoch = _parse_epoch(first_avail)
        verified_before_decision = 0.0 < fa_epoch <= decision_ts
    avail_label = feature_availability(first_avail if verified_before_decision else None, observed=True)
    meta = {
        "btc_flow_bar_open_utc": _iso_utc(bar_open),
        "btc_flow_bar_close_utc": _iso_utc(bar_close),
        "btc_flow_first_available_at_utc": first_avail,
        "btc_flow_updated_at_utc": row["updated_at_utc"],
        "btc_flow_imbalance": float(row["imbalance"]),
        "btc_flow_notional_imbalance": float(row["notional_imbalance"]),
        "btc_flow_trade_count": int(row["trade_count"]),
    }
    return avail_label, meta


def _adaptive_ewma_net(conn: sqlite3.Connection, engine_id: str, setup: str, symbol_slash: str) -> float | None:
    try:
        row = conn.execute(
            """
            SELECT ewma
            FROM adaptive_metric_state
            WHERE engine_id=? AND setup=? AND symbol=? AND metric='trade_net'
            ORDER BY updated_at DESC
            LIMIT 1
            """,
            (engine_id, setup, symbol_slash),
        ).fetchone()
    except sqlite3.Error:
        return None
    return float(row[0]) if row is not None and row[0] is not None else None


def _provisional_provenance(conn: sqlite3.Connection, sig: VerifiedAlphaSignal, now_ts: float) -> str:
    symbol_slash = f"{sig.symbol[:-4]}/USDT" if sig.symbol.endswith("USDT") else sig.symbol
    try:
        open_rows = conn.execute(
            """
            SELECT symbol, status, quantity
            FROM portfolio_engine_positions
            WHERE UPPER(COALESCE(engine_id, ''))=? AND quantity>0
            """,
            (sig.engine_id.upper(),),
        ).fetchall()
    except sqlite3.Error:
        open_rows = []
    active_syms = {str(r["symbol"]) for r in open_rows if str(r["status"] or "ACTIVE") != "DUST_PENDING"}
    if symbol_slash in active_syms:
        return "PROSPECTIVE_BLOCKED_SYMBOL_OPEN"
    if len(active_syms) >= VERIFIED_MAX_CONCURRENT_PER_ENGINE:
        return "PROSPECTIVE_BLOCKED_ENGINE_CAPACITY"
    if is_symbol_on_verified_cooldown(str(conn.execute("PRAGMA database_list").fetchone()[2]), sig.engine_id, sig.symbol, now_ts=now_ts, cooldown_sec=VERIFIED_SIGNAL_COOLDOWN_SEC):
        return "PROSPECTIVE_BLOCKED_COOLDOWN"
    return "PROSPECTIVE_ELIGIBLE_AT_DECISION"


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
) -> tuple[str, dict[str, Any] | None]:
    """Check if a live BUY occurred near ``decision_epoch`` and whether it closed."""
    variants = (f"{base_sym}/USDT", f"{base_sym}-USDT", f"{base_sym}USDT")
    lo_iso = _iso_utc(decision_epoch - 5.0)
    hi_iso = _iso_utc(decision_epoch + 180.0)
    try:
        buys = conn.execute(
            """
            SELECT trade_id, timestamp, quantity, price, fees_paid
            FROM paper_trades
            WHERE side='BUY' AND UPPER(COALESCE(engine_id,''))=?
              AND symbol IN (?,?,?)
              AND timestamp>=? AND timestamp<=?
            ORDER BY timestamp ASC
            LIMIT 1
            """,
            (engine_id, *variants, lo_iso, hi_iso),
        ).fetchall()
    except sqlite3.Error:
        return "NONE", None
    if not buys:
        return "NONE", None
    buy = buys[0]
    buy_ts = _parse_epoch(buy["timestamp"])
    buy_px = float(buy["price"] or 0.0)
    buy_qty = float(buy["quantity"] or 0.0)
    if buy_px <= 0.0 or buy_qty <= 0.0:
        return "NONE", None
    sells = conn.execute(
        """
        SELECT trade_id, timestamp, quantity, price, fees_paid, pnl_usd_net
        FROM paper_trades
        WHERE side='SELL' AND UPPER(COALESCE(engine_id,''))=?
          AND symbol IN (?,?,?)
          AND timestamp>?
        ORDER BY timestamp ASC
        LIMIT 1
        """,
        (engine_id, *variants, str(buy["timestamp"])),
    ).fetchall()
    if not sells:
        return "OPEN_LIVE_POSITION", None
    sell = sells[0]
    sell_ts = _parse_epoch(sell["timestamp"])
    if sell_ts <= 0.0 or sell_ts > now_ts:
        return "OPEN_LIVE_POSITION", None
    sell_px = float(sell["price"] or 0.0)
    gross = (sell_px / buy_px - 1.0) if buy_px > 0.0 else 0.0
    notional = buy_qty * buy_px
    pnl_usd = sell["pnl_usd_net"]
    net = (float(pnl_usd) / notional) if (pnl_usd is not None and notional > 0.0) else (gross - BASELINE_COST)
    return (
        "CLOSED_LIVE_TRADE",
        {
            "buy_ts": buy_ts,
            "sell_ts": sell_ts,
            "buy_px": buy_px,
            "gross": float(gross),
            "net": float(net),
            "trade_id": str(sell["trade_id"] or buy["trade_id"] or ""),
            "outcome_time_utc": _iso_utc(sell_ts),
        },
    )


def _resolve_pending_rows(
    trading_conn: sqlite3.Connection,
    ledger_conn: sqlite3.Connection,
    now_ts: float,
) -> int:
    pending = ledger_conn.execute("SELECT * FROM research_predictions WHERE outcome_status='PENDING' ORDER BY decision_time_utc ASC").fetchall()
    if not pending:
        return 0
    earliest_decision = min(_parse_epoch(r["decision_time_utc"]) for r in pending)
    bars = _load_recent_bars(trading_conn, max(0.0, earliest_decision - 3600.0))
    btc = bars.get("BTC", {})
    resolved_count = 0

    for row in pending:
        strategy = str(row["strategy"])
        base_sym = str(row["symbol"]).replace("/USDT", "").replace("-USDT", "").replace("USDT", "")
        decision_epoch = _parse_epoch(row["decision_time_utc"])
        engine_id, horizon_min, stop_pct = _strategy_to_engine_and_horizon(strategy)
        live_state, live_info = _match_live_execution(trading_conn, engine_id, base_sym, decision_epoch, now_ts)
        if live_state == "OPEN_LIVE_POSITION":
            continue

        book = bars.get(base_sym, {})
        if live_state == "CLOSED_LIVE_TRADE" and live_info is not None:
            entry_min = int(live_info["buy_ts"] // 60) * 60
            end_min = int(live_info["sell_ts"] // 60) * 60
            entry_px = float(live_info["buy_px"])
            mae = 0.0
            for m in range(entry_min, end_min + 60, 60):
                b = book.get(m)
                if b is not None and entry_px > 0.0:
                    mae = max(mae, (entry_px - b[2]) / entry_px)
            be = btc.get(entry_min)
            bx = btc.get(end_min)
            btc_ret = (bx[3] / be[3] - 1.0) if (be and bx and be[3] > 0.0) else 0.0
            gross = float(live_info["gross"])
            net = float(live_info["net"])
            resolve(
                ledger_conn,
                str(row["prediction_id"]),
                {
                    "outcome_time_utc": str(live_info["outcome_time_utc"]),
                    "realized_net": net,
                    "realized_gross": gross,
                    "realized_converge": 1 if gross > btc_ret else 0,
                    "realized_reversal": 1 if btc_ret < 0.0 else 0,
                    "realized_mae": float(mae),
                    "realized_btc_return": float(btc_ret),
                    "resolved_execution_provenance": "LIVE_EXECUTED",
                    "resolved_trade_id": str(live_info["trade_id"]),
                },
            )
            resolved_count += 1
            continue

        # Unfunded counterfactual resolution requires full horizon completion + next-bar open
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
        resolve(
            ledger_conn,
            str(row["prediction_id"]),
            {
                "outcome_time_utc": _iso_utc(horizon_end_close),
                "realized_net": float(sim["net"]),
                "realized_gross": float(sim["gross"]),
                "realized_converge": int(sim["converge"]),
                "realized_reversal": int(sim["reversal"]),
                "realized_mae": float(sim["mae"]),
                "realized_btc_return": float(sim["btc_hold"]),
                "resolved_execution_provenance": "UNFUNDED_COUNTERFACTUAL",
                "resolved_trade_id": None,
            },
        )
        resolved_count += 1

    return resolved_count


def run_collection_cycle(
    *,
    trading_db_path: str | Path,
    ledger_path: str | Path = DEFAULT_PATH,
    now_ts: float | None = None,
    models: dict[str, FrozenStrategyModels] | None = None,
) -> dict[str, Any]:
    """Execute one non-invasive prospective capture + resolution pass."""
    moment = float(now_ts if now_ts is not None else time.time())
    assert_research_path(Path(ledger_path))
    if Path(trading_db_path).expanduser().resolve() == Path(ledger_path).expanduser().resolve():
        raise ValueError("ledger_path must differ from trading_db_path")

    active_models = models if models is not None else fit_frozen_models(trading_db_path)
    day_sigs = evaluate_day_verified_signals(str(trading_db_path), now_ts=moment)
    scalp_sigs = evaluate_scalp_verified_signals(str(trading_db_path), now_ts=moment)
    all_sigs = [*day_sigs, *scalp_sigs]

    trading_conn = _open_trading_ro(trading_db_path)
    ledger_conn = ledger_connect(Path(ledger_path))
    inserted = duplicate = skipped_expired = 0
    try:
        bars = _load_recent_bars(trading_conn, max(0.0, moment - 7200.0))
        for sig in all_sigs:
            strategy = SETUP_TO_STRATEGY.get(sig.setup)
            if strategy is None:
                continue
            horizon_sec = STRATEGY_HORIZON_MIN[sig.setup] * 60
            decision_ts = float(sig.bar_close_ts)
            # Never manufacture retrospective prospective rows if horizon has elapsed
            if moment >= (decision_ts + horizon_sec):
                skipped_expired += 1
                continue
            base_sym = sig.symbol[:-4] if sig.symbol.endswith("USDT") else sig.symbol
            feats = _extract_feature_dict(bars, base_sym, int(sig.bar_open_ts))
            if feats is None:
                continue
            flow_avail, flow_meta = _closed_flow_provenance(trading_conn, decision_ts)
            preds = _predict_signal(active_models, strategy, feats)
            symbol_slash = f"{base_sym}/USDT"
            ewma_net = _adaptive_ewma_net(trading_conn, sig.engine_id, sig.setup, symbol_slash)
            prov = _provisional_provenance(trading_conn, sig, moment)
            captured_iso = _iso_utc(moment)
            decision_iso = _iso_utc(decision_ts)
            asof_parts = [
                f"signal_bar_open={_iso_utc(sig.bar_open_ts)}",
                f"signal_bar_close={decision_iso}",
                f"captured_at={captured_iso}",
            ]
            if flow_meta:
                asof_parts.append(f"btc_flow_open={flow_meta['btc_flow_bar_open_utc']}")
                asof_parts.append(f"btc_flow_close={flow_meta['btc_flow_bar_close_utc']}")
                asof_parts.append(f"btc_flow_first_available={flow_meta['btc_flow_first_available_at_utc'] or 'UNVERIFIED'}")
            feature_record = {
                "setup": sig.setup,
                "engine_id": sig.engine_id,
                "signal_score": float(sig.score),
                "close_price": float(sig.close_price),
                "atr_15m": float(sig.atr_15m),
                "detail": sig.detail,
                "ohlcv_features": feats,
                "order_flow_context": flow_meta,
            }
            status = submit(
                ledger_conn,
                {
                    "original_decision_id": sig.opportunity_id,
                    "population": "PROSPECTIVE_LIVE_OBSERVATION",
                    "model_version": MODEL_VERSION,
                    "model_digest": MODEL_DIGEST,
                    "strategy": strategy,
                    "symbol": base_sym,
                    "decision_time_utc": decision_iso,
                    "submitted_at_utc": captured_iso,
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
            )
            if status == "inserted":
                inserted += 1
            elif status == "duplicate":
                duplicate += 1

        resolved = _resolve_pending_rows(trading_conn, ledger_conn, moment)
        totals = ledger_conn.execute(
            "SELECT COUNT(*), SUM(CASE WHEN outcome_status='PENDING' THEN 1 ELSE 0 END), SUM(CASE WHEN outcome_status='RESOLVED' THEN 1 ELSE 0 END) FROM research_predictions"
        ).fetchone()
    finally:
        trading_conn.close()
        ledger_conn.close()

    return {
        "captured_at_utc": _iso_utc(moment),
        "signals_seen": len(all_sigs),
        "inserted": inserted,
        "duplicate": duplicate,
        "skipped_expired": skipped_expired,
        "resolved": resolved,
        "ledger_total": int(totals[0] or 0),
        "ledger_pending": int(totals[1] or 0),
        "ledger_resolved": int(totals[2] or 0),
    }


__all__ = [
    "DEFAULT_WEIGHTS_PATH",
    "FEATURES",
    "FREEZE_EPOCH",
    "FrozenStrategyModels",
    "fit_frozen_models",
    "load_or_fit_frozen_models",
    "run_collection_cycle",
]
