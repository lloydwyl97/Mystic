"""Continuation for the verified SCALP contracts only.

BTC lead-lag and the capitulation setups are not in the other SCALP value
model's setup list. A label is the change from the decision bid to a later
paper bid. A one-minute close is not used as that bid. A setup with no
executable labels has no forecast, so the position holds.
"""

from __future__ import annotations

import json
import math
import sqlite3
import time
from pathlib import Path
from typing import Any

import numpy as np

MODEL = "scalp_verified_continuation_v3"
VERSION = "SCALP_VERIFIED_CONTINUATION_V3"
ENGINE = "SCALP_V2"
SETUPS = ("BTC_LEAD_LAG_SCALP", "CAPITULATION_FLUSH_REBOUND", "PAPER_BTC_60M_CAPITULATION")
SYMBOLS = ("BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT")
HORIZONS = (120, 300, 600, 1800)
_PATH = ("net", "mfe", "mae", "giveback", "age_log")
FEATURES = ("bias", *_PATH, *(f"sym_{s}" for s in SYMBOLS), *(f"setup_{s}" for s in SETUPS))
_PRIOR = 8.0
_LOG = "scalp_verified_continuation_log_v3"


def covers(setup: str) -> bool:
    return str(setup or "").strip().upper() in SETUPS


def _finite(value: Any) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return 0.0
    return out if math.isfinite(out) else 0.0


def vector(state: dict[str, float], symbol: str, setup: str) -> np.ndarray:
    age = max(0.0, _finite(state.get("age_min")))
    values = [
        1.0,
        _finite(state.get("net")),
        _finite(state.get("mfe")),
        _finite(state.get("mae")),
        _finite(state.get("giveback")),
        math.log1p(age),
    ]
    sym = str(symbol or "").upper()
    name = str(setup or "").strip().upper()
    values.extend(1.0 if sym == item else 0.0 for item in SYMBOLS)
    values.extend(1.0 if name == item else 0.0 for item in SETUPS)
    return np.asarray(values, dtype=float)


def _blank() -> dict[str, Any]:
    width = len(FEATURES)
    return {
        "version": VERSION,
        "features": list(FEATURES),
        "horizons": {str(h): {"a": (np.eye(width) * _PRIOR).tolist(), "b": [0.0] * width, "n": 0.0} for h in HORIZONS},
    }


def _key() -> str:
    from backend.services.adaptive_learning import current_economic_version

    return f"{MODEL}@{current_economic_version(ENGINE)}"


def load_model(db_path: str) -> dict[str, Any] | None:
    try:
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=15)
    except sqlite3.Error:
        return None
    try:
        row = conn.execute("SELECT payload FROM adaptive_linear_model WHERE engine_id=? AND model=?", (ENGINE, _key())).fetchone()
    except sqlite3.Error:
        return None
    finally:
        conn.close()
    if not row or not row[0]:
        return None
    try:
        payload = json.loads(row[0])
    except (TypeError, ValueError):
        return None
    if not isinstance(payload, dict) or payload.get("version") != VERSION or list(payload.get("features") or []) != list(FEATURES):
        return None
    return payload


def _solve(stats: dict[str, Any], x: np.ndarray) -> tuple[float, float] | None:
    try:
        a = np.asarray(stats["a"], dtype=float)
        b = np.asarray(stats["b"], dtype=float)
        beta = np.linalg.solve(a, b)
    except (np.linalg.LinAlgError, KeyError, TypeError, ValueError):
        return None
    if not np.all(np.isfinite(beta)):
        return None
    return float(x @ beta), float(stats.get("n") or 0.0)


def _horizon_target(entered: float, when: float, horizon: int, hold_sec: float) -> float | None:
    """Target timestamp for ``horizon`` within the 30-minute contract.

    Sub-contract horizons measure ``when + horizon`` when that stays inside
    ``entered + hold_sec``. The terminal contract horizon (``horizon >= hold_sec``)
    measures ``entered + hold_sec`` while at least half of ``hold_sec`` remains,
    so ``when > entered`` does not starve the 30-minute horizon of all labels.
    """
    if float(horizon) >= hold_sec - 1e-6:
        if (entered + hold_sec) - when < hold_sec * 0.5 - 1e-6:
            return None
        return entered + hold_sec
    target = when + float(horizon)
    return target if target <= entered + hold_sec + 1e-6 else None


def advantage(db_path: str, symbol: str, setup: str, state: dict[str, float]) -> float | None:
    """Best informed horizon for this setup. None when this setup has no labels."""
    if not covers(setup):
        return None
    payload = load_model(db_path)
    if payload is None:
        return None
    x = vector(state, symbol, setup)
    setup_index = FEATURES.index(f"setup_{str(setup).strip().upper()}")
    from backend.services.verified_alpha_signals import SCALP_VERIFIED_MAX_HOLD_MIN

    age_sec = max(0.0, _finite(state.get("age_min"))) * 60.0
    hold_sec = float(SCALP_VERIFIED_MAX_HOLD_MIN) * 60.0
    best: float | None = None
    for horizon in HORIZONS:
        # A horizon that matures after the existing 30-minute contract is not remaining opportunity.
        if _horizon_target(0.0, age_sec, horizon, hold_sec) is None:
            continue
        stats = (payload.get("horizons") or {}).get(str(horizon))
        if not isinstance(stats, dict):
            continue
        solved = _solve(stats, x)
        if solved is None:
            continue
        forecast, count = solved
        # The setup column must have been updated. A prior-only intercept is not a forecast.
        trained = float(np.asarray(stats["a"], dtype=float)[setup_index, setup_index]) > _PRIOR + 1e-6
        if count <= 0 or not trained or not math.isfinite(forecast):
            continue
        if best is None or forecast > best:
            best = forecast
    return best


def _update(stats: dict[str, Any], x: np.ndarray, target: float) -> None:
    a = np.asarray(stats["a"], dtype=float)
    b = np.asarray(stats["b"], dtype=float)
    if a.shape != (len(FEATURES), len(FEATURES)) or float(stats.get("n") or 0.0) == 0.0:
        a = np.eye(len(FEATURES)) * _PRIOR
        b = np.zeros(len(FEATURES))
    a += np.outer(x, x)
    b += x * float(target)
    stats["a"] = a.tolist()
    stats["b"] = b.tolist()
    stats["n"] = float(stats.get("n") or 0.0) + 1.0


def fold(db_path: str, *, now: float | None = None) -> int:
    """Fold closed-horizon labels from verified SCALP paper decisions. Each label once."""
    from backend.config.trading_economics import TAKER_FEE
    from backend.services.decision_book_tape import backfill_executable_fills, executable_bid_between
    from backend.services.verified_alpha_signals import SCALP_VERIFIED_MAX_HOLD_MIN

    hold_sec = float(SCALP_VERIFIED_MAX_HOLD_MIN) * 60.0
    paper = Path(db_path).resolve().with_name("verified_paper_execution.db")
    if not paper.is_file():
        return 0
    backfill_executable_fills(db_path, str(paper))
    moment = float(now if now is not None else time.time())
    try:
        source = sqlite3.connect(f"file:{paper}?mode=ro", uri=True, timeout=15)
    except sqlite3.Error:
        return 0
    source.row_factory = sqlite3.Row
    try:
        tables = {row[0] for row in source.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if not {"paper_position_state", "paper_position_decisions", "paper_trades"} <= tables:
            return 0
        decision_cols = {str(row[1]) for row in source.execute("PRAGMA table_info(paper_position_decisions)")}
        net_sql = "unrealized_net" if "unrealized_net" in decision_cols else "NULL"
        states = list(
            source.execute(
                "SELECT opportunity, symbol, setup FROM paper_position_state WHERE engine_id=? AND lifecycle='scalp_managed_v1'",
                (ENGINE,),
            )
        )
        buy_cols = {str(r[1]) for r in source.execute("PRAGMA table_info(paper_trades)")}
        sha_sql = ", code_sha" if "code_sha" in buy_cols else ", NULL AS code_sha"
        buys = {str(row["opportunity"]): row for row in source.execute(f"SELECT opportunity, price, filled{sha_sql} FROM paper_trades WHERE UPPER(side)='BUY' ORDER BY filled")}
        if "code_sha" in buy_cols:
            from backend.services.verified_paper_execution import current_paper_code_sha

            current_sha = current_paper_code_sha()
            buys = {opp: row for opp, row in buys.items() if str(row["code_sha"] or "") == current_sha}
        grouped: dict[str, list] = {}
        for row in source.execute(f"SELECT opportunity, evaluated_at, features_json, {net_sql} AS unrealized_net FROM paper_position_decisions ORDER BY evaluated_at"):
            grouped.setdefault(str(row["opportunity"]), []).append(row)
    except sqlite3.Error:
        return 0
    finally:
        source.close()
    labels: list[tuple] = []
    for state in states:
        setup = str(state["setup"] or "").strip().upper()
        if setup not in SETUPS:
            continue
        buy = buys.get(str(state["opportunity"]))
        decisions = grouped.get(str(state["opportunity"])) or []
        if buy is None or not decisions:
            continue
        entry = _finite(buy["price"])
        entered = _finite(buy["filled"])
        if entry <= 0 or entered <= 0:
            continue
        # One snapshot per position. Later decisions look at the same future prices and are not new trades.
        decision = None
        for item in decisions:
            try:
                mark = float(json.loads(item["features_json"] or "{}").get("mark") or 0.0)
                when = float(item["evaluated_at"])
            except (TypeError, ValueError):
                continue
            if mark > 0 and entered <= when <= moment:
                decision = item
                break
        if decision is None:
            continue
        try:
            features = json.loads(decision["features_json"] or "{}")
            mark = float(features.get("mark") or 0.0)
            when = float(decision["evaluated_at"])
        except (TypeError, ValueError):
            continue
        gross = (mark - entry) / entry
        try:
            stored_net = None if decision["unrealized_net"] is None else float(decision["unrealized_net"])
        except (TypeError, ValueError):
            stored_net = None
        net = stored_net if stored_net is not None and math.isfinite(stored_net) else gross - 2.0 * float(TAKER_FEE)
        snapshot = {
            "net": net,
            "mfe": max(0.0, _finite(features.get("mfe"))),
            "mae": max(0.0, _finite(features.get("mae"))),
            "giveback": max(0.0, _finite(features.get("mfe")) - max(gross, 0.0)),
            "age_min": max(0.0, when - entered) / 60.0,
        }
        x = vector(snapshot, str(state["symbol"]), setup)
        for horizon in HORIZONS:
            target_time = _horizon_target(entered, when, horizon, hold_sec)
            if target_time is None or target_time > moment:
                continue
            bid = executable_bid_between(
                db_path,
                str(state["symbol"]),
                target_time,
                min(moment, target_time + 90.0),
            )
            if bid is None or bid <= 0:
                continue
            change = bid / entry - mark / entry
            if math.isfinite(change):
                labels.append((str(state["opportunity"]), when, horizon, change, x))
    if not labels:
        return 0
    conn = sqlite3.connect(db_path, timeout=30)
    folded = 0
    try:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS adaptive_linear_model (
                engine_id TEXT NOT NULL,
                model TEXT NOT NULL,
                payload TEXT NOT NULL DEFAULT '{}',
                updated_at TEXT NOT NULL,
                PRIMARY KEY (engine_id, model)
            )
            """
        )
        conn.execute(
            f"""
            CREATE TABLE IF NOT EXISTS {_LOG} (
                model_key TEXT NOT NULL,
                opportunity TEXT NOT NULL,
                snapshot_time REAL NOT NULL,
                horizon INTEGER NOT NULL,
                PRIMARY KEY (model_key, opportunity, snapshot_time, horizon)
            )
            """
        )
        # Serialize the read-modify-write with the identity insert so
        # overlapping learner cycles cannot overwrite each other's updates.
        conn.execute("BEGIN IMMEDIATE")
        model_key = _key()
        row = conn.execute("SELECT payload FROM adaptive_linear_model WHERE engine_id=? AND model=?", (ENGINE, model_key)).fetchone()
        try:
            payload = json.loads(row[0]) if row and row[0] else _blank()
        except (TypeError, ValueError):
            payload = _blank()
        if not isinstance(payload, dict) or payload.get("version") != VERSION:
            payload = _blank()
        horizons = payload.setdefault("horizons", {})
        for opportunity, when, horizon, change, x in labels:
            cur = conn.execute(
                f"INSERT OR IGNORE INTO {_LOG} (model_key, opportunity, snapshot_time, horizon) VALUES (?,?,?,?)",
                (model_key, opportunity, when, horizon),
            )
            if cur.rowcount != 1:
                continue
            stats = horizons.get(str(horizon)) or {"a": (np.eye(len(FEATURES)) * _PRIOR).tolist(), "b": [0.0] * len(FEATURES), "n": 0.0}
            _update(stats, x, change)
            horizons[str(horizon)] = stats
            folded += 1
        if folded:
            conn.execute(
                """
                INSERT INTO adaptive_linear_model (engine_id, model, payload, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(engine_id, model) DO UPDATE SET payload=excluded.payload, updated_at=excluded.updated_at
                """,
                (ENGINE, model_key, json.dumps(payload, separators=(",", ":")), f"{moment:.3f}"),
            )
        conn.commit()
    except sqlite3.Error:
        conn.rollback()
        return 0
    finally:
        conn.close()
    return folded
