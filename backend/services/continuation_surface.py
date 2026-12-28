"""Hold-advantage surface for continuation.

The learned quantity is the incremental executable net of still being in the
position at a horizon, minus the executable net of liquidating now. It is not
a price target and it does not pay the position for remaining open.

A horizon with no stored mark is absent. Horizons that have been seen are
shrunk toward 0. The decision number is the best informed horizon: hold when
that advantage is positive, exit when it is negative. An uninformed horizon
does not vote. No sample-count gate and no extra threshold.
"""

from __future__ import annotations

import json
import math
import time
from typing import Any

import numpy as np

from backend.services.adaptive_learning import (
    HOLD_ADVANTAGE_HORIZONS,
    PRIOR_STRENGTH,
    _decay_factor,
    _lattice,
    _norm_symbol,
    current_economic_version,
    current_strategy_version,
    estimate,
    observe,
)

FEATURE_NAMES = ("net", "mfe", "mae", "giveback", "dist_high", "slope", "age_min")
ADVANTAGE_VERSION = "CONTINUATION_ADVANTAGE_V1"
SURFACE_MODEL = "continuation_surface"
DAY_ADVANTAGE_HORIZONS = (900, 1800, 3600, 7200, 14400, 21600, 43200, 86400)
DAY_TACTICAL_MAX_HORIZON_SEC = 86400
DAY_LEGACY_TACTICAL_MAX_HORIZON_SEC = 7200
DAY_TREND_SETUPS = frozenset(
    {
        "BREAKOUT_CONTINUATION",
        "HTF_TREND_PULLBACK",
        "EARLY_TREND_CONTINUATION",
        "STRUCTURED_PULLBACK_RECLAIM",
    }
)
SCALP_ADVANTAGE_HORIZONS = (30, 60, 120, 300, 600, 1200, 1800, 3600)
VALID_AGGREGATORS = frozenset({"best", "blended", "tactical"})


def horizons_for(engine: str) -> tuple[int, ...]:
    return SCALP_ADVANTAGE_HORIZONS if str(engine or "").upper() == "SCALP_V2" else DAY_ADVANTAGE_HORIZONS


def metric_name(horizon: int) -> str:
    return f"hold_adv_{int(horizon)}"


def feature_vector(features: dict[str, float] | None) -> list[float]:
    raw = features or {}
    out: list[float] = []
    for name in FEATURE_NAMES:
        try:
            value = float(raw.get(name) or 0.0)
        except (TypeError, ValueError):
            value = 0.0
        out.append(value if math.isfinite(value) else 0.0)
    return out


def state_features(
    *,
    entry: float,
    mark: float,
    net: float,
    mfe: float,
    mae: float,
    high_water: float,
    prev_net: float | None,
    age_sec: float,
) -> dict[str, float]:
    """Causal position state. Age is a coordinate, not a sell rule."""
    gross = ((mark - entry) / entry) if entry else 0.0
    favorable = max(float(mfe or 0.0), gross, 0.0)
    adverse = max(float(mae or 0.0), -min(gross, 0.0), 0.0)
    return {
        "net": float(net),
        "mfe": favorable,
        "mae": adverse,
        "giveback": max(0.0, favorable - max(gross, 0.0)),
        "dist_high": max(0.0, (high_water - mark) / entry) if entry and high_water else 0.0,
        "slope": 0.0 if prev_net is None else float(net) - float(prev_net),
        "age_min": max(0.0, float(age_sec)) / 60.0,
    }


def rolling_position_prev_net(position: Any, current_net: float, now_ts: float | None = None) -> float | None:
    """In-memory short-horizon prior net so slope is live before 5m heartbeats accumulate."""
    if position is None or not math.isfinite(current_net):
        return None
    moment = float(now_ts if now_ts is not None else time.time())
    anchor_net = getattr(position, "_exit_anchor_net", None)
    anchor_ts = getattr(position, "_exit_anchor_ts", None)
    recent_net = getattr(position, "_exit_recent_net", None)
    recent_ts = getattr(position, "_exit_recent_ts", None)
    try:
        if anchor_net is None or anchor_ts is None:
            position._exit_anchor_net = float(current_net)
            position._exit_anchor_ts = moment
            position._exit_recent_net = float(current_net)
            position._exit_recent_ts = moment
            return None
        prev_val = float(anchor_net)
        if recent_ts is not None and recent_net is not None and (moment - float(anchor_ts)) >= 12.0:
            if (moment - float(recent_ts)) >= 6.0:
                position._exit_anchor_net = float(recent_net)
                position._exit_anchor_ts = float(recent_ts)
                position._exit_recent_net = float(current_net)
                position._exit_recent_ts = moment
        elif recent_ts is None or (moment - float(recent_ts)) >= 4.0:
            position._exit_recent_net = float(current_net)
            position._exit_recent_ts = moment
        return prev_val
    except Exception:
        return None


_LIVE_MICRO_REDIS: Any = None
_LIVE_MICRO_FAIL_UNTIL: float = 0.0


def read_live_exit_micro(symbol: str, *, now_ts: float | None = None) -> dict[str, float]:
    """Zero-REST local Redis read of top-5 orderbook imbalance and 15s aggressive flow.

    Strict historical causality: when ``now_ts`` is explicitly supplied (historical or
    synthetic replay), future tolerance is strictly ``0.0s`` (``ts <= moment``). Small
    ``+2.0s`` exchange clock-skew tolerance applies only to live wall-clock calls
    (``now_ts is None``).
    """
    global _LIVE_MICRO_REDIS, _LIVE_MICRO_FAIL_UNTIL
    live_wall_clock = now_ts is None
    moment = float(time.time() if live_wall_clock else now_ts)
    future_tol_sec = 2.0 if live_wall_clock else 0.0
    if moment < _LIVE_MICRO_FAIL_UNTIL:
        return {}
    sym = _norm_symbol(symbol)
    if not sym:
        return {}
    try:
        import redis

        if _LIVE_MICRO_REDIS is None:
            _LIVE_MICRO_REDIS = redis.Redis(host="127.0.0.1", port=6379, decode_responses=True, socket_connect_timeout=0.15, socket_timeout=0.15)
        rd = _LIVE_MICRO_REDIS
        out: dict[str, float] = {}
        # 1. Top-5 orderbook imbalance from fresh WS or depth cache
        for k_book, max_age in ((f"scalp:ws_depth:{sym}", 5.0), (f"scalp:depth_cache:{sym}", 8.0)):
            raw_b = rd.get(k_book)
            if not raw_b:
                continue
            pay = json.loads(raw_b)
            ts_b = float(pay.get("ts") or pay.get("fetched_at") or 0.0)
            if ts_b > 1e12:
                ts_b /= 1000.0
            if ts_b <= 0.0 or (moment - ts_b) > max_age or (ts_b - moment) > future_tol_sec:
                continue
            bids = (pay.get("bids") or [])[:5]
            asks = (pay.get("asks") or [])[:5]
            bq = sum(float(x[1]) for x in bids if len(x) >= 2)
            aq = sum(float(x[1]) for x in asks if len(x) >= 2)
            if (bq + aq) > 0.0:
                out["live_obi"] = (bq - aq) / (bq + aq)
                break
        # 2. 15s signed aggressive trade flow from scalp:tape:{SYM}
        entries = rd.xrevrange(f"scalp:tape:{sym}", count=40)
        if entries:
            buy_q = 0.0
            sell_q = 0.0
            cutoff_ms = (moment - 15.0) * 1000.0
            max_future_ms = (moment + future_tol_sec) * 1000.0
            for _eid, fields in entries:
                tms = float(fields.get("T") or fields.get("ts_ms") or 0.0)
                if tms <= 0.0 or tms > max_future_ms:
                    continue
                if tms < cutoff_ms:
                    break
                qty = float(fields.get("q") or fields.get("qty") or 0.0)
                px = float(fields.get("p") or fields.get("price") or 0.0)
                q_usd = qty * px if px > 0 else qty
                ibm = str(fields.get("m") if "m" in fields else fields.get("is_buyer_maker", "")).lower()
                if ibm in ("true", "1"):
                    sell_q += q_usd
                elif ibm in ("false", "0"):
                    buy_q += q_usd
            if (buy_q + sell_q) > 0.0:
                out["live_flow"] = (buy_q - sell_q) / (buy_q + sell_q)
        return out
    except Exception:
        _LIVE_MICRO_FAIL_UNTIL = moment + 5.0
        return {}


def _blank_ridge() -> dict[str, Any]:
    width = len(FEATURE_NAMES)
    return {
        "n": 0.0,
        "updated_at": "",
        "sum_x": [0.0] * width,
        "sum_x2": [0.0] * width,
        "xtx": [[0.0] * width for _ in range(width)],
        "xty": [0.0] * width,
    }


def _decay_ridge(stats: dict[str, Any], now: float, engine: str) -> None:
    factor = _decay_factor(str(stats.get("updated_at") or ""), now, engine) if stats.get("updated_at") else 1.0
    if factor == 1.0:
        return
    stats["n"] = float(stats.get("n") or 0.0) * factor
    stats["sum_x"] = [float(v) * factor for v in stats["sum_x"]]
    stats["sum_x2"] = [float(v) * factor for v in stats["sum_x2"]]
    stats["xtx"] = [[float(v) * factor for v in row] for row in stats["xtx"]]
    stats["xty"] = [float(v) * factor for v in stats["xty"]]


def _standardize(stats: dict[str, Any], values: list[float]) -> list[float]:
    n = float(stats.get("n") or 0.0)
    if n <= 0:
        return list(values)
    z: list[float] = []
    for index, value in enumerate(values):
        mean = float(stats["sum_x"][index]) / n
        var = max(float(stats["sum_x2"][index]) / n - mean * mean, 1e-8)
        z.append((value - mean) / math.sqrt(var))
    return z


def _update_ridge(stats: dict[str, Any], features: dict[str, float] | None, target: float, weight: float, now: float, engine: str) -> None:
    if not math.isfinite(target) or not math.isfinite(weight) or weight <= 0:
        return
    values = feature_vector(features)
    if float(values[6]) <= 1e-12 or all(abs(v) <= 1e-12 for v in values[1:]):
        return
    _decay_ridge(stats, now, engine)
    z = _standardize(stats, values)
    for i, value in enumerate(values):
        stats["sum_x"][i] = float(stats["sum_x"][i]) + weight * value
        stats["sum_x2"][i] = float(stats["sum_x2"][i]) + weight * value * value
    for i, left in enumerate(z):
        stats["xty"][i] = float(stats["xty"][i]) + weight * left * target
        for j, right in enumerate(z):
            stats["xtx"][i][j] = float(stats["xtx"][i][j]) + weight * left * right
    stats["n"] = float(stats.get("n") or 0.0) + weight
    stats["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now))


def day_progressive_rollover_frac(mfe: float) -> float:
    """Progressive MFE giveback allowance for DAY_V2 winners.

    - Below 28 bps MFE: 0.38 (rollover guard inactive until 28 bps).
    - 28..80 bps MFE: 0.38 so developing breakouts survive normal 1m pullbacks.
    - 80..200 bps MFE: tightens linearly 0.38 -> 0.24 as trend matures.
    - 200..500+ bps MFE: tightens linearly 0.24 -> 0.16 to lock windfall gains fast.
    """
    m = max(0.0, float(mfe or 0.0))
    if m <= 0.0080:
        return 0.38
    if m <= 0.0200:
        return 0.38 - 0.14 * ((m - 0.0080) / 0.0120)
    if m <= 0.0500:
        return 0.24 - 0.08 * ((m - 0.0200) / 0.0300)
    return 0.16


def _min_rollover_mfe(setup: str, age_min: float) -> float:
    """Minimum MFE before winner-rollover profit-lock arms.

    During the initial 12m breakout bar formation, trend/breakout setups require
    85 bps MFE before arming rollover; after 12m they arm at 42 bps so genuine
    rollovers lock profit while surviving normal intrabar noise.
    """
    stp_u = str(setup or "").strip().upper()
    if stp_u in DAY_TREND_SETUPS:
        return 0.0042 if age_min >= 12.0 else 0.0085
    return 0.0028


def _ridge_dot(stats: dict[str, Any], features: dict[str, float] | None, now: float, engine: str, *, setup: str = "") -> float:
    _decay_ridge(stats, now, engine)
    if float(stats.get("n") or 0.0) <= 0 or features is None:
        return 0.0
    raw_ft = dict(features)
    age_m = max(0.0, float(raw_ft.get("age_min") or 0.0))
    mfe_v = max(0.0, float(raw_ft.get("mfe") or 0.0))
    mae_v = max(0.0, float(raw_ft.get("mae") or 0.0))
    gb_v = max(0.0, float(raw_ft.get("giveback") or 0.0))
    net_v = float(raw_ft.get("net") or 0.0)
    ro_frac = day_progressive_rollover_frac(mfe_v)
    arm_mfe = _min_rollover_mfe(setup, age_m)
    is_trend = str(setup or "").strip().upper() in DAY_TREND_SETUPS
    curr_mae = min(mae_v, max(0.0, -net_v - 0.00066)) if mae_v > 0.0 else max(0.0, -net_v - 0.00066)
    if age_m >= (30.0 if is_trend else 12.0) and mfe_v < 0.0004:
        raw_ft["mae"] = curr_mae
    else:
        grace_mae = min(curr_mae, 0.0075)
        excess_mae = max(0.0, curr_mae - 0.0075)
        raw_ft["mae"] = (0.25 if is_trend else 0.40) * grace_mae + 1.5 * excess_mae
    if mfe_v >= arm_mfe and gb_v >= ro_frac * mfe_v:
        raw_ft["mae"] = max(raw_ft["mae"], 2.5 * gb_v)
    vec = feature_vector(raw_ft)
    z = np.clip(np.asarray(_standardize(stats, vec), dtype=float), -4.0, 4.0)
    base_ps = float(PRIOR_STRENGTH) / float(max(1, len(horizons_for(engine))))
    ps = max(base_ps, 4.0) if str(engine or "").upper() == "DAY_V2" else base_ps
    xtx_full = np.asarray(stats["xtx"], dtype=float) + ps * np.eye(len(FEATURE_NAMES))
    xty_full = np.asarray(stats["xty"], dtype=float)
    # Active-set sign-constrained Ridge so collinear adverse features (giveback/dist_high)
    # re-solve cleanly and favorable features (net/mfe/slope) never get negative beta.
    active = list(range(len(FEATURE_NAMES)))
    beta = np.zeros(len(FEATURE_NAMES), dtype=float)
    for _ in range(len(FEATURE_NAMES)):
        if not active:
            break
        try:
            sub_b = np.linalg.solve(xtx_full[np.ix_(active, active)], xty_full[active])
        except np.linalg.LinAlgError:
            return 0.0
        violated = [idx for pos_i, idx in enumerate(active) if (idx in (0, 1, 5) and float(sub_b[pos_i]) < 0.0) or (idx in (2, 3, 4) and float(sub_b[pos_i]) > 0.0)]
        if not violated:
            for pos_i, idx in enumerate(active):
                beta[idx] = float(sub_b[pos_i])
            break
        for v_idx in violated:
            active.remove(v_idx)
    dot = float(z @ beta)
    return dot if math.isfinite(dot) else 0.0


class ContinuationMemory:
    """In-memory copy of the horizon lattice and the state ridge."""

    def __init__(self) -> None:
        self.rows: dict[tuple[str, str, str, str, str, str], dict[str, Any]] = {}
        self.ridge: dict[tuple[str, int], dict[str, Any]] = {}

    def update(self, engine: str, symbol: str, setup: str, regime: str, horizon: int, features: dict[str, float], advantage: float, weight: float, now: float) -> bool:
        engine_id = str(engine or "").upper()
        version = current_strategy_version(engine_id)
        metric = metric_name(horizon)
        if not version or metric not in HOLD_ADVANTAGE_METRICS or not math.isfinite(advantage) or not (math.isfinite(weight) and weight > 0):
            return False
        key = (engine_id, current_economic_version(engine_id), _norm_symbol(symbol), str(setup or "").upper(), str(regime or "").lower(), metric)
        row = self.rows.get(key)
        if row is None or float(row["n"]) <= 0:
            n, mean, m2 = weight, advantage, 0.0
        else:
            decay = _decay_factor(str(row["updated_at"] or ""), now, engine_id)
            n = float(row["n"]) * decay + weight
            alpha = weight / n
            delta = advantage - float(row["ewma"])
            mean = float(row["ewma"]) + alpha * delta
            m2 = max(0.0, float(row["m2"] or 0.0)) * decay + weight * delta * (advantage - mean)
        self.rows[key] = {
            "symbol": key[2],
            "setup": key[3],
            "regime": key[4],
            "metric": metric,
            "n": n,
            "ewma": mean,
            "m2": max(0.0, m2),
            "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now)),
        }
        ridge_key = (engine_id, int(horizon))
        stats = self.ridge.setdefault(ridge_key, _blank_ridge())
        _update_ridge(stats, features, advantage, weight, now, engine_id)
        return True

    def horizon_view(self, engine: str, symbol: str, setup: str, regime: str, horizon: int, features: dict[str, float] | None, now: float) -> tuple[float, float]:
        """(posterior advantage, evidence weight). Evidence 0 means this horizon has not been seen."""
        engine_id = str(engine or "").upper()
        metric = metric_name(horizon)
        version = current_economic_version(engine_id)
        rows = [row for (eng, eco, _sym, _setup, _reg, met), row in self.rows.items() if eng == engine_id and eco == version and met == metric]
        lat = _lattice(rows, engine_id=engine_id, symbol=symbol, setup=setup, regime=regime, weights={metric: 1.0}, prior=0.0, now=now, include_engine=True)
        evidence = float(lat["level_weights"]["engine"])
        if evidence <= 0:
            return 0.0, 0.0
        stats = self.ridge.get((engine_id, int(horizon))) or _blank_ridge()
        return float(lat["mean"]) + _ridge_dot(stats, features, now, engine_id, setup=setup), evidence

    def advantage(self, engine: str, symbol: str, setup: str, regime: str, features: dict[str, float] | None, now: float, *, how: str = "best") -> tuple[float, int | None]:
        engine_id = str(engine or "").upper()
        informed: list[tuple[int, float, float]] = []
        for horizon in horizons_for(engine_id):
            mean, evidence = self.horizon_view(engine_id, symbol, setup, regime, horizon, features, now)
            if evidence > 0:
                informed.append((horizon, mean, evidence))
        if not informed:
            return 0.0, None
        if how == "tactical":
            stp_u = str(setup or "").strip().upper()
            is_mkt = (engine_id == "DAY_V2") and stp_u.endswith("__MARKET")
            if is_mkt:
                weight = sum(item[2] for item in informed)
                return sum(item[1] * item[2] for item in informed) / weight, max(informed, key=lambda item: item[2])[0]
            max_h = DAY_TACTICAL_MAX_HORIZON_SEC if (engine_id == "DAY_V2" and stp_u in DAY_TREND_SETUPS) else DAY_LEGACY_TACTICAL_MAX_HORIZON_SEC
            tact_pool = [it for it in informed if int(it[0]) <= max_h] or informed
            chosen = max(tact_pool, key=lambda item: item[1])
            return chosen[1], chosen[0]
        if how == "blended":
            weight = sum(item[2] for item in informed)
            return sum(item[1] * item[2] for item in informed) / weight, max(informed, key=lambda item: item[2])[0]
        chosen = max(informed, key=lambda item: item[1])
        return chosen[1], chosen[0]


HOLD_ADVANTAGE_METRICS = frozenset(metric_name(horizon) for horizon in HOLD_ADVANTAGE_HORIZONS)


_RIDGE_CACHE: dict[tuple[str, str], tuple[float, dict[str, Any]]] = {}
_META_CACHE: dict[tuple[str, str], tuple[float, tuple[str, str] | None]] = {}


def _meta_row(db_path: str, engine: str) -> tuple[str, str] | None:
    import sqlite3

    from backend.services.adaptive_learning import _db_stamp

    engine_id = str(engine or "").upper()
    ckey = (*_db_stamp(db_path), engine_id)
    now_mono = time.monotonic()
    hit = _META_CACHE.get(ckey)
    if hit is not None and (now_mono - hit[0]) < 2.0:
        return hit[1]
    try:
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    except sqlite3.Error:
        return None
    try:
        row = conn.execute(
            "SELECT learning_version, source FROM continuation_learning_meta WHERE engine_id=? AND economic_version=?",
            (engine_id, current_economic_version(engine_id)),
        ).fetchone()
    except sqlite3.Error:
        return None
    finally:
        conn.close()
    res = (str(row[0] or ""), str(row[1] or "")) if row else None
    if len(_META_CACHE) > 32:
        _META_CACHE.clear()
    _META_CACHE[ckey] = (now_mono, res)
    return res


def advantage_authority(db_path: str, engine: str) -> bool:
    """True only after an advantage surface has been installed for this engine."""
    row = _meta_row(db_path, engine)
    return bool(row and row[0] == ADVANTAGE_VERSION)


def installed_aggregator(db_path: str, engine: str) -> str:
    """Which horizon combination the installed surface was accepted with."""
    row = _meta_row(db_path, engine)
    source = row[1] if row else ""
    prefix = "horizon_hold_advantage:"
    how = source[len(prefix) :] if source.startswith(prefix) else ""
    return how if how in VALID_AGGREGATORS else "best"


def set_installed_aggregator(db_path: str, engine: str, how: str) -> bool:
    """Atomically switch the installed aggregator for ``engine`` and sync checkpoint."""
    import sqlite3

    from backend.services.adaptive_learning import _invalidate_adaptive_caches
    from backend.services.continuation_checkpoint import sync_checkpoint_if_present

    if how not in VALID_AGGREGATORS:
        raise ValueError(f"unsupported continuation aggregator: {how}")
    engine_id = str(engine or "").upper()
    version = current_economic_version(engine_id)
    conn = sqlite3.connect(db_path, timeout=30)
    try:
        conn.execute("BEGIN IMMEDIATE")
        cur = conn.execute(
            """
            UPDATE continuation_learning_meta
            SET source=?, updated_at=?
            WHERE engine_id=? AND economic_version=? AND learning_version=?
            """,
            (
                f"horizon_hold_advantage:{how}",
                time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                engine_id,
                version,
                ADVANTAGE_VERSION,
            ),
        )
        updated = cur.rowcount > 0
        conn.execute("COMMIT")
    except Exception:
        conn.execute("ROLLBACK")
        raise
    finally:
        conn.close()
    _META_CACHE.clear()
    _invalidate_adaptive_caches(db_path)
    if updated:
        sync_checkpoint_if_present(db_path, engine_id)
    return updated


def _blended_advantage(informed: list[dict[str, Any]], *, base_h: float, age_sec: float) -> float:
    import statistics as _stats

    hold_weights = [float(item["evidence"]) * ((base_h / max(base_h, float(item["horizon"]))) ** 0.15) * float(item.get("rem_fade", 1.0)) for item in informed]
    hold_adv = sum(float(item["value"]) * w for item, w in zip(informed, hold_weights, strict=True)) / sum(hold_weights)
    if len(informed) <= 1:
        return hold_adv
    inf_4h = [item for item in informed if int(item["horizon"]) <= 14400] or informed
    ws_4h = [float(item["evidence"]) * ((base_h / max(base_h, float(item["horizon"]))) ** 0.85) for item in inf_4h]
    blended_4h = sum(float(item["value"]) * w for item, w in zip(inf_4h, ws_4h, strict=True)) / sum(ws_4h)
    vals_4h = [float(item["value"]) for item in inf_4h]
    short_v = next((float(item["value"]) for item in inf_4h if int(item["horizon"]) == int(base_h)), vals_4h[0])
    min_4h = min(vals_4h)
    h14400 = next((float(item["value"]) for item in inf_4h if int(item["horizon"]) == 14400), vals_4h[-1])
    h21600 = next((float(item["value"]) for item in informed if int(item["horizon"]) == 21600), h14400)
    h43200 = next((float(item["value"]) for item in informed if int(item["horizon"]) == 43200), h21600)
    downs_4h = [max(vals_4h[: k + 1]) - vals_4h[k] for k in range(len(vals_4h))]
    down_4h = _stats.stdev(downs_4h) if len(downs_4h) > 1 and max(downs_4h) > min(downs_4h) else 0.0
    if short_v <= 0.0 or min_4h <= 0.0:
        term_adv = min(blended_4h, short_v, min_4h)
        if h14400 < 0.0:
            term_adv += h14400
        if len(vals_4h) > 1 and max(vals_4h) > min(vals_4h):
            term_adv -= 0.15 * _stats.stdev(vals_4h) + 0.15 * down_4h
    else:
        if down_4h <= 1e-9 and h21600 >= h14400 and h43200 <= h21600 and h14400 <= 5.0 * short_v:
            term_adv = blended_4h
        else:
            term_adv = min(blended_4h, short_v)
        term_adv -= 0.15 * down_4h
        if h43200 > h14400:
            vals_long = [*vals_4h, h21600, h43200]
            term_adv -= 0.15 * _stats.stdev(vals_long)
        elif h21600 < h14400:
            term_adv -= 0.15 * (h14400 - h21600)
    term_weight = max(0.0, 1.0 - age_sec / base_h) if base_h > 0.0 else 0.0
    return term_weight * term_adv + (1.0 - term_weight) * hold_adv


def _apply_winner_rollover_guard(advantage: float, features: dict[str, float] | None, *, setup: str = "") -> float:
    if not features:
        return advantage
    mfe_now = max(0.0, float(features.get("mfe") or 0.0))
    gb_now = max(0.0, float(features.get("giveback") or 0.0))
    net_now = float(features.get("net") or 0.0)
    slp_now = float(features.get("slope") or 0.0)
    age_min = max(0.0, float(features.get("age_min") or 0.0))
    stp_u = str(setup or "").strip().upper()
    if mfe_now < _min_rollover_mfe(stp_u, age_min) or net_now <= 0.0 or slp_now > 0.0:
        return advantage
    ro_frac = day_progressive_rollover_frac(mfe_now)
    if stp_u in DAY_TREND_SETUPS and mfe_now < 0.0090:
        ro_frac = max(ro_frac, 0.44)
    live_obi = float(features.get("live_obi") or 0.0)
    live_flow = float(features.get("live_flow") or 0.0)
    if mfe_now >= 0.0040 and live_obi <= -0.30 and live_flow <= -0.30:
        ro_frac *= 0.80
    if gb_now >= ro_frac * mfe_now:
        return min(float(advantage), -1e-5)
    return advantage


def _aggregate_informed(
    informed: list[dict[str, Any]],
    *,
    engine_id: str,
    setup: str,
    features: dict[str, float] | None,
    age_sec: float,
    how: str,
) -> float:
    base_h = float(min(horizons_for(engine_id)))
    stp_u = str(setup or "").strip().upper()
    if how == "blended":
        adv = _blended_advantage(informed, base_h=base_h, age_sec=age_sec)
        return _apply_winner_rollover_guard(adv, features, setup=stp_u)
    if how == "tactical":
        is_market_fallback = (engine_id == "DAY_V2") and stp_u.endswith("__MARKET")
        if is_market_fallback:
            adv = _blended_advantage(informed, base_h=base_h, age_sec=age_sec)
        else:
            mfe_now = max(0.0, float((features or {}).get("mfe") or 0.0))
            mae_now = max(0.0, float((features or {}).get("mae") or 0.0))
            gb_now = max(0.0, float((features or {}).get("giveback") or 0.0))
            net_now = float((features or {}).get("net") or 0.0)
            ro_frac = day_progressive_rollover_frac(mfe_now)
            is_trend = (engine_id == "DAY_V2") and (stp_u in DAY_TREND_SETUPS)
            intact_trend = is_trend and not (mae_now >= 0.0110 and net_now < 0.0)
            intact_winner = age_sec > 0.0 and mfe_now >= 0.0030 and net_now > 0.0 and gb_now < ro_frac * mfe_now
            if intact_winner or intact_trend:
                max_h = DAY_TACTICAL_MAX_HORIZON_SEC if is_trend else 21600
                floor_fade = 0.55 if intact_winner else 0.30
                pool = [item for item in informed if int(item["horizon"]) <= max_h] or informed
                adv = max(float(item["value"]) * max(float(item.get("rem_fade", 1.0)), floor_fade) for item in pool)
            else:
                tact = [item for item in informed if int(item["horizon"]) <= DAY_TACTICAL_MAX_HORIZON_SEC] or informed
                adv = max(float(item["value"]) * float(item.get("rem_fade", 1.0)) for item in tact)
            slp_now = float((features or {}).get("slope") or 0.0)
            if age_sec >= 120.0 and mfe_now < 0.0015 and net_now <= -0.0105 and mae_now >= 0.0115 and slp_now <= 0.0:
                adv = min(float(adv), -1e-5)
        return _apply_winner_rollover_guard(adv, features, setup=stp_u)
    return max(float(item["value"]) for item in informed)


def surface_trace(
    db_path: str,
    engine: str,
    symbol: str,
    setup: str,
    regime: str,
    features: dict[str, float] | None,
    now: float,
    *,
    how: str = "best",
) -> dict[str, Any] | None:
    """Same surface read as ``surface_advantage``, with the horizon pieces kept."""
    informed: list[dict[str, Any]] = []
    engine_id = str(engine or "").upper()
    age_sec = max(0.0, float((features or {}).get("age_min") or 0.0)) * 60.0
    ridge = _load_ridge(db_path, engine_id)
    for horizon in horizons_for(engine_id):
        metric = metric_name(horizon)
        view = estimate(db_path, engine_id, symbol, setup, regime, metric, now=now, include_engine=True)
        evidence = float(view.get("level_weights", {}).get("engine") or 0.0)
        if evidence <= 0:
            continue
        posterior = float(view["mean"])
        fade_horizon = float(horizon)
        rem_fade = max(0.0, 1.0 - age_sec / fade_horizon) if fade_horizon > 0.0 else 1.0
        if posterior > 0.0:
            posterior = posterior * rem_fade
        ridge_dot = _ridge_dot(ridge.get(str(horizon)) or _blank_ridge(), features, now, engine_id, setup=setup)
        informed.append(
            {
                "horizon": int(horizon),
                "posterior": posterior,
                "ridge": ridge_dot,
                "evidence": evidence,
                "rem_fade": max(0.10, rem_fade),
                "value": posterior + ridge_dot,
            }
        )
    if not informed:
        return None
    advantage = _aggregate_informed(
        informed,
        engine_id=engine_id,
        setup=setup,
        features=features,
        age_sec=age_sec,
        how=how,
    )
    return {"advantage": float(advantage), "how": how, "horizons": informed, "coordinates": feature_vector(features)}


def surface_advantage(db_path: str, engine: str, symbol: str, setup: str, regime: str, features: dict[str, float] | None, now: float, *, how: str = "best") -> float | None:
    """Live read of the installed surface. None when this engine has no advantage rows."""
    trace = surface_trace(db_path, engine, symbol, setup, regime, features, now, how=how)
    return None if trace is None else float(trace["advantage"])


def _model_key(engine_id: str) -> str:
    return f"{SURFACE_MODEL}@{current_economic_version(engine_id)}"


def _load_ridge(db_path: str, engine_id: str) -> dict[str, Any]:
    import copy

    from backend.services.adaptive_learning import _connect, _db_stamp

    ckey = (*_db_stamp(db_path), engine_id)
    now_mono = time.monotonic()
    hit = _RIDGE_CACHE.get(ckey)
    if hit is not None and (now_mono - hit[0]) < 2.0:
        return copy.deepcopy(hit[1])
    try:
        conn = _connect(db_path)
    except Exception:
        return {}
    try:
        row = conn.execute("SELECT payload FROM adaptive_linear_model WHERE engine_id=? AND model=?", (engine_id, _model_key(engine_id))).fetchone()
    except Exception:
        return {}
    finally:
        conn.close()
    if len(_RIDGE_CACHE) > 32:
        _RIDGE_CACHE.clear()
    if not row or not row["payload"]:
        _RIDGE_CACHE[ckey] = (now_mono, {})
        return {}
    try:
        payload = json.loads(row["payload"])
    except (TypeError, ValueError):
        return {}
    res = (payload.get("horizons") or {}) if isinstance(payload, dict) else {}
    _RIDGE_CACHE[ckey] = (now_mono, res)
    return copy.deepcopy(res)


def record_advantage(
    db_path: str,
    *,
    engine: str,
    symbol: str,
    setup: str,
    regime: str,
    horizon: int,
    features: dict[str, float],
    advantage: float,
    weight: float,
    now: float,
    conn: Any = None,
) -> bool:
    """Fold one horizon advantage into the live surface. Does not touch entry metrics.

    With ``conn`` both writes join the caller's transaction and are not committed here."""
    from backend.services.adaptive_learning import _connect

    engine_id = str(engine or "").upper()
    ok = observe(
        db_path,
        engine=engine_id,
        symbol=symbol,
        setup=setup,
        regime=regime,
        metric=metric_name(horizon),
        value=float(advantage),
        strategy_version=current_strategy_version(engine_id),
        now=now,
        weight=weight,
        conn=conn,
    )
    if not ok:
        return False
    own = conn is None
    if own:
        conn = _connect(db_path)
    try:
        key = _model_key(engine_id)
        row = conn.execute("SELECT payload FROM adaptive_linear_model WHERE engine_id=? AND model=?", (engine_id, key)).fetchone()
        try:
            payload = json.loads(row["payload"]) if row and row["payload"] else {}
        except (TypeError, ValueError):
            payload = {}
        if not isinstance(payload, dict):
            payload = {}
        horizons = payload.setdefault("horizons", {})
        stats = horizons.get(str(int(horizon))) or _blank_ridge()
        _update_ridge(stats, features, float(advantage), float(weight), float(now), engine_id)
        horizons[str(int(horizon))] = stats
        conn.execute(
            """
            INSERT INTO adaptive_linear_model (engine_id, model, payload, updated_at)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(engine_id, model) DO UPDATE SET payload=excluded.payload, updated_at=excluded.updated_at
            """,
            (engine_id, key, json.dumps(payload, separators=(",", ":")), time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now))),
        )
        if own:
            conn.commit()
    finally:
        if own:
            conn.close()
    _RIDGE_CACHE.clear()
    return True


def install_surface(target_db: str, state_db: str, inventory: dict[str, Any], *, how: str, engines: tuple[str, ...] = ("DAY_V2", "SCALP_V2")) -> dict[str, int]:
    """Copy advantage rows and the ridge. Trades, fills and entry metrics stay."""
    import sqlite3

    from backend.services.adaptive_learning import _connect, _invalidate_adaptive_caches

    _connect(target_db).close()
    src = sqlite3.connect(state_db, timeout=30.0)
    dst = sqlite3.connect(target_db, timeout=30)
    metrics = tuple(metric_name(horizon) for horizon in HOLD_ADVANTAGE_HORIZONS)
    placeholders = ",".join("?" for _ in metrics)
    try:
        dst.execute(
            """
            CREATE TABLE IF NOT EXISTS continuation_learning_meta (
                engine_id TEXT NOT NULL,
                economic_version TEXT NOT NULL,
                learning_version TEXT NOT NULL,
                source TEXT NOT NULL,
                anchor_commit TEXT NOT NULL,
                anchor_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                observations INTEGER NOT NULL,
                PRIMARY KEY (engine_id, economic_version)
            )
            """
        )
        installed = dict.fromkeys(engines, 0)
        dst.execute("BEGIN IMMEDIATE")
        for engine in engines:
            version = current_economic_version(engine)
            dst.execute(
                f"DELETE FROM adaptive_metric_state WHERE engine_id=? AND economic_version=? AND metric IN ({placeholders})",
                (engine, version, *metrics),
            )
            rows = src.execute(
                f"""
                SELECT engine_id, economic_version, symbol, setup, regime, metric, n, ewma, m2, updated_at
                FROM adaptive_metric_state
                WHERE engine_id=? AND economic_version=? AND metric IN ({placeholders})
                """,
                (engine, version, *metrics),
            ).fetchall()
            dst.executemany(
                """
                INSERT INTO adaptive_metric_state
                (engine_id, economic_version, symbol, setup, regime, metric, n, ewma, m2, updated_at)
                VALUES (?,?,?,?,?,?,?,?,?,?)
                """,
                rows,
            )
            installed[engine] = len(rows)
            model = src.execute("SELECT payload, updated_at FROM adaptive_linear_model WHERE engine_id=? AND model=?", (engine, _model_key(engine))).fetchone()
            if model:
                dst.execute(
                    """
                    INSERT INTO adaptive_linear_model (engine_id, model, payload, updated_at)
                    VALUES (?, ?, ?, ?)
                    ON CONFLICT(engine_id, model) DO UPDATE SET payload=excluded.payload, updated_at=excluded.updated_at
                    """,
                    (engine, _model_key(engine), model[0], model[1]),
                )
            info = inventory.get(engine) or {}
            dst.execute(
                """
                INSERT INTO continuation_learning_meta
                (engine_id, economic_version, learning_version, source, anchor_commit, anchor_at, updated_at, observations)
                VALUES (?,?,?,?,?,?,?,?)
                ON CONFLICT(engine_id, economic_version) DO UPDATE SET
                    learning_version=excluded.learning_version,
                    source=excluded.source,
                    anchor_commit=excluded.anchor_commit,
                    anchor_at=excluded.anchor_at,
                    updated_at=excluded.updated_at,
                    observations=excluded.observations
                """,
                (
                    engine,
                    version,
                    ADVANTAGE_VERSION,
                    f"horizon_hold_advantage:{how}",
                    str(info.get("anchor_commit") or ""),
                    str(info.get("anchor_at") or ""),
                    time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    int(info.get("observations") or 0),
                ),
            )
        dst.execute("COMMIT")
        _RIDGE_CACHE.clear()
        _META_CACHE.clear()
        _invalidate_adaptive_caches()
    except Exception:
        dst.execute("ROLLBACK")
        raise
    finally:
        src.close()
        dst.close()
    from backend.services.continuation_checkpoint import sync_checkpoint_if_present

    for engine in engines:
        sync_checkpoint_if_present(target_db, engine)
    return installed
