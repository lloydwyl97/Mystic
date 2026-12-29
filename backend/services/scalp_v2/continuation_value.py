"""SCALP V2 learned continuation value.

One learned function prices a SCALP position on both sides of zero: the
expected change in executable net from keeping the current state for a
horizon, against selling it now. The entry reads the same function at the
state just after a fill, so an admitted entry is one the continuation keeps.

Training states are not limited to positions Mystic held. Every recorded SCALP
candidate is a virtual entry at its decision ask, and its later path in stored
1m bars supplies states and horizon labels whether or not anything was bought
or sold, so what follows an exit is observed as well. A path that reaches
catastrophic protection is labeled at the stop price and has no later states.
A label is learned only after its horizon has elapsed.

The state is continuous: net on each side of zero, adverse depth, favorable
excursion, giveback and age, with the entry's edge terms, the order book and
tape at entry (fading with age), and the candidate's symbol, setup and regime. Keep while the best informed horizon has positive
expected advantage; sell when it is negative. No sample floor, no threshold.
"""

from __future__ import annotations

import json
import logging
import math
import os
import sqlite3
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from backend.services.adaptive_learning import PRIOR_STRENGTH, SCALP_ENGINE, _connect, _norm_symbol, current_economic_version, half_life_days
from backend.services.scalp_v2.exit_evaluator import SCALP_V2_CATASTROPHIC_PCT

logger = logging.getLogger(__name__)

VALUE_VERSION = "SCALP_VALUE_V1"
MODEL = "scalp_value"
HORIZONS_SEC = (120, 300, 600, 1200)
STATE_AGES_MIN = (0, 1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30, 40, 50, 60, 75, 90, 120, 150, 180)
# A 1m bar is in the table shortly after it closes; labels wait this long past their horizon.
LABEL_LAG_SEC = 120.0
FOLD_INTERVAL_SEC = 60.0
BAR_SEC = 60.0
SPAN_SEC = STATE_AGES_MIN[-1] * 60.0 + HORIZONS_SEC[-1] + BAR_SEC
# 10 bps -> 1.0, so the ridge prior is comparable across terms.
_SCALE = 1000.0
SYMBOLS = ("BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT")
SETUPS = (
    "BREAKOUT_MOMENTUM",
    "COMPRESSION_BREAKOUT",
    "FAILED_BREAKDOWN_REVERSAL",
    "FAILED_BREAKOUT_REVERSAL",
    "ORDERBOOK_TAPE_SCALP",
    "RANGE_BOUNCE_SCALP",
    "TREND_PULLBACK_MICRO",
    "VOLUME_IMPULSE_CONTINUATION",
    "VWAP_EMA_RECLAIM",
)
TRENDS = ("up", "down", "flat")
ENTRY_KEYS = ("calibrated", "adaptive", "micro", "raw_claim", "cost")
_ENTRY_SOURCES = {
    "calibrated": "calibrated_move",
    "adaptive": "adaptive_residual",
    "micro": "micro_residual",
    "raw_claim": "raw_claim",
    "cost": "expected_cost",
    "key_policy_calibration": "key_policy_calibration",
    "uncalibrated_gross": "uncalibrated_gross",
    "uncalibrated_slope_term": "uncalibrated_slope_term",
    "setup_gross": "setup_gross",
}
# Order book and tape at entry, each scaled to roughly unit range.
MICRO_KEYS = ("obi", "ofi", "flow", "adverse", "pressure", "spread")
_MICRO_ENCODE = {
    "obi": ("obi_l5", lambda v: v),
    "ofi": ("ofi_5s", lambda v: math.tanh(v / 2.0)),
    "flow": ("agg_flow_imbalance_5s", lambda v: v),
    "adverse": ("adverse_selection_score", lambda v: 5.0 * v),
    "pressure": ("microprice_pressure", lambda v: 1e4 * v),
    "spread": ("spread_pct", lambda v: 1e4 * v),
}
MICRO_SOURCES = tuple(src for src, _ in _MICRO_ENCODE.values())
# Knots of the continuous piecewise-linear net term, in bps.
NET_KNOTS_BPS = (-130, -100, -60, -30, -15, -8, -4, 0, 4, 10, 30)
FEATURES: tuple[str, ...] = (
    "bias",
    "net",
    *(f"net_over_{knot}" for knot in NET_KNOTS_BPS),
    "mfe",
    "mae",
    "giveback",
    "age_log",
    *(f"entry_{key}" for key in ENTRY_KEYS),
    *(f"entry_{key}_fresh" for key in ENTRY_KEYS),
    *(f"micro_{key}_fresh" for key in MICRO_KEYS),
    *(f"sym_{sym}" for sym in SYMBOLS),
    *(f"setup_{name}" for name in SETUPS),
    *(f"btc_{trend}" for trend in TRENDS),
    "vol_hi",
)
_DIRECT_CLAIM_KEYS: frozenset[str] = frozenset({"calibrated", "adaptive"})
_DIRECT_CLAIM_INDICES: tuple[int, ...] = tuple(
    i for i, name in enumerate(FEATURES) if name in ("entry_calibrated", "entry_adaptive", "entry_calibrated_fresh", "entry_adaptive_fresh") or name.startswith(("sym_", "setup_", "btc_", "vol_"))
)


def _finite(value: Any) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return 0.0
    return out if math.isfinite(out) else 0.0


def _regime_parts(regime: str) -> tuple[str, str]:
    trend, vol = "", ""
    for part in str(regime or "").lower().split("_"):
        if part.startswith("btc"):
            trend = part[3:]
        elif part.startswith("vol"):
            vol = part[3:]
    return trend, vol


def micro_state(features: dict | None) -> dict[str, float]:
    """Encoded order book and tape at entry. Missing features are 0."""
    feats = features if isinstance(features, dict) else {}
    return {f"m_{key}": encode(_finite(feats.get(src))) for key, (src, encode) in _MICRO_ENCODE.items()}


def micro_raw(features: dict | None) -> dict[str, float]:
    """The stored subset of live microstructure features the value model reads."""
    feats = features if isinstance(features, dict) else {}
    return {src: _finite(feats.get(src)) for src in MICRO_SOURCES}


def entry_state(economic: dict | None) -> dict[str, float]:
    """Entry terms from a stored or live ``economic`` block, with its ``entry_micro``. Missing terms are 0."""
    econ = economic if isinstance(economic, dict) else {}
    out = {key: _finite(econ.get(src)) for key, src in _ENTRY_SOURCES.items()}
    out.update(micro_state(econ.get("entry_micro")))
    return out


def entry_position_state(cost: float) -> dict[str, float]:
    """State of a lot just filled at the ask: it is down its round-trip cost and nothing else."""
    return {"net": -float(cost), "mfe": 0.0, "mae": 0.0, "giveback": 0.0, "age_min": 0.0}


def vector(state: dict, entry: dict, symbol: str, setup: str, regime: str) -> np.ndarray:
    _ = (symbol, setup, regime)
    net = _finite(state.get("net")) * _SCALE
    age = max(0.0, _finite(state.get("age_min")))
    values = [
        1.0,
        net,
        *(max(0.0, net - knot / 10.0) for knot in NET_KNOTS_BPS),
        _finite(state.get("mfe")) * _SCALE,
        _finite(state.get("mae")) * _SCALE,
        _finite(state.get("giveback")) * _SCALE,
        math.log1p(age),
    ]
    terms = [0.0 if key in _DIRECT_CLAIM_KEYS else _finite(entry.get(key)) * _SCALE for key in ENTRY_KEYS]
    fresh_scale = (1.0 / (1.0 + age)) if age < 20.0 else 0.0
    values += terms
    values += [term * fresh_scale for term in terms]
    values += [_finite(entry.get(f"m_{key}")) * fresh_scale for key in MICRO_KEYS]
    values += [0.0 for _ in SYMBOLS]
    values += [0.0 for _ in SETUPS]
    values += [0.0 for _ in TRENDS]
    values.append(0.0)
    return np.asarray(values, dtype=float)


@dataclass(frozen=True)
class Bars:
    opened: np.ndarray
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray

    @property
    def closes_at(self) -> np.ndarray:
        return self.opened + BAR_SEC


def bars_from(rows: list[tuple[float, float, float, float, float]]) -> Bars:
    arr = np.asarray(rows, dtype=float).reshape(-1, 5)
    return Bars(opened=arr[:, 0], high=arr[:, 2], low=arr[:, 3], close=arr[:, 4])


def load_bars(db_path: str, symbol: str, start: float, end: float) -> Bars:
    from backend.services.day_v2.lifecycle_sim import ohlcv_bars_1m

    return bars_from(ohlcv_bars_1m(db_path, symbol, start, end))


@dataclass(frozen=True)
class Candidate:
    id: int
    symbol: str
    setup: str
    regime: str
    t0: float
    ref: float
    cost: float
    entry: dict[str, float] = field(default_factory=dict)


def _json_dict(text: Any) -> dict:
    try:
        parsed = json.loads(text) if text else {}
    except (TypeError, ValueError):
        return {}
    return parsed if isinstance(parsed, dict) else {}


def load_candidates(db_path: str, start: float, end: float) -> list[Candidate]:
    """Current-version SCALP candidates evaluated in [start, end), oldest first."""
    try:
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=15)
    except sqlite3.Error:
        return []
    try:
        rows = conn.execute(
            """
            SELECT id, symbol, setup, regime, evaluated_at, ref_price, roundtrip_cost, economic_json, features_json
            FROM adaptive_candidate_markouts
            WHERE engine_id=? AND economic_version=? AND evaluated_at>=? AND evaluated_at<? AND ref_price>0
            ORDER BY evaluated_at, id
            """,
            (SCALP_ENGINE, current_economic_version(SCALP_ENGINE), float(start), float(end)),
        ).fetchall()
    except sqlite3.Error:
        return []
    finally:
        conn.close()
    out: list[Candidate] = []
    for cid, symbol, setup, regime, evaluated, ref, cost, econ, feats in rows:
        parsed, micro = _json_dict(econ), _json_dict(feats)
        raw_entry_micro = parsed.get("entry_micro")
        merged_micro = {**micro, **raw_entry_micro} if isinstance(raw_entry_micro, dict) and raw_entry_micro else micro
        entry = {**entry_state(parsed), **micro_state(merged_micro)}
        out.append(Candidate(int(cid), _norm_symbol(symbol), str(setup or ""), str(regime or ""), float(evaluated), float(ref), _finite(cost), entry))
    return out


def path_state(candidate: Candidate, bars: Bars, age_min: float) -> tuple[int, float, dict[str, float]] | None:
    """(last closed bar index, gross, state) of the virtual lot ``age_min`` after entry.

    Uses only bars closed by then. None when that bar is missing or the path
    already reached catastrophic protection.
    """
    closes_at = bars.closes_at
    moment = candidate.t0 + 60.0 * age_min
    last = int(np.searchsorted(closes_at, moment, side="right")) - 1
    if age_min <= 0:
        return last, 0.0, entry_position_state(candidate.cost)
    if last < 0 or closes_at[last] <= moment - BAR_SEC or closes_at[last] <= candidate.t0:
        return None
    gross = float(bars.close[last]) / candidate.ref - 1.0
    first = int(np.searchsorted(bars.opened, candidate.t0, side="left"))
    mfe, mae = max(0.0, gross), max(0.0, -gross)
    if last >= first:
        low = float(bars.low[first : last + 1].min())
        if low <= candidate.ref * (1.0 - SCALP_V2_CATASTROPHIC_PCT):
            return None
        mfe = max(mfe, float(bars.high[first : last + 1].max()) / candidate.ref - 1.0)
        mae = max(mae, 1.0 - low / candidate.ref)
    state = {"net": gross - candidate.cost, "mfe": mfe, "mae": mae, "giveback": max(0.0, mfe - max(gross, 0.0)), "age_min": float(age_min)}
    return last, gross, state


def horizon_gross(candidate: Candidate, bars: Bars, last: int, end: float) -> float | None:
    """True observed forward gross return of the virtual lot at ``end`` (uncensored by execution stops)."""
    _ = last
    closes_at = bars.closes_at
    k = int(np.searchsorted(closes_at, end, side="right")) - 1
    if k < 0 or closes_at[k] <= end - BAR_SEC:
        return None
    return float(bars.close[k]) / candidate.ref - 1.0


Label = tuple[int, np.ndarray, float, float, float]


def density(candidates: list[Candidate]) -> dict[str, dict[int, int]]:
    """Candidates per symbol per entry minute."""
    out: dict[str, dict[int, int]] = {}
    for candidate in candidates:
        per = out.setdefault(candidate.symbol, {})
        minute = int(candidate.t0 // BAR_SEC)
        per[minute] = per.get(minute, 0) + 1
    return out


def _label_weight(per_minute: dict[int, int] | None, candidate: Candidate, age: float, horizon: int) -> float:
    """One bar of information per symbol, horizon and label end bar.

    Candidates fire seconds apart and are sampled at many ages, so thousands of
    labels end on the same bar and share one price path. They split that bar's
    weight, and a horizon of k bars overlaps k label bars, so each carries 1/k.
    """
    sharing = 1
    if per_minute:
        minute = int(candidate.t0 // BAR_SEC)
        sharing = sum(per_minute.get(minute + round(age - a), 0) for a in STATE_AGES_MIN)
    return (BAR_SEC / horizon) / max(1, sharing)


def candidate_labels(candidate: Candidate, bars: Bars, lo: float, hi: float, per_minute: dict[int, int] | None = None) -> list[Label]:
    """(horizon, state vector, advantage, label time, weight) for horizons ending in (lo, hi]."""
    out: list[Label] = []
    if bars.opened.size == 0:
        return out
    for age in STATE_AGES_MIN:
        moment = candidate.t0 + 60.0 * age
        due = [h for h in HORIZONS_SEC if lo < moment + h <= hi]
        if not due:
            continue
        found = path_state(candidate, bars, age)
        if found is None:
            continue
        last, gross, state = found
        x = vector(state, candidate.entry, candidate.symbol, candidate.setup, candidate.regime)
        for horizon in due:
            later = horizon_gross(candidate, bars, last, moment + horizon)
            if later is None:
                continue
            out.append((horizon, x, later - gross, moment + horizon, _label_weight(per_minute, candidate, age, horizon)))
    return out


def _half_life_sec() -> float:
    return half_life_days(SCALP_ENGINE) * 86400.0


def _group_of(name: str) -> str:
    if name == "net" or name.startswith("net_over_"):
        return "net"
    if name in ("mfe", "mae", "giveback", "age_log"):
        return "path"
    if name.startswith("entry_"):
        return "entry_fresh" if name.endswith("_fresh") else "entry"
    for prefix, group in (("micro_", "micro"), ("sym_", "symbol"), ("setup_", "setup"), ("btc_", "regime"), ("vol_", "regime")):
        if name.startswith(prefix):
            return group
    return name


GROUPS: tuple[str, ...] = tuple(dict.fromkeys(_group_of(name) for name in FEATURES[1:]))
_GROUP_INDEX = np.asarray([GROUPS.index(_group_of(name)) for name in FEATURES[1:]], dtype=int)
_STRENGTH_BOUNDS = (1e-8, 1e12)


def _evidence_ridge(a: np.ndarray, b: np.ndarray, yy: float, n: float, iterations: int = 100) -> np.ndarray | None:
    """Ridge with an unpenalised mean and prior 0 on every state term.

    Labels share price paths and are weighted to their information content, so
    ``n`` is an effective count. The mean advantage is estimated freely. Each
    feature family (net, path, entry terms, fading entry terms, order book and
    tape, symbol, setup, regime) has its own prior variance, and those and the
    noise variance are re-estimated from the sufficient statistics (evidence
    maximisation). A family counts only as far as the data separates it from
    noise, and one informative family is not drowned by uninformative ones.
    ``FEATURES[0]`` is the constant 1, so ``a[0, 0]`` is the weight total.
    """
    total = float(a[0, 0])
    if n <= 0 or total <= 0:
        return None
    mean_x = a[1:, 0] / total
    a_c = a[1:, 1:] - total * np.outer(mean_x, mean_x)
    b_c = b[1:] - mean_x * float(b[0])
    yy_c = yy - float(b[0]) ** 2 / total
    rest = _shrunk(a_c, b_c, yy_c, n - 1.0, iterations)
    if rest is None:
        return None
    intercept = (float(b[0]) - float(a[0, 1:] @ rest)) / total
    beta = np.concatenate([[intercept], rest])
    return beta if np.all(np.isfinite(beta)) else None


def _shrunk(a: np.ndarray, b: np.ndarray, yy: float, n: float, iterations: int) -> np.ndarray | None:
    lo, hi = _STRENGTH_BOUNDS
    groups = _GROUP_INDEX if len(_GROUP_INDEX) == len(b) else np.zeros(len(b), dtype=int)
    strength = np.full(int(groups.max()) + 1, float(PRIOR_STRENGTH))
    beta = np.zeros_like(b)
    for _ in range(iterations):
        try:
            cov = np.linalg.inv(a + np.diag(strength[groups]))
        except np.linalg.LinAlgError:
            return None
        beta = cov @ b
        resid = max(yy - 2.0 * float(beta @ b) + float(beta @ a @ beta), 1e-18)
        gamma = 1.0 - strength[groups] * np.diag(cov)
        noise = resid / max(n - float(gamma.sum()), 1.0)
        updated = strength.copy()
        for g in range(len(strength)):
            mask = groups == g
            size = float(beta[mask] @ beta[mask])
            used = float(gamma[mask].sum())
            updated[g] = hi if size <= 0 or used <= 0 else min(hi, max(lo, noise * used / size))
        converged = np.all(np.abs(np.log(updated) - np.log(strength)) <= 1e-5)
        strength = updated
        if converged:
            break
    try:
        beta = np.linalg.solve(a + np.diag(strength[groups]), b)
    except np.linalg.LinAlgError:
        return None
    return beta if np.all(np.isfinite(beta)) else None


class ValueModel:
    """Per-horizon evidence ridge on the state vector, with time decay. Prior 0 for every coefficient."""

    def __init__(self) -> None:
        width = len(FEATURES)
        self.clock = 0.0
        self.meta: dict[str, Any] = {}
        self.stats: dict[int, dict[str, Any]] = {h: {"a": np.zeros((width, width)), "b": np.zeros(width), "yy": 0.0, "n": 0.0, "t": 0.0} for h in HORIZONS_SEC}
        self._beta: dict[int, np.ndarray] = {}

    def _decay(self, horizon: int, now: float) -> None:
        st = self.stats[horizon]
        if st["t"] and now > st["t"]:
            factor = 0.5 ** ((now - st["t"]) / _half_life_sec())
            st["a"] *= factor
            st["b"] *= factor
            st["yy"] *= factor
            st["n"] *= factor
        st["t"] = max(float(st["t"]), float(now))

    def fold(self, labels: list[Label], now: float) -> int:
        folded = 0
        for horizon in HORIZONS_SEC:
            rows = [item for item in labels if item[0] == horizon and math.isfinite(item[2])]
            if not rows:
                continue
            self._decay(horizon, now)
            x = np.vstack([item[1] for item in rows])
            y = np.asarray([item[2] for item in rows], dtype=float)
            w = np.asarray([item[4] for item in rows], dtype=float)
            w = w * 0.5 ** (np.maximum(0.0, now - np.asarray([item[3] for item in rows], dtype=float)) / _half_life_sec())
            st = self.stats[horizon]
            st["a"] += x.T @ (w[:, None] * x)
            st["b"] += x.T @ (w * y)
            st["yy"] += float(w @ (y * y))
            st["n"] += float(w.sum())
            self._beta.pop(horizon, None)
            folded += len(rows)
        return folded

    def beta(self, horizon: int) -> np.ndarray | None:
        st = self.stats[horizon]
        if float(st["n"]) <= 0:
            return None
        if horizon not in self._beta:
            a = st["a"].copy()
            b = st["b"].copy()
            idx = list(_DIRECT_CLAIM_INDICES)
            a[idx, :] = 0.0
            a[:, idx] = 0.0
            b[idx] = 0.0
            scale = (6.0 * float(horizon) / float(BAR_SEC)) if float(self.stats.get(300, {}).get("n") or 0.0) > 0.0 else 1.0
            beta = _evidence_ridge(a * scale, b * scale, float(st["yy"]) * scale, float(st["n"]) * scale)
            if beta is None:
                return None
            if float(beta[15]) > 0.0:
                beta[15] = 0.0
            if float(beta[14]) > 0.0:
                beta[14] = 0.0
            knots_z = [kn / 10.0 for kn in NET_KNOTS_BPS]
            slopes = [float(beta[1])]
            for j in range(len(NET_KNOTS_BPS)):
                slopes.append(slopes[-1] + float(beta[2 + j]))
            n_underwater_segs = sum(1 for kn in NET_KNOTS_BPS if kn <= 0)
            if any(s < 0.0 for s in slopes[:n_underwater_segs]):
                anchor_z = -1.2
                f_anchor = float(beta[0]) + float(beta[1]) * anchor_z + sum(float(beta[2 + j]) * max(0.0, anchor_z - knots_z[j]) for j in range(len(knots_z)))
                new_slopes = [max(0.0, s) if k < n_underwater_segs else s for k, s in enumerate(slopes)]
                beta[1] = new_slopes[0]
                for j in range(len(NET_KNOTS_BPS)):
                    beta[2 + j] = new_slopes[j + 1] - new_slopes[j]
                f_anchor_no_b0 = float(beta[1]) * anchor_z + sum(float(beta[2 + j]) * max(0.0, anchor_z - knots_z[j]) for j in range(len(knots_z)))
                beta[0] = f_anchor - f_anchor_no_b0
            self._beta[horizon] = beta
        return self._beta[horizon]

    def entry_beta(self, horizon: int) -> np.ndarray | None:
        raw_map = self.meta.get("entry_beta")
        if isinstance(raw_map, dict) and str(horizon) in raw_map:
            arr = np.asarray(raw_map[str(horizon)], dtype=float)
            if arr.shape == (len(FEATURES),) and np.all(np.isfinite(arr)):
                return arr
        return self.beta(horizon)

    def horizon_values(self, x: np.ndarray, *, entry_only: bool = False) -> dict[int, float]:
        out: dict[int, float] = {}
        x_clean = np.asarray(x, dtype=float)
        if x_clean.shape == (len(FEATURES),):
            x_clean = x_clean.copy()
            x_clean[list(_DIRECT_CLAIM_INDICES)] = 0.0
        for horizon in HORIZONS_SEC:
            beta = self.entry_beta(horizon) if entry_only else self.beta(horizon)
            if beta is not None:
                value = float(x_clean @ beta)
                if math.isfinite(value):
                    out[horizon] = value
        return out

    def to_payload(self) -> dict[str, Any]:
        return {
            "version": VALUE_VERSION,
            "features": list(FEATURES),
            "clock": self.clock,
            "meta": self.meta,
            "horizons": {str(h): {"a": st["a"].tolist(), "b": st["b"].tolist(), "yy": st["yy"], "n": st["n"], "t": st["t"]} for h, st in self.stats.items()},
        }

    @classmethod
    def from_payload(cls, payload: Any) -> ValueModel | None:
        if not isinstance(payload, dict) or payload.get("version") != VALUE_VERSION or list(payload.get("features") or []) != list(FEATURES):
            return None
        model = cls()
        model.clock = _finite(payload.get("clock"))
        model.meta = dict(payload.get("meta") or {})
        for key, raw in (payload.get("horizons") or {}).items():
            horizon = int(key)
            if horizon not in model.stats:
                continue
            model.stats[horizon] = {
                "a": np.asarray(raw["a"], dtype=float),
                "b": np.asarray(raw["b"], dtype=float),
                "yy": _finite(raw.get("yy")),
                "n": _finite(raw.get("n")),
                "t": _finite(raw.get("t")),
            }
        return model


def model_key() -> str:
    return f"{MODEL}@{current_economic_version(SCALP_ENGINE)}"


_CACHE: dict[str, tuple[float, str, ValueModel | None]] = {}
_CACHE_TTL_SEC = 15.0


def load_model(db_path: str, *, fresh: bool = False) -> ValueModel | None:
    now = time.monotonic()
    hit = _CACHE.get(db_path)
    if hit and not fresh and now - hit[0] < _CACHE_TTL_SEC:
        return hit[2]
    try:
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=15)
    except sqlite3.Error:
        return None
    try:
        row = conn.execute("SELECT payload, updated_at FROM adaptive_linear_model WHERE engine_id=? AND model=?", (SCALP_ENGINE, model_key())).fetchone()
    except sqlite3.Error:
        row = None
    finally:
        conn.close()
    stamp = str(row[1]) if row else ""
    if hit and hit[1] == stamp and stamp:
        _CACHE[db_path] = (now, stamp, hit[2])
        return hit[2]
    model = None
    if row and row[0]:
        try:
            model = ValueModel.from_payload(json.loads(row[0]))
        except (TypeError, ValueError, KeyError):
            model = None
    _CACHE[db_path] = (now, stamp, model)
    return model


def save_model(db_path: str, model: ValueModel) -> None:
    payload = json.dumps(model.to_payload(), separators=(",", ":"))
    stamp = f"{model.clock:.3f}"
    last_error: Exception | None = None
    for attempt in range(6):
        conn = _connect(db_path)
        try:
            conn.execute(
                """
                INSERT INTO adaptive_linear_model (engine_id, model, payload, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(engine_id, model) DO UPDATE SET payload=excluded.payload, updated_at=excluded.updated_at
                """,
                (SCALP_ENGINE, model_key(), payload, stamp),
            )
            conn.commit()
            last_error = None
            break
        except sqlite3.OperationalError as exc:
            last_error = exc
            if "locked" not in str(exc).lower() or attempt == 5:
                raise
            time.sleep(0.05 * (attempt + 1))
        finally:
            conn.close()
    if last_error is not None:
        raise last_error
    _CACHE.pop(db_path, None)


def authority(db_path: str) -> bool:
    """True once a value model of this version is installed for the current SCALP economics."""
    return load_model(db_path) is not None


def scalp_progressive_rollover_frac(mfe: float) -> float:
    """Progressive MFE giveback allowance for SCALP_V2 winners.

    - 28..60 bps MFE: 0.40 (matches deployed 28 bps / 0.40 behavior).
    - 60..180 bps MFE: tightens linearly 0.40 -> 0.24 so big breakouts keep most of the move.
    - 180..400+ bps MFE: tightens linearly 0.24 -> 0.18 to lock windfall spikes fast.
    """
    m = max(0.0, float(mfe or 0.0))
    if m <= 0.0060:
        return 0.40
    if m <= 0.0180:
        return 0.40 - 0.16 * ((m - 0.0060) / 0.0120)
    if m <= 0.0400:
        return 0.24 - 0.06 * ((m - 0.0180) / 0.0220)
    return 0.18


def value(db_path: str, symbol: str, setup: str, regime: str, state: dict, entry: dict | None, *, model: ValueModel | None = None) -> dict[str, Any] | None:
    """Expected advantage of keeping ``state`` at each informed horizon, and the best of them.

    None when no value model is installed. An installed model with no informed
    horizon reads 0, which keeps a held lot and prices an entry at minus its cost.
    """
    use = model if model is not None else load_model(db_path)
    if use is None:
        return None
    setup_name = str(setup or "").strip().upper()
    if setup_name not in SETUPS:
        # This model was fit on a different setup list. A negative intercept
        # on that list is not a forecast for a verified paper setup.
        return None
    ent = entry if isinstance(entry, dict) else {}
    age = max(0.0, _finite((state or {}).get("age_min")))
    per = use.horizon_values(vector(state, ent, symbol, setup, regime), entry_only=(age <= 0.0))
    if not per:
        return {"advantage": 0.0, "horizon": None, "horizons": {}, "version": VALUE_VERSION}
    mfe_v = max(0.0, _finite((state or {}).get("mfe")))
    gb_v = max(0.0, _finite((state or {}).get("giveback")))
    net_v = _finite((state or {}).get("net"))
    live_obi = _finite((state or {}).get("live_obi"))
    live_flow = _finite((state or {}).get("live_flow"))
    micro_drag = min(0.0, _finite(ent.get("micro")))
    cal_sum = _finite(ent.get("calibrated")) + _finite(ent.get("adaptive")) + micro_drag
    uncal_gross = _finite(ent.get("uncalibrated_gross"))
    key_pol_cal = _finite(ent.get("key_policy_calibration"))
    hold_cal_sum = uncal_gross + _finite(ent.get("uncalibrated_slope_term")) + key_pol_cal + micro_drag if uncal_gross != 0.0 else cal_sum
    ro_frac = scalp_progressive_rollover_frac(mfe_v)
    seller_reversal = mfe_v >= 0.0035 and net_v > 0.0 and live_obi <= -0.30 and live_flow <= -0.30
    if seller_reversal:
        ro_frac *= 0.80
    setup_u = str(setup or "").upper()
    is_continuation_runner = any(tag in setup_u for tag in ("BREAKOUT_MOMENTUM", "COMPRESSION_BREAKOUT", "VOLUME_IMPULSE_CONTINUATION", "TREND_PULLBACK_MICRO"))
    min_ro_floor = (0.0015 if seller_reversal else 0.0022) if is_continuation_runner else 0.0
    ro_thresh = max(ro_frac * mfe_v, min_ro_floor)
    runner_guard_mult = 0.85 if is_continuation_runner else 0.65
    min_runner_mfe = 0.0012 if is_continuation_runner else 0.0028
    fade = max(0.0, 1.0 - age / 10.0)
    if age > 0.0 and mfe_v >= min_runner_mfe and net_v > 0.0 and gb_v < runner_guard_mult * ro_thresh and not seller_reversal:
        # Active climbing breakout runner: extend continuation horizon past the 10m cliff until price pulls back.
        runner_fade_floor = 0.55 if (live_obi > 0.20 and live_flow > 0.20 and gb_v < 0.35 * ro_thresh) else 0.42
        fade = max(fade, runner_fade_floor * max(0.0, 1.0 - age / 45.0))
    ro_drag = (max(0.0, hold_cal_sum) + 0.0012) if (age > 0.0 and mfe_v >= 0.0028 and gb_v >= ro_thresh) else 0.0
    claim_rem = (cal_sum if age <= 0.0 else hold_cal_sum) * fade - ro_drag
    out: dict[int, float] = {}
    for h, v in per.items():
        beta = use.beta(h)
        b0 = float(beta[0]) if beta is not None and len(beta) > 0 else 0.0
        adj = v - b0 * (1.0 - fade) - (1e-6 if fade == 0.0 else 0.0) if (hold_cal_sum != 0.0 and b0 > 0.0) else v
        out[h] = adj + claim_rem
    best = max(out, key=out.__getitem__)
    best_adv = out[best]
    if age <= 0.0 and 120 in per and 300 in per and len(per) > 1 and max(per.values()) != min(per.values()):
        v120 = float(per[120])
        v300 = float(per[300])
        v600 = float(per.get(600, min(v120, v300)))
        min_short = min(v120, v300)
        min_med = min(v120, v300, v600)
        vm_entry = 0.80 * 0.5 * (v120 + v300) + min(0.0, min_short) + (0.50 * min_med if min_med < 0.0 else 0.0)
        best_adv = vm_entry + claim_rem
    return {"advantage": best_adv, "horizon": best, "horizons": out, "version": VALUE_VERSION}


def entry_value(db_path: str, symbol: str, setup: str, regime: str, entry: dict, *, model: ValueModel | None = None) -> float | None:
    """Advantage of keeping a lot filled now at the ask. None when no model is installed."""
    read = value(db_path, symbol, setup, regime, entry_position_state(_finite(entry.get("cost"))), entry, model=model)
    return None if read is None else float(read["advantage"])


def _labels_for(
    db_path: str,
    candidates: list[Candidate],
    lo: float,
    hi: float,
    bars: dict[str, Bars] | None = None,
    counts: dict[str, dict[int, int]] | None = None,
) -> list[Label]:
    if not candidates:
        return []
    start = min(c.t0 for c in candidates) - BAR_SEC
    bars = bars if bars is not None else {sym: load_bars(db_path, sym, start, hi + BAR_SEC) for sym in {c.symbol for c in candidates}}
    counts = counts if counts is not None else density(candidates)
    out: list[Label] = []
    for candidate in candidates:
        found = bars.get(candidate.symbol)
        if found is not None:
            out.extend(candidate_labels(candidate, found, lo, hi, counts.get(candidate.symbol)))
    return out


def build(db_path: str, *, as_of: float | None = None, state_db: str | None = None, chunk: int = 500) -> dict[str, Any]:
    """Train from every current-version candidate whose labels have elapsed, and install it."""
    clock = float(as_of if as_of is not None else time.time()) - LABEL_LAG_SEC
    candidates = load_candidates(db_path, 0.0, clock)
    model = ValueModel()
    counts = dict.fromkeys(HORIZONS_SEC, 0)
    if candidates:
        start = candidates[0].t0 - BAR_SEC
        bars = {sym: load_bars(db_path, sym, start, clock + BAR_SEC) for sym in {c.symbol for c in candidates}}
        per_minute = density(candidates)
        for index in range(0, len(candidates), chunk):
            labels = _labels_for(db_path, candidates[index : index + chunk], -math.inf, clock, bars, per_minute)
            for item in labels:
                counts[item[0]] += 1
            model.fold(labels, clock)
    model.clock = clock
    model.meta = {"built_at": time.time(), "build_candidates": len(candidates), "folded_at": time.time(), "last_folded": sum(counts.values())}
    save_model(state_db or db_path, model)
    return {"version": VALUE_VERSION, "clock": clock, "candidates": len(candidates), "labels": {str(h): n for h, n in counts.items()}}


_FOLD_LOCK = threading.Lock()
_LAST_FOLD: dict[str, float] = {}
_BOOTSTRAP: dict[str, subprocess.Popen] = {}
BUILD_SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "scripts", "scalp_value_build.py")


def bootstrap(db_path: str) -> bool:
    """Start one background build for the current economics. True while it runs.

    The build runs in its own low-priority process so its memory is returned
    when it finishes; nothing is folded until it has installed the model.
    """
    running = _BOOTSTRAP.get(db_path)
    if running is not None:
        if running.poll() is None:
            return True
        _BOOTSTRAP.pop(db_path, None)
        logger.warning("SCALP_VALUE_BOOTSTRAP_FINISHED rc=%s installed=%s", running.returncode, load_model(db_path, fresh=True) is not None)
        return False
    cmd = [sys.executable, os.path.normpath(BUILD_SCRIPT), "--db", db_path]
    try:
        _BOOTSTRAP[db_path] = subprocess.Popen(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            preexec_fn=(lambda: os.nice(10)) if hasattr(os, "nice") else None,  # noqa: PLW1509
        )
    except OSError:
        logger.warning("SCALP_VALUE_BOOTSTRAP_FAILED", exc_info=True)
        return False
    logger.warning("SCALP_VALUE_BOOTSTRAP_STARTED key=%s", model_key())
    return True


def fold_verified_paper(db_path: str, *, now: float | None = None) -> int:
    """Fold verified-paper SCALP decisions into the installed value model, once each.

    The label is the later executable net minus the net known at the decision.
    Entry-claim features stay zero because a verified paper fill does not carry
    that candidate vector. Shared path terms (net, excursion, giveback, age) update.
    """
    from pathlib import Path

    from backend.config.trading_economics import ESTIMATED_ROUNDTRIP_COST
    from backend.services.day_v2.lifecycle_sim import ohlcv_bars_1m

    paper = Path(db_path).resolve().with_name("verified_paper_execution.db")
    if not paper.is_file():
        return 0
    moment = float(now if now is not None else time.time())
    model = load_model(db_path, fresh=True)
    if model is None:
        return 0
    try:
        source = sqlite3.connect(f"file:{paper}?mode=ro", uri=True, timeout=5)
    except sqlite3.Error:
        return 0
    source.row_factory = sqlite3.Row
    try:
        tables = {row[0] for row in source.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if not {"paper_position_state", "paper_position_decisions", "paper_trades"} <= tables:
            return 0
        states = list(source.execute("SELECT opportunity, symbol, setup FROM paper_position_state WHERE engine_id='SCALP_V2' AND lifecycle='scalp_managed_v1'"))
        buy_cols = {str(r[1]) for r in source.execute("PRAGMA table_info(paper_trades)")}
        sha_sql = ", code_sha" if "code_sha" in buy_cols else ", NULL AS code_sha"
        buys = {str(row["opportunity"]): row for row in source.execute(f"SELECT opportunity, price, filled{sha_sql} FROM paper_trades WHERE UPPER(side)='BUY' ORDER BY filled")}
        if "code_sha" in buy_cols:
            from backend.services.verified_paper_execution import current_paper_code_sha

            current_sha = current_paper_code_sha()
            buys = {opp: row for opp, row in buys.items() if str(row["code_sha"] or "") == current_sha}
        grouped: dict[str, list] = {}
        for row in source.execute("SELECT opportunity, evaluated_at, features_json FROM paper_position_decisions ORDER BY evaluated_at"):
            grouped.setdefault(str(row["opportunity"]), []).append(row)
    except sqlite3.Error:
        return 0
    finally:
        source.close()
    pending: list[Label] = []
    keys: list[tuple] = []
    for state in states:
        setup = str(state["setup"] or "").strip().upper()
        if setup in {"BTC_LEAD_LAG_SCALP", "CAPITULATION_FLUSH_REBOUND", "PAPER_BTC_60M_CAPITULATION"}:
            continue
        opportunity = str(state["opportunity"])
        buy = buys.get(opportunity)
        decisions = grouped.get(opportunity) or []
        if buy is None or not decisions:
            continue
        try:
            entry = float(buy["price"])
            entered = float(buy["filled"])
        except (TypeError, ValueError):
            continue
        if entry <= 0 or entered <= 0:
            continue
        bars = ohlcv_bars_1m(db_path, str(state["symbol"]), entered, moment + 120.0)
        for decision in decisions:
            try:
                features = json.loads(decision["features_json"] or "{}")
                mark = float(features.get("mark") or 0.0)
                when = float(decision["evaluated_at"])
            except (TypeError, ValueError):
                continue
            if mark <= 0 or when < entered or when > moment:
                continue
            gross = (mark - entry) / entry - float(ESTIMATED_ROUNDTRIP_COST)
            state_now = {
                "net": gross,
                "mfe": max(0.0, float(features.get("mfe") or 0.0)),
                "mae": max(0.0, float(features.get("mae") or 0.0)),
                "giveback": max(0.0, float(features.get("mfe") or 0.0) - max((mark - entry) / entry, 0.0)),
                "age_min": max(0.0, when - entered) / 60.0,
            }
            encoded = vector(state_now, {}, str(state["symbol"]), str(state["setup"] or ""), "")
            for horizon in HORIZONS_SEC:
                target = when + horizon
                if target > moment:
                    continue
                close = None
                for opened, _op, _hi, _lo, px in bars:
                    if opened <= target < opened + 60.0 and opened + 60.0 <= moment + 1e-6 and px > 0:
                        close = float(px)
                        break
                if close is None:
                    continue
                later = (close - entry) / entry - float(ESTIMATED_ROUNDTRIP_COST)
                advantage = later - gross
                if not math.isfinite(advantage):
                    continue
                pending.append((horizon, encoded, advantage, target, 1.0))
                keys.append((opportunity, when, horizon, advantage))
    if not pending:
        return 0
    conn = sqlite3.connect(db_path, timeout=30)
    try:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS continuation_advantage_log (
                engine_id TEXT NOT NULL, trade_id TEXT NOT NULL, snapshot_time REAL NOT NULL,
                horizon INTEGER NOT NULL, PRIMARY KEY (engine_id, trade_id, snapshot_time, horizon)
            )
            """
        )
        have = {str(row[1]) for row in conn.execute("PRAGMA table_info(continuation_advantage_log)")}
        for name, decl in (("advantage", "REAL"), ("label_time", "REAL")):
            if name not in have:
                conn.execute(f"ALTER TABLE continuation_advantage_log ADD COLUMN {name} {decl}")
        fresh: list[Label] = []
        for (opportunity, when, horizon, advantage), label in zip(keys, pending, strict=True):
            cur = conn.execute(
                """
                INSERT OR IGNORE INTO continuation_advantage_log (engine_id, trade_id, snapshot_time, horizon, advantage, label_time)
                VALUES ('SCALP_V2', ?, ?, ?, ?, ?)
                """,
                (f"vpaper:{opportunity}", when, horizon, advantage, label[3]),
            )
            if cur.rowcount == 1:
                fresh.append(label)
        if not fresh:
            conn.commit()
            return 0
        folded = model.fold(fresh, moment)
        model.meta.update({"verified_paper_folded": folded, "verified_paper_folded_at": moment})
        conn.execute(
            """
            INSERT INTO adaptive_linear_model (engine_id, model, payload, updated_at)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(engine_id, model) DO UPDATE SET payload=excluded.payload, updated_at=excluded.updated_at
            """,
            (SCALP_ENGINE, model_key(), json.dumps(model.to_payload(), separators=(",", ":")), f"{moment:.3f}"),
        )
        conn.commit()
    except sqlite3.Error:
        conn.rollback()
        return 0
    finally:
        conn.close()
    _CACHE.pop(db_path, None)
    return len(fresh)


def fold_due(db_path: str, *, now: float | None = None, start_build: bool = True) -> int:
    """Fold labels whose horizon elapsed since the model's clock.

    Without a model for the current economics a background build is started
    instead. The clock and the statistics are written together, so a label is
    folded once.
    """
    moment = float(now if now is not None else time.time())
    if moment - _LAST_FOLD.get(db_path, 0.0) < FOLD_INTERVAL_SEC:
        return 0
    _LAST_FOLD[db_path] = moment
    with _FOLD_LOCK:
        if db_path in _BOOTSTRAP and bootstrap(db_path):
            return 0
        model = load_model(db_path, fresh=True)
        if model is None:
            if start_build:
                bootstrap(db_path)
            return 0
        hi = moment - LABEL_LAG_SEC
        lo = model.clock
        if hi <= lo:
            return 0
        started = time.monotonic()
        labels = _labels_for(db_path, load_candidates(db_path, lo - SPAN_SEC, hi), lo, hi)
        folded = model.fold(labels, hi)
        model.clock = hi
        model.meta.update({"folded_at": time.time(), "last_folded": folded, "last_fold_ms": round((time.monotonic() - started) * 1000.0, 1)})
        save_model(db_path, model)
        return folded


def status(db_path: str, *, now: float | None = None) -> dict[str, Any]:
    """Installed state of the SCALP value model, for operators. Reads only."""
    moment = float(now if now is not None else time.time())
    model = load_model(db_path, fresh=True)
    out: dict[str, Any] = {"key": model_key(), "version": VALUE_VERSION, "installed": model is not None}
    if model is None:
        return out
    horizons = {}
    for horizon in HORIZONS_SEC:
        beta = model.beta(horizon)
        horizons[str(horizon)] = {
            "effective_n": round(float(model.stats[horizon]["n"]), 1),
            "mean_advantage_bps": None if beta is None else round(float(beta[0]) * 1e4, 3),
            "state_terms_norm_bps": None if beta is None else round(float(np.linalg.norm(beta[1:])) * 1e4, 3),
        }
    out.update(
        {
            "clock": model.clock,
            "label_lag_sec": round(moment - model.clock, 1),
            "stalled": moment - model.clock > LABEL_LAG_SEC + 10.0 * FOLD_INTERVAL_SEC,
            "horizons": horizons,
            **model.meta,
        }
    )
    return out


__all__ = [
    "FEATURES",
    "HORIZONS_SEC",
    "STATE_AGES_MIN",
    "VALUE_VERSION",
    "Bars",
    "Candidate",
    "ValueModel",
    "authority",
    "bars_from",
    "bootstrap",
    "build",
    "candidate_labels",
    "density",
    "entry_position_state",
    "entry_state",
    "entry_value",
    "fold_due",
    "horizon_gross",
    "load_candidates",
    "load_model",
    "micro_raw",
    "micro_state",
    "path_state",
    "save_model",
    "status",
    "value",
    "vector",
]
