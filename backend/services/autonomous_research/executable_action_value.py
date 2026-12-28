"""Horizon-specific expected returns for research decisions.

Feature changes are not returns. A coefficient is learned from matured
forward outcomes and cannot be applied outside the range those outcomes saw.
A missing spread is not a free fill. Nothing here places an order.
"""

from __future__ import annotations

import math
from itertools import pairwise

from backend.services.paper_position_management import verified_horizon_seconds

DAY_FEATURES = ("momentum", "regime_change", "trend_deterioration", "relative_strength")
SCALP_FEATURES = ("momentum", "order_flow", "liquidity", "volatility_change", "trend_deterioration")
FEATURES = tuple(dict.fromkeys((*DAY_FEATURES, *SCALP_FEATURES)))
MIN_CALIBRATION_SAMPLES = 24


def features_for(engine: str) -> tuple[str, ...]:
    """DAY learns continuation and regime. SCALP learns the short book."""
    return SCALP_FEATURES if str(engine or "").upper() == "SCALP_V2" else DAY_FEATURES


def _past(points: list[tuple[float, float]], as_of: float) -> list[float]:
    return [value for ts, value in points if ts <= as_of]


def momentum_change(closes: list[tuple[float, float]], as_of: float, *, short: int = 3, long: int = 8) -> float | None:
    """Close acceleration in return units. Later closes are ignored."""
    values = _past(closes, as_of)
    if len(values) < long + 1 or values[-1 - long] == 0:
        return None
    short_move = values[-1] / values[-1 - short] - 1.0
    prior_move = values[-1 - short] / values[-1 - long] - 1.0
    return short_move - prior_move


def relative_strength_feature(symbol: str, coin_return: float | None, btc_return: float | None) -> float | None:
    """BTC has no relative-strength against itself. Other coins use their return minus BTC."""
    if symbol.upper().startswith("BTC") or coin_return is None or btc_return is None:
        return None
    return float(coin_return) - float(btc_return)


def spread_ratio(bid: float, ask: float) -> float | None:
    if bid <= 0 or ask < bid:
        return None
    mid = (bid + ask) / 2.0
    return (ask - bid) / mid if mid > 0 else None


def liquidity_change(depth: list[tuple[float, float]], as_of: float) -> float | None:
    """Fractional displayed-depth change. One print, or a future print, is not a change."""
    values = _past(depth, as_of)
    if len(values) < 2 or values[-2] <= 0:
        return None
    return values[-1] / values[-2] - 1.0


def liquidity_over_horizon(depth: list[tuple[float, float]], as_of: float, lookback_sec: float) -> float | None:
    """Depth change across one engine's own horizon. A later print is ignored."""
    past = [(ts, value) for ts, value in depth if ts <= as_of]
    if len(past) < 2:
        return None
    current = past[-1][1]
    target = as_of - float(lookback_sec)
    prior = None
    for ts, value in past:
        if ts <= target:
            prior = value
    if prior is None or prior <= 0 or current < 0:
        return None
    return current / prior - 1.0


def _window_vol(window: list[float]) -> float | None:
    returns = []
    for earlier, later in pairwise(window):
        if earlier == 0:
            return None
        returns.append(later / earlier - 1.0)
    if len(returns) < 2:
        return None
    mean = sum(returns) / len(returns)
    return (sum((item - mean) ** 2 for item in returns) / len(returns)) ** 0.5


def volatility_change(closes: list[tuple[float, float]], as_of: float, *, short: int = 3, long: int = 8) -> float | None:
    """Recent realized volatility minus the prior window. Later closes are ignored."""
    values = _past(closes, as_of)
    if len(values) < long + 1:
        return None
    recent = _window_vol(values[-(short + 1) :])
    prior = _window_vol(values[-(long + 1) : -short])
    if recent is None or prior is None:
        return None
    return recent - prior


def regime_change(closes: list[tuple[float, float]], as_of: float, *, long: int = 8) -> float | None:
    """Sign of a regime flip. Zero means the longer return kept its sign. Later closes are ignored."""
    values = _past(closes, as_of)
    if len(values) < long + 2 or values[-1 - long] == 0 or values[-2 - long] == 0:
        return None
    current = values[-1] / values[-1 - long] - 1.0
    previous = values[-2] / values[-2 - long] - 1.0
    if current == 0 or previous == 0 or (current > 0) == (previous > 0):
        return 0.0
    return 1.0 if current > 0 else -1.0


def order_flow_feature(bid_quantity: float, ask_quantity: float) -> float | None:
    """Displayed bid-versus-ask imbalance in [-1, 1]. Empty depth is not a flow reading."""
    total = float(bid_quantity) + float(ask_quantity)
    if total <= 0:
        return None
    return (float(bid_quantity) - float(ask_quantity)) / total


def trend_deterioration(closes: list[tuple[float, float]], as_of: float, *, short: int = 3, long: int = 8) -> float | None:
    """How much the newer move weakened versus the prior move. Later closes are ignored."""
    values = _past(closes, as_of)
    if len(values) < long + 1 or values[-1 - long] == 0 or values[-1 - short] == 0:
        return None
    short_move = values[-1] / values[-1 - short] - 1.0
    prior_move = values[-1 - short] / values[-1 - long] - 1.0
    return prior_move - short_move


def _finite_number(value) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def _feature_value(sample: dict, name: str) -> float | None:
    if sample.get(name) is not None:
        return _finite_number(sample[name])
    if name == "liquidity":
        return _finite_number(sample.get("depth_change"))
    return None


def _usable(samples: list[dict], *, engine: str, action_head: str, before_epoch: float | None = None) -> list[dict]:
    """Only complete, current, finite evidence available before a decision may train."""
    kept = []
    wanted = str(engine).upper()
    horizon = verified_horizon_seconds(engine)
    if before_epoch is not None and _finite_number(before_epoch) is None:
        return kept
    for sample in samples:
        if sample.get("action_head") != action_head:
            continue
        if sample.get("complete") is not True or not sample.get("symbol"):
            continue
        if str(sample.get("engine") or "").upper() != wanted:
            continue
        if _finite_number(sample.get("horizon_sec")) != horizon:
            continue
        forward = _finite_number(sample.get("forward_return"))
        spread = _finite_number(sample.get("spread"))
        available = _finite_number(sample.get("available_at"))
        label = _finite_number(sample.get("label_at"))
        decision = _finite_number(sample.get("decision_at"))
        revision = _finite_number(sample.get("outcome_revision"))
        current = _finite_number(sample.get("outcome_revision_current"))
        if any(value is None for value in (forward, spread, available, label, decision, revision, current)):
            continue
        if spread < 0 or revision != current or not revision.is_integer() or decision > label or available <= label:
            continue
        if before_epoch is not None and available >= before_epoch:
            continue
        kept.append(sample)
    return kept


def _solve(matrix: list[list[float]], target: list[float]) -> list[float] | None:
    size = len(target)
    aug = [[*row, target[i]] for i, row in enumerate(matrix)]
    for col in range(size):
        pivot = max(range(col, size), key=lambda row: abs(aug[row][col]))
        if abs(aug[pivot][col]) < 1e-12:
            return None
        aug[col], aug[pivot] = aug[pivot], aug[col]
        scale = aug[col][col]
        for j in range(col, size + 1):
            aug[col][j] /= scale
        for row in range(size):
            if row == col:
                continue
            factor = aug[row][col]
            for j in range(col, size + 1):
                aug[row][j] -= factor * aug[col][j]
    return [aug[i][size] for i in range(size)]


def fit_horizon_calibration(samples: list[dict], *, engine: str, action_head: str = "BUY", before_epoch: float | None = None) -> dict:
    """Learn an expected forward return for one engine's authorized horizon.

    Coefficients are zero until enough matured outcomes exist. Each feature is
    clipped to the range those outcomes actually contained.
    """
    if action_head not in ("BUY", "HOLD"):
        raise ValueError("unknown action head")
    rows = _usable(samples, engine=engine, action_head=action_head, before_epoch=before_epoch)
    names = features_for(engine)
    horizon = verified_horizon_seconds(engine)
    empty = {
        "engine": engine,
        "action_head": action_head,
        "horizon_sec": horizon,
        "n": len(rows),
        "ready": False,
        "intercept": 0.0,
        "mean_spread": None,
        "coefficients": dict.fromkeys(names, 0.0),
        "minimum": dict.fromkeys(names, 0.0),
        "maximum": dict.fromkeys(names, 0.0),
        "prediction_floor": 0.0,
        "prediction_cap": 0.0,
    }
    if len(rows) < MIN_CALIBRATION_SAMPLES:
        return empty
    y = [float(row["forward_return"]) for row in rows]
    columns = []
    bounds = {}
    scales = {}
    for name in names:
        present = [value for row in rows if (value := _feature_value(row, name)) is not None]
        if len(present) < MIN_CALIBRATION_SAMPLES:
            bounds[name] = (0.0, 0.0, 0.0)
            scales[name] = 1.0
            columns.append([0.0] * len(rows))
            continue
        center = sum(present) / len(present)
        lo, hi = min(present), max(present)
        scale = math.sqrt(sum((v - center) ** 2 for v in present) / len(present))
        scales[name] = scale if scale > 1e-12 else 1.0
        bounds[name] = (center, lo, hi)
        columns.append([0.0 if (value := _feature_value(row, name)) is None else (min(hi, max(lo, value)) - center) / scales[name] for row in rows])
    y_mean = sum(y) / len(y)
    centered_y = [value - y_mean for value in y]
    width = len(names)
    gram = [[0.0] * width for _ in range(width)]
    rhs = [0.0] * width
    for i in range(len(rows)):
        for a in range(width):
            rhs[a] += columns[a][i] * centered_y[i]
            for b in range(width):
                gram[a][b] += columns[a][i] * columns[b][i]
    strength = float(len(rows))
    for a in range(width):
        gram[a][a] += strength
    beta = _solve(gram, rhs)
    if beta is None:
        return empty
    return {
        "engine": engine,
        "action_head": action_head,
        "horizon_sec": horizon,
        "n": len(rows),
        "ready": True,
        "intercept": y_mean,
        "mean_spread": sum(float(row["spread"]) for row in rows) / len(rows),
        "coefficients": {name: coef / scales[name] for name, coef in zip(names, beta, strict=True)},
        "minimum": {name: bounds[name][1] for name in names},
        "maximum": {name: bounds[name][2] for name in names},
        "center": {name: bounds[name][0] for name in names},
        "prediction_floor": min(y),
        "prediction_cap": max(y),
    }


def expected_forward_return(calibration: dict, features: dict[str, float | None]) -> float:
    """Expected forward return in the units of the matured outcomes."""
    if not calibration.get("ready"):
        return 0.0
    total = float(calibration["intercept"])
    for name in features_for(str(calibration.get("engine") or "")):
        value = _finite_number(features.get(name))
        if value is None or name not in calibration["coefficients"] or calibration["coefficients"][name] == 0.0:
            continue
        lo = float(calibration["minimum"][name])
        hi = float(calibration["maximum"][name])
        if hi < lo:
            continue
        clipped = min(hi, max(lo, float(value)))
        total += float(calibration["coefficients"][name]) * (clipped - float(calibration["center"][name]))
    return min(float(calibration["prediction_cap"]), max(float(calibration["prediction_floor"]), total))


def action_values(
    *,
    round_trip_cost: float,
    spread: float | None,
    open_net: float | None = None,
    calibration: dict | None = None,
    momentum: float | None = None,
    depth_change: float | None = None,
    liquidity: float | None = None,
    volatility_change: float | None = None,
    relative_strength: float | None = None,
    regime_change: float | None = None,
    order_flow: float | None = None,
    trend_deterioration: float | None = None,
    engine: str = "DAY_V2",
) -> dict[str, float] | None:
    """BUY against cash, or HOLD against the same liquidation as SELL.

    An open position's SELL is the executable liquidation now. HOLD is that
    same liquidation plus the separate continuation prediction. The entry
    spread adjustment is never applied to the incremental liquidation target.
    """
    del round_trip_cost
    spread = _finite_number(spread)
    if spread is None or spread < 0 or (open_net is not None and _finite_number(open_net) is None):
        return None
    head = "BUY" if open_net is None else "HOLD"
    model = calibration or fit_horizon_calibration([], engine=engine, action_head=head)
    if model.get("action_head") != head:
        # Older mixed-target artifacts are not interchangeable with either head.
        model = fit_horizon_calibration([], engine=engine, action_head=head)
    if str(model.get("engine") or "").upper() != str(engine).upper() or model.get("horizon_sec") != verified_horizon_seconds(engine):
        return None
    forward = expected_forward_return(
        model,
        {
            "momentum": momentum,
            "liquidity": liquidity if liquidity is not None else depth_change,
            "volatility_change": volatility_change,
            "relative_strength": relative_strength,
            "regime_change": regime_change,
            "order_flow": order_flow,
            "trend_deterioration": trend_deterioration,
        },
    )
    spread_cost = max(0.0, float(spread))
    trained_spread = model.get("mean_spread")
    spread_gap = 0.0 if trained_spread is None else spread_cost - float(trained_spread)
    incremental = forward - spread_gap if head == "BUY" else forward
    if open_net is None:
        return {"BUY": incremental if model.get("ready") else 0.0, "HOLD": 0.0, "SELL": 0.0}
    baseline = float(open_net)
    if not model.get("ready"):
        incremental = 0.0
    return {"BUY": 0.0, "HOLD": baseline + incremental, "SELL": baseline}


def sequential_account(episodes: list[dict[str, float | None]], *, starting_equity: float) -> dict[str, float]:
    """Replay supplied closed results. This is not an execution simulation."""
    equity = {"adaptive": float(starting_equity), "structural": float(starting_equity), "cash": float(starting_equity)}
    for episode in episodes:
        for name in ("adaptive", "structural"):
            result = episode.get(name)
            if result is not None:
                equity[name] += float(result)
    return equity
