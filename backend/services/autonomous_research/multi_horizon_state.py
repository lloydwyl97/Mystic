"""Causal multi-horizon momentum. Research only until an untouched window qualifies.

The state uses closes at or before the decision. It does not place orders.
"""

from __future__ import annotations


def momentum_forecast(closes: list[tuple[float, float]], as_of: float, horizon_sec: int) -> float | None:
    """Forecast return over ``horizon_sec`` from an exponential momentum state."""
    points = [(float(ts), float(price)) for ts, price in closes if float(ts) <= float(as_of) and float(price) > 0]
    if len(points) < 6:
        return None
    momentum = 0.0
    last = points[0][1]
    for _ts, price in points[1:]:
        momentum = 0.7 * momentum + 0.3 * (price / last - 1.0)
        last = price
    steps = max(1, int(horizon_sec) // 60)
    return momentum * (min(steps, 30) / 30.0)


def persistence_forecast(closes: list[tuple[float, float]], as_of: float, lookback_sec: int = 300) -> float | None:
    """Return of the last ``lookback_sec`` that had already elapsed at ``as_of``."""
    points = [(float(ts), float(price)) for ts, price in closes if float(ts) <= float(as_of) and float(price) > 0]
    if len(points) < 2:
        return None
    latest_ts, latest = points[-1]
    target = latest_ts - int(lookback_sec)
    prior = None
    for ts, price in reversed(points[:-1]):
        if ts <= target + 1.0:
            prior = price
            break
    if prior is None or prior <= 0:
        return None
    return latest / prior - 1.0
