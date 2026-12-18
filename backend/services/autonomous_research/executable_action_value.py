"""Causal BUY, HOLD, and SELL action values for research.

These values use only observations at or before the decision. They are not an
order policy: nothing in the execution path imports this module.
"""

from __future__ import annotations


def _past(points: list[tuple[float, float]], as_of: float) -> list[float]:
    return [value for ts, value in points if ts <= as_of]


def momentum_change(closes: list[tuple[float, float]], as_of: float, *, short: int = 3, long: int = 8) -> float | None:
    """Acceleration of recent closes. Later closes cannot move the result."""
    values = _past(closes, as_of)
    if len(values) < long + 1:
        return None
    short_move = values[-1] - values[-1 - short]
    prior_move = values[-1 - short] - values[-1 - long]
    base = abs(values[-1 - long]) or 1.0
    return (short_move - prior_move) / base


def spread_ratio(bid: float, ask: float) -> float | None:
    if bid <= 0 or ask < bid:
        return None
    mid = (bid + ask) / 2.0
    return (ask - bid) / mid if mid > 0 else None


def liquidity_change(depth: list[tuple[float, float]], as_of: float) -> float | None:
    """Fractional change in displayed depth. Future depth is ignored."""
    values = _past(depth, as_of)
    if len(values) < 2 or values[-2] <= 0:
        return None
    return values[-1] / values[-2] - 1.0


def action_values(
    *,
    forecast_net: float,
    round_trip_cost: float,
    spread: float | None,
    momentum: float | None,
    open_net: float | None,
) -> dict[str, float]:
    """Executable-cost action values. HOLD cash is zero when flat.

    While a position is open, HOLD is the open net and SELL is that net minus
    the remaining exit cost. None of these values place an order.
    """
    entry_cost = max(0.0, float(round_trip_cost))
    half_cost = entry_cost / 2.0
    spread_penalty = max(0.0, float(spread or 0.0))
    momentum_tilt = float(momentum or 0.0)
    buy = float(forecast_net) - entry_cost - spread_penalty + momentum_tilt
    if open_net is None:
        return {"BUY": buy, "HOLD": 0.0, "SELL": 0.0}
    hold = float(open_net)
    sell = hold - half_cost - spread_penalty
    return {"BUY": buy, "HOLD": hold, "SELL": sell}
