"""Causal BUY, HOLD, and SELL values for research.

SELL is the executable exit now. HOLD is the expected outcome of staying,
after the same exit cost once. A deteriorating path can make SELL worth more
than HOLD. These values do not place orders.
"""

from __future__ import annotations

from backend.services.paper_position_management import verified_horizon_seconds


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


def _condition_path(
    engine: str,
    momentum: float | None,
    depth_change: float | None,
    volatility_change: float | None,
    relative_strength: float | None,
    regime_change: float | None,
) -> float:
    """SCALP weights the tape more. DAY weights regime and relative strength more."""
    horizon = float(verified_horizon_seconds(engine))
    short_w = min(1.0, 900.0 / horizon)
    slow_w = min(1.0, horizon / 3600.0)
    path = 0.0
    if momentum is not None:
        path += short_w * float(momentum)
    if depth_change is not None:
        path += short_w * float(depth_change)
    if volatility_change is not None:
        path -= short_w * float(volatility_change)
    if relative_strength is not None:
        path += slow_w * float(relative_strength)
    if regime_change is not None:
        path += slow_w * float(regime_change)
    return path


def action_values(
    *,
    forecast_net: float,
    round_trip_cost: float,
    spread: float | None = None,
    momentum: float | None = None,
    depth_change: float | None = None,
    volatility_change: float | None = None,
    relative_strength: float | None = None,
    regime_change: float | None = None,
    open_net: float | None = None,
    engine: str = "DAY_V2",
) -> dict[str, float]:
    """Compare BUY with cash, and an open HOLD with an immediate SELL.

    Fees and spread are each applied once. HOLD and SELL share that exit cost,
    so the expected path is what makes one larger than the other.
    """
    fees = max(0.0, float(round_trip_cost))
    spread_cost = max(0.0, float(spread or 0.0))
    path = _condition_path(engine, momentum, depth_change, volatility_change, relative_strength, regime_change)
    buy = float(forecast_net) + path - fees - spread_cost
    if open_net is None:
        return {"BUY": buy, "HOLD": 0.0, "SELL": 0.0}
    exit_cost = fees / 2.0 + spread_cost
    marked = float(open_net)
    return {"BUY": buy, "HOLD": marked + path - exit_cost, "SELL": marked - exit_cost}


def sequential_account(episodes: list[dict[str, float | None]], *, starting_equity: float) -> dict[str, float]:
    """Replay closed results for the adaptive arm, the structural arm, and cash.

    A missing result adds nothing. This comparison does not authorize orders.
    """
    equity = {"adaptive": float(starting_equity), "structural": float(starting_equity), "cash": float(starting_equity)}
    for episode in episodes:
        for name in ("adaptive", "structural"):
            result = episode.get(name)
            if result is not None:
                equity[name] += float(result)
    return equity
