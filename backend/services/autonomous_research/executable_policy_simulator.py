"""Chronological paper simulation for research policies.

Decisions are generated from the calibrated expected return. Execution walks
the displayed book, charges the taker fee once per fill, and does not learn
from an outcome until its availability time. It does not submit orders.
"""

from __future__ import annotations

from backend.config.trading_economics import TAKER_FEE
from backend.services.autonomous_research.executable_action_value import action_values, fit_horizon_calibration
from backend.services.paper_position_management import verified_horizon_seconds

UNIVERSE = ("BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT")
ENGINES = ("DAY_V2", "SCALP_V2")


def _walk(levels: list[tuple[float, float]], quantity: float, *, buy: bool) -> tuple[float, float] | None:
    """Five-level walk. The buy price cannot be below the ask, nor the sell above the bid."""
    if quantity <= 0 or not levels:
        return None
    shown = list(levels[:5])
    touch = shown[0][0]
    remaining = float(quantity)
    notional = 0.0
    for price, size in shown:
        if price <= 0 or size <= 0:
            continue
        if buy and price + 1e-12 < touch:
            return None
        if not buy and price - 1e-12 > touch:
            return None
        take = min(remaining, size)
        notional += take * price
        remaining -= take
        if remaining <= 1e-12:
            break
    filled = quantity - remaining
    if filled <= 1e-12:
        return None
    return filled, notional / filled


def simulate_executable_policy(
    events: list[dict],
    *,
    policy: str,
    starting_cash: float,
    notional: float = 62.5,
    max_positions: int = 4,
    calibration: dict | None = None,
) -> dict:
    """Run one policy through a chronological event stream.

    ``policy`` is ``calibrated``, ``adaptive``, ``structural``, or ``cash``.
    Adaptive and structural act only on the decision already recorded on the
    event. Cash never buys. Outcomes enter the running calibration only after
    ``available_at``.
    """
    cash = float(starting_cash)
    positions: dict[tuple[str, str], dict] = {}
    learned: list[dict] = []
    model = calibration
    trades = []
    peak = cash
    max_drawdown = 0.0

    def _mark(event: dict) -> float:
        equity = cash
        for (_engine, symbol), pos in positions.items():
            book = (event.get("books") or {}).get(symbol)
            if not book or not book.get("bids"):
                equity += pos["qty"] * pos["entry_price"]
                continue
            sold = _walk(book["bids"], pos["qty"], buy=False)
            equity += pos["qty"] * pos["entry_price"] if sold is None else sold[0] * sold[1] * (1.0 - TAKER_FEE)
        return equity

    for event in sorted(events, key=lambda item: float(item["ts"])):
        now = float(event["ts"])
        learned = [row for row in learned if float(row["available_at"]) <= now]
        if policy == "calibrated":
            model = fit_horizon_calibration(learned, engine=str(event.get("engine") or "DAY_V2"))
        books = event.get("books") or {}
        for engine in ENGINES:
            horizon = verified_horizon_seconds(engine)
            for symbol in UNIVERSE:
                book = books.get(symbol)
                key = (engine, symbol)
                position = positions.get(key)
                features = event.get("features", {}).get(symbol, {})
                if position is not None and book and book.get("bids"):
                    sold_mark = _walk(book["bids"], position["qty"], buy=False)
                    if sold_mark is not None and position["cost"] > 0:
                        position["open_net"] = sold_mark[0] * sold_mark[1] * (1.0 - TAKER_FEE) / position["cost"] - 1.0
                    age = now - float(position["opened"])
                    spread = book.get("spread")
                    values = (
                        None
                        if spread is None
                        else action_values(
                            round_trip_cost=2.0 * TAKER_FEE,
                            spread=spread,
                            open_net=position["open_net"],
                            calibration=model,
                            momentum=features.get("momentum"),
                            depth_change=features.get("depth_change"),
                            volatility_change=features.get("volatility_change"),
                            relative_strength=features.get("relative_strength"),
                            regime_change=features.get("regime_change"),
                            engine=engine,
                        )
                    )
                    exit_now = age >= horizon or (values is not None and values["SELL"] > values["HOLD"])
                    if exit_now:
                        sold = _walk(book["bids"], position["qty"], buy=False)
                        if sold is not None:
                            qty, price = sold
                            proceeds = qty * price * (1.0 - TAKER_FEE)
                            cash += proceeds
                            net = proceeds - position["cost"]
                            trades.append({"engine": engine, "symbol": symbol, "side": "SELL", "net": net, "ts": now})
                            learned.append(
                                {
                                    "forward_return": net / position["cost"],
                                    "spread": spread,
                                    "available_at": now + float(horizon),
                                    "label_at": now,
                                    "momentum": features.get("momentum"),
                                    "depth_change": features.get("depth_change"),
                                    "volatility_change": features.get("volatility_change"),
                                    "relative_strength": features.get("relative_strength"),
                                    "regime_change": features.get("regime_change"),
                                }
                            )
                            del positions[key]
                    continue
                if position is not None or book is None or not book.get("asks") or book.get("spread") is None:
                    continue
                if sum(1 for held_engine, _held_symbol in positions if held_engine == engine) >= max_positions:
                    continue
                take = False
                if policy == "cash":
                    take = False
                elif policy == "adaptive":
                    take = bool(event.get("adaptive", {}).get(engine, {}).get(symbol))
                elif policy == "structural":
                    take = bool(event.get("structural", {}).get(engine, {}).get(symbol))
                else:
                    values = action_values(
                        round_trip_cost=2.0 * TAKER_FEE,
                        spread=book["spread"],
                        calibration=model,
                        momentum=features.get("momentum"),
                        depth_change=features.get("depth_change"),
                        volatility_change=features.get("volatility_change"),
                        relative_strength=features.get("relative_strength"),
                        regime_change=features.get("regime_change"),
                        engine=engine,
                    )
                    take = values is not None and values["BUY"] > values["HOLD"]
                if not take or cash <= 0:
                    continue
                budget = min(float(notional), cash / (1.0 + TAKER_FEE))
                ask = book["asks"][0][0]
                if ask <= 0:
                    continue
                planned = budget / ask
                bought = _walk(book["asks"], planned, buy=True)
                if bought is None:
                    continue
                qty, price = bought
                cost = qty * price * (1.0 + TAKER_FEE)
                if cost > cash:
                    continue
                cash -= cost
                positions[key] = {"qty": qty, "entry_price": price, "cost": cost, "opened": now, "open_net": 0.0}
                trades.append({"engine": engine, "symbol": symbol, "side": "BUY", "net": 0.0, "ts": now})
        equity = _mark(event)
        peak = max(peak, equity)
        max_drawdown = max(max_drawdown, peak - equity)
    equity = cash + sum(pos["cost"] for pos in positions.values())
    return {
        "policy": policy,
        "cash": cash,
        "open_cost": sum(pos["cost"] for pos in positions.values()),
        "equity": equity,
        "trades": trades,
        "max_drawdown": max_drawdown,
        "learned": len(learned),
    }
