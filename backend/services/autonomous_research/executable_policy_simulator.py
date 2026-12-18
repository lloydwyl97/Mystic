"""Chronological paper simulation for research policies.

Outcomes stay pending until their availability time. DAY and SCALP keep
separate fits. A partial sale reduces quantity and cost together. The
simulator does not submit orders.
"""

from __future__ import annotations

from types import SimpleNamespace

from backend.config.trading_economics import TAKER_FEE
from backend.services.autonomous_research.executable_action_value import action_values, fit_horizon_calibration
from backend.services.paper_position_management import verified_horizon_seconds
from backend.services.verified_alpha_signals import (
    DAY_LEAD_LAG_CATASTROPHIC_PCT,
    SCALP_VERIFIED_CATASTROPHIC_PCT,
    VERIFIED_MAX_CONCURRENT_PER_ENGINE,
)

UNIVERSE = ("BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT")
ENGINES = ("DAY_V2", "SCALP_V2")
FEATURE_NAMES = (
    "momentum",
    "liquidity",
    "volatility_change",
    "relative_strength",
    "regime_change",
    "order_flow",
    "trend_deterioration",
)
_SYMBOL_FILTERS = {
    "BTCUSDT": (0.00001, 11.0),
    "ETHUSDT": (0.0001, 11.0),
    "SOLUSDT": (0.01, 11.0),
    "XRPUSDT": (0.1, 11.0),
}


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


def _features(event: dict, symbol: str) -> dict:
    raw = event.get("features", {}).get(symbol, {})
    values = {name: raw.get(name) for name in FEATURE_NAMES}
    if values.get("liquidity") is None and raw.get("depth_change") is not None:
        values["liquidity"] = raw.get("depth_change")
    return values


def _catastrophic_pct(engine: str) -> float:
    return float(SCALP_VERIFIED_CATASTROPHIC_PCT if engine == "SCALP_V2" else DAY_LEAD_LAG_CATASTROPHIC_PCT)


def authorized_buy_quantity(
    *,
    engine: str,
    symbol: str,
    ask: float,
    cash: float,
    equity: float,
    open_positions: dict,
    atr: float | None = None,
) -> float:
    """Quantity from the paper sizer, sleeve budget, step size, and free cash.

    DAY uses the portfolio risk sizer and then the DAY sleeve. SCALP uses the
    sleeve divided by the authorized slot count. A result below the exchange
    minimum is zero. This function does not submit an order.
    """
    if ask <= 0 or cash <= 0 or symbol not in _SYMBOL_FILTERS:
        return 0.0
    from backend.services.day_v2.ranking import clamp_to_sleeve
    from backend.services.portfolio_engine import PortfolioEngine
    from backend.services.two_engine_capital import compute_snapshot, scalp_order_notional

    step, minimum = _SYMBOL_FILTERS[symbol]
    snapshot_positions = {
        key: SimpleNamespace(
            engine_id=key[0],
            original_position_cost=pos["cost"],
            quantity=pos["qty"],
            entry_price=pos.get("entry_price") or 0.0,
            status="ACTIVE",
        )
        for key, pos in open_positions.items()
    }
    snapshot = compute_snapshot(":memory:", equity, cash, snapshot_positions)
    sleeve = snapshot.for_engine(engine)
    if engine == "DAY_V2":
        sizing = SimpleNamespace(
            _available_balance=cash,
            _assert_min_notional_logged=False,
            _symbol_constraints={symbol: {"qty_step": step, "min_notional": minimum}},
            _effective_min_notional=lambda: PortfolioEngine._effective_min_notional(None),
        )

        def _floor(qty, qty_step):
            return PortfolioEngine._floor_to_step(sizing, qty, qty_step)

        sizing._floor_to_step = _floor
        sizing._below_decision_min_notional = lambda symbol_name, qty, price: PortfolioEngine._below_decision_min_notional(sizing, symbol_name, qty, price)
        quantity, _, _ = PortfolioEngine.calculate_position_size(sizing, symbol, equity, atr or ask * 0.01, ask)
        quantity = clamp_to_sleeve(quantity, ask, sleeve.remaining_budget)
    else:
        quantity = scalp_order_notional(snapshot, slots=VERIFIED_MAX_CONCURRENT_PER_ENGINE, emergency_max_notional=0.0) / ask
        quantity = clamp_to_sleeve(quantity, ask, min(cash, sleeve.remaining_budget))
    affordable = cash / (1.0 + TAKER_FEE) / ask
    quantity = min(quantity, affordable)
    quantity = PortfolioEngine._floor_to_step(None, quantity, step)
    if quantity <= 0 or quantity * ask < max(10.0, minimum):
        return 0.0
    return quantity


def _sample(position: dict, *, forward_return: float, spread: float, label_at: float, available_at: float) -> dict:
    return {
        "engine": position["engine"],
        "symbol": position["symbol"],
        "horizon_sec": position["horizon"],
        "forward_return": forward_return,
        "spread": spread,
        "label_at": label_at,
        "available_at": available_at,
        **position["features"],
    }


def simulate_executable_policy(
    events: list[dict],
    *,
    policy: str,
    starting_cash: float,
    notional: float | None = None,
    max_positions: int = VERIFIED_MAX_CONCURRENT_PER_ENGINE,
    calibration: dict | None = None,
    calibrations: dict | None = None,
    seed_outcomes: list[dict] | None = None,
    freeze: bool = False,
) -> dict:
    """Run one policy through a chronological event stream.

    ``calibrated`` learns each engine from that engine's own matured outcomes,
    including executable opportunities it did not buy. A passed-in fit is kept
    until that engine has enough of its own matured outcomes to replace it.
    """
    cash = float(starting_cash)
    positions: dict[tuple[str, str], dict] = {}
    learned: list[dict] = [dict(row) for row in (seed_outcomes or [])]
    models: dict[str, dict | None] = dict.fromkeys(ENGINES)
    supplied = dict(calibrations or {})
    if calibration is not None and calibration.get("engine"):
        supplied[str(calibration["engine"])] = calibration
    for engine, model in supplied.items():
        if engine in models and isinstance(model, dict) and model.get("ready"):
            models[engine] = model
    pending_misses: list[dict] = []
    trades: list[dict] = []
    peak = cash
    max_drawdown = 0.0
    last_mark = cash

    def _matured(engine: str, now: float) -> list[dict]:
        return [
            row
            for row in learned
            if row.get("engine") == engine
            and row.get("available_at") is not None
            and float(row["available_at"]) <= now
            and (row.get("label_at") is None or float(row["available_at"]) > float(row["label_at"]))
        ]

    def _mark(event: dict) -> float:
        equity = cash
        for (_engine, symbol), pos in positions.items():
            book = (event.get("books") or {}).get(symbol)
            sold = _walk(book["bids"], pos["qty"], buy=False) if book and book.get("bids") else None
            equity += pos["cost"] if sold is None else sold[0] * sold[1] * (1.0 - TAKER_FEE) + pos["cost"] * (1.0 - sold[0] / pos["qty"])
        return equity

    for event in sorted(events, key=lambda item: float(item["ts"])):
        now = float(event["ts"])
        received = float(event["received_at"]) if event.get("received_at") is not None else now
        if not freeze:
            for engine in ENGINES:
                matured = _matured(engine, now)
                fitted = fit_horizon_calibration(matured, engine=engine)
                if fitted.get("ready"):
                    models[engine] = fitted
        books = event.get("books") or {}
        still_pending = []
        for miss in pending_misses:
            if miss.get("outcome") is not None:
                if received > float(miss["outcome"]["label_at"]):
                    done = dict(miss["outcome"])
                    done["available_at"] = received
                    learned.append(done)
                else:
                    still_pending.append(miss)
                continue
            book = books.get(miss["symbol"])
            if book is None or not book.get("bids") or book.get("spread") is None or now < float(miss["opened"]) + float(miss["horizon"]) or received <= now:
                still_pending.append(miss)
                continue
            sold = _walk(book["bids"], miss["qty"], buy=False)
            if sold is None:
                still_pending.append(miss)
                continue
            proceeds = sold[0] * sold[1] * (1.0 - TAKER_FEE)
            cost = miss["cost"] * (sold[0] / miss["qty"])
            learned.append(
                _sample(
                    miss,
                    forward_return=(proceeds - cost) / cost,
                    spread=float(book["spread"]),
                    label_at=now,
                    available_at=received,
                )
            )
        pending_misses = still_pending
        for engine in ENGINES:
            horizon = verified_horizon_seconds(engine)
            model = models[engine]
            for symbol in UNIVERSE:
                book = books.get(symbol)
                key = (engine, symbol)
                position = positions.get(key)
                features = _features(event, symbol)
                if symbol.startswith("BTC"):
                    features["relative_strength"] = None
                if position is not None and book and book.get("bids"):
                    sold_mark = _walk(book["bids"], position["qty"], buy=False)
                    if sold_mark is not None and position["cost"] > 0:
                        position["open_net"] = sold_mark[0] * sold_mark[1] * (1.0 - TAKER_FEE) / position["cost"] - 1.0
                    touch = book["bids"][0][0]
                    if touch > 0:
                        position["worst"] = min(float(position.get("worst", touch)), float(touch))
                    entry_price = float(position.get("entry_price") or 0.0)
                    adverse = (entry_price - float(position.get("worst", entry_price))) / entry_price if entry_price > 0 else 0.0
                    spread = book.get("spread")
                    values = (
                        None
                        if spread is None
                        else action_values(
                            round_trip_cost=2.0 * TAKER_FEE,
                            spread=spread,
                            open_net=position["open_net"],
                            calibration=model,
                            engine=engine,
                            **features,
                        )
                    )
                    protective = adverse >= _catastrophic_pct(engine)
                    research_exit = policy == "calibrated" and values is not None and values["SELL"] > values["HOLD"]
                    exit_now = protective or now - float(position["opened"]) >= horizon or research_exit
                    if exit_now:
                        sold = _walk(book["bids"], position["qty"], buy=False)
                        if sold is not None:
                            qty, price = sold
                            fraction = qty / position["qty"]
                            cost_released = position["cost"] * fraction
                            proceeds = qty * price * (1.0 - TAKER_FEE)
                            cash += proceeds
                            trades.append({"engine": engine, "symbol": symbol, "side": "SELL", "net": proceeds - cost_released, "ts": now, "qty": qty})
                            if spread is not None and cost_released > 0:
                                outcome = _sample(
                                    position,
                                    forward_return=(proceeds - cost_released) / cost_released,
                                    spread=float(spread),
                                    label_at=now,
                                    available_at=received,
                                )
                                if received > now:
                                    learned.append(outcome)
                                else:
                                    pending_misses.append({**position, "resolve_after": now, "outcome": outcome})
                            position["qty"] -= qty
                            position["cost"] -= cost_released
                            if position["qty"] <= 1e-12 or position["cost"] <= 1e-8:
                                del positions[key]
                    continue
                if position is not None or book is None or not book.get("asks") or book.get("spread") is None:
                    continue
                if sum(1 for held_engine, _held_symbol in positions if held_engine == engine) >= max_positions:
                    continue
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
                        engine=engine,
                        **features,
                    )
                    take = values is not None and values["BUY"] > values["HOLD"]
                ask = book["asks"][0][0]
                if notional is None:
                    requested = authorized_buy_quantity(
                        engine=engine,
                        symbol=symbol,
                        ask=ask,
                        cash=cash,
                        equity=cash + sum(pos["cost"] for pos in positions.values()),
                        open_positions=positions,
                        atr=(event.get("atr") or {}).get(symbol),
                    )
                else:
                    budget = min(float(notional), cash / (1.0 + TAKER_FEE))
                    requested = 0.0 if ask <= 0 or budget <= 0 else budget / ask
                if requested <= 0:
                    continue
                bought = _walk(book["asks"], requested, buy=True)
                if bought is None:
                    continue
                qty, price = bought
                cost = qty * price * (1.0 + TAKER_FEE)
                if cost > cash:
                    continue
                record = {
                    "engine": engine,
                    "symbol": symbol,
                    "horizon": horizon,
                    "features": features,
                    "qty": qty,
                    "cost": cost,
                    "opened": now,
                }
                if not take:
                    pending_misses.append(record)
                    continue
                cash -= cost
                positions[key] = {**record, "entry_price": price, "open_net": 0.0, "worst": price}
                trades.append({"engine": engine, "symbol": symbol, "side": "BUY", "net": 0.0, "ts": now, "qty": qty})
        last_mark = _mark(event)
        peak = max(peak, last_mark)
        max_drawdown = max(max_drawdown, peak - last_mark)
    equity = cash
    for pos in positions.values():
        equity += pos["cost"]
    return {
        "policy": policy,
        "cash": cash,
        "open_cost": sum(pos["cost"] for pos in positions.values()),
        "equity": equity,
        "marked_equity": last_mark,
        "trades": trades,
        "max_drawdown": max_drawdown,
        "learned": len(learned),
        "outcomes": learned,
        "pending": len(pending_misses) + sum(1 for row in learned if row.get("available_at") is not None),
        "models": {engine: None if models[engine] is None else {"ready": bool(models[engine].get("ready")), "n": models[engine].get("n")} for engine in ENGINES},
        "calibrations": {engine: models[engine] for engine in ENGINES},
    }


def eight_way(results: dict[str, dict]) -> dict[str, dict[str, float]]:
    """Net of closed sells by engine and coin for each policy result."""
    table: dict[str, dict[str, float]] = {}
    for policy, result in results.items():
        cells = {f"{engine}:{symbol}": 0.0 for engine in ENGINES for symbol in UNIVERSE}
        for trade in result["trades"]:
            if trade["side"] == "SELL":
                cells[f"{trade['engine']}:{trade['symbol']}"] += float(trade["net"])
        table[policy] = cells
    return table
