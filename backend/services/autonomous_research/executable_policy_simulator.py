"""Chronological paper simulation for research policies.

Outcomes stay pending until their availability time. DAY and SCALP keep
separate fits. A partial sale reduces quantity and cost together. The
simulator does not submit orders.
"""

from __future__ import annotations

import math
from types import SimpleNamespace

from backend.config.trading_economics import TAKER_FEE
from backend.services.autonomous_research.executable_action_value import (
    action_values,
    features_for,
    fit_horizon_calibration,
    liquidity_over_horizon,
    spread_ratio,
)
from backend.services.paper_position_management import verified_horizon_seconds
from backend.services.verified_alpha_signals import (
    DAY_LEAD_LAG_CATASTROPHIC_PCT,
    SCALP_VERIFIED_CATASTROPHIC_PCT,
    VERIFIED_MAX_CONCURRENT_PER_ENGINE,
    VERIFIED_SIGNAL_COOLDOWN_SEC,
)

UNIVERSE = ("BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT")
ENGINES = ("DAY_V2", "SCALP_V2")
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


def _consume(levels: list[tuple[float, float]], quantity: float) -> list[tuple[float, float]]:
    left = float(quantity)
    kept = []
    for price, size in levels:
        if left <= 1e-12:
            kept.append((price, size))
            continue
        take = min(left, size)
        left -= take
        remain = size - take
        if remain > 1e-12:
            kept.append((price, remain))
    return kept


def _features(event: dict, symbol: str, engine: str, as_of: float) -> dict:
    """Decision-time features. Liquidity uses that engine's horizon, not the other engine's."""
    raw = (event.get("features") or {}).get(symbol, {})
    engine_raw = ((event.get("features") or {}).get(engine) or {}).get(symbol, {})
    values = {name: engine_raw.get(name, raw.get(name)) for name in features_for(engine)}
    values["liquidity"] = engine_raw.get("liquidity")
    depth = (event.get("depth") or {}).get(symbol)
    if depth:
        values["liquidity"] = liquidity_over_horizon(depth, as_of, verified_horizon_seconds(engine))
    if symbol.startswith("BTC"):
        values["relative_strength"] = None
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


OUTCOME_REVISION = 2


def _sample(position: dict, *, action_head: str, features: dict, forward_return: float, spread: float, decision_at: float, label_at: float) -> dict:
    return {
        "engine": position["engine"],
        "action_head": action_head,
        "symbol": position["symbol"],
        "horizon_sec": position["horizon"],
        "decision_at": decision_at,
        "forward_return": forward_return,
        "spread": spread,
        "label_at": label_at,
        "available_at": None,
        "complete": True,
        "outcome_revision": OUTCOME_REVISION,
        "outcome_revision_current": OUTCOME_REVISION,
        **features,
    }


def _liquidation_net(position: dict, sold: tuple[float, float] | None) -> float | None:
    """Net of the whole decision if the remainder is liquidated on this book."""
    original = float(position.get("original_cost") or 0.0)
    if sold is None or original <= 0 or float(position.get("qty") or 0.0) <= 0:
        return None
    filled, price = sold
    if filled + 1e-12 < float(position["qty"]):
        return None  # an unsold remainder at cost is not executable liquidation
    proceeds = filled * price * (1.0 - TAKER_FEE)
    unsold = float(position["cost"]) * (1.0 - filled / float(position["qty"]))
    realized = float(position.get("realized_proceeds") or 0.0)
    return (realized + proceeds + unsold - original) / original


def _finished(position: dict, spread: float | None, label_at: float) -> list[dict]:
    """Incremental outcomes for every held observation. A partial slice is not a sample."""
    original = float(position.get("original_cost") or 0.0)
    if original <= 0 or float(position.get("qty") or 0.0) > 1e-12:
        return []
    final = (float(position.get("realized_proceeds") or 0.0) - original) / original
    observations = position.get("observations") or []
    return [
        _sample(
            position,
            action_head=observation["action_head"],
            features=observation["features"],
            forward_return=final - float(observation["baseline"]),
            spread=float(observation["spread"]),
            decision_at=float(observation["decision_at"]),
            label_at=label_at,
        )
        for observation in observations
        if observation.get("spread") is not None
    ]


def _observe_continuation(position: dict, features: dict, baseline: float, spread: float, now: float) -> None:
    observations = position.setdefault("observations", [])
    if now < position["opened"] + position["horizon"] / 2:
        return
    if any(observation["action_head"] == "HOLD" for observation in observations):
        return
    observations.append({"action_head": "HOLD", "features": dict(features), "baseline": baseline, "decision_at": now, "spread": spread})


def simulate_executable_policy(
    events: list[dict],
    *,
    policy: str,
    starting_cash: float,
    notional: float | None = None,
    max_positions: int = VERIFIED_MAX_CONCURRENT_PER_ENGINE,
    calibration: dict | None = None,
    calibrations: dict | None = None,
    continuation_calibrations: dict | None = None,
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
    hold_models: dict[str, dict | None] = dict.fromkeys(ENGINES)
    supplied = dict(calibrations or {})
    if calibration is not None and calibration.get("engine"):
        supplied[str(calibration["engine"])] = calibration
    for engine, model in supplied.items():
        if engine in models and isinstance(model, dict) and model.get("ready") and model.get("action_head") == "BUY":
            models[engine] = model
    for engine, model in (continuation_calibrations or {}).items():
        if engine in hold_models and isinstance(model, dict) and model.get("ready") and model.get("action_head") == "HOLD":
            hold_models[engine] = model
    pending_misses: list[dict] = []
    trades: list[dict] = []
    peak = cash
    max_drawdown = 0.0
    last_mark = cash
    last_exit: dict[tuple[str, str], float] = {}

    def _mark(event: dict) -> float:
        equity = cash
        for (_engine, symbol), pos in positions.items():
            book = (event.get("books") or {}).get(symbol)
            sold = _walk(book["bids"], pos["qty"], buy=False) if book and book.get("bids") else None
            equity += pos["cost"] if sold is None else sold[0] * sold[1] * (1.0 - TAKER_FEE) + pos["cost"] * (1.0 - sold[0] / pos["qty"])
        return equity

    def valid_clock(event: dict) -> bool:
        try:
            receipt, quote = float(event["received_at"]), float(event["ts"])
        except (KeyError, TypeError, ValueError, OverflowError):
            return False
        return math.isfinite(receipt) and math.isfinite(quote) and receipt >= quote

    ordered = [event for event in events if valid_clock(event)]
    for event in sorted(ordered, key=lambda item: float(item["received_at"])):
        now = float(event["received_at"])
        if not freeze:
            for engine in ENGINES:
                fitted = fit_horizon_calibration(learned, engine=engine, before_epoch=now)
                if fitted.get("ready"):
                    models[engine] = fitted
                hold_fit = fit_horizon_calibration(learned, engine=engine, action_head="HOLD", before_epoch=now)
                if hold_fit.get("ready"):
                    hold_models[engine] = hold_fit
        books = {}
        for symbol, book in (event.get("books") or {}).items():
            books[symbol] = {
                "bids": [tuple(level) for level in book.get("bids") or ()],
                "asks": [tuple(level) for level in book.get("asks") or ()],
                "spread": book.get("spread"),
            }
        for engine in ENGINES:
            horizon = verified_horizon_seconds(engine)
            model = models[engine]
            for symbol in UNIVERSE:
                book = books.get(symbol)
                key = (engine, symbol)
                position = positions.get(key)
                features = _features(event, symbol, engine, now)
                if position is not None and book and book.get("bids"):
                    sold_mark = _walk(book["bids"], position["qty"], buy=False)
                    baseline = _liquidation_net(position, sold_mark)
                    if baseline is not None:
                        position["open_net"] = baseline
                    touch = book["bids"][0][0]
                    if touch > 0:
                        position["worst"] = min(float(position.get("worst", touch)), float(touch))
                    entry_price = float(position.get("entry_price") or 0.0)
                    adverse = (entry_price - float(position.get("worst", entry_price))) / entry_price if entry_price > 0 else 0.0
                    spread = book.get("spread")
                    if spread is None and book.get("asks"):
                        spread = spread_ratio(float(touch), float(book["asks"][0][0]))
                    values = (
                        None
                        if spread is None or baseline is None
                        else action_values(
                            round_trip_cost=2.0 * TAKER_FEE,
                            spread=spread,
                            open_net=baseline,
                            calibration=hold_models[engine],
                            engine=engine,
                            **features,
                        )
                    )
                    protective = adverse >= _catastrophic_pct(engine)
                    research_exit = (
                        policy == "calibrated" and now >= position["opened"] + horizon / 2 and not position.get("continuation_evaluated") and values is not None and values["SELL"] > values["HOLD"]
                    )
                    if now >= position["opened"] + horizon / 2 and values is not None:
                        position["continuation_evaluated"] = True
                    exit_now = protective or now - float(position["opened"]) >= horizon or research_exit
                    if not exit_now and baseline is not None and spread is not None:
                        _observe_continuation(position, features, baseline, float(spread), now)
                    if exit_now:
                        sold = _walk(book["bids"], position["qty"], buy=False)
                        if sold is not None:
                            qty, price = sold
                            fraction = qty / position["qty"]
                            cost_released = position["cost"] * fraction
                            proceeds = qty * price * (1.0 - TAKER_FEE)
                            cash += proceeds
                            book["bids"] = _consume(book["bids"], qty)
                            trades.append({"engine": engine, "symbol": symbol, "side": "SELL", "net": proceeds - cost_released, "ts": now, "qty": qty, "fee": qty * price * TAKER_FEE})
                            position["realized_proceeds"] = float(position.get("realized_proceeds") or 0.0) + proceeds
                            position["qty"] -= qty
                            position["cost"] -= cost_released
                            if position["qty"] <= 1e-12 or position["cost"] <= 1e-8:
                                position["qty"] = 0.0
                                finished = _finished(position, None if spread is None else float(spread), now)
                                if finished:
                                    pending_misses.append({"outcomes": finished})
                                last_exit[key] = now
                                del positions[key]
                    continue
                if position is not None or book is None or not book.get("asks") or book.get("spread") is None:
                    continue
                if sum(1 for held_engine, _held_symbol in positions if held_engine == engine) >= max_positions:
                    continue
                if policy == "calibrated" and now - last_exit.get(key, -1e18) < VERIFIED_SIGNAL_COOLDOWN_SEC:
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
                    if requested * ask < 11.0:
                        requested = 0.0
                if requested <= 0:
                    continue
                bought = _walk(book["asks"], requested, buy=True)
                if bought is None:
                    continue
                qty, price = bought
                cost = qty * price * (1.0 + TAKER_FEE)
                if cost > cash + 1e-9:
                    continue
                record = {
                    "engine": engine,
                    "symbol": symbol,
                    "horizon": horizon,
                    "features": features,
                    "qty": qty,
                    "cost": cost,
                    "original_cost": cost,
                    "realized_proceeds": 0.0,
                    "opened": now,
                    "entry_price": price,
                    "worst": price,
                    "observations": [{"action_head": "BUY", "features": dict(features), "baseline": 0.0, "decision_at": now, "spread": float(book["spread"])}],
                }
                if not take:
                    pending_misses.append(record)
                    continue
                book["asks"] = _consume(book["asks"], qty)
                cash -= cost
                positions[key] = {**record, "open_net": 0.0}
                trades.append({"engine": engine, "symbol": symbol, "side": "BUY", "net": 0.0, "ts": now, "qty": qty, "fee": qty * price * TAKER_FEE})
        still_pending = []
        for miss in pending_misses:
            if miss.get("outcomes"):
                waiting = []
                for outcome in miss["outcomes"]:
                    if now > float(outcome["label_at"]):
                        done = dict(outcome)
                        done["available_at"] = now
                        learned.append(done)
                    else:
                        waiting.append(outcome)
                if waiting:
                    still_pending.append({"outcomes": waiting})
                continue
            book = books.get(miss["symbol"])
            if book is None or not book.get("bids"):
                still_pending.append(miss)
                continue
            touch = float(book["bids"][0][0])
            if touch > 0:
                miss["worst"] = min(float(miss.get("worst", touch)), touch)
            entry_price = float(miss.get("entry_price") or 0.0)
            adverse = (entry_price - float(miss.get("worst", entry_price))) / entry_price if entry_price > 0 else 0.0
            due = adverse >= _catastrophic_pct(miss["engine"]) or now >= float(miss["opened"]) + float(miss["horizon"])
            if not due:
                marked = _walk(list(book["bids"]), miss["qty"], buy=False)
                baseline = _liquidation_net(miss, marked)
                if baseline is not None:
                    current = _features(event, miss["symbol"], miss["engine"], now)
                    spread = book.get("spread")
                    if spread is not None:
                        _observe_continuation(miss, current, baseline, float(spread), now)
                still_pending.append(miss)
                continue
            sold = _walk(list(book["bids"]), miss["qty"], buy=False)
            if sold is None:
                still_pending.append(miss)
                continue
            qty, price = sold
            fraction = qty / miss["qty"]
            proceeds = qty * price * (1.0 - TAKER_FEE)
            miss["realized_proceeds"] = float(miss.get("realized_proceeds") or 0.0) + proceeds
            miss["qty"] -= qty
            miss["cost"] -= miss["cost"] * fraction
            spread = book.get("spread")
            if spread is None and book.get("asks"):
                spread = spread_ratio(touch, float(book["asks"][0][0]))
            if miss["qty"] <= 1e-12 or miss["cost"] <= 1e-8:
                miss["qty"] = 0.0
                finished = _finished(miss, spread, now)
                if finished:
                    still_pending.append({"outcomes": finished})
                continue
            still_pending.append(miss)
        pending_misses = still_pending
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
        "pending": len(pending_misses),
        "models": {engine: None if models[engine] is None else {"ready": bool(models[engine].get("ready")), "n": models[engine].get("n")} for engine in ENGINES},
        "calibrations": {engine: models[engine] for engine in ENGINES},
        "continuation_calibrations": hold_models,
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
