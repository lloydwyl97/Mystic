from backend.services.autonomous_research.executable_action_value import (
    action_values,
    fit_horizon_calibration,
    liquidity_change,
    momentum_change,
    relative_strength_feature,
)
from backend.services.autonomous_research.executable_policy_simulator import simulate_executable_policy


def _samples(depth: float, forward: float, n: int = 24) -> list[dict]:
    return [{"forward_return": forward, "spread": 0.001, "depth_change": depth, "momentum": -0.01, "available_at": 20.0, "label_at": 10.0} for _ in range(n)]


def test_doubled_depth_cannot_become_a_fifty_percent_buy():
    calm = fit_horizon_calibration(_samples(0.0, 0.001) + _samples(0.05, 0.001), engine="SCALP_V2")
    valued = action_values(round_trip_cost=0.0004, spread=0.001, depth_change=1.0, calibration=calm, engine="SCALP_V2")
    assert valued is not None
    assert valued["BUY"] < 0.05
    assert action_values(round_trip_cost=0.0004, spread=None, calibration=calm) is None


def test_a_learned_deterioration_can_prefer_selling():
    samples = []
    for momentum, forward in ((-0.02, -0.03), (-0.01, -0.02), (0.0, 0.0), (0.01, 0.02)):
        samples.extend({"forward_return": forward, "spread": 0.001, "momentum": momentum, "available_at": 5.0, "label_at": 1.0} for _ in range(8))
    model = fit_horizon_calibration(samples, engine="SCALP_V2")
    values = action_values(round_trip_cost=0.0004, spread=0.001, open_net=0.0, momentum=-0.02, calibration=model, engine="SCALP_V2")
    assert values is not None
    assert values["SELL"] > values["HOLD"]
    assert relative_strength_feature("BTCUSDT", 0.02, 0.01) is None
    assert relative_strength_feature("ETHUSDT", 0.02, 0.01) == 0.01
    closes = [(float(i), 100.0 + i) for i in range(12)]
    assert momentum_change(closes, 9.0) == momentum_change([*closes, (20.0, 1.0)], 9.0)
    assert liquidity_change([(1.0, 10.0)], 1.0) is None


def test_future_outcome_cannot_change_the_current_decision_and_cash_buys_nothing():
    book = {"bids": [(100.0, 5.0)], "asks": [(100.1, 5.0)], "spread": 0.001}
    event = {"ts": 10.0, "books": dict.fromkeys(("BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT"), book), "features": {}}
    later = {"ts": 4000.0, "books": event["books"], "features": {}}
    cash = simulate_executable_policy([event, later], policy="cash", starting_cash=1000.0)
    assert cash["trades"] == []
    assert cash["equity"] == 1000.0
    adaptive = simulate_executable_policy(
        [{**event, "adaptive": {"DAY_V2": {"BTCUSDT": True}}}, later],
        policy="adaptive",
        starting_cash=1000.0,
    )
    assert adaptive["trades"][0] == {"engine": "DAY_V2", "symbol": "BTCUSDT", "side": "BUY", "net": 0.0, "ts": 10.0}
    assert any(trade["side"] == "SELL" and trade["ts"] == 4000.0 for trade in adaptive["trades"])
