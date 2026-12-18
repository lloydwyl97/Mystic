from pathlib import Path

from backend.services.autonomous_research.executable_action_value import (
    action_values,
    liquidity_change,
    momentum_change,
    sequential_account,
)


def test_momentum_and_liquidity_ignore_later_observations():
    closes = [(float(i), 100.0 + i) for i in range(12)]
    as_of = 9.0
    assert momentum_change(closes, as_of) == momentum_change([*closes, (20.0, 1000.0)], as_of)
    depth = [(1.0, 10.0), (2.0, 12.0), (3.0, 4.0)]
    assert liquidity_change(depth, 2.0) == 12.0 / 10.0 - 1.0
    assert liquidity_change([(1.0, 10.0)], 1.0) is None


def test_deterioration_can_make_sell_worth_more_than_hold():
    flat = action_values(forecast_net=0.01, round_trip_cost=0.004, spread=0.001, momentum=0.0, open_net=None)
    assert flat["HOLD"] == 0.0
    assert flat["SELL"] == 0.0
    assert flat["BUY"] == 0.005
    calm = action_values(forecast_net=0.0, round_trip_cost=0.004, open_net=0.008, engine="SCALP_V2")
    assert calm["SELL"] == calm["HOLD"]
    falling = action_values(forecast_net=0.0, round_trip_cost=0.004, momentum=-0.01, depth_change=-0.02, open_net=0.008, engine="SCALP_V2")
    assert falling["SELL"] > falling["HOLD"]
    day = action_values(forecast_net=0.0, round_trip_cost=0.004, momentum=-0.01, open_net=0.008, engine="DAY_V2")
    scalp = action_values(forecast_net=0.0, round_trip_cost=0.004, momentum=-0.01, open_net=0.008, engine="SCALP_V2")
    assert scalp["HOLD"] < day["HOLD"]
    assert day["SELL"] == scalp["SELL"]


def test_exit_cost_is_not_charged_twice_when_comparing_hold_and_sell():
    values = action_values(forecast_net=0.0, round_trip_cost=0.004, spread=0.001, momentum=-0.02, open_net=0.01, engine="DAY_V2")
    assert values["SELL"] - values["HOLD"] == -action_values(forecast_net=0.0, round_trip_cost=0.0, spread=0.0, momentum=-0.02, open_net=0.0, engine="DAY_V2")["HOLD"]


def test_sequential_account_keeps_cash_flat_and_skips_missing_results():
    result = sequential_account(
        [{"adaptive": -2.0, "structural": 1.0}, {"adaptive": None, "structural": -0.5}],
        starting_equity=100.0,
    )
    assert result == {"adaptive": 98.0, "structural": 100.5, "cash": 100.0}


def test_order_path_does_not_import_the_action_values():
    root = Path(__file__).resolve().parents[1] / "backend" / "services"
    for name in ("verified_paper_execution.py", "portfolio_engine_integration.py", "paper_policy_comparison.py"):
        text = (root / name).read_text()
        assert "executable_action_value" not in text
