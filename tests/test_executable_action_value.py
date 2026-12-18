from pathlib import Path

from backend.services.autonomous_research.executable_action_value import action_values, liquidity_change, momentum_change


def test_momentum_and_liquidity_ignore_later_observations():
    closes = [(float(i), 100.0 + i) for i in range(12)]
    as_of = 9.0
    assert momentum_change(closes, as_of) == momentum_change([*closes, (20.0, 1000.0)], as_of)
    depth = [(1.0, 10.0), (2.0, 12.0), (3.0, 4.0)]
    assert liquidity_change(depth, 2.0) == 12.0 / 10.0 - 1.0


def test_flat_hold_is_cash_and_open_sell_pays_the_exit_cost():
    flat = action_values(forecast_net=0.01, round_trip_cost=0.004, spread=0.001, momentum=0.0, open_net=None)
    assert flat["HOLD"] == 0.0
    assert flat["BUY"] == 0.005
    held = action_values(forecast_net=0.01, round_trip_cost=0.004, spread=0.0, momentum=None, open_net=0.008)
    assert held["HOLD"] == 0.008
    assert held["SELL"] == 0.006


def test_order_path_does_not_import_the_action_values():
    root = Path(__file__).resolve().parents[1] / "backend" / "services"
    for name in ("verified_paper_execution.py", "portfolio_engine_integration.py", "paper_policy_comparison.py"):
        text = (root / name).read_text()
        assert "executable_action_value" not in text
