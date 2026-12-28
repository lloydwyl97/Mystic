from backend.services.autonomous_research.executable_action_value import (
    action_values,
    fit_horizon_calibration,
    liquidity_change,
    momentum_change,
    relative_strength_feature,
)
from backend.services.autonomous_research.executable_policy_simulator import simulate_executable_policy


def _samples(depth: float, forward: float, n: int = 24) -> list[dict]:
    return [
        {
            "action_head": "BUY",
            "forward_return": forward,
            "spread": 0.001,
            "depth_change": depth,
            "momentum": -0.01,
            "available_at": 20.0,
            "label_at": 10.0,
            "decision_at": 1.0,
            "outcome_revision": 1,
            "outcome_revision_current": 1,
            "engine": "SCALP_V2",
            "symbol": "ETHUSDT",
            "horizon_sec": 1800,
            "complete": True,
        }
        for _ in range(n)
    ]


def test_doubled_depth_cannot_become_a_fifty_percent_buy():
    calm = fit_horizon_calibration(_samples(0.0, 0.001) + _samples(0.05, 0.001), engine="SCALP_V2")
    valued = action_values(round_trip_cost=0.0004, spread=0.001, depth_change=1.0, calibration=calm, engine="SCALP_V2")
    assert valued is not None
    assert valued["BUY"] < 0.05
    assert action_values(round_trip_cost=0.0004, spread=None, calibration=calm) is None


def test_a_learned_deterioration_can_prefer_selling():
    samples = []
    for momentum, forward in ((-0.02, -0.03), (-0.01, -0.02), (0.0, 0.0), (0.01, 0.02)):
        samples.extend(
            {
                "action_head": "HOLD",
                "forward_return": forward,
                "spread": 0.001,
                "momentum": momentum,
                "available_at": 5.0,
                "label_at": 1.0,
                "decision_at": 1.0,
                "outcome_revision": 1,
                "outcome_revision_current": 1,
                "engine": "SCALP_V2",
                "symbol": "ETHUSDT",
                "horizon_sec": 1800,
                "complete": True,
            }
            for _ in range(8)
        )
    model = fit_horizon_calibration(samples, engine="SCALP_V2", action_head="HOLD")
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
    event = {"ts": 10.0, "received_at": 11.0, "books": dict.fromkeys(("BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT"), book), "features": {}}
    later = {"ts": 4000.0, "received_at": 4001.0, "books": event["books"], "features": {}}
    cash = simulate_executable_policy([event, later], policy="cash", starting_cash=1000.0, notional=62.5)
    assert cash["trades"] == []
    assert cash["equity"] == 1000.0
    adaptive = simulate_executable_policy(
        [{**event, "adaptive": {"DAY_V2": {"BTCUSDT": True}}}, later],
        policy="adaptive",
        starting_cash=1000.0,
        notional=62.5,
    )
    assert adaptive["trades"][0]["engine"] == "DAY_V2"
    assert adaptive["trades"][0]["symbol"] == "BTCUSDT"
    assert adaptive["trades"][0]["side"] == "BUY"
    assert adaptive["trades"][0]["ts"] == 11.0
    assert any(trade["side"] == "SELL" and trade["ts"] == 4001.0 for trade in adaptive["trades"])


def test_pending_outcomes_stay_until_their_clock_and_engines_do_not_share_a_fit():
    book = {"bids": [(99.0, 0.2), (98.0, 5.0)], "asks": [(100.0, 20.0)], "spread": 0.01}
    event = {
        "ts": 10.0,
        "received_at": 11.0,
        "books": {"BTCUSDT": book},
        "features": {"BTCUSDT": {"momentum": -0.02}},
        "adaptive": {"DAY_V2": {"BTCUSDT": True}},
    }
    held = simulate_executable_policy([event], policy="adaptive", starting_cash=1000.0, notional=500.0)
    assert held["pending"] > 0
    assert held["models"]["DAY_V2"] is None
    assert held["models"]["SCALP_V2"] is None
    sell = next(trade for trade in held["trades"] if trade["side"] == "SELL") if any(trade["side"] == "SELL" for trade in held["trades"]) else None
    assert sell is None or sell["qty"] < 5.0


def test_a_partial_sale_keeps_the_remaining_cost():
    book = {"bids": [(100.0, 0.1)], "asks": [(100.1, 5.0)], "spread": 0.001}
    buy = {"ts": 10.0, "received_at": 11.0, "books": {"ETHUSDT": book}, "adaptive": {"SCALP_V2": {"ETHUSDT": True}}}
    flat = {"ts": 2000.0, "received_at": 2001.0, "books": {"ETHUSDT": {"bids": [(100.0, 0.1)], "asks": [(100.1, 5.0)], "spread": 0.001}}}
    result = simulate_executable_policy([buy, flat], policy="adaptive", starting_cash=1000.0, notional=50.0)
    sells = [trade for trade in result["trades"] if trade["side"] == "SELL"]
    assert sells and abs(sells[0]["qty"] - 0.1) < 1e-9
    assert result["open_cost"] > 0


def test_a_missing_clock_and_the_other_engine_do_not_enter_the_fit():
    day_rows = [
        {
            "action_head": "BUY",
            "forward_return": 0.01,
            "spread": 0.001,
            "momentum": 0.01,
            "engine": "DAY_V2",
            "symbol": "BTCUSDT",
            "horizon_sec": 3600,
            "available_at": 5.0,
            "label_at": 1.0,
            "decision_at": 1.0,
            "outcome_revision": 1,
            "outcome_revision_current": 1,
            "complete": True,
        }
        for _ in range(24)
    ]
    mixed = [
        *day_rows,
        {"forward_return": 9.0, "spread": 0.001, "engine": "SCALP_V2", "symbol": "ETHUSDT", "horizon_sec": 1800, "available_at": 5.0, "label_at": 1.0, "complete": True},
        {"forward_return": 9.0, "spread": 0.001, "engine": "DAY_V2", "symbol": "BTCUSDT", "horizon_sec": 3600},
        {
            "forward_return": 9.0,
            "spread": 0.001,
            "engine": "DAY_V2",
            "symbol": "BTCUSDT",
            "horizon_sec": 3600,
            "available_at": 5.0,
            "label_at": 1.0,
            "decision_at": 1.0,
            "outcome_revision": 1,
            "outcome_revision_current": 2,
            "complete": True,
        },
    ]
    assert fit_horizon_calibration(mixed, engine="SCALP_V2")["ready"] is False
    day = fit_horizon_calibration(mixed, engine="DAY_V2")
    assert day["ready"] is True
    assert abs(day["intercept"] - 0.01) < 1e-9


def test_a_future_close_cannot_change_trend_or_volatility():
    from backend.services.autonomous_research.executable_action_value import regime_change, trend_deterioration, volatility_change

    closes = [(float(index), 100.0 + index) for index in range(12)]
    later = [*closes, (30.0, 1.0)]
    assert trend_deterioration(closes, 9.0) == trend_deterioration(later, 9.0)
    assert volatility_change(closes, 11.0) == volatility_change(later, 11.0)
    assert regime_change(closes, 11.0) == regime_change(later, 11.0)


def test_protective_stop_sells_before_the_horizon_and_a_partial_book_keeps_the_rest():
    opened = {"bids": [(100.0, 5.0)], "asks": [(100.1, 5.0)], "spread": 0.001}
    crashed = {"bids": [(90.0, 0.05)], "asks": [(90.1, 5.0)], "spread": 0.001}
    buy = {"ts": 10.0, "received_at": 11.0, "books": {"BTCUSDT": opened}, "adaptive": {"DAY_V2": {"BTCUSDT": True}}}
    crash = {"ts": 70.0, "received_at": 71.0, "books": {"BTCUSDT": crashed}}
    result = simulate_executable_policy([buy, crash], policy="adaptive", starting_cash=1000.0, notional=50.0)
    sells = [trade for trade in result["trades"] if trade["side"] == "SELL"]
    assert sells and sells[0]["ts"] == 71.0
    assert abs(sells[0]["qty"] - 0.05) < 1e-9
    assert result["open_cost"] > 0


def test_authorized_size_uses_cash_the_sleeve_and_the_exchange_minimum():
    from backend.services.autonomous_research.executable_policy_simulator import authorized_buy_quantity

    sized = authorized_buy_quantity(engine="DAY_V2", symbol="BTCUSDT", ask=100.0, cash=1000.0, equity=1000.0, open_positions={})
    assert sized > 0
    assert sized * 100.0 <= 1000.0
    assert sized * 100.0 >= 11.0
    blocked = authorized_buy_quantity(engine="SCALP_V2", symbol="ETHUSDT", ask=100.0, cash=5.0, equity=5.0, open_positions={})
    assert blocked == 0.0


def test_a_research_sell_does_not_close_the_adaptive_position():
    samples = []
    for momentum, forward in ((-0.02, -0.03), (-0.01, -0.02), (0.0, 0.0), (0.01, 0.02)):
        samples.extend(
            {
                "action_head": "HOLD",
                "forward_return": forward,
                "spread": 0.001,
                "momentum": momentum,
                "available_at": 5.0,
                "label_at": 1.0,
                "decision_at": 1.0,
                "outcome_revision": 1,
                "outcome_revision_current": 1,
                "engine": "DAY_V2",
                "symbol": "BTCUSDT",
                "horizon_sec": 3600,
                "complete": True,
            }
            for _ in range(8)
        )
    model = fit_horizon_calibration(samples, engine="DAY_V2", action_head="HOLD")
    valued = action_values(round_trip_cost=0.0004, spread=0.001, open_net=0.0, momentum=-0.02, calibration=model, engine="DAY_V2")
    assert model["ready"] is True
    assert valued is not None and valued["SELL"] > valued["HOLD"]
    book = {"bids": [(100.0, 5.0)], "asks": [(100.1, 5.0)], "spread": 0.001}
    buy = {"ts": 10.0, "received_at": 11.0, "books": {"BTCUSDT": book}, "features": {"BTCUSDT": {"momentum": -0.02}}, "adaptive": {"DAY_V2": {"BTCUSDT": True}}}
    later = {"ts": 1810.0, "received_at": 1811.0, "books": {"BTCUSDT": book}, "features": {"BTCUSDT": {"momentum": -0.02}}}
    result = simulate_executable_policy([buy, later], policy="adaptive", starting_cash=1000.0, notional=50.0, continuation_calibrations={"DAY_V2": model}, freeze=True)
    assert not any(trade["side"] == "SELL" for trade in result["trades"])


def test_research_action_values_do_not_have_order_authority():
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    for relative in (
        "backend/services/verified_paper_execution.py",
        "backend/services/portfolio_engine_integration.py",
        "backend/services/paper_policy_comparison.py",
    ):
        text = (root / relative).read_text(encoding="utf-8")
        assert "executable_action_value" not in text
        assert "executable_policy_simulator" not in text


def test_a_quote_cannot_fill_before_it_is_received_or_train_on_a_partial():
    book = {"bids": [(100.0, 5.0)], "asks": [(100.1, 5.0)], "spread": 0.001}
    early = {"ts": 100.0, "received_at": 50.0, "books": {"BTCUSDT": book}, "adaptive": {"DAY_V2": {"BTCUSDT": True}}}
    missing = {"ts": 100.0, "books": {"BTCUSDT": book}, "adaptive": {"DAY_V2": {"BTCUSDT": True}}}
    assert simulate_executable_policy([early, missing], policy="adaptive", starting_cash=1000.0, notional=50.0)["trades"] == []
    first = {"ts": 10.0, "received_at": 11.0, "books": {"ETHUSDT": {"bids": [(100.0, 0.05)], "asks": [(100.1, 5.0)], "spread": 0.001}}, "adaptive": {"SCALP_V2": {"ETHUSDT": True}}}
    second = {"ts": 2000.0, "received_at": 2001.0, "books": {"ETHUSDT": {"bids": [(100.0, 0.05)], "asks": [(100.1, 5.0)], "spread": 0.001}}}
    third = {"ts": 2100.0, "received_at": 2101.0, "books": {"ETHUSDT": {"bids": [(100.0, 5.0)], "asks": [(100.1, 5.0)], "spread": 0.001}}}
    fourth = {"ts": 2200.0, "received_at": 2201.0, "books": {"ETHUSDT": {"bids": [(100.0, 5.0)], "asks": [(100.1, 5.0)], "spread": 0.001}}}
    result = simulate_executable_policy([first, second, third, fourth], policy="adaptive", starting_cash=1000.0, notional=50.0)
    sells = [trade for trade in result["trades"] if trade["side"] == "SELL"]
    assert len(sells) == 2
    assert abs(sum(trade["net"] for trade in sells) - (result["equity"] - 1000.0)) < 1e-6
    complete = [row for row in result["outcomes"] if row.get("complete") and row.get("available_at")]
    assert len(complete) == 1
    assert complete[0]["symbol"] == "ETHUSDT"
    assert complete[0]["engine"] == "SCALP_V2"


def test_each_engine_reads_its_own_liquidity_horizon_and_a_miss_stops_out():
    from backend.services.autonomous_research.executable_action_value import liquidity_over_horizon

    depth = [(0.0, 100.0), (1800.0, 80.0), (3600.0, 50.0)]
    assert liquidity_over_horizon(depth, 3600.0, 1800.0) != liquidity_over_horizon(depth, 3600.0, 3600.0)
    opened = {"bids": [(100.0, 5.0)], "asks": [(100.1, 5.0)], "spread": 0.001}
    crashed = {"bids": [(90.0, 5.0)], "asks": [(90.1, 5.0)], "spread": 0.001}
    buy = {"ts": 10.0, "received_at": 11.0, "books": {"SOLUSDT": opened}, "depth": {"SOLUSDT": depth}}
    crash = {"ts": 70.0, "received_at": 71.0, "books": {"SOLUSDT": crashed}, "depth": {"SOLUSDT": depth}}
    later = {"ts": 200.0, "received_at": 201.0, "books": {"SOLUSDT": crashed}, "depth": {"SOLUSDT": depth}}
    result = simulate_executable_policy([buy, crash, later], policy="cash", starting_cash=1000.0, notional=50.0)
    assert result["trades"] == []
    stopped = [row for row in result["outcomes"] if row.get("engine") == "SCALP_V2" and row.get("symbol") == "SOLUSDT"]
    assert stopped and stopped[0]["label_at"] == 71.0
    assert stopped[0]["available_at"] == 201.0
    assert stopped[0]["decision_at"] is not None
    assert stopped[0]["outcome_revision"] == stopped[0]["outcome_revision_current"]


def test_a_miss_does_not_take_a_real_buy_and_current_features_can_sell():
    thin = {"bids": [(100.0, 5.0)], "asks": [(100.0, 0.2)], "spread": 0.001}
    event = {"ts": 10.0, "received_at": 11.0, "books": {"BTCUSDT": thin}, "adaptive": {"SCALP_V2": {"BTCUSDT": True}}}
    bought = simulate_executable_policy([event], policy="adaptive", starting_cash=1000.0, notional=500.0)
    assert abs(bought["trades"][0]["qty"] - 0.2) < 1e-9
    samples = []
    for momentum, forward in ((-0.02, -0.03), (0.02, 0.03)):
        samples.extend(
            {
                "action_head": "BUY",
                "forward_return": forward,
                "spread": 0.001,
                "momentum": momentum,
                "available_at": 5.0,
                "label_at": 1.0,
                "decision_at": 1.0,
                "outcome_revision": 1,
                "outcome_revision_current": 1,
                "engine": "DAY_V2",
                "symbol": "BTCUSDT",
                "horizon_sec": 3600,
                "complete": True,
            }
            for _ in range(16)
        )
    model = fit_horizon_calibration(samples, engine="DAY_V2")
    continuation = fit_horizon_calibration([dict(row, action_head="HOLD") for row in samples], engine="DAY_V2", action_head="HOLD")
    flat = {"bids": [(100.0, 5.0)], "asks": [(100.1, 5.0)], "spread": 0.001}
    opened = {"ts": 10.0, "received_at": 11.0, "books": {"BTCUSDT": flat}, "features": {"BTCUSDT": {"momentum": 0.02}}, "adaptive": {"DAY_V2": {"BTCUSDT": True}}}
    deteriorated = {"ts": 1810.0, "received_at": 1811.0, "books": {"BTCUSDT": flat}, "features": {"BTCUSDT": {"momentum": -0.02}}}
    held = simulate_executable_policy(
        [opened, deteriorated],
        policy="calibrated",
        starting_cash=1000.0,
        notional=50.0,
        calibrations={"DAY_V2": model},
        continuation_calibrations={"DAY_V2": continuation},
        freeze=True,
    )
    assert any(trade["side"] == "SELL" and trade["ts"] == 1811.0 for trade in held["trades"])
    same = {"ts": 1810.0, "received_at": 1811.0, "books": {"BTCUSDT": flat}, "features": {"BTCUSDT": {"momentum": 0.02}}}
    kept = simulate_executable_policy(
        [opened, same],
        policy="calibrated",
        starting_cash=1000.0,
        notional=50.0,
        calibrations={"DAY_V2": model},
        continuation_calibrations={"DAY_V2": continuation},
        freeze=True,
    )
    assert not any(trade["side"] == "SELL" for trade in kept["trades"])
    values = action_values(round_trip_cost=0.0004, spread=0.001, open_net=0.01, momentum=-0.02, calibration=continuation, engine="DAY_V2")
    assert values is not None
    assert values["SELL"] == 0.01
    assert values["HOLD"] < values["SELL"]


def test_calibration_rejects_invalid_and_not_yet_available_evidence():
    import math

    valid = {
        "action_head": "BUY",
        "engine": "DAY_V2",
        "symbol": "BTCUSDT",
        "horizon_sec": 3600,
        "complete": True,
        "decision_at": 1.0,
        "label_at": 3601.0,
        "available_at": 3602.0,
        "outcome_revision": 1,
        "outcome_revision_current": 1,
        "spread": 0.001,
        "forward_return": 0.002,
        "momentum": 0.01,
    }
    rows = [dict(valid) for _ in range(24)]
    for invalid in (
        {"available_at": float("nan")},
        {"label_at": float("inf")},
        {"decision_at": float("nan")},
        {"horizon_sec": "bad"},
        {"spread": -0.001},
        {"complete": None},
        {"outcome_revision": 1.5},
        {"available_at": 4000.0},
        {"available_at": 5000.0},
    ):
        rows.append(dict(valid, **invalid))
    assert fit_horizon_calibration(rows, engine="DAY_V2", before_epoch=3602.0)["n"] == 0
    model = fit_horizon_calibration(rows, engine="DAY_V2", before_epoch=4000.0)
    assert model["ready"] and model["n"] == 24
    assert math.isfinite(action_values(round_trip_cost=0.0, spread=0.001, momentum=float("nan"), calibration=model, engine="DAY_V2")["BUY"])
    assert action_values(round_trip_cost=0.0, spread=float("nan"), calibration=model, engine="DAY_V2") is None
    assert action_values(round_trip_cost=0.0, spread=0.001, calibration=model, engine="SCALP_V2") is None


def test_action_heads_do_not_mix_and_continuation_does_not_charge_spread_again():
    buy = _samples(0.0, 0.02)
    hold = [dict(row, action_head="HOLD", forward_return=-0.01) for row in buy]
    legacy = [dict(row, action_head=None, forward_return=5.0) for row in buy]
    entry_model = fit_horizon_calibration(buy + hold + legacy, engine="SCALP_V2")
    held_model = fit_horizon_calibration(buy + hold + legacy, engine="SCALP_V2", action_head="HOLD")
    assert entry_model["n"] == held_model["n"] == 24
    assert abs(entry_model["intercept"] - 0.02) < 1e-10
    assert abs(held_model["intercept"] + 0.01) < 1e-10
    for spread in (0.001, 0.009):
        values = action_values(round_trip_cost=0.0004, spread=spread, open_net=0.03, calibration=held_model, engine="SCALP_V2")
        assert abs(values["HOLD"] - 0.02) < 1e-10
        assert values["SELL"] == 0.03
    neutral = action_values(round_trip_cost=0.0004, spread=0.001, open_net=0.03, calibration=entry_model, engine="SCALP_V2")
    assert neutral["HOLD"] == neutral["SELL"]
