"""Causality of the multi-horizon research candidate."""

from backend.services.autonomous_research.multi_horizon_state import momentum_forecast, persistence_forecast
from backend.services.verified_alpha_signals import next_verified_bar


def test_momentum_ignores_closes_after_the_decision() -> None:
    closes = [(float(i * 60), 100.0 + i) for i in range(10)]
    as_of = 9 * 60
    before = momentum_forecast(closes, as_of, 1800)
    after = momentum_forecast([*closes, (10 * 60, 1000.0)], as_of, 1800)
    assert before is not None
    assert before == after
    assert persistence_forecast([*closes, (10 * 60, 1.0)], as_of, 300) == persistence_forecast(closes, as_of, 300)


def test_skipped_minutes_are_caught_up_without_replaying_an_outage() -> None:
    assert next_verified_bar(0, 1_000) == 1_000
    assert next_verified_bar(1_000, 1_000) == 1_000
    assert next_verified_bar(1_000, 1_180) == 1_060
    assert next_verified_bar(1_000, 5_000) == 5_000 - 180
