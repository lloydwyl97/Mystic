import json

import pytest

from backend.research.verified_replay import Candidate, CoverageGap, Execution, ReplaySpec, compare
from backend.services.verified_alpha_signals import VERIFIED_MAX_CONCURRENT_PER_ENGINE, VERIFIED_SIGNAL_COOLDOWN_SEC


def candidate(
    key,
    *,
    engine="DAY_V2",
    symbol=None,
    setup="lag",
    time=0,
    structural=1,
    adaptive=None,
    requested=100,
):
    return Candidate(key, engine, symbol or key, setup, time, structural, adaptive, requested)


class Venue:
    def __init__(self, *, entries=None, exits=None):
        self.entries = entries or {}
        self.exits = exits or {}
        self.states = []
        self.calls = []

    def entry(self, candidate, max_notional, depleted):
        if not any(depleted is state for state in self.states):
            assert depleted == {}
            self.states.append(depleted)
            self.calls.append([])
        assert depleted is self.states[-1]
        depleted[candidate.key] = max_notional
        self.calls[-1].append((candidate.key, max_notional))
        fill = self.entries.get(candidate.key, Execution(candidate.time, 1, max_notional, 0))
        if fill is CoverageGap:
            raise CoverageGap("missing ask depth")
        return fill

    def exit(self, candidate, entry, depleted):
        assert depleted is self.states[-1]
        assert candidate.key in depleted
        fill = self.exits.get(candidate.key, Execution(entry.filled_at + 10, 1, entry.quantity, 0))
        if fill is CoverageGap:
            raise CoverageGap("missing bid depth")
        return fill


def test_pending_fill_reserves_shared_cash_and_unused_quote_is_released_at_fill():
    # Equity includes $100 outside free cash; both sleeves can afford a $100 buy.
    # SCALP must still wait for DAY's pending reservation to release its excess.
    venue = Venue(
        entries={"day": Execution(10, 1, 50, 0.02)},
        exits={"day": Execution(30, 2, 50, 0.02)},
    )
    results = compare(
        [
            candidate("late", engine="SCALP_V2", time=10),
            candidate("early", engine="SCALP_V2", time=5),
            candidate("same_time", engine="SCALP_V2"),
            candidate("day"),
        ],
        ReplaySpec(100, 200, 0.5, 0.5),
        venue,
    )
    assert venue.calls == [[("day", 100), ("late", 49)]] * 3
    assert len(venue.states) == 3
    structural = results["structural"]
    assert structural["candidate_coverage"]["cash_limited"] == 2
    assert structural["ending_free_cash"] == pytest.approx(147)
    assert structural["by_engine"]["DAY_V2"]["realized_pnl"] == pytest.approx(47)
    assert structural["by_engine"]["SCALP_V2"]["trade_count"] == 1
    json.dumps(results, allow_nan=False)


def test_overlapping_positions_enforce_engine_slots_but_allow_other_engine_same_coin():
    venue = Venue()
    candidates = [candidate(f"day{index}", symbol=f"COIN{index}USDT", requested=20, time=index) for index in range(VERIFIED_MAX_CONCURRENT_PER_ENGINE + 1)]
    candidates.extend(
        [
            candidate("same_coin", engine="SCALP_V2", symbol="coin0/usdt", requested=20, time=1),
            candidate("after_release", symbol="NEWUSDT", requested=20, time=10),
        ]
    )
    result = compare(reversed(candidates), ReplaySpec(200, 200, 0.5, 0.5), venue)["structural"]
    assert result["candidate_coverage"]["engine_capacity"] == 1
    assert result["by_engine"]["DAY_V2"]["trade_count"] == VERIFIED_MAX_CONCURRENT_PER_ENGINE + 1
    assert result["by_engine"]["SCALP_V2"]["trade_count"] == 1
    assert result["open_positions"] == 0


def test_exit_proceeds_are_not_spendable_until_exit_fills():
    venue = Venue(exits={"day": Execution(30, 2, 100, 0)})
    result = compare(
        [
            candidate("day"),
            candidate("too_early", engine="SCALP", time=29),
            candidate("funded", engine="SCALP", time=30, requested=200),
        ],
        ReplaySpec(100, 200, 0.5, 0.5),
        venue,
    )["structural"]
    assert venue.calls == [[("day", 100), ("funded", 150)]] * 3
    assert result["candidate_coverage"]["cash_limited"] == 1
    assert result["realized_pnl"] == 100


def test_missing_sizing_and_depth_are_separate_from_known_no_fill_and_unrealized_pnl():
    venue = Venue(
        entries={"no_ask": CoverageGap, "no_fill": None},
        exits={"no_bid": CoverageGap},
    )
    result = compare(
        [
            candidate("no_size", requested=None),
            candidate("no_ask", time=1),
            candidate("no_fill", time=2),
            candidate("no_bid", symbol="ETHUSDT", time=3),
            candidate("same_symbol", symbol="ETH-USDT", time=4),
            candidate("no_sleeve", time=5),
        ],
        ReplaySpec(200, 200, 0.5, 0.5),
        venue,
    )["structural"]
    assert result["candidate_coverage"]["missing_sizing"] == 1
    assert result["candidate_coverage"]["symbol_open"] == 1
    assert result["candidate_coverage"]["sleeve_limited"] == 1
    assert result["order_coverage"] == {
        "entry_attempted": 3,
        "entry_gap": 1,
        "entry_unfilled": 1,
        "entry_filled": 1,
        "exit_attempted": 1,
        "exit_gap": 1,
    }
    assert result["open_positions"] == 1
    assert result["ending_free_cash"] == 100
    assert result["realized_pnl"] == result["trade_count"] == 0
    assert not result["coverage_complete"]


@pytest.mark.parametrize("exit_fill", [None, Execution(10, 10, 20, 0)])
def test_no_complete_exit_never_credits_proceeds(exit_fill):
    result = compare(
        [candidate("entry")],
        ReplaySpec(200, 200, 0.5, 0.5),
        Venue(exits={"entry": exit_fill}),
    )["structural"]
    assert result["ending_free_cash"] == 100
    assert result["trade_count"] == result["realized_pnl"] == 0
    assert result["open_positions"] == 1
    assert not result["coverage_complete"]


def test_cooldown_is_per_engine_and_measured_from_exit_fill():
    boundary = 10 + VERIFIED_SIGNAL_COOLDOWN_SEC
    venue = Venue()
    result = compare(
        [
            candidate("first", symbol="ETHUSDT", requested=25),
            candidate("other_engine", engine="SCALP_V2", symbol="ETH/USDT", time=11, requested=25),
            candidate("blocked", symbol="eth-usdt", time=boundary - 1),
            candidate("allowed", symbol="ETH/USDT", time=boundary, requested=25),
        ],
        ReplaySpec(200, 200, 0.5, 0.5),
        venue,
    )["structural"]
    assert [key for key, _ in venue.calls[0]] == ["first", "other_engine", "allowed"]
    assert result["candidate_coverage"]["cooldown"] == 1


def test_adaptive_ranking_is_engine_specific_and_scalp_dedup_is_structural():
    venue = Venue(
        exits={
            "dayB": Execution(10, 1.10, 100, 0),
            "scalpB": Execution(10, 1.20, 100, 0),
        }
    )
    result = compare(
        [
            candidate("dayB", structural=1, adaptive=2),
            candidate("dayA", structural=2, adaptive=-8),
            candidate("scalpA_duplicate", engine="SCALP", symbol="eth-usdt", setup="lag", structural=1, adaptive=99),
            candidate("scalpB", engine="SCALP", setup="lag", structural=1, adaptive=0),
            candidate("scalpA", engine="SCALP", symbol="ETHUSDT", setup="cap", structural=2, adaptive=-1),
        ],
        ReplaySpec(200, 200, 0.5, 0.5),
        venue,
    )
    assert venue.calls == [[("dayA", 100), ("scalpA", 100)], [("dayB", 100), ("scalpA", 100)], [("dayA", 100), ("scalpB", 100)]]
    assert result["structural"]["realized_pnl"] == 0
    assert result["adaptive_day"]["by_strategy"]["DAY_V2"]["lag"]["realized_pnl"] == pytest.approx(10)
    adaptive_scalp = result["adaptive_scalp"]["by_strategy"]["SCALP_V2"]
    assert adaptive_scalp["lag"]["realized_pnl"] == pytest.approx(20)
    assert adaptive_scalp["lag"]["candidate_coverage"]["duplicate_symbol"] == 1
    assert adaptive_scalp["cap"]["trade_count"] == 0


def test_one_missing_score_falls_back_to_structural_without_filtering():
    venue = Venue(entries={"first": None})
    result = compare(
        [
            candidate("later", structural=0, adaptive=4),
            candidate("second", structural=1, adaptive=None),
            candidate("first", structural=2, adaptive=-1),
        ],
        ReplaySpec(200, 200, 0.5, 0.5),
        venue,
    )["adaptive_day"]
    assert result["adaptive_groups"] == {"structural_fallback": 1}
    assert result["candidate_coverage"]["adaptive_score_available"] == 2
    assert venue.calls == [[("first", 100), ("second", 100)]] * 3
    assert result["trade_count"] == 1
    assert result["coverage_complete"]
