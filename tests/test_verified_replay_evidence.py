import pytest

from backend.research.verified_replay import Candidate, CoverageGap
from backend.research.verified_replay_evidence import Calibration, DepthVenue


def _candidate():
    return Candidate("example", "DAY_V2", "ETH", "BTC_LEAD_LAG_CATCHUP", 120, 0.1, None, 100)


class FixtureVenue(DepthVenue):
    def __init__(self, ask=100.001, qty=0.25, *, missing=False):
        super().__init__("unused", {"BUY": Calibration(0.001, 1, 8)}, {"DAY_V2": 1})
        self.ask = ask
        self.qty = qty
        self.missing = missing

    def _chunk(self, symbol, start):
        if start != 120:
            return [], []
        clock = [121] if self.missing else [121, 122]
        rows = [{"ts": 121, "asks": [(100, 8)], "bids": [(99.99, 8)]}]
        if not self.missing:
            rows.append({"ts": 122, "asks": [(self.ask, self.qty)], "bids": [(99.99, 8)]})
        return clock, rows


def test_observed_depth_partial_does_not_double_count():
    venue = FixtureVenue()
    consumed = {}
    first = venue.entry(_candidate(), 100, consumed)
    assert first and first.quantity == 0.25
    assert first.filled_at == 122
    assert venue.entry(_candidate(), 100, consumed) is None


def test_missing_arrival_depth_not_a_no_fill():
    with pytest.raises(CoverageGap):
        FixtureVenue(missing=True).entry(_candidate(), 100, {})


def test_protected_limit_does_not_assume_market_fallback():
    assert FixtureVenue(ask=120).entry(_candidate(), 100, {}) is None
