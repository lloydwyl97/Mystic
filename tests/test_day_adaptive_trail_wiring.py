"""Break-even trail on the live DAY exit path.

apply_break_even_and_mfe_trail() lifts the stop to the honest round trip.
It does not take a learned trail width.
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from backend.config.execution_cost_model import honest_all_in_rt_pct
from backend.services.day_controlled_exits import apply_break_even_and_mfe_trail

# Break-even is entry plus the honest round trip for the symbol, so hitting it
# is flat-to-positive. The old fixed +0.05% sat below BTC's 6.04 bps round trip
# and guaranteed a small loss every time it filled.
BE_LEVEL = 100.0 * (1.0 + max(0.0005, honest_all_in_rt_pct("BTC/USDT")))


def _position(**overrides) -> SimpleNamespace:
    base = {
        "symbol": "BTC/USDT",
        "entry_price": 100.0,
        "highest_price": 101.5,  # 1.5% MFE -> clears both tiers
        "stop_price": 99.0,
        "trailing_stop_price": 0.0,
        "entry_thesis": "HTF_TREND_PULLBACK",
        "day_route_regime_at_entry": "bull",
    }
    base.update(overrides)
    return SimpleNamespace(**base)


def test_break_even_trail_lifts_to_the_honest_round_trip():
    pos = _position()
    changed = apply_break_even_and_mfe_trail(pos, current_price=101.4)
    assert changed is True
    assert pos.trailing_stop_price == pytest.approx(BE_LEVEL, rel=1e-9)
    assert abs(pos.trailing_stop_price - pos.highest_price * (1.0 - 0.0020)) > 1e-6
