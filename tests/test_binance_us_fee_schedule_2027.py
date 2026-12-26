"""Fee schedule switches on 2027-01-15 12:00 UTC even if the April 2026 env pin remains."""

from __future__ import annotations

from datetime import datetime, timezone

from backend.config.binance_us_fee_schedule import (
    BTC_2027_TAKER_FEE_PCT,
    MAJOR_2027_TAKER_FEE_PCT,
    UNIVERSAL_TAKER_FEE_PCT,
    schedule_2027_active,
    scheduled_taker_fee,
)
from backend.config.execution_cost_model import honest_all_in_rt_pct
from backend.config.trading_economics import taker_fee_for

BEFORE = datetime(2027, 1, 15, 11, 59, tzinfo=timezone.utc).timestamp()
AFTER = datetime(2027, 1, 15, 12, 0, tzinfo=timezone.utc).timestamp()


def test_schedule_cutover_is_noon_utc_on_15_january_2027() -> None:
    assert not schedule_2027_active(BEFORE)
    assert schedule_2027_active(AFTER)


def test_taker_fee_stays_universal_until_cutover_then_splits_by_pair() -> None:
    assert scheduled_taker_fee("BTCUSDT", BEFORE, fallback=UNIVERSAL_TAKER_FEE_PCT) == UNIVERSAL_TAKER_FEE_PCT
    assert scheduled_taker_fee("ETHUSDT", BEFORE, fallback=UNIVERSAL_TAKER_FEE_PCT) == UNIVERSAL_TAKER_FEE_PCT
    assert scheduled_taker_fee("BTCUSDT", AFTER) == BTC_2027_TAKER_FEE_PCT
    assert scheduled_taker_fee("ETHUSDT", AFTER) == MAJOR_2027_TAKER_FEE_PCT
    assert scheduled_taker_fee("SOLUSDT", AFTER) == MAJOR_2027_TAKER_FEE_PCT
    assert scheduled_taker_fee("XRPUSDT", AFTER) == MAJOR_2027_TAKER_FEE_PCT
    assert taker_fee_for("BTCUSDT", AFTER) == BTC_2027_TAKER_FEE_PCT
    assert taker_fee_for("ETHUSDT", AFTER) == MAJOR_2027_TAKER_FEE_PCT


def test_honest_round_trip_uses_pair_fee_after_cutover() -> None:
    before = honest_all_in_rt_pct("ETHUSDT", BEFORE)
    after = honest_all_in_rt_pct("ETHUSDT", AFTER)
    assert after > before
    assert abs((after - before) - 2.0 * (MAJOR_2027_TAKER_FEE_PCT - UNIVERSAL_TAKER_FEE_PCT)) < 1e-12
