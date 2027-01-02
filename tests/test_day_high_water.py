"""DAY high-water must capture brief live highs between slower mid samples."""

from __future__ import annotations

import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from backend.config.execution_cost_model import honest_all_in_rt_pct
from backend.services.canonical_mark_price import CanonicalMark
from backend.services.day_controlled_exits import apply_break_even_and_mfe_trail, refresh_trailing_stop
from backend.services.day_high_water import (
    first_full_minute_epoch,
    fold_high_water,
    fold_low_water,
    max_post_entry_1m_high,
    min_post_entry_1m_low,
    usable_kline_high,
)
from backend.services.portfolio_engine import OpenPosition, PortfolioEngine


def _be(entry: float, symbol: str) -> float:
    """Break-even level: entry plus the honest round trip for the symbol.

    A stop at the old fixed +0.05% sat below the 6-7.6 bps round trip on
    this universe, so filling it was a guaranteed small loss.
    """
    return entry * (1.0 + max(0.0005, honest_all_in_rt_pct(symbol)))


def _activation(entry: float, trail: float, symbol: str) -> float:
    """High-water at which the ratchet is already profitable after costs."""
    return entry * (1.0 + honest_all_in_rt_pct(symbol)) / (1.0 - trail)


def test_fold_high_water_is_monotonic():
    assert fold_high_water(80428.975, 80399.41) == pytest.approx(80428.975)
    assert fold_high_water(80428.975, 80399.41, 80435.11) == pytest.approx(80435.11)
    assert fold_high_water(80435.11, 80200.0, None, 0.0) == pytest.approx(80435.11)


def test_fold_low_water_is_monotonic():
    assert fold_low_water(100.0, 101.0) == pytest.approx(100.0)
    assert fold_low_water(100.0, 99.4, 99.1) == pytest.approx(99.1)
    assert fold_low_water(99.1, 102.0, None, 0.0) == pytest.approx(99.1)


def test_min_post_entry_1m_low_ignores_pre_entry_and_keeps_wick():
    entry = datetime_epoch("2026-08-27T21:00:12Z")
    candles = [
        {"open_time": datetime_epoch("2026-08-27T21:00:00Z") * 1000, "low": 90.0},
        {"open_time": datetime_epoch("2026-08-27T22:18:00Z") * 1000, "low": 97.4},
        {"open_time": datetime_epoch("2026-08-27T22:20:00Z") * 1000, "low": 97.8},
    ]
    assert min_post_entry_1m_low(entry, candles) == pytest.approx(97.4)


def test_first_full_minute_skips_entry_candle():
    entry = datetime_epoch("2026-08-27T21:00:12Z")
    assert first_full_minute_epoch(entry) == datetime_epoch("2026-08-27T21:01:00Z")


def datetime_epoch(iso: str) -> float:
    from datetime import datetime, timezone

    return datetime.fromisoformat(iso.replace("Z", "+00:00")).timestamp()


def test_max_post_entry_1m_high_ignores_pre_entry_and_keeps_wick():
    entry = datetime_epoch("2026-08-27T21:00:12Z")
    candles = [
        {"open_time": datetime_epoch("2026-08-27T21:00:00Z") * 1000, "high": 81000.0},
        {"open_time": datetime_epoch("2026-08-27T22:18:00Z") * 1000, "high": 80435.11},
        {"open_time": datetime_epoch("2026-08-27T22:20:00Z") * 1000, "high": 80432.3},
    ]
    assert max_post_entry_1m_high(entry, candles) == pytest.approx(80435.11)


def test_entry_minute_pre_entry_wick_not_captured():
    """Synthetic: entry=100, same-minute pre-entry high=105, post-entry high=101 → 101."""
    entry = datetime_epoch("2026-08-27T21:00:12Z")
    candles = [
        {"open_time": datetime_epoch("2026-08-27T21:00:00Z") * 1000, "high": 105.0},
        {"open_time": datetime_epoch("2026-08-27T21:01:00Z") * 1000, "high": 101.0},
    ]
    reconstructed = fold_high_water(100.0, max_post_entry_1m_high(entry, candles))
    assert reconstructed == pytest.approx(101.0)
    assert reconstructed != pytest.approx(105.0)


def test_entry_minute_live_kline_high_rejected_without_trade_stamp():
    entry = datetime_epoch("2026-08-27T21:00:12Z")
    entry_minute_open = datetime_epoch("2026-08-27T21:00:00Z")
    first_full = datetime_epoch("2026-08-27T21:01:00Z")
    assert usable_kline_high(entry, entry_minute_open, 105.0) is None
    assert usable_kline_high(entry, None, 105.0) is None
    assert usable_kline_high(entry, first_full, 101.0) == pytest.approx(101.0)
    stored = fold_high_water(100.0, 100.4, usable_kline_high(entry, entry_minute_open, 105.0))
    assert stored == pytest.approx(100.4)


def test_persist_only_entry_minute_flush_does_not_leak():
    """feature_ohlcv ts is persist-now; an entry-minute bar flushed at 21:01:05 must not leak."""
    entry = datetime_epoch("2026-08-27T21:00:12Z")
    candles = [
        {"ts": "2026-08-27T21:01:05+00:00", "high": 105.0},
        {"ts": "2026-08-27T21:02:10+00:00", "high": 101.0},
    ]
    assert max_post_entry_1m_high(entry, candles) == pytest.approx(101.0)


def test_trail_stays_unarmed_when_valid_high_below_activation():
    # Trail 0.005, highest_price below entry * 1.005 → stays unarmed.
    # Use explicit trail_pct=0.005 to isolate test from production profile changes.
    pos = SimpleNamespace(
        symbol="XRP/USDT",
        entry_price=1.4542,
        highest_price=1.4542,
        trailing_stop_price=1.439658,
        stop_price=1.3959,
        trail_pct=0.005,
        day_route_regime_at_entry="",
    )
    pos.highest_price = fold_high_water(pos.highest_price, 1.455, 1.4579)
    refresh_trailing_stop(pos, 1.455, {"trail": 0.005, "sl": 0.010})
    assert pos.highest_price == pytest.approx(1.4579)
    assert pos.highest_price < 1.4542 * 1.005
    # Break-even trigger (0.15%) lifts stop to entry+0.05% = 1.4549271
    # when MFE (0.254%) clears the trigger. Trail itself stays unarmed (below 0.5% activation).
    assert pos.trailing_stop_price == pytest.approx(_be(1.4542, "XRP/USDT"), rel=1e-6)
    assert pos.trail_pct == pytest.approx(0.005)


def test_btc_wick_between_mid_samples_captures_high_and_arms():
    """Mark mid stays below activation; the 1m high is still folded in. No sell.

    This wick sits below the corrected activation, so the trail does not arm
    and only the break-even lift applies. Arming at the old
    ``entry * (1 + trail)`` would have put the ratchet at
    ``entry * (1 - trail**2)`` — below entry — so the first trail exit after
    activation was a structural loss.
    """
    entry = 80114.0
    pos = SimpleNamespace(
        symbol="BTC/USDT",
        entry_price=entry,
        highest_price=80428.975,
        trailing_stop_price=80154.057,
        stop_price=80154.057,
        trail_pct=0.004,
        day_route_regime_at_entry="bull",
    )
    mark = 80399.41
    kline_high = 80435.11
    pos.highest_price = fold_high_water(pos.highest_price, mark, kline_high)
    assert pos.highest_price == pytest.approx(80435.11)
    activation = _activation(entry, 0.004, "BTC/USDT")
    assert pos.highest_price < activation
    profile = {"trail": 0.0040, "sl": 0.008, "max_hold_min": 360}
    refresh_trailing_stop(pos, mark, profile)
    raw = 80435.11 * 0.996
    be = _be(entry, "BTC/USDT")
    assert raw < be
    assert pos.trailing_stop_price == pytest.approx(be)
    assert pos.trail_pct == pytest.approx(0.004)
    # mid is still above BE — activation does not sell
    assert mark > pos.trailing_stop_price


def test_btc_wick_above_corrected_activation_arms_at_constant_distance():
    """Above the corrected activation the trail arms at the coin distance.

    The resulting ratchet is at or above entry plus the honest round trip, so
    an exit there is flat-to-positive rather than a guaranteed small loss.
    """
    entry = 80114.0
    trail = 0.004
    activation = _activation(entry, trail, "BTC/USDT")
    kline_high = activation * 1.002
    pos = SimpleNamespace(
        symbol="BTC/USDT",
        entry_price=entry,
        highest_price=entry,
        trailing_stop_price=0.0,
        stop_price=entry * 0.99,
        trail_pct=trail,
        day_route_regime_at_entry="bull",
    )
    mark = kline_high * 0.9995
    pos.highest_price = fold_high_water(pos.highest_price, mark, kline_high)
    assert pos.highest_price >= activation
    refresh_trailing_stop(pos, mark, {"trail": trail, "sl": 0.008, "max_hold_min": 360})
    assert pos.trail_pct == pytest.approx(trail)
    dist = (pos.highest_price - pos.trailing_stop_price) / pos.highest_price
    assert dist == pytest.approx(trail, abs=1e-6)
    net = (pos.trailing_stop_price - entry) / entry - honest_all_in_rt_pct("BTC/USDT")
    assert net >= -1e-12, f"armed trail ratchet nets {net * 1e4:.2f} bps"


def test_constant_profiles_unchanged_after_high_fold():
    cases = [
        ("BTC/USDT", 0.0040, 80114.0, 80435.11),
        ("ETH/USDT", 0.0045, 2500.0, 2520.0),
        ("SOL/USDT", 0.0055, 100.0, 101.0),
        ("XRP/USDT", 0.0050, 1.4542, 1.4579),
    ]
    for symbol, trail, entry, high in cases:
        pos = SimpleNamespace(
            symbol=symbol,
            entry_price=entry,
            highest_price=entry,
            trailing_stop_price=0.0,
            stop_price=entry * 0.99,
            trail_pct=trail,
            day_route_regime_at_entry="",
        )
        pos.highest_price = fold_high_water(pos.highest_price, entry + 1.0, high)
        refresh_trailing_stop(pos, entry + 1.0, {"trail": trail, "sl": 0.01})
        apply_break_even_and_mfe_trail(pos, high)
        assert pos.trail_pct == pytest.approx(trail)
        if pos.highest_price >= entry * (1.0 + trail) and pos.trailing_stop_price:
            dist = (pos.highest_price - pos.trailing_stop_price) / pos.highest_price
            be = _be(entry, symbol)
            if pos.trailing_stop_price > be + 1e-9:
                assert dist == pytest.approx(trail, abs=1e-6)


@pytest.mark.asyncio
async def test_monitor_folds_kline_high_and_does_not_sell_on_activation(tmp_path, monkeypatch):
    monkeypatch.setenv("DAY_PATH_AWARE_EXIT", "true")
    engine = PortfolioEngine.__new__(PortfolioEngine)
    engine.db_path = str(tmp_path / "hw.db")
    engine.open_positions = {}
    engine._price_cache = type("C", (), {"set": lambda *_a, **_k: None, "get_with_age": lambda *_a, **_k: (None, None)})()
    engine._live_service = None
    engine._live_execution_enabled = False
    engine._exit_mark_price_source_stale = False
    engine._learning_heartbeat_last = {}
    engine._emit_day_health_telemetry = AsyncMock()
    engine._persist_position_to_sqlite = AsyncMock()
    engine.run_trading_circuit_breaker_check = AsyncMock()
    engine.execute_sell_fifo = AsyncMock(return_value=None)

    pos = OpenPosition(
        symbol="BTC/USDT",
        quantity=0.00081,
        entry_price=80114.0,
        entry_time=datetime_epoch("2026-08-27T21:00:12Z"),
        trade_id="mystic_BTC/USDT_hw_test",
        stop_price=80154.057,
        take_profit_1_price=81075.0,
        take_profit_2_price=0.0,
        trailing_stop_price=80154.057,
        highest_price=80428.975,
        lowest_price=79999.42,
        trail_pct=0.004,
        max_hold_min=426,
        entry_thesis="HTF_TREND_PULLBACK",
        day_route_regime_at_entry="bull",
    )
    engine.open_positions = {"BTC/USDT": pos}

    mark = CanonicalMark(
        symbol="BTC/USDT",
        symbol_format="BTCUSDT",
        mark=80399.41,
        bid=80399.40,
        ask=80399.42,
        mid=80399.41,
        last=80399.41,
        source="binance_book_ticker_mid",
        timestamp=time.time(),
        age_seconds=0.0,
        fresh=True,
        kline_1m_close=80403.83,
        kline_1m_high=80435.11,
        kline_1m_open_time=datetime_epoch("2026-08-27T22:18:00Z") * 1000,
    )

    with (
        patch("backend.services.canonical_mark_price.fetch_canonical_mark", new=AsyncMock(return_value=mark)),
        patch("backend.services.day_high_water.load_feature_1m_candles", return_value=[]),
        patch("backend.services.ai_learning_ingestion.record_position_heartbeat"),
        patch("backend.services.portfolio_engine.get_coin_profile", return_value={"tp": 0.014, "sl": 0.010, "trail": 0.004, "max_hold_min": 100000}),
    ):
        exits = await engine.monitor_all_positions({"BTC/USDT": 80399.41}, int(time.time()))

    assert pos.highest_price == pytest.approx(80435.11)
    assert pos.highest_price >= 80114.0 * 1.004
    assert pos.trailing_stop_price == pytest.approx(_be(80114.0, "BTC/USDT"))
    assert pos.trail_pct == pytest.approx(0.004)
    assert engine.execute_sell_fifo.await_count == 0
    assert exits == []


@pytest.mark.asyncio
async def test_monitor_rejects_entry_minute_kline_high(tmp_path, monkeypatch):
    monkeypatch.setenv("DAY_PATH_AWARE_EXIT", "true")
    engine = PortfolioEngine.__new__(PortfolioEngine)
    engine.db_path = str(tmp_path / "hw2.db")
    engine._price_cache = type("C", (), {"set": lambda *_a, **_k: None, "get_with_age": lambda *_a, **_k: (None, None)})()
    engine._live_service = None
    engine._live_execution_enabled = False
    engine._exit_mark_price_source_stale = False
    engine._learning_heartbeat_last = {}
    engine._emit_day_health_telemetry = AsyncMock()
    engine._persist_position_to_sqlite = AsyncMock()
    engine.run_trading_circuit_breaker_check = AsyncMock()
    engine.execute_sell_fifo = AsyncMock(return_value=None)

    pos = OpenPosition(
        symbol="BTC/USDT",
        quantity=0.00081,
        entry_price=100.0,
        entry_time=datetime_epoch("2026-08-27T21:00:12Z"),
        trade_id="mystic_BTC/USDT_entry_min",
        stop_price=99.0,
        take_profit_1_price=102.0,
        take_profit_2_price=0.0,
        trailing_stop_price=99.0,
        highest_price=100.0,
        lowest_price=99.8,
        trail_pct=0.004,
        max_hold_min=426,
        entry_thesis="HTF_TREND_PULLBACK",
        day_route_regime_at_entry="",
    )
    engine.open_positions = {"BTC/USDT": pos}
    mark = CanonicalMark(
        symbol="BTC/USDT",
        symbol_format="BTCUSDT",
        mark=100.4,
        bid=100.3,
        ask=100.5,
        mid=100.4,
        last=100.4,
        source="binance_book_ticker_mid",
        timestamp=time.time(),
        age_seconds=0.0,
        fresh=True,
        kline_1m_close=100.4,
        kline_1m_high=105.0,
        kline_1m_open_time=datetime_epoch("2026-08-27T21:00:00Z") * 1000,
    )
    with (
        patch("backend.services.canonical_mark_price.fetch_canonical_mark", new=AsyncMock(return_value=mark)),
        patch("backend.services.day_high_water.load_feature_1m_candles", return_value=[]),
        patch("backend.services.ai_learning_ingestion.record_position_heartbeat"),
        patch("backend.services.portfolio_engine.get_coin_profile", return_value={"tp": 0.014, "sl": 0.010, "trail": 0.004, "max_hold_min": 100000}),
    ):
        await engine.monitor_all_positions({"BTC/USDT": 100.4}, int(time.time()))
    assert pos.highest_price == pytest.approx(100.4)
    assert pos.highest_price < 105.0
    assert engine.execute_sell_fifo.await_count == 0


def test_restart_backfill_reconstructs_missed_wick():
    entry = datetime_epoch("2026-08-27T21:00:12Z")
    stored = 80428.975
    candles = [{"ts": "2026-08-27T22:18:00+00:00", "high": 80435.11}]
    recovered = fold_high_water(stored, max_post_entry_1m_high(entry, candles))
    assert recovered == pytest.approx(80435.11)
    assert recovered >= stored


def test_exit_candle_post_exit_wick_excluded_and_approx_candle_never_fabricates_exact_mfe_min(tmp_path):
    """Verify exit candle cannot contribute post-exit high and coarse 1m OHLCV never fabricates `trade_mfe_peak_min`."""
    from backend.services.adaptive_learning import estimate, learn_from_close
    from backend.services.buy_entry_settlement import merge_terminal_learn
    from backend.services.day_high_water import max_post_entry_1m_high_with_ts
    from backend.services.strategy_version import DAY_STRATEGY_VERSION

    entry = datetime_epoch("2026-08-27T21:00:12Z")
    exit_ts = datetime_epoch("2026-08-27T21:04:25Z")
    candles = [
        {"open_time": datetime_epoch("2026-08-27T21:00:00Z") * 1000, "high": 115.0},  # entry candle pre-entry wick -> EXCLUDE
        {"open_time": datetime_epoch("2026-08-27T21:02:00Z") * 1000, "high": 103.5},  # strictly interior [21:02, 21:03) -> KEEP
        {"open_time": datetime_epoch("2026-08-27T21:04:00Z") * 1000, "high": 120.0},  # exit candle [21:04, 21:05) > 21:04:25 -> EXCLUDE
        {"ts": "2026-08-27 21:04:00", "high": 122.0},  # feature_ohlcv exit candle -> EXCLUDE
        {"ts": "2026-08-27T21:05:03+00:00", "high": 125.0},  # persist-now flush of [21:04, 21:05) -> EXCLUDE
    ]
    best_hi, best_ts = max_post_entry_1m_high_with_ts(entry, candles, exit_epoch=exit_ts)
    assert best_hi == pytest.approx(103.5)
    assert best_ts == pytest.approx(datetime_epoch("2026-08-27T21:02:00Z"))

    # Coarse 1m candle peak must produce `time_to_mfe_min = None` in `merge_terminal_learn`
    merged_coarse = merge_terminal_learn(
        [
            {
                "learn": {
                    "engine": "DAY_V2",
                    "symbol": "ETH/USDT",
                    "setup": "DAY_BTC_LEAD_ALT_LAG",
                    "regime": "",
                    "strategy_version": "day_v2_verified",
                    "net_pct": 0.012,
                    "version_current": True,
                    "is_dust": False,
                    "entered_at": entry,
                    "exit_reason": "DAY_V2_VERIFIED_HORIZON_EXIT",
                    "close_key": "t_coarse",
                },
                "facts": {
                    "entry_price": 100.0,
                    "quantity": 1.0,
                    "highest_price": 103.5,
                    "highest_price_at": best_ts,
                    "highest_price_at_source": "APPROXIMATE_1M_CANDLE",
                    "lowest_price": 99.5,
                    "entry_timestamp": entry,
                    "exit_timestamp": exit_ts,
                },
            }
        ]
    )
    assert merged_coarse["time_to_mfe_min"] is None

    # Exact trade-tape peak DOES populate exact `time_to_mfe_min`!
    exact_peak_ts = entry + 137.4
    merged_exact = merge_terminal_learn(
        [
            {
                "learn": {
                    "engine": "DAY_V2",
                    "symbol": "ETH/USDT",
                    "setup": "DAY_BTC_LEAD_ALT_LAG",
                    "regime": "",
                    "strategy_version": "day_v2_verified",
                    "net_pct": 0.012,
                    "version_current": True,
                    "is_dust": False,
                    "entered_at": entry,
                    "exit_reason": "DAY_V2_VERIFIED_HORIZON_EXIT",
                    "close_key": "t_exact",
                },
                "facts": {
                    "entry_price": 100.0,
                    "quantity": 1.0,
                    "highest_price": 103.5,
                    "highest_price_at": exact_peak_ts,
                    "highest_price_at_source": "EXACT_TRADE_TAPE",
                    "lowest_price": 99.5,
                    "entry_timestamp": entry,
                    "exit_timestamp": exit_ts,
                },
            }
        ]
    )
    assert merged_exact["time_to_mfe_min"] == pytest.approx(137.4 / 60.0)

    # Verify adaptive_learning preserves `trade_time_to_mfe_min` == `trade_hold_min` while keeping `trade_mfe_peak_min` strictly separate!
    db_file = str(tmp_path / "mfe_sep.db")
    far_future = datetime_epoch("2026-12-01T12:00:00Z")
    assert learn_from_close(
        db_file,
        engine="DAY_V2",
        symbol="ETH/USDT",
        setup="DAY_BTC_LEAD_ALT_LAG",
        regime="trend",
        strategy_version=DAY_STRATEGY_VERSION,
        net_pct=0.01,
        mfe_pct=0.035,
        mae_pct=0.005,
        hold_min=60.0,
        time_to_mfe_min=None,  # coarse 1m candle -> does NOT contaminate trade_mfe_peak_min!
        continuation=0.8,
        version_current=True,
        is_dust=False,
        entered_at=far_future - 3600.0,
        now=far_future,
        exit_reason="DAY_V2_VERIFIED_HORIZON_EXIT",
        close_key="c_coarse_1",
    )
    est_legacy = estimate(db_file, "DAY_V2", "ETH/USDT", "DAY_BTC_LEAD_ALT_LAG", "trend", "trade_time_to_mfe_min", now=far_future)
    est_hold = estimate(db_file, "DAY_V2", "ETH/USDT", "DAY_BTC_LEAD_ALT_LAG", "trend", "trade_hold_min", now=far_future)
    est_peak = estimate(db_file, "DAY_V2", "ETH/USDT", "DAY_BTC_LEAD_ALT_LAG", "trend", "trade_mfe_peak_min", now=far_future)
    assert est_legacy["n"] > 0.0
    assert est_hold["n"] > 0.0
    assert est_peak["n"] == pytest.approx(0.0)  # zero observations folded when provenance was coarse 1m candle!
