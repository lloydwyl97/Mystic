"""DAY multi-hour context and SCALP evaluation evidence stay independent."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from backend.services.continuation_surface import DAY_ADVANTAGE_HORIZONS, DAY_TACTICAL_MAX_HORIZON_SEC, horizons_for
from backend.services.day_intraday_context import (
    day_context_rank_tilt,
    day_multihour_hold_terminal,
    read_day_intraday_context,
)
from backend.services.day_position_health import current_execution_block
from backend.services.day_v2.config import DAY_V2_MAX_HOLD_MINUTES
from backend.services.verified_alpha_signals import _make_opportunity_id, evaluate_scalp_scan


def _market(tmp_path: Path) -> Path:
    db = tmp_path / "market.db"
    conn = sqlite3.connect(db)
    conn.execute("CREATE TABLE feature_ohlcv (symbol TEXT, interval TEXT, ts TEXT, open REAL, high REAL, low REAL, close REAL, volume REAL)")
    start = 1_767_000_000
    price = {"BTC-USDT": 49000.0, "ETH-USDT": 1570.0, "SOL-USDT": 60.0, "XRP-USDT": 0.80}
    for i in range(1500):
        ts = start + i * 60
        stamp = datetime.fromtimestamp(ts, timezone.utc).strftime("%Y-%m-%d %H:%M:%S.000000")
        for symbol, base in price.items():
            close = base * (1.0 + 0.00001 * i)
            conn.execute(
                "INSERT INTO feature_ohlcv VALUES (?,?,?,?,?,?,?,?)",
                (symbol, "1m", stamp, close, close, close, close, 10.0),
            )
    conn.commit()
    conn.close()
    return db


def test_day_horizons_include_twenty_four_hours():
    assert 86400 in DAY_ADVANTAGE_HORIZONS
    assert 86400 in horizons_for("DAY_V2")
    assert 86400 not in horizons_for("SCALP_V2")
    assert DAY_TACTICAL_MAX_HORIZON_SEC == 86400
    assert DAY_V2_MAX_HOLD_MINUTES == 1440


def test_day_context_reads_closed_multihour_returns(tmp_path):
    db = _market(tmp_path)
    as_of = 1_767_000_000 + 1499 * 60 + 60
    ctx = read_day_intraday_context(str(db), "ETHUSDT", as_of=as_of)
    assert ctx["bars"] >= 1440
    assert ctx["horizons"]["1h"] is not None
    assert ctx["horizons"]["4h"] is not None
    assert ctx["horizons"]["12h"] is not None
    assert ctx["horizons"]["24h"] is not None
    assert ctx["developing_trend"] is True
    assert abs(day_context_rank_tilt(ctx)) <= 0.003


def _insert_htf(conn, symbol, interval, start, count, step, base):
    for i in range(count):
        ts = start + i * step
        close = base * (1.0 + 0.001 * i)
        stamp = datetime.fromtimestamp(ts, timezone.utc).strftime("%Y-%m-%d %H:%M:%S.000000")
        conn.execute(
            "INSERT INTO feature_ohlcv VALUES (?,?,?,?,?,?,?,?)",
            (symbol, interval, stamp, close, close, close, close, 10.0),
        )


def test_day_htf_context_requires_contiguous_fresh_bars(tmp_path):
    db = tmp_path / "htf.db"
    conn = sqlite3.connect(db)
    conn.execute("CREATE TABLE feature_ohlcv (symbol TEXT, interval TEXT, ts TEXT, open REAL, high REAL, low REAL, close REAL, volume REAL)")
    as_of = 1_767_009_600  # aligned 4h close
    last_15 = as_of - 900
    last_1h = as_of - 3600
    last_4h = as_of - 14400
    _insert_htf(conn, "ETH-USDT", "15m", last_15 - 7 * 900, 8, 900, 1570.0)
    _insert_htf(conn, "ETH-USDT", "1h", last_1h - 29 * 3600, 30, 3600, 1570.0)
    _insert_htf(conn, "ETH-USDT", "4h", last_4h - 8 * 14400, 9, 14400, 1570.0)
    _insert_htf(conn, "BTC-USDT", "15m", last_15 - 7 * 900, 8, 900, 49000.0)
    _insert_htf(conn, "BTC-USDT", "1h", last_1h - 29 * 3600, 30, 3600, 49000.0)
    _insert_htf(conn, "BTC-USDT", "4h", last_4h - 8 * 14400, 9, 14400, 49000.0)
    conn.commit()
    fresh = read_day_intraday_context(str(db), "ETHUSDT", as_of=as_of)
    assert fresh["horizons"]["1h"] is not None
    assert fresh["horizons"]["4h"] is not None
    gap_stamp = datetime.fromtimestamp(last_1h - 3600, timezone.utc).strftime("%Y-%m-%d %H:%M:%S.000000")
    conn.execute("DELETE FROM feature_ohlcv WHERE symbol='ETH-USDT' AND interval='1h' AND ts=?", (gap_stamp,))
    conn.commit()
    gapped = read_day_intraday_context(str(db), "ETHUSDT", as_of=as_of)
    assert gapped["horizons"]["1h"] is None
    assert gapped["horizons"]["2h"] is None
    conn.close()


def test_preserved_terminal_equal_to_net_does_not_sell_a_winner():
    from backend.services.day_v2.live_exit_evaluator import evaluate_day_v2_exit

    entry = 1540.64
    mark = 1545.0386923076924
    cost = 0.0003991512018981956
    unrealized = (mark - entry) / entry - cost
    held = evaluate_day_v2_exit(
        engine_id="DAY_V2",
        entry_price=entry,
        current_price=mark,
        bar_low=mark,
        highest_price=1546.1,
        atr_at_entry=4.0,
        structural_anchor=1530.0,
        target_price=1555.0,
        entry_time=1_798_477_000.0,
        estimated_roundtrip_cost=cost,
        setup="STRUCTURED_PULLBACK_RECLAIM",
        atr_1h_at_entry=10.0,
        expected_terminal_net=unrealized,
        now=1_798_477_000.0 + 50 * 60,
    )
    assert held is None


def test_structural_invalidation_waits_when_learned_terminal_still_holds():
    from backend.services.day_v2.live_exit_evaluator import evaluate_day_v2_exit

    now = 1_800_000_000.0
    held = evaluate_day_v2_exit(
        engine_id="DAY_V2",
        entry_price=100.0,
        current_price=98.4,
        bar_low=98.4,
        highest_price=100.4,
        atr_at_entry=0.4,
        structural_anchor=98.5,
        target_price=103.0,
        entry_time=now - 50 * 60,
        estimated_roundtrip_cost=0.00066,
        setup="EARLY_TREND_CONTINUATION",
        atr_1h_at_entry=1.0,
        expected_terminal_net=0.002,
        now=now,
    )
    assert held is None
    sold = evaluate_day_v2_exit(
        engine_id="DAY_V2",
        entry_price=100.0,
        current_price=98.4,
        bar_low=98.4,
        highest_price=100.4,
        atr_at_entry=0.4,
        structural_anchor=98.5,
        target_price=103.0,
        entry_time=now - 50 * 60,
        estimated_roundtrip_cost=0.00066,
        setup="EARLY_TREND_CONTINUATION",
        atr_1h_at_entry=1.0,
        now=now,
    )
    assert sold is not None and sold["reason"] == "DAY_V2_STRUCTURAL_INVALIDATION"
    equal = evaluate_day_v2_exit(
        engine_id="DAY_V2",
        entry_price=100.0,
        current_price=98.4,
        bar_low=98.4,
        highest_price=100.4,
        atr_at_entry=0.4,
        structural_anchor=98.5,
        target_price=103.0,
        entry_time=now - 50 * 60,
        estimated_roundtrip_cost=0.00066,
        setup="STRUCTURED_PULLBACK_RECLAIM",
        atr_1h_at_entry=1.0,
        expected_terminal_net=(98.4 - 100.0) / 100.0 - 0.00066,
        now=now,
    )
    assert equal is not None and equal["reason"] == "DAY_V2_STRUCTURAL_INVALIDATION"


def test_profitable_multihour_hold_is_not_cut_by_weaker_terminal():
    context = {"developing_trend": True, "established_trend": True, "reversal": False, "trend_exhaustion": False}
    assert day_multihour_hold_terminal(context, unrealized_net=0.004, terminal=0.001) == 0.004
    failed = {"developing_trend": True, "established_trend": True, "reversal": False, "trend_exhaustion": False}
    assert day_multihour_hold_terminal(failed, unrealized_net=-0.003, terminal=-0.0031, mfe=0.0002, roundtrip_cost=0.00066) == -0.0031
    pullback = {"developing_trend": True, "established_trend": True, "reversal": False, "trend_exhaustion": False}
    assert day_multihour_hold_terminal(pullback, unrealized_net=-0.0004, terminal=-0.0006, mfe=0.0032, roundtrip_cost=0.00066) == -0.0004
    broken = {"developing_trend": False, "established_trend": False, "reversal": True, "trend_exhaustion": True}
    assert day_multihour_hold_terminal(broken, unrealized_net=-0.0004, terminal=-0.0006, mfe=0.0032, roundtrip_cost=0.00066) == -0.0006


def test_scalp_opportunity_ids_are_minute_scoped():
    first = _make_opportunity_id("SCALP_V2", "ETHUSDT", "BTC_LEAD_LAG_SCALP", 1_767_000_000)
    later = _make_opportunity_id("SCALP_V2", "ETHUSDT", "BTC_LEAD_LAG_SCALP", 1_767_000_060)
    day_a = _make_opportunity_id("DAY_V2", "ETHUSDT", "EARLY_TREND_CONTINUATION", 1_767_000_000)
    day_b = _make_opportunity_id("DAY_V2", "ETHUSDT", "EARLY_TREND_CONTINUATION", 1_767_000_060)
    assert first != later
    assert day_a == day_b


def test_stale_execution_block_is_not_reported_as_current():
    stale = {"updated_at_utc": "2026-12-03T21:20:05.391544+00:00", "reject_reason": "SPREAD_TOO_WIDE"}
    fresh = {"updated_at_utc": datetime.now(timezone.utc).isoformat(), "reject_reason": "SPREAD_TOO_WIDE"}
    assert current_execution_block(stale, now=datetime(2026, 12, 28, tzinfo=timezone.utc).timestamp()) is None
    assert current_execution_block(fresh)["reject_reason"] == "SPREAD_TOO_WIDE"


def test_scalp_scan_records_no_opportunity_without_inventing_a_trade(tmp_path):
    db = _market(tmp_path)
    as_of = 1_767_000_000 + 1499 * 60 + 65
    scan = evaluate_scalp_scan(str(db), now_ts=as_of)
    assert scan["signals"] == []
    assert scan["evidence"]["reason"] in {"NO_QUALIFYING_OPPORTUNITY", "BTC_MARKET_UNHEALTHY_OR_STALE"}
    assert scan["evidence"]["engine_id"] == "SCALP_V2"
    assert set(scan["evidence"]["symbols"]) == {"ETHUSDT", "SOLUSDT", "XRPUSDT"}
    eth = scan["evidence"]["symbols"]["ETHUSDT"]
    assert "kline_return_1m" in eth
    assert "tape_trades_60s" in eth
    assert "spread_pct" in eth
