"""Tests for verified causal alpha strategies (DAY_V2 + SCALP_V2) and calibration gates."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

from backend.services.day_v2.live_exit_evaluator import day_v2_recorded_exit_reason, evaluate_day_v2_exit
from backend.services.portfolio_engine import ExitType, strategy_exit_type
from backend.services.scalp_v2.executable_edge import edge_at_order_boundary
from backend.services.scalp_v2.exit_evaluator import (
    SCALP_V2_EXIT_CATASTROPHIC,
    SCALP_V2_EXIT_VERIFIED_HORIZON,
    evaluate_scalp_v2_exit,
    scalp_v2_recorded_exit_reason,
)
from backend.services.strategy_version import CURRENT_EXIT_AUTHORITIES, DAY_ENGINE, SCALP_ENGINE
from backend.services.verified_alpha_signals import (
    DAY_VERIFIED_LEAD_LAG_SETUP,
    SCALP_VERIFIED_CAPITULATION_SETUP,
    SCALP_VERIFIED_LEAD_LAG_SETUP,
    evaluate_day_verified_signals,
    evaluate_scalp_verified_signals,
    is_symbol_on_verified_cooldown,
    verified_alpha_only_enabled,
    verified_scalp_executable_edge,
)


def _init_ohlcv_db(db_path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(str(db_path))
    conn.execute(
        """
        CREATE TABLE feature_ohlcv (
            symbol TEXT,
            interval TEXT,
            ts TEXT,
            open REAL,
            high REAL,
            low REAL,
            close REAL,
            volume REAL
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE paper_trades (
            trade_id TEXT,
            engine_id TEXT,
            symbol TEXT,
            side TEXT,
            timestamp TEXT
        )
        """
    )
    conn.commit()
    return conn


def _insert_bars(
    conn: sqlite3.Connection,
    symbol: str,
    start_ts: int,
    closes: list[float],
    volumes: list[float] | None = None,
) -> None:
    vols = volumes if volumes is not None else [10.0] * len(closes)
    rows = []
    for idx, (px, vol) in enumerate(zip(closes, vols, strict=True)):
        t = start_ts + idx * 60
        iso = datetime.fromtimestamp(t, tz=timezone.utc).isoformat()
        rows.append((symbol, "1m", iso, px, px * 1.001, px * 0.999, px, vol))
    conn.executemany(
        "INSERT INTO feature_ohlcv(symbol, interval, ts, open, high, low, close, volume) VALUES (?,?,?,?,?,?,?,?)",
        rows,
    )
    conn.commit()


def test_day_verified_lead_lag_triggers_and_ranks_by_lag(tmp_path: Path) -> None:
    db = tmp_path / "alpha.db"
    conn = _init_ohlcv_db(db)
    base_ts = 1_760_000_000
    n = 70
    # Shared pre-impulse path so beta is identified, then BTC leads.
    wobble = [0.0004 * ((i % 5) - 2) for i in range(n)]
    btc = [100.0 * (1.0 + wobble[i]) for i in range(55)] + [100.0 + 0.90 * ((i + 1) / 15.0) for i in range(15)]
    eth = [2000.0 * (1.0 + wobble[i]) for i in range(55)] + [2000.0 * (1.0 + 0.0025 * ((i + 1) / 15.0)) for i in range(15)]
    sol = [100.0 * (1.0 + wobble[i]) for i in range(55)] + [100.0 + 0.40 * ((i + 1) / 15.0) for i in range(15)]
    xrp = [2.0 * (1.0 + wobble[i]) for i in range(55)] + [2.0 * (1.0 + 0.0080 * ((i + 1) / 15.0)) for i in range(15)]

    _insert_bars(conn, "BTC-USDT", base_ts, btc)
    _insert_bars(conn, "ETH-USDT", base_ts, eth)
    _insert_bars(conn, "SOL-USDT", base_ts, sol)
    _insert_bars(conn, "XRP-USDT", base_ts, xrp)
    conn.close()

    # Exact close of final bar = base_ts + (n-1)*60 + 60
    as_of = base_ts + n * 60 + 5
    sigs = evaluate_day_verified_signals(str(db), now_ts=as_of)
    assert [s.symbol for s in sigs] == ["ETHUSDT", "SOLUSDT"]
    assert all(s.setup == DAY_VERIFIED_LEAD_LAG_SETUP for s in sigs)
    assert sigs[0].score > sigs[1].score


def test_day_lead_lag_rejects_red_response_bar(tmp_path: Path) -> None:
    db = tmp_path / "red.db"
    conn = _init_ohlcv_db(db)
    base_ts = 1_760_000_000
    n = 70
    wobble = [0.0004 * ((i % 5) - 2) for i in range(n)]
    btc = [100.0 * (1.0 + wobble[i]) for i in range(55)] + [100.0 + 0.90 * ((i + 1) / 15.0) for i in range(15)]
    eth = [2000.0 * (1.0 + wobble[i]) for i in range(55)] + [2000.0 * (1.0 + 0.0025 * ((i + 1) / 15.0)) for i in range(15)]
    sol = [100.0 * (1.0 + wobble[i]) for i in range(55)] + [100.0 + 0.40 * ((i + 1) / 15.0) for i in range(15)]
    xrp = [2.0 * (1.0 + wobble[i]) for i in range(55)] + [2.0 * (1.0 + 0.0080 * ((i + 1) / 15.0)) for i in range(15)]
    _insert_bars(conn, "BTC-USDT", base_ts, btc)
    _insert_bars(conn, "ETH-USDT", base_ts, eth)
    _insert_bars(conn, "SOL-USDT", base_ts, sol)
    _insert_bars(conn, "XRP-USDT", base_ts, xrp)
    last_ts = datetime.fromtimestamp(base_ts + (n - 1) * 60, tz=timezone.utc).isoformat()
    conn.execute(
        "UPDATE feature_ohlcv SET open=?, high=?, low=?, close=? WHERE symbol=? AND ts=?",
        (eth[-1] + 1.0, eth[-1] + 1.2, eth[-1] - 2.0, eth[-1] - 1.5, "ETH-USDT", last_ts),
    )
    conn.commit()
    conn.close()
    as_of = base_ts + n * 60 + 5
    sigs = evaluate_day_verified_signals(str(db), now_ts=as_of)
    assert [s.symbol for s in sigs] == ["SOLUSDT"]


def test_day_lead_lag_rejects_flat_weak_or_reversing_alts(tmp_path: Path) -> None:
    db = tmp_path / "reject.db"
    conn = _init_ohlcv_db(db)
    base_ts = 1_760_000_000
    n = 70
    wobble = [0.0004 * ((i % 5) - 2) for i in range(n)]
    btc = [100.0 * (1.0 + wobble[i]) for i in range(55)] + [100.0 + 0.90 * ((i + 1) / 15.0) for i in range(15)]
    eth_flat = [2000.0 * (1.0 + wobble[i]) for i in range(55)] + [2000.0] * 15
    sol_weak = [100.0 * (1.0 + wobble[i]) for i in range(55)] + [100.0 * (1.0 - 0.0040 * ((i + 1) / 15.0)) for i in range(15)]
    xrp_follow = [2.0 * (1.0 + wobble[i]) for i in range(55)] + [2.0 * (1.0 + 0.0085 * ((i + 1) / 15.0)) for i in range(15)]
    _insert_bars(conn, "BTC-USDT", base_ts, btc)
    _insert_bars(conn, "ETH-USDT", base_ts, eth_flat)
    _insert_bars(conn, "SOL-USDT", base_ts, sol_weak)
    _insert_bars(conn, "XRP-USDT", base_ts, xrp_follow)
    conn.close()
    as_of = base_ts + n * 60 + 5
    assert evaluate_day_verified_signals(str(db), now_ts=as_of) == []

    db2 = tmp_path / "reverse.db"
    conn2 = _init_ohlcv_db(db2)
    wobble = [0.0004 * ((i % 5) - 2) for i in range(n)]
    btc_rev = [100.0 * (1.0 + wobble[i]) for i in range(55)] + [100.0 + 0.90 * ((i + 1) / 10.0) for i in range(10)] + [100.86, 100.82, 100.78, 100.74, 100.70]
    eth_resp = [2000.0 * (1.0 + wobble[i]) for i in range(55)] + [2000.0 * (1.0 + 0.0025 * ((i + 1) / 15.0)) for i in range(15)]
    _insert_bars(conn2, "BTC-USDT", base_ts, btc_rev)
    _insert_bars(conn2, "ETH-USDT", base_ts, eth_resp)
    _insert_bars(conn2, "SOL-USDT", base_ts, [100.0 * (1.0 + wobble[i]) for i in range(n)])
    _insert_bars(conn2, "XRP-USDT", base_ts, [2.0 * (1.0 + wobble[i]) for i in range(n)])
    conn2.close()
    assert evaluate_day_verified_signals(str(db2), now_ts=as_of) == []


def test_verified_causality_and_halt_guards(tmp_path: Path) -> None:
    db = tmp_path / "guard.db"
    conn = _init_ohlcv_db(db)
    base_ts = 1_760_000_000
    n = 70
    btc = [100.0] * 69 + [102.0]  # Only the very last bar jumps +2%
    eth = [2000.0] * n
    _insert_bars(conn, "BTC-USDT", base_ts, btc)
    _insert_bars(conn, "ETH-USDT", base_ts, eth, volumes=[0.0] * n)  # no prints in the last 15m
    conn.close()

    # 1. Before final bar closes -> strictly causal loader ignores final bar -> no signal
    mid_final_bar = base_ts + (n - 1) * 60 + 30
    assert evaluate_day_verified_signals(str(db), now_ts=mid_final_bar) == []

    # 2. After final bar closes -> ETH has no 15m volume -> rejected as a dead tape
    after_close = base_ts + n * 60 + 5
    assert evaluate_day_verified_signals(str(db), now_ts=after_close) == []

    # 3. Halt check: BTC with only 3 active bars in last 30m -> blocked
    db2 = tmp_path / "halt.db"
    conn2 = _init_ohlcv_db(db2)
    _insert_bars(conn2, "BTC-USDT", base_ts, btc, volumes=[0.0] * 67 + [1.0, 1.0, 1.0])
    _insert_bars(conn2, "ETH-USDT", base_ts, eth)
    conn2.close()
    assert evaluate_day_verified_signals(str(db2), now_ts=after_close) == []


def test_scalp_verified_capitulation_and_lead_lag(tmp_path: Path) -> None:
    db = tmp_path / "scalp.db"
    conn = _init_ohlcv_db(db)
    base_ts = 1_760_000_000
    n = 70
    wobble = [0.0004 * ((i % 5) - 2) for i in range(n)]
    # BTC tracks the shared path, then +0.70% in last 5m
    btc = [100.0 * (1.0 + wobble[i]) for i in range(65)] + [100.0 + 0.70 * ((i + 1) / 5.0) for i in range(5)]
    # ETH drops -3.5% over 60m -> CAPITULATION_FLUSH_REBOUND
    eth = [2000.0] * 10 + [2000.0 * (1.0 - 0.035 * ((i + 1) / 60.0)) for i in range(60)]
    # SOL starts responding but still lags BTC (+70 bps vs +20 bps)
    sol = [100.0 * (1.0 + wobble[i]) for i in range(65)] + [100.0 + 0.20 * ((i + 1) / 5.0) for i in range(5)]
    # XRP moves +0.60% with BTC -> lag 10 bps < 25 bps -> no trigger
    xrp = [2.0 * (1.0 + wobble[i]) for i in range(65)] + [2.0 * (1.0 + 0.0060 * ((i + 1) / 5.0)) for i in range(5)]

    _insert_bars(conn, "BTC-USDT", base_ts, btc)
    _insert_bars(conn, "ETH-USDT", base_ts, eth)
    _insert_bars(conn, "SOL-USDT", base_ts, sol)
    _insert_bars(conn, "XRP-USDT", base_ts, xrp)
    conn.close()

    as_of = base_ts + n * 60 + 5
    sigs = evaluate_scalp_verified_signals(str(db), now_ts=as_of)
    by_sym = {s.symbol: s.setup for s in sigs}
    assert by_sym["ETHUSDT"] == SCALP_VERIFIED_CAPITULATION_SETUP
    assert by_sym["SOLUSDT"] == SCALP_VERIFIED_LEAD_LAG_SETUP
    assert "XRPUSDT" not in by_sym


def test_scalp_stays_live_when_only_the_last_minute_is_empty(tmp_path: Path) -> None:
    from backend.services.verified_alpha_signals import evaluate_scalp_scan

    db = tmp_path / "scalp-empty-minute.db"
    conn = _init_ohlcv_db(db)
    base_ts = 1_760_000_000
    n = 70
    wobble = [0.0004 * ((i % 5) - 2) for i in range(n)]
    btc = [100.0 * (1.0 + wobble[i]) for i in range(65)] + [100.0 + 0.70 * ((i + 1) / 5.0) for i in range(5)]
    sol = [100.0 * (1.0 + wobble[i]) for i in range(65)] + [100.0 + 0.20 * ((i + 1) / 5.0) for i in range(5)]
    _insert_bars(conn, "BTC-USDT", base_ts, btc)
    _insert_bars(conn, "ETH-USDT", base_ts, [2000.0] * n)
    _insert_bars(conn, "SOL-USDT", base_ts, sol, volumes=[10.0] * 69 + [0.0])
    _insert_bars(conn, "XRP-USDT", base_ts, [2.0] * n, volumes=[0.0] * n)
    conn.close()
    scan = evaluate_scalp_scan(str(db), now_ts=base_ts + n * 60 + 5)
    assert scan["evidence"]["symbols"]["SOLUSDT"]["reason"] == SCALP_VERIFIED_LEAD_LAG_SETUP
    assert scan["evidence"]["symbols"]["XRPUSDT"]["reason"] == "ZERO_VOLUME"


def test_scalp_scan_survives_zero_prior_volume_window(tmp_path: Path) -> None:
    from backend.services.scalp_feature_contract import _kline_features
    from backend.services.verified_alpha_signals import evaluate_scalp_scan

    empty_prior = [{"open": 100.0, "high": 100.1, "low": 99.9, "close": 100.0, "volume": 0.0} for _ in range(10)]
    empty_prior[-1]["volume"] = 1.5
    feats = _kline_features(empty_prior)
    assert feats["kline_volume_ratio"] == 1.0

    db = tmp_path / "scalp-zero-prior.db"
    conn = _init_ohlcv_db(db)
    base_ts = 1_760_000_000
    n = 70
    wobble = [0.0004 * ((i % 5) - 2) for i in range(n)]
    btc = [100.0 * (1.0 + wobble[i]) for i in range(65)] + [100.0 + 0.70 * ((i + 1) / 5.0) for i in range(5)]
    sol = [100.0 * (1.0 + wobble[i]) for i in range(65)] + [100.0 + 0.20 * ((i + 1) / 5.0) for i in range(5)]
    # Last print is live, but the previous nine minutes are empty. That used to
    # divide by zero and stall the whole paper bar loop.
    sol_vol = [10.0] * 60 + [0.0] * 9 + [8.0]
    _insert_bars(conn, "BTC-USDT", base_ts, btc)
    _insert_bars(conn, "ETH-USDT", base_ts, [2000.0] * n)
    _insert_bars(conn, "SOL-USDT", base_ts, sol, volumes=sol_vol)
    _insert_bars(conn, "XRP-USDT", base_ts, [2.0] * n)
    conn.close()
    scan = evaluate_scalp_scan(str(db), now_ts=base_ts + n * 60 + 5)
    assert scan["evidence"]["symbols"]["SOLUSDT"]["kline_volume_ratio"] == 1.0
    assert scan["evidence"]["reason"] in {"QUALIFIED", "NO_QUALIFYING_OPPORTUNITY"}


def test_day_15m_loader_resamples_when_stored_candle_lags_the_close(tmp_path: Path) -> None:
    from backend.services.verified_alpha_signals import _day_closed_15m_bars, expected_last_closed_open

    db = tmp_path / "stale-15m.db"
    conn = _init_ohlcv_db(db)
    # 16:45 close. Stored 15m stops at 16:15; closed 1m continues through 16:44.
    close_as_of = 1_798_649_100
    last_closed_15 = expected_last_closed_open(close_as_of, 900)
    stale_15 = last_closed_15 - 900
    conn.execute(
        "INSERT INTO feature_ohlcv(symbol, interval, ts, open, high, low, close, volume) VALUES (?,?,?,?,?,?,?,?)",
        ("BTC-USDT", "15m", datetime.fromtimestamp(stale_15 - 900, tz=timezone.utc).isoformat(), 100.0, 101.0, 99.0, 100.5, 10.0),
    )
    conn.execute(
        "INSERT INTO feature_ohlcv(symbol, interval, ts, open, high, low, close, volume) VALUES (?,?,?,?,?,?,?,?)",
        ("BTC-USDT", "15m", datetime.fromtimestamp(stale_15, tz=timezone.utc).isoformat(), 100.5, 101.5, 100.0, 101.0, 10.0),
    )
    start_1m = last_closed_15
    for i in range(15):
        ts = start_1m + i * 60
        px = 101.0 + i * 0.1
        conn.execute(
            "INSERT INTO feature_ohlcv(symbol, interval, ts, open, high, low, close, volume) VALUES (?,?,?,?,?,?,?,?)",
            ("BTC-USDT", "1m", datetime.fromtimestamp(ts, tz=timezone.utc).isoformat(), px, px + 0.05, px - 0.05, px, 2.0),
        )
    conn.commit()
    conn.close()
    bars = _day_closed_15m_bars(str(db), "BTCUSDT", as_of=close_as_of, limit=8)
    assert bars
    assert int(bars[-1][0]) == last_closed_15
    assert bars[-1][4] == pytest.approx(101.0 + 14 * 0.1)


def test_scalp_scan_spread_veto_requires_fresh_executable_quote(tmp_path: Path) -> None:
    from backend.services.verified_alpha_signals import evaluate_scalp_scan

    db = tmp_path / "scalp-spread.db"
    conn = _init_ohlcv_db(db)
    conn.execute(
        """
        CREATE TABLE decision_book_tape (
            symbol TEXT, book_source TEXT, best_bid REAL, best_ask REAL,
            spread_pct REAL, ts_utc TEXT, book_age_sec REAL
        )
        """
    )
    base_ts = 1_760_000_000
    n = 70
    wobble = [0.0004 * ((i % 5) - 2) for i in range(n)]
    btc = [100.0 * (1.0 + wobble[i]) for i in range(65)] + [100.0 + 0.70 * ((i + 1) / 5.0) for i in range(5)]
    sol = [100.0 * (1.0 + wobble[i]) for i in range(65)] + [100.0 + 0.20 * ((i + 1) / 5.0) for i in range(5)]
    _insert_bars(conn, "BTC-USDT", base_ts, btc)
    _insert_bars(conn, "ETH-USDT", base_ts, [2000.0] * n)
    _insert_bars(conn, "SOL-USDT", base_ts, sol)
    _insert_bars(conn, "XRP-USDT", base_ts, [2.0] * n)
    as_of = base_ts + n * 60 + 5
    stamp = datetime.fromtimestamp(as_of - 10, tz=timezone.utc).isoformat()
    conn.execute(
        "INSERT INTO decision_book_tape VALUES (?,?,?,?,?,?,?)",
        ("SOLUSDT", "decision_snapshot", 100.0, 101.0, 0.01, stamp, 0.1),
    )
    conn.commit()
    conn.close()
    ignored = evaluate_scalp_scan(str(db), now_ts=as_of)
    assert ignored["evidence"]["symbols"]["SOLUSDT"]["reason"] == SCALP_VERIFIED_LEAD_LAG_SETUP

    conn = sqlite3.connect(str(db))
    conn.execute("DELETE FROM decision_book_tape")
    conn.execute(
        "INSERT INTO decision_book_tape VALUES (?,?,?,?,?,?,?)",
        ("SOLUSDT", "paper_executable_quote", 100.0, 101.0, 0.01, stamp, 0.1),
    )
    conn.commit()
    conn.close()
    vetoed = evaluate_scalp_scan(str(db), now_ts=as_of)
    assert vetoed["evidence"]["symbols"]["SOLUSDT"]["reason"] == "SPREAD_CONSUMES_EDGE"


def test_scalp_lead_lag_uses_raw_lag_when_alt_beta_is_below_one(tmp_path: Path) -> None:
    db = tmp_path / "scalp-beta.db"
    conn = _init_ohlcv_db(db)
    base_ts = 1_760_000_000
    n = 70
    btc_wobble = [0.0004 * ((i % 5) - 2) for i in range(n)]
    sol_wobble = [0.0002 * ((i % 5) - 2) for i in range(n)]
    # BTC +70 bp, SOL +20 bp: raw lag 50 bp. Half-beta would shrink that below 25 bp.
    btc = [100.0 * (1.0 + btc_wobble[i]) for i in range(65)] + [100.0 + 0.70 * ((i + 1) / 5.0) for i in range(5)]
    sol = [100.0 * (1.0 + sol_wobble[i]) for i in range(65)] + [100.0 + 0.20 * ((i + 1) / 5.0) for i in range(5)]
    _insert_bars(conn, "BTC-USDT", base_ts, btc)
    _insert_bars(conn, "ETH-USDT", base_ts, [2000.0] * n)
    _insert_bars(conn, "SOL-USDT", base_ts, sol)
    _insert_bars(conn, "XRP-USDT", base_ts, [2.0] * n)
    conn.close()
    sigs = evaluate_scalp_verified_signals(str(db), now_ts=base_ts + n * 60 + 5)
    assert {s.symbol: s.setup for s in sigs}["SOLUSDT"] == SCALP_VERIFIED_LEAD_LAG_SETUP


def test_scalp_lead_lag_accepts_a_scalp_scale_btc_impulse(tmp_path: Path) -> None:
    db = tmp_path / "scalp-25bp.db"
    conn = _init_ohlcv_db(db)
    base_ts = 1_760_000_000
    n = 70
    wobble = [0.0004 * ((i % 5) - 2) for i in range(n)]
    # 45 bp BTC 5m impulse is below the old 50 bp gate and above the scalp 25 bp floor.
    btc = [100.0 * (1.0 + wobble[i]) for i in range(64)] + [100.0 * (1.0 + 0.0045 * ((i + 1) / 6.0)) for i in range(6)]
    sol = [100.0 * (1.0 + wobble[i]) for i in range(64)] + [100.0 * (1.0 + 0.0006 * ((i + 1) / 6.0)) for i in range(6)]
    _insert_bars(conn, "BTC-USDT", base_ts, btc)
    _insert_bars(conn, "ETH-USDT", base_ts, [2000.0] * n)
    _insert_bars(conn, "SOL-USDT", base_ts, sol)
    _insert_bars(conn, "XRP-USDT", base_ts, [2.0] * n)
    conn.close()
    sigs = evaluate_scalp_verified_signals(str(db), now_ts=base_ts + n * 60 + 5)
    assert {s.symbol: s.setup for s in sigs}["SOLUSDT"] == SCALP_VERIFIED_LEAD_LAG_SETUP


def test_day_verified_exit_sells_a_worse_terminal_and_honors_horizon_and_catastrophic() -> None:
    entry_ts = 1_760_000_000.0
    # Hold at 30m even when learned continuation surface says sell (-0.01)
    dec_hold = evaluate_day_v2_exit(
        engine_id="DAY_V2",
        entry_price=100.0,
        current_price=100.4,
        bar_low=99.5,
        structural_anchor=97.5,
        target_price=101.5,
        atr_at_entry=1.0,
        highest_price=100.6,
        entry_time=entry_ts,
        estimated_roundtrip_cost=0.00066,
        now=entry_ts + 30 * 60,
        setup=DAY_VERIFIED_LEAD_LAG_SETUP,
        expected_terminal_net=-0.0100,
    )
    assert dec_hold is not None
    assert dec_hold["reason"] == "DAY_V2_LEARNED_CONTINUATION"
    held = evaluate_day_v2_exit(
        engine_id="DAY_V2",
        entry_price=100.0,
        current_price=100.4,
        bar_low=99.5,
        structural_anchor=97.5,
        target_price=101.5,
        atr_at_entry=1.0,
        highest_price=100.6,
        entry_time=entry_ts,
        estimated_roundtrip_cost=0.00066,
        now=entry_ts + 30 * 60,
        setup=DAY_VERIFIED_LEAD_LAG_SETUP,
        expected_terminal_net=0.0200,
    )
    assert held is None

    # Exit at 60m horizon
    dec_horizon = evaluate_day_v2_exit(
        engine_id="DAY_V2",
        entry_price=100.0,
        current_price=100.8,
        bar_low=99.5,
        structural_anchor=97.5,
        target_price=101.5,
        atr_at_entry=1.0,
        highest_price=100.8,
        entry_time=entry_ts,
        estimated_roundtrip_cost=0.00066,
        now=entry_ts + 60 * 60,
        setup=DAY_VERIFIED_LEAD_LAG_SETUP,
        expected_terminal_net=0.0200,
    )
    assert dec_horizon is not None
    assert dec_horizon["action"] == "sell"
    assert dec_horizon["reason"] == "DAY_V2_VERIFIED_HORIZON_EXIT"
    assert day_v2_recorded_exit_reason(dec_horizon["reason"]) == "DAY_V2_VERIFIED_HORIZON_EXIT"
    assert strategy_exit_type(dec_horizon["reason"]) == ExitType.STRATEGY
    assert dec_horizon["reason"] in CURRENT_EXIT_AUTHORITIES[DAY_ENGINE]

    # Catastrophic exit at >= 2.5% adverse move
    dec_cat = evaluate_day_v2_exit(
        engine_id="DAY_V2",
        entry_price=100.0,
        current_price=97.4,
        bar_low=97.4,
        structural_anchor=97.5,
        target_price=101.5,
        atr_at_entry=1.0,
        highest_price=100.0,
        entry_time=entry_ts,
        estimated_roundtrip_cost=0.00066,
        now=entry_ts + 10 * 60,
        setup=DAY_VERIFIED_LEAD_LAG_SETUP,
    )
    assert dec_cat is not None
    assert dec_cat["reason"] == "DAY_V2_CATASTROPHIC_PROTECTION"


def test_scalp_verified_exit_sells_a_worse_terminal_before_the_horizon() -> None:
    pos = SimpleNamespace(
        engine_id="SCALP_V2",
        symbol="ETH/USDT",
        entry_price=2000.0,
        entry_thesis=SCALP_VERIFIED_CAPITULATION_SETUP,
        adaptive_decision={"setup": SCALP_VERIFIED_CAPITULATION_SETUP},
    )
    # Hold at 15m even with negative expected_terminal_net
    res_hold = evaluate_scalp_v2_exit(
        position=pos,
        current_price=2010.0,
        bar_low=1980.0,
        hold_minutes=15.0,
        net_pnl_pct=0.0043,
        expected_terminal_net=-0.0100,
    )
    assert res_hold["action"] == "sell"
    assert res_hold["reason"] == "SCALP_V2_LEARNED_CONTINUATION"
    still_open = evaluate_scalp_v2_exit(
        position=pos,
        current_price=2010.0,
        bar_low=1980.0,
        hold_minutes=15.0,
        net_pnl_pct=0.0043,
        expected_terminal_net=0.0200,
    )
    assert still_open["action"] == "hold"

    # Exit at 30m horizon
    res_time = evaluate_scalp_v2_exit(
        position=pos,
        current_price=2015.0,
        bar_low=1990.0,
        hold_minutes=30.0,
        net_pnl_pct=0.0068,
        expected_terminal_net=0.0200,
    )
    assert res_time["action"] == "sell"
    assert res_time["reason"] == SCALP_V2_EXIT_VERIFIED_HORIZON
    assert scalp_v2_recorded_exit_reason(res_time["reason"]) == "SCALP_V2_VERIFIED_HORIZON_EXIT"
    assert strategy_exit_type(res_time["reason"]) == ExitType.STRATEGY
    assert res_time["reason"] in CURRENT_EXIT_AUTHORITIES[SCALP_ENGINE]

    # Catastrophic stop at >= 3.0% adverse move
    res_cat = evaluate_scalp_v2_exit(
        position=pos,
        current_price=1938.0,
        bar_low=1938.0,
        hold_minutes=8.0,
        net_pnl_pct=-0.031,
    )
    assert res_cat["action"] == "sell"
    assert res_cat["reason"] == SCALP_V2_EXIT_CATASTROPHIC


def test_verified_cooldown_is_engine_scoped_and_restart_safe(tmp_path: Path) -> None:
    db = tmp_path / "cd.db"
    conn = _init_ohlcv_db(db)
    t_trade = 1_760_000_000.0
    iso = datetime.fromtimestamp(t_trade, tz=timezone.utc).isoformat()
    conn.execute(
        "INSERT INTO paper_trades(trade_id, engine_id, symbol, side, timestamp) VALUES (?,?,?,?,?)",
        ("t1", "DAY_V2", "ETH-USDT", "BUY", iso),
    )
    conn.commit()
    conn.close()

    assert is_symbol_on_verified_cooldown(str(db), "DAY_V2", "ETHUSDT", now_ts=t_trade + 600.0) is True
    assert is_symbol_on_verified_cooldown(str(db), "DAY_V2", "ETHUSDT", now_ts=t_trade + 1805.0) is False
    assert is_symbol_on_verified_cooldown(str(db), "SCALP_V2", "ETHUSDT", now_ts=t_trade + 600.0) is False


def test_verified_scalp_executable_edge_passes_normal_boundary_and_rejects_runaway_drift() -> None:
    edge = verified_scalp_executable_edge()
    ok = edge_at_order_boundary(edge, arm_price=1660.0, best_ask=1660.5, spread_pct=0.0002, impact_pct=0.0)
    assert ok is not None
    assert ok["eligible"] is True

    # Runaway +60 bps ask jump consumes the +20.7 bps gross expectancy -> blocked cleanly
    chased = edge_at_order_boundary(edge, arm_price=1660.0, best_ask=1670.0, spread_pct=0.0002, impact_pct=0.0)
    assert chased is not None
    assert chased["eligible"] is False


def test_verified_alpha_only_flag_defaults_true_and_respects_env(monkeypatch) -> None:
    monkeypatch.delenv("MYSTIC_VERIFIED_ALPHA_ONLY", raising=False)
    assert verified_alpha_only_enabled() is True
    monkeypatch.setenv("MYSTIC_VERIFIED_ALPHA_ONLY", "false")
    assert verified_alpha_only_enabled() is False
    monkeypatch.setenv("MYSTIC_VERIFIED_ALPHA_ONLY", "1")
    assert verified_alpha_only_enabled() is True
