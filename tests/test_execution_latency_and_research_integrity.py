from __future__ import annotations

import asyncio
import json
import sqlite3
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from backend.config.day_entry_execution import (
    ENTRY_AUTHORITY_DAY_V2_CONFIRMED,
    ENTRY_AUTHORITY_SCALP_V2_CONFIRMED,
)
from backend.research.hyperliquid_collector import connect_derivatives_db
from backend.research.hyperliquid_ws_collector import (
    connect_ws_research_db,
    export_cold_archive_partition,
    export_snapshots_cold_archive_partition,
    plan_retention_archive,
    read_snapshots_hot_and_cold,
    read_ws_bars_hot_and_cold,
    verify_cold_archive_partition,
    verify_snapshots_cold_archive_partition,
)
from backend.research.prospective_collector import (
    FEATURES,
    FrozenStrategyModels,
    _open_engine_positions_asof,
    reproduce_frozen_forecast_from_snapshot,
    run_collection_cycle,
)
from backend.research.prospective_ledger import (
    LedgerError,
    audit_prospective_net_integrity,
    connect,
    read_effective_predictions,
    record_attribution_correction,
)
from backend.services.canonical_candle_pipeline import CanonicalCandlePipeline
from backend.services.diagnostic_decision_emitter import DecisionEventEmitter
from backend.services.live_market_data import warm_public_book_client
from backend.services.portfolio_engine import (
    ExitType,
    PortfolioEngine,
    TradeExplainability,
)
from backend.services.portfolio_engine_integration import PortfolioEngineIntegration
from backend.services.verified_alpha_signals import (
    evaluate_day_verified_signals,
    evaluate_scalp_verified_signals,
    is_symbol_on_verified_cooldown,
    latest_synchronized_closed_1m_bar_open,
)


def _make_1m_kline(open_ms: int, close_px: float = 100.0, vol: float = 25.0) -> list[Any]:
    return [
        open_ms,
        str(close_px),
        str(close_px * 1.001),
        str(close_px * 0.999),
        str(close_px),
        str(vol),
        open_ms + 59_999,
        str(close_px * vol),
        12,
        str(vol * 0.5),
        str(close_px * vol * 0.5),
        "0",
    ]


def test_concurrent_1m_boundary_batch_and_immediate_verified_alpha_trigger(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = tmp_path / "boundary.db"
    with sqlite3.connect(db_path) as conn:
        conn.execute("CREATE TABLE feature_ohlcv (symbol TEXT, interval TEXT, open REAL, high REAL, low REAL, close REAL, volume REAL, ts TEXT, PRIMARY KEY(symbol, interval, ts))")
        conn.commit()

    target_open_sec = 1_796_500_020
    target_open_sec = (target_open_sec // 60) * 60
    target_open_ms = target_open_sec * 1000
    calls_by_sym: dict[str, int] = {}

    async def _fake_fetch(*, symbol: str, interval: str, start_ms: int | None, end_ms: int | None, limit: int) -> list[list[Any]]:
        _ = (interval, start_ms, end_ms, limit)
        calls_by_sym[symbol] = calls_by_sym.get(symbol, 0) + 1
        # Simulate XRPUSDT finalizing slightly late on pass 1 and ready on retry pass 2
        if symbol == "XRPUSDT" and calls_by_sym[symbol] == 1:
            return [_make_1m_kline(target_open_ms - 60_000, 0.95)]
        px_map = {"BTCUSDT": 60_500.0, "ETHUSDT": 1_700.0, "SOLUSDT": 74.0, "XRPUSDT": 0.952}
        px = px_map[symbol]
        return [
            _make_1m_kline(target_open_ms - 60_000, px * 0.999),
            _make_1m_kline(target_open_ms, px),
        ]

    persisted_rows: list[tuple[str, int]] = []

    def _fake_upsert(sym_raw: str, interval: str, completed: list[dict[str, Any]]) -> dict[str, int]:
        sym_dash = sym_raw[:-4] + "-USDT" if sym_raw.endswith("USDT") else sym_raw
        with sqlite3.connect(db_path) as conn:
            for c in completed:
                ep = int(c["open_ms"]) // 1000
                ts_iso = datetime.fromtimestamp(ep, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S.000000")
                conn.execute(
                    "INSERT OR REPLACE INTO feature_ohlcv VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    (sym_dash, interval, c["open"], c["high"], c["low"], c["close"], c["volume"], ts_iso),
                )
                persisted_rows.append((sym_dash, ep))
            conn.commit()
        return {"inserted": len(completed), "updated": 0, "skipped_forming": 0}

    monkeypatch.setattr("backend.services.canonical_candle_pipeline.upsert_completed_candles", _fake_upsert)

    async def _no_redis() -> None:
        return None

    pipe = CanonicalCandlePipeline()
    pipe.set_fetch_fn(_fake_fetch)
    monkeypatch.setattr(pipe, "_redis", _no_redis)
    pipe._running = True
    monkeypatch.setattr(pipe, "_now_ms", lambda: target_open_ms + 60_400)
    monkeypatch.setattr("backend.services.canonical_candle_pipeline.MINUTE_BOUNDARY_1M_RETRY_SEC", 0.01)

    res = asyncio.run(pipe.refresh_1m_boundary_batch(expected_completed_open_ms=target_open_ms))
    assert sorted(res["ready_symbols"]) == ["BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT"]
    assert res["missing_symbols"] == []
    assert calls_by_sym["XRPUSDT"] == 2
    assert calls_by_sym["BTCUSDT"] == 1

    sync_bar = latest_synchronized_closed_1m_bar_open(str(db_path), now_ts=float(target_open_sec + 61))
    assert sync_bar == target_open_sec

    # Verify PortfolioEngineIntegration._run_verified_alpha_bar_pass evaluates once per closed 1m bar
    integ = PortfolioEngineIntegration()
    integ.engine = type("_StubEng", (), {"db_path": str(db_path)})()  # type: ignore[assignment]
    calls = {"day": 0, "scalp": 0}

    async def _count_day() -> None:
        calls["day"] += 1

    async def _count_scalp() -> None:
        calls["scalp"] += 1

    monkeypatch.setattr(integ, "_process_day_v2_verified_signals", _count_day)
    monkeypatch.setattr(integ, "_process_scalp_v2_verified_signals", _count_scalp)
    monkeypatch.setattr(
        "backend.services.verified_alpha_signals.latest_synchronized_closed_1m_bar_open",
        lambda _db, **_kw: target_open_sec,
    )

    assert asyncio.run(integ._run_verified_alpha_bar_pass()) is True
    assert calls == {"day": 1, "scalp": 1}
    # Second call on the exact same bar must be a zero-cost no-op (prevents 60s loop duplicate evaluation)
    assert asyncio.run(integ._run_verified_alpha_bar_pass()) is False
    assert calls == {"day": 1, "scalp": 1}
    # Next closed minute triggers immediately
    assert asyncio.run(integ._run_verified_alpha_bar_pass(bar_open_hint=target_open_sec + 60)) is True
    assert calls == {"day": 2, "scalp": 2}


def test_timeout_missing_data_restart_and_outage_do_not_replay_orders(monkeypatch: pytest.MonkeyPatch) -> None:
    integ = PortfolioEngineIntegration()
    integ.engine = type("_StubEng", (), {"db_path": "unused"})()  # type: ignore[assignment]
    calls: list[int] = []

    class _Paper:
        def __init__(self, result: bool | BaseException) -> None:
            self.result = result

        async def entries(self, bar: int, *_args: object, **_kwargs: object) -> bool:
            calls.append(int(bar))
            if isinstance(self.result, BaseException):
                raise self.result
            return self.result

    # A provider timeout is a genuine failed attempt, unlike a slow-pass
    # warning which must never cancel an in-flight durable paper mutation.
    monkeypatch.setattr(integ, "_verified_paper_account", lambda: _Paper(asyncio.TimeoutError()))
    integ._last_verified_alpha_bar_open = 940
    assert asyncio.run(integ._run_verified_alpha_bar_pass(bar_open_hint=1_000)) is False
    assert integ._last_verified_alpha_bar_open == 940
    assert calls == [1_000]

    monkeypatch.setattr(integ, "_verified_paper_account", lambda: _Paper(False))
    assert asyncio.run(integ._run_verified_alpha_bar_pass(bar_open_hint=1_060)) is False
    assert integ._last_verified_alpha_bar_open == 940
    assert calls == [1_000, 1_000]

    monkeypatch.setattr(integ, "_verified_paper_account", lambda: _Paper(True))
    integ._last_verified_alpha_bar_open = 0
    assert asyncio.run(integ._run_verified_alpha_bar_pass(bar_open_hint=5_000)) is True
    assert calls == [1_000, 1_000, 5_000]
    assert integ._last_verified_alpha_bar_open == 5_000
    assert asyncio.run(integ._run_verified_alpha_bar_pass(bar_open_hint=5_000)) is False
    assert calls == [1_000, 1_000, 5_000]

    integ._last_verified_alpha_bar_open = 1_000
    assert asyncio.run(integ._run_verified_alpha_bar_pass(bar_open_hint=5_000)) is True
    assert calls[3] == 5_000 - 900
    assert 1_060 not in calls
    assert integ._last_verified_alpha_bar_open == 5_000


def test_restart_restores_paper_last_bar_and_catches_up_the_gap(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    paper_db = tmp_path / "verified_paper_execution.db"
    conn = sqlite3.connect(paper_db)
    conn.execute("CREATE TABLE paper_account(id INTEGER PRIMARY KEY, last_bar INTEGER)")
    conn.execute("INSERT INTO paper_account(id, last_bar) VALUES (1, 1000)")
    conn.commit()
    conn.close()

    integ = PortfolioEngineIntegration()
    integ.engine = type("_StubEng", (), {"db_path": "unused"})()  # type: ignore[assignment]
    calls: list[int] = []

    class _Paper:
        path = paper_db

        async def entries(self, bar: int, *_args: object, **_kwargs: object) -> bool:
            calls.append(int(bar))
            return True

    monkeypatch.setattr(integ, "_verified_paper_account", _Paper)
    integ._last_verified_alpha_bar_open = 0
    assert asyncio.run(integ._run_verified_alpha_bar_pass(bar_open_hint=1_600)) is True
    assert calls[0] == 1_060
    assert calls[-1] == 1_600
    assert 1_000 not in calls
    assert integ._last_verified_alpha_bar_open == 1_600


def test_retention_window_finishes_before_the_next_minute_close() -> None:
    assert PortfolioEngineIntegration._large_table_retention_window_open(20.0) is True
    assert PortfolioEngineIntegration._large_table_retention_window_open(40.0) is True
    assert PortfolioEngineIntegration._large_table_retention_window_open(19.9) is False
    assert PortfolioEngineIntegration._large_table_retention_window_open(40.1) is False
    assert PortfolioEngineIntegration._large_table_retention_window_open(48.0) is False


def test_quote_and_checkpoint_windows_stay_off_the_minute_close() -> None:
    assert PortfolioEngineIntegration._universe_quote_window_open(0.0) is False
    assert PortfolioEngineIntegration._universe_quote_window_open(7.9) is False
    assert PortfolioEngineIntegration._universe_quote_window_open(8.0) is True
    assert PortfolioEngineIntegration._universe_quote_window_open(28.0) is True
    assert PortfolioEngineIntegration._universe_quote_window_open(28.1) is False
    assert PortfolioEngineIntegration._universe_quote_window_open(40.0) is False
    assert PortfolioEngineIntegration._wal_checkpoint_window_open(19.9) is False
    assert PortfolioEngineIntegration._wal_checkpoint_window_open(20.0) is True
    assert PortfolioEngineIntegration._wal_checkpoint_window_open(40.0) is True
    assert PortfolioEngineIntegration._wal_checkpoint_window_open(48.0) is False


def test_truncate_checkpoint_shrinks_a_large_wal(tmp_path: Path) -> None:
    db = tmp_path / "market.db"
    writer = sqlite3.connect(db)
    writer.execute("PRAGMA journal_mode=WAL")
    writer.execute("CREATE TABLE t(x INTEGER)")
    writer.executemany("INSERT INTO t VALUES (?)", [(i,) for i in range(4000)])
    writer.commit()
    wal = Path(str(db) + "-wal")
    assert wal.is_file() and wal.stat().st_size > 0
    before = wal.stat().st_size
    writer.close()
    PortfolioEngineIntegration._checkpoint_market_wal_if_large(str(db), max_wal_bytes=1)
    after = wal.stat().st_size if wal.is_file() else 0
    assert after < before


def test_truncate_checkpoint_retries_while_busy(tmp_path: Path, monkeypatch) -> None:
    db = tmp_path / "busy-market.db"
    writer = sqlite3.connect(db)
    writer.execute("PRAGMA journal_mode=WAL")
    writer.execute("CREATE TABLE t(x INTEGER)")
    writer.execute("INSERT INTO t VALUES (1)")
    writer.commit()
    calls = {"n": 0}
    real_connect = sqlite3.connect

    class BusyThenOk:
        def __init__(self, conn):
            self._conn = conn

        def execute(self, sql, *args):
            if "wal_checkpoint(TRUNCATE)" in str(sql):
                calls["n"] += 1
                if calls["n"] < 3:
                    return _Row((1, 4, 0))
            return self._conn.execute(sql, *args)

        def close(self):
            self._conn.close()

    class _Row:
        def __init__(self, row):
            self._row = row

        def fetchone(self):
            return self._row

    monkeypatch.setattr(sqlite3, "connect", lambda *a, **k: BusyThenOk(real_connect(*a, **k)))
    PortfolioEngineIntegration._checkpoint_market_wal_if_large(str(db), max_wal_bytes=1)
    writer.close()
    assert calls["n"] == 3


def test_verified_paper_exit_stats_count_recent_hold_decisions(tmp_path: Path) -> None:
    db = tmp_path / "paper.db"
    now = time.time()
    with sqlite3.connect(db) as conn:
        conn.execute("CREATE TABLE paper_positions (opportunity TEXT, dust INTEGER)")
        conn.execute("CREATE TABLE paper_position_decisions (opportunity TEXT, evaluated_at REAL)")
        conn.execute("INSERT INTO paper_positions VALUES ('sol', 0), ('xrp', 0)")
        conn.execute("INSERT INTO paper_position_decisions VALUES ('sol', ?), ('xrp', ?)", (now, now - 120.0))
    active, evaluated = PortfolioEngineIntegration._verified_paper_exit_stats(db, max_age_sec=90.0)
    assert active == 2
    assert evaluated == 1


@pytest.mark.asyncio
async def test_slow_verified_pass_does_not_cancel_a_durable_fill(monkeypatch):
    started = asyncio.Event()
    release = asyncio.Event()
    finished = asyncio.Event()
    warning_seen = asyncio.Event()
    from backend.services import portfolio_engine_integration as runtime

    def seen(message, *_args):
        assert message == "TEST_SLOW_PAPER_PASS"
        warning_seen.set()

    monkeypatch.setattr(runtime.logger, "warning", seen)

    async def fill():
        started.set()
        await release.wait()
        finished.set()
        return True

    task = asyncio.create_task(PortfolioEngineIntegration._await_verified_pass(fill(), timeout=0, warning="TEST_SLOW_PAPER_PASS"))
    try:
        await asyncio.wait_for(started.wait(), 2)
        await asyncio.wait_for(warning_seen.wait(), 2)
        assert not task.done()
    finally:
        release.set()
    assert await task is True
    assert finished.is_set()
    assert warning_seen.is_set()


def test_public_book_warmup_never_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("backend.utils.binance_weight_limiter.try_consume_sync", lambda *_a, **_kw: True)
    monkeypatch.setattr("backend.utils.binance_weight_limiter.observe_headers_sync", lambda *_a, **_kw: None)

    class _BrokenBookClient:
        markets: dict[str, Any] = {}
        last_response_headers: dict[str, Any] = {}

        def load_markets(self) -> None:
            raise RuntimeError("simulated network timeout")

    monkeypatch.setattr("backend.services.live_market_data._PUBLIC_BOOK_CLIENT", _BrokenBookClient())
    assert warm_public_book_client() is False

    class _HealthyBookClient:
        markets: dict[str, Any] = {}
        last_response_headers: dict[str, Any] = {}

        def load_markets(self) -> None:
            self.markets = {"XRP/USDT": {"id": "XRPUSDT"}}

    healthy = _HealthyBookClient()
    monkeypatch.setattr("backend.services.live_market_data._PUBLIC_BOOK_CLIENT", healthy)
    assert warm_public_book_client() is True
    assert "XRP/USDT" in healthy.markets


def test_emitter_partial_jsonl_repair_transactional_consumption_and_snapshot_reproduction(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    trading_db = tmp_path / "trading.db"
    ledger_db = tmp_path / "research" / "prediction_ledger.db"
    spool_dir = tmp_path / "research" / "decision_spool"
    spool_health = tmp_path / "research" / "spool_health.json"

    t0 = (1_796_510_040 // 60) * 60
    with sqlite3.connect(trading_db) as conn:
        conn.execute("CREATE TABLE feature_ohlcv (symbol TEXT, interval TEXT, open REAL, high REAL, low REAL, close REAL, volume REAL, ts TEXT)")
        conn.execute(
            "CREATE TABLE paper_trades ("
            "id INTEGER PRIMARY KEY, trade_id TEXT, order_id TEXT, timestamp TEXT, "
            "symbol TEXT, side TEXT, engine_id TEXT, mode TEXT, quantity REAL, price REAL, "
            "fees_paid REAL, pnl_usd_net REAL, exit_reason TEXT, entry_timestamp TEXT, diagnostics_json TEXT)"
        )
        for m in range(75):
            ep = t0 - (74 - m) * 60
            ts_str = datetime.fromtimestamp(ep, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S.000000")
            spike = m == 74
            b_px = 60_000.0 * (1.0085 if spike else 1.0 + 0.0001 * (m % 3))
            x_px = 0.95 * (1.0012 if spike else 1.0 + 0.00005 * (m % 3))
            for sym, px in (("BTC-USDT", b_px), ("ETH-USDT", 1700.0 * (1.0085 if spike else 1.0)), ("SOL-USDT", 74.0 * (1.0085 if spike else 1.0)), ("XRP-USDT", x_px)):
                conn.execute("INSERT INTO feature_ohlcv VALUES (?, '1m', ?, ?, ?, ?, ?, ?)", (sym, px, px * 1.0015, px * 0.9985, px, 25.0 + m, ts_str))
        conn.commit()

    decision_close = t0 + 60
    day_sigs = evaluate_day_verified_signals(str(trading_db), now_ts=float(decision_close + 1))
    xrp_sig = next(s for s in day_sigs if s.symbol == "XRPUSDT")
    assert xrp_sig.frozen_features is not None
    assert set(xrp_sig.frozen_features.keys()) == set(FEATURES)

    # 1. Simulate a truncated partial JSONL line left behind by SIGKILL before emitter restart
    spool_dir.mkdir(parents=True, exist_ok=True)
    today_tag = datetime.now(timezone.utc).strftime("%Y%m%d")
    spool_file = spool_dir / f"decisions_{today_tag}.jsonl"
    spool_file.write_bytes(b'{"schema_version":1,"truncated_sigkill":')

    # Collector before newline repair must treat unterminated trailing line as incomplete (not consumed, not crashing)
    pre_ledger_db = tmp_path / "research" / "pre_ledger.db"
    c_pre = run_collection_cycle(
        trading_db_path=trading_db,
        ledger_path=pre_ledger_db,
        health_path=tmp_path / "research" / "health.json",
        spool_dir=spool_dir,
        spool_health_path=spool_health,
        now_ts=float(t0 - 1200),
        recent_scan_bars=1,
        models={},
    )
    assert c_pre["spool_telemetry"]["spool_incomplete_trailing_lines"] == 1

    # Restarting emitter must append a newline before writing new valid JSONL lines so new events are never corrupted
    emitter = DecisionEventEmitter(spool_dir=spool_dir, health_path=spool_health, maxsize=64)
    t_bench_0 = time.perf_counter()
    status = emitter.emit_decision_event(
        engine_id="DAY_V2",
        strategy="DAY",
        setup=xrp_sig.setup,
        symbol=xrp_sig.symbol,
        signal_bar_open_ts=xrp_sig.bar_open_ts,
        signal_bar_close_ts=xrp_sig.bar_close_ts,
        disposition="PROSPECTIVE_ELIGIBLE_AT_DECISION",
        decision_id="did_tx_xrp",
        opportunity_id=xrp_sig.opportunity_id,
        intent_id="res_tx_xrp",
        reservation_id="res_tx_xrp",
        signal_score=xrp_sig.score,
        close_price=xrp_sig.close_price,
        atr_15m=xrp_sig.atr_15m,
        detail=xrp_sig.detail,
        frozen_features=xrp_sig.frozen_features,
        emitted_epoch=float(decision_close) + 0.15,
    )
    emit_us = (time.perf_counter() - t_bench_0) * 1e6
    assert status == "enqueued"
    assert emit_us < 5_000.0  # nonblocking in-memory enqueue
    assert emitter.flush(timeout_sec=2.0) is True
    diag = emitter.get_diagnostics_snapshot()
    assert diag["partial_line_repairs_count"] == 1
    emitter.close()

    # Read emitted event back from spool and verify standalone bit-exact frozen forecast reproduction
    valid_events = []
    for ln in spool_file.read_text(encoding="utf-8").splitlines():
        try:
            valid_events.append(json.loads(ln))
        except ValueError:
            pass
    assert len(valid_events) == 1
    emitted_ev = valid_events[0]

    rng = np.random.default_rng(42)
    synth_heads = {}
    for target in ("net", "gross", "converge", "reversal", "persist_y", "net_pos", "mae"):
        mean = np.zeros(len(FEATURES), dtype=float)
        std = np.ones(len(FEATURES), dtype=float)
        beta = rng.normal(0.0, 0.01, size=len(FEATURES) + 1)
        synth_heads[target] = (mean, std, beta)
    synth_models = {
        "DAY": FrozenStrategyModels(
            strategy="DAY",
            train_count=50,
            heads=synth_heads,
            means=dict.fromkeys(synth_heads, 0.001),
        )
    }
    snap_forecast = reproduce_frozen_forecast_from_snapshot(emitted_ev, strategy="DAY", models=synth_models)

    # 2. Transactional consumption proof: simulate submit() failing mid-cycle -> event MUST NOT be marked consumed!
    def _boom_submit(*_args: Any, **_kwargs: Any) -> str:
        raise LedgerError("simulated_mid_cycle_db_failure")

    monkeypatch.setattr("backend.research.prospective_collector.submit", _boom_submit)
    with pytest.raises(LedgerError, match="simulated_mid_cycle_db_failure"):
        run_collection_cycle(
            trading_db_path=trading_db,
            ledger_path=ledger_db,
            health_path=tmp_path / "research" / "health.json",
            spool_dir=spool_dir,
            spool_health_path=spool_health,
            now_ts=float(decision_close + 2),
            models=synth_models,
        )

    lconn = connect(ledger_db)
    consumed_after_crash = lconn.execute("SELECT COUNT(*) FROM consumed_spool_events").fetchone()[0]
    preds_after_crash = lconn.execute("SELECT COUNT(*) FROM research_predictions").fetchone()[0]
    lconn.close()
    assert consumed_after_crash == 0
    assert preds_after_crash == 0

    # Restore submit() and verify full recovery on next cycle + bit-identical forecast match
    from backend.research.prospective_ledger import submit as real_submit

    monkeypatch.setattr("backend.research.prospective_collector.submit", real_submit)
    c_ok = run_collection_cycle(
        trading_db_path=trading_db,
        ledger_path=ledger_db,
        health_path=tmp_path / "research" / "health.json",
        spool_dir=spool_dir,
        spool_health_path=spool_health,
        now_ts=float(decision_close + 2),
        models=synth_models,
    )
    assert c_ok["inserted"] >= 1
    assert c_ok["spool_telemetry"]["spool_events_newly_consumed"] == 1
    assert c_ok["spool_telemetry"]["spool_corrupt_lines"] == 1

    lconn = connect(ledger_db)
    stored = lconn.execute("SELECT * FROM research_predictions WHERE strategy='DAY' AND symbol='XRP'").fetchone()
    lconn.close()
    assert stored is not None
    assert float(stored["predicted_net"]) == pytest.approx(snap_forecast["predicted_net"], abs=0.0)
    assert float(stored["predicted_gross"]) == pytest.approx(snap_forecast["predicted_gross"], abs=0.0)
    assert float(stored["p_converge"]) == pytest.approx(snap_forecast["p_converge"], abs=0.0)
    assert stored["forecast_timing_class"] == "PRE_SUBMISSION_NO_ORDER_YET"


def test_gross_versus_net_outcome_integrity_and_append_only_measurement_correction(tmp_path: Path) -> None:
    trading_db = tmp_path / "trading_gn.db"
    ledger_db = tmp_path / "research" / "ledger_gn.db"
    t0 = (1_796_520_000 // 60) * 60

    with sqlite3.connect(trading_db) as conn:
        conn.execute("CREATE TABLE feature_ohlcv (symbol TEXT, interval TEXT, open REAL, high REAL, low REAL, close REAL, volume REAL, ts TEXT)")
        conn.execute("CREATE TABLE portfolio_engine_ledger (id INTEGER PRIMARY KEY, total_equity REAL, cash_balance REAL)")
        conn.execute("INSERT INTO portfolio_engine_ledger VALUES (1, 980.439121, 980.358179)")
        conn.execute(
            "CREATE TABLE paper_trades ("
            "id INTEGER PRIMARY KEY, trade_id TEXT, order_id TEXT, timestamp TEXT, "
            "symbol TEXT, side TEXT, engine_id TEXT, mode TEXT, quantity REAL, price REAL, "
            "fees_paid REAL, pnl_usd_net REAL, exit_reason TEXT, entry_timestamp TEXT, diagnostics_json TEXT)"
        )
        for m in range(140):
            ep = t0 - (74 - m) * 60
            ts_str = datetime.fromtimestamp(ep, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S.000000")
            spike = m == 74
            b_px = 60_483.29 if spike else (60_047.02 if m <= 73 else 59_910.0)
            x_px = 0.9513 if spike else (0.9473 if m <= 73 else 0.9466)
            for sym, px in (("BTC-USDT", b_px), ("ETH-USDT", 1700.0), ("SOL-USDT", 74.0), ("XRP-USDT", x_px)):
                conn.execute("INSERT INTO feature_ohlcv VALUES (?, '1m', ?, ?, ?, ?, 25.0, ?)", (sym, px, px * 1.001, px * 0.999, px, ts_str))

        decision_close = t0 + 60
        buy_iso = datetime.fromtimestamp(decision_close + 59.751, tz=timezone.utc).isoformat()
        sell_iso = datetime.fromtimestamp(decision_close + 3668.847, tz=timezone.utc).isoformat()
        buy_px = 0.9540354314002829
        sell_px = 0.9466232048107536
        sell_qty = 282.7
        # Intentionally store un-deducted GROSS dollar PnL in pnl_usd_net to verify _match_live_execution repairs it!
        gross_only_usd = (sell_px - buy_px) * sell_qty
        conn.execute(
            "INSERT INTO paper_trades VALUES (1, 'mystic_XRP_buy', '581335716', ?, 'XRP/USDT', 'BUY', 'DAY_V2', 'live', 282.74344, ?, 0.053960244, NULL, NULL, ?, NULL)",
            (buy_iso, buy_px, buy_iso),
        )
        conn.execute(
            "INSERT INTO paper_trades VALUES (2, 'mystic_XRP_sell', '581384785', ?, 'XRP/USDT', 'SELL', 'DAY_V2', 'live', ?, ?, 0.05352207, ?, 'DAY_V2_VERIFIED_HORIZON_EXIT', ?, NULL)",
            (sell_iso, sell_qty, sell_px, gross_only_usd, buy_iso),
        )
        conn.commit()

    run_collection_cycle(
        trading_db_path=trading_db,
        ledger_path=ledger_db,
        health_path=tmp_path / "research" / "h1.json",
        now_ts=float(t0 + 65),
        models={},
    )
    c_res = run_collection_cycle(
        trading_db_path=trading_db,
        ledger_path=ledger_db,
        health_path=tmp_path / "research" / "h1.json",
        now_ts=float(t0 + 3800),
        models={},
    )
    assert c_res["resolved"] >= 1
    assert c_res["net_integrity_ok"] is True

    lconn = connect(ledger_db)
    eff = read_effective_predictions(lconn, resolved_provenance="LIVE_EXECUTED")
    assert len(eff) == 1
    row = eff[0]
    assert float(row["effective_realized_gross"]) == pytest.approx(-0.00776934, abs=1e-6)
    assert float(row["effective_realized_net"]) == pytest.approx(-0.00816786, abs=1e-6)
    assert float(row["effective_realized_net"]) < float(row["effective_realized_gross"])

    # Verify non-invalidating append-only measurement correction overrides effective view while keeping raw immutable
    pid = str(row["prediction_id"])
    record_attribution_correction(
        lconn,
        {
            "prediction_id": pid,
            "correction_type": "GROSS_VS_NET_MEASUREMENT_CORRECTION",
            "invalidates_live_execution": False,
            "effective_execution_provenance": "PROSPECTIVE_ELIGIBLE_AT_DECISION",
            "effective_resolved_provenance": "LIVE_EXECUTED",
            "counterfactual_realized_gross": -0.00776934,
            "counterfactual_realized_net": -0.00816783,
            "counterfactual_hold_min": 60.15159,
            "counterfactual_return_per_dollar_min": -0.00816783 / 60.15159,
            "counterfactual_profit_per_cap_min": (-2.20291048) / (980.439121 * 60.15159),
            "reason": "Exact Binance.US XRP+USDT commission deduction audit.",
        },
    )
    audit = audit_prospective_net_integrity(lconn)
    assert audit["net_integrity_ok"] is True
    eff_after = read_effective_predictions(lconn, resolved_provenance="LIVE_EXECUTED")[0]
    assert float(eff_after["effective_realized_net"]) == pytest.approx(-0.00816783, abs=1e-8)
    lconn.close()


def test_open_engine_positions_asof_zero_age_bound_partial_fills_and_legacy_exits(tmp_path: Path) -> None:
    db = tmp_path / "positions_recon.db"
    now_ep = 1_796_600_000.0
    with sqlite3.connect(db) as conn:
        conn.execute(
            "CREATE TABLE paper_trades ("
            "id INTEGER PRIMARY KEY AUTOINCREMENT, trade_id TEXT, symbol TEXT, side TEXT, "
            "engine_id TEXT, mode TEXT, quantity REAL, price REAL, timestamp TEXT, "
            "entry_timestamp TEXT, exit_reason TEXT)"
        )
        # 1. Legitimately open position 45 DAYS old (must NOT be hidden by any 7-day age bound!)
        ts_45d = datetime.fromtimestamp(now_ep - 45 * 86_400, tz=timezone.utc).isoformat()
        conn.execute(
            "INSERT INTO paper_trades (trade_id, symbol, side, engine_id, mode, quantity, price, timestamp, entry_timestamp) "
            "VALUES ('day_btc_45d', 'BTC/USDT', 'BUY', 'DAY_V2', 'live', 0.005, 60000.0, ?, ?)",
            (ts_45d, ts_45d),
        )
        # 2. Legitimately open position 14 DAYS old with a 50% partial close ($280 -> $140 remaining >= $5)
        ts_14d = datetime.fromtimestamp(now_ep - 14 * 86_400, tz=timezone.utc).isoformat()
        ts_13d = datetime.fromtimestamp(now_ep - 13 * 86_400, tz=timezone.utc).isoformat()
        conn.execute(
            "INSERT INTO paper_trades (trade_id, symbol, side, engine_id, mode, quantity, price, timestamp, entry_timestamp) "
            "VALUES ('day_eth_14d', 'ETH/USDT', 'BUY', 'DAY_V2', 'live', 0.20, 1400.0, ?, ?)",
            (ts_14d, ts_14d),
        )
        conn.execute(
            "INSERT INTO paper_trades (trade_id, symbol, side, engine_id, mode, quantity, price, timestamp, entry_timestamp, exit_reason) "
            "VALUES ('day_eth_partial_sell', 'ETH/USDT', 'SELL', 'DAY_V2', 'live', 0.10, 1420.0, ?, ?, 'PARTIAL_TP')",
            (ts_13d, ts_14d),
        )
        # 3. Position with sub-$5 exchange fee dust remaining (282.74344 bought, 282.7 sold -> 0.04344 XRP = $0.04 < $5 -> CLOSED)
        ts_xrp_b = datetime.fromtimestamp(now_ep - 3 * 86_400, tz=timezone.utc).isoformat()
        ts_xrp_s = datetime.fromtimestamp(now_ep - 3 * 86_400 + 3600, tz=timezone.utc).isoformat()
        conn.execute(
            "INSERT INTO paper_trades (trade_id, symbol, side, engine_id, mode, quantity, price, timestamp, entry_timestamp) "
            "VALUES ('day_xrp_b', 'XRP/USDT', 'BUY', 'DAY_V2', 'live', 282.74344, 0.954, ?, ?)",
            (ts_xrp_b, ts_xrp_b),
        )
        conn.execute(
            "INSERT INTO paper_trades (trade_id, symbol, side, engine_id, mode, quantity, price, timestamp, entry_timestamp, exit_reason) "
            "VALUES ('day_xrp_s', 'XRP/USDT', 'SELL', 'DAY_V2', 'live', 282.7, 0.946, ?, ?, 'DAY_V2_VERIFIED_HORIZON_EXIT')",
            (ts_xrp_s, ts_xrp_b),
        )
        # 4. Cross-engine LEGACY_EXIT_ONLY close + false_human_manual_sell ignore on SCALP_V2
        ts_sol_b = datetime.fromtimestamp(now_ep - 20 * 86_400, tz=timezone.utc).isoformat()
        ts_sol_false = datetime.fromtimestamp(now_ep - 20 * 86_400 + 5, tz=timezone.utc).isoformat()
        ts_sol_leg = datetime.fromtimestamp(now_ep - 19 * 86_400, tz=timezone.utc).isoformat()
        conn.execute(
            "INSERT INTO paper_trades (trade_id, symbol, side, engine_id, mode, quantity, price, timestamp, entry_timestamp) "
            "VALUES ('scalp_sol_b', 'SOL/USDT', 'BUY', 'SCALP_V2', 'live', 3.0, 80.0, ?, ?)",
            (ts_sol_b, ts_sol_b),
        )
        conn.execute(
            "INSERT INTO paper_trades (trade_id, symbol, side, engine_id, mode, quantity, price, timestamp, exit_reason) "
            "VALUES ('human_manual_sell_SOL', 'SOL/USDT', 'SELL', 'LEGACY_DAY_LIVE', 'live', 3.0, 80.0, ?, 'false_human_manual_sell:stale_balance_snapshot')",
            (ts_sol_false,),
        )
        conn.execute(
            "INSERT INTO paper_trades (trade_id, symbol, side, engine_id, mode, quantity, price, timestamp, exit_reason) "
            "VALUES ('legacy_sol_close', 'SOL/USDT', 'SELL', 'LEGACY_EXIT_ONLY', 'live', 3.0, 81.0, ?, 'LEGACY_FLATTEN')",
            (ts_sol_leg,),
        )
        conn.commit()

        day_open = _open_engine_positions_asof(conn, "DAY_V2", now_ep)
        assert day_open["BTC/USDT"] == pytest.approx(300.0)
        assert day_open["ETH/USDT"] == pytest.approx(140.0)
        assert "XRP/USDT" not in day_open

        # Between false_human_manual_sell and LEGACY_EXIT_ONLY, SCALP_V2 SOL/USDT was STILL genuinely open!
        scalp_mid = _open_engine_positions_asof(conn, "SCALP_V2", now_ep - 20 * 86_400 + 60)
        assert scalp_mid["SOL/USDT"] == pytest.approx(240.0)
        # After LEGACY_EXIT_ONLY, SCALP_V2 SOL/USDT is closed!
        scalp_end = _open_engine_positions_asof(conn, "SCALP_V2", now_ep)
        assert "SOL/USDT" not in scalp_end


def test_hot_and_cold_cross_boundary_archival_retrieval_and_reconciled_proposal(tmp_path: Path) -> None:
    deriv_db = tmp_path / "research" / "derivatives_intel.db"
    arch_dir = tmp_path / "research" / "archives"

    conn = connect_derivatives_db(deriv_db)
    conn.close()
    wconn = connect_ws_research_db(deriv_db)
    # Month 1 (2026-11): destined for cold archive; Month 2 (2026-12): stays in hot SQLite
    nov_ep = int(datetime(2026, 11, 30, 23, 55, tzinfo=timezone.utc).timestamp())
    dec_ep = int(datetime(2026, 12, 1, 0, 0, tzinfo=timezone.utc).timestamp())

    for ep in (nov_ep, dec_ep):
        iso_o = datetime.fromtimestamp(ep, tz=timezone.utc).isoformat()
        iso_c = datetime.fromtimestamp(ep + 60, tz=timezone.utc).isoformat()
        iso_f = datetime.fromtimestamp(ep + 62, tz=timezone.utc).isoformat()
        wconn.execute(
            """
            INSERT INTO hyperliquid_ws_bars_1m (
                coin, bar_open_epoch, bar_close_epoch, bar_open_utc, bar_close_utc,
                aggr_buy_ntl, aggr_sell_ntl, trade_count, buy_trade_count, sell_trade_count,
                net_aggr_flow_ntl, trade_flow_imbalance, first_finalized_available_at_utc,
                updated_at_utc, source_coverage
            ) VALUES ('BTC', ?, ?, ?, ?, 100000.0, 40000.0, 25, 15, 10, 60000.0, 0.428571, ?, ?, 'OBSERVED_CONNECTED')
            """,
            (ep, ep + 60, iso_o, iso_c, iso_f, iso_f),
        )
        wconn.execute(
            """
            INSERT INTO hyperliquid_snapshots (
                coin, bucket_epoch, observed_at_utc, first_available_at_utc,
                mark_px, oracle_px, mid_px, funding_rate, open_interest_usd
            ) VALUES ('BTC', ?, ?, ?, 60500.0, 60495.0, 60498.0, 0.0000125, 950000000.0)
            """,
            (ep, iso_f, iso_f),
        )
    wconn.commit()
    wconn.close()

    m_ws = export_cold_archive_partition(derivatives_db_path=deriv_db, archive_dir=arch_dir, month_utc="2026-11")
    m_sn = export_snapshots_cold_archive_partition(derivatives_db_path=deriv_db, archive_dir=arch_dir, month_utc="2026-11")
    assert m_ws["row_count"] == 1 and m_ws["records_deleted_from_hot_db"] == 0
    assert m_sn["row_count"] == 1 and m_sn["records_deleted_from_hot_db"] == 0
    assert verify_cold_archive_partition(archive_dir=arch_dir, month_utc="2026-11")["verified"] is True
    assert verify_snapshots_cold_archive_partition(archive_dir=arch_dir, month_utc="2026-11")["verified"] is True

    # Simulate post-approval hot-tier boundary in this isolated temp test DB by removing Nov from hot SQLite
    with sqlite3.connect(deriv_db) as tconn:
        tconn.execute("DELETE FROM hyperliquid_ws_bars_1m WHERE bar_open_epoch < ?", (dec_ep,))
        tconn.execute("DELETE FROM hyperliquid_snapshots WHERE bucket_epoch < ?", (dec_ep,))
        tconn.commit()

    unified_bars = read_ws_bars_hot_and_cold(
        derivatives_db_path=deriv_db,
        archive_dir=arch_dir,
        coin="BTC",
        start_epoch=nov_ep,
        end_epoch=dec_ep + 60,
    )
    assert [int(b["bar_open_epoch"]) for b in unified_bars] == [nov_ep, dec_ep]

    unified_snaps = read_snapshots_hot_and_cold(
        derivatives_db_path=deriv_db,
        archive_dir=arch_dir,
        coin="BTC",
        start_epoch=nov_ep,
        end_epoch=dec_ep + 300,
    )
    assert [int(s["bucket_epoch"]) for s in unified_snaps] == [nov_ep, dec_ep]

    plan = plan_retention_archive(derivatives_db_path=deriv_db, archive_dir=arch_dir, now_epoch=float(dec_ep + 600))
    prop = plan["projections"]["reconciled_two_tier_proposal"]
    assert prop["within_300mb_soft_budget"] is True
    assert prop["satisfies_90d_research_window_via_hot_plus_cold"] is True
    assert plan["records_deleted"] == 0


@pytest.mark.asyncio
async def test_three_isolated_engine_cycles_day_and_scalp_signal_buy_hold_sell_and_learning(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import backend.services.portfolio_engine as pe_mod
    from backend.services.day_v2.live_exit_evaluator import evaluate_day_v2_exit
    from backend.services.protected_limit_execution import ProtectedPreflightResult
    from backend.services.scalp_v2.exit_evaluator import evaluate_scalp_v2_exit

    async def _local_preflight(
        *,
        symbol: str,
        side: str,
        quantity: float,
        reference_price: float,
        **_kwargs: Any,
    ) -> ProtectedPreflightResult:
        return ProtectedPreflightResult(
            passed=True,
            symbol=symbol,
            side=side,
            best_bid=reference_price * 0.9999,
            best_ask=reference_price * 1.0001,
            spread_pct=0.0002,
            expected_avg_fill=float(reference_price),
            protected_limit_price=float(reference_price),
            price_impact_pct=0.0,
            reference_price=float(reference_price),
            quantity=float(quantity),
            execution_mode="paper_deterministic_test",
            book_age_sec=0.05,
            executable_qty=float(quantity) * 10.0,
        )

    monkeypatch.setenv("TRADING_MODE", "paper")
    monkeypatch.setattr("backend.services.protected_limit_execution.run_protected_preflight", _local_preflight)
    db_path = tmp_path / "isolated_engine_cycles.db"
    ledger_path = tmp_path / "research" / "cycles_ledger.db"
    spool_dir = tmp_path / "research" / "cycles_spool"

    eng = PortfolioEngine(db_path=str(db_path), principal=1000.0, test_mode=True)
    eng.live_trading_enabled = False
    eng._live_execution_enabled = False
    eng._SIGNAL_FETCH_RETRY_BACKOFF_SEC = ()

    async def _local_mark_for_sell(ns: str) -> tuple[float | None, str, float, bool]:
        px = eng._position_mark_prices.get(ns)
        return (float(px) if px is not None else None, "deterministic_test_mark", 0.0, px is not None)

    eng._resolve_fresh_mark_for_sell = _local_mark_for_sell  # type: ignore[method-assign]
    with sqlite3.connect(db_path) as conn:
        conn.execute("CREATE TABLE IF NOT EXISTS feature_ohlcv (symbol TEXT, interval TEXT, open REAL, high REAL, low REAL, close REAL, volume REAL, ts TEXT)")
        conn.commit()

    emitter = DecisionEventEmitter(spool_dir=spool_dir, health_path=None, maxsize=128)
    base_ep = (1_796_700_000 // 60) * 60

    async def _run_all_cycles() -> None:
        await eng.initialize_from_db()
        for cycle in range(3):
            c_t0 = base_ep + cycle * 7200  # 2h spacing (> 1800s cooldown + 60m DAY horizon)
            with sqlite3.connect(db_path) as conn:
                for m in range(75):
                    ep = c_t0 + m * 60
                    ts_iso = datetime.fromtimestamp(ep, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S.000000")
                    wobble = 0.0004 * ((m % 5) - 2)
                    impulse = m >= 60
                    frac = ((m - 59) / 15.0) if impulse else 0.0
                    b_px = 60_000.0 * (1.0 + (0.0090 * frac if impulse else wobble))
                    e_px = 1_700.0 * (1.0 + (0.0010 * frac if impulse else wobble))  # DAY_V2 lead-lag
                    s_px = 75.0 * ((0.9640) if m >= 15 else 1.0 + wobble)  # SCALP_V2 60m capitulation
                    x_px = 0.96 * (1.0 + (0.0090 * frac if impulse else wobble))
                    for sym, px in (("BTC-USDT", b_px), ("ETH-USDT", e_px), ("SOL-USDT", s_px), ("XRP-USDT", x_px)):
                        conn.execute(
                            "INSERT INTO feature_ohlcv VALUES (?, '1m', ?, ?, ?, ?, 35.0, ?)",
                            (sym, px, px * 1.002, px * 0.998, px, ts_iso),
                        )
                conn.commit()

            eval_ts = float(c_t0 + 75 * 60)
            day_sigs = evaluate_day_verified_signals(str(db_path), now_ts=eval_ts)
            scalp_sigs = evaluate_scalp_verified_signals(str(db_path), now_ts=eval_ts)
            d_sig = next(s for s in day_sigs if s.symbol == "ETHUSDT")
            s_sig = next(s for s in scalp_sigs if s.symbol == "SOLUSDT")

            assert is_symbol_on_verified_cooldown(str(db_path), "DAY_V2", "ETHUSDT", now_ts=eval_ts) is False
            assert is_symbol_on_verified_cooldown(str(db_path), "SCALP_V2", "SOLUSDT", now_ts=eval_ts) is False

            emitter.emit_decision_event(
                engine_id="DAY_V2",
                strategy="DAY",
                setup=d_sig.setup,
                symbol=d_sig.symbol,
                signal_bar_open_ts=d_sig.bar_open_ts,
                signal_bar_close_ts=d_sig.bar_close_ts,
                disposition="PROSPECTIVE_ELIGIBLE_AT_DECISION",
                decision_id=f"day_cycle_{cycle}",
                opportunity_id=d_sig.opportunity_id,
                frozen_features=d_sig.frozen_features,
                emitted_epoch=eval_ts + 0.2,
            )
            emitter.emit_decision_event(
                engine_id="SCALP_V2",
                strategy="SCALP_CAP",
                setup=s_sig.setup,
                symbol=s_sig.symbol,
                signal_bar_open_ts=s_sig.bar_open_ts,
                signal_bar_close_ts=s_sig.bar_close_ts,
                disposition="PROSPECTIVE_ELIGIBLE_AT_DECISION",
                decision_id=f"scalp_cycle_{cycle}",
                opportunity_id=s_sig.opportunity_id,
                frozen_features=s_sig.frozen_features,
                emitted_epoch=eval_ts + 0.25,
            )

            eval_iso = datetime.fromtimestamp(eval_ts, tz=timezone.utc).isoformat()
            # Execute DAY_V2 BUY on ETH/USDT and SCALP_V2 BUY on SOL/USDT concurrently
            day_buy = await eng.execute_buy_fifo(
                symbol="ETH/USDT",
                quantity=0.12,
                price=d_sig.close_price,
                stop_price=d_sig.close_price * 0.975,
                atr=max(d_sig.atr_15m, 5.0),
                confidence=0.80,
                bar_timestamp=int(eval_ts),
                explainability=TradeExplainability(
                    trade_id=f"day_t_{cycle}",
                    symbol="ETH/USDT",
                    side="BUY",
                    timestamp=eval_iso,
                    regime="verified_lead_lag",
                ),
                decision_id=f"day_cycle_{cycle}",
                sleeve="DAY_V2",
                entry_authority=ENTRY_AUTHORITY_DAY_V2_CONFIRMED,
                fill_engine_id="DAY_V2",
                fill_opportunity_id=d_sig.opportunity_id,
            )
            scalp_buy = await eng.execute_buy_fifo(
                symbol="SOL/USDT",
                quantity=2.0,
                price=s_sig.close_price,
                stop_price=s_sig.close_price * 0.970,
                atr=max(s_sig.atr_15m, 0.5),
                confidence=0.80,
                bar_timestamp=int(eval_ts),
                explainability=TradeExplainability(
                    trade_id=f"scalp_t_{cycle}",
                    symbol="SOL/USDT",
                    side="BUY",
                    timestamp=eval_iso,
                    regime="verified_alpha",
                ),
                decision_id=f"scalp_cycle_{cycle}",
                sleeve="SCALP_V2",
                entry_authority=ENTRY_AUTHORITY_SCALP_V2_CONFIRMED,
                fill_engine_id="SCALP_V2",
                fill_opportunity_id=s_sig.opportunity_id,
            )
            assert day_buy is not None and scalp_buy is not None
            assert len(eng.open_positions) == 2

            scalp_pos = eng._find_position("SCALP_V2", "SOL/USDT")
            day_pos = eng._find_position("DAY_V2", "ETH/USDT")
            assert scalp_pos is not None and day_pos is not None
            scalp_pos.entry_time = eval_ts
            day_pos.entry_time = eval_ts
            scalp_pos.entry_thesis = s_sig.setup
            scalp_pos.adaptive_decision = {"setup": s_sig.setup, "regime": "verified_alpha"}

            # Hold phase (+5m): verify neither DAY_V2 nor SCALP_V2 exits prematurely
            day_hold = evaluate_day_v2_exit(
                engine_id="DAY_V2",
                entry_price=d_sig.close_price,
                current_price=d_sig.close_price * 1.003,
                bar_low=d_sig.close_price * 0.999,
                structural_anchor=d_sig.close_price * 0.975,
                target_price=d_sig.close_price * 1.015,
                atr_at_entry=max(d_sig.atr_15m, 5.0),
                highest_price=d_sig.close_price * 1.003,
                entry_time=eval_ts,
                estimated_roundtrip_cost=0.00066,
                now=eval_ts + 300.0,
                setup=d_sig.setup,
            )
            scalp_hold = evaluate_scalp_v2_exit(
                position=scalp_pos,
                current_price=s_sig.close_price * 1.004,
                bar_low=s_sig.close_price * 0.999,
                hold_minutes=5.0,
                net_pnl_pct=0.004 - 0.00066,
            )
            assert day_hold is None
            assert scalp_hold is None or scalp_hold.get("action") != "sell"
            assert len(eng.open_positions) == 2

            # Sell phase: verify +30m SCALP_V2 and +60m DAY_V2 horizon exit decisions and execute FIFO sells
            scalp_exit_dec = evaluate_scalp_v2_exit(
                position=scalp_pos,
                current_price=s_sig.close_price * 1.009,
                bar_low=s_sig.close_price * 0.999,
                hold_minutes=30.1,
                net_pnl_pct=0.009 - 0.00066,
            )
            day_exit_dec = evaluate_day_v2_exit(
                engine_id="DAY_V2",
                entry_price=d_sig.close_price,
                current_price=d_sig.close_price * 1.007,
                bar_low=d_sig.close_price * 0.999,
                structural_anchor=d_sig.close_price * 0.975,
                target_price=d_sig.close_price * 1.015,
                atr_at_entry=max(d_sig.atr_15m, 5.0),
                highest_price=d_sig.close_price * 1.007,
                entry_time=eval_ts,
                estimated_roundtrip_cost=0.00066,
                now=eval_ts + 3605.0,
                setup=d_sig.setup,
            )
            assert scalp_exit_dec is not None and scalp_exit_dec["action"] == "sell"
            assert day_exit_dec is not None and day_exit_dec["action"] == "sell"

            eng._position_mark_prices["SOL/USDT"] = s_sig.close_price * 1.009
            scalp_sell = await eng.execute_sell_fifo(
                symbol="SOL/USDT",
                quantity=float(scalp_pos.quantity),
                price=s_sig.close_price * 1.009,
                exit_type=ExitType.TAKE_PROFIT_1,
                exit_trigger="SCALP_V2_VERIFIED_HORIZON_EXIT",
                current_bar=int(eval_ts + 1800),
                force_sell=True,
                engine_id="SCALP_V2",
            )
            eng._position_mark_prices["ETH/USDT"] = d_sig.close_price * 1.007
            day_sell = await eng.execute_sell_fifo(
                symbol="ETH/USDT",
                quantity=float(day_pos.quantity),
                price=d_sig.close_price * 1.007,
                exit_type=ExitType.TAKE_PROFIT_1,
                exit_trigger="DAY_V2_VERIFIED_HORIZON_EXIT",
                current_bar=int(eval_ts + 3600),
                force_sell=True,
                engine_id="DAY_V2",
            )
            assert scalp_sell is not None and day_sell is not None
            assert len(eng.open_positions) == 0

    await _run_all_cycles()
    emitter.flush(timeout_sec=2.0)
    emitter.close()

    with sqlite3.connect(db_path) as conn:
        buys = conn.execute("SELECT engine_id, COUNT(*) FROM paper_trades WHERE side='BUY' GROUP BY engine_id").fetchall()
        sells = conn.execute("SELECT engine_id, COUNT(*), SUM(pnl_usd_net) FROM paper_trades WHERE side='SELL' GROUP BY engine_id").fetchall()
        tlo_cnt = conn.execute("SELECT COUNT(*) FROM trade_learning_outcomes").fetchone()[0]
    assert dict(buys) == {"DAY_V2": 3, "SCALP_V2": 3}
    sell_map = {r[0]: (r[1], r[2]) for r in sells}
    assert sell_map["DAY_V2"][0] == 3 and sell_map["DAY_V2"][1] > 0.0
    assert sell_map["SCALP_V2"][0] == 3 and sell_map["SCALP_V2"][1] > 0.0
    assert tlo_cnt == 6
    assert eng.cash_balance > 1000.0

    # Prospective collector recovers all 6 emitted decisions from spool via frozen_features
    c_summary = run_collection_cycle(
        trading_db_path=db_path,
        ledger_path=ledger_path,
        health_path=tmp_path / "research" / "cycles_health.json",
        spool_dir=spool_dir,
        now_ts=float(base_ep + 3 * 7200 + 75 * 60 + 10),
        recent_scan_bars=1,
        models={},
    )
    assert c_summary["inserted"] == 6
    assert c_summary["spool_telemetry"]["spool_events_newly_consumed"] == 6
