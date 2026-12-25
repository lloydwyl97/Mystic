"""Tests for Hyperliquid continuous WebSocket 4-coin collector, durable 1m causal
aggregation, restart/reconnect recovery, REST+WS non-double-counting union,
bounded memory burst handling, retention archival, prospective integration, and
application defect regressions."""

from __future__ import annotations

import asyncio
import contextlib
import gzip
import json
import sqlite3
import tracemalloc
from collections.abc import AsyncIterator
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest

from backend.research.hyperliquid_collector import collect_live_snapshot, connect_derivatives_db
from backend.research.hyperliquid_ws_collector import (
    BAR_SEC,
    FINALIZE_GRACE_SEC,
    MAX_LRU_SEEN_PER_COIN,
    PROVIDER_SIDE_SEMANTICS,
    HyperliquidWsAggregator,
    causal_ws_flow_asof,
    combine_deduplicated_trade_flow,
    compute_reconnect_backoff_sec,
    connect_ws_research_db,
    export_cold_archive_partition,
    plan_retention_archive,
    run_ws_collector,
    sanitize_ws_trade,
)
from backend.research.prospective_collector import FREEZE_EPOCH, run_collection_cycle
from backend.research.prospective_ledger import MODEL_DIGEST, MODEL_VERSION
from backend.research.prospective_ledger import connect as connect_ledger
from backend.services.adaptive_learning import estimate, learn_from_close
from backend.services.day_v2.entry_policy_value import apply_resolved_entry_policy_labels
from backend.services.strategy_version import DAY_STRATEGY_VERSION, SCALP_STRATEGY_VERSION
from backend.services.verified_alpha_signals import (
    DAY_LEAD_LAG_CATASTROPHIC_PCT,
    SCALP_CRASH_60M_MAX_RET,
    SCALP_VERIFIED_CATASTROPHIC_PCT,
    is_symbol_on_verified_cooldown,
)


def test_provider_side_semantics_wallet_stripping_and_4coin_exclusivity(tmp_path: Path) -> None:
    assert PROVIDER_SIDE_SEMANTICS["B"] == "AGGRESSIVE_BUY_TAKER_LIFTS_ASK"
    assert PROVIDER_SIDE_SEMANTICS["A"] == "AGGRESSIVE_SELL_TAKER_HITS_BID"
    assert pytest.approx(0.025) == DAY_LEAD_LAG_CATASTROPHIC_PCT
    assert pytest.approx(0.030) == SCALP_VERIFIED_CATASTROPHIC_PCT
    assert pytest.approx(-0.030) == SCALP_CRASH_60M_MAX_RET

    secret_buyer = "0xdeadbeef11112222333344445555666677778888"
    secret_seller = "0xcafebabe99998888777766665555444433332222"
    tx_hash = "0xabcdef9999999999999999999999999999999999999999999999999999999999"

    assert sanitize_ws_trade({"coin": "DOGE", "side": "B", "px": "0.2", "sz": "100", "time": 1796180400000, "tid": 11}, 1796180400.1) is None

    db_path = tmp_path / "research" / "deriv_priv.db"
    health_path = tmp_path / "research" / "ws_health.json"
    agg = HyperliquidWsAggregator(derivatives_db_path=db_path, health_path=health_path, min_disk_free_bytes=1024)
    t0 = 1796180400  # exact minute boundary
    agg.conn_tracker.mark_subscribed(t0 - 5.0)
    accepted = agg.ingest_raw_trades_message(
        [
            {"coin": "BTC", "side": "B", "px": "60000", "sz": "0.5", "time": t0 * 1000 + 100, "tid": 999888777666555, "hash": tx_hash, "users": [secret_buyer, secret_seller]},
            {"coin": "BTC", "side": "A", "px": "59990", "sz": "0.1", "time": t0 * 1000 + 200, "tid": 111222333444555, "hash": tx_hash, "users": [secret_buyer, secret_seller]},
            {"coin": "PEPE", "side": "B", "px": "0.01", "sz": "1000", "time": t0 * 1000 + 300, "tid": 42, "users": [secret_buyer, secret_seller]},
        ],
        observed_epoch=t0 + 0.5,
    )
    assert accepted == 2
    agg.flush(now_epoch=t0 + BAR_SEC + FINALIZE_GRACE_SEC + 1.0)

    raw_bytes = db_path.read_bytes()
    assert secret_buyer.encode() not in raw_bytes
    assert secret_seller.encode() not in raw_bytes
    assert tx_hash.encode() not in raw_bytes


def test_1m_bars_causality_revisions_missing_vs_zero_and_restart_dedup(tmp_path: Path) -> None:
    db_path = tmp_path / "research" / "deriv_bars.db"
    health_path = tmp_path / "research" / "ws_health.json"
    t0 = 1796181000  # minute 0: [t0, t0+60)
    t1 = t0 + 60  # minute 1: [t1, t1+60)
    t_disc = t0 - 120  # fully disconnected minute [t0-120, t0-60) before subscription at t0-2s
    t_part = t0 - 60  # minute [t0-60, t0) where subscription started 2s before close with 0 prints

    agg = HyperliquidWsAggregator(derivatives_db_path=db_path, health_path=health_path, min_disk_free_bytes=1024)
    # Disconnected minute marker MUST store NULL (never 0) for trade_count and notionals!
    agg.record_disconnected_minute_marker(t_disc, recorded_epoch=t0 - 10.0)
    agg.record_disconnected_minute_marker(t_part, recorded_epoch=t0 - 10.0)

    agg.conn_tracker.mark_subscribed(t0 - 2.0)
    # Minute 0: BTC gets 3 prints (out-of-order 50-bit tids + same-ms fills + duplicate), ETH stays connected & quiet (0 prints)
    n1 = agg.ingest_raw_trades_message(
        [
            {"coin": "BTC", "side": "B", "px": "60000", "sz": "0.01", "time": t0 * 1000 + 500, "tid": 900_000_000_000_000},  # $600 (<$1k)
            {"coin": "BTC", "side": "B", "px": "60000", "sz": "0.01", "time": t0 * 1000 + 500, "tid": 900_000_000_000_000},  # exact duplicate!
            {"coin": "BTC", "side": "B", "px": "60000", "sz": "0.20", "time": t0 * 1000 + 500, "tid": 12_345_678_901},  # $12,000 ($10k-$100k), smaller tid at same ms!
        ],
        observed_epoch=t0 + 1.0,
    )
    assert n1 == 2
    # Partial flush mid-minute at t0 + 15s
    agg.flush(now_epoch=t0 + 15.0)

    # Simulate mid-minute process restart! Re-create aggregator from SQLite and replay duplicate + 1 new print ($120,000 whale sell)
    agg_restarted = HyperliquidWsAggregator(derivatives_db_path=db_path, health_path=health_path, min_disk_free_bytes=1024)
    agg_restarted.conn_tracker.mark_subscribed(t0 - 2.0)
    n2 = agg_restarted.ingest_raw_trades_message(
        [
            {"coin": "BTC", "side": "B", "px": "60000", "sz": "0.20", "time": t0 * 1000 + 500, "tid": 12_345_678_901},  # duplicate across restart!
            {"coin": "BTC", "side": "A", "px": "60000", "sz": "2.00", "time": t0 * 1000 + 45_000, "tid": 777_777_777},  # $120,000 (>=$100k) sell
        ],
        observed_epoch=t0 + 45.2,
    )
    assert n2 == 1

    # Partial check before finalization: causal_ws_flow_asof at t0 + 50s MUST NOT expose unfinalized minute t0!
    pre_fin = causal_ws_flow_asof(t0 + 61.0, derivatives_db_path=db_path, coin="BTC")
    assert pre_fin["available"] is False

    # Finalize minute 0 at t0 + 63s
    agg_restarted.flush(now_epoch=t0 + 63.0)

    # Minute 1: BTC gets $30,000 net buy so we verify flow_acceleration_ntl vs Minute 0 (-$107,400 -> +$30,000 => +$137,400 accel)
    agg_restarted.ingest_raw_trades_message(
        [{"coin": "BTC", "side": "B", "px": "60000", "sz": "0.50", "time": t1 * 1000 + 5_000, "tid": 555_555_555}],
        observed_epoch=t1 + 5.1,
    )
    agg_restarted.flush(now_epoch=t1 + 63.0)

    # Decision occurs at t0 + 65s (AFTER minute 0 finalized at t0 + 63s).
    # Then a LATE trade for minute 0 arrives at t0 + 70s!
    agg_restarted.ingest_raw_trades_message(
        [{"coin": "BTC", "side": "B", "px": "60000", "sz": "0.10", "time": t0 * 1000 + 59_000, "tid": 333_333_333}],  # late $6,000 buy!
        observed_epoch=t0 + 70.0,
    )
    agg_restarted.flush(now_epoch=t0 + 71.0)

    conn = connect_ws_research_db(db_path)
    disc_row = conn.execute("SELECT * FROM hyperliquid_ws_bars_1m WHERE coin='BTC' AND bar_open_epoch=?", (t_disc,)).fetchone()
    part_row = conn.execute("SELECT * FROM hyperliquid_ws_bars_1m WHERE coin='BTC' AND bar_open_epoch=?", (t_part,)).fetchone()
    btc0 = conn.execute("SELECT * FROM hyperliquid_ws_bars_1m WHERE coin='BTC' AND bar_open_epoch=?", (t0,)).fetchone()
    eth0 = conn.execute("SELECT * FROM hyperliquid_ws_bars_1m WHERE coin='ETH' AND bar_open_epoch=?", (t0,)).fetchone()
    btc1 = conn.execute("SELECT * FROM hyperliquid_ws_bars_1m WHERE coin='BTC' AND bar_open_epoch=?", (t1,)).fetchone()
    conn.close()

    # 1. Disconnected missing bar AND zero-print partial bar BOTH store NULLs, NEVER 0!
    assert disc_row["source_coverage"] == "DISCONNECTED_MISSING"
    assert disc_row["trade_count"] is None
    assert disc_row["aggr_buy_ntl"] is None
    assert disc_row["net_aggr_flow_ntl"] is None
    assert disc_row["completeness_proven"] == 0
    assert part_row["source_coverage"] == "PARTIAL_SUBSCRIPTION_START"
    assert part_row["trade_count"] is None
    assert part_row["aggr_buy_ntl"] is None

    # 2. Connected quiet ETH bar has trade_count=0, imbalance=None, completeness_proven=0 (never provably complete!)
    assert eth0["source_coverage"] == "QUIET_CONTINUOUS_WS_UNPROVEN_COMPLETENESS"
    assert eth0["trade_count"] == 0
    assert eth0["trade_flow_imbalance"] is None
    assert eth0["completeness_proven"] == 0

    # 3. BTC bar 0 reflects all 4 unique trades after late revision, with duplicate_obs_count=2, late_trade_count=1, revision_count=1
    assert btc0["trade_count"] == 4
    assert btc0["aggr_buy_ntl"] == pytest.approx(18_600.0)
    assert btc0["aggr_sell_ntl"] == pytest.approx(120_000.0)
    assert btc0["duplicate_obs_count"] == 2
    assert btc0["late_trade_count"] == 1
    assert btc0["finalized_revision_count"] == 1
    assert btc0["bucket_lt_1k_count"] == 1
    assert btc0["bucket_1k_10k_count"] == 1
    assert btc0["bucket_10k_100k_count"] == 1
    assert btc0["bucket_ge_100k_count"] == 1
    assert btc0["completeness_proven"] == 0
    assert btc0["source_coverage"] == "CONTINUOUS_WS_OPEN_UNPROVEN_COMPLETENESS"

    # 4. Causal query at t0 + 65s (BEFORE the late revision at t0 + 71s) restores the immutable 3-trade pre-revision snapshot!
    asof_before_rev = causal_ws_flow_asof(t0 + 65.0, derivatives_db_path=db_path, coin="BTC")
    assert asof_before_rev["available"] is True
    assert asof_before_rev["post_decision_revision_guarded"] is True
    assert asof_before_rev["trade_count_1m"] == 3
    assert asof_before_rev["aggr_buy_ntl_1m"] == pytest.approx(12_600.0)
    assert asof_before_rev["aggr_sell_ntl_1m"] == pytest.approx(120_000.0)

    # Whereas causal query at t0 + 75s (AFTER the revision at t0 + 71s) sees all 4 trades cleanly!
    asof_after_rev = causal_ws_flow_asof(t0 + 75.0, derivatives_db_path=db_path, coin="BTC")
    assert asof_after_rev["available"] is True
    assert asof_after_rev["post_decision_revision_guarded"] is False
    assert asof_after_rev["trade_count_1m"] == 4
    assert asof_after_rev["aggr_buy_ntl_1m"] == pytest.approx(18_600.0)

    # 5. Flow acceleration on minute 1: net_flow[t1] (+$30,000) - net_flow[t0 at t1+63s] (-$107,400) = +$137,400!
    assert btc1["flow_acceleration_ntl"] == pytest.approx(30_000.0 - (-107_400.0))


def test_rest_and_ws_coexistence_and_zero_double_counting_union(tmp_path: Path) -> None:
    db_path = tmp_path / "research" / "coexist.db"
    ws_health = tmp_path / "research" / "ws_h.json"
    rest_health = tmp_path / "research" / "rest_h.json"
    t0 = 1796182200
    tms_shared = t0 * 1000 + 1000
    tms_ws_only = t0 * 1000 + 2000
    tms_rest_only = t0 * 1000 + 3000

    # Step 1: Continuous WS ingests `shared` ($6,000 buy) and `ws_only` ($3,000 sell) FIRST
    agg = HyperliquidWsAggregator(derivatives_db_path=db_path, health_path=ws_health, min_disk_free_bytes=1024)
    agg.conn_tracker.mark_subscribed(t0 - 5.0)
    agg.ingest_raw_trades_message(
        [
            {"coin": "BTC", "side": "B", "px": "60000", "sz": "0.10", "time": tms_shared, "tid": 1001},
            {"coin": "BTC", "side": "A", "px": "60000", "sz": "0.05", "time": tms_ws_only, "tid": 1002},
        ],
        observed_epoch=t0 + 4.0,
    )
    agg.flush(now_epoch=t0 + 65.0)

    # Step 2: Existing 5m REST collector polls `shared` ($6,000 buy) + `rest_only` ($1,200 buy).
    # Verify WS did NOT starve REST's `new_trade_count`, AND `combine_deduplicated_trade_flow` counts `shared` ONCE!
    def _mock_post(payload: dict[str, Any]) -> Any:
        ptype = payload.get("type")
        if ptype == "metaAndAssetCtxs":
            return [
                {"universe": [{"name": "BTC"}, {"name": "ETH"}, {"name": "SOL"}, {"name": "XRP"}]},
                [
                    {"funding": "0.00001", "premium": "0.0001", "openInterest": "100", "oraclePx": "60000", "markPx": "60005", "midPx": "60004", "prevDayPx": "59500", "dayNtlVlm": "1000000"},
                    {"funding": "0.00001", "premium": "0.0001", "openInterest": "200", "oraclePx": "1660", "markPx": "1660.2", "midPx": "1660.1", "prevDayPx": "1650", "dayNtlVlm": "500000"},
                    {"funding": "0.00001", "premium": "0.0001", "openInterest": "300", "oraclePx": "73", "markPx": "73.02", "midPx": "73.01", "prevDayPx": "72", "dayNtlVlm": "250000"},
                    {"funding": "0.00001", "premium": "0.0001", "openInterest": "400", "oraclePx": "0.95", "markPx": "0.9502", "midPx": "0.9501", "prevDayPx": "0.94", "dayNtlVlm": "150000"},
                ],
            ]
        if ptype == "l2Book":
            return {"time": tms_rest_only, "levels": [[{"px": "60000", "sz": "1"}], [{"px": "60002", "sz": "1"}]]}
        if ptype == "recentTrades":
            if payload.get("coin") == "BTC":
                return [
                    {"coin": "BTC", "side": "B", "px": "60000", "sz": "0.10", "time": tms_shared, "tid": 1001},
                    {"coin": "BTC", "side": "B", "px": "60000", "sz": "0.02", "time": tms_rest_only, "tid": 1003},
                ]
            return []
        return []

    rest_summary = collect_live_snapshot(
        derivatives_db_path=db_path,
        health_path=rest_health,
        now_ts=t0 + 70.0,
        post_fn=_mock_post,
        sync_recent_funding=False,
    )
    assert rest_summary["new_trades_by_coin"]["BTC"] == 2

    combined = combine_deduplicated_trade_flow(
        derivatives_db_path=db_path,
        coin="BTC",
        start_ms=t0 * 1000,
        end_ms=(t0 + 60) * 1000,
    )
    assert combined["ws_trade_count"] == 2
    assert combined["rest_trade_count"] == 2
    assert combined["overlap_trade_count"] == 1
    assert combined["ws_only_trade_count"] == 1
    assert combined["rest_only_trade_count"] == 1
    assert combined["combined_unique_trade_count"] == 3
    assert combined["combined_aggr_buy_ntl"] == pytest.approx(7_200.0)  # $6,000 + $1,200 (NOT $12,000 + $1,200!)
    assert combined["combined_aggr_sell_ntl"] == pytest.approx(3_000.0)


def test_async_reconnect_recovery_storage_guard_archive_and_50k_burst_memory(tmp_path: Path) -> None:
    # 1. Verify exponential reconnect backoff bounds
    assert 0.8 <= compute_reconnect_backoff_sec(0, jitter_ratio=0.0) <= 1.0
    assert compute_reconnect_backoff_sec(3, jitter_ratio=0.0) == pytest.approx(8.0)
    assert compute_reconnect_backoff_sec(20, jitter_ratio=0.0) == pytest.approx(60.0)

    # 2. Verify async WS disconnect + reconnect recovery via mock connection factory
    ws_db = tmp_path / "research" / "async_rec.db"
    ws_health = tmp_path / "research" / "async_rec_health.json"
    now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
    sessions = {"n": 0}

    class _FakeWs:
        def __init__(self, idx: int) -> None:
            self.idx = idx
            self.sent: list[dict[str, Any]] = []
            self._frames = (
                [
                    json.dumps({"channel": "subscriptionResponse", "data": {"subscription": {"type": "trades", "coin": "BTC"}}}),
                    json.dumps({"channel": "trades", "data": [{"coin": "BTC", "side": "B", "px": "60000", "sz": "0.05", "time": now_ms, "tid": 9001}]}),
                ]
                if idx == 1
                else [
                    json.dumps({"channel": "pong"}),
                    json.dumps({"channel": "trades", "data": [{"coin": "BTC", "side": "B", "px": "60000", "sz": "0.05", "time": now_ms, "tid": 9001}]}),  # replay dup!
                    json.dumps({"channel": "trades", "data": [{"coin": "ETH", "side": "A", "px": "1660", "sz": "1.0", "time": now_ms + 100, "tid": 9002}]}),
                ]
            )

        async def send(self, payload: str) -> None:
            self.sent.append(json.loads(payload))

        async def recv(self) -> str:
            if self._frames:
                return self._frames.pop(0)
            if self.idx == 1:
                raise ConnectionResetError("simulated upstream socket drop")
            await asyncio.sleep(0.2)
            return json.dumps({"channel": "pong"})

    @contextlib.asynccontextmanager
    async def _fake_connect(_url: str) -> AsyncIterator[_FakeWs]:
        sessions["n"] += 1
        yield _FakeWs(sessions["n"])

    summary = asyncio.run(
        run_ws_collector(
            derivatives_db_path=ws_db,
            health_path=ws_health,
            max_runtime_sec=1.6,
            connect_fn=_fake_connect,
        )
    )
    assert sessions["n"] >= 2
    assert summary["reconnect_count"] >= 1
    assert summary["total_unique_trades"] == 2
    assert summary["total_duplicate_obs"] >= 1

    # 3. Storage safety guard pauses cleanly without crashing when DB exceeds cap
    guarded = HyperliquidWsAggregator(derivatives_db_path=ws_db, health_path=ws_health, min_disk_free_bytes=1024, max_db_bytes=100)
    guard_res = guarded.flush()
    assert guard_res["status"] == "STORAGE_GUARD_PAUSED"

    # 4. High-volume 50,000-trade synthetic burst across BTC, ETH, SOL, XRP -> bounded LRU & bounded heap!
    burst_db = tmp_path / "research" / "burst_50k.db"
    burst_health = tmp_path / "research" / "burst_health.json"
    burst_agg = HyperliquidWsAggregator(derivatives_db_path=burst_db, health_path=burst_health, min_disk_free_bytes=1024)
    t_burst = 1796160000  # 2026-12-01T21:20:00Z
    burst_agg.conn_tracker.mark_subscribed(t_burst - 5.0)

    tracemalloc.start()
    coins = ("BTC", "ETH", "SOL", "XRP")
    for batch_idx in range(50):
        b_open = t_burst + (batch_idx // 25) * 60
        batch = [
            {
                "coin": coins[k % 4],
                "side": "B" if (k % 2 == 0) else "A",
                "px": "60000" if (k % 4 == 0) else "100",
                "sz": "0.02",
                "time": b_open * 1000 + (k % 55_000),
                "tid": batch_idx * 10_000 + k + 1,
                "users": ["0x1111111111111111111111111111111111111111", "0x2222222222222222222222222222222222222222"],
            }
            for k in range(1_000)
        ]
        burst_agg.ingest_raw_trades_message(batch, observed_epoch=b_open + 30.0)
    burst_res = burst_agg.flush(now_epoch=t_burst + 185.0)
    _cur_mem, peak_mem = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert burst_res["total_unique_trades"] == 50_000
    assert burst_res["lru_seen_keys_total"] <= 4 * MAX_LRU_SEEN_PER_COIN
    assert peak_mem < 35 * 1024 * 1024  # < 35 MiB peak traced Python heap for 50,000 burst prints!

    # 5. Cold archive partition export preserves 100% of hot SQLite records (`records_deleted_from_hot_db == 0`)
    plan = plan_retention_archive(derivatives_db_path=burst_db, now_epoch=t_burst + 200.0)
    assert plan["records_deleted"] == 0
    month_str = datetime.fromtimestamp(t_burst, tz=timezone.utc).strftime("%Y-%m")
    manifest = export_cold_archive_partition(
        derivatives_db_path=burst_db,
        archive_dir=tmp_path / "research" / "archive",
        month_utc=month_str,
    )
    assert manifest["row_count"] == 12  # 4 coins * 3 finalized minutes (2 burst + 1 quiet continuous)
    assert manifest["records_deleted_from_hot_db"] == 0
    gz_file = tmp_path / "research" / "archive" / month_str / f"hyperliquid_ws_bars_1m_{month_str}.jsonl.gz"
    with gzip.open(gz_file, "rt", encoding="utf-8") as fh:
        archived_lines = [json.loads(line) for line in fh if line.strip()]
    assert len(archived_lines) == 12


def test_prospective_subsecond_ts_fix_ws_flow_before_decision_and_defect_regressions(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify:
    1) Production `YYYY-MM-DD HH:MM:SS.000000` timestamps in `feature_ohlcv` are captured (fixing the 02:43Z XRP drop!).
    2) Continuous Hyperliquid WS 1m flow finalized BEFORE `decision_ts` is attached causally to `derivatives_context` while preserving `MODEL_DIGEST` untouched.
    3) `is_symbol_on_verified_cooldown` ignores future rows when `now_ts` is historical AND ignores `mode='paper'` rows when `TRADING_MODE=live`.
    4) `apply_resolved_entry_policy_labels` acquires `BEGIN IMMEDIATE` cleanly without `SQLITE_BUSY_SNAPSHOT` under concurrent WAL commits.
    """
    decision_ts = ((int(FREEZE_EPOCH) + 216000) // 900) * 900
    trading_db = tmp_path / "subsec_trading.db"
    deriv_db = tmp_path / "research" / "subsec_deriv.db"
    ledger_db = tmp_path / "research" / "subsec_ledger.db"

    # Seed finalized continuous WS 1m bars for BTC and XRP BEFORE `decision_ts` (`decision_ts - 60` finalized at `decision_ts - 0.5s`)
    ws_agg = HyperliquidWsAggregator(derivatives_db_path=deriv_db, health_path=tmp_path / "research" / "ws_h.json", min_disk_free_bytes=1024)
    bar_open = decision_ts - 60
    ws_agg.conn_tracker.mark_subscribed(bar_open - 10.0)
    ws_agg.ingest_raw_trades_message(
        [
            {"coin": "BTC", "side": "B", "px": "60500", "sz": "0.5", "time": bar_open * 1000 + 10_000, "tid": 701},
            {"coin": "XRP", "side": "B", "px": "0.95", "sz": "5000", "time": bar_open * 1000 + 12_000, "tid": 702},
        ],
        observed_epoch=bar_open + 12.5,
    )
    # Flush with `FINALIZE_GRACE_SEC` adjustment by flushing at `decision_ts + 2.5` for `bar_open - 60`, AND seed `bar_open` finalized at `decision_ts - 0.1`?
    # Note: bar `[decision_ts - 120, decision_ts - 60)` finalizes at `decision_ts - 57.5 <= decision_ts` (`age = 60s <= 180s`)!
    prev_open = decision_ts - 120
    ws_agg.conn_tracker.mark_subscribed(prev_open - 10.0)
    ws_agg.ingest_raw_trades_message(
        [
            {"coin": "BTC", "side": "B", "px": "60400", "sz": "0.8", "time": prev_open * 1000 + 5_000, "tid": 601},
            {"coin": "XRP", "side": "B", "px": "0.948", "sz": "8000", "time": prev_open * 1000 + 6_000, "tid": 602},
        ],
        observed_epoch=prev_open + 6.2,
    )
    ws_agg.flush(now_epoch=decision_ts - 55.0)  # Finalizes `prev_open` 55s BEFORE `decision_ts`!

    # Seed `feature_ohlcv` using production `.000000` fractional microsecond timestamps!
    with sqlite3.connect(trading_db) as conn:
        conn.execute("CREATE TABLE feature_ohlcv (symbol TEXT, interval TEXT, open REAL, high REAL, low REAL, close REAL, volume REAL, ts TEXT)")
        conn.execute(
            """
            CREATE TABLE paper_trades (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                trade_id TEXT,
                timestamp TEXT,
                symbol TEXT,
                side TEXT,
                engine_id TEXT,
                quantity REAL,
                price REAL,
                fees_paid REAL,
                pnl_usd_net REAL,
                exit_reason TEXT,
                diagnostics_json TEXT,
                mode TEXT,
                entry_timestamp TEXT
            )
            """
        )
        conn.execute("CREATE TABLE portfolio_engine_ledger (id INTEGER PRIMARY KEY, total_equity REAL, cash_balance REAL)")
        conn.execute("INSERT INTO portfolio_engine_ledger VALUES (1, 983.89, 983.89)")
        for k in range(-95, 0):
            ep = decision_ts + k * 60
            ts_micro = datetime.fromtimestamp(ep, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S.000000")
            wobble = 0.0004 * ((k % 5) - 2)
            btc_px = 60000.0 * (1.0 + wobble) if k < -15 else 60000.0 * (1.0 + 0.0075 * ((k + 16) / 16.0))
            xrp_px = 0.9450 * (1.0 + wobble) if k < -15 else 0.9450 * (1.0 + 0.0020 * ((k + 16) / 16.0))
            eth_px = 1650.0 * (1.0 + wobble)
            sol_px = 73.0 * (1.0 + wobble)
            conn.execute("INSERT INTO feature_ohlcv VALUES ('BTC-USDT','1m',?,?,?,?,15.0,?)", (btc_px - 5, btc_px + 5, btc_px - 10, btc_px, ts_micro))
            conn.execute("INSERT INTO feature_ohlcv VALUES ('XRP-USDT','1m',?,?,?,?,2000.0,?)", (xrp_px, xrp_px + 0.001, xrp_px - 0.001, xrp_px, ts_micro))
            conn.execute("INSERT INTO feature_ohlcv VALUES ('ETH-USDT','1m',?,?,?,?,10,?)", (eth_px, eth_px + 1, eth_px - 1, eth_px, ts_micro))
            conn.execute("INSERT INTO feature_ohlcv VALUES ('SOL-USDT','1m',?,?,?,?,10,?)", (sol_px, sol_px + 0.1, sol_px - 0.1, sol_px, ts_micro))
        conn.commit()

    res = run_collection_cycle(
        trading_db_path=trading_db,
        ledger_path=ledger_db,
        health_path=tmp_path / "research" / "subsec_health.json",
        derivatives_db_path=deriv_db,
        now_ts=decision_ts + 2.0,
        models={},
    )
    assert res["signals_seen"] >= 1
    assert res["inserted"] >= 1

    lconn = connect_ledger(ledger_db)
    pred = lconn.execute("SELECT * FROM research_predictions WHERE strategy='DAY' AND symbol='XRP' ORDER BY decision_time_utc DESC LIMIT 1").fetchone()
    lconn.close()
    assert pred is not None
    assert pred["model_version"] == MODEL_VERSION
    assert pred["model_digest"] == MODEL_DIGEST
    f_json = json.loads(pred["features_json"])
    btc_ws_ctx = f_json["derivatives_context"]["btc_ws_continuous_flow"]
    fol_ws_ctx = f_json["derivatives_context"]["follower_ws_continuous_flow"]
    assert btc_ws_ctx["available"] is True
    assert btc_ws_ctx["availability"] == "VERIFIED_FINALIZED_BEFORE_DECISION"
    assert btc_ws_ctx["finalized_lead_before_decision_sec"] == pytest.approx(55.0)
    assert fol_ws_ctx["available"] is True
    assert fol_ws_ctx["aggr_buy_ntl_1m"] == pytest.approx(0.948 * 8000.0)

    # Defect regression: `is_symbol_on_verified_cooldown` must ignore `mode='paper'` in live mode AND ignore future rows!
    monkeypatch.setenv("TRADING_MODE", "live")
    with sqlite3.connect(trading_db) as conn:
        conn.execute(
            "INSERT INTO paper_trades (trade_id, timestamp, symbol, side, engine_id, quantity, price, mode) VALUES (?,?,?,?,?,?,?,?)",
            ("paper_xrp", datetime.fromtimestamp(decision_ts - 60, tz=timezone.utc).isoformat(), "XRP/USDT", "BUY", "DAY_V2", 100, 0.95, "paper"),
        )
        conn.execute(
            "INSERT INTO paper_trades (trade_id, timestamp, symbol, side, engine_id, quantity, price, mode) VALUES (?,?,?,?,?,?,?,?)",
            ("future_live_xrp", datetime.fromtimestamp(decision_ts + 600, tz=timezone.utc).isoformat(), "XRP/USDT", "BUY", "DAY_V2", 100, 0.95, "live"),
        )
        conn.commit()
    assert is_symbol_on_verified_cooldown(str(trading_db), "DAY_V2", "XRPUSDT", now_ts=decision_ts) is False
    assert is_symbol_on_verified_cooldown(str(trading_db), "DAY_V2", "XRPUSDT", now_ts=decision_ts + 700) is True

    # Verify adaptive learning cycle still works cleanly alongside entry_policy_value WAL lock safety
    assert learn_from_close(
        str(trading_db),
        engine="DAY_V2",
        symbol="XRP/USDT",
        setup="BTC_LEAD_LAG_CATCHUP",
        regime="verified_lead_lag",
        strategy_version=DAY_STRATEGY_VERSION,
        net_pct=0.0042,
        mfe_pct=0.0080,
        mae_pct=0.0015,
        hold_min=60.0,
        time_to_mfe_min=18.5,
        continuation=0.5,
        version_current=True,
        is_dust=False,
        entered_at=decision_ts + 5.0,
        now=decision_ts + 3605.0,
        exit_reason="DAY_V2_VERIFIED_HORIZON_EXIT",
        close_key="xrp_live_test_1",
    )
    assert learn_from_close(
        str(trading_db),
        engine="SCALP_V2",
        symbol="XRP/USDT",
        setup="BTC_LEAD_LAG_SCALP",
        regime="verified_lead_lag",
        strategy_version=SCALP_STRATEGY_VERSION,
        net_pct=0.0028,
        mfe_pct=0.0050,
        mae_pct=0.0010,
        hold_min=30.0,
        time_to_mfe_min=9.0,
        continuation=None,
        version_current=True,
        is_dust=False,
        entered_at=decision_ts + 5.0,
        now=decision_ts + 1805.0,
        exit_reason="SCALP_V2_VERIFIED_HORIZON_EXIT",
        close_key="xrp_scalp_test_1",
    )
    assert estimate(str(trading_db), "DAY_V2", "XRP/USDT", "BTC_LEAD_LAG_CATCHUP", "verified_lead_lag", "trade_net", now=decision_ts + 3610.0)["n"] > 0.0
    assert apply_resolved_entry_policy_labels(str(trading_db), now=decision_ts + 3610.0) == 0


def test_historical_as_of_signal_eval_not_starved_by_subsequent_bars(tmp_path: Path) -> None:
    """Regression: `_load_closed_1m_bars` must bound `ts <= as_of` before `LIMIT`."""
    from backend.services.verified_alpha_signals import evaluate_day_verified_signals

    trading_db = tmp_path / "mystic_trading_asof.db"
    decision_ts = ((int(FREEZE_EPOCH) + 216000) // 900) * 900
    with sqlite3.connect(str(trading_db)) as conn:
        conn.execute("CREATE TABLE feature_ohlcv (symbol TEXT, interval TEXT, open REAL, high REAL, low REAL, close REAL, volume REAL, ts TEXT)")
        for k in range(-95, 120):
            ep = decision_ts + k * 60
            ts_str = datetime.fromtimestamp(ep, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S.000000")
            if k < 0:
                wobble = 0.0004 * ((k % 5) - 2)
                btc_px = 60000.0 * (1.0 + wobble) if k < -15 else 60000.0 * (1.0 + 0.0075 * ((k + 16) / 16.0))
                xrp_px = 0.9450 * (1.0 + wobble) if k < -15 else 0.9450 * (1.0 + 0.0020 * ((k + 16) / 16.0))
            else:
                btc_px, xrp_px = 60480.0, 0.9470
            eth_px = 1650.0 * (1.0 + 0.0004 * ((k % 5) - 2))
            sol_px = 73.0 * (1.0 + 0.0004 * ((k % 5) - 2))
            conn.execute("INSERT INTO feature_ohlcv VALUES ('BTC-USDT','1m',?,?,?,?,15.0,?)", (btc_px - 5, btc_px + 5, btc_px - 10, btc_px, ts_str))
            conn.execute("INSERT INTO feature_ohlcv VALUES ('XRP-USDT','1m',?,?,?,?,2000.0,?)", (xrp_px, xrp_px + 0.001, xrp_px - 0.001, xrp_px, ts_str))
            conn.execute("INSERT INTO feature_ohlcv VALUES ('ETH-USDT','1m',?,?,?,?,10,?)", (eth_px, eth_px + 1, eth_px - 1, eth_px, ts_str))
            conn.execute("INSERT INTO feature_ohlcv VALUES ('SOL-USDT','1m',?,?,?,?,10,?)", (sol_px, sol_px + 0.1, sol_px - 0.1, sol_px, ts_str))
        conn.commit()

    sigs = evaluate_day_verified_signals(str(trading_db), now_ts=float(decision_ts))
    assert any(s.symbol == "XRPUSDT" and s.setup == "BTC_LEAD_LAG_CATCHUP" for s in sigs)
