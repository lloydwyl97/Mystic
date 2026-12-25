"""Comprehensive regression and isolated full-cycle tests for Mystic prospective
intelligence, multi-revision WS causality, aligned REST+WS union, cooldown
timestamp upper-bound + bidirectional mode isolation, BEGIN IMMEDIATE rollback
and lock ownership, dust lifecycle, and repeated isolated DAY_V2/SCALP_V2 cycles."""

from __future__ import annotations

import json
import sqlite3
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from backend.research.hyperliquid_collector import COINS, collect_live_snapshot, connect_derivatives_db
from backend.research.hyperliquid_ws_collector import (
    BAR_SEC,
    FINALIZE_GRACE_SEC,
    HyperliquidWsAggregator,
    causal_ws_flow_asof,
    combine_deduplicated_trade_flow,
    connect_ws_research_db,
    plan_retention_archive,
)
from backend.research.prospective_collector import FREEZE_EPOCH, run_collection_cycle
from backend.research.prospective_ledger import connect as connect_ledger
from backend.services import live_order_identity as loi
from backend.services.adaptive_learning import estimate
from backend.services.day_v2.entry_policy_value import (
    apply_resolved_entry_policy_labels,
    ensure_entry_policy_column,
)
from backend.services.day_v2.entry_policy_value_v3 import (
    apply_resolved_entry_policy_v3_labels,
    ensure_v3_schema,
)
from backend.services.day_v2.live_exit_evaluator import day_v2_recorded_exit_reason, evaluate_day_v2_exit
from backend.services.engine_strategy_dust import (
    EVENT_UNATTRIBUTED,
    attribute_unclaimed_strategy_dust,
    record_external_balance_event,
)
from backend.services.exact_policy_capture import ensure_capture_schema
from backend.services.portfolio_engine import (
    PortfolioEngine,
    TradeExplainability,
    make_position_key,
    strategy_exit_type,
)
from backend.services.scalp_v2.exit_evaluator import evaluate_scalp_v2_exit, scalp_v2_recorded_exit_reason
from backend.services.strategy_version import DAY_ENGINE, SCALP_ENGINE, version_provenance
from backend.services.verified_alpha_signals import (
    DAY_VERIFIED_LEAD_LAG_SETUP,
    SCALP_VERIFIED_CAPITULATION_SETUP,
    SCALP_VERIFIED_LEAD_LAG_SETUP,
    VERIFIED_SIGNAL_COOLDOWN_SEC,
    evaluate_day_verified_signals,
    evaluate_scalp_verified_signals,
    is_symbol_on_verified_cooldown,
)


def test_cooldown_upper_bound_before_limit_formats_subseconds_and_bidirectional_mode_isolation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Task 6: >20 future trades must NEVER conceal an active historical 30m cooldown,
    timestamp formats/subsecond boundaries must parse deterministically, and live/paper
    isolation must hold symmetrically in both directions while preserving 1800s."""
    assert pytest.approx(1800.0) == VERIFIED_SIGNAL_COOLDOWN_SEC

    db = tmp_path / "cooldown_reg.db"
    t0 = 1_796_200_000.0  # historical anchor

    with sqlite3.connect(db) as conn:
        conn.execute(
            """
            CREATE TABLE paper_trades (
                trade_id TEXT,
                engine_id TEXT,
                symbol TEXT,
                side TEXT,
                timestamp TEXT,
                mode TEXT
            )
            """
        )
        # Insert an active historical LIVE trade at `t0` using `-05:00` offset format with subseconds
        tz_minus5 = timezone(timedelta(hours=-5))
        hist_iso_offset = datetime.fromtimestamp(t0 + 0.500, tz=tz_minus5).isoformat()
        conn.execute(
            "INSERT INTO paper_trades VALUES (?,?,?,?,?,?)",
            ("hist_live_xrp", "DAY_V2", "XRP/USDT", "SELL", hist_iso_offset, "live"),
        )
        # Insert 30 future LIVE trades (> old LIMIT 20!) after `t0 + 3600` in mixed ISO formats
        for idx in range(30):
            fut_ep = t0 + 3600.0 + idx * 120.0
            fmt = datetime.fromtimestamp(fut_ep, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.999999Z") if idx % 2 == 0 else datetime.fromtimestamp(fut_ep, tz=timezone.utc).isoformat()
            conn.execute(
                "INSERT INTO paper_trades VALUES (?,?,?,?,?,?)",
                (f"fut_live_{idx}", "DAY_V2", "XRP-USDT", "BUY", fmt, "live"),
            )
        # Insert a PAPER trade at `t0 + 2000` (when the live cooldown at `t0 + 0.5` has expired)
        paper_ep = t0 + 2000.0
        conn.execute(
            "INSERT INTO paper_trades VALUES (?,?,?,?,?,?)",
            ("paper_only_xrp", "DAY_V2", "XRPUSDT", "BUY", str(paper_ep), "paper"),
        )
        # Insert an overlapping SCALP_V2 live trade and SOL/USDT live trade to verify engine/symbol isolation
        conn.execute(
            "INSERT INTO paper_trades VALUES (?,?,?,?,?,?)",
            ("scalp_live_xrp", "SCALP_V2", "XRP/USDT", "BUY", str(int((t0 + 2200.0) * 1000)), "live"),
        )
        conn.execute(
            "INSERT INTO paper_trades VALUES (?,?,?,?,?,?)",
            ("day_live_sol", "DAY_V2", "SOL/USDT", "BUY", datetime.fromtimestamp(t0 + 2200.0, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S"), "live"),
        )
        conn.commit()

    monkeypatch.setenv("TRADING_MODE", "live")
    # 1) Despite 30 future trades in `paper_trades`, historical cooldown at `t0 + 0.5 + 1799.999` MUST be active!
    assert is_symbol_on_verified_cooldown(str(db), "DAY_V2", "XRPUSDT", now_ts=t0 + 0.500 + 1799.999) is True
    # 2) Subsecond boundary: at exact +1800.000s (`moment - last_ts == 1800.0`), half-open `[0, 1800)` expires!
    assert is_symbol_on_verified_cooldown(str(db), "DAY_V2", "XRPUSDT", now_ts=t0 + 0.500 + 1800.001) is False
    # 3) Future trades do NOT activate before `t0 + 0.500`
    assert is_symbol_on_verified_cooldown(str(db), "DAY_V2", "XRPUSDT", now_ts=t0 + 0.499) is False
    # 4) At `t0 + 2300` (after `t0 + 0.5` expired): PAPER trade (`t0 + 2000`), SCALP_V2 XRP (`t0 + 2200`), and DAY_V2 SOL (`t0 + 2200`)
    #    must NOT put `DAY_V2` `XRPUSDT` on live cooldown, while `SCALP_V2` `XRP` and `DAY_V2` `SOL` ARE on live cooldown!
    assert is_symbol_on_verified_cooldown(str(db), "DAY_V2", "XRPUSDT", now_ts=t0 + 2300.0) is False
    assert is_symbol_on_verified_cooldown(str(db), "SCALP_V2", "XRPUSDT", now_ts=t0 + 2300.0) is True
    assert is_symbol_on_verified_cooldown(str(db), "DAY_V2", "SOLUSDT", now_ts=t0 + 2300.0) is True

    # 5) Bidirectional mode isolation: in `paper` mode, the `paper` XRP trade at `t0 + 2000` triggers paper cooldown at `t0 + 2300`,
    #    whereas the `live` SOL trade at `t0 + 2200` does NOT trigger paper cooldown!
    monkeypatch.setenv("TRADING_MODE", "paper")
    assert is_symbol_on_verified_cooldown(str(db), "DAY_V2", "XRPUSDT", now_ts=t0 + 2300.0) is True
    assert is_symbol_on_verified_cooldown(str(db), "DAY_V2", "SOLUSDT", now_ts=t0 + 2300.0) is False


def test_multi_revision_causal_ws_asof_and_aligned_rest_ws_union(tmp_path: Path) -> None:
    """Tasks 4 & 5: Verify `FIRST_FINALIZED` vs `INTERMEDIATE_REVISION` vs `LATEST_REVISION`
    across both 1m and 5m rolling windows, rollback safety of `flush()`, storage guard,
    empirical `dbstat` breakdown, and causal observation-aligned REST+WS union."""
    db_path = tmp_path / "research" / "deriv_revs.db"
    arch_dir = tmp_path / "research" / "archive"
    health_path = tmp_path / "research" / "ws_health.json"
    t0 = 1_796_210_400  # exact 1m bar `[t0, t0+60)`

    agg = HyperliquidWsAggregator(derivatives_db_path=db_path, health_path=health_path, min_disk_free_bytes=1024)
    agg.conn_tracker.mark_subscribed(t0 - 10.0)

    # Initial trade in `[t0, t0+60)`: $10,000 buy
    assert (
        agg.ingest_raw_trades_message(
            [{"coin": "BTC", "side": "B", "px": "60000", "sz": "0.10", "time": t0 * 1000 + 1000, "tid": 101}],
            observed_epoch=t0 + 1.5,
        )
        == 1
    )

    # Verify rollback safety: if `conn.commit()` fails inside `flush()`, `_pending_seen_inserts` and `dirty` remain intact!
    real_connect = connect_ws_research_db

    class _FailingCommitConn:
        def __init__(self, inner: sqlite3.Connection) -> None:
            self._inner = inner

        def __getattr__(self, name: str) -> Any:
            return getattr(self._inner, name)

        def commit(self) -> None:
            raise sqlite3.OperationalError("simulated disk I/O error on commit")

    with patch("backend.research.hyperliquid_ws_collector.connect_ws_research_db", side_effect=lambda p: _FailingCommitConn(real_connect(p))), pytest.raises(sqlite3.OperationalError):
        agg.flush(now_epoch=t0 + BAR_SEC + FINALIZE_GRACE_SEC + 1.0)

    assert len(agg._pending_seen_inserts) == 1
    assert agg._bars[("BTC", t0)].dirty is True

    # Storage guard pause verification (`MIN_DISK_FREE_BYTES` / `MAX_RESEARCH_DB_BYTES`): never writes 0 activity!
    agg_guarded = HyperliquidWsAggregator(
        derivatives_db_path=db_path,
        health_path=health_path,
        min_disk_free_bytes=10**18,  # force disk guard trip
    )
    guard_res = agg_guarded.flush(now_epoch=t0 + 65.0)
    assert guard_res["status"] == "STORAGE_GUARD_PAUSED"

    # Version 0 (`FIRST_FINALIZED`) finalized at `t0 + 63.0` (`$6,000` buy, `1` trade)
    t_fin0 = t0 + BAR_SEC + FINALIZE_GRACE_SEC + 1.0  # t0 + 63.0
    agg.flush(now_epoch=t_fin0)

    # Late trade #1 arrives at `t0 + 75.0` (`$3,000` sell -> net `+$3,000`, `2` trades) -> Revision 1 (`INTERMEDIATE_REVISION`)
    t_rev1 = t0 + 75.0
    assert (
        agg.ingest_raw_trades_message(
            [{"coin": "BTC", "side": "A", "px": "60000", "sz": "0.05", "time": t0 * 1000 + 58_000, "tid": 102}],
            observed_epoch=t_rev1,
        )
        == 1
    )
    agg.flush(now_epoch=t_rev1)

    # Late trade #2 arrives at `t0 + 95.0` (`$12,000` buy -> net `+$15,000`, `3` trades) -> Revision 2 (`LATEST_REVISION`)
    t_rev2 = t0 + 95.0
    assert (
        agg.ingest_raw_trades_message(
            [{"coin": "BTC", "side": "B", "px": "60000", "sz": "0.20", "time": t0 * 1000 + 59_000, "tid": 103}],
            observed_epoch=t_rev2,
        )
        == 1
    )
    agg.flush(now_epoch=t_rev2)

    # Query 1: Decision at `t0 + 65.0` (between `t_fin0=63` and `t_rev1=75`) -> MUST return `FIRST_FINALIZED` (rev 0: 1 trade, +$6,000)
    q0 = causal_ws_flow_asof(t0 + 65.0, derivatives_db_path=db_path, coin="BTC")
    assert q0["available"] is True
    assert q0["selected_version_kind"] == "FIRST_FINALIZED"
    assert q0["selected_revision_num"] == 0
    assert q0["post_decision_revision_guarded"] is True
    assert q0["trade_count_1m"] == 1
    assert q0["net_aggr_flow_ntl_1m"] == pytest.approx(6000.0)
    assert q0["window_5m_net_aggr_flow_ntl"] == pytest.approx(6000.0)

    # Query 2: Decision at `t0 + 80.0` (between `t_rev1=75` and `t_rev2=95`) -> MUST return `INTERMEDIATE_REVISION` (rev 1: 2 trades, +$3,000)
    q1 = causal_ws_flow_asof(t0 + 80.0, derivatives_db_path=db_path, coin="BTC")
    assert q1["available"] is True
    assert q1["selected_version_kind"] == "INTERMEDIATE_REVISION"
    assert q1["selected_revision_num"] == 1
    assert q1["post_decision_revision_guarded"] is True
    assert q1["trade_count_1m"] == 2
    assert q1["net_aggr_flow_ntl_1m"] == pytest.approx(3000.0)
    assert q1["window_5m_net_aggr_flow_ntl"] == pytest.approx(3000.0)

    # Query 3: Decision at `t0 + 100.0` (`>= t_rev2=95`) -> MUST return `LATEST_REVISION` (rev 2: 3 trades, +$15,000)
    q2 = causal_ws_flow_asof(t0 + 100.0, derivatives_db_path=db_path, coin="BTC")
    assert q2["available"] is True
    assert q2["selected_version_kind"] == "LATEST_REVISION"
    assert q2["selected_revision_num"] == 2
    assert q2["post_decision_revision_guarded"] is False
    assert q2["trade_count_1m"] == 3
    assert q2["net_aggr_flow_ntl_1m"] == pytest.approx(15000.0)
    assert q2["window_5m_net_aggr_flow_ntl"] == pytest.approx(15000.0)

    # Insert an overlapping REST trade (`tid=101`) observed at `t0 + 10.0` and a REST-only trade (`tid=104`, `$1,200` sell) observed at `t0 + 85.0`
    with connect_derivatives_db(db_path) as conn:
        conn.execute(
            """
            INSERT INTO hyperliquid_seen_trades (coin, time_ms, tid, trade_sig, notional_usd, side_code, first_seen_at_utc)
            VALUES (?,?,?,?,?,?,?), (?,?,?,?,?,?,?)
            """,
            (
                "BTC",
                t0 * 1000 + 1000,
                101,
                "",
                6000.0,
                "B",
                datetime.fromtimestamp(t0 + 10.0, tz=timezone.utc).isoformat(),
                "BTC",
                t0 * 1000 + 30_000,
                104,
                "",
                1200.0,
                "A",
                datetime.fromtimestamp(t0 + 85.0, tz=timezone.utc).isoformat(),
            ),
        )
        conn.commit()

    # Causal REST+WS union at `as_of_epoch = t0 + 80.0`:
    # - WS has `tid=101` (`obs=t0+1.5`) and `tid=102` (`obs=t0+75`), while `tid=103` (`obs=t0+95`) is EXCLUDED!
    # - REST has `tid=101` (`obs=t0+10`, deduplicated!) while `tid=104` (`obs=t0+85`) is EXCLUDED!
    u_80 = combine_deduplicated_trade_flow(
        derivatives_db_path=db_path,
        coin="BTC",
        start_ms=t0 * 1000,
        end_ms=(t0 + 60) * 1000,
        as_of_epoch=t0 + 80.0,
        require_aligned_intervals=True,
    )
    assert u_80["available"] is True
    assert u_80["intervals_aligned"] is True
    assert u_80["ws_trade_count"] == 2
    assert u_80["rest_trade_count"] == 1
    assert u_80["overlap_trade_count"] == 1
    assert u_80["combined_unique_trade_count"] == 2
    assert u_80["combined_net_aggr_flow_ntl"] == pytest.approx(3000.0)

    # At `as_of_epoch = t0 + 100.0`, all 4 unique trades (`101, 102, 103` WS + `104` REST-only) are available (`+$15,000 - $1,200 = +$13,800`)
    u_100 = combine_deduplicated_trade_flow(
        derivatives_db_path=db_path,
        coin="BTC",
        start_ms=t0 * 1000,
        end_ms=(t0 + 60) * 1000,
        as_of_epoch=t0 + 100.0,
        require_aligned_intervals=True,
    )
    assert u_100["combined_unique_trade_count"] == 4
    assert u_100["overlap_trade_count"] == 1
    assert u_100["combined_net_aggr_flow_ntl"] == pytest.approx(13800.0)

    # Unobserved window MUST return `available=False` and `None` (never `0` activity!)
    u_unobs = combine_deduplicated_trade_flow(
        derivatives_db_path=db_path,
        coin="BTC",
        start_ms=(t0 - 3600) * 1000,
        end_ms=(t0 - 3540) * 1000,
        require_aligned_intervals=True,
    )
    assert u_unobs["available"] is False
    assert u_unobs["combined_unique_trade_count"] is None
    assert u_unobs["combined_net_aggr_flow_ntl"] is None

    # Separate empirical `dbstat` storage breakdown in `plan_retention_archive`
    ret_plan = plan_retention_archive(derivatives_db_path=db_path, archive_dir=arch_dir, now_epoch=t0 + 120.0)
    sb = ret_plan["storage_breakdown_bytes"]
    assert sb["rolling_24h_ws_dedup_total_bytes"] > 0
    assert sb["permanent_ws_bars_1m_total_bytes"] > 0
    assert ret_plan["records_deleted"] == 0


def test_begin_immediate_network_separation_and_rollback_ownership(tmp_path: Path) -> None:
    """Task 6: Verify outbound fundingHistory HTTP calls occur BEFORE `BEGIN IMMEDIATE`,
    and verify `entry_policy_value` + `entry_policy_value_v3` leave zero open transactions on failure."""
    deriv_db = tmp_path / "research" / "hl_lock_audit.db"
    health_f = tmp_path / "research" / "hl_health.json"
    lock_file = deriv_db.with_suffix(".db.collect.lock")

    http_calls_while_lock_held: list[str] = []

    def _fake_post(payload: dict[str, Any]) -> Any:
        # Check if an exclusive fcntl lock is already held by trying nonblocking flock from another fd
        import fcntl

        if lock_file.exists():
            fd = lock_file.open("a+")
            try:
                try:
                    fcntl.flock(fd.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                    fcntl.flock(fd.fileno(), fcntl.LOCK_UN)
                except BlockingIOError:
                    http_calls_while_lock_held.append(str(payload.get("type")))
            finally:
                fd.close()

        req_type = payload.get("type")
        if req_type == "metaAndAssetCtxs":
            univ = [{"name": c} for c in COINS]
            ctxs = [
                {
                    "funding": "0.0000125",
                    "premium": "0.0001",
                    "openInterest": "100.0",
                    "oraclePx": "100.0",
                    "markPx": "100.05",
                    "midPx": "100.04",
                    "prevDayPx": "99.0",
                    "dayNtlVlm": "5000000.0",
                }
                for _ in COINS
            ]
            return [
                {"universe": univ},
                ctxs,
            ]
        if req_type == "l2Book":
            return {"time": 1_796_200_000_000, "levels": [[{"px": "100.0", "sz": "5.0"}], [{"px": "100.1", "sz": "4.0"}]]}
        if req_type == "recentTrades":
            return [{"coin": payload["coin"], "side": "B", "px": "100.0", "sz": "1.0", "time": 1_796_200_000_000, "tid": 555}]
        if req_type == "fundingHistory":
            return [{"coin": payload["coin"], "fundingRate": "0.0000125", "premium": "0.0001", "time": 1_796_198_400_000}]
        return []

    snap_res = collect_live_snapshot(
        derivatives_db_path=deriv_db,
        health_path=health_f,
        now_ts=1_796_200_010.0,
        post_fn=_fake_post,
        sync_recent_funding=True,
    )
    assert snap_res["status"] == "OK"
    assert snap_res["coins_written"] == 4
    assert snap_res["funding_synced"] == 4
    assert http_calls_while_lock_held == []

    # Verify `entry_policy_value` and `entry_policy_value_v3` clean no-op and rollback ownership
    ep_db = tmp_path / "ep_txn.db"
    with sqlite3.connect(ep_db) as conn:
        ensure_capture_schema(conn)
        ensure_entry_policy_column(conn)
        ensure_v3_schema(conn)
        conn.execute(
            """
            INSERT INTO policy_episodes (
                candidate_id, kind, engine_id, symbol, setup, regime, decided_at,
                entry_ask, roundtrip_cost, snapshot_json, status,
                exit_bid, exit_at, exit_reason, gross, net, planning_net,
                funded, capture_version, label_available_at, train_eligible, parity_status
            ) VALUES (
                101, 'REAL_POLICY_OUTCOME', 'DAY_V2', 'XRPUSDT', 'BTC_LEAD_LAG_CATCHUP', 'bull_normal',
                1796190000.0, 0.95, 0.0005, '{"features":{"ret_15m":0.003}}', 'CLOSED',
                0.96, 1796193600.0, 'DAY_V2_VERIFIED_HORIZON_EXIT', 0.0090, 0.0085, 0.0085,
                1, 'EXACT_POLICY_V1', 1796193605.0, 1, 'PARITY_OK'
            )
            """
        )
        conn.commit()

    # Force `_persist_submodel` inside `apply_resolved_entry_policy_v3_labels` to raise so we prove rollback!
    with patch("backend.services.day_v2.entry_policy_value_v3._persist_submodel", side_effect=RuntimeError("boom")), pytest.raises(RuntimeError, match="boom"):
        apply_resolved_entry_policy_v3_labels(str(ep_db), now=1_796_194_000.0)

    # Verify episode was completely rolled back (`entry_policy_v3_learned == 0`) and DB is not locked!
    with sqlite3.connect(ep_db, timeout=1.0) as conn:
        learned_flag = conn.execute("SELECT entry_policy_v3_learned FROM policy_episodes WHERE id=1").fetchone()[0]
        assert int(learned_flag or 0) == 0

    assert apply_resolved_entry_policy_v3_labels(str(ep_db), now=1_796_194_000.0) == 1
    assert apply_resolved_entry_policy_labels(str(ep_db), now=1_796_194_000.0) == 1


def test_prospective_consecutive_bars_do_not_double_claim_live_trade_and_read_exact_tape_mfe(tmp_path: Path) -> None:
    """Task 1: Reproduce the exact `08:01:00Z` (executed at `08:01:59.040Z`) + `08:02:00Z`
    (`PROSPECTIVE_BLOCKED_SYMBOL_OPEN`) sequence:
    - `08:01:00Z` resolves as `LIVE_EXECUTED` with `EXACT_TRADE_TAPE` MFE peak timing via `buy_trade_id`.
    - `08:02:00Z` NEVER steals `08:01:59.040Z`'s order timing or trade, resolving as `UNFUNDED_COUNTERFACTUAL`."""
    trading_db = tmp_path / "mystic_trading_seq.db"
    ledger_db = tmp_path / "research" / "prediction_ledger.db"
    deriv_db = tmp_path / "research" / "derivatives_intel.db"
    health_p = tmp_path / "research" / "pred_health.json"

    t_0801 = ((int(FREEZE_EPOCH) + 259_200) // 900) * 900 + 60  # e.g., `:01:00Z`
    t_0802 = t_0801 + 60  # `:02:00Z`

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
        conn.execute("CREATE TABLE live_exchange_fills (mystic_trade_id TEXT, event_ts_submitted TEXT, event_ts_exchange TEXT)")
        conn.execute("CREATE TABLE trade_learning_outcomes (id INTEGER PRIMARY KEY AUTOINCREMENT, indicators_while_holding_json TEXT, extra_json TEXT)")
        conn.execute("CREATE TABLE portfolio_engine_ledger (id INTEGER PRIMARY KEY, total_equity REAL, cash_balance REAL)")
        conn.execute("INSERT INTO portfolio_engine_ledger VALUES (1, 982.60, 712.00)")

        # Create 1m bars from `t_0801 - 100m` through `t_0802 + 65m` so ONLY XRP lags BTC (`ETH` & `SOL` match BTC!)
        for k in range(-100, 70):
            ep = t_0801 + k * 60
            ts_iso = datetime.fromtimestamp(ep, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S.000000")
            wobble = 0.0004 * ((k % 5) - 2)
            if k < -16:
                btc_px, eth_px, sol_px, xrp_px = 60000.0 * (1.0 + wobble), 1650.0 * (1.0 + wobble), 73.0 * (1.0 + wobble), 0.9400 * (1.0 + wobble)
            elif k <= 0:
                frac = (k + 16) / 16.0
                btc_px = 60000.0 * (1.0 + 0.0085 * frac)
                eth_px = 1650.0 * (1.0 + 0.0085 * frac)
                sol_px = 73.0 * (1.0 + 0.0085 * frac)
                xrp_px = 0.9400 * (1.0 + 0.0030 * frac)
            else:
                btc_px, eth_px, sol_px, xrp_px = 60300.0, 1660.0, 73.5, 0.9380
            conn.execute("INSERT INTO feature_ohlcv VALUES ('BTC-USDT','1m',?,?,?,?,15.0,?)", (btc_px, btc_px + 10, btc_px - 10, btc_px, ts_iso))
            conn.execute("INSERT INTO feature_ohlcv VALUES ('XRP-USDT','1m',?,?,?,?,2000.0,?)", (xrp_px, xrp_px + 0.002, xrp_px - 0.002, xrp_px, ts_iso))
            conn.execute("INSERT INTO feature_ohlcv VALUES ('ETH-USDT','1m',?,?,?,?,10.0,?)", (eth_px, eth_px + 1, eth_px - 1, eth_px, ts_iso))
            conn.execute("INSERT INTO feature_ohlcv VALUES ('SOL-USDT','1m',?,?,?,?,10.0,?)", (sol_px, sol_px + 0.1, sol_px - 0.1, sol_px, ts_iso))

        # Live BUY for `t_0801` submitted & filled at `t_0801 + 59.040s` (`0.960s` BEFORE `t_0802`!)
        buy_ep = t_0801 + 59.040
        buy_iso = datetime.fromtimestamp(buy_ep, tz=timezone.utc).isoformat()
        conn.execute(
            """
            INSERT INTO paper_trades (trade_id, timestamp, symbol, side, engine_id, quantity, price, fees_paid, mode)
            VALUES (?,?,?,?,?,?,?,?,?)
            """,
            ("mystic_XRP/USDT_buy_0801", buy_iso, "XRP/USDT", "BUY", "DAY_V2", 285.0, 0.9430, 0.053, "live"),
        )
        conn.execute(
            "INSERT INTO live_exchange_fills VALUES (?,?,?)",
            ("mystic_XRP/USDT_buy_0801", buy_iso, buy_iso),
        )
        conn.commit()

    # Cron run at `t_0802 + 3.0s` captures both `t_0801` and `t_0802`
    c1 = run_collection_cycle(
        trading_db_path=trading_db,
        ledger_path=ledger_db,
        health_path=health_p,
        derivatives_db_path=deriv_db,
        now_ts=t_0802 + 3.0,
        models={},
        recent_scan_bars=2,
    )
    assert c1["inserted"] >= 2

    # Now close the live trade at `t_0801 + 3640s` with a distinct `sell_trade_id` and record `EXACT_TRADE_TAPE` under `buy_trade_id`!
    sell_ep = t_0801 + 3640.0
    sell_iso = datetime.fromtimestamp(sell_ep, tz=timezone.utc).isoformat()
    with sqlite3.connect(trading_db) as conn:
        conn.execute(
            """
            INSERT INTO paper_trades (trade_id, timestamp, symbol, side, engine_id, quantity, price, fees_paid, pnl_usd_net, exit_reason, mode, entry_timestamp)
            VALUES (?,?,?,?,?,?,?,?,?,?,?,?)
            """,
            ("mystic_sell_XRP/USDT_0902", sell_iso, "XRP/USDT", "SELL", "DAY_V2", 284.9, 0.9380, 0.053, -1.53, "DAY_V2_VERIFIED_HORIZON_EXIT", "live", buy_iso),
        )
        conn.execute(
            "INSERT INTO trade_learning_outcomes (indicators_while_holding_json, extra_json) VALUES (?, ?)",
            (
                json.dumps({"mfe_pct": 0.0021, "mae_pct": -0.0068}),
                json.dumps(
                    {
                        "trade_id": "mystic_XRP/USDT_buy_0801",
                        "mfe_peak_min": 21.0 / 60.0,
                        "mfe_timing_source": "EXACT_TRADE_TAPE",
                    }
                ),
            ),
        )
        conn.commit()

    c2 = run_collection_cycle(
        trading_db_path=trading_db,
        ledger_path=ledger_db,
        health_path=health_p,
        derivatives_db_path=deriv_db,
        now_ts=t_0802 + 3720.0,
        models={},
        recent_scan_bars=2,
    )
    assert c2["resolved"] >= 2

    lconn = connect_ledger(ledger_db)
    rows = lconn.execute("SELECT * FROM research_predictions WHERE strategy='DAY' AND symbol='XRP' ORDER BY decision_time_utc ASC").fetchall()
    lconn.close()
    assert len(rows) == 2

    r_0801, r_0802 = rows[0], rows[1]
    assert r_0801["execution_provenance"] == "PROSPECTIVE_ELIGIBLE_AT_DECISION"
    assert r_0801["capture_timing_class"] == "DELAYED_DECISION_RECONSTRUCTION_POST_EXECUTION"
    assert r_0801["resolved_execution_provenance"] == "LIVE_EXECUTED"
    assert r_0801["resolved_trade_id"] == "mystic_sell_XRP/USDT_0902"
    assert r_0801["realized_mfe_timing_source"] == "EXACT_TRADE_TAPE"
    assert r_0801["realized_mfe_min"] == pytest.approx(21.0 / 60.0, rel=1e-3)

    # `08:02:00Z` MUST remain a blocked counterfactual without stealing `08:01:59.040Z`!
    assert r_0802["execution_provenance"] == "PROSPECTIVE_BLOCKED_SYMBOL_OPEN"
    assert r_0802["order_submitted_at_utc"] is None
    assert r_0802["resolved_execution_provenance"] == "UNFUNDED_COUNTERFACTUAL"
    assert r_0802["resolved_trade_id"] is None


@pytest.mark.asyncio
async def test_repeated_isolated_day_v2_and_scalp_v2_full_cycles_and_dust_lifecycle(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Tasks 8 & 9: Run repeated isolated DAY_V2 and SCALP_V2 signal -> buy -> hold -> sell ->
    learning + cooldown cycles across BTC/ETH/SOL/XRP, plus sub-step dust attribution without
    repeated writeoffs, blocked capital, or duplicate accounting."""
    monkeypatch.setenv("TRADING_MODE", "paper")
    db_file = tmp_path / "isolated_cycles.db"

    eng = PortfolioEngine(db_path=str(db_file), principal=1000.0, test_mode=True)
    await eng.initialize_from_db()
    loi.ensure_schema(eng.db_path)

    # Seed OHLCV bars triggering DAY_V2 lead-lag (`ETHUSDT`, `XRPUSDT`) and SCALP_V2 capitulation (`SOLUSDT`)
    base_ts = (int(time.time()) // 60) * 60 - 120 * 60
    with sqlite3.connect(db_file) as conn:
        conn.execute("CREATE TABLE IF NOT EXISTS feature_ohlcv (symbol TEXT, interval TEXT, ts TEXT, open REAL, high REAL, low REAL, close REAL, volume REAL)")
        for idx in range(75):
            t = base_ts + idx * 60
            iso = datetime.fromtimestamp(t, tz=timezone.utc).isoformat()
            wobble = 0.0004 * ((idx % 5) - 2)
            btc_px = 60000.0 * (1.0 + wobble) if idx < 60 else 60000.0 * (1.0 + 0.0085 * ((idx - 59) / 15.0))
            eth_px = 2000.0 * (1.0 + wobble) if idx < 60 else 2000.0 * (1.0 + 0.0020 * ((idx - 59) / 15.0))
            xrp_px = 0.9500 * (1.0 + wobble) if idx < 60 else 0.9500 * (1.0 + 0.0015 * ((idx - 59) / 15.0))
            # SOL crashes -3.6% over 60m then bounces +30 bps on the final bar with 2x volume!
            if idx < 15:
                sol_px, sol_vol = 100.0, 10.0
            elif idx < 74:
                sol_px = 100.0 * (1.0 - 0.039 * ((idx - 14) / 60.0))
                sol_vol = 10.0
            else:
                sol_px = 100.0 * (1.0 - 0.036)
                sol_vol = 35.0
            for sym, px, vol in (
                ("BTC-USDT", btc_px, 15.0),
                ("ETH-USDT", eth_px, 20.0),
                ("SOL-USDT", sol_px, sol_vol),
                ("XRP-USDT", xrp_px, 500.0),
            ):
                conn.execute(
                    "INSERT INTO feature_ohlcv(symbol, interval, ts, open, high, low, close, volume) VALUES (?,?,?,?,?,?,?,?)",
                    (sym, "1m", iso, px, px * 1.001, px * 0.999, px, vol),
                )
        conn.commit()

    as_of = float(base_ts + 75 * 60)
    day_sigs = evaluate_day_verified_signals(str(db_file), now_ts=as_of)
    scalp_sigs = evaluate_scalp_verified_signals(str(db_file), now_ts=as_of)
    assert any(s.symbol == "ETHUSDT" for s in day_sigs)
    assert any(s.symbol == "XRPUSDT" for s in day_sigs)
    assert any(s.symbol == "SOLUSDT" for s in scalp_sigs)

    # Execute 2 repeated DAY_V2 cycles (horizon win + catastrophic stop) and 2 repeated SCALP_V2 cycles (lead-lag + capitulation)
    cycle_specs = [
        (DAY_ENGINE, "ETH/USDT", DAY_VERIFIED_LEAD_LAG_SETUP, 2000.0, 2016.0, 3605.0, "DAY_V2_VERIFIED_HORIZON_EXIT"),
        (DAY_ENGINE, "XRP/USDT", DAY_VERIFIED_LEAD_LAG_SETUP, 0.9500, 0.9240, 900.0, "STOP_LOSS_EXIT"),
        (SCALP_ENGINE, "SOL/USDT", SCALP_VERIFIED_CAPITULATION_SETUP, 96.40, 97.20, 1805.0, "SCALP_V2_VERIFIED_HORIZON_EXIT"),
        (SCALP_ENGINE, "BTC/USDT", SCALP_VERIFIED_LEAD_LAG_SETUP, 60500.0, 60800.0, 1805.0, "SCALP_V2_VERIFIED_HORIZON_EXIT"),
    ]

    from backend.services import protected_limit_execution as protected

    books = {sym: (entry, exit_) for _, sym, _, entry, exit_, *_ in cycle_specs}
    book_id = time.time_ns()

    async def scenario_book(symbol, *, priority, **_kwargs):
        nonlocal book_id
        prices = books[protected.normalize_symbol(symbol)]
        price = prices[1] if priority == "exit" else prices[0]
        book_id += 1
        now = time.time()
        return protected.ExecutableBook([[price * 0.99995, 10_000]], [[price * 1.00005, 10_000]], book_id, now, now)

    # Keep real preflight checks, but make the execution book agree with the
    # scenario; live spread or depth must not decide whether this test runs.
    monkeypatch.setattr(protected, "_ACCEPTED_BOOKS", {})
    monkeypatch.setattr(protected, "_fetch_order_book", scenario_book)

    for idx, (engine_id, sym, setup, entry_px, exit_px, hold_s, expected_reason) in enumerate(cycle_specs):
        now_ep = time.time()
        t_entry = now_ep - hold_s
        eng._position_mark_prices[sym] = entry_px
        qty = round(200.0 / entry_px, 6)
        auth = "DAY_V2_CONFIRMED" if engine_id == DAY_ENGINE else "SCALP_V2_CONFIRMED"
        expl = TradeExplainability(
            trade_id=f"iso_tid_{idx}",
            symbol=sym,
            side="BUY",
            timestamp=datetime.fromtimestamp(t_entry, tz=timezone.utc).isoformat(),
            ai_confidence=1.0,
            regime="verified_lead_lag",
            decision_id=f"iso_dec_{idx}",
        )
        expl.setup_type = setup
        expl.entry_thesis = setup
        expl.adaptive_decision = {
            "setup": setup,
            "regime": "verified_lead_lag",
            **version_provenance(engine_id),
        }
        expl.entry_provenance = {
            "engine_id": engine_id,
            "setup": setup,
            "regime": "verified_lead_lag",
            **version_provenance(engine_id),
        }
        buy_res = await eng.execute_buy_fifo(
            symbol=sym,
            quantity=qty,
            price=entry_px,
            stop_price=entry_px * 0.97,
            atr=entry_px * 0.005,
            confidence=0.75,
            bar_timestamp=int(t_entry),
            explainability=expl,
            decision_id=f"iso_dec_{idx}",
            sleeve=engine_id,
            entry_authority=auth,
            fill_engine_id=engine_id,
            fill_opportunity_id=f"iso_opp_{idx}",
        )
        assert buy_res is not None

        pos_key = make_position_key(sym, engine_id)
        if pos_key not in eng.open_positions:
            pos_key = next(k for k in eng.open_positions if sym.replace("/", "") in k.replace("/", ""))
        pos = eng.open_positions[pos_key]
        pos.entry_time = t_entry
        pos.highest_price = max(entry_px, exit_px)
        pos.lowest_price = min(entry_px, exit_px)

        if engine_id == DAY_ENGINE:
            raw_dec = evaluate_day_v2_exit(
                engine_id=DAY_ENGINE,
                entry_price=entry_px,
                current_price=exit_px,
                bar_low=min(entry_px, exit_px),
                structural_anchor=entry_px * 0.97,
                target_price=entry_px * 1.015,
                atr_at_entry=entry_px * 0.005,
                highest_price=pos.highest_price,
                entry_time=t_entry,
                estimated_roundtrip_cost=0.00066,
                now=t_entry + hold_s,
                setup=setup,
            )
            assert raw_dec is not None
            rec_reason = day_v2_recorded_exit_reason(raw_dec["reason"])
        else:
            pos.entry_thesis = setup
            pos.adaptive_decision = {
                "setup": setup,
                "regime": "verified_lead_lag",
                **version_provenance(engine_id),
            }
            s_dec = evaluate_scalp_v2_exit(
                position=pos,
                current_price=exit_px,
                bar_low=min(entry_px, exit_px),
                hold_minutes=hold_s / 60.0,
                net_pnl_pct=(exit_px - entry_px) / entry_px - 0.00066,
            )
            assert s_dec is not None and s_dec["action"] == "sell"
            rec_reason = scalp_v2_recorded_exit_reason(s_dec["reason"])
        assert rec_reason == expected_reason

        eng._position_mark_prices[sym] = exit_px
        sell_res = await eng.execute_sell_fifo(
            symbol=sym,
            quantity=pos.quantity,
            price=exit_px,
            exit_type=strategy_exit_type(rec_reason),
            exit_trigger=rec_reason,
            current_bar=int(t_entry + hold_s),
            force_sell=True,
            engine_id=engine_id,
        )
        assert sell_res is not None

    with sqlite3.connect(db_file) as conn:
        tlo_cnt = conn.execute("SELECT COUNT(*) FROM trade_learning_outcomes").fetchone()[0]
    assert tlo_cnt == 4
    assert estimate(str(db_file), DAY_ENGINE, "ETH/USDT", DAY_VERIFIED_LEAD_LAG_SETUP, "verified_lead_lag", "trade_net", now=time.time() + 10.0)["n"] > 0.99
    assert estimate(str(db_file), SCALP_ENGINE, "SOL/USDT", SCALP_VERIFIED_CAPITULATION_SETUP, "verified_lead_lag", "trade_net", now=time.time() + 10.0)["n"] > 0.99

    # Dust lifecycle verification: sub-step residual (`0.04294 XRP`) -> idempotent external removal -> single strategy dust attribution (`HELD`)
    dust_tid = "mystic_XRP/USDT_dust_cycle"
    loi.record_fill(
        str(db_file),
        loi.OrderIdentity(
            symbol="XRPUSDT",
            side="BUY",
            exchange_order_id="oid-buy-xrp",
            executed_qty=285.30,
            avg_fill_price=0.9482,
            cost_quote=285.30 * 0.9482,
            fee_amount=0.05706,
            fee_asset="XRP",
            mystic_trade_id=dust_tid,
            order_status="FILLED",
            event_ts_exchange="2026-12-02T02:43:15+00:00",
        ),
    )
    loi.record_fill(
        str(db_file),
        loi.OrderIdentity(
            symbol="XRPUSDT",
            side="SELL",
            exchange_order_id="oid-sell-xrp",
            executed_qty=285.20,
            avg_fill_price=0.9442,
            cost_quote=285.20 * 0.9442,
            fee_amount=0.053857,
            fee_asset="USDT",
            mystic_trade_id=dust_tid,
            order_status="FILLED",
            event_ts_exchange="2026-12-02T03:43:40+00:00",
        ),
    )

    with sqlite3.connect(db_file) as conn:
        conn.execute(
            """
            INSERT INTO paper_trades (
                paper_run_id, trade_id, timestamp, symbol, side, engine_id,
                quantity, price, fees_paid, mode
            )
            VALUES (?,?,?,?,?,?,?,?,?,?)
            """,
            (
                "live",
                dust_tid,
                "2026-12-02T02:43:14+00:00",
                "XRP/USDT",
                "BUY",
                "DAY_V2",
                285.24294,
                0.9482,
                0.054104,
                "live",
            ),
        )
        ins1 = record_external_balance_event(
            conn,
            symbol="XRP/USDT",
            quantity=0.04294,
            event_class=EVENT_UNATTRIBUTED,
            source="test_reconcile",
            engine_id="DAY_V2",
            source_trade_id=dust_tid,
        )
        ins2 = record_external_balance_event(
            conn,
            symbol="XRP/USDT",
            quantity=0.04294,
            event_class=EVENT_UNATTRIBUTED,
            source="test_reconcile",
            engine_id="DAY_V2",
            source_trade_id=dust_tid,
        )
        assert ins1 is True
        assert ins2 is False  # zero repeated writeoffs!

        # Re-attribute fill-proven 0.04294 XRP twice -> strictly 1 `engine_strategy_dust` row (`HELD`), zero duplicate accounting!
        claimed1 = attribute_unclaimed_strategy_dust(conn, symbol="XRP/USDT", max_quantity=0.04294)
        claimed2 = attribute_unclaimed_strategy_dust(conn, symbol="XRP/USDT", max_quantity=0.04294)
        conn.commit()
        assert len(claimed1) == 1
        assert float(claimed1[0]["quantity"]) == pytest.approx(0.04294)
        assert claimed2 == []
        dust_rows = conn.execute("SELECT quantity, status FROM engine_strategy_dust WHERE source_trade_id=?", (dust_tid,)).fetchall()
    assert len(dust_rows) == 1
    assert dust_rows[0][0] == pytest.approx(0.04294)
    assert dust_rows[0][1] == "HELD"
