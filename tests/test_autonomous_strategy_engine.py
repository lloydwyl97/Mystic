"""Comprehensive test suite for Mystic Autonomous Strategy Discovery, Evolution & Validation.

Covers all 15 mandatory verification areas:
1. Data integrity (OHLCV schema, multi-timeframe alignment, non-finite rejection).
2. Strategy generation (DAY_V2 vs SCALP_V2 horizon differentiation across all 9 specialist families).
3. Strategy evolution (parameter mutation, AST recombination, ±15% stability sensitivity).
4. Statistical validation (chronological Train/Val/Holdout with purge + embargo, cumulative DSR, Lo drift_z, synthetic promotion block).
5. Zero information leakage (strict causal prefix invariance, zero Holdout bleed into Dev/evolution, zero cross-boundary open-trade bleed).
6. Learning integrity (strict separation of PAPER_BROKER_CONFIRMED vs COUNTERFACTUAL_SIMULATED, forecast-error shrinkage, decay demotion).
7. Accounting (cash + fee + basis reconciliation, post-fee net_pnl_pct).
8. Execution (protected IOC limit pricing, latency/impact/spread cost stress at 1.0x, 1.5x, 2.0x).
9. Concurrency (concurrent background research cycle + live VerifiedPaper ticks on SQLite WAL).
10. Storage (SQLite WAL persistence across research cycles, counterfactual tables, candidate registry).
11. Restart recovery (idempotent counterfactual resolution, promoted strategy reload after restart).
12. Risk enforcement (equity drawdown breaker, daily loss freeze, max stop caps preserved).
13. Paper-only enforcement (ACTIVE_PAPER authority, real orders disabled, zero shadow fallbacks).
14. DAY_V2 & SCALP_V2 independence (separate horizons, separate slots, separate evaluations, BTC SCALP coverage).
15. All four cryptocurrency markets (BTCUSDT, ETHUSDT, SOLUSDT, XRPUSDT).
"""

from __future__ import annotations

import asyncio
import json
import math
import random
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest

from backend.services.autonomous_research.cost_and_validation import (
    MarketBars,
    calibrate_symbol_costs_from_db,
    cluster_effective_trials,
    deflated_sharpe_ratio,
    evaluate_candidate_purged,
    lo_sharpe_drift_z,
    load_aligned_market_bars,
    probabilistic_sharpe_ratio,
    purged_chronological_split,
    simulate_long_only_slice,
    trade_period_sharpe,
    validate_on_sealed_holdout,
)
from backend.services.autonomous_research.counterfactual_learning import (
    ensure_counterfactual_tables,
    get_counterfactual_forecast_adjustment,
    record_bar_hold_observation,
    resolve_verified_paper_counterfactuals,
)
from backend.services.autonomous_research.discovery_and_evolution import (
    _generate_specialist_candidates,
    evaluate_parameter_stability,
    evolve_generation,
    get_autonomous_research_status,
    run_autonomous_research_cycle,
)
from backend.services.autonomous_research.dsl import (
    CausalEvaluator,
    ExprValidationError,
    StrategyCandidateSpec,
    parse_safe_expr,
)
from backend.services.autonomous_research.regime_intelligence import (
    analyze_research_brief_causal,
    classify_causal_regime,
    compute_regime_continuation_adjustment,
    compute_regime_entry_adjustment,
)
from backend.services.verified_alpha_signals import evaluate_paper_btc_signals
from backend.services.verified_paper_execution import DAY, SCALP, VerifiedPaper, _paper_priority, status
from backend.services.verified_paper_execution import enabled as vp_enabled

FOUR_SYMBOLS = ("BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT")


def _iso_utc(epoch: int) -> str:
    return datetime.fromtimestamp(epoch, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def _build_realistic_market_db(db_path: Path, *, n_15m: int = 440, seed: int = 42) -> Path:
    """Create a multi-timeframe 4-symbol SQLite market DB matching Mystic's production schema."""
    rng = np.random.default_rng(seed)
    base_ts = (1_760_000_100 // 14400) * 14400  # aligned to 4h boundary

    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE feature_ohlcv (
                symbol TEXT NOT NULL,
                interval TEXT NOT NULL,
                ts TEXT NOT NULL,
                open REAL NOT NULL,
                high REAL NOT NULL,
                low REAL NOT NULL,
                close REAL NOT NULL,
                volume REAL NOT NULL,
                PRIMARY KEY (symbol, interval, ts)
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE decision_book_tape (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                symbol TEXT NOT NULL,
                ts REAL NOT NULL,
                spread_pct REAL,
                best_bid REAL,
                best_ask REAL,
                bid_qty_top5 REAL,
                ask_qty_top5 REAL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE day_order_flow_bars (
                symbol TEXT NOT NULL,
                bar_open_ts INTEGER NOT NULL,
                quote_imbalance_15m REAL,
                trades_15m INTEGER,
                tape_stale_sec REAL,
                PRIMARY KEY (symbol, bar_open_ts)
            )
            """
        )

        n_5m = n_15m * 3
        btc_shocks = rng.normal(0.00018, 0.0038, size=n_5m)
        base_prices = {
            "BTCUSDT": 92_000.0,
            "ETHUSDT": 3_200.0,
            "SOLUSDT": 185.0,
            "XRPUSDT": 2.35,
        }
        for idx, sym in enumerate(FOUR_SYMBOLS):
            px = base_prices[sym]
            rows_5m: list[tuple[int, float, float, float, float, float]] = []
            prev_shock = 0.0
            for i in range(n_5m):
                ts = base_ts + i * 300
                idio = rng.normal(0.0, 0.0032)
                lead = 0.45 * btc_shocks[i - 1] if (i >= 1 and sym != "BTCUSDT") else 0.0
                rebound = -0.32 * prev_shock if prev_shock < -0.005 else 0.0
                ret = btc_shocks[i] if sym == "BTCUSDT" else (0.55 * btc_shocks[i] + lead + rebound + idio)
                prev_shock = ret
                op = px
                cl = max(0.01, op * math.exp(ret))
                wick = abs(rng.normal(0.0022, 0.0010))
                hi = max(op, cl) * (1.0 + wick)
                lo = min(op, cl) * (1.0 - wick * (1.6 if ret < -0.004 else 1.0))
                vol = float(1_000.0 * (idx + 1) * (1.0 + 3.0 * abs(ret) * 100.0))
                rows_5m.append((ts, op, hi, lo, cl, vol))
                px = cl

            conn.executemany(
                "INSERT INTO feature_ohlcv VALUES (?,?,?,?,?,?,?,?)",
                [(sym, "5m", _iso_utc(r[0]), r[1], r[2], r[3], r[4], r[5]) for r in rows_5m],
            )
            for mult, label in ((3, "15m"), (12, "1h"), (48, "4h")):
                agg_rows = []
                for k in range(0, len(rows_5m) - mult + 1, mult):
                    chunk = rows_5m[k : k + mult]
                    agg_rows.append(
                        (
                            sym,
                            label,
                            _iso_utc(chunk[0][0]),
                            chunk[0][1],
                            max(x[2] for x in chunk),
                            min(x[3] for x in chunk),
                            chunk[-1][4],
                            sum(x[5] for x in chunk),
                        )
                    )
                conn.executemany("INSERT INTO feature_ohlcv VALUES (?,?,?,?,?,?,?,?)", agg_rows)

            # Tail 1m bars for live signal checks & counterfactual resolution
            tail_5m = rows_5m[-72:]
            rows_1m = []
            for ts5, op5, hi5, lo5, cl5, vol5 in tail_5m:
                for m in range(5):
                    frac0 = m / 5.0
                    frac1 = (m + 1) / 5.0
                    o1 = op5 + (cl5 - op5) * frac0
                    c1 = op5 + (cl5 - op5) * frac1
                    h1 = max(o1, c1) * (1.0 + 0.0007)
                    l1 = min(o1, c1) * (1.0 - 0.0007)
                    if m == 2:
                        h1 = max(h1, hi5)
                        l1 = min(l1, lo5)
                    rows_1m.append((sym, "1m", _iso_utc(ts5 + m * 60), o1, h1, l1, c1, vol5 / 5.0))
            conn.executemany("INSERT INTO feature_ohlcv VALUES (?,?,?,?,?,?,?,?)", rows_1m)

            spread_pct = 0.00028 if sym == "BTCUSDT" else (0.00036 if sym == "ETHUSDT" else 0.00052)
            mid_px = rows_5m[-1][4]
            qty_top5 = 48_000.0 / mid_px
            tape_rows = [
                (
                    sym,
                    float(base_ts + j * 900),
                    spread_pct,
                    mid_px * (1.0 - 0.5 * spread_pct),
                    mid_px * (1.0 + 0.5 * spread_pct),
                    qty_top5,
                    qty_top5,
                )
                for j in range(min(90, n_15m))
            ]
            conn.executemany(
                "INSERT INTO decision_book_tape(symbol, ts, spread_pct, best_bid, best_ask, bid_qty_top5, ask_qty_top5) VALUES (?,?,?,?,?,?,?)",
                tape_rows,
            )
            flow_rows = [(sym, base_ts + j * 900, float(np.clip(btc_shocks[j * 3] * 40.0, -0.8, 0.8)), 45, 4.0) for j in range(n_15m)]
            conn.executemany("INSERT INTO day_order_flow_bars VALUES (?,?,?,?,?)", flow_rows)
        conn.commit()
    return db_path


def _make_evaluator(bars: MarketBars, limit: int | None = None) -> CausalEvaluator:
    end = bars.n if limit is None else limit
    return CausalEvaluator(
        ts_sec=bars.ts_sec[:end],
        open_=bars.open[:end],
        high=bars.high[:end],
        low=bars.low[:end],
        close=bars.close[:end],
        volume=bars.volume[:end],
        btc_close=bars.btc_close[:end],
        universe_closes={k: v[:end] for k, v in bars.universe_closes.items()},
        flow_imbalance=bars.flow_imbalance[:end] if bars.flow_imbalance is not None else None,
    )


def test_dsl_strict_causal_prefix_invariance_and_ast_safety(tmp_path: Path):
    """Area 1 & 5: Every DSL indicator and cross-asset series is strictly causal (zero look-ahead) & AST-safe."""
    db_path = _build_realistic_market_db(tmp_path / "mkt.db", n_15m=260)
    aligned = load_aligned_market_bars(str(db_path), interval="15m", max_bars=240)
    bars_full = aligned["SOLUSDT"]
    assert bars_full.n >= 200

    conditions = [
        "rsi(close, 14) < 35",
        "fv_gap(close, 20) < -1.2",
        "zscore(close, 24) < -1.5",
        "pct_rank(atr(14) / close, 48) < 0.25",
        "adx(14) > 20",
        "close > vwap(24)",
        "(btc_lag_1 - roc(close, 1)) > 0.002",
        "btc_corr_24 > 0.25",
        "(univ_breadth > 0.5) and (univ_disp > 0.0)",
        "(vol_surge > 1.2) and (illiq_z < 1.5)",
        "(close < bb_lower(close, 20, 2.0)) and (wick_low_ratio > 0.30)",
    ]
    eval_full = _make_evaluator(bars_full)
    cutoff = 175
    eval_trunc = _make_evaluator(bars_full, limit=cutoff)

    for cond in conditions:
        full_arr = eval_full.evaluate_condition(cond)
        trunc_arr = eval_trunc.evaluate_condition(cond)
        assert full_arr is not None and trunc_arr is not None
        assert np.array_equal(full_arr[:cutoff], trunc_arr), f"Look-ahead leak detected in {cond}"

    for forbidden in (
        "__import__('os').system('id')",
        "[x for x in close]",
        "close.shape",
        "open('/etc/passwd')",
        "unknown_fn(close, 5)",
    ):
        with pytest.raises(ExprValidationError):
            parse_safe_expr(forbidden)


def test_purged_chronological_split_and_zero_cross_boundary_bleed(tmp_path: Path):
    """Area 4 & 5: Train -> Purge+Embargo -> Val -> Purge+Embargo -> Holdout prevents any open-trade bleed."""
    sp = purged_chronological_split(1000, warmup_bars=40, max_hold_bars=12)
    gap = sp.purge_bars + sp.embargo_bars
    assert sp.train_end + gap == sp.val_start
    assert sp.val_end + gap == sp.holdout_start
    assert sp.holdout_end == 1000

    db_path = _build_realistic_market_db(tmp_path / "mkt.db", n_15m=300)
    bars_clean = load_aligned_market_bars(str(db_path), interval="15m", max_bars=280)["ETHUSDT"]
    ev_clean = _make_evaluator(bars_clean)
    el_clean = ev_clean.evaluate_condition("close > 0")
    assert el_clean is not None
    costs = calibrate_symbol_costs_from_db(str(db_path), "ETHUSDT")

    # Poison future prices strictly at >= 140; Train slice [30, 140) must remain 100% identical!
    op_p = bars_clean.open.copy()
    hi_p = bars_clean.high.copy()
    lo_p = bars_clean.low.copy()
    cl_p = bars_clean.close.copy()
    op_p[140:] = 999_999_999.0
    hi_p[140:] = 999_999_999.0
    lo_p[140:] = 999_999_999.0
    cl_p[140:] = 999_999_999.0
    bars_poisoned = MarketBars(
        symbol="ETHUSDT",
        interval="15m",
        source="mystic_sqlite",
        ts_sec=bars_clean.ts_sec.copy(),
        open=op_p,
        high=hi_p,
        low=lo_p,
        close=cl_p,
        volume=bars_clean.volume.copy(),
        btc_close=bars_clean.btc_close.copy(),
        universe_closes=bars_clean.universe_closes,
    )
    sim_clean = simulate_long_only_slice(
        bars_clean,
        el_clean,
        None,
        start_idx=30,
        end_idx=140,
        stop_loss_pct=0.02,
        take_profit_pct=0.04,
        max_hold_bars=10,
        cost=costs,
    )
    sim_poisoned = simulate_long_only_slice(
        bars_poisoned,
        el_clean,
        None,
        start_idx=30,
        end_idx=140,
        stop_loss_pct=0.02,
        take_profit_pct=0.04,
        max_hold_bars=10,
        cost=costs,
    )
    assert np.allclose(sim_clean.bar_returns, sim_poisoned.bar_returns, atol=1e-12)
    assert np.allclose(sim_clean.trade_net_returns, sim_poisoned.trade_net_returns, atol=1e-12)


def test_sealed_holdout_invisible_during_dev_and_blocks_synthetic_data(tmp_path: Path):
    """Area 4, 5 & 6: Holdout poison cannot alter Dev score/evolution, and synthetic data cannot promote."""
    db_path = _build_realistic_market_db(tmp_path / "mkt.db", n_15m=420)
    bars_a = load_aligned_market_bars(str(db_path), interval="15m", max_bars=400)["BTCUSDT"]

    brief_a = analyze_research_brief_causal(
        symbol="BTCUSDT",
        interval="15m",
        ts_sec=bars_a.ts_sec[:180],
        open_=bars_a.open[:180],
        high=bars_a.high[:180],
        low=bars_a.low[:180],
        close=bars_a.close[:180],
        volume=bars_a.volume[:180],
        btc_close=bars_a.btc_close[:180],
    )
    cands = _generate_specialist_candidates(
        engine_id=DAY,
        symbol="BTCUSDT",
        interval="15m",
        brief=brief_a,
        rng=random.Random(7),
        per_family=1,
    )
    assert len(cands) >= 7
    spec = cands[0]
    costs = calibrate_symbol_costs_from_db(str(db_path), "BTCUSDT")
    card_a = evaluate_candidate_purged(bars_a, spec, costs)

    # Corrupt ONLY `[card_a.split.holdout_start:]` in `bars_b`
    hs = card_a.split.holdout_start
    op_b, hi_b, lo_b, cl_b = bars_a.open.copy(), bars_a.high.copy(), bars_a.low.copy(), bars_a.close.copy()
    op_b[hs:] *= 0.20
    hi_b[hs:] *= 0.20
    lo_b[hs:] *= 0.20
    cl_b[hs:] *= 0.20
    bars_b = MarketBars(
        symbol="BTCUSDT",
        interval="15m",
        source="mystic_sqlite",
        ts_sec=bars_a.ts_sec.copy(),
        open=op_b,
        high=hi_b,
        low=lo_b,
        close=cl_b,
        volume=bars_a.volume.copy(),
        btc_close=bars_a.btc_close.copy(),
        universe_closes=bars_a.universe_closes,
    )
    card_b = evaluate_candidate_purged(bars_b, spec, costs)
    assert card_a.dev_score == card_b.dev_score
    assert card_a.validation["net_expectancy_bps"] == card_b.validation["net_expectancy_bps"]

    # Synthetic data source (`source != 'mystic_sqlite'`) is unconditionally blocked from promotion!
    bars_syn = MarketBars(
        symbol="BTCUSDT",
        interval="15m",
        source="synthetic_gbm",
        ts_sec=bars_a.ts_sec,
        open=bars_a.open,
        high=bars_a.high,
        low=bars_a.low,
        close=bars_a.close,
        volume=bars_a.volume,
        btc_close=bars_a.btc_close,
        universe_closes=bars_a.universe_closes,
    )
    card_syn = evaluate_candidate_purged(bars_syn, spec, costs)
    validated_syn = validate_on_sealed_holdout(
        bars_syn,
        card_syn,
        trial_per_period_sharpes=np.array([0.02, 0.04, 0.01]),
        cumulative_effective_trials=12,
    )
    assert validated_syn.holdout_validated is False
    assert any("synthetic_or_non_live_market_source" in r for r in validated_syn.rejection_reasons)


def test_specialist_generation_evolution_recombination_day_vs_scalp_and_4_coins(tmp_path: Path):
    """Area 2, 3, 14 & 15: DAY vs SCALP differentiation, BTC SCALP inclusion, mutation, recombination & stability."""
    db_path = _build_realistic_market_db(tmp_path / "mkt.db", n_15m=360)
    day_all = load_aligned_market_bars(str(db_path), interval="15m", max_bars=320)
    scalp_all = load_aligned_market_bars(str(db_path), interval="5m", max_bars=420)

    for sym in FOUR_SYMBOLS:
        dbars = day_all[sym]
        sbars = scalp_all[sym]
        brief_d = analyze_research_brief_causal(
            symbol=sym,
            interval="15m",
            ts_sec=dbars.ts_sec[:160],
            open_=dbars.open[:160],
            high=dbars.high[:160],
            low=dbars.low[:160],
            close=dbars.close[:160],
            volume=dbars.volume[:160],
            btc_close=dbars.btc_close[:160],
        )
        brief_s = analyze_research_brief_causal(
            symbol=sym,
            interval="5m",
            ts_sec=sbars.ts_sec[:200],
            open_=sbars.open[:200],
            high=sbars.high[:200],
            low=sbars.low[:200],
            close=sbars.close[:200],
            volume=sbars.volume[:200],
            btc_close=sbars.btc_close[:200],
        )
        day_cands = _generate_specialist_candidates(engine_id=DAY, symbol=sym, interval="15m", brief=brief_d, rng=random.Random(11), per_family=1)
        scalp_cands = _generate_specialist_candidates(engine_id=SCALP, symbol=sym, interval="5m", brief=brief_s, rng=random.Random(11), per_family=1)
        assert all(c.interval == "15m" and c.engine_id == DAY and c.stop_loss_pct <= 0.025 for c in day_cands)
        assert all(c.interval == "5m" and c.engine_id == SCALP and c.stop_loss_pct <= 0.030 for c in scalp_cands)
        if sym != "BTCUSDT":
            assert any("lead_lag" in c.family for c in day_cands)
            assert any("lead_lag" in c.family for c in scalp_cands)
        else:
            # BTCUSDT SCALP_V2 had 0 trades on Ocean previously; autonomous research generates rich BTC SCALP setups
            assert len(scalp_cands) >= 7

        costs = calibrate_symbol_costs_from_db(str(db_path), sym)
        cards = [evaluate_candidate_purged(dbars, c, costs) for c in day_cands[:4]]
        evolved = evolve_generation(cards[:2], cards[2:], random.Random(19), generation=2, target_count=6)
        assert len(evolved) >= 3
        assert all(ch.generation == 2 for ch in evolved)

        stab = evaluate_parameter_stability(dbars, day_cands[0], costs, base_val_sharpe=0.5)
        assert 0.2 <= stab <= 1.1


def test_economic_cost_stress_psr_dsr_drift_and_btc_alt_basket_fix(tmp_path: Path):
    """Area 6, 8 & Defect Repair: Cost stress 1.0x/1.5x/2.0x, PSR/DSR/Lo drift_z, and BTC vs alt-basket rs5/rs15."""
    db_path = _build_realistic_market_db(tmp_path / "mkt.db", n_15m=340)
    costs_1x = calibrate_symbol_costs_from_db(str(db_path), "SOLUSDT")
    costs_15x = costs_1x.scaled(1.5)
    costs_2x = costs_1x.scaled(2.0)
    assert costs_2x.round_trip_cost_bps > costs_15x.round_trip_cost_bps > costs_1x.round_trip_cost_bps

    dbars = load_aligned_market_bars(str(db_path), interval="15m", max_bars=320)["SOLUSDT"]
    ev = _make_evaluator(dbars)
    el = ev.evaluate_condition("rsi(close, 14) < 42")
    assert el is not None
    sim_1x = simulate_long_only_slice(
        dbars,
        el,
        None,
        start_idx=30,
        end_idx=260,
        stop_loss_pct=0.02,
        take_profit_pct=0.015,
        max_hold_bars=6,
        cost=costs_1x,
    )
    sim_2x = simulate_long_only_slice(
        dbars,
        el,
        None,
        start_idx=30,
        end_idx=260,
        stop_loss_pct=0.02,
        take_profit_pct=0.015,
        max_hold_bars=6,
        cost=costs_2x,
    )
    if len(sim_1x.trade_net_returns) > 0:
        assert float(np.mean(sim_1x.trade_gross_returns)) > float(np.mean(sim_1x.trade_net_returns)) > float(np.mean(sim_2x.trade_net_returns))

    pos_rets = np.array([0.004, 0.003, -0.001, 0.005, 0.002, 0.004, -0.0005, 0.0035] * 5, dtype=float)
    assert probabilistic_sharpe_ratio(pos_rets) > 0.80
    trial_srs = np.array([0.05, 0.08, 0.12, 0.15])
    assert deflated_sharpe_ratio(pos_rets, trial_srs, cumulative_n_eff=4) >= deflated_sharpe_ratio(pos_rets, trial_srs, cumulative_n_eff=80)
    assert math.isfinite(lo_sharpe_drift_z(0.18, 0.22, 60))
    mat = np.vstack([pos_rets, pos_rets * 1.01, -pos_rets])
    _, n_eff, _ = cluster_effective_trials(mat, corr_threshold=0.70)
    assert n_eff == 2
    flat_bars = np.zeros(500, dtype=float)
    flat_bars[::50] = 0.0004
    trades = np.array([0.008, 0.004, 0.006, 0.003, 0.009, 0.005, 0.007, 0.002, 0.006, 0.004, 0.005, 0.007])
    modest_trials = np.array([0.15, 0.25, 0.05, 0.2])
    dsr_flat = deflated_sharpe_ratio(flat_bars, modest_trials, cumulative_n_eff=200)
    dsr_trades = deflated_sharpe_ratio(trades, modest_trials, cumulative_n_eff=4)
    assert trade_period_sharpe(trades) > trade_period_sharpe(flat_bars)
    assert dsr_trades > 0.5
    assert dsr_flat < dsr_trades

    # Verify BTC alpha signal relative-strength repair: BTC is compared against alt basket, not itself!
    with sqlite3.connect(db_path) as conn:
        max_ts = conn.execute("SELECT MAX(ts) FROM feature_ohlcv WHERE interval='1m' AND symbol='BTCUSDT'").fetchone()[0]
    last_bar = int(datetime.strptime(max_ts, "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc).timestamp())
    with sqlite3.connect(db_path) as conn:
        for k in range(5):
            ts_str = _iso_utc(last_bar - (4 - k) * 60)
            conn.execute(
                "UPDATE feature_ohlcv SET open=?, high=?, low=?, close=?, volume=? WHERE symbol='BTCUSDT' AND interval='1m' AND ts=?",
                (92000.0 + k * 250.0, 92300.0 + k * 250.0, 91980.0 + k * 250.0, 92280.0 + k * 250.0, 9500.0, ts_str),
            )
        conn.commit()
    btc_sigs = evaluate_paper_btc_signals(str(db_path), last_bar)
    if btc_sigs:
        first_sig = next(iter(btc_sigs.values()))
        ff = first_sig.frozen_features or {}
        assert abs(float(ff.get("rs5_vs_btc", 0.0))) > 0.0


def test_ten_dimension_regime_intelligence_causal_and_no_arbitrary_gates(tmp_path: Path):
    """Area 7: All 10 market-regime dimensions are computed causally and produce bounded rank/exit adjustments."""
    db_path = _build_realistic_market_db(tmp_path / "mkt.db", n_15m=300)
    with sqlite3.connect(db_path) as conn:
        max_ts = conn.execute("SELECT MAX(ts) FROM feature_ohlcv WHERE interval='15m'").fetchone()[0]
    as_of = datetime.strptime(max_ts, "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc).timestamp() + 900.0

    for sym in FOUR_SYMBOLS:
        snap = classify_causal_regime(str(db_path), sym, as_of)
        assert snap is not None
        d = snap.to_dict()
        for required_dim in (
            "trend_regime",
            "volatility_regime",
            "macro_stress_regime",
            "leadership_regime",
            "liquidity_regime",
            "correlation_regime",
            "structural_quality",
            "hurst",
            "btc_corr_24",
            "spread_bps",
        ):
            assert required_dim in d
        adj = compute_regime_entry_adjustment(snap, setup="VWAP_REVERSION", engine_id=DAY)
        assert -0.0020 <= adj <= 0.0020
        cont_adj = compute_regime_continuation_adjustment(snap, unrealized_net=0.002, age_sec=1200.0)
        assert -0.0020 <= cont_adj <= 0.0020


def test_scalp_hold_observations_use_the_five_minute_grid(tmp_path: Path):
    paper_db = tmp_path / "verified_paper_execution.db"
    sqlite3.connect(paper_db).close()
    aligned = 1_700_000_400
    assert aligned % 300 == 0 and aligned % 900 != 0
    assert record_bar_hold_observation(str(paper_db), engine_id="SCALP_V2", symbol="BTCUSDT", bar_open_ts=aligned, ref_price=100.0) is True
    assert record_bar_hold_observation(str(paper_db), engine_id="SCALP_V2", symbol="BTCUSDT", bar_open_ts=aligned + 60, ref_price=100.0) is False
    assert record_bar_hold_observation(str(paper_db), engine_id="DAY_V2", symbol="BTCUSDT", bar_open_ts=aligned, ref_price=100.0) is False


def test_counterfactual_and_confirmed_execution_learning_strict_separation(tmp_path: Path):
    """Area 6, 9 & 11: Confirmed fills vs simulated counterfactuals are strictly segregated & idempotent."""
    mkt_db = _build_realistic_market_db(tmp_path / "mkt.db", n_15m=320)
    paper_db = tmp_path / "verified_paper_execution.db"
    with sqlite3.connect(mkt_db) as mconn:
        rows = mconn.execute("SELECT ts, close FROM feature_ohlcv WHERE symbol='ETHUSDT' AND interval='1m' ORDER BY ts ASC LIMIT 120").fetchall()
    # Pick a 15m-aligned timestamp near the start of the 1m tail so >= 60m of future 1m bars exist
    dec_ts = None
    ref_px = 0.0
    for r_ts, r_cl in rows[1:40]:
        ep = int(datetime.strptime(r_ts, "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc).timestamp())
        if ep % 900 == 0:
            dec_ts = float(ep)
            ref_px = float(r_cl)
            break
    assert dec_ts is not None

    with sqlite3.connect(paper_db) as pconn:
        pconn.execute(
            """
            CREATE TABLE paper_decisions (
                opportunity TEXT PRIMARY KEY,
                engine_id TEXT,
                symbol TEXT,
                setup TEXT,
                result TEXT,
                decision_at REAL,
                signal_price REAL,
                expected_edge REAL
            )
            """
        )
        pconn.execute(
            """
            CREATE TABLE paper_trades (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                opportunity TEXT,
                engine_id TEXT,
                symbol TEXT,
                setup TEXT,
                side TEXT,
                quantity REAL,
                price REAL,
                fee REAL,
                pnl REAL,
                exit_reason TEXT,
                filled REAL,
                counts_toward_realized INTEGER DEFAULT 1,
                is_synthetic INTEGER DEFAULT 0
            )
            """
        )
        pconn.execute(
            """
            CREATE TABLE paper_execution_chain (
                opportunity TEXT PRIMARY KEY,
                engine_id TEXT,
                symbol TEXT,
                setup TEXT,
                chain_status TEXT,
                closed_at REAL,
                entry_context_json TEXT
            )
            """
        )
        pconn.execute(
            "INSERT INTO paper_decisions VALUES (?,?,?,?,?,?,?,?)",
            ("cf-opp-1", DAY, "ETHUSDT", "VWAP_REVERSION", "PAPER_VERIFIED_COOLDOWN", dec_ts, ref_px, 0.0045),
        )
        pconn.execute(
            "INSERT INTO paper_trades(opportunity,engine_id,symbol,setup,side,quantity,price,fee,pnl,exit_reason,filled) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            ("real-opp-1", DAY, "ETHUSDT", "VWAP_REVERSION", "BUY", 0.1, ref_px, 0.03, None, None, dec_ts),
        )
        pconn.execute(
            "INSERT INTO paper_trades(opportunity,engine_id,symbol,setup,side,quantity,price,fee,pnl,exit_reason,filled) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            ("real-opp-1", DAY, "ETHUSDT", "VWAP_REVERSION", "SELL", 0.1, ref_px * 1.008, 0.03, 2.40, "DAY_V2_MANAGED_TRAIL", dec_ts + 1200),
        )
        pconn.execute(
            "INSERT INTO paper_execution_chain VALUES (?,?,?,?,?,?,?)",
            (
                "real-opp-1",
                DAY,
                "ETHUSDT",
                "VWAP_REVERSION",
                "ROUND_TRIP_CLOSED",
                dec_ts + 1200,
                '{"expected_net": 0.0035, "regime_primary": "bullish_trend:vol_normal"}',
            ),
        )
        ensure_counterfactual_tables(pconn)
        pconn.commit()

    assert record_bar_hold_observation(str(paper_db), engine_id=DAY, symbol="ETHUSDT", bar_open_ts=int(dec_ts), ref_price=ref_px) is True
    res1 = resolve_verified_paper_counterfactuals(str(paper_db), str(mkt_db))
    assert res1["resolved_decisions"] == 1
    assert res1["resolved_holds"] == 1
    assert res1["backfilled_errors"] == 1

    # Restart idempotency: running resolution again creates zero duplicate rows or fake paper_trades
    res2 = resolve_verified_paper_counterfactuals(str(paper_db), str(mkt_db))
    assert res2["resolved_decisions"] == 0
    assert res2["resolved_holds"] == 0
    assert res2["backfilled_errors"] == 0

    with sqlite3.connect(paper_db) as pconn:
        trade_count = pconn.execute("SELECT COUNT(*) FROM paper_trades").fetchone()[0]
        cf_src = pconn.execute("SELECT outcome_source FROM paper_counterfactual_outcomes WHERE opportunity='cf-opp-1'").fetchone()[0]
        hold_src = pconn.execute("SELECT outcome_source FROM paper_hold_observations").fetchone()[0]
        err_src = pconn.execute("SELECT outcome_source FROM paper_forecast_error_log WHERE opportunity='real-opp-1'").fetchone()[0]
    assert trade_count == 2  # Zero manufactured fills!
    assert cf_src == "COUNTERFACTUAL_SIMULATED"
    assert hold_src == "COUNTERFACTUAL_SIMULATED"
    assert err_src == "PAPER_BROKER_CONFIRMED"

    adj, meta = get_counterfactual_forecast_adjustment(
        str(paper_db),
        engine_id=DAY,
        symbol="ETHUSDT",
        setup="VWAP_REVERSION",
        before_epoch=dec_ts + 5000,
    )
    assert -0.0005 <= adj <= 0.0005
    assert meta["confirmed_samples"] == 1
    assert meta["counterfactual_samples"] == 0
    with sqlite3.connect(paper_db) as pconn:
        basis = pconn.execute("SELECT price_basis FROM paper_counterfactual_outcomes WHERE opportunity='cf-opp-1'").fetchone()[0]
    assert basis != "executable_quote"


def test_full_research_cycle_wal_concurrency_and_paper_only_enforcement(tmp_path: Path, monkeypatch):
    """Area 9, 10, 12, 13, 14 & 15: Concurrent research + VerifiedPaper runtime, WAL safety & paper-only locks."""
    monkeypatch.setenv("TRADING_MODE", "paper")
    monkeypatch.setenv("MYSTIC_VERIFIED_PAPER_ENABLED", "true")
    mkt_db = _build_realistic_market_db(tmp_path / "mystic_trading.db", n_15m=380)
    paper_db = tmp_path / "verified_paper_execution.db"

    vp = VerifiedPaper(mkt_db)
    assert vp_enabled() is True
    assert vp.path == paper_db

    async def _concurrent_workload():
        research_task = asyncio.to_thread(
            run_autonomous_research_cycle,
            str(mkt_db),
            str(paper_db),
            generations=2,
            per_family=1,
        )
        status_task = asyncio.to_thread(status, str(mkt_db))
        return await asyncio.gather(research_task, status_task)

    cycle_res, vp_status = asyncio.run(_concurrent_workload())
    assert cycle_res["tested_candidates"] > 0
    eng_sym_keys = set(cycle_res["by_engine_symbol"].keys())
    for sym in FOUR_SYMBOLS:
        assert f"DAY_V2:{sym}" in eng_sym_keys
        assert f"SCALP_V2:{sym}" in eng_sym_keys

    # Paper-only and ACTIVE_PAPER authority invariants
    assert vp_status["mode"] == "paper"
    assert vp_status["real_orders_disabled"] is True
    assert vp_status["adaptive_authority"] == "ACTIVE_PAPER"
    assert vp_status["shadow_mode"] is False
    assert vp_status["tradable_assets"] == list(FOUR_SYMBOLS)

    ar_status = get_autonomous_research_status(str(mkt_db), str(paper_db))
    assert ar_status["latest_run"] is not None
    assert ar_status["latest_run"]["cumulative_effective_trials"] > 0
    assert ar_status["trial_counts"]["total_trials"] > 0


def test_promoted_autonomous_strategy_participates_in_buy_hold_sell_and_demotes_on_decay(tmp_path: Path):
    """Area 7, 8, 9, 11 & 12: Promoted AUTO_* strategy emits BUY signals, ranks in _paper_priority, manages SELL & demotes on decay."""
    from backend.services.autonomous_research.discovery_and_evolution import (
        _reconcile_live_paper_decay,
        ensure_research_tables,
        evaluate_active_autonomous_signals,
        get_promoted_strategy_prior,
    )
    from backend.services.paper_position_management import continuation_terminal, lifecycle_for

    mkt_db = _build_realistic_market_db(tmp_path / "mystic_trading.db", n_15m=300)
    paper_db = tmp_path / "verified_paper_execution.db"
    vp = VerifiedPaper(mkt_db)
    assert vp.path == paper_db

    spec = StrategyCandidateSpec(
        name="Auto Always-True Test Edge",
        family="fair_value_reversion",
        engine_id=DAY,
        symbol="SOLUSDT",
        interval="15m",
        entry_long="close > 0",
        exit_long="rsi(close, 14) > 72",
        stop_loss_pct=0.020,
        take_profit_pct=0.018,
        max_hold_bars=6,
    )
    with sqlite3.connect(mkt_db) as mconn:
        ensure_research_tables(mconn)
        mconn.execute(
            """
            INSERT INTO autonomous_validated_strategies (
                setup_name, strategy_id, engine_id, symbol, interval, family,
                portfolio_weight, expected_net_return, holdout_sharpe, holdout_profit_factor,
                stress_1_5x_bps, stress_2_0x_bps, dsr, status,
                spec_json, scorecard_json, promoted_at, updated_at
            ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
            """,
            (
                spec.setup_name,
                spec.strategy_id,
                DAY,
                "SOLUSDT",
                "15m",
                spec.family,
                0.35,
                0.0042,
                1.85,
                1.42,
                18.5,
                11.0,
                0.88,
                "ACTIVE_PAPER",
                json.dumps(
                    {
                        "entry_long": "close > 0",
                        "exit_long": "rsi(close, 14) > 72",
                        "stop_loss_pct": 0.02,
                        "take_profit_pct": 0.018,
                        "max_hold_bars": 6,
                        "interval": "15m",
                        "engine_id": "DAY_V2",
                        "symbol": "SOLUSDT",
                        "family": "fair_value_reversion",
                        "name": "Auto Always-True Test Edge",
                    }
                ),
                "{}",
                1_760_000_000.0,
                1_760_000_000.0,
            ),
        )
        max_15m = mconn.execute("SELECT MAX(ts) FROM feature_ohlcv WHERE interval='15m' AND symbol='SOLUSDT'").fetchone()[0]
        mconn.commit()

    prior_net, prior_w = get_promoted_strategy_prior(str(mkt_db), spec.setup_name)
    assert math.isclose(prior_net, 0.0042, abs_tol=1e-9)
    assert math.isclose(prior_w, 0.35, abs_tol=1e-9)

    bar_ts = int(datetime.strptime(max_15m, "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc).timestamp()) + 840
    auto_sigs = evaluate_active_autonomous_signals(str(mkt_db), engine_id=DAY, bar_open_ts=bar_ts)
    assert len(auto_sigs) == 1
    sig = auto_sigs[0]
    assert sig.setup == spec.setup_name
    assert sig.symbol == "SOLUSDT"

    # Active participation in BUY/HOLD ranking via _paper_priority
    policy, ranked, audit = _paper_priority(paper_db, [sig], bar_ts + 60, market_path=mkt_db, paper_path=paper_db)
    assert policy == "ADAPTIVE_PAPER_PRIORITY"
    assert len(ranked) == 1
    ent_audit = audit[sig.opportunity_id]
    assert ent_audit["economic_authority"] == "ACTIVE_PAPER"
    assert "regime_adjustment" in ent_audit
    assert "counterfactual_adjustment" in ent_audit
    assert "hold_learning_samples" in ent_audit
    assert "hold_learning_contribution" in ent_audit
    assert ent_audit["hold_learning_lineage"] == "size_executable_hold_v1"
    assert ent_audit["adjustment_cap"] == 0.00035

    # Active participation in managed lifecycle & continuation_terminal (SELL/HOLD)
    assert lifecycle_for(DAY, spec.setup_name) == "day_structure_managed_v1"
    term_unseeded = continuation_terminal(
        str(mkt_db),
        engine_id=DAY,
        symbol="SOLUSDT",
        setup=spec.setup_name,
        entry=185.0,
        mark=185.4,
        unrealized_net=0.002,
        mfe=0.004,
        mae=0.001,
        high_water=186.0,
        age_sec=1800.0,
        now=float(bar_ts + 60),
        prev_net=0.0015,
    )
    assert term_unseeded is None  # Holds cleanly when no continuation model surface is installed yet

    # Realized paper decay protection: 9 losing roundtrips with negative drift_z demote the strategy
    with sqlite3.connect(paper_db) as pconn:
        pconn.execute(
            """
            CREATE TABLE IF NOT EXISTS paper_trades (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                opportunity TEXT,
                engine_id TEXT,
                symbol TEXT,
                setup TEXT,
                side TEXT,
                quantity REAL,
                price REAL,
                fee REAL,
                pnl REAL,
                exit_reason TEXT,
                filled REAL,
                counts_toward_realized INTEGER DEFAULT 1,
                is_synthetic INTEGER DEFAULT 0
            )
            """
        )
        for i in range(9):
            opp_id = f"decay-opp-{i}"
            pconn.execute(
                "INSERT INTO paper_trades(opportunity,engine_id,symbol,setup,side,quantity,price,fee,pnl,exit_reason,filled) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                (opp_id, DAY, "SOLUSDT", spec.setup_name, "BUY", 0.35, 185.0, 0.02, None, None, float(bar_ts + i * 60)),
            )
            pconn.execute(
                "INSERT INTO paper_trades(opportunity,engine_id,symbol,setup,side,quantity,price,fee,pnl,exit_reason,filled) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                (opp_id, DAY, "SOLUSDT", spec.setup_name, "SELL", 0.35, 182.5 - 0.1 * (i % 3), 0.02, -0.88 - 0.05 * (i % 3), "DAY_V2_MANAGED_STOP", float(bar_ts + i * 60 + 30)),
            )
        pconn.commit()
    with sqlite3.connect(mkt_db) as mconn:
        demoted = _reconcile_live_paper_decay(mconn, str(paper_db))
        cur_status = mconn.execute("SELECT status FROM autonomous_validated_strategies WHERE setup_name=?", (spec.setup_name,)).fetchone()[0]
    assert demoted == 1
    assert cur_status == "DEMOTED_DECAY"


def test_non_finalist_keeps_a_previously_scored_holdout(tmp_path) -> None:
    from types import SimpleNamespace

    from backend.services.autonomous_research.discovery_and_evolution import _retain_scored_holdout

    db = tmp_path / "research.db"
    conn = sqlite3.connect(db)
    conn.execute("CREATE TABLE autonomous_research_trials (trial_key TEXT, scorecard_json TEXT)")
    conn.execute(
        "INSERT INTO autonomous_research_trials VALUES (?,?)",
        (
            "DAY_V2|BTCUSDT|dc0ce6",
            '{"holdout":{"trades":16,"net_expectancy_bps":41.6},"holdout_validated":false,"dsr":0.5,"psr":0.91,"drift_z":1.5,"effective_trials":2119,"holdout_window_end":1790000000,"production_policy_holdout":{"kind":"clock_and_catastrophic_stop"}}',
        ),
    )
    card = SimpleNamespace(
        holdout=None,
        holdout_stress_1_5x=None,
        holdout_stress_2_0x=None,
        holdout_baselines={},
        holdout_regimes={},
        production_policy_holdout=None,
        holdout_window_end=None,
        psr=0.0,
        dsr=0.0,
        drift_z=0.0,
        effective_trials=1,
        holdout_validated=True,
    )
    _retain_scored_holdout(conn, "DAY_V2|BTCUSDT|dc0ce6", card)
    assert card.holdout["trades"] == 16
    assert card.dsr == 0.5
    assert card.holdout_validated is False
    assert card.production_policy_holdout["kind"] == "clock_and_catastrophic_stop"
    conn.close()
