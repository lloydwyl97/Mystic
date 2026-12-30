"""Autonomous Multi-Role Strategy Discovery, Evolution, Validation & Active Paper Integration.

Coordinates 9 deterministic mathematical responsibilities without external LLM hallucinations:
  1. Market Intelligence: causal training-only research briefs + 10-dimension live regime state.
  2. Execution Analysis: diagnoses why Mystic's existing setups succeed or fail by symbol/regime/exit.
  3. Strategy Discovery: proposes distinct DAY_V2 (15m) & SCALP_V2 (5m) candidates independently per coin
     (BTCUSDT, ETHUSDT, SOLUSDT, XRPUSDT) across all 10 required alpha families:
       - Momentum & trend continuation
       - Mean reversion & shock-bar snapback
       - Volatility compression/expansion breakouts
       - Fair-value mispricing (`fv_gap` & VWAP reversion)
       - Market-regime adaptation
       - Seasonality & recurring session patterns
       - BTC-to-altcoin lead-lag catchup
       - Liquidity & order-flow absorption
       - Cross-asset correlation & dispersion
  4. Strategy Evolution: parameter mutation, regime/liquidity filter synthesis, two-parent AST recombination,
     and `±15%` parameter-perturbation stability checks — strictly on Development (`Train + Purged Val`).
  5. Independent Validation: one-shot purged & embargoed Holdout check at 1.0x, 1.5x, 2.0x costs + cumulative DSR.
  6. Portfolio Intelligence: correlation deduplication (`|corr| <= 0.70`) & inverse-volatility weighting.
  7. Risk Analysis: enforces authorized stop caps (`<= 2.5%` DAY, `<= 3.0%` SCALP) & drawdown limits.
  8. Continuous Learning: monitors real `VerifiedPaper` realized performance of promoted setups and demotes decay.
  9. System Coordination: persists full audit trail in SQLite WAL and emits active `VerifiedAlphaSignal` candidates.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import random
import re
import sqlite3
import time
from typing import Any

import numpy as np

from backend.services.autonomous_research.cost_and_validation import (
    CostAssumptions,
    EconomicScorecard,
    MarketBars,
    calibrate_symbol_costs_from_db,
    cluster_effective_trials,
    evaluate_candidate_purged,
    lo_sharpe_drift_z,
    load_aligned_market_bars,
    purged_chronological_split,
    trade_period_sharpe,
    validate_on_sealed_holdout,
)
from backend.services.autonomous_research.dsl import (
    CausalEvaluator,
    ExprValidationError,
    StrategyCandidateSpec,
)
from backend.services.autonomous_research.regime_intelligence import analyze_research_brief_causal
from backend.services.verified_alpha_signals import (
    VerifiedAlphaSignal,
    _compute_frozen_spec_features,
    _estimate_atr_15m,
    _load_closed_1m_bars,
)

logger = logging.getLogger(__name__)

UNIVERSE_SYMBOLS: tuple[str, ...] = ("BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT")

RESEARCH_SCHEMA = """
CREATE TABLE IF NOT EXISTS autonomous_research_runs (
    run_id INTEGER PRIMARY KEY AUTOINCREMENT,
    started_at REAL NOT NULL,
    finished_at REAL,
    engine_scope TEXT NOT NULL,
    tested_candidates INTEGER DEFAULT 0,
    dev_passed_count INTEGER DEFAULT 0,
    holdout_validated_count INTEGER DEFAULT 0,
    promoted_count INTEGER DEFAULT 0,
    demoted_count INTEGER DEFAULT 0,
    cumulative_effective_trials INTEGER DEFAULT 0,
    attribution_json TEXT,
    summary_json TEXT
);

CREATE TABLE IF NOT EXISTS autonomous_research_trials (
    trial_key TEXT PRIMARY KEY,
    strategy_id TEXT NOT NULL,
    setup_name TEXT NOT NULL,
    engine_id TEXT NOT NULL,
    symbol TEXT NOT NULL,
    interval TEXT NOT NULL,
    family TEXT NOT NULL,
    generation INTEGER NOT NULL,
    run_id INTEGER NOT NULL,
    dev_score REAL NOT NULL,
    dev_per_period_sharpe REAL NOT NULL,
    val_expectancy_bps REAL NOT NULL,
    stress_1_5x_expectancy_bps REAL NOT NULL,
    stress_2_0x_expectancy_bps REAL NOT NULL,
    holdout_expectancy_bps REAL,
    holdout_sharpe REAL,
    dsr REAL,
    dev_passed INTEGER NOT NULL DEFAULT 0,
    holdout_validated INTEGER NOT NULL DEFAULT 0,
    spec_json TEXT NOT NULL,
    scorecard_json TEXT NOT NULL,
    recorded_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_auto_trials_sym_eng
    ON autonomous_research_trials(engine_id, symbol, holdout_validated, dev_score DESC);

CREATE TABLE IF NOT EXISTS autonomous_validated_strategies (
    setup_name TEXT PRIMARY KEY,
    strategy_id TEXT NOT NULL UNIQUE,
    engine_id TEXT NOT NULL,
    symbol TEXT NOT NULL,
    interval TEXT NOT NULL,
    family TEXT NOT NULL,
    portfolio_weight REAL NOT NULL DEFAULT 0.25,
    expected_net_return REAL NOT NULL,
    holdout_sharpe REAL NOT NULL,
    holdout_profit_factor REAL NOT NULL,
    stress_1_5x_bps REAL NOT NULL,
    stress_2_0x_bps REAL NOT NULL,
    dsr REAL NOT NULL,
    status TEXT NOT NULL DEFAULT 'ACTIVE_PAPER'
        CHECK(status IN ('ACTIVE_PAPER', 'DEMOTED_DECAY')),
    demotion_reason TEXT,
    spec_json TEXT NOT NULL,
    scorecard_json TEXT NOT NULL,
    promoted_at REAL NOT NULL,
    updated_at REAL NOT NULL,
    paper_closed_trades INTEGER NOT NULL DEFAULT 0,
    paper_realized_net_sum REAL NOT NULL DEFAULT 0.0
);
CREATE INDEX IF NOT EXISTS idx_auto_valid_active
    ON autonomous_validated_strategies(status, engine_id, symbol);
"""

_NUM_LITERAL_RE = re.compile(r"(?<![\w.])(\d+(?:\.\d+)?)")
_CALENDAR_GUARD_RE = re.compile(r"(dow|hour)\s*(?:==|>=|<=)\s*$")


def ensure_research_tables(conn: sqlite3.Connection) -> None:
    conn.executescript(RESEARCH_SCHEMA)


def is_autonomous_setup(setup: str | None) -> bool:
    return str(setup or "").strip().upper().startswith("AUTO_")


# ---------------------------------------------------------------------------
# Role 2: Execution Failure & Weakness Attribution
# ---------------------------------------------------------------------------


def diagnose_existing_strategy_weaknesses(paper_db_path: str | None) -> dict[str, Any]:
    """Analyze Mystic's realized `VerifiedPaper` trades to identify profitable vs losing behaviors."""
    diag: dict[str, Any] = {"by_setup": {}, "by_symbol_engine": {}, "weaknesses": [], "strengths": []}
    if not paper_db_path:
        return diag
    try:
        conn = sqlite3.connect(f"file:{paper_db_path}?mode=ro", uri=True, timeout=4.0)
        conn.row_factory = sqlite3.Row
    except sqlite3.Error:
        return diag
    try:
        tables = {str(r[0]) for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if "paper_trades" not in tables:
            return diag
        for r in conn.execute(
            """
            SELECT engine_id, setup, COUNT(*) AS sells,
                   SUM(CASE WHEN pnl > 0 THEN 1 ELSE 0 END) AS wins,
                   ROUND(SUM(pnl), 4) AS net_pnl, ROUND(SUM(fee), 4) AS fees
            FROM paper_trades
            WHERE side='SELL' AND COALESCE(counts_toward_realized,1)=1 AND COALESCE(is_synthetic,0)=0
            GROUP BY engine_id, setup
            """
        ):
            key = f"{r['engine_id']}:{r['setup']}"
            sells = int(r["sells"] or 0)
            wr = float(r["wins"] or 0) / sells if sells else 0.0
            net = float(r["net_pnl"] or 0.0)
            diag["by_setup"][key] = {"sells": sells, "win_rate": round(wr, 4), "net_pnl": net, "fees": float(r["fees"] or 0.0)}
            if sells >= 5 and net < -2.0:
                diag["weaknesses"].append({"key": key, "sells": sells, "win_rate": round(wr, 3), "net_pnl": net})
            elif sells >= 3 and net > 0.5:
                diag["strengths"].append({"key": key, "sells": sells, "win_rate": round(wr, 3), "net_pnl": net})

        for r in conn.execute(
            """
            SELECT engine_id, symbol, COUNT(*) AS sells,
                   SUM(CASE WHEN pnl > 0 THEN 1 ELSE 0 END) AS wins,
                   ROUND(SUM(pnl), 4) AS net_pnl
            FROM paper_trades
            WHERE side='SELL' AND COALESCE(counts_toward_realized,1)=1 AND COALESCE(is_synthetic,0)=0
            GROUP BY engine_id, symbol
            """
        ):
            sells = int(r["sells"] or 0)
            diag["by_symbol_engine"][f"{r['engine_id']}:{r['symbol']}"] = {
                "sells": sells,
                "win_rate": round(float(r["wins"] or 0) / sells, 4) if sells else 0.0,
                "net_pnl": float(r["net_pnl"] or 0.0),
            }
        # Flag symbol starvation (e.g., BTCUSDT having 0 SCALP_V2 trades)
        for sym in UNIVERSE_SYMBOLS:
            for eng in ("DAY_V2", "SCALP_V2"):
                if f"{eng}:{sym}" not in diag["by_symbol_engine"]:
                    diag["weaknesses"].append({"key": f"{eng}:{sym}", "sells": 0, "issue": "zero_executed_trades_starvation"})
    except sqlite3.Error:
        pass
    finally:
        conn.close()
    return diag


# ---------------------------------------------------------------------------
# Role 3: Multi-Family Hypothesis Generation (DAY_V2 vs SCALP_V2, Per Coin)
# ---------------------------------------------------------------------------


def _generate_specialist_candidates(
    *,
    engine_id: str,
    symbol: str,
    interval: str,
    brief: dict[str, Any],
    rng: random.Random,
    generation: int = 1,
    per_family: int = 2,
) -> list[StrategyCandidateSpec]:
    """Deterministically propose candidate strategies across all 9 core alpha families."""
    is_day = engine_id == "DAY_V2"
    holds = [4, 6, 10, 14] if is_day else [3, 4, 6]
    stops = [0.015, 0.020, 0.025] if is_day else [0.010, 0.015, 0.022]
    tps = [None, 0.012, 0.018, 0.025] if is_day else [None, 0.006, 0.009, 0.014]
    hl = max(12, min(80, round(float(brief.get("half_life_bars") or 30.0))))
    best_hr = int(brief.get("best_utc_hour") or 14)

    out: list[StrategyCandidateSpec] = []

    def _add(name: str, fam: str, entry: str, exit_r: str | None, thesis: str) -> None:
        try:
            out.append(
                StrategyCandidateSpec(
                    name=name[:110],
                    family=fam,
                    engine_id=engine_id,
                    symbol=symbol,
                    interval=interval,
                    entry_long=entry,
                    exit_long=exit_r,
                    stop_loss_pct=rng.choice(stops),
                    take_profit_pct=rng.choice(tps),
                    max_hold_bars=rng.choice(holds),
                    generation=generation,
                    thesis=thesis,
                )
            )
        except ExprValidationError:
            pass

    for _ in range(per_family):
        # 1. Momentum & Trend Continuation
        f_ema, s_ema = rng.choice([(8, 24), (12, 36), (16, 48), (20, 60)])
        adx_th = rng.choice([18, 22, 26])
        _add(
            f"{symbol} EMA({f_ema}/{s_ema}) ADX>{adx_th} Momentum",
            "momentum",
            f"ema(close,{f_ema}) > ema(close,{s_ema}) and adx(14) > {adx_th} and rising(ema(close,{f_ema}),3) and illiq_z < 2.0",
            f"close < ema(close,{f_ema})",
            "Trend continuation confirmed by directional strength and healthy liquidity.",
        )

        # 2. Mean Reversion & Shock Snapback
        rsi_p = rng.choice([4, 7, 14])
        rsi_lo = rng.choice([20, 25, 30, 34])
        sma_tr = rng.choice([40, 80, 120])
        if rng.random() < 0.5:
            _add(
                f"{symbol} RSI({rsi_p})<{rsi_lo} Uptrend Dip Reversion",
                "mean_reversion",
                f"rsi(close,{rsi_p}) < {rsi_lo} and close > sma(close,{sma_tr}) and close > open",
                f"rsi(close,{rsi_p}) > 58",
                "Oversold short-horizon dip reclaiming green inside structural uptrend.",
            )
        else:
            z_th = rng.choice([1.6, 1.9, 2.2, 2.5])
            _add(
                f"{symbol} Shock Bar -{z_th}z Reversal",
                "mean_reversion",
                f"lag(zscore(ret,24),1) < -{z_th} and close > open and vol_surge > 1.1",
                "zscore(close,20) > 0.0",
                "Forced liquidation shock bar followed by immediate green absorption bar.",
            )

        # 3. Volatility Compression -> Expansion Breakout
        sq_s, sq_l = rng.choice([(10, 40), (12, 60), (16, 80)])
        sq_mult = rng.choice([0.72, 0.80, 0.88])
        brk_n = rng.choice([10, 16, 24])
        _add(
            f"{symbol} Vol Squeeze ({sq_s}/{sq_l}<{sq_mult}) Breakout({brk_n})",
            "vol_breakout",
            f"lag(stdev(ret,{sq_s}),1) < lag(stdev(ret,{sq_l}),1) * {sq_mult} and close > lag(highest(high,{brk_n}),1) and vol_surge > 1.15",
            f"close < ema(close,{brk_n})",
            "Volatility compression followed by volume-confirmed range expansion.",
        )

        # 4. Fair-Value Mispricing (`fv_gap` & VWAP discount)
        fv_n = rng.choice([hl, 30, 48, 72])
        fv_z = rng.choice([1.6, 2.0, 2.4])
        if rng.random() < 0.55:
            _add(
                f"{symbol} Fair-Value Gap({fv_n}) <-{fv_z}z Reclaim",
                "fair_value",
                f"fv_gap(close,{fv_n}) < -{fv_z} and rising(close,1) and illiq_z < 1.8",
                f"fv_gap(close,{fv_n}) > -0.2",
                "Statistical mispricing below rolling OLS fair value reverting toward equilibrium.",
            )
        else:
            vw_n = rng.choice([20, 36, 60])
            disc = rng.choice([0.992, 0.988, 0.984] if not is_day else [0.988, 0.982, 0.975])
            _add(
                f"{symbol} VWAP({vw_n}) Discount Reclaim",
                "fair_value",
                f"lag(close,1) < lag(vwap({vw_n}),1) * {disc} and close > open and vol_surge > 1.1",
                f"close > vwap({vw_n})",
                "Volume-weighted value discount snapped up with active buyer turn.",
            )

        # 5. Market-Regime Adaptation
        reg_n = rng.choice([48, 72, 96])
        z_m = rng.choice([12, 20])
        _add(
            f"{symbol} Calm-Regime Pullback Carry (SMA{reg_n})",
            "regime_adaptive",
            f"close > sma(close,{reg_n}) and stdev(ret,16) < stdev(ret,64) * 1.15 and zscore(close,{z_m}) < -1.0 and close > open",
            f"zscore(close,{z_m}) > 0.6 or stdev(ret,16) > stdev(ret,64) * 1.6",
            "Pullback entry restricted to non-panicking trend regimes; exits on volatility shock.",
        )

        # 6. Seasonality & Recurring Session Patterns
        hr_prev = (best_hr - 1) % 24
        _add(
            f"{symbol} UTC {best_hr:02d}h Session Drift + Trend",
            "seasonality",
            f"(hour == {hr_prev} or hour == {best_hr}) and close > ema(close,40) and roc(close,4) > -0.004 and illiq_z < 1.5",
            "roc(close,3) < -0.005",
            "Recurring intraday session liquidity inflow aligned with positive medium-term drift.",
        )

        # 7. BTC-to-Altcoin Lead-Lag (or BTC Breadth Impulse for BTCUSDT)
        if symbol != "BTCUSDT":
            btc_th = rng.choice([0.0035, 0.005, 0.007] if not is_day else [0.005, 0.007, 0.009])
            lag_th = rng.choice([0.002, 0.003, 0.0045])
            lb_col = rng.choice([("btc_roc_3", "btc_lag_3"), ("btc_roc_5", "btc_lag_6")])
            _add(
                f"{symbol} BTC Lead-Lag ({lb_col[0]}>{btc_th * 1e4:.0f}bp)",
                "btc_lead_lag",
                f"{lb_col[0]} > {btc_th} and {lb_col[1]} > {lag_th} and btc_corr_24 > 0.35 and close > open",
                "roc(close,2) < -0.004",
                "BTC impulse leadership while correlated altcoin lags and begins catching up.",
            )
        else:
            imp_n = rng.choice([3, 5, 8])
            imp_th = rng.choice([0.0035, 0.005, 0.0065] if not is_day else [0.005, 0.0075, 0.010])
            _add(
                f"BTCUSDT Breadth-Confirmed Impulse({imp_n})",
                "btc_lead_lag",
                f"roc(close,{imp_n}) > {imp_th} and univ_breadth >= 0.5 and vol_surge > 1.2 and wick_high_ratio < 0.45",
                f"close < ema(close,{max(8, imp_n * 3)})",
                "BTC breakout impulse confirmed by cross-market breadth and clean upper-wick close.",
            )

        # 8. Liquidity & Order-Flow Absorption
        wick_th = rng.choice([0.42, 0.50, 0.58])
        vs_th = rng.choice([1.25, 1.5, 1.8])
        _add(
            f"{symbol} Lower-Wick Absorption ({wick_th:.2f}, vol>{vs_th}x)",
            "liquidity_orderflow",
            f"wick_low_ratio > {wick_th} and vol_surge > {vs_th} and flow_imb > 0.05 and zscore(close,20) < -0.6 and illiq_z < 2.0",
            "zscore(close,20) > 0.4",
            "High-volume aggressive resting-bid absorption on downward sweep with positive close turn.",
        )

        # 9. Cross-Asset Correlation & Dispersion Reversion
        corr_min = rng.choice([0.50, 0.65])
        _add(
            f"{symbol} High-Beta Breadth Lag Catchup",
            "cross_asset_corr",
            f"univ_breadth >= 0.75 and btc_corr_24 > {corr_min} and zscore(ret,16) < -0.4 and close > ema(close,48)",
            "zscore(ret,16) > 1.1",
            "Broad crypto advance where tightly correlated asset temporarily lagged peers.",
        )

    return out


# ---------------------------------------------------------------------------
# Role 4: Strategy Evolution (Mutation + Two-Parent Recombination + Stability)
# ---------------------------------------------------------------------------


def _perturb_expr_numbers(expr: str | None, factor: float) -> str | None:
    if not expr:
        return expr

    def _sub(m: re.Match[str]) -> str:
        if _CALENDAR_GUARD_RE.search(expr[: m.start()]):
            return m.group(0)
        txt = m.group(1)
        if "." in txt:
            v = float(txt) * factor
            return f"{round(v, 4)}"
        iv = int(txt)
        if iv <= 2:
            return txt
        return str(min(400, max(2, round(iv * factor))))

    return _NUM_LITERAL_RE.sub(_sub, expr)


def evaluate_parameter_stability(
    bars: MarketBars,
    spec: StrategyCandidateSpec,
    cost_1x: CostAssumptions,
    base_val_sharpe: float,
) -> float:
    """Perturb numeric thresholds/periods by `-15%` and `+15%` on Development ONLY to measure parameter fragility."""
    if base_val_sharpe <= 0.05:
        return 0.25
    neighbor_sharpes: list[float] = []
    for fac in (0.85, 1.15):
        try:
            p_spec = StrategyCandidateSpec(
                name=f"{spec.name} [pert_{fac}]",
                family=spec.family,
                engine_id=spec.engine_id,
                symbol=spec.symbol,
                interval=spec.interval,
                entry_long=_perturb_expr_numbers(spec.entry_long, fac) or spec.entry_long,
                exit_long=_perturb_expr_numbers(spec.exit_long, fac),
                stop_loss_pct=min(0.025 if spec.engine_id == "DAY_V2" else 0.030, max(0.003, spec.stop_loss_pct * fac)),
                take_profit_pct=spec.take_profit_pct,
                max_hold_bars=max(2, round(spec.max_hold_bars * fac)),
                generation=spec.generation,
                thesis=spec.thesis,
            )
            p_card = evaluate_candidate_purged(bars, p_spec, cost_1x, min_dev_trades=6)
            neighbor_sharpes.append(float(p_card.validation.get("sharpe", 0.0)))
        except (ExprValidationError, ValueError):
            continue
    if not neighbor_sharpes:
        return 0.75
    positive_neighbors = sum(1 for s in neighbor_sharpes if s > 0.0) / len(neighbor_sharpes)
    mean_ratio = max(0.0, float(np.mean(neighbor_sharpes)) / max(base_val_sharpe, 0.1))
    return float(np.clip(0.5 * positive_neighbors + 0.5 * min(1.2, mean_ratio), 0.2, 1.1))


def evolve_generation(
    leaders: list[EconomicScorecard],
    near_misses: list[EconomicScorecard],
    rng: random.Random,
    *,
    generation: int,
    target_count: int = 12,
) -> list[StrategyCandidateSpec]:
    """Generate mutated and recombined offspring strictly from Development-period evidence."""
    parents = leaders + near_misses[:4]
    if not parents:
        return []
    children: list[StrategyCandidateSpec] = []
    attempts = 0
    while len(children) < target_count and attempts < target_count * 4:
        attempts += 1
        p1 = rng.choice(parents)
        s1 = p1.spec
        roll = rng.random()
        try:
            if roll < 0.45:
                # Operator 1: Coordinated numeric parameter mutation
                fac = rng.uniform(0.80, 1.25)
                new_entry = _perturb_expr_numbers(s1.entry_long, fac) or s1.entry_long
                new_exit = _perturb_expr_numbers(s1.exit_long, fac)
                children.append(
                    StrategyCandidateSpec(
                        name=f"{s1.name[:85]} [mut_g{generation}]",
                        family=s1.family,
                        engine_id=s1.engine_id,
                        symbol=s1.symbol,
                        interval=s1.interval,
                        entry_long=new_entry,
                        exit_long=new_exit,
                        stop_loss_pct=s1.stop_loss_pct,
                        take_profit_pct=s1.take_profit_pct,
                        max_hold_bars=max(2, min(36, round(s1.max_hold_bars * rng.choice([0.8, 1.0, 1.25])))),
                        generation=generation,
                        parent_ids=(s1.strategy_id,),
                        thesis=f"Parameter-evolved variant of {s1.strategy_id}. {s1.thesis}"[:300],
                    )
                )
            elif roll < 0.75 and len(parents) >= 2:
                # Operator 2: Two-parent AST clause recombination (crossover)
                p2 = rng.choice(parents)
                s2 = p2.spec
                if s2.strategy_id == s1.strategy_id:
                    continue
                clauses_2 = [c.strip() for c in s2.entry_long.split(" and ") if c.strip()]
                donor_clause = rng.choice(clauses_2)
                if donor_clause not in s1.entry_long:
                    recomb_entry = f"({s1.entry_long}) and ({donor_clause})"
                    children.append(
                        StrategyCandidateSpec(
                            name=f"{s1.family}+{s2.family} Recomb [g{generation}]"[:110],
                            family=f"{s1.family}_recomb",
                            engine_id=s1.engine_id,
                            symbol=s1.symbol,
                            interval=s1.interval,
                            entry_long=recomb_entry,
                            exit_long=s1.exit_long or s2.exit_long,
                            stop_loss_pct=min(s1.stop_loss_pct, s2.stop_loss_pct),
                            take_profit_pct=s1.take_profit_pct or s2.take_profit_pct,
                            max_hold_bars=round(0.5 * (s1.max_hold_bars + s2.max_hold_bars)),
                            generation=generation,
                            parent_ids=(s1.strategy_id, s2.strategy_id),
                            thesis=f"Recombined {s1.family} entry with {s2.family} filter.",
                        )
                    )
            else:
                # Operator 3: Targeted weakness repair (cost drag / drawdown / chop filter)
                reasons_txt = " ".join(p1.rejection_reasons)
                if "cost" in reasons_txt or "expectancy" in reasons_txt:
                    filt = "vol_surge > 1.25 and illiq_z < 1.4"
                    tag = "liq_edge_boost"
                elif "drawdown" in reasons_txt:
                    filt = "close > sma(close,60) and stdev(ret,12) < stdev(ret,60) * 1.3"
                    tag = "dd_regime_shield"
                else:
                    filt = "flow_imb > 0.0 and close > open"
                    tag = "orderflow_confirm"
                children.append(
                    StrategyCandidateSpec(
                        name=f"{s1.name[:80]} [{tag}]",
                        family=s1.family,
                        engine_id=s1.engine_id,
                        symbol=s1.symbol,
                        interval=s1.interval,
                        entry_long=f"({s1.entry_long}) and {filt}",
                        exit_long=s1.exit_long,
                        stop_loss_pct=max(0.008, s1.stop_loss_pct * 0.9),
                        take_profit_pct=s1.take_profit_pct,
                        max_hold_bars=s1.max_hold_bars,
                        generation=generation,
                        parent_ids=(s1.strategy_id,),
                        thesis=f"Targeted evolution ({tag}) addressing dev weakness. {s1.thesis}"[:300],
                    )
                )
        except ExprValidationError:
            continue
    return children


# ---------------------------------------------------------------------------
# Role 6 & 8: Portfolio Deduplication, Inverse-Vol Weighting & Decay Demotion
# ---------------------------------------------------------------------------


def _retain_scored_holdout(mconn: sqlite3.Connection, trial_key: str, card: EconomicScorecard) -> None:
    """Keep a prior sealed-holdout card when this cycle does not rescore it."""
    if card.holdout is not None:
        return
    row = mconn.execute("SELECT scorecard_json FROM autonomous_research_trials WHERE trial_key=?", (trial_key,)).fetchone()
    if row is None or not row[0]:
        return
    try:
        prior = json.loads(row[0])
    except json.JSONDecodeError:
        return
    if not isinstance(prior, dict) or not prior.get("holdout"):
        return
    card.holdout = prior.get("holdout")
    card.holdout_stress_1_5x = prior.get("holdout_stress_1_5x")
    card.holdout_stress_2_0x = prior.get("holdout_stress_2_0x")
    card.holdout_baselines = prior.get("holdout_baselines") or {}
    card.holdout_regimes = prior.get("holdout_regimes") or {}
    card.production_policy_holdout = prior.get("production_policy_holdout")
    card.holdout_window_end = prior.get("holdout_window_end")
    card.psr = float(prior.get("psr") or 0.0)
    card.dsr = float(prior.get("dsr") or 0.0)
    card.drift_z = float(prior.get("drift_z") or 0.0)
    card.effective_trials = int(prior.get("effective_trials") or 1)
    card.holdout_validated = bool(prior.get("holdout_validated"))


def _select_uncorrelated_inverse_vol(cards: list[EconomicScorecard], corr_cap: float = 0.70) -> list[tuple[EconomicScorecard, float]]:
    """Keep distinct uncorrelated holdout-validated strategies and assign inverse-volatility weights."""
    if not cards:
        return []
    ordered = sorted(
        cards,
        key=lambda c: (
            float((c.holdout or {}).get("net_expectancy_bps", 0.0)) * max(0.1, c.dsr),
            float((c.holdout or {}).get("sharpe", 0.0)),
        ),
        reverse=True,
    )
    kept: list[EconomicScorecard] = []
    for cand in ordered:
        r_c = cand.holdout_returns
        correlated = False
        for prev in kept:
            r_p = prev.holdout_returns
            m = min(len(r_c), len(r_p))
            if m > 15 and np.std(r_c[-m:]) > 1e-12 and np.std(r_p[-m:]) > 1e-12:
                corr = abs(float(np.corrcoef(r_c[-m:], r_p[-m:])[0, 1]))
                if corr > corr_cap:
                    correlated = True
                    break
        if not correlated:
            kept.append(cand)
    vols = [max(float(np.std(c.holdout_returns, ddof=1)), 1e-5) for c in kept]
    inv = np.asarray([1.0 / v for v in vols], dtype=np.float64)
    weights = inv / float(inv.sum())
    return [(card, round(min(0.45, float(w)), 4)) for card, w in zip(kept, weights, strict=False)]


def _reconcile_live_paper_decay(mconn: sqlite3.Connection, paper_db_path: str | None) -> int:
    """Update realized paper performance of promoted autonomous strategies and demote decayed ones."""
    if not paper_db_path:
        return 0
    demoted = 0
    try:
        pconn = sqlite3.connect(f"file:{paper_db_path}?mode=ro", uri=True, timeout=4.0)
    except sqlite3.Error:
        return 0
    try:
        has_trades = pconn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='paper_trades'").fetchone()
        if not has_trades:
            return 0
        active_rows = mconn.execute("SELECT setup_name, holdout_sharpe, scorecard_json FROM autonomous_validated_strategies WHERE status='ACTIVE_PAPER'").fetchall()
        now = time.time()
        for setup_name, _hold_sr, card_js in active_rows:
            sells = pconn.execute(
                """
                SELECT pnl, quantity, price FROM paper_trades
                WHERE setup=? AND side='SELL' AND COALESCE(counts_toward_realized,1)=1 AND COALESCE(is_synthetic,0)=0
                """,
                (str(setup_name),),
            ).fetchall()
            if not sells:
                continue
            rets = [float(r[0] or 0.0) / max(float(r[1] or 0.0) * float(r[2] or 0.0), 10.0) for r in sells]
            n_closed = len(rets)
            net_sum = sum(rets)
            demote_reason = None
            if n_closed >= 8:
                arr = np.asarray(rets, dtype=np.float64)
                sd = float(np.std(arr, ddof=1))
                live_per_sr = float(np.mean(arr) / sd) if sd > 1e-12 else (-1.0 if net_sum < 0 else 0.0)
                card_d = json.loads(card_js or "{}")
                ref_per_sr = float((card_d.get("holdout") or {}).get("per_period_sharpe", 0.05))
                z = lo_sharpe_drift_z(live_per_sr, ref_per_sr, n_closed)
                if float(np.mean(arr)) < -0.0015 and z < -2.0:
                    demote_reason = f"realized_paper_decay:mean={np.mean(arr) * 1e4:.1f}bps,drift_z={z:.2f},n={n_closed}"
            with mconn:
                if demote_reason:
                    mconn.execute(
                        """
                        UPDATE autonomous_validated_strategies
                        SET status='DEMOTED_DECAY', demotion_reason=?, paper_closed_trades=?,
                            paper_realized_net_sum=?, updated_at=?
                        WHERE setup_name=?
                        """,
                        (demote_reason, n_closed, net_sum, now, str(setup_name)),
                    )
                    demoted += 1
                else:
                    mconn.execute(
                        """
                        UPDATE autonomous_validated_strategies
                        SET paper_closed_trades=?, paper_realized_net_sum=?, updated_at=?
                        WHERE setup_name=?
                        """,
                        (n_closed, net_sum, now, str(setup_name)),
                    )
    except sqlite3.Error:
        pass
    finally:
        pconn.close()
    return demoted


# ---------------------------------------------------------------------------
# Role 9: Coordinated Autonomous Research Desk
# ---------------------------------------------------------------------------


class AutonomousResearchDesk:
    """Deterministic multi-role strategy discovery, evolution & purged-holdout validation coordinator."""

    def __init__(
        self,
        market_db_path: str,
        *,
        paper_db_path: str | None = None,
        seed: int = 20261215,
        generations: int = 3,
        per_family: int = 2,
        keep_top_dev: int = 5,
    ) -> None:
        self.market_db_path = str(market_db_path)
        self.paper_db_path = str(paper_db_path) if paper_db_path else None
        self.seed = int(seed)
        self.generations = max(1, int(generations))
        self.per_family = max(1, int(per_family))
        self.keep_top_dev = max(2, int(keep_top_dev))

    def run_cycle(
        self,
        *,
        bars_override: dict[str, dict[str, MarketBars]] | None = None,
        as_of_epoch: float | None = None,
    ) -> dict[str, Any]:
        t0 = time.time()
        mconn = sqlite3.connect(self.market_db_path, timeout=15.0)
        mconn.row_factory = sqlite3.Row
        ensure_research_tables(mconn)

        attribution = diagnose_existing_strategy_weaknesses(self.paper_db_path)
        demoted_count = _reconcile_live_paper_decay(mconn, self.paper_db_path)

        with mconn:
            cur = mconn.execute(
                "INSERT INTO autonomous_research_runs(started_at, engine_scope, attribution_json) VALUES (?,?,?)",
                (t0, "DAY_V2+SCALP_V2", json.dumps(attribution, separators=(",", ":"))),
            )
            run_id = int(cur.lastrowid)

        # Load historical trial per-period Sharpes for cumulative cross-cycle DSR!
        prior_rows = mconn.execute("SELECT dev_per_period_sharpe FROM autonomous_research_trials").fetchall()
        prior_sharpes = [float(r[0]) for r in prior_rows if r[0] is not None and math.isfinite(float(r[0]))]

        datasets: dict[str, dict[str, MarketBars]] = bars_override or {
            "DAY_V2": load_aligned_market_bars(self.market_db_path, interval="15m", max_bars=6000, as_of_epoch=as_of_epoch),
            "SCALP_V2": load_aligned_market_bars(self.market_db_path, interval="5m", max_bars=7500, as_of_epoch=as_of_epoch),
        }

        total_tested = 0
        total_dev_passed = 0
        total_holdout_passed = 0
        total_promoted = 0
        cumulative_eff_trials = max(1, len(prior_sharpes) // 3)
        per_engine_symbol_summary: dict[str, Any] = {}

        for engine_id, sym_bars_map in datasets.items():
            if not sym_bars_map:
                continue
            min_dev_trades = 10 if engine_id == "DAY_V2" else 14
            min_hold_trades = 4 if engine_id == "DAY_V2" else 6

            for symbol in UNIVERSE_SYMBOLS:
                bars = sym_bars_map.get(symbol)
                if bars is None or bars.n < 140:
                    continue
                rng = random.Random(f"{self.seed}:{engine_id}:{symbol}:{bars.n}")
                cost_1x = calibrate_symbol_costs_from_db(self.market_db_path, symbol, as_of_epoch=as_of_epoch)
                split_probe = purged_chronological_split(bars.n, warmup_bars=40, max_hold_bars=8)

                # STRICT CAUSALITY: Analyst brief sees ONLY `bars[:split_probe.train_end]`!
                brief = analyze_research_brief_causal(
                    symbol=symbol,
                    interval=bars.interval,
                    ts_sec=bars.ts_sec[: split_probe.train_end],
                    open_=bars.open[: split_probe.train_end],
                    high=bars.high[: split_probe.train_end],
                    low=bars.low[: split_probe.train_end],
                    close=bars.close[: split_probe.train_end],
                    volume=bars.volume[: split_probe.train_end],
                    btc_close=bars.btc_close[: split_probe.train_end],
                )

                seen_ids: set[str] = set()
                dev_cards: list[EconomicScorecard] = []

                # Re-evaluate previously promoted active strategies for this (engine, symbol)
                prev_champs = mconn.execute(
                    "SELECT spec_json FROM autonomous_validated_strategies WHERE engine_id=? AND symbol=? AND status='ACTIVE_PAPER'",
                    (engine_id, symbol),
                ).fetchall()
                champ_specs: list[StrategyCandidateSpec] = []
                for prow in prev_champs:
                    try:
                        cs = StrategyCandidateSpec.from_dict(json.loads(prow[0]))
                        if cs.strategy_id not in seen_ids:
                            seen_ids.add(cs.strategy_id)
                            champ_specs.append(cs)
                    except Exception:
                        continue

                for gen in range(1, self.generations + 1):
                    if gen == 1:
                        proposals = champ_specs + _generate_specialist_candidates(
                            engine_id=engine_id,
                            symbol=symbol,
                            interval=bars.interval,
                            brief=brief,
                            rng=rng,
                            generation=1,
                            per_family=self.per_family,
                        )
                    else:
                        ranked_dev = sorted(dev_cards, key=lambda c: c.dev_score, reverse=True)
                        leaders = [c for c in ranked_dev if c.dev_passed][: self.keep_top_dev] or ranked_dev[:3]
                        near = [c for c in ranked_dev if not c.dev_passed][:4]
                        proposals = evolve_generation(leaders, near, rng, generation=gen, target_count=10)

                    for cand_spec in proposals:
                        if cand_spec.strategy_id in seen_ids and cand_spec not in champ_specs:
                            continue
                        seen_ids.add(cand_spec.strategy_id)
                        try:
                            card = evaluate_candidate_purged(bars, cand_spec, cost_1x, min_dev_trades=min_dev_trades)
                        except Exception:
                            continue
                        dev_cards.append(card)
                        total_tested += 1
                        if card.dev_passed:
                            total_dev_passed += 1

                if not dev_cards:
                    continue

                # Cluster correlated trials on Development return streams + historical trials for honest DSR
                min_len = min(len(c.dev_returns) for c in dev_cards if len(c.dev_returns) > 10)
                ret_mat = np.vstack([c.dev_returns[-min_len:] for c in dev_cards if len(c.dev_returns) >= min_len])
                _cluster_srs, n_eff_local, labels = cluster_effective_trials(ret_mat, corr_threshold=0.70)
                for c, lab in zip([x for x in dev_cards if len(x.dev_returns) >= min_len], labels, strict=False):
                    c.cluster_id = int(lab)
                trade_sharpes = [trade_period_sharpe(c.dev_trade_returns) for c in dev_cards if len(c.dev_trade_returns) >= 3]
                all_trial_srs = np.asarray(trade_sharpes if len(trade_sharpes) >= 2 else [0.0, 0.0], dtype=np.float64)
                cum_eff = max(n_eff_local, len(prior_sharpes) // 3 + n_eff_local)
                cumulative_eff_trials = max(cumulative_eff_trials, cum_eff)

                # Pick best candidate per independent idea cluster from Development ONLY for Holdout check
                by_cluster: dict[int, EconomicScorecard] = {}
                for c in sorted(dev_cards, key=lambda x: x.dev_score, reverse=True):
                    ck = c.cluster_id if c.cluster_id >= 0 else hash(c.spec.strategy_id)
                    if ck not in by_cluster:
                        by_cluster[ck] = c
                finalists = sorted([c for c in by_cluster.values() if c.dev_passed], key=lambda x: x.dev_score, reverse=True)[: self.keep_top_dev]

                # Parameter stability check (still on Development ONLY!) + One-shot Sealed Holdout Validation
                holdout_winners: list[EconomicScorecard] = []
                already_scored: set[str] = set()
                for fin in finalists:
                    fin.param_stability_ratio = evaluate_parameter_stability(bars, fin.spec, cost_1x, float(fin.validation.get("sharpe", 0.0)))
                    prior_key = f"{engine_id}|{symbol}|{fin.spec.strategy_id}"
                    prior = mconn.execute("SELECT scorecard_json FROM autonomous_research_trials WHERE trial_key=?", (prior_key,)).fetchone()
                    prior_card = {}
                    if prior and prior[0]:
                        try:
                            prior_card = json.loads(prior[0])
                        except json.JSONDecodeError:
                            prior_card = {}
                    end_i = int(fin.split.holdout_end) - 1
                    window_end = int(bars.ts_sec[end_i]) if 0 <= end_i < len(bars.ts_sec) else None
                    if prior_card.get("holdout") and prior_card.get("holdout_window_end") == window_end:
                        already_scored.add(fin.spec.strategy_id)
                        fin.rejection_reasons.append("sealed_holdout_not_reopened")
                        continue
                    validate_on_sealed_holdout(
                        bars,
                        fin,
                        trial_per_period_sharpes=all_trial_srs,
                        cumulative_effective_trials=cum_eff,
                        min_holdout_trades=min_hold_trades,
                    )
                    if fin.holdout_validated:
                        holdout_winners.append(fin)
                        total_holdout_passed += 1
                submitted = {fin.spec.strategy_id for fin in finalists}
                for skipped in dev_cards:
                    if skipped.dev_passed and skipped.spec.strategy_id not in submitted and skipped.holdout is None:
                        skipped.rejection_reasons.append("not_submitted_to_holdout:correlated_or_lower_ranked_duplicate")

                # Portfolio correlation deduplication & inverse-volatility weighting
                weighted_winners = _select_uncorrelated_inverse_vol(holdout_winners, corr_cap=0.70)

                now_rec = time.time()
                with mconn:
                    for c in dev_cards:
                        if c.spec.strategy_id in already_scored:
                            continue
                        tkey = f"{engine_id}|{symbol}|{c.spec.strategy_id}"
                        _retain_scored_holdout(mconn, tkey, c)
                        mconn.execute(
                            """
                            INSERT OR REPLACE INTO autonomous_research_trials (
                                trial_key, strategy_id, setup_name, engine_id, symbol, interval,
                                family, generation, run_id, dev_score, dev_per_period_sharpe,
                                val_expectancy_bps, stress_1_5x_expectancy_bps, stress_2_0x_expectancy_bps,
                                holdout_expectancy_bps, holdout_sharpe, dsr, dev_passed,
                                holdout_validated, spec_json, scorecard_json, recorded_at
                            ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                            """,
                            (
                                tkey,
                                c.spec.strategy_id,
                                c.spec.setup_name,
                                engine_id,
                                symbol,
                                bars.interval,
                                c.spec.family,
                                c.spec.generation,
                                run_id,
                                float(c.dev_score),
                                float(c.validation.get("per_period_sharpe", 0.0)),
                                float(c.validation.get("net_expectancy_bps", 0.0)),
                                float((c.holdout_stress_1_5x or c.dev_stress_1_5x).get("net_expectancy_bps", 0.0)),
                                float((c.holdout_stress_2_0x or c.dev_stress_2_0x).get("net_expectancy_bps", 0.0)),
                                float(c.holdout["net_expectancy_bps"]) if c.holdout else None,
                                float(c.holdout["sharpe"]) if c.holdout else None,
                                float(c.dsr) if c.holdout else None,
                                int(c.dev_passed),
                                int(c.holdout_validated),
                                json.dumps(c.spec.to_dict(), separators=(",", ":")),
                                json.dumps(c.to_dict(), separators=(",", ":")),
                                now_rec,
                            ),
                        )

                    for win_card, port_w in weighted_winners:
                        assert win_card.holdout is not None
                        assert win_card.holdout_stress_1_5x is not None
                        assert win_card.holdout_stress_2_0x is not None
                        exp_net_frac = float(win_card.holdout["net_expectancy_bps"]) / 1e4
                        mconn.execute(
                            """
                            INSERT INTO autonomous_validated_strategies (
                                setup_name, strategy_id, engine_id, symbol, interval, family,
                                portfolio_weight, expected_net_return, holdout_sharpe, holdout_profit_factor,
                                stress_1_5x_bps, stress_2_0x_bps, dsr, status, spec_json, scorecard_json,
                                promoted_at, updated_at
                            ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,'ACTIVE_PAPER',?,?,?,?)
                            ON CONFLICT(setup_name) DO UPDATE SET
                                portfolio_weight=excluded.portfolio_weight,
                                expected_net_return=excluded.expected_net_return,
                                holdout_sharpe=excluded.holdout_sharpe,
                                holdout_profit_factor=excluded.holdout_profit_factor,
                                stress_1_5x_bps=excluded.stress_1_5x_bps,
                                stress_2_0x_bps=excluded.stress_2_0x_bps,
                                dsr=excluded.dsr,
                                status='ACTIVE_PAPER',
                                demotion_reason=NULL,
                                scorecard_json=excluded.scorecard_json,
                                updated_at=excluded.updated_at
                            """,
                            (
                                win_card.spec.setup_name,
                                win_card.spec.strategy_id,
                                engine_id,
                                symbol,
                                bars.interval,
                                win_card.spec.family,
                                float(port_w),
                                exp_net_frac,
                                float(win_card.holdout["sharpe"]),
                                float(win_card.holdout["profit_factor"]),
                                float(win_card.holdout_stress_1_5x["net_expectancy_bps"]),
                                float(win_card.holdout_stress_2_0x["net_expectancy_bps"]),
                                float(win_card.dsr),
                                json.dumps(win_card.spec.to_dict(), separators=(",", ":")),
                                json.dumps(win_card.to_dict(), separators=(",", ":")),
                                now_rec,
                                now_rec,
                            ),
                        )
                        total_promoted += 1

                best_dev = max(dev_cards, key=lambda x: x.dev_score)
                per_engine_symbol_summary[f"{engine_id}:{symbol}"] = {
                    "bars": bars.n,
                    "tested": len(dev_cards),
                    "dev_passed": sum(1 for x in dev_cards if x.dev_passed),
                    "holdout_validated": len(holdout_winners),
                    "promoted": len(weighted_winners),
                    "round_trip_cost_1x_bps": round(cost_1x.round_trip_cost_bps, 2),
                    "best_dev_setup": best_dev.spec.setup_name,
                    "best_val_gross_bps": best_dev.validation.get("gross_expectancy_bps", 0.0),
                    "best_val_net_1x_bps": best_dev.validation.get("net_expectancy_bps", 0.0),
                    "best_val_net_1_5x_bps": best_dev.dev_stress_1_5x.get("net_expectancy_bps", 0.0),
                    "best_val_net_2_0x_bps": best_dev.dev_stress_2_0x.get("net_expectancy_bps", 0.0),
                    "promoted_setups": [
                        {
                            "setup_name": wc.spec.setup_name,
                            "family": wc.spec.family,
                            "weight": pw,
                            "holdout_gross_bps": wc.holdout["gross_expectancy_bps"] if wc.holdout else 0.0,
                            "holdout_net_1x_bps": wc.holdout["net_expectancy_bps"] if wc.holdout else 0.0,
                            "holdout_net_1_5x_bps": wc.holdout_stress_1_5x["net_expectancy_bps"] if wc.holdout_stress_1_5x else 0.0,
                            "holdout_net_2_0x_bps": wc.holdout_stress_2_0x["net_expectancy_bps"] if wc.holdout_stress_2_0x else 0.0,
                            "holdout_sharpe": wc.holdout["sharpe"] if wc.holdout else 0.0,
                            "holdout_pf": wc.holdout["profit_factor"] if wc.holdout else 0.0,
                            "dsr": round(wc.dsr, 4),
                        }
                        for wc, pw in weighted_winners
                    ],
                }

        elapsed = round(time.time() - t0, 3)
        summary = {
            "run_id": run_id,
            "elapsed_sec": elapsed,
            "tested_candidates": total_tested,
            "dev_passed_count": total_dev_passed,
            "holdout_validated_count": total_holdout_passed,
            "promoted_count": total_promoted,
            "demoted_count": demoted_count,
            "cumulative_effective_trials": cumulative_eff_trials,
            "by_engine_symbol": per_engine_symbol_summary,
            "attribution": attribution,
        }
        with mconn:
            mconn.execute(
                """
                UPDATE autonomous_research_runs
                SET finished_at=?, tested_candidates=?, dev_passed_count=?,
                    holdout_validated_count=?, promoted_count=?, demoted_count=?,
                    cumulative_effective_trials=?, summary_json=?
                WHERE run_id=?
                """,
                (
                    time.time(),
                    total_tested,
                    total_dev_passed,
                    total_holdout_passed,
                    total_promoted,
                    demoted_count,
                    cumulative_eff_trials,
                    json.dumps(summary, separators=(",", ":")),
                    run_id,
                ),
            )
        mconn.close()
        return summary


def run_autonomous_research_cycle(
    market_db_path: str,
    paper_db_path: str | None = None,
    *,
    generations: int = 3,
    per_family: int = 2,
) -> dict[str, Any]:
    desk = AutonomousResearchDesk(
        market_db_path,
        paper_db_path=paper_db_path,
        seed=int(time.time() // 1800),
        generations=generations,
        per_family=per_family,
    )
    return desk.run_cycle()


# ---------------------------------------------------------------------------
# Active Paper Signal Emission & Prior Lookup (Participates in BUY/HOLD/SELL)
# ---------------------------------------------------------------------------


def get_promoted_strategy_prior(market_db_path: str | None, setup_name: str) -> tuple[float, float]:
    """Return `(expected_net_return, portfolio_weight)` for a promoted autonomous setup (`(0.0, 0.0)` if absent)."""
    if not market_db_path or not is_autonomous_setup(setup_name):
        return 0.0, 0.0
    try:
        conn = sqlite3.connect(f"file:{market_db_path}?mode=ro", uri=True, timeout=3.0)
    except sqlite3.Error:
        return 0.0, 0.0
    try:
        has_tbl = conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='autonomous_validated_strategies'").fetchone()
        if not has_tbl:
            return 0.0, 0.0
        row = conn.execute(
            "SELECT expected_net_return, portfolio_weight FROM autonomous_validated_strategies WHERE setup_name=? AND status='ACTIVE_PAPER'",
            (str(setup_name),),
        ).fetchone()
        if row is None:
            return 0.0, 0.0
        return float(row[0] or 0.0), float(row[1] or 0.25)
    except sqlite3.Error:
        return 0.0, 0.0
    finally:
        conn.close()


def evaluate_active_autonomous_signals(
    market_db_path: str,
    *,
    engine_id: str,
    bar_open_ts: int,
) -> list[VerifiedAlphaSignal]:
    """Causally evaluate active holdout-validated autonomous strategies at `bar_open_ts + 60`.

    Emits standard `VerifiedAlphaSignal` instances so promoted strategies flow through Mystic's
    exact same `_paper_priority`, simulated top-5 IOC orderbook walk, risk safeguards, and
    managed continuation exits alongside all existing authorized strategies.
    """
    decision_ts = int(bar_open_ts) + 60
    eng = str(engine_id or "").strip().upper()
    # DAY_V2 autonomous strategies evaluate on 15m bar closes (`decision_ts % 900 == 0`);
    # SCALP_V2 autonomous strategies evaluate on 5m bar closes (`decision_ts % 300 == 0`).
    if eng == "DAY_V2" and decision_ts % 900 != 0:
        return []
    if eng == "SCALP_V2" and decision_ts % 300 != 0:
        return []

    try:
        conn = sqlite3.connect(f"file:{market_db_path}?mode=ro", uri=True, timeout=4.0)
        conn.row_factory = sqlite3.Row
    except sqlite3.Error:
        return []
    try:
        has_tbl = conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='autonomous_validated_strategies'").fetchone()
        if not has_tbl:
            return []
        rows = conn.execute(
            "SELECT * FROM autonomous_validated_strategies WHERE engine_id=? AND status='ACTIVE_PAPER' ORDER BY expected_net_return DESC",
            (eng,),
        ).fetchall()
    except sqlite3.Error:
        return []
    finally:
        conn.close()

    if not rows:
        return []

    interval = "15m" if eng == "DAY_V2" else "5m"
    aligned = load_aligned_market_bars(market_db_path, interval=interval, max_bars=260, as_of_epoch=float(decision_ts))
    if not aligned:
        return []

    btc_1m = _load_closed_1m_bars(market_db_path, "BTCUSDT", limit=75, as_of=float(decision_ts))
    signals: list[VerifiedAlphaSignal] = []
    evaluators: dict[str, CausalEvaluator] = {}

    for row in rows:
        sym = str(row["symbol"] or "")
        mbars = aligned.get(sym)
        if mbars is None or mbars.n < 40:
            continue
        bar_sec = 900 if interval == "15m" else 300
        # Ensure latest bar in `mbars` actually closed at `decision_ts` (no stale trigger)
        if abs((float(mbars.ts_sec[-1]) + bar_sec) - float(decision_ts)) > bar_sec:
            continue
        ev = evaluators.get(sym)
        if ev is None:
            ev = CausalEvaluator(
                ts_sec=mbars.ts_sec,
                open_=mbars.open,
                high=mbars.high,
                low=mbars.low,
                close=mbars.close,
                volume=mbars.volume,
                btc_close=mbars.btc_close,
                universe_closes=mbars.universe_closes,
            )
            evaluators[sym] = ev
        try:
            spec = StrategyCandidateSpec.from_dict(json.loads(row["spec_json"]))
            cond = ev.evaluate_condition(spec.entry_long)
        except Exception:
            continue
        if cond is None or len(cond) == 0 or not bool(cond[-1]):
            continue

        alt_1m = btc_1m if sym == "BTCUSDT" else _load_closed_1m_bars(market_db_path, sym, limit=75, as_of=float(decision_ts))
        if eng == "DAY_V2" and mbars.n >= 15:
            from backend.services.day_v2.winner_contract import atr_from_bars

            day_bars = [{"high": float(mbars.high[i]), "low": float(mbars.low[i]), "close": float(mbars.close[i])} for i in range(mbars.n)]
            atr_15 = atr_from_bars(day_bars) or (float(mbars.close[-1]) * 0.006)
        else:
            atr_15 = _estimate_atr_15m(alt_1m) if len(alt_1m) >= 16 else float(mbars.close[-1]) * 0.006
        frozen = _compute_frozen_spec_features(btc_1m, alt_1m, int(bar_open_ts)) if (len(btc_1m) >= 62 and len(alt_1m) >= 62) else {}
        frozen = dict(frozen or {})
        close_px = float(mbars.close[-1])
        frozen.update(
            {
                "pm_lifecycle": "day_structure_managed_v1" if eng == "DAY_V2" else "scalp_managed_v1",
                "pm_anchor": close_px * (1.0 - float(spec.stop_loss_pct)),
                "pm_objective": close_px * (1.0 + float(spec.take_profit_pct or (spec.stop_loss_pct * 1.5))),
                "pm_atr": atr_15,
                "pm_atr_1h": atr_15 * 2.0,
                "pm_thesis": f"{spec.setup_name}:{spec.family}",
                "pm_feature_ts": float(decision_ts),
            }
        )
        bucket = int(bar_open_ts // bar_sec)
        opp_id = hashlib.sha1(f"{eng}:{sym}:{spec.setup_name}:{bucket}".encode()).hexdigest()[:16].upper()
        signals.append(
            VerifiedAlphaSignal(
                engine_id=eng,
                symbol=sym,
                setup=spec.setup_name,
                score=float(row["expected_net_return"] or 0.001) * float(row["portfolio_weight"] or 0.25),
                bar_open_ts=int(bar_open_ts),
                bar_close_ts=int(decision_ts),
                close_price=close_px,
                atr_15m=atr_15,
                detail=f"auto_validated family={spec.family} dsr={float(row['dsr'] or 0.0):.2f}",
                opportunity_id=opp_id,
                frozen_features=frozen,
            )
        )
    return signals


def get_autonomous_research_status(market_db_path: str, paper_db_path: str | None = None) -> dict[str, Any]:
    """Read-only diagnostic status of autonomous discovery, validation, regime & counterfactual learning."""
    from backend.services.autonomous_research.regime_intelligence import classify_causal_regime

    now = time.time()
    regimes = {}
    for sym in UNIVERSE_SYMBOLS:
        snap = classify_causal_regime(market_db_path, sym, now)
        if snap is not None:
            regimes[sym] = snap.to_dict()

    out: dict[str, Any] = {
        "mode": "paper",
        "adaptive_authority": "ACTIVE_PAPER",
        "shadow_mode": False,
        "regimes": regimes,
        "latest_run": None,
        "active_promoted_strategies": [],
        "demoted_strategies": [],
        "trial_counts": {"total_trials": 0, "dev_passed": 0, "holdout_validated": 0},
        "counterfactual_learning": {"resolved_decisions": 0, "resolved_holds": 0, "confirmed_forecast_errors": 0},
    }
    try:
        conn = sqlite3.connect(f"file:{market_db_path}?mode=ro", uri=True, timeout=4.0)
        conn.row_factory = sqlite3.Row
        try:
            tables = {str(r[0]) for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            if "autonomous_research_runs" in tables:
                r = conn.execute("SELECT * FROM autonomous_research_runs ORDER BY run_id DESC LIMIT 1").fetchone()
                if r:
                    d = dict(r)
                    for k in ("attribution_json", "summary_json"):
                        if d.get(k):
                            try:
                                d[k] = json.loads(d[k])
                            except ValueError:
                                pass
                    out["latest_run"] = d
            if "autonomous_research_trials" in tables:
                tc = conn.execute("SELECT COUNT(*), COALESCE(SUM(dev_passed),0), COALESCE(SUM(holdout_validated),0) FROM autonomous_research_trials").fetchone()
                if tc:
                    out["trial_counts"] = {
                        "total_trials": int(tc[0] or 0),
                        "dev_passed": int(tc[1] or 0),
                        "holdout_validated": int(tc[2] or 0),
                    }
            if "autonomous_validated_strategies" in tables:
                for vr in conn.execute(
                    """
                    SELECT setup_name, strategy_id, engine_id, symbol, interval, family,
                           portfolio_weight, expected_net_return, holdout_sharpe, holdout_profit_factor,
                           stress_1_5x_bps, stress_2_0x_bps, dsr, status, demotion_reason,
                           paper_closed_trades, paper_realized_net_sum, updated_at
                    FROM autonomous_validated_strategies
                    ORDER BY expected_net_return DESC
                    """
                ):
                    item = dict(vr)
                    if item["status"] == "ACTIVE_PAPER":
                        out["active_promoted_strategies"].append(item)
                    else:
                        out["demoted_strategies"].append(item)
        finally:
            conn.close()
    except sqlite3.Error:
        pass

    if paper_db_path:
        try:
            pconn = sqlite3.connect(f"file:{paper_db_path}?mode=ro", uri=True, timeout=4.0)
            try:
                ptables = {str(r[0]) for r in pconn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
                if "paper_counterfactual_outcomes" in ptables:
                    out["counterfactual_learning"]["resolved_decisions"] = int(pconn.execute("SELECT COUNT(*) FROM paper_counterfactual_outcomes").fetchone()[0])
                if "paper_hold_observations" in ptables:
                    out["counterfactual_learning"]["resolved_holds"] = int(pconn.execute("SELECT COUNT(*) FROM paper_hold_observations WHERE resolved_at IS NOT NULL").fetchone()[0])
                if "paper_forecast_error_log" in ptables:
                    from backend.services.autonomous_research.counterfactual_learning import forecast_lineage_counts

                    counts = forecast_lineage_counts(pconn)
                    out["counterfactual_learning"]["confirmed_forecast_errors"] = counts["paired_forecasts"]
                    out["counterfactual_learning"]["forecast_rows"] = counts["forecast_rows"]
                    out["counterfactual_learning"]["missing_forecasts"] = counts["missing_forecasts"]
            finally:
                pconn.close()
        except sqlite3.Error:
            pass
    return out
