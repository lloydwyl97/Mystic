#!/usr/bin/env python3
"""Read-only paper intelligence research.

Three studies, no trading writes:
1. Forecast component attribution
2. Continuation calibration
3. Pullback outcome classification

Uses only decision-time or already-recorded paper fields. Realized outcomes
are labels, never inputs to a live rule.
"""

from __future__ import annotations

import argparse
import json
import math
import sqlite3
from collections import defaultdict
from datetime import datetime, timezone
from statistics import mean, median
from typing import Any

COMPONENTS = (
    "posterior_estimate",
    "mtf_live_adjustment",
    "role_learned_adjustment",
    "regime_adjustment",
    "counterfactual_adjustment",
    "continuation_rank_pull",
    "continuation_advantage",
    "expected_net",
)

PULLBACK_CONTEXT = (
    "rebound_quality_score",
    "htf_trend_score",
    "broad_selling_pressure",
    "trend_efficiency_4h",
    "rs_short_1h",
    "rs_medium_4h",
    "momentum_score",
    "volume_accel",
    "order_flow_imbalance",
    "wick_absorption_15m",
    "continuation_score",
    "expected_net",
    "posterior_estimate",
)


def connect_ro(path: str) -> sqlite3.Connection:
    conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=30.0)
    conn.row_factory = sqlite3.Row
    return conn


def _f(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _parse_ts(raw: Any) -> float:
    if isinstance(raw, (int, float)):
        value = float(raw)
        return value / 1000.0 if value > 1e12 else value
    text = str(raw or "").strip()
    if not text:
        return 0.0
    try:
        return datetime.fromisoformat(text.replace("Z", "+00:00")).timestamp()
    except ValueError:
        return 0.0


def _iso(ts: float) -> str:
    return datetime.fromtimestamp(ts, timezone.utc).strftime("%H:%M:%S")


def spearman(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) < 3 or len(xs) != len(ys):
        return None

    def ranks(values: list[float]) -> list[float]:
        order = sorted(range(len(values)), key=lambda i: values[i])
        out = [0.0] * len(values)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
                j += 1
            avg = (i + j) / 2.0 + 1.0
            for k in range(i, j + 1):
                out[order[k]] = avg
            i = j + 1
        return out

    rx, ry = ranks(xs), ranks(ys)
    mx, my = mean(rx), mean(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry, strict=True))
    denx = math.sqrt(sum((a - mx) ** 2 for a in rx))
    deny = math.sqrt(sum((b - my) ** 2 for b in ry))
    if denx <= 0 or deny <= 0:
        return None
    return num / (denx * deny)


def reconstruct_components(ctx: dict[str, Any]) -> dict[str, float | None]:
    posterior = _f(ctx.get("posterior_estimate"))
    role = _f(ctx.get("role_learned_adjustment")) or 0.0
    regime = _f(ctx.get("regime_adjustment")) or 0.0
    counterfactual = _f(ctx.get("counterfactual_adjustment")) or 0.0
    pull = _f(ctx.get("continuation_rank_pull")) or 0.0
    expected = _f(ctx.get("expected_net"))
    live = _f(ctx.get("live_context_adjustment"))
    mtf = _f(ctx.get("mtf_live_adjustment"))
    if mtf is None and expected is not None and posterior is not None:
        mtf = expected - posterior - role - regime - counterfactual - pull
    return {
        "posterior_estimate": posterior,
        "mtf_live_adjustment": mtf,
        "live_context_adjustment": live,
        "role_learned_adjustment": role,
        "regime_adjustment": regime,
        "counterfactual_adjustment": counterfactual,
        "continuation_rank_pull": pull,
        "continuation_advantage": _f(ctx.get("continuation_advantage")),
        "expected_net": expected,
    }


def load_closed_trades(paper: sqlite3.Connection) -> list[dict[str, Any]]:
    buys = {row["opportunity"]: row for row in paper.execute("SELECT * FROM paper_trades WHERE side='BUY'")}
    out: list[dict[str, Any]] = []
    for sell in paper.execute("SELECT * FROM paper_trades WHERE side='SELL' ORDER BY id"):
        buy = buys.get(sell["opportunity"])
        if buy is None:
            continue
        chain = paper.execute(
            "SELECT entry_context_json, decision_at FROM paper_execution_chain WHERE opportunity=?",
            (sell["opportunity"],),
        ).fetchone()
        ctx = json.loads(chain["entry_context_json"] or "{}") if chain and chain["entry_context_json"] else {}
        forecast = paper.execute(
            "SELECT predicted_net, realized_net, mfe_pct, mae_pct, hold_seconds FROM paper_forecast_error_log WHERE opportunity=?",
            (sell["opportunity"],),
        ).fetchone()
        realized_net = _f(forecast["realized_net"]) if forecast else None
        if realized_net is None and buy["price"]:
            realized_net = float(sell["pnl"] or 0.0) / max(float(buy["quantity"]) * float(buy["price"]), 1e-12)
        opened = float(buy["filled"] or _parse_ts(buy["timestamp"]))
        closed = float(sell["filled"] or _parse_ts(sell["timestamp"]))
        out.append(
            {
                "opportunity": sell["opportunity"],
                "engine_id": sell["engine_id"],
                "symbol": sell["symbol"],
                "setup": sell["setup"],
                "opened": opened,
                "closed": closed,
                "pnl": float(sell["pnl"] or 0.0),
                "notional": float(buy["quantity"]) * float(buy["price"]),
                "exit_reason": sell["exit_reason"],
                "code_sha": sell["code_sha"],
                "realized_net": realized_net,
                "predicted_net": _f(forecast["predicted_net"]) if forecast else _f(ctx.get("expected_net")),
                "mfe_pct": _f(forecast["mfe_pct"]) if forecast else None,
                "mae_pct": _f(forecast["mae_pct"]) if forecast else None,
                "hold_seconds": _f(forecast["hold_seconds"]) if forecast else (closed - opened),
                "ctx": ctx,
                "components": reconstruct_components(ctx),
            }
        )
    return out


def _component_split(trades: list[dict[str, Any]], key: str) -> dict[str, Any]:
    paired = [(t["components"].get(key), t["realized_net"], t["pnl"]) for t in trades]
    paired = [(c, r, p) for c, r, p in paired if c is not None and r is not None]
    if len(paired) < 3:
        return {"n": len(paired), "usable": False}
    xs = [c for c, _, _ in paired]
    ys = [r for _, r, _ in paired]
    pos = [p for c, _, p in paired if c > 0]
    neg = [p for c, _, p in paired if c <= 0]
    sign_hits = sum(1 for c, r, _ in paired if (c > 0 and r > 0) or (c <= 0 and r <= 0))
    return {
        "n": len(paired),
        "usable": True,
        "spearman_vs_realized_net": None if spearman(xs, ys) is None else round(spearman(xs, ys), 4),
        "sign_agreement": round(sign_hits / len(paired), 4),
        "positive_n": len(pos),
        "positive_pnl": round(sum(pos), 4),
        "nonpositive_n": len(neg),
        "nonpositive_pnl": round(sum(neg), 4),
        "mean_when_positive": None if not pos else round(mean(pos), 4),
        "mean_when_nonpositive": None if not neg else round(mean(neg), 4),
    }


def study_forecast_attribution(trades: list[dict[str, Any]]) -> dict[str, Any]:
    by_setup: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_symbol: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for trade in trades:
        by_setup[trade["setup"]].append(trade)
        by_symbol[trade["symbol"]].append(trade)
    components = {key: _component_split(trades, key) for key in COMPONENTS}
    ranked = sorted(
        ((key, val) for key, val in components.items() if val.get("usable")),
        key=lambda item: abs(item[1].get("spearman_vs_realized_net") or 0.0),
        reverse=True,
    )
    midpoint = len(trades) // 2
    return {
        "n": len(trades),
        "components": components,
        "strongest_abs_spearman": [{"component": key, **val} for key, val in ranked[:5]],
        "by_setup": {setup: {key: _component_split(rows, key) for key in ("expected_net", "posterior_estimate", "mtf_live_adjustment")} for setup, rows in by_setup.items()},
        "by_symbol": {symbol: {key: _component_split(rows, key) for key in ("expected_net", "posterior_estimate", "mtf_live_adjustment")} for symbol, rows in by_symbol.items()},
        "first_half_expected": _component_split(trades[:midpoint], "expected_net") if midpoint >= 3 else {"usable": False},
        "second_half_expected": _component_split(trades[midpoint:], "expected_net") if len(trades) - midpoint >= 3 else {"usable": False},
        "posterior_nonpositive_share": round(
            sum(1 for t in trades if (t["components"].get("posterior_estimate") or 0.0) <= 0) / max(len(trades), 1),
            4,
        ),
    }


def study_continuation_calibration(paper: sqlite3.Connection, trades: list[dict[str, Any]]) -> dict[str, Any]:
    by_opp = {t["opportunity"]: t for t in trades}
    rows: list[dict[str, Any]] = []
    for decision in paper.execute("SELECT opportunity, evaluated_at, action, reason, unrealized_net, continuation_net FROM paper_position_decisions ORDER BY evaluated_at"):
        trade = by_opp.get(decision["opportunity"])
        if trade is None:
            continue
        unrealized = _f(decision["unrealized_net"])
        terminal = _f(decision["continuation_net"])
        realized = trade["realized_net"]
        if unrealized is None or terminal is None or realized is None:
            continue
        age = float(decision["evaluated_at"]) - float(trade["opened"])
        pred_remaining = terminal - unrealized
        real_remaining = realized - unrealized
        model_hold = terminal >= unrealized
        hold_was_better = realized >= unrealized
        rows.append(
            {
                "opportunity": trade["opportunity"],
                "symbol": trade["symbol"],
                "setup": trade["setup"],
                "age_sec": age,
                "unrealized_net": unrealized,
                "terminal": terminal,
                "realized_net": realized,
                "pred_remaining": pred_remaining,
                "real_remaining": real_remaining,
                "optimism": pred_remaining - real_remaining,
                "model_hold": model_hold,
                "hold_was_better": hold_was_better,
                "false_hold": model_hold and not hold_was_better,
                "false_exit_signal": (not model_hold) and hold_was_better,
            }
        )
    if not rows:
        return {"n": 0}

    def bucket(name: str, subset: list[dict[str, Any]]) -> dict[str, Any]:
        if not subset:
            return {"n": 0}
        return {
            "n": len(subset),
            "mean_optimism": round(mean(r["optimism"] for r in subset), 6),
            "median_optimism": round(median(r["optimism"] for r in subset), 6),
            "false_hold_rate": round(sum(1 for r in subset if r["false_hold"]) / len(subset), 4),
            "false_exit_rate": round(sum(1 for r in subset if r["false_exit_signal"]) / len(subset), 4),
            "mean_pred_remaining": round(mean(r["pred_remaining"] for r in subset), 6),
            "mean_real_remaining": round(mean(r["real_remaining"] for r in subset), 6),
        }

    age_buckets = {
        "0_15m": [r for r in rows if r["age_sec"] < 900],
        "15_30m": [r for r in rows if 900 <= r["age_sec"] < 1800],
        "30_45m": [r for r in rows if 1800 <= r["age_sec"] < 2700],
        "45m_plus": [r for r in rows if r["age_sec"] >= 2700],
    }
    fade_rows = [r for r in rows if r["unrealized_net"] < 0]
    green_rows = [r for r in rows if r["unrealized_net"] >= 0]
    trade_false_holds = []
    by_trade: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_trade[row["opportunity"]].append(row)
    for opp, items in by_trade.items():
        optimistic = [r for r in items if r["false_hold"] and r["age_sec"] >= 900]
        if not optimistic:
            continue
        first = min(optimistic, key=lambda r: r["age_sec"])
        trade = by_opp[opp]
        trade_false_holds.append(
            {
                "symbol": trade["symbol"],
                "setup": trade["setup"],
                "opened": _iso(trade["opened"]),
                "pnl": round(trade["pnl"], 4),
                "first_false_hold_min": round(first["age_sec"] / 60.0, 1),
                "unrealized_net": round(first["unrealized_net"], 6),
                "terminal": round(first["terminal"], 6),
                "realized_net": round(first["realized_net"], 6),
                "exit_reason": trade["exit_reason"],
            }
        )
    return {
        "n_holds": len(rows),
        "n_trades": len(by_trade),
        "overall": bucket("all", rows),
        "when_green": bucket("green", green_rows),
        "when_red": bucket("red", fade_rows),
        "by_age": {name: bucket(name, subset) for name, subset in age_buckets.items()},
        "spearman_pred_vs_real_remaining": None
        if spearman([r["pred_remaining"] for r in rows], [r["real_remaining"] for r in rows]) is None
        else round(spearman([r["pred_remaining"] for r in rows], [r["real_remaining"] for r in rows]), 4),
        "trades_with_optimistic_hold_after_15m": trade_false_holds,
    }


def _db_symbol(symbol: str) -> str:
    base = symbol.upper().replace("/", "").replace("-", "")
    if base.endswith("USDT"):
        return f"{base[:-4]}-USDT"
    return symbol


def _closed_bars(market: sqlite3.Connection, symbol: str, interval: str, as_of: float, limit: int) -> list[dict[str, float]]:
    width = {"1m": 60, "15m": 900}[interval]
    cutoff = datetime.fromtimestamp(as_of - width, timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    rows = market.execute(
        """
        SELECT ts, open, high, low, close, volume
        FROM feature_ohlcv
        WHERE symbol=? AND interval=? AND ts<=?
        ORDER BY ts DESC
        LIMIT ?
        """,
        (_db_symbol(symbol), interval, cutoff, max(limit * 2, 24)),
    ).fetchall()
    out: list[dict[str, float]] = []
    for row in rows:
        open_ts = _parse_ts(row["ts"])
        if open_ts + width > as_of:
            continue
        out.append(
            {
                "open_ts": open_ts,
                "open": float(row["open"]),
                "high": float(row["high"]),
                "low": float(row["low"]),
                "close": float(row["close"]),
                "volume": float(row["volume"] or 0.0),
            }
        )
        if len(out) >= limit:
            break
    out.reverse()
    return out


def pullback_features(market: sqlite3.Connection, trade: dict[str, Any]) -> dict[str, Any]:
    as_of = float(trade["opened"])
    bars_15 = _closed_bars(market, trade["symbol"], "15m", as_of, 12)
    bars_1 = _closed_bars(market, trade["symbol"], "1m", as_of, 30)
    btc_15 = _closed_bars(market, "BTCUSDT", "15m", as_of, 8)
    feat: dict[str, Any] = {"bars_15": len(bars_15), "bars_1": len(bars_1)}
    if len(bars_15) >= 6:
        window = bars_15[-8:]
        high = max(b["high"] for b in window)
        low = min(b["low"] for b in window)
        last = window[-1]
        prior = window[-2]
        entry = last["close"]
        feat["pullback_depth"] = (high - entry) / high if high else None
        feat["bounce_from_low"] = (entry - low) / low if low else None
        feat["last_15m_green"] = last["close"] >= last["open"]
        feat["higher_low"] = last["low"] > min(b["low"] for b in window[:-1])
        feat["close_above_prior_close"] = last["close"] > prior["close"]
        vols = [b["volume"] for b in window[:-1] if b["volume"] > 0]
        feat["volume_ratio"] = (last["volume"] / mean(vols)) if vols else None
        feat["reclaim_from_low_frac"] = ((entry - low) / (high - low)) if high > low else None
    if len(bars_1) >= 8:
        last = bars_1[-1]
        prev = bars_1[-2]
        feat["last_1m_reclaim"] = last["close"] >= last["open"] and last["close"] > prev["close"]
        rets = [(bars_1[i]["close"] / bars_1[i - 1]["close"] - 1.0) for i in range(1, len(bars_1)) if bars_1[i - 1]["close"]]
        feat["ret_1m_15"] = (bars_1[-1]["close"] / bars_1[-16]["close"] - 1.0) if len(bars_1) >= 16 and bars_1[-16]["close"] else None
        feat["realized_vol_1m"] = (sum(r * r for r in rets[-15:]) / max(len(rets[-15:]), 1)) ** 0.5 if rets else None
    if len(btc_15) >= 4 and trade["symbol"] != "BTCUSDT" and len(bars_15) >= 4:
        feat["btc_ret_15m_4"] = btc_15[-1]["close"] / btc_15[-4]["close"] - 1.0
        feat["coin_ret_15m_4"] = bars_15[-1]["close"] / bars_15[-4]["close"] - 1.0
        feat["rs_vs_btc_1h"] = feat["coin_ret_15m_4"] - feat["btc_ret_15m_4"]
    ctx = trade["ctx"]
    for key in PULLBACK_CONTEXT:
        feat[key] = _f(ctx.get(key))
    feat["mtf_state"] = ctx.get("mtf_state")
    feat["continuation_state"] = ctx.get("continuation_state")
    feat["relative_state"] = ctx.get("relative_state")
    return feat


def _mean_or_none(values: list[float]) -> float | None:
    return None if not values else round(mean(values), 6)


def study_pullback_classification(market: sqlite3.Connection, trades: list[dict[str, Any]]) -> dict[str, Any]:
    rows = []
    for trade in trades:
        if trade["setup"] != "STRUCTURED_PULLBACK_RECLAIM":
            continue
        feat = pullback_features(market, trade)
        rows.append({**trade, "features": feat, "win": trade["pnl"] > 0})
    winners = [r for r in rows if r["win"]]
    losers = [r for r in rows if not r["win"]]
    numeric_keys = [
        "pullback_depth",
        "bounce_from_low",
        "volume_ratio",
        "reclaim_from_low_frac",
        "ret_1m_15",
        "realized_vol_1m",
        "rs_vs_btc_1h",
        *PULLBACK_CONTEXT,
    ]
    comparisons = {}
    for key in numeric_keys:
        winner_vals = [r["features"][key] for r in winners if isinstance(r["features"].get(key), (int, float))]
        loser_vals = [r["features"][key] for r in losers if isinstance(r["features"].get(key), (int, float))]
        comparisons[key] = {
            "winner_n": len(winner_vals),
            "loser_n": len(loser_vals),
            "winner_mean": _mean_or_none(winner_vals),
            "loser_mean": _mean_or_none(loser_vals),
            "delta_winner_minus_loser": None if not winner_vals or not loser_vals else round(mean(winner_vals) - mean(loser_vals), 6),
        }
    cats = {}
    for key in ("mtf_state", "continuation_state", "last_15m_green", "higher_low", "last_1m_reclaim", "close_above_prior_close"):
        cats[key] = {
            "winners": dict(sorted({str(r["features"].get(key)): sum(1 for x in winners if str(x["features"].get(key)) == str(r["features"].get(key))) for r in winners}.items())),
            "losers": dict(sorted({str(r["features"].get(key)): sum(1 for x in losers if str(x["features"].get(key)) == str(r["features"].get(key))) for r in losers}.items())),
        }
    return {
        "n": len(rows),
        "winners": len(winners),
        "losers": len(losers),
        "winner_pnl": round(sum(r["pnl"] for r in winners), 4),
        "loser_pnl": round(sum(r["pnl"] for r in losers), 4),
        "comparisons": comparisons,
        "categories": cats,
        "trades": [
            {
                "opened": _iso(r["opened"]),
                "symbol": r["symbol"],
                "pnl": round(r["pnl"], 4),
                "exit_reason": r["exit_reason"],
                "mtf_state": r["features"].get("mtf_state"),
                "continuation_state": r["features"].get("continuation_state"),
                "pullback_depth": r["features"].get("pullback_depth"),
                "reclaim_from_low_frac": r["features"].get("reclaim_from_low_frac"),
                "higher_low": r["features"].get("higher_low"),
                "rebound_quality_score": r["features"].get("rebound_quality_score"),
                "expected_net": r["features"].get("expected_net"),
                "posterior_estimate": r["features"].get("posterior_estimate"),
            }
            for r in rows
        ],
    }


def run_research(paper_path: str, market_path: str) -> dict[str, Any]:
    with connect_ro(paper_path) as paper, connect_ro(market_path) as market:
        trades = load_closed_trades(paper)
        return {
            "paper_path": paper_path,
            "market_path": market_path,
            "closed_trades": len(trades),
            "forecast_component_attribution": study_forecast_attribution(trades),
            "continuation_calibration": study_continuation_calibration(paper, trades),
            "pullback_outcome_classification": study_pullback_classification(market, trades),
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="Read-only paper intelligence research")
    parser.add_argument("--paper", default="/home/mystic/mystic/verified_paper_execution.db")
    parser.add_argument("--market", default="/home/mystic/mystic/mystic_trading.db")
    parser.add_argument("--json-out", default="")
    args = parser.parse_args()
    result = run_research(args.paper, args.market)
    text = json.dumps(result, indent=2, default=str)
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as handle:
            handle.write(text)
    print(text)


if __name__ == "__main__":
    main()
