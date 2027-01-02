"""Position state, structure entries, and separated managed-trade learning.

Fixed-horizon verified lots that are already open stay on that contract.
Every newly opened paper position is stamped with a managed lifecycle.
Managed outcomes are stored beside the fixed-horizon ridge and are not
written into its training ids.
"""

from __future__ import annotations

import json
import math
import sqlite3
from datetime import datetime, timezone
from typing import Any

from backend.services.day_v2.live_signal import ENABLED_SETUPS, evaluate_all_entry_signals
from backend.services.verified_alpha_signals import (
    DAY_VERIFIED_SETUPS,
    SCALP_VERIFIED_SETUPS,
    VerifiedAlphaSignal,
    _day_closed_15m_bars,
    _parse_ts_epoch,
    htf_series_is_current,
)

LIFECYCLE_FIXED = "fixed_horizon_v1"
LIFECYCLE_DAY_VERIFIED = "day_verified_managed_v1"
LIFECYCLE_DAY_STRUCTURE = "day_structure_managed_v1"
LIFECYCLE_SCALP = "scalp_managed_v1"
MANAGED_LIFECYCLES = frozenset({LIFECYCLE_DAY_VERIFIED, LIFECYCLE_DAY_STRUCTURE, LIFECYCLE_SCALP})
STRUCTURE_SETUPS = ENABLED_SETUPS | frozenset({"EARLY_TREND_CONTINUATION", "STRUCTURED_PULLBACK_RECLAIM"})
# DAY structure entries are judged on closed 15m bars. The hold is a day trade:
# learned continuation waits for the 1h context bar. A broken anchor still
# sells through structural invalidation after 3 closed 15m bars.
DAY_STRUCTURE_LEARNED_EXIT_MIN_SEC = 3600.0
# Bounce/reversion fills that are already within 20 bp of the 15m high are chases.
STRUCTURE_CHASE_HIGH_BPS = 20.0
# HTF pullback fills more than 30 bp off the 15m low were the losing chase bucket.
HTF_MAX_DIST_LOW_BPS = 30.0
# A 15-minute structure signal is only executable while that close is still fresh.
STRUCTURE_SIGNAL_MAX_AGE_SEC = 180.0

STATE_SCHEMA = """
CREATE TABLE IF NOT EXISTS paper_position_state (
    opportunity TEXT PRIMARY KEY,
    engine_id TEXT NOT NULL,
    symbol TEXT NOT NULL,
    setup TEXT NOT NULL,
    lifecycle TEXT NOT NULL,
    thesis TEXT,
    anchor REAL,
    objective REAL,
    feature_ts REAL,
    atr_15m REAL,
    atr_1h REAL,
    high_water REAL,
    low_water REAL,
    mfe REAL,
    mae REAL,
    unrealized_net REAL,
    continuation_net REAL,
    opened REAL
);
CREATE TABLE IF NOT EXISTS paper_position_decisions (
    opportunity TEXT NOT NULL,
    bucket INTEGER NOT NULL,
    action TEXT NOT NULL,
    reason TEXT NOT NULL,
    evaluated_at REAL NOT NULL,
    unrealized_net REAL,
    continuation_net REAL,
    lifecycle TEXT NOT NULL,
    features_json TEXT,
    PRIMARY KEY (opportunity, bucket, action, reason)
);
CREATE TABLE IF NOT EXISTS paper_managed_outcomes (
    opportunity TEXT PRIMARY KEY,
    engine_id TEXT NOT NULL,
    symbol TEXT NOT NULL,
    setup TEXT NOT NULL,
    lifecycle TEXT NOT NULL,
    realized_net REAL,
    hold_seconds REAL,
    exit_reason TEXT,
    recorded_at REAL NOT NULL
);
"""


def ensure_position_tables(conn: sqlite3.Connection) -> None:
    conn.executescript(STATE_SCHEMA)


def lifecycle_for(engine_id: str, setup: str) -> str:
    """Lifecycle stamped on a position opened after this deployment."""
    name = str(setup or "").strip().upper()
    if name in STRUCTURE_SETUPS or (name.startswith("AUTO_") and str(engine_id) == "DAY_V2"):
        return LIFECYCLE_DAY_STRUCTURE
    if str(engine_id) == "SCALP_V2" or name in SCALP_VERIFIED_SETUPS or name.startswith("AUTO_"):
        return LIFECYCLE_SCALP
    if name in DAY_VERIFIED_SETUPS or str(engine_id) == "DAY_V2":
        return LIFECYCLE_DAY_VERIFIED
    return LIFECYCLE_FIXED


_HORIZON_EXITS = frozenset({"DAY_V2_VERIFIED_HORIZON_EXIT", "SCALP_V2_VERIFIED_HORIZON_EXIT"})


def verified_horizon_seconds(engine_id: str) -> int:
    """Original fixed contract: 60 minutes for DAY, 30 minutes for SCALP."""
    return 1800 if str(engine_id or "").upper() == "SCALP_V2" else 3600


def horizon_quote_return(
    market_db: str,
    *,
    symbol: str,
    entry_time: float,
    entry_price: float,
    quantity: float,
    entry_fee: float,
    horizon_sec: int,
    before: float,
) -> tuple[float, float] | None:
    """Fixed-horizon return marked at an observed bid, not a hypothetical fill."""
    from backend.config.trading_economics import taker_fee_for
    from backend.services.decision_book_tape import observed_quote_bid_between

    target = float(entry_time) + int(horizon_sec)
    if not (entry_price > 0 and quantity > 0 and target < float(before)):
        return None
    observed = observed_quote_bid_between(
        market_db,
        symbol,
        target,
        min(float(before), target + 90.0),
    )
    if observed is None:
        return None
    bid, label_time = observed
    # Match the causal cutoff on completed paper fills.
    if label_time >= float(before):
        return None
    basis = quantity * entry_price + max(0.0, entry_fee)
    proceeds = quantity * bid
    net = proceeds - proceeds * float(taker_fee_for(symbol, label_time)) - basis
    if basis <= 0 or not math.isfinite(net):
        return None
    return net / basis, label_time


def horizon_mark_return(
    market_db: str,
    *,
    symbol: str,
    entry_time: float,
    entry_price: float,
    quantity: float,
    entry_fee: float,
    horizon_sec: int,
    before: float,
) -> tuple[float, float] | None:
    """Fixed-horizon net return from the entry fill and the later 1m close.

    The close is used only after that bar has closed, and only when ``before``
    is past it. The early exit price is not an input. Returns ``(net_return, label_time)``.
    """
    from backend.config.trading_economics import taker_fee_for
    from backend.services.day_v2.lifecycle_sim import ohlcv_bars_1m

    moment = float(entry_time) + int(horizon_sec)
    if not (entry_price > 0 and quantity > 0 and moment < float(before)):
        return None
    try:
        bars = ohlcv_bars_1m(market_db, symbol, moment - 180.0, moment + 180.0)
    except (OSError, sqlite3.Error):
        return None
    close = None
    label_time = None
    for opened, _op, _hi, _lo, px in bars:
        if opened <= moment < opened + 60.0 and opened + 60.0 <= float(before) + 1e-6 and px > 0:
            close = float(px)
            label_time = float(opened + 60.0)
    if close is None or label_time is None:
        return None
    basis = quantity * entry_price + max(0.0, entry_fee)
    proceeds = quantity * close
    net = proceeds - proceeds * float(taker_fee_for(symbol, label_time)) - basis
    if basis <= 0 or not math.isfinite(net):
        return None
    return net / basis, label_time


def counts_for_fixed_horizon(conn: sqlite3.Connection, opportunity: str) -> bool:
    """Clock exits of the verified contracts stay in the fixed-horizon learner.

    Structure trades and early managed exits do not. Callers that still need
    the original horizon label reconstruct it from later market marks.
    """
    try:
        exists = conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='paper_position_state'").fetchone()
        if exists is None:
            return True
        row = conn.execute("SELECT lifecycle FROM paper_position_state WHERE opportunity=?", (opportunity,)).fetchone()
    except sqlite3.Error:
        return True
    if row is None or "managed" not in str(row[0] or ""):
        return True
    if str(row[0]) == LIFECYCLE_DAY_STRUCTURE:
        return False
    try:
        reasons = {str(item[0] or "") for item in conn.execute("SELECT exit_reason FROM paper_trades WHERE opportunity=? AND side='SELL'", (opportunity,))}
    except sqlite3.Error:
        return False
    return bool(reasons & _HORIZON_EXITS)


def managed_opportunities(conn: sqlite3.Connection) -> set[str]:
    try:
        exists = conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='paper_position_state'").fetchone()
        if exists is None:
            return set()
        rows = conn.execute(
            "SELECT opportunity FROM paper_position_state WHERE lifecycle IN (?,?,?)",
            tuple(MANAGED_LIFECYCLES),
        ).fetchall()
    except sqlite3.Error:
        return set()
    return {str(row[0]) for row in rows}


def stamp_position(
    conn: sqlite3.Connection,
    *,
    opportunity: str,
    engine_id: str,
    symbol: str,
    setup: str,
    entry_price: float,
    opened: float,
    atr_15m: float,
    frozen: dict[str, Any] | None,
) -> None:
    ensure_position_tables(conn)
    fields = frozen or {}
    lifecycle = str(fields.get("pm_lifecycle") or lifecycle_for(engine_id, setup))
    anchor = _num(fields.get("pm_anchor"))
    objective = _num(fields.get("pm_objective"))
    atr = _num(fields.get("pm_atr")) or float(atr_15m or 0.0)
    atr_1h = _num(fields.get("pm_atr_1h"))
    if atr_1h <= 0 and atr > 0:
        atr_1h = atr * 2.5
    if anchor <= 0 and entry_price > 0 and atr > 0:
        anchor = entry_price - 1.5 * atr
    if objective <= 0 and entry_price > 0 and atr_1h > 0:
        objective = entry_price + 2.0 * atr_1h
    thesis = str(fields.get("pm_thesis") or setup)
    feature_ts = _num(fields.get("pm_feature_ts")) or float(opened)
    conn.execute(
        """
        INSERT OR IGNORE INTO paper_position_state (
            opportunity, engine_id, symbol, setup, lifecycle, thesis, anchor, objective,
            feature_ts, atr_15m, atr_1h, high_water, low_water, mfe, mae, unrealized_net,
            continuation_net, opened
        ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,0,0,0,NULL,?)
        """,
        (
            opportunity,
            engine_id,
            symbol,
            setup,
            lifecycle,
            thesis,
            anchor,
            objective,
            feature_ts,
            atr,
            atr_1h,
            entry_price,
            entry_price,
            opened,
        ),
    )


def load_state(conn: sqlite3.Connection, opportunity: str) -> dict[str, Any] | None:
    try:
        ensure_position_tables(conn)
        conn.row_factory = sqlite3.Row
        row = conn.execute("SELECT * FROM paper_position_state WHERE opportunity=?", (opportunity,)).fetchone()
    except sqlite3.Error:
        return None
    return dict(row) if row else None


def update_excursion(
    conn: sqlite3.Connection,
    opportunity: str,
    mark: float,
    entry_price: float,
    cost: float,
    *,
    observed_high: float | None = None,
    observed_low: float | None = None,
) -> dict[str, Any] | None:
    state = load_state(conn, opportunity)
    if state is None or mark <= 0 or entry_price <= 0:
        return state
    from backend.services.day_high_water import fold_high_water, fold_low_water

    high = fold_high_water(float(state["high_water"] or entry_price), mark, observed_high)
    low = fold_low_water(float(state["low_water"] or entry_price), mark, observed_low)
    gross = (mark - entry_price) / entry_price
    mfe = max(float(state["mfe"] or 0.0), high / entry_price - 1.0, 0.0)
    mae = max(float(state["mae"] or 0.0), 1.0 - low / entry_price, 0.0)
    unrealized = gross - cost
    conn.execute(
        """
        UPDATE paper_position_state
        SET high_water=?, low_water=?, mfe=?, mae=?, unrealized_net=?
        WHERE opportunity=?
        """,
        (high, low, mfe, mae, unrealized, opportunity),
    )
    state.update(high_water=high, low_water=low, mfe=mfe, mae=mae, unrealized_net=unrealized)
    return state


def paper_hold_extremes(
    market_path: str,
    symbol: str,
    *,
    opened: float,
    now: float,
    mark: float,
    high_water: float,
    low_water: float,
) -> tuple[float, float]:
    """Fold closed post-entry 1m highs/lows into the paper hold watermarks."""
    from backend.services.day_high_water import fold_high_water, fold_low_water, max_post_entry_1m_high, min_post_entry_1m_low

    limit = min(2000, max(8, int(max(0.0, float(now) - float(opened or 0.0)) / 60.0) + 8))
    bars = _interval_bars(str(market_path), str(symbol), "1m", 60, float(now), limit)
    candles = [{"ts": float(bar["ts_epoch"]), "high": float(bar["high"]), "low": float(bar["low"])} for bar in bars]
    hist_high = max_post_entry_1m_high(float(opened or 0.0), candles)
    hist_low = min_post_entry_1m_low(float(opened or 0.0), candles)
    high = fold_high_water(float(high_water or 0.0), mark, hist_high)
    low = fold_low_water(float(low_water or 0.0), mark, hist_low)
    return high, low


def record_decision(
    conn: sqlite3.Connection,
    *,
    opportunity: str,
    now: float,
    action: str,
    reason: str,
    unrealized_net: float,
    continuation_net: float | None,
    lifecycle: str,
    features: dict[str, Any],
) -> None:
    ensure_position_tables(conn)
    bucket = int(float(now) // 60)
    conn.execute(
        """
        INSERT OR IGNORE INTO paper_position_decisions (
            opportunity, bucket, action, reason, evaluated_at, unrealized_net,
            continuation_net, lifecycle, features_json
        ) VALUES (?,?,?,?,?,?,?,?,?)
        """,
        (
            opportunity,
            bucket,
            action,
            reason,
            now,
            unrealized_net,
            continuation_net,
            lifecycle,
            json.dumps(features, separators=(",", ":"), default=str),
        ),
    )


def record_managed_outcome(
    conn: sqlite3.Connection,
    *,
    opportunity: str,
    engine_id: str,
    symbol: str,
    setup: str,
    lifecycle: str,
    realized_net: float,
    hold_seconds: float,
    exit_reason: str,
    now: float,
) -> None:
    if lifecycle not in MANAGED_LIFECYCLES:
        return
    ensure_position_tables(conn)
    conn.execute(
        """
        INSERT OR IGNORE INTO paper_managed_outcomes (
            opportunity, engine_id, symbol, setup, lifecycle, realized_net,
            hold_seconds, exit_reason, recorded_at
        ) VALUES (?,?,?,?,?,?,?,?,?)
        """,
        (opportunity, engine_id, symbol, setup, lifecycle, realized_net, hold_seconds, exit_reason, now),
    )


def continuation_terminal(
    market_path: str,
    *,
    engine_id: str,
    symbol: str,
    setup: str,
    entry: float,
    mark: float,
    unrealized_net: float,
    mfe: float,
    mae: float,
    high_water: float,
    age_sec: float,
    now: float,
    prev_net: float | None = None,
) -> float | None:
    """Terminal net of holding, in the same units as unrealized net.

    DAY reads the installed continuation surface with its installed aggregator.
    SCALP reads the installed short-horizon value model. Adding that advantage
    to the liquidation value is the terminal. A missing model holds. The last
    one-minute return is not used as a terminal.
    """
    try:
        probe = sqlite3.connect(f"file:{market_path}?mode=ro", uri=True, timeout=0)
    except sqlite3.Error:
        return None
    try:
        ready = probe.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='adaptive_linear_model'").fetchone()
    except sqlite3.Error:
        return None
    finally:
        probe.close()
    if ready is None:
        return None
    try:
        from backend.services.continuation_surface import read_live_exit_micro, state_features

        features = state_features(
            entry=entry,
            mark=mark,
            net=unrealized_net,
            mfe=mfe,
            mae=mae,
            high_water=high_water,
            prev_net=prev_net,
            age_sec=age_sec,
        )
        engine = str(engine_id or "").upper()
        from backend.services.autonomous_research.regime_intelligence import (
            classify_causal_regime,
            compute_regime_continuation_adjustment,
        )

        regime_snap = classify_causal_regime(market_path, symbol, now) if symbol else None
        regime_label = regime_snap.primary_label if regime_snap is not None else ""
        if engine == "SCALP_V2":
            from backend.services.scalp_v2 import continuation_value, verified_continuation

            if verified_continuation.covers(setup):
                advantage = verified_continuation.advantage(market_path, symbol, setup, features)
            else:
                read = continuation_value.value(market_path, symbol, setup, regime_label, features, {})
                advantage = None if read is None else read.get("advantage")
        else:
            from backend.services.continuation_surface import installed_aggregator, surface_advantage

            if symbol:
                features.update(read_live_exit_micro(symbol, now_ts=now))
            advantage = surface_advantage(
                market_path,
                engine_id,
                symbol,
                setup,
                regime_label,
                features,
                now,
                how=installed_aggregator(market_path, engine),
            )
    except Exception:
        return None
    if advantage is None:
        return None
    try:
        value = float(advantage) + compute_regime_continuation_adjustment(
            regime_snap,
            unrealized_net=float(unrealized_net),
            age_sec=float(age_sec),
        )
    except (TypeError, ValueError):
        return None
    if not math.isfinite(value):
        return None
    return float(unrealized_net) + value


def minute_bar_reclaimed(bars: list[Any]) -> bool:
    """True when the last closed 1m bar is not red and closes above the prior close."""
    return _bar_reclaimed(bars)


def fifteen_minute_bar_reclaimed(bars: list[Any]) -> bool:
    """True when the last closed 15m bar is not red and closes above the prior close."""
    return _bar_reclaimed(bars)


def _bar_reclaimed(bars: list[Any]) -> bool:
    if len(bars) < 2:
        return False
    prev, last = bars[-2], bars[-1]
    if isinstance(last, dict):
        close = float(last["close"])
        open_ = float(last["open"])
        prev_close = float(prev["close"])
    else:
        close = float(last[4])
        open_ = float(last[1])
        prev_close = float(prev[4])
    return close >= open_ and close > prev_close


def structure_learned_exit_terminal(lifecycle: str, age_sec: float, terminal: float | None) -> float | None:
    """Withhold learned continuation on DAY structure until the 1h context bar can develop."""
    if str(lifecycle or "") == LIFECYCLE_DAY_STRUCTURE and float(age_sec) < DAY_STRUCTURE_LEARNED_EXIT_MIN_SEC:
        return None
    return terminal


def structure_catastrophic_exit_allowed(lifecycle: str, age_sec: float) -> bool:
    """Keep the DAY structure catastrophic stop off the first hour of a day trade."""
    return not (str(lifecycle or "") == LIFECYCLE_DAY_STRUCTURE and float(age_sec) < DAY_STRUCTURE_LEARNED_EXIT_MIN_SEC)


def structure_intact_hold_terminal(
    lifecycle: str,
    *,
    mark: float,
    anchor: float,
    unrealized_net: float,
    terminal: float | None,
) -> float | None:
    """Keep a DAY structure trade while price is still above the entry anchor."""
    if str(lifecycle or "") != LIFECYCLE_DAY_STRUCTURE or terminal is None:
        return terminal
    if float(anchor or 0.0) > 0.0 and float(mark or 0.0) >= float(anchor):
        return max(float(terminal), float(unrealized_net))
    return terminal


def discovery_day_signals(market_path: str, minute_bar_open: int, *, now_ts: float | None = None) -> list[VerifiedAlphaSignal]:
    """Structured-pullback classifications as paper entries.

    Early-trend continuation is classified for research but is not funded:
    verified-paper closes of that setup were 50 trades and -$21.85.
    Discovery reads completed 15m/1h/4h bars. Closed 1m prints are only the
    fallback source when those higher-timeframe candles are missing.
    """
    import hashlib
    import time

    from backend.config.day_setup_discovery import STRUCTURED_PULLBACK
    from backend.services.day_setup_discovery import pullback_bps_required, reclaim_bps_required
    from backend.services.day_v2.winner_contract import atr_from_bars

    moment = float(now_ts if now_ts is not None else time.time())
    out: list[VerifiedAlphaSignal] = []
    for symbol in ("BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT"):
        try:
            bars_1m = _interval_bars(market_path, symbol, "1m", 60, moment, 260)
        except (OSError, sqlite3.Error):
            bars_1m = []
        bars_15 = _day_structure_bars(market_path, symbol, moment, bars_1m)
        bars_1h = _fresh_htf_bars(market_path, symbol, "1h", 3600, moment, 24)
        bars_4h = _fresh_htf_bars(market_path, symbol, "4h", 14400, moment, 12)
        htf_source = bars_1m or bars_15
        if len(bars_1h) < 2:
            bars_1h = _resample_closed_bars(htf_source, bar_sec=3600, as_of=moment)
        if len(bars_4h) < 2:
            bars_4h = _resample_closed_bars(htf_source, bar_sec=14400, as_of=moment)
        if len(bars_15) < 5:
            continue
        last_open = float(bars_15[-1].get("ts_epoch") or 0.0)
        if last_open <= 0.0 or (moment - (last_open + 900.0)) > STRUCTURE_SIGNAL_MAX_AGE_SEC:
            continue
        if not htf_series_is_current(last_open, moment, 900):
            continue
        last_15, prev_15 = bars_15[-1], bars_15[-2]
        price = float(last_15["close"])
        width = float(atr_from_bars(bars_15) or 0.0)
        if width <= 0.0:
            ranges = [max(0.0, float(bar["high"]) - float(bar["low"])) for bar in bars_15]
            width = (sum(ranges) / len(ranges)) if ranges else 0.0
        if price <= 0.0 or width <= 0.0:
            continue
        hour_window = bars_15[-4:] if len(bars_15) >= 4 else bars_15
        high_60 = max(float(b["high"]) for b in hour_window)
        if bars_1h:
            high_60 = max(high_60, float(bars_1h[-1]["high"]))
        low_15 = float(last_15["low"])
        # Four hours is 16 closed 15m bars, or the latest closed 4h candle.
        # Twelve stored 4h bars is a 48h window and rejects valid 4h pullbacks.
        if len(bars_15) >= 16:
            window_4h = bars_15[-16:]
        elif bars_4h:
            window_4h = bars_4h[-1:]
        else:
            window_4h = bars_15
        low_240 = min((float(b["low"]) for b in window_4h), default=low_15)
        high_240 = max((float(b["high"]) for b in window_4h), default=float(last_15["high"]))
        dist_high_60 = ((high_60 / price) - 1.0) * 1e4 if price > 0.0 and high_60 > 0.0 else 0.0
        dist_low_15 = ((price / low_15) - 1.0) * 1e4 if low_15 > 0.0 else 0.0
        range_4h = max(high_240 - low_240, width, 1e-12)
        range_4h_pct = (price - low_240) / range_4h if low_240 > 0.0 else 0.0
        if bars_1h and float(bars_1h[-1]["close"]) > 0.0:
            ret_60 = price / float(bars_1h[-1]["close"]) - 1.0
        elif len(bars_15) >= 5 and float(bars_15[-5]["close"]) > 0.0:
            ret_60 = price / float(bars_15[-5]["close"]) - 1.0
        else:
            ret_60 = 0.0
        ret_240 = (price / float(bars_4h[-1]["close"]) - 1.0) if bars_4h and float(bars_4h[-1]["close"]) > 0.0 else 0.0
        pullback_req = pullback_bps_required(symbol, width, price)
        reclaim_req = reclaim_bps_required(symbol, width, price)
        pulled = dist_high_60 >= pullback_req
        intact = price > low_240 > 0.0 and (ret_60 >= 0.0 or ret_240 > 0.0)
        if range_4h_pct >= 0.80 or not (pulled and intact):
            continue
        setup = STRUCTURED_PULLBACK
        # Immediate paper market orders require a completed 15m reclaim that is still
        # near the prior 15m low. A 1m bounce is a scalp confirmation, not a day entry.
        prior_15 = bars_15[-5:-1] if len(bars_15) >= 5 else bars_15[:-1]
        prior_low_held = bool(prior_15) and float(last_15["low"]) >= min(float(b["low"]) for b in prior_15)
        bar_reclaimed = prior_low_held and fifteen_minute_bar_reclaimed(bars_15)
        ret_15 = (float(last_15["close"]) / float(prev_15["close"]) - 1.0) if float(prev_15["close"]) > 0 else 0.0
        reclaim_zone = reclaim_req <= dist_low_15 <= max(reclaim_req * 1.5, pullback_req * 0.95)
        pending = dist_low_15 > reclaim_req * 1.5
        if pending or not (bar_reclaimed and ret_15 > 0.0 and reclaim_zone):
            continue
        anchor = low_15 if low_15 > 0.0 else price - 1.5 * width
        objective = price + 2.0 * width
        if objective <= price:
            continue
        bucket = int(minute_bar_open) // 900
        opportunity = hashlib.sha256(f"DAY_V2:{symbol}:{setup}:{bucket}".encode()).hexdigest()[:16].upper()
        out.append(
            VerifiedAlphaSignal(
                engine_id="DAY_V2",
                symbol=symbol,
                setup=setup,
                score=float(width / price),
                bar_open_ts=int(minute_bar_open),
                bar_close_ts=int(minute_bar_open) + 60,
                close_price=price,
                atr_15m=width,
                detail=f"discovery={setup} reason=ATR_PULLBACK",
                opportunity_id=opportunity,
                frozen_features={
                    "pm_lifecycle": LIFECYCLE_DAY_STRUCTURE,
                    "pm_anchor": anchor,
                    "pm_objective": objective,
                    "pm_atr": width,
                    "pm_atr_1h": width * 2.5,
                    "pm_feature_ts": float(last_15["ts_epoch"]),
                    "pm_thesis": f"{setup}:ATR_PULLBACK",
                    "d15": ret_15,
                    "d1h": ret_60,
                    "d4h": ret_240,
                },
            )
        )
    return out


def structure_day_signals(market_path: str, minute_bar_open: int, *, now_ts: float | None = None) -> list[VerifiedAlphaSignal]:
    """Supported 15-minute structure setups, aligned to the current paper minute.

    REVERSAL_BREAKOUT has no documented entry rule and is not emitted.
    """
    import time

    moment = float(now_ts if now_ts is not None else time.time())
    out: list[VerifiedAlphaSignal] = []
    for symbol in ("BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT"):
        bars_15 = _fresh_htf_bars(market_path, symbol, "15m", 900, moment, 80)
        bars_1h = _fresh_htf_bars(market_path, symbol, "1h", 3600, moment, 40)
        bars_4h = _fresh_htf_bars(market_path, symbol, "4h", 14400, moment, 30)
        if len(bars_15) < 32:
            continue
        last_open = float(bars_15[-1].get("ts_epoch") or 0.0)
        if last_open <= 0 or (moment - (last_open + 900.0)) > STRUCTURE_SIGNAL_MAX_AGE_SEC:
            continue
        for hit in evaluate_all_entry_signals(symbol, bars_15, bars_1h, bars_4h):
            if hit.setup not in STRUCTURE_SETUPS:
                continue
            if not _structure_fill_still_valid(hit.setup, bars_15):
                continue
            out.append(
                VerifiedAlphaSignal(
                    engine_id="DAY_V2",
                    symbol=symbol,
                    setup=hit.setup,
                    score=float(hit.move_potential or 0.0),
                    bar_open_ts=int(minute_bar_open),
                    bar_close_ts=int(minute_bar_open) + 60,
                    close_price=float(bars_15[-1]["close"]),
                    atr_15m=float(hit.atr or 0.0),
                    detail=f"structure={hit.setup} regime={hit.regime} anchor={hit.structural_anchor:.6f}",
                    opportunity_id=hit.opportunity_id,
                    frozen_features={
                        "pm_lifecycle": LIFECYCLE_DAY_STRUCTURE,
                        "pm_anchor": float(hit.structural_anchor),
                        "pm_objective": float(hit.objective_structural or hit.target_price or 0.0),
                        "pm_atr": float(hit.atr),
                        "pm_atr_1h": float(hit.atr_1h or 0.0),
                        "pm_feature_ts": float(hit.signal_bar_ts),
                        "pm_thesis": f"{hit.setup}:{hit.regime}",
                    },
                )
            )
    return out


def _structure_fill_still_valid(setup: str, bars_15: list[dict[str, float]], one_min: list[Any] | None = None) -> bool:
    """Keep 15m structure signals only while the completed 15m fill is still the setup, not a chase."""
    _ = one_min
    name = str(setup or "")
    if name not in {"HTF_TREND_PULLBACK", "RANGE_BOUNCE", "VWAP_REVERSION"}:
        return True
    if len(bars_15) < 2 or not fifteen_minute_bar_reclaimed(bars_15):
        return False
    last = bars_15[-1]
    live = float(last["close"])
    if live <= 0:
        return False
    high_15, low_15 = float(last["high"]), float(last["low"])
    dist_high_bps = ((high_15 / live) - 1.0) * 1e4 if high_15 > 0 else 0.0
    dist_low_bps = ((live / low_15) - 1.0) * 1e4 if low_15 > 0 else 0.0
    if name == "HTF_TREND_PULLBACK":
        return dist_low_bps <= HTF_MAX_DIST_LOW_BPS
    if dist_high_bps < STRUCTURE_CHASE_HIGH_BPS:
        return False
    if name == "RANGE_BOUNCE" and len(bars_15) >= 20:
        low20 = min(float(b["low"]) for b in bars_15[-20:])
        if low20 <= 0 or live > low20 * 1.005:
            return False
    return True


def _resample_closed_bars(bars_1m: list[dict[str, float]], *, bar_sec: int, as_of: float) -> list[dict[str, float]]:
    """Build completed higher-timeframe bars from closed 1m prints."""
    buckets: dict[int, dict[str, float]] = {}
    for bar in bars_1m:
        opened = int(float(bar.get("ts_epoch") or 0.0))
        if opened <= 0:
            continue
        bucket = opened - (opened % int(bar_sec))
        if bucket + int(bar_sec) > float(as_of):
            continue
        current = buckets.get(bucket)
        high = float(bar["high"])
        low = float(bar["low"])
        close = float(bar["close"])
        volume = float(bar.get("volume") or 0.0)
        if current is None:
            buckets[bucket] = {
                "ts_epoch": float(bucket),
                "open": float(bar["open"]),
                "high": high,
                "low": low,
                "close": close,
                "volume": volume,
            }
            continue
        current["high"] = max(float(current["high"]), high)
        current["low"] = min(float(current["low"]), low)
        current["close"] = close
        current["volume"] = float(current["volume"]) + volume
    return [buckets[key] for key in sorted(buckets)]


def _htf_dicts_from_tuples(bars: list[tuple[float, float, float, float, float, float]]) -> list[dict[str, float]]:
    return [{"ts_epoch": float(bar[0]), "open": float(bar[1]), "high": float(bar[2]), "low": float(bar[3]), "close": float(bar[4]), "volume": float(bar[5])} for bar in bars]


def _fresh_htf_bars(
    market_path: str,
    symbol: str,
    interval: str,
    bar_sec: int,
    as_of: float,
    limit: int,
) -> list[dict[str, float]]:
    from backend.services.verified_alpha_signals import _load_closed_htf_bars

    return _htf_dicts_from_tuples(_load_closed_htf_bars(market_path, symbol, interval=interval, bar_sec=bar_sec, limit=limit, as_of=as_of))


def _day_structure_bars(
    market_path: str,
    symbol: str,
    as_of: float,
    bars_1m: list[dict[str, float]],
) -> list[dict[str, float]]:
    """DAY discovery confirms on completed 15m bars, resampling 1m when 15m is absent or stale."""
    stored = _fresh_htf_bars(market_path, symbol, "15m", 900, as_of, 32)
    if len(stored) >= 2:
        return stored
    if bars_1m:
        return _resample_closed_bars(bars_1m, bar_sec=900, as_of=as_of)
    tuples = _day_closed_15m_bars(market_path, symbol, as_of=as_of, limit=32)
    return _htf_dicts_from_tuples(tuples)


def _interval_bars(db_path: str, symbol: str, interval: str, bar_sec: int, as_of: float, limit: int) -> list[dict[str, float]]:
    base = symbol.replace("USDT", "")
    variants = (f"{base}-USDT", f"{base}/USDT", symbol)
    try:
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=5.0)
    except sqlite3.Error:
        return []
    try:
        probe = conn.execute(
            "SELECT ts FROM feature_ohlcv WHERE symbol IN (?,?,?) AND interval=? ORDER BY ts DESC LIMIT 1",
            (*variants, interval),
        ).fetchone()
        if probe is None:
            return []
        sample = probe[0]
        sample_text = str(sample).strip()
        numeric = isinstance(sample, (int, float)) or sample_text.replace(".", "", 1).isdigit()
        if numeric:
            bound: float | str = float(as_of) * 1000.0 if float(sample) > 1e12 else float(as_of)
        elif "T" in sample_text[:13]:
            bound = datetime.fromtimestamp(as_of, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.999999Z")
        else:
            bound = datetime.fromtimestamp(as_of, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S.999999")
        rows = conn.execute(
            """
            SELECT ts, open, high, low, close, volume FROM feature_ohlcv
            WHERE symbol IN (?,?,?) AND interval=? AND ts<=?
            ORDER BY ts DESC LIMIT ?
            """,
            (*variants, interval, bound, int(limit) + 4),
        ).fetchall()
    except (sqlite3.Error, TypeError, ValueError):
        return []
    finally:
        conn.close()
    by_ts: dict[int, dict[str, float]] = {}
    for raw_ts, op, hi, lo, cl, vol in rows:
        opened = _parse_ts_epoch(raw_ts)
        if opened <= 0 or opened + bar_sec > as_of:
            continue
        try:
            bar = {"open": float(op), "high": float(hi), "low": float(lo), "close": float(cl), "volume": float(vol or 0.0), "ts_epoch": opened}
        except (TypeError, ValueError):
            continue
        if bar["close"] > 0:
            by_ts[round(opened)] = bar
    return [by_ts[key] for key in sorted(by_ts)][-limit:]


def _num(value: Any) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return 0.0
    return out if math.isfinite(out) else 0.0
