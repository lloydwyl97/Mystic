"""DAY V2 live entry.

Live authority is ``submit_day_v2_direct_entry``: a detected setup that passed
the hard safety gates is sent immediately through ``execute_buy_fifo`` (DAY_V2_CONFIRMED). There is no
WAIT_DIP, dip/rebound bracket, 5m confirmation or entry TTL.
"""

from __future__ import annotations

import logging
import os as _os
import time
from typing import Any

from backend.services.day_v2.config import DAY_V2_ENABLED
from backend.services.day_v2.live_signal import DayV2Signal

logger = logging.getLogger(__name__)

DAY_V2_ENGINE_ID: str = "DAY_V2"

# Entry policy version for direct live entries. Distinct from the historical
# DAY_STRUCTURAL_PULLBACK_V1 trailing-buy book so forensics can separate them.
DAY_DIRECT_ENTRY_V1: str = "DAY_DIRECT_ENTRY_V1"
DAY_LIVE_ENTRY_PATH: str = "direct"

# 0 means "use calculate_position_size" (preferred path). Non-zero caps it.
DAY_V2_MAX_NOTIONAL_USD: float = float(_os.environ.get("DAY_V2_MAX_NOTIONAL_USD", "0"))


def day_v2_submit_reject_reason(engine: Any) -> str:
    """Reason label for a DAY V2 submit that returned no fill (telemetry only)."""
    failure = str(getattr(engine, "last_buy_failure_reason", "") or "")
    return failure or str(getattr(engine, "last_buy_reject_reason", "") or "") or "UNSPECIFIED"


async def submit_day_v2_direct_entry(
    engine: Any,
    *,
    signal: DayV2Signal,
    ask_price: float,
    quantity: float,
    stop_price: float = 0.0,
    structural_zone: Any | None = None,
    reclaim_level: float = 0.0,
    db_symbol: str = "",
    decision_id: str = "",
    sleeve: str = "",
    reservation_id: str = "",
    rank: dict[str, Any] | None = None,
    adaptive: dict[str, Any] | None = None,
) -> dict | None:
    """Submit a DAY V2 live BUY immediately after a detected setup.

    No WAIT_DIP, no dip/rebound/retention bracket, no 5m confirmation, no
    entry TTL. Hard safety is identical to the trailing-submit path: the
    shared ``_pre_submit_safety`` gate runs unchanged, and the order flows
    through ``execute_buy_fifo`` with ``DAY_V2_CONFIRMED`` authority.

    Returns the fill result dict, or None when blocked/rejected (the
    engine's ``last_buy_reject_reason`` carries the durable reason).
    """
    if not DAY_V2_ENABLED:
        raise RuntimeError("DAY_V2_ENABLED is False — live entry disabled")
    engine.last_buy_failure_reason = ""

    import uuid as _uuid

    from backend.config.day_entry_execution import ENTRY_AUTHORITY_DAY_V2_CONFIRMED
    from backend.services.day_trailing_buy import _pre_submit_safety
    from backend.services.day_v2.winner_contract import DAY_EXIT_CONTRACT_RUNNER
    from backend.services.strategy_version import version_provenance

    symbol = str(signal.symbol or "")
    ask = float(ask_price or 0.0)
    qty = float(quantity or 0.0)
    if ask <= 0 or qty <= 0:
        return None
    did = str(decision_id or _uuid.uuid4())

    # Same hard-safety gate as the trailing-submit path (kill switch, pause,
    # _can_open_position cash/slots, open position, pending buy). The pseudo
    # intent carries live pricing so cash/duplicate checks see real values.
    pseudo_intent: dict[str, Any] = {
        "symbol": symbol,
        "decision_id": did,
        "notional_usd": ask * qty,
        "quantity": qty,
        "stop_price": float(stop_price or 0.0),
        "atr": float(signal.atr or 0.0),
        "confidence": 1.0,
        "bar_timestamp": int(signal.signal_bar_ts or 0),
        "thesis_invalid_level": float(signal.structural_anchor or 0.0),
        "sleeve": str(sleeve or ""),
        "engine_id": DAY_V2_ENGINE_ID,
    }
    safe, safety_reason = await _pre_submit_safety(engine, pseudo_intent, ask)
    if not safe:
        engine.last_buy_outcome = f"DIRECT_SUBMIT_BLOCKED:{safety_reason}"
        try:
            engine.last_buy_reject_reason = safety_reason
        except Exception:
            pass
        logger.info("DAY_V2_DIRECT_SUBMIT_BLOCKED symbol=%s reason=%s", symbol, safety_reason)
        return None

    # Two-engine capital allocator: DAY deploys only within its remaining
    # engine budget; physical free USDT (net of both engines' reservations)
    # must cover the order. Grandfathered SCALP lots are never touched.
    from backend.services.two_engine_capital import check_engine_budget, symbol_marks

    _budget_ok, _budget_reason, _ = check_engine_budget(
        str(getattr(engine, "db_path", "") or ""),
        DAY_V2_ENGINE_ID,
        float(ask * qty),
        float(getattr(engine, "_total_equity", 0) or 0),
        float(getattr(engine, "_available_balance", 0) or 0),
        getattr(engine, "open_positions", None) or {},
        exclude_reservation_id=str(reservation_id or ""),
        prices=symbol_marks(getattr(engine, "_position_mark_prices", None)),
    )
    if not _budget_ok:
        engine.last_buy_outcome = f"DIRECT_SUBMIT_BLOCKED:{_budget_reason}"
        try:
            engine.last_buy_reject_reason = _budget_reason
        except Exception:
            pass
        logger.info("DAY_V2_DIRECT_SUBMIT_BLOCKED symbol=%s reason=%s", symbol, _budget_reason)
        return None

    from backend.services.portfolio_engine import TradeExplainability

    try:
        from backend.services.day_model_attribution import day_v2_decision_attribution

        ml_attribution: dict[str, Any] = day_v2_decision_attribution(symbol)
    except Exception:
        ml_attribution = {"attributable": False, "reason": "ATTRIBUTION_UNAVAILABLE"}

    exp = TradeExplainability(
        trade_id="",
        symbol=symbol,
        side="BUY",
        timestamp=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    )
    exp.setup_type = str(signal.setup or "")
    exp.entry_thesis = str(signal.setup or "")
    exp.thesis_invalid_level = float(signal.structural_anchor or 0.0)
    exp.thesis_target_level = float(signal.target_price or 0.0)
    exp.day_atr_1h = float(getattr(signal, "atr_1h", 0.0) or 0.0)
    exp.day_objective_structural = float(getattr(signal, "objective_structural", 0.0) or 0.0)
    exp.day_exit_contract = DAY_EXIT_CONTRACT_RUNNER
    exp.adaptive_decision = dict(adaptive or {})
    exp.regime = str(signal.regime or "unknown")
    exp.decision_id = did
    exp.ai_confidence = 1.0
    exp.entry_provenance = {
        "entry_policy_version": DAY_DIRECT_ENTRY_V1,
        "model_version": "day_deterministic_v1",
        "selected_action": f"BUY_{symbol}",
        "selection_reason": "SETUP_DIRECT_ENTRY",
        "strategy": "day",
        "setup": str(signal.setup or ""),
        "regime": str(signal.regime or ""),
        "decision_id": did,
        "prediction_id": str((adaptive or {}).get("prediction_id") or did),
        "opportunity_id": str(signal.opportunity_id or ""),
        "structural_anchor": float(signal.structural_anchor or 0.0),
        "thesis_target_level": float(signal.target_price or 0.0),
        "signal_bar_ts": int(signal.signal_bar_ts or 0),
        "reclaim_level": float(reclaim_level or 0.0),
        "db_symbol": str(db_symbol or symbol),
        "structural_zone_low": float(getattr(structural_zone, "zone_low", 0.0) or 0.0),
        "structural_zone_high": float(getattr(structural_zone, "zone_high", 0.0) or 0.0),
        "exit_contract": DAY_EXIT_CONTRACT_RUNNER,
        "atr_1h": float(getattr(signal, "atr_1h", 0.0) or 0.0),
        "objective_structural": float(getattr(signal, "objective_structural", 0.0) or 0.0),
        "move_potential_atr_1h": float(getattr(signal, "move_potential", 0.0) or 0.0),
        **version_provenance(DAY_V2_ENGINE_ID),
        "rank": dict(rank or {}),
        "ml_model_attribution": ml_attribution,
    }

    from datetime import datetime, timezone

    from backend.services.diagnostic_decision_emitter import get_decision_event_emitter
    from backend.services.portfolio_engine import normalize_symbol

    client_oid = _uuid.uuid4().hex
    submit_started_utc = datetime.now(timezone.utc).isoformat()
    result = await engine.execute_buy_fifo(
        symbol=normalize_symbol(symbol),
        quantity=qty,
        price=ask,
        stop_price=float(stop_price or 0.0),
        atr=float(signal.atr or 0.0),
        confidence=1.0,
        bar_timestamp=int(signal.signal_bar_ts or 0),
        explainability=exp,
        decision_id=did,
        sleeve=str(sleeve or ""),
        entry_authority=ENTRY_AUTHORITY_DAY_V2_CONFIRMED,
        client_order_id=client_oid,
        trailing_buy_intent_id="",
        fill_engine_id=DAY_V2_ENGINE_ID,
        fill_opportunity_id=str(signal.opportunity_id or ""),
    )
    if not result:
        rej = day_v2_submit_reject_reason(engine)
        get_decision_event_emitter().emit_order_lifecycle_event(
            engine_id=DAY_V2_ENGINE_ID,
            setup=str(signal.setup or ""),
            symbol=symbol,
            signal_bar_close_ts=int(signal.signal_bar_ts or 0) + 60,
            outcome="ORDER_REJECTED",
            decision_id=did,
            opportunity_id=str(signal.opportunity_id or ""),
            intent_id=str(reservation_id or ""),
            reservation_id=str(reservation_id or ""),
            client_order_id=client_oid,
            order_submitted_at_utc=submit_started_utc,
            reject_reason=str(rej or ""),
        )
        logger.info(
            "DAY_V2_DIRECT_SUBMIT_REJECTED symbol=%s setup=%s reject=%s",
            symbol,
            signal.setup,
            rej,
        )
        return None

    filled_utc = str(result.get("timestamp") or datetime.now(timezone.utc).isoformat())
    get_decision_event_emitter().emit_order_lifecycle_event(
        engine_id=DAY_V2_ENGINE_ID,
        setup=str(signal.setup or ""),
        symbol=symbol,
        signal_bar_close_ts=int(signal.signal_bar_ts or 0) + 60,
        outcome="ORDER_FILLED",
        decision_id=did,
        opportunity_id=str(signal.opportunity_id or ""),
        intent_id=str(reservation_id or ""),
        reservation_id=str(reservation_id or ""),
        client_order_id=client_oid,
        exchange_order_id=str(result.get("order_id") or ""),
        mystic_trade_id=str(result.get("trade_id") or ""),
        order_submitted_at_utc=submit_started_utc,
        order_filled_at_utc=filled_utc,
        filled_price=float(result.get("price") or ask),
        filled_qty=float(result.get("quantity") or qty),
    )

    # Mark the DAY V2 opportunity consumed so the same move cannot re-enter.
    try:
        from backend.services.day_v2.migrations import consume_opportunity

        consume_opportunity(
            str(getattr(engine, "db_path", "") or ""),
            str(signal.opportunity_id or ""),
            symbol,
            str(signal.setup or ""),
            trade_id=str(result.get("trade_id") or ""),
        )
    except Exception:
        logger.warning("DAY_V2_DIRECT_CONSUME_OPP_FAILED symbol=%s", symbol, exc_info=True)

    result = dict(result)
    result["entry_authority"] = ENTRY_AUTHORITY_DAY_V2_CONFIRMED
    result["entry_policy_version"] = DAY_DIRECT_ENTRY_V1
    result["decision_id"] = did
    engine.last_buy_outcome = "DAY_V2_DIRECT_FILLED"
    logger.warning(
        "DAY_V2_DIRECT_FILLED symbol=%s setup=%s opp=%s qty=%.8f price=%.6f order=%s policy=%s",
        symbol,
        signal.setup,
        signal.opportunity_id,
        float(result.get("quantity") or qty),
        float(result.get("price") or ask),
        str(result.get("order_id") or ""),
        DAY_DIRECT_ENTRY_V1,
    )
    return result
