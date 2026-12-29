"""DAY V2 live exit evaluation.

Evaluates real open positions with engine_id='DAY_V2'. Returns an action
dict or None. Called from portfolio_engine._check_exit_conditions.

This is NOT shadow-only. It routes to real order execution. Do not add
assert_no_live_authority() calls here.

Exit priority:
    1. CATASTROPHIC_PROTECTION — verified setups use their fixed percent;
       structure setups use max(3x 15m ATR, anchor distance plus one ATR).
    2. WINNER_PROTECTION — an armed runner_stop sells when price trades through it.
    3. LEARNED_CONTINUATION — a finite terminal net worse than liquidation sells.
       A missing terminal holds. An equal terminal holds.
    4. STRUCTURAL_INVALIDATION — after the existing closed-bar confirmation,
       price below the entry anchor sells only when the learned terminal is
       missing or no longer better than liquidation.
    5. Maximum hold — 60 minutes for verified lead-lag, 300 minutes for
       structure setups. There is no minimum hold.
"""

from __future__ import annotations

import logging
import time

from backend.services.day_v2.config import (
    DAY_V2_CATASTROPHIC_ANCHOR_BUFFER_ATR,
    DAY_V2_CATASTROPHIC_ATR_MULTIPLIER,
    DAY_V2_MAX_HOLD_MINUTES,
    DAY_V2_STRUCTURAL_INVALIDATION_BARS_CLOSED,
)
from backend.services.day_v2.winner_contract import (
    DAY_EXIT_CONTRACT_RUNNER,
    LEGACY_ATR_1H_PER_ATR_15M,
    RUNNER_ACTIVATION_ATR_1H,
    RUNNER_TIGHT_TRAIL_ATR_1H,
    RUNNER_TRAIL_ATR_1H,
    objective_level,
    runner_stop,
)

logger = logging.getLogger(__name__)

DAY_V2_ENGINE_ID: str = "DAY_V2"


def catastrophic_threshold_price(entry_price: float, atr_at_entry: float, structural_anchor: float) -> float:
    """Price at which catastrophic protection fires.

    The distance is the larger of 3x 15m ATR and (entry-to-anchor plus one
    15m ATR). Missing or non-positive anchors keep the 3x ATR distance so
    hard safety is not removed.
    """
    atr_distance = DAY_V2_CATASTROPHIC_ATR_MULTIPLIER * max(0.0, atr_at_entry)
    if entry_price > 0 and atr_at_entry > 0 and 0.0 < structural_anchor < entry_price:
        outside_structure = (entry_price - structural_anchor) + DAY_V2_CATASTROPHIC_ANCHOR_BUFFER_ATR * atr_at_entry
        atr_distance = max(atr_distance, outside_structure)
    return entry_price - atr_distance


_DAY_V2_RECORDED_EXIT_REASONS: dict[str, str] = {
    "DAY_V2_CATASTROPHIC_PROTECTION": "STOP_LOSS_EXIT",
    "DAY_V2_STRUCTURAL_INVALIDATION": "THESIS_INVALIDATION_EXIT",
    "DAY_V2_WINNER_PROTECTION": "TRAILING_STOP_EXIT",
    "DAY_V2_OBJECTIVE_COMPLETE": "NET_PROFIT_EXIT",
    "DAY_V2_LEARNED_CONTINUATION": "LEARNED_CONTINUATION_EXIT",
    "DAY_V2_TIME_EXPIRATION": "TIME_STOP_EXIT",
    "DAY_V2_VERIFIED_HORIZON_EXIT": "DAY_V2_VERIFIED_HORIZON_EXIT",
}


def day_v2_recorded_exit_reason(exit_trigger: str) -> str:
    """Reporting label for a known DAY V2 exit trigger, else '' (caller keeps its existing label)."""
    return _DAY_V2_RECORDED_EXIT_REASONS.get(str(exit_trigger or "").strip().upper(), "")


def _runner_state(
    *,
    entry_price: float,
    highest_price: float,
    atr_at_entry: float,
    target_price: float,
    estimated_roundtrip_cost: float,
    setup: str,
    atr_1h_at_entry: float,
    objective_structural: float,
    objective_atr_mult: float,
    structural_emphasis: float,
    runner_activation_mult: float,
    runner_trail_mult: float,
    runner_tighten_mult: float,
) -> tuple[float, float, dict]:
    """(1h ATR, objective, runner_stop state) exactly as the live exit evaluates them."""
    atr_1h = float(atr_1h_at_entry or 0.0)
    if atr_1h <= 0 and atr_at_entry > 0:
        atr_1h = LEGACY_ATR_1H_PER_ATR_15M * atr_at_entry
    structural = float(objective_structural or 0.0) or float(target_price or 0.0)
    objective = objective_level(setup, entry_price, atr_1h, structural, atr_mult=objective_atr_mult, structural_emphasis=structural_emphasis) if atr_1h > 0 else 0.0
    runner = runner_stop(
        entry_price=entry_price,
        highest_price=highest_price,
        atr_1h=atr_1h,
        objective=objective,
        estimated_roundtrip_cost=estimated_roundtrip_cost,
        activation_mult=runner_activation_mult,
        trail_mult=runner_trail_mult,
        tighten_mult=runner_tighten_mult,
    )
    return atr_1h, objective, runner


def day_v2_exit_policy() -> dict:
    """Status description of the DAY_V2 live exit contract."""
    return {
        "exit_contract": DAY_EXIT_CONTRACT_RUNNER,
        "automated_sells_triggered_by": "day_v2_live_exit_contract",
        "exit_paths": [
            "DAY_V2_CATASTROPHIC_PROTECTION",
            "DAY_V2_WINNER_PROTECTION",
            "DAY_V2_LEARNED_CONTINUATION",
            "DAY_V2_STRUCTURAL_INVALIDATION",
            "DAY_V2_TIME_EXPIRATION",
            "DAY_V2_VERIFIED_HORIZON_EXIT",
        ],
        "catastrophic_basis": (f"low <= entry - max({DAY_V2_CATASTROPHIC_ATR_MULTIPLIER}x 15m ATR, entry-to-anchor + {DAY_V2_CATASTROPHIC_ANCHOR_BUFFER_ATR}x 15m ATR)"),
        "structural_invalidation_bars_required": DAY_V2_STRUCTURAL_INVALIDATION_BARS_CLOSED,
        "runner_activation_atr_1h": RUNNER_ACTIVATION_ATR_1H,
        "runner_trail_atr_1h": RUNNER_TRAIL_ATR_1H,
        "runner_tight_trail_atr_1h": RUNNER_TIGHT_TRAIL_ATR_1H,
        "runner_requires_trail_above_breakeven_after_cost": True,
        "hold_time_is_exit_authority": False,
        "time_exit_sell_path_active": True,
        "structure_max_hold_minutes": DAY_V2_MAX_HOLD_MINUTES,
        "fixed_take_profit_active": False,
        "stop_tp_fields_drive_engine_exits": False,
        "code_path": "monitor_all_positions -> _check_exit_conditions -> evaluate_day_v2_exit",
    }


def preview_day_v2_exit(
    *,
    entry_price: float,
    current_price: float,
    highest_price: float,
    atr_at_entry: float,
    structural_anchor: float,
    target_price: float,
    entry_time: float,
    estimated_roundtrip_cost: float,
    setup: str = "",
    atr_1h_at_entry: float = 0.0,
    objective_structural: float = 0.0,
    objective_atr_mult: float = 1.0,
    structural_emphasis: float = 1.0,
    runner_activation_mult: float = 1.0,
    runner_trail_mult: float = 1.0,
    runner_tighten_mult: float = 1.0,
    now: float | None = None,
) -> dict:
    """Read-only status view of the DAY_V2 exit contract. Never an exit decision.

    Levels come from the same functions ``evaluate_day_v2_exit`` uses. There is
    no time exit, fixed take-profit, or percentage stop in this contract.
    """
    ts = time.time() if now is None else float(now)
    hold_minutes = max(0.0, (ts - entry_time) / 60.0) if entry_time > 0 else 0.0
    bars_held_approx = int(hold_minutes / 15.0)
    catastrophic = catastrophic_threshold_price(entry_price, atr_at_entry, structural_anchor) if entry_price > 0 and atr_at_entry > 0 else None
    atr_1h, objective, runner = _runner_state(
        entry_price=entry_price,
        highest_price=highest_price,
        atr_at_entry=atr_at_entry,
        target_price=target_price,
        estimated_roundtrip_cost=estimated_roundtrip_cost,
        setup=setup,
        atr_1h_at_entry=atr_1h_at_entry,
        objective_structural=objective_structural,
        objective_atr_mult=objective_atr_mult,
        structural_emphasis=structural_emphasis,
        runner_activation_mult=runner_activation_mult,
        runner_trail_mult=runner_trail_mult,
        runner_tighten_mult=runner_tighten_mult,
    )
    activation_mult = RUNNER_ACTIVATION_ATR_1H * max(0.80, min(1.25, float(runner_activation_mult or 1.0)))
    arming_price = entry_price + activation_mult * atr_1h if atr_1h > 0 and entry_price > 0 else None
    structural_active = structural_anchor > 0 and bars_held_approx >= DAY_V2_STRUCTURAL_INVALIDATION_BARS_CLOSED
    if runner["activated"]:
        authority = "DAY_V2_LEARNED_CONTINUATION"
        next_exit = "learned terminal net < unrealized net"
    elif structural_active:
        authority = "DAY_V2_STRUCTURAL_INVALIDATION"
        next_exit = f"price < structural anchor {structural_anchor:.6f}"
    else:
        authority = "DAY_V2_CATASTROPHIC_PROTECTION"
        next_exit = f"low <= catastrophic {catastrophic:.6f}" if catastrophic else "no executable exit level (missing entry ATR)"
    return {
        "exit_contract": DAY_EXIT_CONTRACT_RUNNER,
        "catastrophic_price": catastrophic,
        "structural_anchor": structural_anchor if structural_anchor > 0 else None,
        "structural_invalidation_active": bool(structural_active),
        "structural_invalidation_bars_required": DAY_V2_STRUCTURAL_INVALIDATION_BARS_CLOSED,
        "bars_held_approx": bars_held_approx,
        "atr_1h": atr_1h or None,
        "objective_price": objective or None,
        "objective_reached": bool(runner["objective_reached"]),
        "runner_arming_price": arming_price,
        "runner_activated": bool(runner["activated"]),
        "runner_stop": runner["stop"] or None,
        "runner_trail_atr_1h": runner["trail_atr_1h"] or None,
        "high_water": max(float(highest_price or 0.0), float(entry_price or 0.0)) or None,
        "current_exit_authority": authority,
        "next_executable_exit_condition": next_exit,
        "hold_minutes": round(hold_minutes, 2),
        "hold_time_is_exit_authority": False,
        "time_exit": None,
        "fixed_take_profit": None,
    }


def _managed_day_sell(
    *,
    entry_price: float,
    current_price: float,
    bar_low: float,
    highest_price: float,
    atr_at_entry: float,
    structural_anchor: float,
    target_price: float,
    estimated_roundtrip_cost: float,
    setup: str,
    atr_1h_at_entry: float,
    objective_structural: float,
    objective_atr_mult: float,
    structural_emphasis: float,
    runner_activation_mult: float,
    runner_trail_mult: float,
    runner_tighten_mult: float,
    expected_terminal_net: float | None,
    hold_minutes: float,
    include_structure_clock: bool,
) -> dict | None:
    """Armed trail, learned continuation, thesis break, and the 300-minute ceiling.

    The 300-minute clock applies only to structure setups. Verified lead-lag
    keeps its own 60-minute ceiling in the caller. A missing terminal holds.
    """
    _atr_1h, _objective, runner = _runner_state(
        entry_price=entry_price,
        highest_price=highest_price,
        atr_at_entry=atr_at_entry,
        target_price=target_price,
        estimated_roundtrip_cost=estimated_roundtrip_cost,
        setup=setup,
        atr_1h_at_entry=atr_1h_at_entry,
        objective_structural=objective_structural,
        objective_atr_mult=objective_atr_mult,
        structural_emphasis=structural_emphasis,
        runner_activation_mult=runner_activation_mult,
        runner_trail_mult=runner_trail_mult,
        runner_tighten_mult=runner_tighten_mult,
    )
    if runner.get("activated") and current_price <= float(runner.get("stop") or 0.0):
        return {
            "action": "sell",
            "reason": "DAY_V2_WINNER_PROTECTION",
            "exit_price_estimate": float(runner["stop"]),
            "detail": f"price={current_price:.6f} <= runner_stop={float(runner['stop']):.6f}",
        }
    unrealized_net = (current_price - entry_price) / entry_price - float(estimated_roundtrip_cost or 0.0)
    from backend.services.adaptive_learning import learned_hold_or_exit

    learned = learned_hold_or_exit(expected_terminal_net=expected_terminal_net, unrealized_net=unrealized_net)
    if learned == "exit":
        return {
            "action": "sell",
            "reason": "DAY_V2_LEARNED_CONTINUATION",
            "exit_price_estimate": current_price,
            "detail": f"unrealized={unrealized_net:.6f} terminal={float(expected_terminal_net):.6f}",
        }
    bars_held = int(hold_minutes / 15.0)
    # Learned continuation holds on an equal terminal. Structural invalidation
    # still sells a broken thesis unless the terminal is strictly better than
    # cashing out now.
    terminal_still_holds = False
    if expected_terminal_net is not None:
        try:
            terminal_still_holds = float(expected_terminal_net) > unrealized_net
        except (TypeError, ValueError):
            terminal_still_holds = False
    if structural_anchor > 0 and current_price < structural_anchor and bars_held >= DAY_V2_STRUCTURAL_INVALIDATION_BARS_CLOSED and not terminal_still_holds:
        return {
            "action": "sell",
            "reason": "DAY_V2_STRUCTURAL_INVALIDATION",
            "exit_price_estimate": current_price,
            "detail": f"price={current_price:.6f} < anchor={structural_anchor:.6f} bars={bars_held}",
        }
    if include_structure_clock and hold_minutes >= DAY_V2_MAX_HOLD_MINUTES:
        return {
            "action": "sell",
            "reason": "DAY_V2_TIME_EXPIRATION",
            "exit_price_estimate": current_price,
            "detail": f"hold={hold_minutes:.1f}min >= {DAY_V2_MAX_HOLD_MINUTES:.0f}min structure ceiling",
        }
    return None


def evaluate_day_v2_exit(
    *,
    engine_id: str,
    entry_price: float,
    current_price: float,
    bar_low: float,
    highest_price: float,
    atr_at_entry: float,
    structural_anchor: float,
    target_price: float,
    entry_time: float,
    estimated_roundtrip_cost: float,
    setup: str = "",
    atr_1h_at_entry: float = 0.0,
    objective_structural: float = 0.0,
    objective_atr_mult: float = 1.0,
    structural_emphasis: float = 1.0,
    runner_activation_mult: float = 1.0,
    runner_trail_mult: float = 1.0,
    runner_tighten_mult: float = 1.0,
    expected_terminal_net: float | None = None,
    now: float | None = None,
) -> dict | None:
    """Evaluate all DAY V2 exit roles.

    Args:
        engine_id: Must be "DAY_V2" or this function returns None.
        entry_price: Average fill price.
        current_price: Current executable mark.
        bar_low: Lowest price since entry (catastrophic check).
        highest_price: High-water mark since entry (runner ratchet).
        atr_at_entry: 15m ATR at entry (absolute price units).
        structural_anchor: Price below which the thesis is invalid.
        target_price: Entry-time setup target; objective fallback for
            positions opened before the structural objective was stamped.
        entry_time: Unix epoch of position open.
        estimated_roundtrip_cost: Total cost fraction (e.g. 0.0006).
        setup: Entry setup name (selects the objective ATR floor).
        atr_1h_at_entry: 1h ATR at entry; 0 means a pre-runner position,
            which uses LEGACY_ATR_1H_PER_ATR_15M x atr_at_entry.
        objective_structural: Setup structural objective stamped at entry.
        now: Evaluation clock (defaults to wall clock). The lifecycle
            simulator passes each bar's close time.

    Returns:
        {"action": "sell", "reason": str, "exit_price_estimate": float,
         "detail": str}
        or None if no exit condition is met.
    """
    if engine_id != DAY_V2_ENGINE_ID:
        return None
    if entry_price <= 0 or current_price <= 0:
        return None

    now = time.time() if now is None else float(now)
    hold_minutes = max(0.0, (now - entry_time) / 60.0) if entry_time > 0 else 0.0

    # Verified alpha setups (e.g. BTC_LEAD_LAG_CATCHUP) use their validated
    # fixed-horizon + wide-catastrophic contract instead of the inverted
    # continuation surface.
    from backend.services.verified_alpha_signals import (
        DAY_LEAD_LAG_CATASTROPHIC_PCT,
        DAY_LEAD_LAG_MAX_HOLD_MIN,
        DAY_VERIFIED_SETUPS,
    )

    if str(setup or "").strip().upper() in DAY_VERIFIED_SETUPS:
        effective_low = min(bar_low, current_price) if bar_low > 0 else current_price
        adverse_move = (entry_price - effective_low) / entry_price if effective_low > 0 else 0.0
        if adverse_move >= DAY_LEAD_LAG_CATASTROPHIC_PCT:
            exit_px = entry_price * (1.0 - DAY_LEAD_LAG_CATASTROPHIC_PCT)
            logger.warning(
                "DAY_V2_VERIFIED_CATASTROPHIC setup=%s adverse=%.4f%% threshold=%.4f%%",
                setup,
                adverse_move * 100.0,
                DAY_LEAD_LAG_CATASTROPHIC_PCT * 100.0,
            )
            return {
                "action": "sell",
                "reason": "DAY_V2_CATASTROPHIC_PROTECTION",
                "exit_price_estimate": exit_px,
                "detail": f"verified_adverse={adverse_move * 100:.2f}% >= {DAY_LEAD_LAG_CATASTROPHIC_PCT * 100:.2f}%",
            }
        managed = _managed_day_sell(
            entry_price=entry_price,
            current_price=current_price,
            bar_low=bar_low,
            highest_price=highest_price,
            atr_at_entry=atr_at_entry,
            structural_anchor=structural_anchor,
            target_price=target_price,
            estimated_roundtrip_cost=estimated_roundtrip_cost,
            setup=setup,
            atr_1h_at_entry=atr_1h_at_entry,
            objective_structural=objective_structural,
            objective_atr_mult=objective_atr_mult,
            structural_emphasis=structural_emphasis,
            runner_activation_mult=runner_activation_mult,
            runner_trail_mult=runner_trail_mult,
            runner_tighten_mult=runner_tighten_mult,
            expected_terminal_net=expected_terminal_net,
            hold_minutes=hold_minutes,
            include_structure_clock=False,
        )
        if managed is not None:
            return managed
        if hold_minutes >= DAY_LEAD_LAG_MAX_HOLD_MIN:
            logger.info(
                "DAY_V2_VERIFIED_HORIZON_EXIT setup=%s hold=%.1fmin price=%.6f",
                setup,
                hold_minutes,
                current_price,
            )
            return {
                "action": "sell",
                "reason": "DAY_V2_VERIFIED_HORIZON_EXIT",
                "exit_price_estimate": current_price,
                "detail": f"setup={setup} hold={hold_minutes:.1f}min >= {DAY_LEAD_LAG_MAX_HOLD_MIN:.0f}min",
            }
        return None

    # Role 1: Catastrophic protection — uses the lowest price since entry.
    # Sits outside the structural anchor when that anchor is known, so a quiet
    # 15m ATR cannot front-run normal thesis invalidation.
    if atr_at_entry > 0:
        exit_px = catastrophic_threshold_price(entry_price, atr_at_entry, structural_anchor)
        if max(bar_low, 0.0) <= exit_px:
            adverse_move = (entry_price - max(bar_low, 0.0)) / entry_price
            catastro_pct = (entry_price - exit_px) / entry_price
            logger.warning(
                "DAY_V2_CATASTROPHIC symbol=? adverse=%.4f%% threshold=%.4f%% exit_est=%.6f",
                adverse_move * 100,
                catastro_pct * 100,
                exit_px,
            )
            return {
                "action": "sell",
                "reason": "DAY_V2_CATASTROPHIC_PROTECTION",
                "exit_price_estimate": exit_px,
                "detail": (f"adverse={adverse_move * 100:.2f}% >= {catastro_pct * 100:.2f}% (outside anchor or {DAY_V2_CATASTROPHIC_ATR_MULTIPLIER}x ATR)"),
            }

    return _managed_day_sell(
        entry_price=entry_price,
        current_price=current_price,
        bar_low=bar_low,
        highest_price=highest_price,
        atr_at_entry=atr_at_entry,
        structural_anchor=structural_anchor,
        target_price=target_price,
        estimated_roundtrip_cost=estimated_roundtrip_cost,
        setup=setup,
        atr_1h_at_entry=atr_1h_at_entry,
        objective_structural=objective_structural,
        objective_atr_mult=objective_atr_mult,
        structural_emphasis=structural_emphasis,
        runner_activation_mult=runner_activation_mult,
        runner_trail_mult=runner_trail_mult,
        runner_tighten_mult=runner_tighten_mult,
        expected_terminal_net=expected_terminal_net,
        hold_minutes=hold_minutes,
        include_structure_clock=True,
    )
