"""Chronological, simulated execution of the verified DAY and SCALP signals."""

from __future__ import annotations

import heapq
import math
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field
from itertools import count, groupby
from typing import Protocol

from backend.services.two_engine_capital import DAY_V2_ENGINE_ID, SCALP_V2_ENGINE_ID
from backend.services.verified_alpha_signals import (
    VERIFIED_MAX_CONCURRENT_PER_ENGINE,
    VERIFIED_SIGNAL_COOLDOWN_SEC,
)

__all__ = ["Candidate", "CoverageGap", "Execution", "ReplaySpec", "compare"]

_ENGINES = (DAY_V2_ENGINE_ID, SCALP_V2_ENGINE_ID)
_ENGINE_IDS = {"DAY": _ENGINES[0], "SCALP": _ENGINES[1], **{engine: engine for engine in _ENGINES}}


@dataclass(frozen=True)
class Candidate:
    key: str
    engine: str
    symbol: str
    setup: str
    time: float
    structural_score: float
    adaptive_score: float | None
    requested_notional: float | None


@dataclass(frozen=True)
class Execution:
    filled_at: float
    price: float
    quantity: float
    fee_rate: float


@dataclass(frozen=True)
class ReplaySpec:
    start_cash: float
    start_equity: float
    day_share: float
    scalp_share: float
    minimum_notional: float = 10


class CoverageGap(Exception):  # noqa: N818 - public venue API
    """The venue lacks data needed to model an order."""


class _Venue(Protocol):
    def entry(self, candidate: Candidate, max_notional: float, depleted: dict) -> Execution | None: ...

    def exit(self, candidate: Candidate, entry: Execution, depleted: dict) -> Execution | None: ...


def _engine(candidate: Candidate) -> str:
    try:
        return _ENGINE_IDS[candidate.engine.strip().upper()]
    except KeyError:
        raise ValueError(f"unknown replay engine: {candidate.engine!r}") from None


def _symbol(candidate: Candidate) -> str:
    return candidate.symbol.strip().upper().replace("/", "").replace("-", "")


def _structural_order(candidate: Candidate) -> tuple[float, str, str, str]:
    return -candidate.structural_score, _symbol(candidate), candidate.setup, candidate.key


def _close(left: float, right: float) -> bool:
    return math.isclose(left, right, rel_tol=1e-12, abs_tol=1e-9)


def _execution_values(execution: Execution, earliest: float) -> tuple[float, float]:
    gross = execution.price * execution.quantity
    fee = gross * execution.fee_rate
    if (
        not all(math.isfinite(value) for value in (execution.filled_at, gross, fee))
        or execution.filled_at < earliest
        or execution.price <= 0
        or execution.quantity <= 0
        or not 0 <= execution.fee_rate < 1
    ):
        raise ValueError(f"invalid replay execution: {execution!r}")
    return gross, fee


@dataclass
class _Coverage:
    candidates: Counter[str] = field(default_factory=Counter)
    orders: Counter[str] = field(default_factory=Counter)
    realized_pnl: float = 0.0
    peak_realized_pnl: float = 0.0
    realized_drawdown: float = 0.0
    entry_turnover: float = 0.0

    def as_dict(self) -> dict:
        return {
            "realized_pnl": self.realized_pnl,
            "realized_drawdown_usd": self.realized_drawdown,
            "entry_turnover_usd": self.entry_turnover,
            "trade_count": self.orders["exit_filled"],
            "candidate_coverage": dict(self.candidates),
            "order_coverage": dict(self.orders),
            "coverage_complete": not (self.candidates["missing_sizing"] or self.orders["entry_gap"] or self.orders["exit_filled"] != self.orders["entry_filled"]),
        }


@dataclass
class _Position:
    candidate: Candidate
    entry: Execution
    commitment: float
    cost: float = 0.0
    entry_fee: float = 0.0


class _Scenario:
    def __init__(self, spec: ReplaySpec, venue: _Venue) -> None:
        self.spec = spec
        self.venue = venue
        self.depleted: dict = {}
        self.cash = spec.start_cash
        self.equity = spec.start_equity
        self.shares = dict(zip(_ENGINES, (spec.day_share, spec.scalp_share), strict=True))
        self.positions: dict[str, dict[str, _Position]] = {engine: {} for engine in _ENGINES}
        self.last_trade: dict[tuple[str, str], float] = {}
        self.events: list[tuple[float, int, _Position, Execution | None]] = []
        self.sequence = count()
        self.totals = _Coverage()
        self.engines = {engine: _Coverage() for engine in _ENGINES}
        self.strategies: dict[str, dict[str, _Coverage]] = {engine: {} for engine in _ENGINES}
        self.adaptive_groups: Counter[str] = Counter()
        self.resolved_executions: list[dict] = []

    def _coverage(self, candidate: Candidate) -> tuple[_Coverage, ...]:
        engine = _engine(candidate)
        if candidate.setup not in self.strategies[engine]:
            self.strategies[engine][candidate.setup] = _Coverage()
        return self.totals, self.engines[engine], self.strategies[engine][candidate.setup]

    def _candidate(self, candidate: Candidate, reason: str) -> None:
        for stats in self._coverage(candidate):
            stats.candidates[reason] += 1

    def _order(self, candidate: Candidate, reason: str) -> None:
        for stats in self._coverage(candidate):
            stats.orders[reason] += 1

    def _schedule(self, time: float, position: _Position, exit_fill: Execution | None = None) -> None:
        heapq.heappush(self.events, (time, next(self.sequence), position, exit_fill))

    def settle(self, until: float) -> None:
        while self.events and self.events[0][0] <= until:
            time, _, position, exit_fill = heapq.heappop(self.events)
            candidate = position.candidate
            engine, symbol = _engine(candidate), _symbol(candidate)
            self.last_trade[engine, symbol] = time
            if exit_fill is not None:
                gross, fee = _execution_values(exit_fill, position.entry.filled_at)
                proceeds = gross - fee
                self.cash += proceeds
                self.equity += proceeds - position.cost
                del self.positions[engine][symbol]
                self._order(candidate, "exit_filled")
                net = proceeds - position.cost - position.entry_fee
                self.resolved_executions.append(
                    {
                        "prediction_id": candidate.key,
                        "closed_at": time,
                        "net_usd": net,
                        "net_return": net / (position.cost + position.entry_fee),
                    }
                )
                for stats in self._coverage(candidate):
                    stats.realized_pnl += net
                    stats.peak_realized_pnl = max(stats.peak_realized_pnl, stats.realized_pnl)
                    stats.realized_drawdown = max(stats.realized_drawdown, stats.peak_realized_pnl - stats.realized_pnl)
                continue

            gross, fee = _execution_values(position.entry, candidate.time)
            position.cost = position.commitment = gross
            position.entry_fee = fee
            self.cash -= gross + fee
            self.equity -= fee
            self._order(candidate, "entry_filled")
            for stats in self._coverage(candidate):
                stats.entry_turnover += gross
            self._order(candidate, "exit_attempted")
            try:
                exit_fill = self.venue.exit(candidate, position.entry, self.depleted)
            except CoverageGap:
                self._order(candidate, "exit_gap")
                continue
            if exit_fill is None:
                self._order(candidate, "exit_unfilled")
                continue
            _execution_values(exit_fill, time)
            if not _close(exit_fill.quantity, position.entry.quantity):
                if exit_fill.quantity > position.entry.quantity:
                    raise ValueError(f"exit exceeds position for {candidate.key!r}")
                # This replay models whole-position exits. No partial proceeds or
                # PnL are credited when the full exit cannot be substantiated.
                self._order(candidate, "exit_partial")
                continue
            self._schedule(exit_fill.filled_at, position, exit_fill)

    def _decide(self, candidate: Candidate) -> None:
        engine, symbol = _engine(candidate), _symbol(candidate)
        positions = self.positions[engine]
        if symbol in positions:
            self._candidate(candidate, "symbol_open")
            return
        if len(positions) >= VERIFIED_MAX_CONCURRENT_PER_ENGINE:
            self._candidate(candidate, "engine_capacity")
            return
        if candidate.time - self.last_trade.get((engine, symbol), -math.inf) < VERIFIED_SIGNAL_COOLDOWN_SEC:
            self._candidate(candidate, "cooldown")
            return
        if candidate.requested_notional is None:
            self._candidate(candidate, "missing_sizing")
            return
        if candidate.requested_notional < self.spec.minimum_notional:
            self._candidate(candidate, "below_minimum_request")
            return

        pending = sum(p.commitment for book in self.positions.values() for p in book.values() if p.cost == 0)
        available = self.cash - pending
        sleeve = self.equity * self.shares[engine] - sum(p.commitment for p in positions.values())
        budget = min(candidate.requested_notional, available, sleeve)
        if budget < self.spec.minimum_notional:
            self._candidate(candidate, "cash_limited" if available <= sleeve else "sleeve_limited")
            return

        self._candidate(candidate, "entry_attempted")
        self._order(candidate, "entry_attempted")
        try:
            entry = self.venue.entry(candidate, budget, self.depleted)
        except CoverageGap:
            self._order(candidate, "entry_gap")
            return
        if entry is None:
            self._order(candidate, "entry_unfilled")
            return
        gross, fee = _execution_values(entry, candidate.time)
        if gross + fee > budget and not _close(gross + fee, budget):
            raise ValueError(f"entry exceeds all-in budget for {candidate.key!r}")
        position = positions[symbol] = _Position(candidate, entry, budget)
        self._schedule(entry.filled_at, position)

    def decide_group(self, candidates: list[Candidate], adaptive_engine: str | None) -> None:
        engine = _engine(candidates[0])
        ranked = sorted(candidates, key=_structural_order)
        for candidate in ranked:
            self._candidate(candidate, "seen")
            if candidate.adaptive_score is not None:
                self._candidate(candidate, "adaptive_score_available")
            if candidate.requested_notional is not None:
                self._candidate(candidate, "sizing_available")
        if engine == SCALP_V2_ENGINE_ID:
            unique = {}
            for candidate in ranked:
                symbol = _symbol(candidate)
                if symbol in unique:
                    self._candidate(candidate, "duplicate_symbol")
                else:
                    unique[symbol] = candidate
            ranked = list(unique.values())
        if engine == adaptive_engine and len(ranked) > 1:
            if all(candidate.adaptive_score is not None for candidate in ranked):
                self.adaptive_groups["ranked"] += 1
                ranked.sort(key=lambda candidate: -(candidate.adaptive_score or 0.0))
            else:
                self.adaptive_groups["structural_fallback"] += 1
        for candidate in ranked:
            self._decide(candidate)
            self.settle(candidate.time)

    def result(self) -> dict:
        self.settle(math.inf)
        return {
            **self.totals.as_dict(),
            "ending_free_cash": self.cash,
            "open_positions": sum(map(len, self.positions.values())),
            "adaptive_groups": dict(self.adaptive_groups),
            "resolved_executions": self.resolved_executions,
            "by_engine": {engine: stats.as_dict() for engine, stats in self.engines.items()},
            "by_strategy": {engine: {setup: stats.as_dict() for setup, stats in strategies.items()} for engine, strategies in self.strategies.items()},
        }


def compare(candidates: Iterable[Candidate], spec: ReplaySpec, venue: _Venue) -> dict:
    """Run independent ``structural``, ``adaptive_day``, and ``adaptive_scalp`` scenarios.

    Timestamps are epoch seconds; filled events due at a decision are settled
    first, then DAY precedes SCALP. Higher scores rank first. Competition is
    within one engine and decision time, after SCALP's structural symbol dedup.

    The venue is called for entry at decision time and for exit at entry fill
    time. ``max_notional`` is an all-in quote cap (entry notional plus fee);
    the venue must return a valid fill within it or ``None`` for a known
    no-fill. Raise ``CoverageGap`` for missing data. Model any depth mutation
    in the supplied scenario-local ``depleted`` dict, scoped to the relevant
    book/time/side; callbacks may quote fills dated after the call.

    Pending buys reserve their full cap; filled buys commit cost basis until
    exit. Sleeve equity is at cost, adjusted for booked fees and realized
    gains/losses (no marks are available). Only complete round trips contribute
    to ``realized_pnl``. False ``coverage_complete`` means the PnL is a subtotal,
    not evidence of profitability. Unattempted/missing inputs can also be
    inspected via candidate coverage. Absent counter keys mean zero.
    """
    values = (spec.start_cash, spec.start_equity, spec.day_share, spec.scalp_share, spec.minimum_notional)
    if not all(math.isfinite(value) and value >= 0 for value in values) or spec.day_share + spec.scalp_share > 1 or spec.minimum_notional <= 0:
        raise ValueError("invalid replay capital or sleeve configuration")

    ordered = list(candidates)
    for candidate in ordered:
        if (
            not math.isfinite(candidate.time)
            or not math.isfinite(candidate.structural_score)
            or (candidate.adaptive_score is not None and not math.isfinite(candidate.adaptive_score))
            or (candidate.requested_notional is not None and not math.isfinite(candidate.requested_notional))
        ):
            raise ValueError(f"non-finite replay candidate: {candidate.key!r}")

    def group_key(candidate: Candidate) -> tuple[float, int]:
        return candidate.time, _ENGINES.index(_engine(candidate))

    ordered.sort(key=group_key)
    groups = [(time, list(group)) for (time, _), group in groupby(ordered, key=group_key)]
    results = {}
    for name, adaptive in (("structural", None), ("adaptive_day", _ENGINES[0]), ("adaptive_scalp", _ENGINES[1])):
        scenario = _Scenario(spec, venue)
        for time, group in groups:
            scenario.settle(time)
            scenario.decide_group(group, adaptive)
        results[name] = scenario.result()
    return results
