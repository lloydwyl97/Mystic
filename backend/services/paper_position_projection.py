"""Lossless quantity/cost aggregation for the legacy symbol-keyed paper cache.

The cache is not the trading ledger. DAY and SCALP lot identities, fills and
balances remain in their existing authoritative SQLite stores. This projection
only prevents two lots on one symbol from fighting over a single Redis key.
"""
from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass

from backend.utils.symbols import normalize_symbol


@dataclass(frozen=True)
class PaperSymbolProjection:
    symbol: str
    quantity: float
    average_price: float
    entry_time: float
    repair_add_count: int
    last_repair_add_ts: float
    entry_strategy_id: str
    sleeve: str
    trade_ids: tuple[str, ...]
    entry_fee: float


def project_paper_lots(rows) -> dict[str, PaperSymbolProjection]:
    """Project positive canonical lots once, without discarding same-coin lots."""
    grouped = defaultdict(list)
    for raw, quantity, entry, opened, repairs, repaired_at, strategy, sleeve, trade_id, fee in rows:
        symbol = normalize_symbol(str(raw).split("::", 1)[-1])
        qty, price = float(quantity or 0), float(entry or 0)
        if qty <= 0:
            continue
        if not symbol or not all(math.isfinite(x) for x in (qty, price)) or price <= 0:
            # A malformed authoritative lot must not result in removing it
            # from the cache as if it were closed.
            raise ValueError(f"invalid paper projection lot {raw!r}")
        grouped[symbol].append(
            (qty, price, float(opened or 0), int(repairs or 0), float(repaired_at or 0),
             str(strategy or "day"), str(sleeve or "ACTIVE"), str(trade_id or ""), float(fee or 0))
        )

    out = {}
    for symbol, lots in grouped.items():
        quantity = math.fsum(lot[0] for lot in lots)
        # The old cache has one metadata slot per coin. Preserve the metadata
        # for a single lot exactly; multi-lot quantities and cost sum exactly,
        # while the most recently repaired/entered lot supplies legacy tags.
        latest = max(lots, key=lambda lot: (lot[4], lot[2], lot[7]))
        out[symbol] = PaperSymbolProjection(
            symbol=symbol,
            quantity=quantity,
            average_price=math.fsum(lot[0] * lot[1] for lot in lots) / quantity,
            entry_time=min(lot[2] for lot in lots),
            repair_add_count=sum(lot[3] for lot in lots),
            last_repair_add_ts=max(lot[4] for lot in lots),
            entry_strategy_id=latest[5],
            sleeve=latest[6],
            trade_ids=tuple(sorted(lot[7] for lot in lots if lot[7])),
            entry_fee=math.fsum(lot[8] for lot in lots),
        )
    return out
