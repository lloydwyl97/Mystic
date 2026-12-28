#!/usr/bin/env python3
"""Chronological read-only replay of DAY multi-hour context and SCALP scans.

Uses only closed bars at each decision time. Does not place orders.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from backend.services.day_intraday_context import read_day_intraday_context
from backend.services.verified_alpha_signals import evaluate_scalp_scan


def _connect(path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def replay(market: Path, paper: Path, *, hours: int = 24) -> dict:
    end = datetime.now(timezone.utc).timestamp()
    start = end - hours * 3600
    scalp_scans = 0
    scalp_qualified = 0
    scalp_reasons: dict[str, int] = {}
    day_context_ok = 0
    day_established = 0
    # Sample every 15 minutes to keep the replay causal and bounded.
    t = int(start) // 900 * 900
    while t <= end - 60:
        as_of = float(t + 60)
        scan = evaluate_scalp_scan(str(market), now_ts=as_of)
        scalp_scans += 1
        reason = str(scan["evidence"].get("reason") or "")
        scalp_reasons[reason] = scalp_reasons.get(reason, 0) + 1
        if scan["signals"]:
            scalp_qualified += 1
        ctx = read_day_intraday_context(str(market), "BTCUSDT", as_of=as_of)
        if ctx.get("horizons", {}).get("24h") is not None:
            day_context_ok += 1
        if ctx.get("established_trend"):
            day_established += 1
        t += 900

    paper_stats = {}
    if paper.is_file():
        with _connect(paper) as db:
            for engine in ("DAY_V2", "SCALP_V2"):
                sells = db.execute(
                    "SELECT COUNT(*), COALESCE(SUM(pnl),0), COALESCE(SUM(pnl>0),0) FROM paper_trades WHERE engine_id=? AND side='SELL' AND filled>=?",
                    (engine, start),
                ).fetchone()
                paper_stats[engine] = {"sells": sells[0], "pnl": sells[1], "wins": sells[2]}
    return {
        "window_hours": hours,
        "day": {
            "samples_with_24h_context": day_context_ok,
            "established_trend_samples": day_established,
        },
        "scalp": {
            "scans": scalp_scans,
            "qualified_scans": scalp_qualified,
            "reasons": scalp_reasons,
        },
        "paper_last_window": paper_stats,
        "note": "Replay measures evaluation coverage and context availability. It is not a profitability claim.",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--market", default="/home/mystic/mystic/mystic_trading.db")
    parser.add_argument("--paper", default="/home/mystic/mystic/verified_paper_execution.db")
    parser.add_argument("--hours", type=int, default=24)
    args = parser.parse_args()
    print(json.dumps(replay(Path(args.market), Path(args.paper), hours=args.hours), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
