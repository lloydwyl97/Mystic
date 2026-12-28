"""Read-only views of the active paper ledger. All trading days use UTC."""

from datetime import datetime, timezone

from backend.config.trading_economics import taker_fee_for
from backend.services import verified_paper_execution as _paper
from backend.services.verified_paper_execution import _connect, ledger_path


def completed_scan(db):
    # last_bar stores the minute open, decisions use the minute close.
    row = db.execute("SELECT last_bar FROM paper_account WHERE id=1").fetchone()
    return float(row[0]) + 60 if row and row[0] else None


def day_scoreboard(market_path, now=None):
    if not _paper.enabled():
        return None
    path = ledger_path(market_path)
    if not path.is_file():
        return {"status": "UNAVAILABLE", "source": "verified_paper"}
    now = now or datetime.now(timezone.utc)
    start = now.replace(hour=0, minute=0, second=0, microsecond=0).timestamp()
    end = start + 86400
    with _connect(path, read_only=True) as db:
        db.execute("BEGIN")
        return day_summary(db, start, end)


def day_summary(db, start, end):
    """Recognize cash P&L on fill and classify winners on final close only."""
    totals = db.execute(
        """
        SELECT SUM(side='BUY'), SUM(side='SELL' AND COALESCE(counts_toward_realized,1)=1),
               SUM(CASE WHEN side='SELL' AND COALESCE(counts_toward_realized,1)=1 THEN pnl ELSE 0 END),
               SUM(fee)
        FROM paper_trades WHERE engine_id='DAY_V2' AND COALESCE(is_synthetic,0)=0
        AND filled>=? AND filled<?
    """,
        (start, end),
    ).fetchone()
    closed = db.execute(
        """
        SELECT SUM(t.pnl) FROM paper_trades t
        WHERE t.engine_id='DAY_V2' AND t.side='SELL'
          AND COALESCE(t.counts_toward_realized,1)=1 AND COALESCE(t.is_synthetic,0)=0
          AND NOT EXISTS (SELECT 1 FROM paper_positions p WHERE p.opportunity=t.opportunity
                          AND p.quantity>0 AND COALESCE(p.dust,0)=0)
        GROUP BY t.opportunity HAVING MAX(t.filled)>=? AND MAX(t.filled)<?
    """,
        (start, end),
    ).fetchall()
    positions = db.execute("""
        SELECT symbol,quantity,mark,entry_price,remaining_entry_fee
        FROM paper_positions WHERE engine_id='DAY_V2'
    """).fetchall()
    unrealized = sum(qty * (mark * (1 - taker_fee_for(sym)) - price) - (fee or 0) for sym, qty, mark, price, fee in positions)
    realized = float(totals[2] or 0)
    wins = sum(row[0] > 0 for row in closed)
    losses = sum(row[0] < 0 for row in closed)
    return {
        "source": "verified_paper",
        "engine_id": "DAY_V2",
        "timezone": "UTC",
        "date": datetime.fromtimestamp(start, timezone.utc).date().isoformat(),
        "status": "RECORDED" if closed else "NO_DATA",
        "trades": len(closed),
        "closed_ai_trades_today": len(closed),
        "open_buys_today": totals[0] or 0,
        "sell_fills": totals[1] or 0,
        "wins": wins,
        "losses": losses,
        "breakeven": len(closed) - wins - losses,
        "win_rate": wins / len(closed) if closed else None,
        "realized_pnl": realized,
        "ai_realized_pnl_today": realized,
        "unrealized_pnl": unrealized,
        "total_pnl": realized + unrealized,
        "fees_paid": float(totals[3] or 0),
    }
