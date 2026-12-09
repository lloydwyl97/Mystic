"""Verified SCALP continuation is setup-specific and does not use another model's intercept."""

from __future__ import annotations

import json
import sqlite3
import time

from backend.services.scalp_v2 import verified_continuation as vc


def _book(root, *, setup: str, entry: float, mark: float, later: float) -> None:
    paper = root / "verified_paper_execution.db"
    market = root / "mystic_trading.db"
    opened = 1_700_000_040.0
    conn = sqlite3.connect(paper)
    conn.executescript(
        """
        CREATE TABLE paper_trades (opportunity TEXT, side TEXT, price REAL, filled REAL);
        CREATE TABLE paper_position_state (opportunity TEXT, engine_id TEXT, symbol TEXT, setup TEXT, lifecycle TEXT);
        CREATE TABLE paper_position_decisions (opportunity TEXT, evaluated_at REAL, features_json TEXT);
        """
    )
    conn.execute("INSERT INTO paper_trades VALUES (?,?,?,?)", ("OPP", "BUY", entry, opened))
    conn.execute("INSERT INTO paper_position_state VALUES (?,?,?,?,?)", ("OPP", "SCALP_V2", "XRPUSDT", setup, "scalp_managed_v1"))
    conn.execute(
        "INSERT INTO paper_position_decisions VALUES (?,?,?)",
        ("OPP", opened + 30.0, json.dumps({"mark": mark, "mfe": 0.0, "mae": 0.0})),
    )
    conn.commit()
    conn.close()
    conn = sqlite3.connect(market)
    conn.execute("CREATE TABLE feature_ohlcv (ts TEXT, symbol TEXT, interval TEXT, open REAL, high REAL, low REAL, close REAL, volume REAL)")
    for offset, price in ((0.0, mark), (120.0, later)):
        stamp = time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime(opened + offset))
        conn.execute("INSERT INTO feature_ohlcv VALUES (?,?,?,?,?,?,?,?)", (stamp, "XRP-USDT", "1m", price, price, price, price, 1.0))
    conn.commit()
    conn.close()


def test_lead_lag_and_capitulation_learn_separately(tmp_path) -> None:
    _book(tmp_path, setup="BTC_LEAD_LAG_SCALP", entry=1.0, mark=1.0, later=1.01)
    market = str(tmp_path / "mystic_trading.db")
    moment = 1_700_000_040.0 + 200.0
    state = {"net": -0.00066, "mfe": 0.0, "mae": 0.0, "giveback": 0.0, "age_min": 0.5}
    assert vc.advantage(market, "XRPUSDT", "BTC_LEAD_LAG_SCALP", state) is None
    paper = tmp_path / "verified_paper_execution.db"
    conn = sqlite3.connect(paper)
    conn.execute(
        "INSERT INTO paper_position_decisions VALUES (?,?,?)",
        ("OPP", 1_700_000_040.0 + 40.0, json.dumps({"mark": 1.02, "mfe": 0.02, "mae": 0.0})),
    )
    conn.commit()
    conn.close()
    # A later candle close is not an executable bid, so it does not train the model.
    assert vc.fold(market, now=moment) == 0
    assert vc.advantage(market, "XRPUSDT", "BTC_LEAD_LAG_SCALP", state) is None
    from backend.services.decision_book_tape import record_paper_executable

    assert record_paper_executable(market, symbol="XRPUSDT", ts=1_700_000_040.0 + 150.0, bid=1.01, role="mark", opportunity="OPP")
    assert vc.fold(market, now=moment) == 1
    lead = vc.advantage(market, "XRPUSDT", "BTC_LEAD_LAG_SCALP", state)
    other = vc.advantage(market, "XRPUSDT", "CAPITULATION_FLUSH_REBOUND", state)
    aged = dict(state)
    aged["age_min"] = 29.0
    assert lead is not None and lead > 0
    assert other is None
    assert vc.advantage(market, "XRPUSDT", "BTC_LEAD_LAG_SCALP", aged) is None


def test_vectors_record_the_setup() -> None:
    lead = vc.vector({"net": 0.0, "mfe": 0.0, "mae": 0.0, "giveback": 0.0, "age_min": 1.0}, "BTCUSDT", "BTC_LEAD_LAG_SCALP")
    cap = vc.vector({"net": 0.0, "mfe": 0.0, "mae": 0.0, "giveback": 0.0, "age_min": 1.0}, "BTCUSDT", "CAPITULATION_FLUSH_REBOUND")
    assert list(lead) != list(cap)
    assert lead[vc.FEATURES.index("setup_BTC_LEAD_LAG_SCALP")] == 1.0
    assert cap[vc.FEATURES.index("setup_CAPITULATION_FLUSH_REBOUND")] == 1.0
