"""Verified SCALP continuation is setup-specific and does not use another model's intercept."""

from __future__ import annotations

import json
import sqlite3
import time
from types import SimpleNamespace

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


def test_news_collector_stays_off_until_approved(monkeypatch) -> None:
    from backend.services.ai_active_sentiment_collector import news_activation_status, news_collector_approved

    monkeypatch.delenv("MYSTIC_NEWS_COLLECTOR", raising=False)
    assert news_collector_approved() is True
    assert news_activation_status()["news_activation"] == "approved"
    monkeypatch.setenv("MYSTIC_NEWS_COLLECTOR", "false")
    assert news_collector_approved() is False
    assert news_activation_status()["news_activation"] == "pending_approval"


def test_quotes_are_kept_apart_from_fills(tmp_path) -> None:
    from backend.services.decision_book_tape import executable_bid_between, record_paper_executable

    db = str(tmp_path / "market.db")
    conn = sqlite3.connect(db)
    conn.execute("CREATE TABLE keep (id INTEGER)")
    conn.commit()
    conn.close()
    ts = 1_700_000_100.0
    for offset, symbol in enumerate(("BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT")):
        assert record_paper_executable(
            db,
            symbol=symbol,
            ts=ts + offset,
            bid=100.0 + offset,
            ask=100.2 + offset,
            role="quote",
            bid_qty=3.0,
            ask_qty=4.0,
        )
        assert record_paper_executable(
            db,
            symbol=symbol,
            ts=ts + offset,
            bid=90.0 + offset,
            role="fill_sell",
            source="paper_executable_fill",
            opportunity="hist",
        )
    # The observed book is the liquidation quote. The older fill is a different price.
    assert executable_bid_between(db, "BTCUSDT", ts, ts + 1) == 100.0
    assert executable_bid_between(db, "XRPUSDT", ts + 3, ts + 4) == 103.0


def test_vectors_record_the_setup() -> None:
    lead = vc.vector({"net": 0.0, "mfe": 0.0, "mae": 0.0, "giveback": 0.0, "age_min": 1.0}, "BTCUSDT", "BTC_LEAD_LAG_SCALP")
    cap = vc.vector({"net": 0.0, "mfe": 0.0, "mae": 0.0, "giveback": 0.0, "age_min": 1.0}, "BTCUSDT", "CAPITULATION_FLUSH_REBOUND")
    assert list(lead) != list(cap)
    assert lead[vc.FEATURES.index("setup_BTC_LEAD_LAG_SCALP")] == 1.0
    assert cap[vc.FEATURES.index("setup_CAPITULATION_FLUSH_REBOUND")] == 1.0


def test_anonymous_historical_fill_is_not_executable_learning_evidence(tmp_path):
    from backend.services.decision_book_tape import executable_bid_between, record_paper_executable

    market = str(tmp_path / "market.db")
    with sqlite3.connect(market) as db:
        db.execute("CREATE TABLE sentinel (id INTEGER)")
    stamp = 1_800_000_000.0
    assert record_paper_executable(market, symbol="BTCUSDT", ts=stamp, bid=80.0, role="fill_sell", source="paper_executable_fill")
    assert executable_bid_between(market, "BTCUSDT", stamp, stamp + 10) is None
    assert record_paper_executable(market, symbol="BTCUSDT", ts=stamp + 1, bid=100.0, role="fill_SELL", opportunity="primary-lot", engine="SCALP_V2", source="paper_executable_fill")
    assert executable_bid_between(market, "BTCUSDT", stamp, stamp + 10) == 100.0


def test_corrected_model_refolds_without_overwriting_old_payload(tmp_path):
    from backend.services.adaptive_learning import current_economic_version
    from backend.services.decision_book_tape import record_paper_executable

    _book(tmp_path, setup="BTC_LEAD_LAG_SCALP", entry=1.0, mark=1.0, later=1.01)
    market = str(tmp_path / "mystic_trading.db")
    old_key = f"scalp_verified_continuation@{current_economic_version(vc.ENGINE)}"
    old_payload = '{"version":"SCALP_VERIFIED_CONTINUATION_V2"}'
    with sqlite3.connect(market) as db:
        db.execute("CREATE TABLE adaptive_linear_model (engine_id TEXT, model TEXT, payload TEXT, updated_at TEXT, PRIMARY KEY(engine_id, model))")
        db.execute("INSERT INTO adaptive_linear_model VALUES (?,?,?,?)", (vc.ENGINE, old_key, old_payload, "old"))
    opened = 1_700_000_040.0
    assert record_paper_executable(market, symbol="XRPUSDT", ts=opened + 150, bid=1.01, ask=1.011, role="quote")
    assert vc.fold(market, now=opened + 200) == 1
    assert vc.fold(market, now=opened + 200) == 0
    with sqlite3.connect(market) as db:
        assert db.execute("SELECT payload FROM adaptive_linear_model WHERE model=?", (old_key,)).fetchone()[0] == old_payload
    assert vc.load_model(market)["version"] == vc.VERSION
    assert vc._key() != old_key
    from backend.services.paper_position_management import continuation_terminal
    from backend.services.verified_paper_execution import _continuation_rank_adjustment

    terminal = continuation_terminal(
        market,
        engine_id=vc.ENGINE,
        symbol="XRPUSDT",
        setup="BTC_LEAD_LAG_SCALP",
        entry=1.0,
        mark=1.0,
        unrealized_net=-0.0004,
        mfe=0.0,
        mae=0.0,
        high_water=1.0,
        age_sec=30.0,
        now=opened + 200,
    )
    assert terminal is not None and terminal > -0.0004
    signal = SimpleNamespace(engine_id=vc.ENGINE, symbol="XRPUSDT", setup="BTC_LEAD_LAG_SCALP", close_price=1.0)
    assert _continuation_rank_adjustment(market, signal, opened + 200) is not None


def test_terminal_1800s_contract_horizon_folds_and_overrides_short_noise(tmp_path) -> None:
    """Regression: when > entered must not starve the 30-minute (1800s) contract horizon."""
    from backend.services.decision_book_tape import record_paper_executable

    _book(tmp_path, setup="BTC_LEAD_LAG_SCALP", entry=1.0, mark=1.0, later=0.998)
    market = str(tmp_path / "mystic_trading.db")
    opened = 1_700_000_040.0
    # Short 2m horizon dips (-20 bps), while full 30m contract catches up (+80 bps).
    assert record_paper_executable(market, symbol="XRPUSDT", ts=opened + 150.0, bid=0.998, ask=0.9985, role="quote")
    assert record_paper_executable(market, symbol="XRPUSDT", ts=opened + 1805.0, bid=1.008, ask=1.0085, role="quote")
    folded = vc.fold(market, now=opened + 1900.0)
    assert folded == 2
    payload = vc.load_model(market)
    assert payload is not None
    assert payload["horizons"]["1800"]["n"] == 1.0
    early_state = {"net": -0.0006, "mfe": 0.0, "mae": 0.0002, "giveback": 0.0, "age_min": 0.5}
    adv_early = vc.advantage(market, "XRPUSDT", "BTC_LEAD_LAG_SCALP", early_state)
    assert adv_early is not None and adv_early > 0.0
    # Past half the contract (age_min = 20 > 15), only sub-contract horizons remain.
    late_state = dict(early_state, age_min=20.0)
    adv_late = vc.advantage(market, "XRPUSDT", "BTC_LEAD_LAG_SCALP", late_state)
    assert adv_late is not None and adv_late < 0.0
