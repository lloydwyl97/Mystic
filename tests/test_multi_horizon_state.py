"""Causality of the multi-horizon research candidate."""

import sqlite3

from backend.services.autonomous_research.multi_horizon_state import momentum_forecast, persistence_forecast
from backend.services.verified_alpha_signals import next_verified_bar


def test_momentum_ignores_closes_after_the_decision() -> None:
    closes = [(float(i * 60), 100.0 + i) for i in range(10)]
    as_of = 9 * 60
    before = momentum_forecast(closes, as_of, 1800)
    after = momentum_forecast([*closes, (10 * 60, 1000.0)], as_of, 1800)
    assert before is not None
    assert before == after
    assert persistence_forecast([*closes, (10 * 60, 1.0)], as_of, 300) == persistence_forecast(closes, as_of, 300)


def test_skipped_minutes_are_caught_up_without_replaying_an_outage() -> None:
    assert next_verified_bar(0, 1_000) == 1_000
    assert next_verified_bar(1_000, 1_000) == 1_000
    assert next_verified_bar(1_000, 1_180) == 1_060
    assert next_verified_bar(1_000, 5_000) == 5_000 - 180


def test_missing_symbol_does_not_count_as_a_ready_bar(tmp_path) -> None:
    from backend.services.verified_alpha_signals import synchronized_bar_ready

    empty = tmp_path / "empty.db"
    sqlite3.connect(empty).close()
    assert synchronized_bar_ready(str(empty), 1_000) is None
    partial = tmp_path / "partial.db"
    conn = sqlite3.connect(partial)
    conn.execute("CREATE TABLE feature_ohlcv (symbol TEXT, interval TEXT, ts TEXT, open REAL, high REAL, low REAL, close REAL, volume REAL)")
    for sym in ("BTC-USDT", "ETH-USDT", "SOL-USDT"):
        conn.execute(
            "INSERT INTO feature_ohlcv VALUES (?,?,?,?,?,?,?,?)",
            (sym, "1m", "1970-01-01 00:16:40", 1, 1, 1, 1, 1),
        )
    conn.commit()
    conn.close()
    assert synchronized_bar_ready(str(partial), 1_000) is False


def test_ready_bar_is_found_after_newer_minutes_have_printed(tmp_path) -> None:
    from datetime import datetime, timezone

    from backend.services.verified_alpha_signals import synchronized_bar_ready

    db = tmp_path / "catchup.db"
    conn = sqlite3.connect(db)
    conn.execute("CREATE TABLE feature_ohlcv (symbol TEXT, interval TEXT, ts TEXT, open REAL, high REAL, low REAL, close REAL, volume REAL)")
    start = 1_798_646_040
    for offset in range(8):
        ts = datetime.fromtimestamp(start + offset * 60, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
        for sym in ("BTC-USDT", "ETH-USDT", "SOL-USDT", "XRP-USDT"):
            conn.execute(
                "INSERT INTO feature_ohlcv VALUES (?,?,?,?,?,?,?,?)",
                (sym, "1m", ts, 1, 1, 1, 1, 1),
            )
    conn.commit()
    conn.close()
    # Catch-up asks whether a bar three minutes behind the live edge is ready.
    assert synchronized_bar_ready(str(db), start + 4 * 60) is True
