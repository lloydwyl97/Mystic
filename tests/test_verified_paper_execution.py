import sqlite3
import time
from contextlib import closing
from types import SimpleNamespace

import pytest

from backend.services import verified_paper_execution as paper
from backend.services.verified_alpha_signals import DAY_VERIFIED_SETUPS, SCALP_VERIFIED_LEAD_LAG_SETUP, is_symbol_on_verified_cooldown


@pytest.fixture
def paper_mode(monkeypatch):
    for key in ("LIVE_EXECUTION", "LIVE_TRADES_ALLOWED", "FULL_LIVE_CONFIRMED", "SCALP_LIVE", "SCALP_LIVE_ARMED"):
        monkeypatch.setenv(key, "false")
    for key in ("MYSTIC_TRADING_MODE", "TRADING_MODE", "EXECUTION_MODE"):
        monkeypatch.setenv(key, "paper")
    monkeypatch.setenv("MYSTIC_VERIFIED_PAPER_ENABLED", "true")
    monkeypatch.setenv("MYSTIC_VERIFIED_ALPHA_ONLY", "true")


def test_paper_only_interlock(paper_mode, monkeypatch):
    assert paper.enabled()
    monkeypatch.setenv("LIVE_TRADES_ALLOWED", "true")
    assert not paper.enabled()
    monkeypatch.setenv("LIVE_TRADES_ALLOWED", "false")
    monkeypatch.setenv("MYSTIC_TRADING_MODE", "live")
    assert not paper.enabled()


def test_depth_consumption_and_price_limit(monkeypatch):
    monkeypatch.setattr(paper, "PROTECTED_LIMIT_ALLOW_PARTIAL", True)
    filters = SimpleNamespace(step_size=0.1, min_qty=0.1, min_notional=1)
    assert paper._depth_fill([[10, 1], [10.1, 1], [10.2, 20]], 3, 10.1, filters, {10: 0.5}, buy=True) == (
        1.5,
        pytest.approx((5 + 10.1) / 1.5),
        [(10, 0.5), (10.1, 1)],
    )
    assert paper._depth_fill([[9.8, 10]], 1, 10, filters, {}, buy=False) is None


@pytest.mark.asyncio
async def test_forward_dual_engine_fills_exit_restart_and_no_live_writes(tmp_path, paper_mode, monkeypatch):
    market = tmp_path / "market.db"
    with closing(sqlite3.connect(market)) as live, live:
        live.execute("CREATE TABLE live_sentinel(v TEXT)")
        live.execute("INSERT INTO live_sentinel VALUES ('unchanged')")
    original = market.read_bytes()
    runner = paper.VerifiedPaper(market, cash=960, latency={"BUY": 0.1, "SELL": 0.1})
    filters = SimpleNamespace(step_size=0.1, min_qty=0.1, min_notional=10)
    cfg = SimpleNamespace(scalp_live_max_notional=0, daily_loss_limit_pct=0.02, max_consecutive_losses=3, breaker_recovery_sec=120, circuit_breaker_epoch="")

    async def get_filters(_):
        return filters

    async def ask(_):
        return 50.0, 0.01

    async def try_fill(symbol, side, qty, reference, filters, **kwargs):
        assert qty > 0
        now = time.time()
        return ((1.2, 50.0, 0.012, now, now) if side == "BUY" else (0.8, 49.0, 0.00784, now, now)), ""

    runner.filters.get_symbol_filters = get_filters
    monkeypatch.setattr(paper, "disk_blocks_new_entries", lambda _: (False, ""))
    monkeypatch.setattr(runner, "_try_fill", try_fill)
    year = time.time()
    for engine, setup in ((paper.DAY, next(iter(DAY_VERIFIED_SETUPS))), (paper.SCALP, SCALP_VERIFIED_LEAD_LAG_SETUP)):
        sig = SimpleNamespace(symbol="ETHUSDT", setup=setup, opportunity_id=engine, atr_15m=1, bar_close_ts=year)
        await runner._candidate(engine, sig, ask, cfg, False)
        await runner._candidate(engine, sig, ask, cfg, False)
        assert is_symbol_on_verified_cooldown(str(runner.path), engine, sig.symbol, mode="paper")
    snapshot = paper.status(market)
    assert len(snapshot["positions"]) == 2
    assert snapshot["cash"] == pytest.approx(960 - 120.024)
    assert snapshot["engines"][paper.DAY]["buys"] == snapshot["engines"][paper.SCALP]["buys"] == 1
    runner2 = paper.VerifiedPaper(market, cash=1, latency={"BUY": 0.1, "SELL": 0.1})
    runner2.filters.get_symbol_filters = get_filters
    monkeypatch.setattr(runner2, "_try_fill", try_fill)
    for pos in snapshot["positions"]:
        await runner2._exit(pos, 49, 49, year + 4000)
    result = paper.status(market)
    assert result["principal"] == 960
    assert len(result["positions"]) == 2
    assert sum(p["quantity"] for p in result["positions"]) == pytest.approx(0.8)
    assert result["engines"][paper.DAY]["realized"] == pytest.approx(-0.81584)
    assert result["engines"][paper.SCALP]["realized"] == pytest.approx(-0.81584)
    assert market.read_bytes() == original


def test_financial_freeze_is_mode_scoped_but_manual_pause_is_not(tmp_path, monkeypatch):
    raw = {
        "requested_kill_mode": "PAUSE_BUYS",
        "requested_kill_reason": "CIRCUIT_BREAKER:DAILY_LOSS_FREEZE",
        "trading_paused_persisted": True,
        "pause_reason": "circuit_breaker_active",
    }
    monkeypatch.setattr(paper, "read_persisted_entry_control", lambda _: raw)
    assert not paper._operator_blocks(tmp_path / "market.db")
    raw["requested_kill_mode"] = "PAUSE_ALL_ENTRIES"
    assert paper._operator_blocks(tmp_path / "market.db")
    raw["requested_kill_mode"] = "PAUSE_BUYS"
    raw["requested_kill_reason"] = "operator"
    assert paper._operator_blocks(tmp_path / "market.db")
    raw["read_failed"] = True
    raw["requested_kill_mode"] = "RESUME"
    assert paper._operator_blocks(tmp_path / "market.db")


@pytest.mark.asyncio
async def test_protected_ioc_uses_arrival_book_and_does_not_reuse_depth(tmp_path, paper_mode, monkeypatch):
    runner = paper.VerifiedPaper(tmp_path / "market.db", cash=100, latency={"BUY": 0.0})
    filters = SimpleNamespace(step_size=0.1, min_qty=0.1, min_notional=1)

    async def preflight(**kwargs):
        assert kwargs["live_capable"] and not kwargs["mandatory_exit"]
        return SimpleNamespace(passed=True, book_age_sec=0.01, protected_limit_price=10.05, executable_qty=2)

    async def arrival(symbol, *, priority):
        assert symbol == "ETHUSDT" and priority == "entry"
        return SimpleNamespace(last_update_id=2, asks=[[10.02, 1], [10.1, 10]], bids=[[10, 4]])

    monkeypatch.setattr(paper, "PROTECTED_LIMIT_ALLOW_PARTIAL", True)
    monkeypatch.setattr(paper, "run_protected_preflight", preflight)
    monkeypatch.setattr(paper, "_fetch_order_book", arrival)
    monkeypatch.setattr(paper, "assess_book_freshness", lambda *_: {"freshness_result": paper.FRESHNESS_FRESH})
    fill, why = await runner._try_fill("ETHUSDT", "BUY", 2, 10, filters, budget=20)
    assert not why
    assert fill[:3] == (1, 10.02, 10.02 * paper.TAKER_FEE)
    assert await runner._try_fill("ETHUSDT", "BUY", 2, 10, filters, budget=20) == (None, "PAPER_IOC_UNFILLED")


@pytest.mark.asyncio
async def test_live_bar_dispatch_and_restart_do_not_replay(tmp_path, paper_mode, monkeypatch):
    from backend.services.day_v2 import config

    monkeypatch.setattr(config, "DAY_V2_ENABLED", True)
    market = tmp_path / "market.db"
    with closing(sqlite3.connect(market)):
        pass
    runner = paper.VerifiedPaper(market, cash=100)
    bar = int(time.time())
    signals = {
        paper.DAY: [SimpleNamespace(bar_open_ts=bar - 60), SimpleNamespace(bar_open_ts=bar)],
        paper.SCALP: [SimpleNamespace(bar_open_ts=bar)],
    }
    monkeypatch.setattr(paper, "evaluate_day_verified_signals", lambda _: signals[paper.DAY])
    monkeypatch.setattr(paper, "evaluate_scalp_verified_signals", lambda _: signals[paper.SCALP])
    monkeypatch.setattr(paper, "_operator_blocks", lambda _: False)
    seen = []

    async def candidate(engine, signal, *_):
        seen.append((engine, signal.bar_open_ts))

    monkeypatch.setattr(paper.VerifiedPaper, "_candidate", lambda _self, *args: candidate(*args))
    await runner.entries(bar - 120, None, None)
    await runner.entries(bar, None, None)
    await paper.VerifiedPaper(runner.market, cash=200, latency={}).entries(bar, None, None)
    assert seen == [(paper.DAY, bar), (paper.SCALP, bar)]
    assert paper.status(runner.market)["last_bar"] == bar
