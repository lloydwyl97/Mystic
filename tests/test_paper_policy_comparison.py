import asyncio
import sqlite3
import time
from types import SimpleNamespace

import pytest

from backend.services import verified_paper_execution as paper
from backend.services.paper_policy_comparison import SharedMarketInputs, comparison_status
from backend.services.verified_alpha_signals import DAY_VERIFIED_LEAD_LAG_SETUP, SCALP_VERIFIED_LEAD_LAG_SETUP


@pytest.mark.asyncio
async def test_market_inputs_share_only_overlapping_requests():
    reads = 0
    ready = asyncio.Event()
    shared = SharedMarketInputs()

    async def venue(symbol, *, priority):
        nonlocal reads
        reads += 1
        await ready.wait()
        return symbol, priority, reads

    first = asyncio.create_task(shared.get(venue, "BTCUSDT", priority="entry"))
    second = asyncio.create_task(shared.get(venue, "BTCUSDT", priority="entry"))
    await asyncio.sleep(0)
    ready.set()
    assert await first == await second == ("BTCUSDT", "entry", 1)
    assert await shared.get(venue, "BTCUSDT", priority="entry") == ("BTCUSDT", "entry", 2)


@pytest.mark.asyncio
async def test_forward_comparison_preserves_state_and_only_resolves_quantity_matched_batches(tmp_path, monkeypatch):
    monkeypatch.setattr(paper, "enabled", lambda: True)
    monkeypatch.setattr(paper, "decision_engine_enabled", lambda: True)
    monkeypatch.setattr(paper, "VERIFIED_MAX_CONCURRENT_PER_ENGINE", 2)
    market = tmp_path / "market.db"
    market.touch()
    bar = int(time.time()) // 60 * 60 - 60
    runner = paper.VerifiedPaper(market, cash=960, latency={"BUY": 0.1, "SELL": 0.1}, compare=True)
    with paper._connect(runner.path) as db, db:
        db.execute("UPDATE paper_account SET started=?,last_bar=?,cash=910,high=970", (bar - 120, bar - 60))
        db.execute(
            "INSERT INTO paper_positions VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            (paper.DAY, "BTCUSDT", "PAPER_BTC_15M_IMPULSE", "carried", bar - 70, 0.5, 100, 0, 100, 100, 0, None),
        )
    filters = SimpleNamespace(step_size=0.1, min_qty=0.1, min_notional=1)
    cfg = SimpleNamespace(scalp_live_max_notional=0, daily_loss_limit_pct=0.02, max_consecutive_losses=3, breaker_recovery_sec=120, circuit_breaker_epoch="")

    async def get_filters(_):
        return filters

    async def ask(_):
        return 100.0, 0.01

    def signal(engine, symbol, at):
        setup = DAY_VERIFIED_LEAD_LAG_SETUP if engine == paper.DAY else SCALP_VERIFIED_LEAD_LAG_SETUP
        return SimpleNamespace(symbol=symbol, setup=setup, opportunity_id=f"{engine}-{symbol}-{at}", atr_15m=1, bar_close_ts=at + 60)

    async def inputs(at):
        # Both sleeves see identical inputs. DAY has one pre-existing position
        # and competes for its last slot. SCALP does not need to displace a lot.
        if at == bar:
            return False, {engine: [signal(engine, "ETHUSDT", at), signal(engine, "SOLUSDT", at)] for engine in (paper.DAY, paper.SCALP)}
        return False, {paper.DAY: [signal(paper.DAY, "XRPUSDT", at)]}

    async def fills(self, symbol, side, qty, _reference, _filters, **_kwargs):
        stamp = time.time()
        assert qty > 0
        if symbol == "XRPUSDT":
            return None, "NO_FRESH_ARRIVAL_BOOK"
        px = 100 if side == "BUY" else 102 if symbol == "SOLUSDT" else 99
        return (0.5 if side == "BUY" else qty, px, 0.01, stamp, stamp), ""

    monkeypatch.setattr(paper.VerifiedPaper, "_entry_inputs", lambda _self, at: inputs(at))
    monkeypatch.setattr(paper.VerifiedPaper, "_try_fill", fills)
    monkeypatch.setattr(paper, "_paper_priority", lambda _db, signals, _stamp: ("ADAPTIVE_PAPER_PRIORITY", list(reversed(signals)), {}))
    runner.filters.get_symbol_filters = get_filters
    await runner.entries(bar, ask, cfg)
    baseline = runner.comparison.baseline
    assert baseline.path != runner.path != market
    first = comparison_status(runner.path)
    assert first["paired_bars"] == 1
    assert first["execution_evidence_gaps"] == 0
    assert first["by_engine"][paper.DAY]["funding_changed"] == first["by_engine"][paper.DAY]["pending_close"] == 1
    assert first["by_engine"][paper.DAY]["closed_batch_net_delta_usd"] is None
    assert first["by_engine"][paper.SCALP]["same_funding"] == 1

    restart = paper.VerifiedPaper(market, cash=1, latency=runner.latency, compare=True)
    restart.filters.get_symbol_filters = get_filters
    await restart.entries(bar, ask, cfg)
    restored = await restart._comparison_runner()
    assert comparison_status(restart.path) == first
    for arm in (restart, restored.baseline):
        with paper._connect(arm.path) as db:
            p = next(p for p in arm._positions(db) if p["engine_id"] == paper.DAY and p["opportunity"] != "carried")
        # Leave the inherited BTC alone. Both changed lots reach their real
        # exit evaluator with the same horizon and then reconcile in full.
        await arm._exit(p, 100, 100, p["opened"] + 3601)
    await restart.entries(bar + 60, ask, cfg)
    report = comparison_status(restart.path)
    assert report["paired_bars"] == 2
    assert report["execution_evidence_gaps"] == 2
    assert report["by_engine"][paper.DAY]["closed_changed_batches"] == 1
    assert report["by_engine"][paper.DAY]["closed_batch_net_delta_usd"] == pytest.approx(1.50)
    assert report["marked_net_delta_usd"] == pytest.approx(1.50)
    assert report["structural"]["engines"][paper.DAY]["max_drawdown_usd"] > 0
    with sqlite3.connect(market) as db:
        learned = db.execute("SELECT COUNT(*) FROM trade_learning_outcomes").fetchone()[0]
        legacy_tables = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    assert learned >= 1
    assert "paper_trades" not in legacy_tables


def test_resolved_net_reconciles_completed_sub_step_dust_lot_and_blocks_active_partial(tmp_path):
    from backend.services.paper_policy_comparison import _resolved_net

    db_path = tmp_path / "arm.db"
    with paper._connect(db_path) as db, db:
        db.executescript(paper.SCHEMA)
        # 114.2 XRP bought at $2.00 + $0.04 fee; 114.1 XRP sold at $2.10 - $0.04 fee, 0.1 XRP unmarketable dust=1
        buy_fee = 0.04568
        sell_fee = 0.047922
        entry_fee_pro_rata = buy_fee * (114.1 / 114.2)
        pnl = 114.1 * (2.10 - 2.00) - sell_fee - entry_fee_pro_rata
        db.execute(
            "INSERT INTO paper_trades(engine_id,symbol,setup,side,quantity,price,fee,opportunity,pnl) VALUES ('SCALP_V2','XRPUSDT','BTC_LEAD_LAG_SCALP','BUY',114.2,2.0,?,'xrp-dust',NULL)",
            (buy_fee,),
        )
        db.execute(
            "INSERT INTO paper_trades(engine_id,symbol,setup,side,quantity,price,fee,opportunity,pnl) VALUES ('SCALP_V2','XRPUSDT','BTC_LEAD_LAG_SCALP','SELL',114.1,2.1,?,'xrp-dust',?)",
            (sell_fee, pnl),
        )
        db.execute(
            "INSERT INTO paper_positions VALUES ('SCALP_V2','XRPUSDT','BTC_LEAD_LAG_SCALP','xrp-dust',1.0,0.1,2.0,?,2.1,2.0,1,'VERIFIED_MAX_HOLD_30M')",
            (buy_fee - entry_fee_pro_rata,),
        )
        assert _resolved_net(db, {"xrp-dust": 114.2}) == pytest.approx(pnl, abs=1e-7)
        # Active partial (dust=0) must remain unresolved (None)
        db.execute("UPDATE paper_positions SET dust=0 WHERE opportunity='xrp-dust'")
        assert _resolved_net(db, {"xrp-dust": 114.2}) is None


@pytest.mark.asyncio
async def test_15m_bucket_repeat_signals_never_multicount_episodes_or_gaps(tmp_path, monkeypatch):
    monkeypatch.setattr(paper, "enabled", lambda: True)
    monkeypatch.setattr(paper, "decision_engine_enabled", lambda: True)
    monkeypatch.setattr(paper, "VERIFIED_MAX_CONCURRENT_PER_ENGINE", 2)
    market = tmp_path / "market.db"
    market.touch()
    bar = 1796559000
    runner = paper.VerifiedPaper(market, cash=960, latency={"BUY": 0.0, "SELL": 0.0}, compare=True)
    with paper._connect(runner.path) as db, db:
        db.execute("UPDATE paper_account SET started=?,last_bar=?,cash=910,high=970", (bar - 120, bar - 60))
        db.execute(
            "INSERT INTO paper_positions VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            (paper.DAY, "BTCUSDT", "PAPER_BTC_15M_IMPULSE", "carried", bar - 70, 0.5, 100, 0, 100, 100, 0, None),
        )
    filters = SimpleNamespace(step_size=0.1, min_qty=0.1, min_notional=1)
    cfg = SimpleNamespace(scalp_live_max_notional=0, daily_loss_limit_pct=0.02, max_consecutive_losses=3, breaker_recovery_sec=120, circuit_breaker_epoch="")

    async def get_filters(_):
        return filters

    async def ask(_):
        return 100.0, 0.01

    # Same 15m bucket opportunity IDs emitted on bar, bar+60, and bar+120
    def same_bucket_signals(at):
        return [
            SimpleNamespace(symbol="ETHUSDT", setup=DAY_VERIFIED_LEAD_LAG_SETUP, opportunity_id="DAY-BUCKET-ETH", atr_15m=1, bar_close_ts=at + 60, score=0.02),
            SimpleNamespace(symbol="SOLUSDT", setup=DAY_VERIFIED_LEAD_LAG_SETUP, opportunity_id="DAY-BUCKET-SOL", atr_15m=1, bar_close_ts=at + 60, score=0.01),
        ]

    async def inputs(at):
        return False, {paper.DAY: same_bucket_signals(at)}

    async def fills(_self, symbol, side, qty, _reference, _filters, **_kwargs):
        stamp = time.time()
        px = 100 if side == "BUY" else 102 if symbol == "SOLUSDT" else 99
        return (0.5 if side == "BUY" else qty, px, 0.01, stamp, stamp), ""

    monkeypatch.setattr(paper.VerifiedPaper, "_entry_inputs", lambda _self, at: inputs(at))
    monkeypatch.setattr(paper.VerifiedPaper, "_try_fill", fills)
    monkeypatch.setattr(paper, "_paper_priority", lambda _db, signals, _stamp: ("ADAPTIVE_PAPER_PRIORITY", list(reversed(signals)), {}))
    runner.filters.get_symbol_filters = get_filters

    await runner.entries(bar, ask, cfg)
    await runner.entries(bar + 60, ask, cfg)
    await runner.entries(bar + 120, ask, cfg)

    restored = await runner._comparison_runner()
    for arm in (runner, restored.baseline):
        with paper._connect(arm.path) as db:
            p = next(p for p in arm._positions(db) if p["engine_id"] == paper.DAY and p["opportunity"] != "carried")
        await arm._exit(p, 100, 100, p["opened"] + 3601)
    await runner.entries(bar + 180, ask, cfg)

    # Inject a legacy phantom episode row and verify startup reconciliation deletes it cleanly
    with paper._connect(restored.baseline.path) as sdb, sdb:
        sdb.execute(
            "INSERT INTO policy_episodes VALUES (?,?,?,?,?)",
            (paper.DAY, bar + 120, '["DAY-BUCKET-ETH","DAY-BUCKET-SOL"]', "closed_changed_batches", 1.50),
        )
    reopened = paper.VerifiedPaper(market, cash=1, latency=runner.latency, compare=True)
    await reopened._comparison_runner()

    report = comparison_status(runner.path)
    assert report["paired_bars"] == 4
    assert report["execution_evidence_gaps"] == 0
    assert report["by_engine"][paper.DAY]["reordered_batches"] == 1
    assert report["by_engine"][paper.DAY]["closed_changed_batches"] == 1
    assert report["by_engine"][paper.DAY]["closed_batch_net_delta_usd"] == pytest.approx(1.50)
    assert paper.status(market)["engines"][paper.DAY]["adaptive_reorders"] == 1


def test_partial_episode_scores_the_candidates_both_arms_recorded(tmp_path):
    import json
    import sqlite3

    from backend.services.paper_policy_comparison import _evaluate_episode_row

    adaptive = sqlite3.connect(tmp_path / "adaptive.db")
    structural = sqlite3.connect(tmp_path / "structural.db")
    for db in (adaptive, structural):
        db.execute("CREATE TABLE paper_decisions (opportunity TEXT, result TEXT, decision_at REAL)")
        db.execute("CREATE TABLE paper_trades (opportunity TEXT, side TEXT, quantity REAL)")
    adaptive.execute("INSERT INTO paper_decisions VALUES ('kept','PAPER_VERIFIED_COOLDOWN',100)")
    structural.execute("INSERT INTO paper_decisions VALUES ('kept','PAPER_VERIFIED_COOLDOWN',100)")
    structural.execute("INSERT INTO paper_decisions VALUES ('absent','PAPER_ACCOUNT_BREAKER',100)")
    structural.execute("CREATE TABLE policy_episodes (engine_id TEXT, decision_at INTEGER, candidates_json TEXT, disposition TEXT, net_delta REAL, PRIMARY KEY(engine_id, decision_at))")
    _evaluate_episode_row(adaptive, structural, "DAY_V2", 100, json.dumps(["kept", "absent"]))
    disposition, delta = structural.execute("SELECT disposition, net_delta FROM policy_episodes").fetchone()
    assert disposition == "intersection_same_funding"
    assert delta is None
    adaptive.close()
    structural.close()


@pytest.mark.asyncio
async def test_production_comparison_does_not_hold_the_primary_bar(tmp_path, monkeypatch):
    monkeypatch.setattr(paper, "enabled", lambda: True)
    monkeypatch.setattr(paper, "decision_engine_enabled", lambda: True)
    market = tmp_path / "market.db"
    market.touch()
    bar = int(time.time()) // 60 * 60 - 60
    runner = paper.VerifiedPaper(market, cash=960, latency={"BUY": 0.0, "SELL": 0.0}, compare=True)
    runner.background_quote_capture = True
    with paper._connect(runner.path) as db, db:
        db.execute("UPDATE paper_account SET started=?,last_bar=?", (bar - 120, bar - 60))
    started = asyncio.Event()
    release = asyncio.Event()

    async def slow_baseline(self, *_args, **_kwargs):
        started.set()
        await release.wait()

    monkeypatch.setattr(paper.VerifiedPaper, "_entry_inputs", lambda _self, _at: asyncio.sleep(0, result=(False, {paper.DAY: [], paper.SCALP: []})))
    await runner._comparison_runner()
    runner.comparison.baseline.background_quote_capture = True
    monkeypatch.setattr(paper.VerifiedPaper, "_entries", slow_baseline)
    primary_done = asyncio.Event()

    async def fast_primary(self, *args, **kwargs):
        if self is runner:
            primary_done.set()
            return
        await slow_baseline(self, *args, **kwargs)

    monkeypatch.setattr(paper.VerifiedPaper, "_entries", fast_primary)
    await runner.entries(bar, None, None)
    assert primary_done.is_set()
    await asyncio.wait_for(started.wait(), timeout=1)
    release.set()
    if runner.comparison._baseline_entry_tasks:
        await asyncio.gather(*runner.comparison._baseline_entry_tasks)
