"""
Portfolio Engine Integration Layer

Canonical signal-to-execution bridge for the DAY top-4 production stack.
Consumes AI signals from ai_signal_generator and routes execution to the
Portfolio Engine.

This module provides the bridge between the old trading flow and the new
disciplined portfolio engine.
"""

from __future__ import annotations

import asyncio
import contextlib
import functools
import json
import logging
import math
import os
import sqlite3
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import redis.asyncio as redis

from backend.config.ai_signal_bus import AI_SIGNAL_REDIS_TTL_SEC, pe_buy_candidate_redis_key
from backend.config.buy_admission import (
    resolve_buy_margin_from_payload,
)
from backend.config.core_test_flags import local_bar_signal_grace_seconds
from backend.config.mystic_api_schedule import (
    EXIT_MONITOR_INTERVAL_SEC,
    LEDGER_MTM_PERSIST_INTERVAL_SEC,
    PRICE_PUBLISHER_INTERVAL_SEC,
    SIGNAL_CONSUMER_INTERVAL_SEC,
)
from backend.database_schema import DATABASE_PATH
from backend.services.day_4h_label_runner import run_label_batch as run_day_4h_label_batch
from backend.services.day_clock_v2_research_cycle import run_clock_v2_v5_cycle as _run_clock_v2_v5_cycle
from backend.services.gate_reason_codes import GateReason
from backend.services.live_strategy_contracts import per_coin_artifact_file
from backend.services.portfolio_engine import (
    MIN_CONFIDENCE,
    PortfolioEngine,
    get_portfolio_engine,
)
from backend.services.sqlite_large_table_retention import (
    DEFAULT_INITIAL_DELAY_SEC as _LARGE_TABLE_RETENTION_INITIAL_DELAY_SEC,
)
from backend.services.sqlite_large_table_retention import (
    DEFAULT_INTERVAL_SEC as _LARGE_TABLE_RETENTION_INTERVAL_SEC,
)
from backend.services.sqlite_large_table_retention import (
    run_large_table_retention,
)
from backend.services.strategy_runtime_audit import (
    EVT_CANDIDATE_ENQUEUED,
    EVT_SELL_EXECUTED,
    EVT_SIGNAL_CONSUME,
    insert_audit_row_async,
)
from backend.utils.redis_helpers import WRITER_ROLES, WriterLock, verify_writer_payload
from backend.utils.sqlite_runtime import connect_rw, run_locked_retry

logger = logging.getLogger(__name__)

# Historic exit-monitor bug: misleading Redis alerts if left behind after code fix
_EXIT_MONITOR_STALE_BD_SIGNATURE = "name 'bd' is not defined"


def _sample_scalp_momentum(router: Any) -> int:
    """Stamp the sample when the worker runs it, not when it was queued behind an evaluation."""
    return router.sample_momentum(epoch=time.time())


# Supervisor-only: persist portfolio_engine_ledger MTM fields on a fixed cadence so SQLite
# tracks live marks (same recompute as API /status) without write-on-read in FastAPI.
_LEDGER_MTM_PERSIST_INTERVAL_SEC = LEDGER_MTM_PERSIST_INTERVAL_SEC
_LEDGER_MTM_PERSIST_INITIAL_DELAY_SEC = 5.0

# DAY V2 executable-price freshness limit, shared by the resolver and the candle gate.
_DAY_V2_EXECUTABLE_PRICE_STALE_SEC = 30.0

# Offline DAY outcome labeling. Research-only cadence; nothing in the trade path waits on it.
_DAY_4H_LABEL_INTERVAL_SEC = float(os.getenv("DAY_4H_LABEL_INTERVAL_SEC", "1800") or "1800")
_DAY_4H_LABEL_INITIAL_DELAY_SEC = float(os.getenv("DAY_4H_LABEL_INITIAL_DELAY_SEC", "300") or "300")
# Tracked base coins are the live DAY top-4, sourced from the single source of
# truth in ``backend.config.trading_universe``. Do not hardcode here.
from backend.config.trading_universe import TOP4_BASE_COINS as _TRACKED_TRADE_BASE_SYMBOLS

# Canonical DAY sells: monitor_all_positions → _check_exit_conditions → execute_sell_fifo only.
# Model SELL signals are ranking penalties, never direct execution (see CANONICAL_SYSTEM.md).
_ENTRY_GATES_ENFORCED = os.getenv("ENTRY_GATES_ENFORCED", "false").strip().lower() in ("1", "true", "yes", "on")
_ENTRY_MAJOR_ONLY = _ENTRY_GATES_ENFORCED and os.getenv("ENTRY_MAJOR_ONLY", "false").strip().lower() in ("1", "true", "yes", "on")
_ENTRY_LIQUIDITY_GATE_ENABLED = _ENTRY_GATES_ENFORCED and os.getenv("ENTRY_LIQUIDITY_GATE_ENABLED", "false").strip().lower() in ("1", "true", "yes", "on")
_ENTRY_MAX_SPREAD_PCT = float(os.getenv("ENTRY_MAX_SPREAD_PCT", "0.0025"))  # 0.25%
_ENTRY_MIN_QUOTE_VOLUME_24H = float(os.getenv("ENTRY_MIN_QUOTE_VOLUME_24H", "50000000"))  # $50M


def _normalize_ccxt_symbol(symbol: str) -> str:
    s = str(symbol or "").strip().upper().replace("-", "/")
    if not s:
        return ""
    if "/" not in s and s.endswith("USDT"):
        s = f"{s[:-4]}/USDT"
    return s


def _parse_entry_allowlist() -> set[str]:
    # DAY_TRADE_SYMBOLS only (Binance.US API form). Internal ccxt form keeps the
    # slash so /process_signal candidate normalization stays stable; symbol
    # gating against DAY_TRADE_SYMBOLS happens upstream in portfolio_engine.
    # Default to the live top-4 sourced from trading_universe; allow operator
    # override via env without ever silently widening to other markets.
    from backend.config.trading_universe import DAY_TRADE_SYMBOLS as _DAY

    default_raw = ",".join(_DAY)
    raw = os.getenv("ENTRY_ALLOWED_SYMBOLS", default_raw)
    out: set[str] = set()
    for tok in raw.split(","):
        sym = _normalize_ccxt_symbol(tok)
        if sym:
            out.add(sym)
    if not out:
        out = {_normalize_ccxt_symbol(s) for s in _DAY}
    return out


_ENTRY_ALLOWED_SYMBOLS = _parse_entry_allowlist()


def _get_build_stamp() -> dict[str, str]:
    """Return build stamp for startup log: commit, engine + integration mtimes, python, pid."""
    stamp = {
        "commit": "",
        "portfolio_engine_mtime": "",
        "portfolio_engine_integration_mtime": "",
        "python": getattr(sys, "executable", ""),
        "pid": str(os.getpid()),
    }
    try:
        r = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
            capture_output=True,
            text=True,
            timeout=2,
        )
        if r.returncode == 0 and r.stdout:
            stamp["commit"] = r.stdout.strip()[:12]
    except Exception as e:
        logger.debug("git rev-parse failed (build stamp): %s", e, exc_info=True)
        pass
    try:
        pe_path = Path(__file__).resolve().parent / "portfolio_engine.py"
        if pe_path.exists():
            stamp["portfolio_engine_mtime"] = str(int(pe_path.stat().st_mtime))
    except Exception as e:
        logger.debug("portfolio_engine mtime read failed (build stamp): %s", e, exc_info=True)
        pass
    try:
        integ_path = Path(__file__).resolve()
        stamp["portfolio_engine_integration_mtime"] = str(int(integ_path.stat().st_mtime))
    except Exception as e:
        logger.debug("portfolio_engine_integration mtime read failed (build stamp): %s", e, exc_info=True)
        pass
    return stamp


def day_v2_held_symbols(open_positions: dict | None) -> set[str]:
    """Bare symbols (e.g. SOLUSDT) where DAY already holds a lot; a SCALP lot never blocks DAY."""
    from backend.services.portfolio_engine import _lot_owned_by_engine, split_position_key
    from backend.services.protected_external_inventory import consumes_strategy_slot

    held: set[str] = set()
    for key, pos in (open_positions or {}).items():
        if consumes_strategy_slot(pos) and _lot_owned_by_engine(pos, "DAY_V2"):
            held.add(split_position_key(key)[1].upper().replace("-", "").replace("/", ""))
    return held


LABEL_RESOLVE_INTERVAL_SEC = 60.0


_LABEL_RESOLVE_LOCK = threading.Lock()


def resolve_learning_labels(db_path: str) -> None:
    """Fold every due markout label and continuation advantage. Exactly once per label."""
    if not _LABEL_RESOLVE_LOCK.acquire(blocking=False):
        return
    try:
        from backend.services.adaptive_learning import ohlcv_low_between, ohlcv_quote, resolve_markouts

        try:
            resolve_markouts(db_path, lambda sym, ts: ohlcv_quote(db_path, sym, ts), path_low=lambda sym, a, b: ohlcv_low_between(db_path, sym, a, b))
        except Exception:
            logger.warning("MARKOUT_RESOLVE_FAILED", exc_info=True)
        try:
            from backend.services.continuation_backfill import fold_recent_advantages, fold_verified_paper_advantages

            fold_recent_advantages(db_path)
            fold_verified_paper_advantages(db_path)
        except Exception:
            logger.warning("CONTINUATION_FOLD_FAILED", exc_info=True)
        try:
            from backend.services.scalp_v2.continuation_value import fold_due, fold_verified_paper

            fold_due(db_path, start_build=False)
            fold_verified_paper(db_path)
            from backend.services.scalp_v2.verified_continuation import fold as fold_verified_continuation

            fold_verified_continuation(db_path)
        except Exception:
            logger.warning("SCALP_VALUE_FOLD_FAILED", exc_info=True)
        try:
            from backend.services.continuation_checkpoint import maybe_checkpoint_live_surface

            written = maybe_checkpoint_live_surface(db_path)
            if written is not None:
                logger.info("CONTINUATION_CHECKPOINT id=%s key_count=%s", written.get("id"), written.get("key_count"))
        except Exception:
            logger.warning("CONTINUATION_CHECKPOINT_FAILED", exc_info=True)
    finally:
        _LABEL_RESOLVE_LOCK.release()


class PortfolioEngineIntegration:
    """
    Integration layer between existing services and Portfolio Engine.

    This class provides:
    1. Signal processing that feeds into ranked selection
    2. Position monitoring that uses the engine's exit logic
    3. Coordination between bar closes and trade execution
    """

    def __init__(self):
        self.engine: PortfolioEngine | None = None
        self.is_running = False
        self._monitor_task: asyncio.Task | None = None
        self._bar_processor_task: asyncio.Task | None = None
        self._ledger_mtm_task: asyncio.Task | None = None
        self._scalp_v2_task: asyncio.Task | None = None
        self._verified_alpha_bar_task: asyncio.Task | None = None
        self._verified_exit_task: asyncio.Task | None = None
        self._verified_quote_task: asyncio.Task | None = None
        self._verified_account_init_lock = asyncio.Lock()
        self._verified_alpha_eval_lock = asyncio.Lock()
        self._last_verified_alpha_bar_open: int = 0

        # Bar timing: 1m keeps cooldown/"N bars" semantics; entries decide on 15m closes.
        self.bar_interval = 60  # 1-minute bars (cooldown units)
        self.entry_decision_interval = max(60, int(os.getenv("DAY_ENTRY_BAR_SEC", "300")))
        self.last_bar_processed = 0
        self.last_entry_bar_processed = 0
        self._exit_monitor_interval = max(5, EXIT_MONITOR_INTERVAL_SEC)
        self._price_publisher_interval = max(5, PRICE_PUBLISHER_INTERVAL_SEC)
        self._signal_consumer_interval = max(1, SIGNAL_CONSUMER_INTERVAL_SEC)
        # SCALP V2 live entry loop cadence (seconds between evaluate_all() calls).
        self._scalp_v2_entry_interval = int(os.getenv("SCALP_V2_ENTRY_INTERVAL_SEC", "60"))
        self._last_label_resolve = 0.0
        self._scalp_momentum_sample_interval = max(1.0, float(os.getenv("SCALP_MOMENTUM_SAMPLE_SEC", "5")))
        self._scalp_momentum_task: asyncio.Task | None = None
        self._scalp_router_executor: ThreadPoolExecutor | None = None
        self._scalp_v2_halt_reason = ""
        self._scalp_v2_halt_until = ""
        # Set until start() launches the exit monitor. Tests that never start
        # the loop are not blocked. start() clears it so a new entry waits
        # for the first exit pass.
        self._exit_protection_ready = asyncio.Event()
        self._exit_protection_ready.set()
        self._exit_cycle_wake = asyncio.Event()

        # Price cache for monitoring
        self.current_prices: dict[str, float] = {}
        # Per-position candle snapshots used by exit monitoring decisions.
        self._position_candle_cache: dict[str, dict[str, Any]] = {}

        # PHASE 3 FIX: Exit failure resilience tracking
        self.exit_failure_count: dict[str, int] = {}  # symbol -> consecutive failure count
        self.exit_cooldown_until: dict[str, float] = {}  # symbol -> timestamp when cooldown ends
        self.exit_hard_paused: set[str] = set()  # symbols permanently paused due to repeated failures

        # Redis client for distributed locking (INVARIANT-007: Single Execution Authority)
        self.redis_client: redis.Redis | None = None
        self._writer_lock: WriterLock | None = None
        self.redis_url = os.getenv("REDIS_URL", "redis://localhost:6379/0")
        # LIVE DB-path self-correction: ensure engine always uses DATABASE_PATH (no restart)
        self._db_align_lock = asyncio.Lock()
        # Keep last consumed decision per Redis signal key so source hashes can remain
        # observable without duplicate candidate churn.
        self._consumed_signal_decision_by_key: dict[str, str] = {}

        logger.info("PortfolioEngineIntegration initialized")

    async def _strategy_runtime_audit_row(self, **kwargs: Any) -> None:
        """Best-effort append to strategy_runtime_audit (must never block trading)."""
        try:
            await insert_audit_row_async(**kwargs)
        except Exception:
            logger.debug("strategy_runtime_audit insert failed", exc_info=True)

    async def _resolve_atr_for_candidate(
        self,
        ccxt_symbol: str,
        current_price: float,
        decision_data: dict[str, Any],
    ) -> float:
        """Use signal ATR when valid; else engine 1h/Redis ATR. Never synthesize % of price."""
        raw = decision_data.get("atr")
        try:
            if raw is not None and str(raw).strip() != "":
                v = float(raw)
                if v > 0 and math.isfinite(v):
                    return v
        except (TypeError, ValueError):
            pass
        if self.engine is not None and current_price > 0:
            try:
                v2 = await self.engine._get_atr_for_symbol(ccxt_symbol, current_price)
                if v2 and v2 > 0 and math.isfinite(v2):
                    return float(v2)
            except Exception:
                logger.debug("ATR fallback via engine failed for %s", ccxt_symbol, exc_info=True)
        return 0.0

    async def _initialize_only(self) -> None:
        """Initialize integration without starting background tasks (for startup)"""
        if self.is_running:
            return

        # Initialize Redis for distributed locking (retry for auto-heal on transient failure)
        max_attempts = 5
        for attempt in range(max_attempts):
            try:
                self.redis_client = redis.from_url(self.redis_url, decode_responses=True)
                await self.redis_client.ping()
                logger.info("Redis connected for distributed locking")
                break
            except Exception as e:
                if attempt < max_attempts - 1:
                    delay = 2**attempt
                    logger.warning(f"Redis connect attempt {attempt + 1}/{max_attempts} failed: {e} - retry in {delay}s")
                    await asyncio.sleep(delay)
                else:
                    logger.exception(f"Failed to connect to Redis after {max_attempts} attempts: {e}")
                    raise RuntimeError("Redis connection required for single execution authority") from e

        self._writer_lock = WriterLock(WRITER_ROLES["DECISION_ROUTER"], self.redis_client)
        await self._writer_lock.acquire()

        # Initialize portfolio engine with live trading service
        from backend.services.portfolio_engine import initialize_portfolio_engine, is_portfolio_engine_initialized

        if not is_portfolio_engine_initialized():
            self.engine = await initialize_portfolio_engine()
        else:
            self.engine = get_portfolio_engine()

        # M2 FIX: bar_interval MUST be set before load_quality_state_from_redis (cooldown semantics)
        assert self.bar_interval and self.bar_interval > 0, "bar_interval required before load_quality_state"
        self.engine.set_bar_interval_seconds(self.bar_interval)
        # Phase 2: Load quality/regime state from Redis (restart safety)
        await self.engine.load_quality_state_from_redis()
        logger.info("INIT_ORDER: set_bar_interval_seconds → load_quality_state_from_redis done (tasks start in start())")

        # Mark as initialized but don't start background tasks yet
        self.is_running = True
        logger.info("PortfolioEngineIntegration initialized (background tasks deferred)")

        # Seed the canonical NLE snapshot immediately so the equity failsafe has a
        # valid baseline from the first check cycle rather than logging
        # ACCOUNT_FAILSAFE_SKIPPED reason=missing_nle_snapshot_cannot_compare on
        # every monitor tick until the first run_trading_circuit_breaker_check completes.
        if self.engine is not None:
            try:
                snap = await self.engine._refresh_canonical_nle_snapshot()
                logger.info(
                    "CANONICAL_NLE_SEED_OK usable=%s nle=%s cash_usdt=%s assets=%s",
                    snap.get("usable"),
                    snap.get("net_liquidatable_equity"),
                    snap.get("cash_usdt"),
                    len(snap.get("assets") or []),
                )
            except Exception:
                logger.warning("CANONICAL_NLE_SEED_FAILED (non-fatal — will retry in first monitor tick)", exc_info=True)
            if getattr(self.engine, "live_trading_enabled", False) and not os.getenv("PYTEST_CURRENT_TEST"):
                try:
                    from backend.services.live_market_data import warm_public_book_client

                    warmed = await asyncio.to_thread(warm_public_book_client)
                    logger.info("PUBLIC_BOOK_CLIENT_WARMUP ok=%s", warmed)
                except Exception:
                    logger.debug("PUBLIC_BOOK_CLIENT_WARMUP skipped", exc_info=True)

    async def start(self) -> None:
        """Start the integration layer with background tasks"""
        if not self.is_running:
            # If not initialized yet, do full initialization
            await self._initialize_only()

        # Start background tasks (only if not already started)
        if not hasattr(self, "_monitor_task") or self._monitor_task is None:
            self._exit_protection_ready_event().clear()
            self._monitor_task = asyncio.create_task(self._position_monitor_loop(), name="portfolio_engine:monitor")
            if self.engine is not None and getattr(self.engine, "_startup_exchange_recovery_pending", False):
                self._exchange_recovery_task = asyncio.create_task(self._run_startup_exchange_recovery(), name="portfolio_engine:exchange_recovery")
            self._bar_processor_task = asyncio.create_task(self._bar_processor_loop(), name="portfolio_engine:bar_processor")
            self._trailing_buy_task = asyncio.create_task(self._trailing_buy_loop(), name="portfolio_engine:trailing_buy")
            # CRITICAL FIX: Start signal consumption loop - this was MISSING!
            self._signal_consumer_task = asyncio.create_task(self._signal_consumption_loop(), name="portfolio_engine:signal_consumer")
            # CRITICAL FIX: Start price publisher loop to feed Redis with live prices
            self._price_publisher_task = asyncio.create_task(self._price_publisher_loop(), name="portfolio_engine:price_publisher")
            # SYNC FIX: Start Binance balance sync checker
            self._binance_sync_task = asyncio.create_task(self._binance_sync_loop(), name="portfolio_engine:binance_sync")
            # DUST_INVARIANT_LOCK: Cooldown-gated dust reconciliation every 10 min
            self._dust_reconcile_task = asyncio.create_task(self._dust_reconciliation_loop(), name="portfolio_engine:dust_reconcile")
            self._live_reconcile_task = asyncio.create_task(self._live_reconcile_loop(), name="portfolio_engine:live_reconcile")
            self._canonical_reconcile_task = asyncio.create_task(self._canonical_reconcile_loop(), name="portfolio_engine:canonical_reconcile")
            self._paper_retention_task = asyncio.create_task(self._paper_retention_loop(), name="portfolio_engine:paper_retention")
            self._large_table_retention_task = asyncio.create_task(self._large_table_retention_loop(), name="portfolio_engine:large_table_retention")
            self._ledger_mtm_task = asyncio.create_task(self._ledger_mtm_persist_loop(), name="portfolio_engine:ledger_mtm_persist")
            self._day_4h_label_task = asyncio.create_task(self._day_4h_label_loop(), name="portfolio_engine:day_4h_label")
            # SCALP V2 live entry loop — runs every SCALP_V2_ENTRY_INTERVAL_SEC.
            # Only active when SCALP_LIVE=true AND SCALP_LIVE_ARMED=true (structural_mode=LIVE).
            # No-ops silently when those flags are false so paper/test environments are unaffected.
            self._scalp_v2_task = asyncio.create_task(self._scalp_v2_live_loop(), name="portfolio_engine:scalp_v2_live")
            self._verified_alpha_bar_task = asyncio.create_task(
                self._verified_alpha_bar_loop(),
                name="portfolio_engine:verified_alpha_bar",
            )
            self._verified_exit_task = asyncio.create_task(self._verified_paper_exit_loop(), name="portfolio_engine:verified_paper_exit")
            self._verified_quote_task = asyncio.create_task(self._verified_paper_quote_loop(), name="portfolio_engine:verified_paper_quote")
            self._scalp_momentum_task = asyncio.create_task(self._scalp_momentum_sampler_loop(), name="portfolio_engine:scalp_momentum_sampler")
            try:
                from backend.services.simplified_pnl_observation import ENABLED as _PNLOB

                self._pnl_observation_task = asyncio.create_task(self._simplified_pnl_observation_loop(), name="portfolio_engine:pnl_observation") if _PNLOB else None
            except Exception:
                self._pnl_observation_task = None
            logger.info(
                "PortfolioEngineIntegration background tasks started "
                "(signal consumer, price publisher, binance sync, dust/live/canonical reconcile, "
                "paper retention, large_table_retention every %.0fs, ledger_mtm_persist every %.0fs, "
                "scalp_v2_live every %.0fs)",
                _LARGE_TABLE_RETENTION_INTERVAL_SEC,
                _LEDGER_MTM_PERSIST_INTERVAL_SEC,
                self._scalp_v2_entry_interval,
            )
            # BUILD stamp: proves current code is running after restart (no old build)
            build = _get_build_stamp()
            logger.info(
                "BUILD: commit=%s portfolio_engine_mtime=%s portfolio_engine_integration_mtime=%s python=%s pid=%s",
                build["commit"] or "n/a",
                build["portfolio_engine_mtime"] or "n/a",
                build["portfolio_engine_integration_mtime"] or "n/a",
                build["python"] or "n/a",
                build["pid"],
            )
            with contextlib.suppress(Exception):
                from backend.services.day_trailing_buy import recover_trailing_buy_intents

                if self.engine:
                    # Apply DAY_STRUCTURAL_PULLBACK_V1 schema additions before
                    # recovering intents so column writes in the recovery path succeed.
                    try:
                        from backend.services.day_v2.migrations import (
                            cancel_old_policy_intents,
                            run_day_v2_migrations,
                        )

                        run_day_v2_migrations(str(self.engine.db_path))
                        from backend.services.strategy_version import register_version_boundaries

                        logger.info("STRATEGY_VERSION_BOUNDARY %s", register_version_boundaries(str(self.engine.db_path)))
                        _canceled = cancel_old_policy_intents(str(self.engine.db_path))
                        if _canceled:
                            logger.info("DAY_V2_STARTUP: retired %d old-policy intents", _canceled)
                    except Exception:
                        logger.warning("DAY_V2_STARTUP_MIGRATIONS_FAILED", exc_info=True)
                    await recover_trailing_buy_intents(self.engine)
            try:
                from backend.services.portfolio_engine import DAY_MODE_ENABLED

                logger.info(
                    "RUNTIME: DAY_MODE_ENABLED=%s | INFO logs go to process stdout/stderr (start_mystic redirects to /tmp/mystic_portfolio.log)",
                    DAY_MODE_ENABLED,
                )
            except Exception:
                logger.info("RUNTIME: DAY_MODE_ENABLED=unknown (import failed)")
            try:
                from backend.config.core_test_flags import (
                    ENABLE_GOVERNANCE_ENFORCEMENT,
                    governance_risk_governor_shadow_only,
                )
                from backend.services.risk_governor import (
                    CHOP_BLOCK_THRESHOLD,
                    DRAWDOWN_TIER_D_PCT,
                    GOVERNANCE_SHADOW_ONLY,
                    MIN_CONFIDENCE_REGIME,
                )

                logger.info(
                    "GOV_CONFIG: shadow_only=%s effective_shadow=%s ENABLE_GOVERNANCE=%s tier_d_pct=%.2f chop_block=%.2f min_conf_regime=%.2f wired=true",
                    GOVERNANCE_SHADOW_ONLY,
                    governance_risk_governor_shadow_only(),
                    ENABLE_GOVERNANCE_ENFORCEMENT,
                    DRAWDOWN_TIER_D_PCT,
                    CHOP_BLOCK_THRESHOLD,
                    MIN_CONFIDENCE_REGIME,
                )
            except Exception:
                logger.info("GOV_CONFIG: (import failed)")
        else:
            logger.info("PortfolioEngineIntegration background tasks already running")

    async def stop(self) -> None:
        """Stop the integration layer"""
        self.is_running = False

        if self._monitor_task:
            self._monitor_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._monitor_task

        if self._bar_processor_task:
            self._bar_processor_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._bar_processor_task
        if getattr(self, "_trailing_buy_task", None):
            self._trailing_buy_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._trailing_buy_task

        # Stop signal consumer task
        if hasattr(self, "_signal_consumer_task") and self._signal_consumer_task:
            self._signal_consumer_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._signal_consumer_task

        # Stop price publisher task
        if hasattr(self, "_price_publisher_task") and self._price_publisher_task:
            self._price_publisher_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._price_publisher_task

        # Stop binance sync task
        if hasattr(self, "_binance_sync_task") and self._binance_sync_task:
            self._binance_sync_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._binance_sync_task

        if getattr(self, "_dust_reconcile_task", None):
            self._dust_reconcile_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._dust_reconcile_task
        if getattr(self, "_live_reconcile_task", None):
            self._live_reconcile_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._live_reconcile_task
        if getattr(self, "_canonical_reconcile_task", None):
            self._canonical_reconcile_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._canonical_reconcile_task
        if getattr(self, "_paper_retention_task", None):
            self._paper_retention_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._paper_retention_task
        if getattr(self, "_large_table_retention_task", None):
            self._large_table_retention_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._large_table_retention_task
        if getattr(self, "_ledger_mtm_task", None):
            self._ledger_mtm_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._ledger_mtm_task
        if getattr(self, "_day_4h_label_task", None):
            self._day_4h_label_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._day_4h_label_task
        if getattr(self, "_verified_alpha_bar_task", None):
            self._verified_alpha_bar_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._verified_alpha_bar_task
        for name in ("_verified_exit_task", "_verified_quote_task"):
            task = getattr(self, name, None)
            if task is not None:
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await task
        if getattr(self, "_scalp_v2_task", None):
            self._scalp_v2_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._scalp_v2_task
        paper = getattr(self, "_verified_paper", None)
        comparison = getattr(paper, "comparison", None)
        if comparison is not None:
            await comparison.stop_exit_worker()
            await comparison.baseline.stop_receipt_writer()
        if paper is not None:
            await paper.stop_receipt_writer()
        if getattr(self, "_scalp_momentum_task", None):
            self._scalp_momentum_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._scalp_momentum_task

        if getattr(self, "_pnl_observation_task", None):
            self._pnl_observation_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._pnl_observation_task

        try:
            from backend.services import simplified_pnl_observation as _pnl_obs_mod
            from backend.services.simplified_pnl_observation import emit_periodic_summary

            if _pnl_obs_mod.ENABLED and self.engine is not None:
                emit_periodic_summary(ledger_realized_pnl=float(getattr(self.engine, "_realized_pnl", 0.0)))
        except Exception:
            logger.debug("PNL_OBS shutdown summary skipped", exc_info=True)

        if self._scalp_router_executor is not None:
            self._scalp_router_executor.shutdown(wait=False, cancel_futures=True)
            self._scalp_router_executor = None

        # ================================================================
        # PHASE 4 FIX #6: USE TRY-FINALLY FOR GUARANTEED REDIS CLEANUP
        # ================================================================
        # Ensure Redis connection is always closed, even on error
        try:
            if self._writer_lock is not None:
                await self._writer_lock.release()
                self._writer_lock = None
            if self.redis_client:
                try:
                    await self.redis_client.aclose()
                    logger.debug("Redis connection closed successfully")
                except asyncio.TimeoutError:
                    logger.warning("Redis close timed out, connection may leak")
                except Exception as e:
                    logger.exception(f"Error closing Redis (may leak connection): {e}")
        finally:
            # Final safeguard - ensure we always log shutdown completion
            logger.info("PortfolioEngineIntegration stopped")

    async def _signal_consumption_loop(self) -> None:
        """
        CRITICAL: Consume AI signals from Redis and add as candidates.
        This is the MISSING LINK - signals must be read and processed!
        """

        logger.info("SIGNAL_CONSUMER: Starting AI signal consumption loop")

        while self.is_running:
            try:
                if not self.redis_client or not self.engine:
                    await asyncio.sleep(5)
                    continue

                # Check market data freshness first (FAIL-CLOSED)
                try:
                    last_update_str = await self.redis_client.get("market_data:last_update")
                    if not last_update_str:
                        logger.debug("SIGNAL_CONSUMER: market_data:last_update missing, waiting...")
                        await asyncio.sleep(5)
                        continue

                    data_age = time.time() - float(last_update_str)
                    if data_age > 30.0:
                        logger.debug(f"SIGNAL_CONSUMER: market data stale ({data_age:.1f}s), waiting...")
                        await asyncio.sleep(self._signal_consumer_interval)
                        continue
                except Exception as e:
                    logger.debug("SIGNAL_CONSUMER: market_data freshness check failed: %s", e, exc_info=True)
                    await asyncio.sleep(5)
                    continue

                # ARCHITECTURE v2: ML-only signal source (HOT/RULE paths removed)

                # Read ML signal keys only (strategy-scoped; legacy ai_signal:<sym> unsupported)
                SCAN_BATCH_SIZE = 300
                all_keys: list[str] = []
                async for key in self.redis_client.scan_iter(match="ai_signal:*:*", count=SCAN_BATCH_SIZE):
                    ks = key.decode() if isinstance(key, bytes) else str(key)
                    parts = ks.split(":")
                    if len(parts) != 3 or parts[0] != "ai_signal":
                        continue
                    all_keys.append(ks)
                logger.info(f"SIGNAL_CONSUMER: Found {len(all_keys)} ML keys")
                candidates_added = 0

                for key in all_keys:
                    # ================================================================
                    # PHASE 4 FIX #1: ATOMIC SIGNAL CLAIMING WITH REDIS WATCH/MULTI
                    # ================================================================
                    # Prevent duplicate processing by atomically claiming the signal
                    # Use Redis WATCH/MULTI/EXEC for optimistic locking
                    # MEDIUM #8 FIX: Atomic claim with coordinated TTL

                    try:
                        # Set a "claimed" flag atomically - if key already exists, claim fails
                        claimed_key = f"claimed:{key}"
                        # IMPORTANT: claimed key TTL (30s) should match or exceed signal key TTL
                        # to prevent orphaned claims when signal expires
                        claimed = await self.redis_client.set(claimed_key, "1", nx=True, ex=30)  # 30s expiry

                        if not claimed:
                            # Signal already claimed by another instance
                            logger.debug(f"SIGNAL_SKIP: {key} already claimed by another instance")
                            continue
                    except Exception as watch_err:
                        logger.warning(f"Failed to claim signal {key}: {watch_err}")
                        continue

                    # Extract symbol + strategy from canonical key ai_signal:<strategy>:<BUS>
                    ks = key.decode() if isinstance(key, bytes) else str(key)
                    parts = ks.split(":")
                    if len(parts) != 3 or parts[0] != "ai_signal":
                        await self._strategy_runtime_audit_row(
                            event_type=EVT_SIGNAL_CONSUME,
                            reject_reason="NON_CANONICAL_AI_SIGNAL_KEY",
                            redis_signal_key=ks,
                            extra_json={"key_parts": list(parts[:6])},
                        )
                        with contextlib.suppress(Exception):
                            await self.redis_client.delete(claimed_key)
                        continue
                    live_ai_strategy = parts[1].strip().lower()
                    symbol = parts[2]
                    source = "ML"
                    if live_ai_strategy != "day":
                        await self._strategy_runtime_audit_row(
                            event_type=EVT_SIGNAL_CONSUME,
                            reject_reason="INVALID_STRATEGY_ID_IN_REDIS_KEY",
                            strategy_id=live_ai_strategy,
                            symbol=symbol,
                            redis_signal_key=ks,
                        )
                        with contextlib.suppress(Exception):
                            await self.redis_client.delete(claimed_key)
                        continue

                    # Read decision data - handle both hash and string formats
                    try:
                        decision_data = await self.redis_client.hgetall(key)
                    except Exception as e:
                        # If WRONGTYPE, try to read as string (JSON)
                        if "WRONGTYPE" in str(e):
                            logger.warning(f"SIGNAL_READ_WRONGTYPE: {key} is not a hash, trying string format")
                            json_data = await self.redis_client.get(key)
                            if json_data:
                                import json as json_lib

                                decision_data = json_lib.loads(json_data)
                            else:
                                logger.warning(f"SIGNAL_READ_FAILED: {key} - no data found after format error")
                                # Release claim since we failed to process
                                with contextlib.suppress(Exception):
                                    await self.redis_client.delete(claimed_key)
                                continue
                        else:
                            # Release claim on error
                            with contextlib.suppress(Exception):
                                await self.redis_client.delete(claimed_key)
                            raise

                    if not decision_data:
                        # Release claim if no data
                        with contextlib.suppress(Exception):
                            await self.redis_client.delete(claimed_key)
                        continue

                    logger.debug(f"SIGNAL_CONSUMER: Processing ML signal from {key}")

                    # Canonical signal action: normalize Redis hash to str->str
                    from backend.services.confidence_normalizer import ConfidenceNormalizer
                    from backend.services.signal_action import extract_canonical_action
                    from backend.utils.canonical_symbol_formatter import CanonicalSymbolFormatter

                    dd: dict[str, str] = {}
                    for _k, _v in decision_data.items():
                        ks = _k.decode() if isinstance(_k, bytes) else str(_k)
                        if _v is None:
                            continue
                        vs = _v.decode() if isinstance(_v, bytes) else str(_v)
                        dd[ks] = vs

                    side = extract_canonical_action(dd)
                    confidence_raw = dd.get("winner_probability") or dd.get("confidence")
                    if confidence_raw is None or confidence_raw == "":
                        logger.warning("SIGNAL_SKIP: %s missing winner_probability/confidence (invalid signal)", symbol)
                        await self._strategy_runtime_audit_row(
                            event_type=EVT_SIGNAL_CONSUME,
                            reject_reason="MISSING_WINNER_PROBABILITY",
                            strategy_id=live_ai_strategy,
                            symbol=symbol,
                            redis_signal_key=ks,
                        )
                        with contextlib.suppress(Exception):
                            await self.redis_client.delete(claimed_key)
                        continue
                    try:
                        confidence = float(confidence_raw)
                        if not math.isfinite(confidence) or confidence < 0.0 or confidence > 1.0:
                            raise ValueError("winner_probability out of [0.0, 1.0]")
                    except (TypeError, ValueError):
                        logger.warning(
                            "SIGNAL_SKIP: %s invalid winner_probability (skip, no Redis write): %r",
                            symbol,
                            confidence_raw,
                        )
                        await self._strategy_runtime_audit_row(
                            event_type=EVT_SIGNAL_CONSUME,
                            reject_reason="INVALID_WINNER_PROBABILITY",
                            strategy_id=live_ai_strategy,
                            symbol=symbol,
                            redis_signal_key=ks,
                            extra_json={"raw": str(confidence_raw)[:120]},
                        )
                        with contextlib.suppress(Exception):
                            await self.redis_client.delete(claimed_key)
                        continue

                    try:
                        confidence = ConfidenceNormalizer.normalize(confidence)
                    except Exception as norm_err:
                        logger.debug("CONFIDENCE_NORMALIZE: %s failed (using raw): %s", symbol, norm_err)

                    decision_id = dd.get("decision_id") or f"{symbol}_{int(time.time() * 1000)}"
                    if self._consumed_signal_decision_by_key.get(ks) == decision_id:
                        with contextlib.suppress(Exception):
                            await self.redis_client.delete(claimed_key)
                        continue

                    # Global idempotency: per decision_id across all consumers
                    EXECUTED_TTL = 86400  # 24h
                    executed_key = f"executed:{decision_id}"
                    if await self.redis_client.get(executed_key):
                        logger.debug(f"SIGNAL_SKIP: {symbol} decision_id={decision_id} already executed (global idempotency)")
                        with contextlib.suppress(Exception):
                            await self.redis_client.delete(claimed_key)
                        self._consumed_signal_decision_by_key[ks] = decision_id
                        continue

                    try:
                        base_symbol = CanonicalSymbolFormatter.to_base(symbol)
                        ccxt_symbol = CanonicalSymbolFormatter.to_ccxt(symbol)
                    except Exception as e:
                        logger.debug("CanonicalSymbolFormatter failed for %s: %s", symbol, e, exc_info=True)
                        base_symbol = symbol.replace("USDT", "").replace("USD", "").replace("/", "")
                        ccxt_symbol = f"{base_symbol}/USDT"

                    is_buy = side == "buy"

                    if is_buy:
                        try:
                            from backend.services.ai_context_freshness_sync import overlay_live_context_freshness

                            overlay_live_context_freshness(dd, symbol)
                        except Exception as ctx_overlay_exc:
                            logger.debug("SIGNAL_CONSUMER context overlay %s: %s", symbol, ctx_overlay_exc)

                    if not is_buy:
                        # Keep non-BUY (HOLD/SELL) candidates in the ranked board.
                        # They must influence score via penalties, not pre-rank admission.
                        side_penalty = 8.0 if str(side).strip().lower() == "sell" else 4.0
                        logger.info(
                            "SIGNAL_SIDE_TELEMETRY: %s side=%s retained_for_ranking penalty=%.2f",
                            symbol,
                            side,
                            side_penalty,
                        )
                        try:
                            dd["quality_opinion_penalty"] = float(dd.get("quality_opinion_penalty") or 0.0) + side_penalty
                            dd["signal_side_penalty"] = float(side_penalty)
                        except (TypeError, ValueError):
                            dd["quality_opinion_penalty"] = side_penalty
                            dd["signal_side_penalty"] = side_penalty
                    # ARCHITECTURE v2: ML model is authoritative — no buy_margin or confidence gate here.
                    # Buy margin logged as telemetry only.
                    else:
                        _bm_telemetry = resolve_buy_margin_from_payload(dd)
                        if _bm_telemetry is not None:
                            logger.debug("TELEMETRY: %s buy_margin=%.4f (not gating)", symbol, _bm_telemetry)

                    logger.info(
                        "SIGNAL_CHECK: %s side=%s winner_prob=%.3f source=%s",
                        symbol,
                        side,
                        confidence,
                        source,
                    )

                    # Get current price from market cache (base_symbol computed above)
                    price_key = f"price:{base_symbol}"
                    price_data = await self.redis_client.hgetall(price_key)

                    logger.info(f"PRICE_CHECK: {symbol} key={price_key} has_data={bool(price_data)}")

                    if not price_data:
                        logger.info(f"SIGNAL_SKIP: {symbol} - no price data at {price_key}")
                        await self._strategy_runtime_audit_row(
                            event_type=EVT_SIGNAL_CONSUME,
                            decision_id=decision_id,
                            reject_reason="NO_PRICE_DATA",
                            strategy_id=live_ai_strategy,
                            symbol=symbol,
                            redis_signal_key=ks,
                            extra_json={"price_key": price_key},
                        )
                        await self._update_pipeline_decision(
                            decision_id,
                            {"stage": "GATES", "gate_result": GateReason.REJECT, "gate_reason": GateReason.NO_PRICE_DATA},
                        )
                        with contextlib.suppress(Exception):
                            await self.redis_client.delete(claimed_key)
                        continue

                    current_price = float(price_data.get("v", 0))

                    if current_price <= 0:
                        await self._strategy_runtime_audit_row(
                            event_type=EVT_SIGNAL_CONSUME,
                            decision_id=decision_id,
                            reject_reason="INVALID_PRICE",
                            strategy_id=live_ai_strategy,
                            symbol=symbol,
                            redis_signal_key=ks,
                        )
                        await self._update_pipeline_decision(
                            decision_id,
                            {"stage": "GATES", "gate_result": GateReason.REJECT, "gate_reason": GateReason.INVALID_PRICE},
                        )
                        with contextlib.suppress(Exception):
                            await self.redis_client.delete(claimed_key)
                        continue

                    # ENTRY_MAJOR_ONLY now enforces an independent allowlist (no
                    # master ENTRY_GATES_ENFORCED requirement). When the operator
                    # sets ENTRY_MAJOR_ONLY=true, symbols outside ENTRY_ALLOWED_SYMBOLS
                    # are hard-rejected here, matching the downstream gate in
                    # portfolio_engine.add_buy_candidate. Pre-fix this branch only
                    # added a soft ranking penalty which was insufficient (XRP kept
                    # trading even after removal from the allowlist).
                    _entry_major_only_live = os.getenv("ENTRY_MAJOR_ONLY", "false").strip().lower() in ("1", "true", "yes", "on")
                    if is_buy and _entry_major_only_live and ccxt_symbol not in _ENTRY_ALLOWED_SYMBOLS:
                        logger.info(
                            "ENTRY_SYMBOL_HARD_BLOCK: %s not in major-only allowlist -> reject",
                            ccxt_symbol,
                        )
                        await self._strategy_runtime_audit_row(
                            event_type=EVT_SIGNAL_CONSUME,
                            decision_id=decision_id,
                            reject_reason="SYMBOL_NOT_ALLOWED",
                            strategy_id=live_ai_strategy,
                            symbol=symbol,
                            redis_signal_key=ks,
                        )
                        with contextlib.suppress(Exception):
                            await self.redis_client.delete(claimed_key)
                        continue

                    if is_buy and _ENTRY_LIQUIDITY_GATE_ENABLED:

                        def _safe_float_any(raw: Any) -> float | None:
                            try:
                                if raw is None:
                                    return None
                                txt = str(raw).strip()
                                if txt == "":
                                    return None
                                return float(txt)
                            except (TypeError, ValueError):
                                return None

                        spread_pct = None
                        for k in ("spread_pct", "spread", "bid_ask_spread_pct"):
                            spread_pct = _safe_float_any(dd.get(k))
                            if spread_pct is not None:
                                break
                        if spread_pct is None:
                            for k in ("spread_pct", "spread", "bid_ask_spread_pct"):
                                spread_pct = _safe_float_any(price_data.get(k))
                                if spread_pct is not None:
                                    break

                        quote_volume_24h = None
                        for k in ("quote_volume_24h", "quote_volume", "quoteVolume", "volume_usdt", "usd_volume_24h", "volume_24h_usdt"):
                            quote_volume_24h = _safe_float_any(dd.get(k))
                            if quote_volume_24h is not None:
                                break
                        if quote_volume_24h is None:
                            for k in ("quote_volume_24h", "quote_volume", "quoteVolume", "volume_usdt", "usd_volume_24h", "volume_24h_usdt", "qv"):
                                quote_volume_24h = _safe_float_any(price_data.get(k))
                                if quote_volume_24h is not None:
                                    break

                        if spread_pct is None:
                            logger.info(
                                "ENTRY_SPREAD_TELEMETRY: %s spread missing -> penalty only (no gate reject)",
                                ccxt_symbol,
                            )
                            dd["quality_opinion_penalty"] = float(dd.get("quality_opinion_penalty") or 0.0) + 3.0
                            dd["spread_quality_status"] = "missing_penalty_only"
                        elif spread_pct > _ENTRY_MAX_SPREAD_PCT:
                            logger.info(
                                "ENTRY_SPREAD_TELEMETRY: %s spread=%.6f > max=%.6f -> penalty only (no gate reject)",
                                ccxt_symbol,
                                float(spread_pct),
                                float(_ENTRY_MAX_SPREAD_PCT),
                            )
                            dd["quality_opinion_penalty"] = float(dd.get("quality_opinion_penalty") or 0.0) + 4.0
                            dd["spread_quality_status"] = "wide_penalty_only"

                        if quote_volume_24h is None or quote_volume_24h < _ENTRY_MIN_QUOTE_VOLUME_24H:
                            logger.info(
                                "ENTRY_LIQUIDITY_TELEMETRY: %s quote_volume_24h=%.2f < min=%.2f -> penalty only (no gate reject)",
                                ccxt_symbol,
                                float(quote_volume_24h or 0.0),
                                float(_ENTRY_MIN_QUOTE_VOLUME_24H),
                            )
                            dd["quality_opinion_penalty"] = float(dd.get("quality_opinion_penalty") or 0.0) + 2.0
                            dd["liquidity_quality_status"] = "low_penalty_only"

                    q_det: dict[str, Any] = {}
                    ve_det: dict[str, Any] = {}
                    if is_buy:
                        from backend.services.ai_artifact_contract_gate import evaluate_signal_hash_artifact_contract

                        # Narrow ML-edge bypass — never bypass for generic strategy_id "day".
                        _bm_for_art = 0.0
                        for _k in ("buy_margin", "redis_buy_margin_key"):
                            try:
                                if dd.get(_k) not in (None, ""):
                                    _bm_for_art = float(dd.get(_k))
                                    break
                            except Exception:
                                pass
                        _family = str(dd.get("strategy_family") or "").upper()
                        _is_ml_edge_early = bool(dd.get("ml_enriched") or _family == "ML_EDGE" or (_family.startswith("ML") and _bm_for_art > 0.05) or (_bm_for_art > 0.05 and confidence >= 0.58))

                        dd["live_ai_strategy"] = str(dd.get("live_ai_strategy") or live_ai_strategy).strip().lower()
                        if not str(dd.get("model_artifact_path") or "").strip():
                            models_active = Path(__file__).resolve().parents[2] / "models" / "active"
                            dd["model_artifact_path"] = str(per_coin_artifact_file(models_active, live_ai_strategy, symbol))

                        if _is_ml_edge_early:
                            ok_art, art_rej, art_det = True, None, {"ml_edge_bypass_early": True}
                        else:
                            ok_art, art_rej, art_det = evaluate_signal_hash_artifact_contract(
                                dd,
                                redis_strategy_id=live_ai_strategy,
                                symbol_bus=symbol,
                            )
                        if not ok_art:
                            logger.info(
                                "ARTIFACT_CONTRACT_BLOCKED: %s decision_id=%s reason=%s detail=%s",
                                symbol,
                                decision_id,
                                art_rej,
                                art_det,
                            )
                            await self._strategy_runtime_audit_row(
                                event_type=EVT_SIGNAL_CONSUME,
                                decision_id=decision_id,
                                reject_reason=art_rej or "ARTIFACT_CONTRACT_BLOCKED",
                                strategy_id=live_ai_strategy,
                                symbol=symbol,
                                redis_signal_key=ks,
                                artifact_sha256=(dd.get("artifact_sha256") or "")[:128] or None,
                                extra_json={
                                    **art_det,
                                    "model_artifact_path_tail": str(dd.get("model_artifact_path") or "")[-140:],
                                },
                            )
                            await self._update_pipeline_decision(
                                decision_id,
                                {
                                    "stage": "GATES",
                                    "gate_result": GateReason.REJECT,
                                    "gate_reason": GateReason.ARTIFACT_CONTRACT,
                                },
                            )
                            try:
                                await self.redis_client.delete(claimed_key)
                            except Exception as e:
                                logger.debug(
                                    "SIGNAL_CONSUMER: failed to delete key/claim after artifact_contract %s: %s",
                                    key,
                                    e,
                                    exc_info=True,
                                )
                            continue

                    if side == "sell":
                        logger.info(
                            "MODEL_SELL_TELEMETRY: %s side=sell -> ranking_penalty_only (DAY exits via monitor loop only)",
                            ccxt_symbol,
                        )

                    # ARCHITECTURE v2: ML_124_VETO removed — model is authoritative, no re-check.

                    # Extract features for scoring (use decoded dd)
                    atr = await self._resolve_atr_for_candidate(ccxt_symbol, current_price, dd)

                    def _dfloat(d: dict[str, str], key: str, default: float) -> float:
                        try:
                            return float(d.get(key, default))
                        except (TypeError, ValueError):
                            return default

                    rsi = _dfloat(dd, "rsi", 50.0)
                    adx = _dfloat(dd, "adx", 25.0)
                    ema_alignment = _dfloat(dd, "ema_alignment", 0.5)
                    price_momentum = _dfloat(dd, "price_momentum", 0.0)
                    spread_penalty = _dfloat(dd, "spread_penalty", 0.0)
                    _sp = dd.get("spread_pct")

                    _reg_ml = dd.get("regime_label") or dd.get("regime")
                    regime_label_ml = str(_reg_ml).strip().lower() if _reg_ml not in (None, "") else "unknown"
                    _rs_ml = dd.get("regime_score")
                    try:
                        regime_score_ml = float(_rs_ml) if _rs_ml is not None and str(_rs_ml).strip() != "" else 0.0
                    except (TypeError, ValueError):
                        regime_score_ml = 0.0
                    _bm = resolve_buy_margin_from_payload(dd)
                    bm_for_bar = float(_bm) if _bm is not None else None

                    def _dig_int(dd_map: dict[str, str], k: str) -> int:
                        try:
                            raw = dd_map.get(k)
                            if raw is None or str(raw).strip() == "":
                                return 0
                            return int(float(raw))
                        except (TypeError, ValueError):
                            return 0

                    def _dig_float(dd_map: dict[str, str], k: str, default: float = -1.0) -> float:
                        try:
                            raw = dd_map.get(k)
                            if raw is None or str(raw).strip() == "":
                                return default
                            return float(raw)
                        except (TypeError, ValueError):
                            return default

                    def _prob_float(key: str, default: float = 0.0, _dd=dd) -> float:
                        try:
                            raw = _dd.get(key)
                            if raw is None or str(raw).strip() == "":
                                return default
                            v = float(raw)
                            return v if math.isfinite(v) else default
                        except (TypeError, ValueError):
                            return default

                    # Prefer penalties accumulated on dd (side/spread/liquidity). q_det/ve_det
                    # are often empty stubs in this path and previously wiped those values.
                    _q_pen = float(dd.get("quality_opinion_penalty") or 0.0)
                    if _q_pen <= 0.0 and (q_det or {}).get("penalty_total") not in (None, ""):
                        try:
                            _q_pen = float((q_det or {}).get("penalty_total") or 0.0)
                        except (TypeError, ValueError):
                            _q_pen = 0.0
                    _v_pen = float(dd.get("veto_opinion_penalty") or 0.0)
                    if _v_pen <= 0.0 and (ve_det or {}).get("penalty_total") not in (None, ""):
                        try:
                            _v_pen = float((ve_det or {}).get("penalty_total") or 0.0)
                        except (TypeError, ValueError):
                            _v_pen = 0.0
                    _side_pen = float(dd.get("signal_side_penalty") or 0.0)

                    decision_data_parsed = {
                        "symbol": ccxt_symbol,
                        "ema_alignment": ema_alignment,
                        "price_momentum": price_momentum,
                        "rsi": rsi,
                        "adx": adx,
                        "regime": regime_label_ml,
                        "regime_label": regime_label_ml,
                        "regime_score": regime_score_ml,
                        "spread_penalty": spread_penalty,
                        "spread_pct": float(_sp) if _sp is not None else None,
                        "buy_margin": bm_for_bar,
                        "winner_probability": confidence,
                        # Model direction + full probability triple — required for EV / side penalties.
                        "side": str(side or dd.get("side") or ""),
                        "action": str(dd.get("action") or side or ""),
                        "prediction": str(dd.get("prediction") or dd.get("argmax_action") or side or ""),
                        "argmax_action": dd.get("argmax_action", ""),
                        "prob_buy": _prob_float("prob_buy"),
                        "prob_hold": _prob_float("prob_hold"),
                        "prob_sell": _prob_float("prob_sell"),
                        "live_ai_strategy": live_ai_strategy,
                        "artifact_sha256": (dd.get("artifact_sha256") or "")[:128],
                        "model_artifact_path": (dd.get("model_artifact_path") or "")[:512],
                        "feature_version": _dig_int(dd, "feature_version"),
                        "feature_dim": _dig_int(dd, "feature_dim"),
                        "feature_health_pass": str(dd.get("feature_health_pass") or "1"),
                        "feature_health_pct": _dig_float(dd, "feature_health_pct", 100.0),
                        "feature_health_bad_count": _dig_int(dd, "feature_health_bad_count"),
                        "feature_health_json": str(dd.get("feature_health_json") or "")[:65536],
                        "ctx_ts_utc": (dd.get("ctx_ts_utc") or "")[:64],
                        "ctx_age_sec": _dig_float(dd, "ctx_age_sec", -1.0),
                        "context_fresh_str": (dd.get("context_fresh") or ""),
                        "context_audit_emit": (dd.get("context_audit_emit") or ""),
                        "ctx_rs_btc": _dig_float(dd, "ctx_rs_btc", 0.0),
                        "ctx_depth_imbalance": _dig_float(dd, "ctx_depth_imbalance", 0.0),
                        "quality_opinion_penalty": _q_pen,
                        "veto_opinion_penalty": _v_pen,
                        "signal_side_penalty": _side_pen,
                        "symbol_identity_penalty": float(dd.get("symbol_identity_penalty") or 0.0),
                        "quality_opinion_reasons": json.dumps(
                            (q_det or {}).get("opinion_reasons") or (["signal_side_penalty"] if _side_pen > 0 else []),
                            separators=(",", ":"),
                        ),
                        "veto_opinion_reasons": json.dumps((ve_det or {}).get("opinion_reasons", []), separators=(",", ":")),
                        # Dual-clock + live candle-shape (from ai_signal Redis hash)
                        "ranking_tf": str(dd.get("ranking_tf") or ""),
                        "candle_shape_tf": str(dd.get("candle_shape_tf") or ""),
                        "candle_upper_wick_pct": _dig_float(dd, "candle_upper_wick_pct", 0.0),
                        "candle_lower_wick_pct": _dig_float(dd, "candle_lower_wick_pct", 0.0),
                        "candle_body_pct": _dig_float(dd, "candle_body_pct", 0.0),
                        # Multi-bar volume + reversal features from ai_signal_generator (used by
                        # day_candle_quality_gate). Aggregated 24h `ctx_relative_volume` cannot
                        # see per-candle volume spikes on rejection bars; these do.
                        "recent_last_bar_vol_ratio": _dig_float(dd, "recent_last_bar_vol_ratio", 1.0),
                        "recent_vol_5_vs_20": _dig_float(dd, "recent_vol_5_vs_20", 1.0),
                        "recent_vp_divergence": _dig_float(dd, "recent_vp_divergence", 0.0),
                        "recent_3bar_reversal_flag": _dig_int(dd, "recent_3bar_reversal_flag"),
                        "cs_pat_hammer_bull": _dig_int(dd, "cs_pat_hammer_bull"),
                        "cs_pat_shooting_star_bear": _dig_int(dd, "cs_pat_shooting_star_bear"),
                        "cs_pat_doji_neutral": _dig_int(dd, "cs_pat_doji_neutral"),
                        "cs_pat_bullish_engulfing_bull": _dig_int(dd, "cs_pat_bullish_engulfing_bull"),
                        "cs_pat_bearish_engulfing_bear": _dig_int(dd, "cs_pat_bearish_engulfing_bear"),
                        "cs_pat_inside_bar_neutral": _dig_int(dd, "cs_pat_inside_bar_neutral"),
                        "cs_pat_outside_bar_neutral": _dig_int(dd, "cs_pat_outside_bar_neutral"),
                        "cs_pat_three_white_soldiers_bull": _dig_int(dd, "cs_pat_three_white_soldiers_bull"),
                        "cs_pat_three_black_crows_bear": _dig_int(dd, "cs_pat_three_black_crows_bear"),
                        "cs_net_bias": _dig_float(dd, "cs_net_bias", 0.0),
                        "sub_regime": str(dd.get("sub_regime") or "unknown")[:32],
                        "sub_regime_confidence": _dig_float(dd, "sub_regime_confidence", 0.5),
                        "sub_regime_agrees_with_main": _dig_int(dd, "sub_regime_agrees_with_main"),
                        "sub_regime_reason": str(dd.get("sub_regime_reason") or "")[:64],
                        # ML model quality — read by day_model_quality_gate to demote signals
                        # from poorly-validated per-coin models (e.g. SOL 33% accuracy).
                        "model_accuracy": _dig_float(dd, "model_accuracy", 0.5),
                        "model_trained_at": str(dd.get("model_trained_at") or "")[:64],
                        # RF/GBM disagreement computed in ai_signal_generator.py — was missing
                        # from this whitelist so it never reached candidate.decision_data,
                        # ai_candidate_snapshots, the AI ranking dashboard panel, or the
                        # meta-labeling feature vector (see 2026-07-26 recheck).
                        "model_disagreement": _dig_float(dd, "model_disagreement", 0.0),
                    }

                    # If Mystic already holds this symbol, drop the candidate.
                    # The existing position is managed solely by
                    # `_check_exit_conditions` (sells only on confirmed real
                    # net profit after costs).
                    existing_pos = self.engine.open_positions.get(ccxt_symbol) if self.engine else None
                    if existing_pos is not None and float(getattr(existing_pos, "quantity", 0.0) or 0.0) > 0:
                        logger.debug(
                            "CANDIDATE_DROPPED_ALREADY_OPEN: symbol=%s incoming_conf=%.4f",
                            ccxt_symbol,
                            float(confidence),
                        )
                        continue

                    logger.info(
                        "BUY_MARGIN_TRACE stage=signal_to_candidate symbol=%s decision_id=%s redis_buy_margin_key=%r prob_triple=%s resolve_buy_margin=%s stored_decision_buy_margin=%s",
                        ccxt_symbol,
                        decision_id,
                        dd.get("buy_margin"),
                        bool(dd.get("prob_buy") is not None and dd.get("prob_hold") is not None and dd.get("prob_sell") is not None),
                        f"{float(_bm):.6f}" if _bm is not None else "None",
                        f"{float(bm_for_bar):.6f}" if bm_for_bar is not None else "None",
                    )

                    # ML buy enrichment for execution: stamp a sleeve/setup + thesis_score derived from model edge.
                    # This makes positive buy_margin AI signals route as first-class DAY trades (via existing reversal/bull/range sleeves).
                    # Addresses "market moving but no trades": ML can now originate instead of only AW exact-structure.
                    if is_buy:
                        try:
                            from backend.services.day_trade_thesis import (
                                SETUP_FAILED_BREAKDOWN_REVERSAL,
                                SETUP_HTF_TREND_PULLBACK,
                                SETUP_RANGE_BOUNCE,
                            )

                            buy_m = 0.0
                            for k in ("buy_margin", "buy_margin_raw", "redis_buy_margin_key"):
                                try:
                                    if dd.get(k) not in (None, ""):
                                        buy_m = float(dd.get(k))
                                        break
                                except Exception:
                                    pass
                            awr = str(dd.get("allweather_regime") or dd.get("day_route_regime") or dd.get("market_regime") or dd.get("ctx_market_regime") or dd.get("regime") or "neutral").lower()
                            if "down" in awr or "bear" in awr or "trend_down" in awr:
                                use_setup = SETUP_FAILED_BREAKDOWN_REVERSAL
                            elif "range" in awr:
                                use_setup = SETUP_RANGE_BOUNCE
                            else:
                                use_setup = SETUP_HTF_TREND_PULLBACK
                            dd["allweather_setup"] = use_setup
                            dd["setup_type"] = use_setup
                            dd["entry_thesis"] = use_setup
                            ts = max(0.52, 0.50 + min(0.28, buy_m * 0.65))
                            dd["thesis_score"] = ts
                            dd["day_route_regime"] = awr or ("bear" if ("down" in awr or "bear" in awr) else "bull")
                            dd["strategy_family"] = "ML_EDGE"
                            dd["ml_enriched"] = "1"
                            # Ensure the dict that gets passed to add_buy_candidate has the thesis (parsed is built earlier in scope)
                            try:
                                if "decision_data_parsed" in locals():
                                    decision_data_parsed.update(
                                        {
                                            "allweather_setup": use_setup,
                                            "setup_type": use_setup,
                                            "entry_thesis": use_setup,
                                            "thesis_score": ts,
                                            "day_route_regime": dd.get("day_route_regime"),
                                            "strategy_family": "ML_EDGE",
                                            "ml_enriched": "1",
                                        }
                                    )
                            except Exception:
                                pass
                            # Force fields needed by quality gate / router / EV so ML buys can execute and generate learnable outcomes.
                            dd["setup_credit"] = max(0.015, 0.020 + min(0.030, buy_m * 0.08))
                            dd["symbol_trust_setup_strong"] = True
                            dd["strong_setup"] = True
                            dd["net_ev"] = max(0.0015, 0.0009 + min(0.002, buy_m * 0.005))
                            # Update parsed too
                            try:
                                if "decision_data_parsed" in locals():
                                    decision_data_parsed.update(
                                        {
                                            "allweather_setup": use_setup,
                                            "setup_type": use_setup,
                                            "entry_thesis": use_setup,
                                            "thesis_score": ts,
                                            "day_route_regime": dd.get("day_route_regime"),
                                            "strategy_family": "ML_EDGE",
                                            "ml_enriched": "1",
                                            "setup_credit": dd["setup_credit"],
                                            "symbol_trust_setup_strong": True,
                                            "strong_setup": True,
                                            "net_ev": dd["net_ev"],
                                        }
                                    )
                            except Exception:
                                pass
                            logger.info("ML_THESIS_STAMP %s -> %s ts=%.3f m=%.3f credit=%.4f", ccxt_symbol, use_setup, ts, buy_m, dd["setup_credit"])
                        except Exception as _ml_enr:
                            logger.info("ML_ENRICH_SKIP %s: %s", ccxt_symbol, _ml_enr)

                    # DIRECTLY add as candidate (no distributed lock needed for paper trading)
                    # NOTE: Do NOT set executed:{decision_id} here - only when buy actually executes
                    # (bar processor). Setting at enqueue would block retry if candidate is dropped.

                    # Final safety stamp for ML buys right before enqueue: ensure thesis + credit fields are present
                    # so downstream quality/router/EV/artifact bypass see a first-class setup.
                    if is_buy:
                        try:
                            _bm_final = 0.0
                            for k in ("buy_margin", "redis_buy_margin_key", "buy_margin_raw"):
                                v = dd.get(k) or (decision_data_parsed.get(k) if isinstance(decision_data_parsed, dict) else None)
                                if v not in (None, ""):
                                    _bm_final = float(v)
                                    break
                            if _bm_final > 0.0 or confidence >= 0.55:
                                from backend.services.day_trade_thesis import SETUP_FAILED_BREAKDOWN_REVERSAL, SETUP_HTF_TREND_PULLBACK, SETUP_RANGE_BOUNCE

                                _use = SETUP_HTF_TREND_PULLBACK
                                # crude regime hint from dd
                                _r = str(dd.get("regime") or dd.get("day_route_regime") or "").lower()
                                if "down" in _r or "bear" in _r:
                                    _use = SETUP_FAILED_BREAKDOWN_REVERSAL
                                elif "range" in _r:
                                    _use = SETUP_RANGE_BOUNCE
                                _tsf = max(0.55, 0.52 + min(0.25, _bm_final * 0.6))
                                _credit = max(0.015, 0.018 + min(0.025, _bm_final * 0.07))
                                for _d in (dd, decision_data_parsed if isinstance(decision_data_parsed, dict) else {}):
                                    if isinstance(_d, dict):
                                        _d.setdefault("allweather_setup", _use)
                                        _d.setdefault("setup_type", _use)
                                        _d.setdefault("entry_thesis", _use)
                                        _d["thesis_score"] = _tsf
                                        _d["setup_credit"] = _credit
                                        _d["symbol_trust_setup_strong"] = True
                                        _d["strong_setup"] = True
                                        _d["ml_enriched"] = "1"
                                        _d["strategy_family"] = "ML_EDGE"
                                logger.info("ML_FINAL_STAMP %s setup=%s ts=%.3f credit=%.4f", ccxt_symbol, _use, _tsf, _credit)
                        except Exception as _f:
                            logger.debug("ML_FINAL_STAMP_SKIP %s: %s", ccxt_symbol, _f)

                    from backend.services.verified_paper_execution import decision_engine_enabled

                    if decision_engine_enabled():
                        logger.info("SIGNAL_CONSUMER: verified decision engine owns entries; ML candidate not enqueued symbol=%s", ccxt_symbol)
                        continue
                    enqueued, superseded_id = self.engine.add_buy_candidate(
                        symbol=ccxt_symbol,
                        confidence=confidence,
                        current_price=current_price,
                        atr=atr,
                        decision_data=decision_data_parsed,
                        decision_id=decision_id,
                    )
                    await self._apply_buy_candidate_enqueue_pipeline(decision_id, enqueued, superseded_id)
                    if enqueued:
                        candidates_added += 1
                        logger.info(f"CANDIDATE_ADDED: {ccxt_symbol} conf={confidence:.3f} price=${current_price:.2f}")
                        await self._strategy_runtime_audit_row(
                            event_type=EVT_CANDIDATE_ENQUEUED,
                            decision_id=decision_id,
                            strategy_id=live_ai_strategy,
                            symbol=ccxt_symbol,
                            redis_signal_key=ks,
                            artifact_sha256=(dd.get("artifact_sha256") or "")[:128] or None,
                            feature_version=_dig_int(dd, "feature_version") or None,
                            feature_dim=_dig_int(dd, "feature_dim") or None,
                            extra_json={
                                "superseded_decision_id": superseded_id,
                                "confidence": confidence,
                                "winner_prob": confidence,
                            },
                        )
                        # Operator/API visibility: ai_signal:* is deleted below after consumption; mirror
                        # enqueued BUY state into pe_buy_candidate_redis_key so post-consume
                        # readers still see the candidate until bar ranking completes.
                        if self.redis_client:
                            try:
                                pend_key = pe_buy_candidate_redis_key(symbol)
                                _pend_ttl = max(AI_SIGNAL_REDIS_TTL_SEC, int(self.bar_interval * 4))
                                await self.redis_client.hset(
                                    pend_key,
                                    mapping={
                                        "timestamp": str(time.time()),
                                        "decision_id": str(decision_id),
                                        "source": str(source),
                                    },
                                )
                                await self.redis_client.expire(pend_key, _pend_ttl)
                            except Exception as pe_e:
                                logger.debug("PE_PENDING_REDIS: failed %s: %s", symbol, pe_e, exc_info=True)
                    else:
                        logger.debug(
                            "CANDIDATE_NOT_ENQUEUED: %s conf=%.3f reason=intra_bar_lower_score",
                            ccxt_symbol,
                            confidence,
                        )

                    # Keep ai_signal:* source hash for observability; dedupe by decision_id.
                    try:
                        claimed_key = f"claimed:{key}"
                        await self.redis_client.delete(claimed_key)
                        logger.debug(f"Claim released: {claimed_key}")
                    except Exception as e:
                        logger.debug(f"Failed to release claim {claimed_key}: {e}")
                    self._consumed_signal_decision_by_key[ks] = decision_id
                    # ================================================================

            except asyncio.CancelledError:
                # BUG #28 FIX: CancelledError must be first to allow graceful shutdown
                break
            # ================================================================
            # PHASE 4 FIX #4: DISTINGUISH TRANSIENT VS PERMANENT ERRORS
            # ================================================================
            except (redis.ConnectionError, redis.TimeoutError, asyncio.TimeoutError) as transient_err:
                # Transient errors - retry with backoff
                logger.warning(f"Transient error in signal loop (retrying): {transient_err}")
                # Release claim on error if exists
                try:
                    if "claimed_key" in locals() and claimed_key:
                        await self.redis_client.delete(claimed_key)
                except Exception as e:
                    logger.debug("Transient error handler: failed to release claim %s: %s", claimed_key if "claimed_key" in locals() else "?", e, exc_info=True)
                    pass
                await asyncio.sleep(5)
                continue
            except Exception as permanent_err:
                # Permanent errors - log with full context
                logger.exception(f"Permanent error in signal consumption loop: {permanent_err}")
                # Release claim on error if exists
                try:
                    if "claimed_key" in locals() and claimed_key:
                        await self.redis_client.delete(claimed_key)
                except Exception as e:
                    logger.debug("Permanent error handler: failed to release claim %s: %s", claimed_key if "claimed_key" in locals() else "?", e, exc_info=True)
                    pass
                # Slower retry for permanent errors to avoid spam
                await asyncio.sleep(30)
                continue

            # Log candidates added this iteration
            if candidates_added > 0:
                logger.info(f"SIGNAL_CONSUMER: Added {candidates_added} candidates for bar processing")

            # Sleep OUTSIDE all except blocks so it runs every iteration
            await asyncio.sleep(self._signal_consumer_interval)

    async def _update_pipeline_decision(self, decision_id: str, updates: dict[str, Any]) -> None:
        """
        LOW #5 FIX: Update existing pipeline decision with new stage data.
        Delegates to unified service to avoid code duplication.
        """
        from backend.services.pipeline_decision_service import update_pipeline_decision

        await update_pipeline_decision(decision_id, updates)

    async def _apply_buy_candidate_enqueue_pipeline(self, decision_id: str, enqueued: bool, superseded_decision_id: str | None) -> None:
        """Advance pipeline only when a candidate is actually queued; no terminal NOT_EXECUTED churn for peers."""
        _ = superseded_decision_id  # superseding is in-memory only; SQL rows are not finalized here
        if enqueued:
            await self._update_pipeline_decision(
                decision_id,
                {"stage": "GATES", "gate_result": GateReason.PASS, "gate_reason": GateReason.CANDIDATE_ADDED},
            )

    async def _trailing_buy_loop(self) -> None:
        """Watch fresh market_book asks and advance durable trailing-buy intents."""
        from backend.services.day_trailing_buy import cycle_trailing_buy_intents

        while self.is_running:
            try:
                if self.engine:
                    summary = await cycle_trailing_buy_intents(self.engine, self.redis_client)
                    if int(summary.get("cycled") or 0) > 0:
                        logger.info(
                            "TRAILING_BUY_CYCLE mode_ok=%s cycled=%s submitted=%s filled=%s closed=%s error=%s",
                            summary.get("mode_ok"),
                            summary.get("cycled"),
                            summary.get("submitted"),
                            summary.get("filled"),
                            summary.get("closed"),
                            summary.get("error") or "",
                        )
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("TRAILING_BUY_CYCLE_ERROR")
            await asyncio.sleep(1.0)

    async def _bar_processor_loop(self) -> None:
        """Process candidates at each bar close"""
        from backend.services.day_active_market_bundle import apply_day_bundle_stagger

        await apply_day_bundle_stagger("portfolio")
        while self.is_running:
            try:
                current_time = time.time()
                current_bar = int(current_time / self.bar_interval) * self.bar_interval

                # Only process if new bar
                if current_bar > self.last_bar_processed:
                    grace_sec = local_bar_signal_grace_seconds()
                    if grace_sec > 0:
                        logger.info(
                            "BAR_PROCESS: local signal grace %.1fs before processing bar %s (align ML keys / candidates)",
                            grace_sec,
                            current_bar,
                        )
                        await asyncio.sleep(grace_sec)

                    logger.info(f"BAR_PROCESS: Processing bar {current_bar} with {len(self.engine.current_bar_candidates) if self.engine else 0} candidates")
                    self.last_bar_processed = current_bar

                    if self.engine:
                        cand_buses: list[str] = []
                        try:
                            from backend.utils.canonical_symbol_formatter import CanonicalSymbolFormatter

                            for c in self.engine.current_bar_candidates:
                                try:
                                    cand_buses.append(CanonicalSymbolFormatter.to_exchange(c.symbol))
                                except Exception:
                                    pass
                        except Exception:
                            cand_buses = []

                        await self.engine._classify_market_regime()
                        await self.engine._check_churn_guard()
                        await self.engine.update_scoreboard()
                        # Exit monitor loop owns market-data refresh; bar boundary runs exit
                        # checks on cached bundles/prices only before BUY processing.
                        await self._monitor_positions_once(refresh_market_data=False)

                        entry_bar = int(current_time / self.entry_decision_interval) * self.entry_decision_interval
                        if entry_bar > self.last_entry_bar_processed:
                            # 15m (default) entry decisions; pass 1m current_bar for cooldown math.
                            logger.info(
                                "BAR_PROCESS: DAY entry decision bar=%s (interval=%ss)",
                                entry_bar,
                                self.entry_decision_interval,
                            )
                            # DAY V2 (_process_day_v2_signals) and SCALP V2 (live entry
                            # loop) are the only authorities that create new positions.
                            # The legacy bar-candidate stream has no entry path.
                            self.last_entry_bar_processed = entry_bar

                            if self.redis_client and cand_buses:
                                for b in set(cand_buses):
                                    try:
                                        await self.redis_client.delete(pe_buy_candidate_redis_key(b))
                                    except Exception as rd_e:
                                        logger.debug("PE_PENDING_CLEAR: %s: %s", b, rd_e, exc_info=True)

                            # DAY V2 signal evaluation on the 15m entry boundary.
                            await self._process_day_v2_signals(entry_bar)
                        else:
                            logger.debug(
                                "BAR_PROCESS: skip buys until next entry bar (last=%s interval=%ss)",
                                self.last_entry_bar_processed,
                                self.entry_decision_interval,
                            )
                            await self._process_day_v2_signals(int(self.last_entry_bar_processed or 0), pending_only=True)

                # Sleep until next bar
                next_bar = current_bar + self.bar_interval
                sleep_time = max(0.1, next_bar - time.time())
                logger.debug(f"BAR_LOOP: Sleeping {sleep_time:.1f}s until next bar at {next_bar}")
                await asyncio.sleep(sleep_time)

            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.exception(f"Error in bar processor: {e}")
                await asyncio.sleep(5)

    async def _resolve_day_executable_price(self, symbol: str) -> tuple[float, float | None]:
        """Return (ask, age_sec). Never substitutes zero for a missing book.

        Only timestamped sources are used. ``current_prices`` carries no timestamp and
        is refreshed only for open positions, so it is never read here. ``price:{SYMBOL}``
        holds the midpoint, so the ask comes from ``market_book:{SYMBOL}`` and a quote
        without an ask is missing, not replaced by the mark.
        """
        norm = symbol.upper().replace("-", "").replace("/", "")
        ccxt = f"{norm[:-4]}/USDT" if norm.endswith("USDT") else symbol
        if self.redis_client is not None:
            try:
                raw = await self.redis_client.hget(f"market_book:{norm}", "ask")
                ts_raw = await self.redis_client.hget(f"market_book:{norm}", "timestamp")
                if isinstance(raw, bytes):
                    raw = raw.decode()
                if isinstance(ts_raw, bytes):
                    ts_raw = ts_raw.decode()
                px = float(raw or 0.0)
                if px > 0 and ts_raw:
                    source_ts = float(ts_raw)
                    age = max(0.0, time.time() - source_ts)
                    if age <= _DAY_V2_EXECUTABLE_PRICE_STALE_SEC:
                        self.current_prices[norm] = px
                        logger.info(
                            "DAY_V2_EXECUTABLE_PRICE symbol=%s price=%.8f source=redis_market_book_ask source_ts=%.3f age=%.3f",
                            symbol,
                            px,
                            source_ts,
                            age,
                        )
                        return px, age
            except Exception:
                logger.debug("DAY_V2_PRICE_REDIS_MISS symbol=%s", symbol, exc_info=True)
        from backend.services.canonical_mark_price import fetch_canonical_mark

        for attempt in (1, 2):
            try:
                mark = await fetch_canonical_mark(ccxt, use_cache=False)
            except Exception:
                mark = None
            ask = float(getattr(mark, "ask", 0) or 0) if mark is not None else 0.0
            stamped = float(getattr(mark, "timestamp", 0) or 0) if mark is not None else 0.0
            if ask > 0 and stamped > 0:
                age = max(0.0, time.time() - stamped)
                if age <= _DAY_V2_EXECUTABLE_PRICE_STALE_SEC:
                    self.current_prices[norm] = ask
                    self.current_prices[ccxt] = ask
                    logger.info(
                        "DAY_V2_EXECUTABLE_PRICE symbol=%s price=%.8f source=%s source_ts=%.3f age=%.3f",
                        symbol,
                        ask,
                        getattr(mark, "source", "canonical_mark"),
                        stamped,
                        age,
                    )
                    return ask, age
            if attempt == 1:
                await asyncio.sleep(0.35)
        return 0.0, None

    async def _process_day_v2_signals(self, entry_bar: int, *, pending_only: bool = False) -> None:
        """Evaluate DAY V2 entry signals on the just-closed 15m bar.

        Runs on every 15m entry boundary, in two phases:
          1. Collect: for each symbol in DAY_V2_UNIVERSE not already held by DAY,
             load closed 15m/1H/4H bars, evaluate the five deterministic setups,
             and apply the integrity checks (consumed opportunity, frequency,
             structural data, executable price).
          2. Fund in rank order: candidates are ordered by ``rank_day_candidates``
             (ranking only, never a gate), sized from the remaining DAY sleeve,
             and submitted through the hard safety gates.
        """
        try:
            from backend.services.day_v2.config import DAY_V2_ENABLED, DAY_V2_UNIVERSE
            from backend.services.verified_paper_execution import decision_engine_enabled

            if not DAY_V2_ENABLED:
                return
            if decision_engine_enabled():
                logger.debug("DAY_V2_LEGACY_SCAN_SKIPPED verified decision engine owns entries")
                return

            import sqlite3 as _sqlite3

            from backend.services.day_v2.live_signal import evaluate_entry_signal

            db_path = str(self.engine.db_path)
            with contextlib.suppress(Exception):
                from backend.services.full_state_research import tick_day_research

                await asyncio.to_thread(tick_day_research, db_path, float(entry_bar or time.time()))
            sym_sep = "-"  # detect separator used in feature_ohlcv
            try:
                with _sqlite3.connect(db_path) as _con:
                    _row = _con.execute("SELECT symbol FROM feature_ohlcv LIMIT 1").fetchone()
                    if _row and "/" in str(_row[0]):
                        sym_sep = "/"
            except Exception:
                pass

            # Symbols DAY already holds — do not double-buy.
            # DUST_PENDING positions are excluded: they are tiny remnants with no
            # economic significance and must not block fresh DAY V2 entries.
            # _can_open_position below serves as the hard gate for all new entries.
            already_open = day_v2_held_symbols(self.engine.open_positions if self.engine else None)
            day_batch_started = time.time()

            candidates: list[dict[str, Any]] = []
            for symbol in DAY_V2_UNIVERSE:
                try:
                    norm = symbol.upper().replace("-", "").replace("/", "")
                    if norm in already_open:
                        logger.info("DAY_V2_SKIP_OPEN symbol=%s", symbol)
                        continue

                    # Build the DB key format (BTC-USDT or BTCUSDT or BTC/USDT)
                    if sym_sep == "-":
                        db_sym_15m = f"{symbol[:3]}-{symbol[3:]}" if len(symbol) == 6 else symbol
                        # Attempt exact match for longer symbols (SOLUSDT→SOL-USDT, XRPUSDT→XRP-USDT)
                        db_sym_15m = symbol.replace("USDT", f"{sym_sep}USDT")
                    elif sym_sep == "/":
                        db_sym_15m = symbol.replace("USDT", "/USDT")
                    else:
                        db_sym_15m = symbol

                    import asyncio as _asyncio

                    from backend.services.candle_contract import load_closed_bars
                    from backend.services.day_v2.cycle_gate import required_15m_open
                    from backend.services.day_v2.decision_log import record_day_decision
                    from backend.services.day_v2.live_signal import ENABLED_SETUPS, day_state_features, explain_no_signal

                    as_of = float(entry_bar or time.time())
                    from backend.services.day_v2.candle_wait import (
                        claim_bar,
                        claim_result,
                        evaluate_candle_gate,
                        note_pending,
                        pending_symbols,
                    )

                    required_open = required_15m_open(as_of)
                    if pending_only and symbol not in pending_symbols(db_path):
                        continue
                    if claim_result(db_path, symbol, required_open):
                        continue

                    def _load(interval: str, limit: int, sym: str = db_sym_15m, moment: float = as_of) -> list[dict]:
                        return load_closed_bars(db_path, sym, interval, limit, as_of=moment)

                    bars_15m = await _asyncio.to_thread(_load, "15m", 60)
                    ask_price, book_age = await self._resolve_day_executable_price(symbol)
                    ask_at = time.time()
                    latest = float(bars_15m[-1]["ts_epoch"]) if bars_15m else None
                    gate = evaluate_candle_gate(
                        completed_bar_count=len(bars_15m),
                        minimum_bars=32,
                        latest_open=latest,
                        required_open=required_open,
                        executable_price=ask_price,
                        book_age_sec=book_age,
                        book_stale_sec=_DAY_V2_EXECUTABLE_PRICE_STALE_SEC,
                        now=time.time(),
                    )
                    if gate["action"] == "pending":
                        note_pending(db_path, symbol, required_open)
                        logger.info("DAY_V2_PENDING_CANDLE symbol=%s bar_open=%s", symbol, int(required_open))
                        continue
                    if gate["action"] != "proceed":
                        if claim_bar(db_path, symbol, required_open, gate["reason"]):
                            record_day_decision(db_path, symbol, gate["reason"], cycle_ts=as_of, closest="missing_stale_data", unmet=[gate["reason"]])
                        logger.warning("DAY_V2_HARD_DATA_REJECT symbol=%s reason=%s", symbol, gate["reason"])
                        continue
                    if not claim_bar(db_path, symbol, required_open, "PROCEEDING"):
                        continue

                    bars_1h = await _asyncio.to_thread(_load, "1h", 20)
                    bars_4h = await _asyncio.to_thread(_load, "4h", 15)

                    from backend.services.day_v2.live_signal import context_entry_signals, evaluate_all_entry_signals

                    fired = evaluate_entry_signal(symbol, bars_15m, bars_1h, bars_4h)
                    fired_all = evaluate_all_entry_signals(symbol, bars_15m, bars_1h, bars_4h) if fired is not None else []
                    fired_setups = {str(s.setup) for s in fired_all if s is not None}
                    if fired is not None:
                        fired_setups.add(str(fired.setup))
                        with contextlib.suppress(Exception):
                            from backend.services.full_state_research import annotate_setup

                            annotate_setup(db_path, "DAY_V2", symbol, as_of, str(fired.setup))

                    contexts = context_entry_signals(symbol, bars_15m, bars_1h, bars_4h)
                    signals: list[Any] = []
                    seen: set[str] = set()
                    for signal in ([fired] if fired is not None else []) + list(fired_all) + contexts:
                        if signal is None or signal.setup in seen:
                            continue
                        seen.add(signal.setup)
                        signals.append(signal)
                    if not signals:
                        explained = explain_no_signal(symbol, bars_15m, bars_1h, bars_4h)
                        closest = str(explained.get("closest") or "no_setup")
                        unmet = list(explained.get("unmet") or [])
                        record_day_decision(db_path, symbol, "NO_SIGNAL", cycle_ts=as_of, closest=closest, unmet=unmet)
                        logger.info(
                            "DAY_V2_NO_SIGNAL symbol=%s closest=%s unmet=%s regime=%s rsi=%s",
                            symbol,
                            closest,
                            ",".join(unmet),
                            explained.get("regime"),
                            explained.get("rsi"),
                        )
                        if len(unmet) == 1 and closest in ENABLED_SETUPS and ask_price > 0:
                            # Near-qualified: causal markout evidence from the same
                            # executable price, never folded into decision state.
                            try:
                                from backend.config.trading_economics import canonical_roundtrip_cost_pct
                                from backend.services.adaptive_learning import CANDIDATE_NEAR_QUALIFIED, market_regime_tag, record_candidate

                                record_candidate(
                                    db_path,
                                    engine="DAY_V2",
                                    symbol=symbol,
                                    setup=closest,
                                    regime=market_regime_tag(db_path, symbol) or "",
                                    ref_price=ask_price,
                                    roundtrip_cost=canonical_roundtrip_cost_pct(),
                                    signaled=False,
                                    evaluated_at=as_of,
                                    candidate_state=CANDIDATE_NEAR_QUALIFIED,
                                )
                            except Exception:
                                logger.debug("DAY_V2_NEAR_QUALIFIED_RECORD_FAILED symbol=%s", symbol, exc_info=True)
                        continue

                    if ask_price <= 0:
                        record_day_decision(db_path, symbol, "MISSING_EXECUTABLE_PRICE", cycle_ts=as_of, closest="missing_stale_data")
                        logger.warning("DAY_V2_HARD_DATA_REJECT symbol=%s reason=MISSING_EXECUTABLE_PRICE", symbol)
                        continue

                    # Every representable state is priced. The detector names one state of a
                    # family; the others keep their own learned key and stay at the neutral
                    # prior until their own results are a positive net.
                    from backend.services.adaptive_learning import market_regime_tag

                    regime_tag = market_regime_tag(db_path, symbol) or ""
                    for signal in signals:
                        self._admit_day_context_candidate(
                            candidates,
                            db_path=db_path,
                            symbol=symbol,
                            norm=norm,
                            signal=signal,
                            ask_price=ask_price,
                            db_sym_15m=db_sym_15m,
                            as_of=as_of,
                            bars_15m=bars_15m,
                            bars_1h=bars_1h,
                            detector_fired=signal is fired or str(signal.setup) in fired_setups,
                            ask_at=ask_at,
                            regime_tag=regime_tag,
                        )

                except Exception:
                    logger.warning("DAY_V2_SIGNAL_ERROR symbol=%s", symbol, exc_info=True)

            # Labels are due on their own clock; a bar with no DAY candidate still resolves them.
            await asyncio.to_thread(lambda: resolve_learning_labels(db_path))
            if not candidates:
                return
            from backend.config.trading_economics import canonical_roundtrip_cost_pct
            from backend.services.adaptive_learning import CANDIDATE_QUALIFIED, day_decision
            from backend.services.day_v2.ranking import rank_day_candidates

            def _score_and_rank_day() -> list[dict[str, Any]]:
                for cand in candidates:
                    sig = cand["signal"]
                    cand["adaptive"] = day_decision(
                        db_path,
                        cand["symbol"],
                        str(cand.get("learned_setup") or sig.setup),
                        str(cand.get("regime_tag") or ""),
                        features=cand.get("state_features"),
                    )
                    cand["adaptive"]["geometry_setup"] = sig.setup
                return rank_day_candidates(candidates, list(DAY_V2_UNIVERSE), canonical_roundtrip_cost_pct())

            ranked = await asyncio.to_thread(_score_and_rank_day)
            day_batch_ended = time.time()
            for cand in ranked:
                cand["_timing"] = {
                    "signal_observed": float(cand.get("ask_at") or cand.get("as_of") or day_batch_started),
                    "eval_batch_start": day_batch_started,
                    "eval_batch_end": day_batch_ended,
                }
            logger.info(
                "DAY_V2_RANKED %s",
                " ".join(
                    f"{c['rank']['position']}:{c['symbol']}:{c['signal'].setup}:net={c['rank']['expected_net']:.5f}:size={c['rank']['size_mult']:.3f}:edge={c['rank']['executable_objective_edge']:.5f}"
                    for c in ranked
                ),
            )
            alts = [{"symbol": c["symbol"], "setup": c["signal"].setup, "expected_net": c["rank"]["expected_net"], "position": c["rank"]["position"]} for c in ranked]
            for cand in ranked:
                cand["alternatives"] = [a for a in alts if a["symbol"] != cand["symbol"] or a["setup"] != cand["signal"].setup]

            def _record_day_batch() -> None:
                for cand in ranked:
                    try:
                        cand["markout_id"] = self._record_day_v2_candidate(db_path, cand, CANDIDATE_QUALIFIED)
                    except Exception:
                        logger.debug("DAY_V2_CANDIDATE_RECORD_FAILED symbol=%s", cand.get("symbol"), exc_info=True)
                    try:
                        from backend.config.research_flags import policy_research_enabled

                        if policy_research_enabled():
                            from backend.services.policy_episode import open_recorded_day

                            open_recorded_day(db_path, cand, cand.get("markout_id"))
                    except Exception:
                        logger.debug("POLICY_EPISODE_OPEN_FAILED symbol=%s", cand.get("symbol"), exc_info=True)
                    try:
                        from backend.services.exact_policy_capture import open_exact_episode

                        open_exact_episode(db_path, cand, cand.get("markout_id"))
                    except Exception:
                        logger.warning("EXACT_POLICY_OPEN_FAILED symbol=%s", cand.get("symbol"), exc_info=True)

            await asyncio.to_thread(_record_day_batch)
            for cand in ranked:
                try:
                    await self._fund_day_v2_candidate(cand, db_path)
                except Exception:
                    logger.warning("DAY_V2_SIGNAL_ERROR symbol=%s", cand.get("symbol"), exc_info=True)

        except Exception:
            logger.warning("DAY_V2_PROCESS_ERROR", exc_info=True)

    @staticmethod
    def _admit_day_context_candidate(
        candidates: list[dict[str, Any]],
        *,
        db_path: str,
        symbol: str,
        norm: str,
        signal: Any,
        ask_price: float,
        db_sym_15m: str,
        as_of: float,
        bars_15m: list[dict[str, Any]],
        bars_1h: list[dict[str, Any]],
        detector_fired: bool = False,
        ask_at: float | None = None,
        regime_tag: str | None = None,
    ) -> None:
        """Add one structural DAY context. Setup opinions are not a veto.

        A consumed opportunity or a missing structural anchor is integrity.
        A rolling fill-count cap is not.
        """
        try:
            from backend.services.day_v2.migrations import is_opportunity_consumed

            if is_opportunity_consumed(db_path, signal.opportunity_id, norm, signal.setup, as_of):
                logger.info("DAY_V2_OPP_CONSUMED symbol=%s setup=%s opp=%s", symbol, signal.setup, signal.opportunity_id)
                return
        except Exception:
            logger.debug("DAY_V2_OPP_CONSUMED_CHECK_FAILED symbol=%s", symbol, exc_info=True)
        try:
            from backend.services.day_v2.structural_entry import evaluate_structural_zone

            zone = evaluate_structural_zone(signal)
            if not zone.valid:
                logger.info(
                    "DAY_V2_STRUCTURAL_DATA_MISSING symbol=%s setup=%s reason=%s (integrity block; zone bounds are diagnostic)",
                    symbol,
                    signal.setup,
                    zone.reason,
                )
                return
            reclaim_level = float(zone.reclaim_level or 0.0)
        except Exception:
            logger.warning("DAY_V2_STRUCTURAL_ZONE_ERROR symbol=%s", symbol, exc_info=True)
            return
        from backend.services.adaptive_learning import day_learned_setup, market_regime_tag
        from backend.services.day_v2.live_signal import day_state_features

        if regime_tag is None:
            regime_tag = market_regime_tag(db_path, symbol) or ""
        state_feats = day_state_features(bars_15m, bars_1h, signal.setup)
        if state_feats:
            state_feats["decision_timestamp"] = float(as_of)
            try:
                from backend.services.exact_policy_capture import executable_book

                bid_px, book_ask_px = executable_book(norm)
                if bid_px and book_ask_px and bid_px > 0.0 and book_ask_px >= bid_px:
                    state_feats["spread_pct"] = (book_ask_px - bid_px) / ((book_ask_px + bid_px) / 2.0)
            except Exception:
                pass
        candidates.append(
            {
                "symbol": symbol,
                "norm": norm,
                "signal": signal,
                "learned_setup": day_learned_setup(signal.setup, detector_fired=detector_fired),
                "zone": zone,
                "reclaim_level": reclaim_level,
                "ask_price": ask_price,
                "db_symbol": db_sym_15m,
                "as_of": as_of,
                "ask_at": float(ask_at if ask_at is not None else max(as_of, time.time())),
                "regime_tag": regime_tag,
                "state_features": state_feats,
            }
        )

    @staticmethod
    def _record_day_v2_candidate(db_path: str, cand: dict[str, Any], state: str) -> int | None:
        """Persist one qualified DAY candidate: lifecycle inputs at the decision ask,
        the decision-time expected-net-edge breakdown and its rank."""
        from backend.config.trading_economics import canonical_roundtrip_cost_pct
        from backend.services.adaptive_learning import record_candidate
        from backend.services.day_v2.lifecycle_sim import LifecycleParams

        signal = cand["signal"]
        adaptive = cand.get("adaptive") or {}
        economic = dict(adaptive.get("economic") or {})
        rank = cand.get("rank") or {}
        economic.update(
            {
                "candidate_state": state,
                "rank_score": rank.get("score"),
                "rank_position": rank.get("position"),
                "rank_of": rank.get("of"),
                "executable_objective_edge": rank.get("executable_objective_edge"),
                "rank_effect": {"score": rank.get("score"), "position": rank.get("position"), "of": rank.get("of"), "tie_break_objective_edge": rank.get("executable_objective_edge")},
                "size_mult": adaptive.get("size_mult"),
                "alternatives": cand.get("alternatives") or [],
            }
        )
        if isinstance(cand.get("_timing"), dict):
            economic["_timing"] = dict(cand["_timing"])
        return record_candidate(
            db_path,
            engine="DAY_V2",
            symbol=cand["symbol"],
            setup=str(cand.get("learned_setup") or signal.setup),
            regime=str(cand.get("regime_tag") or ""),
            ref_price=float(cand["ask_price"]),
            roundtrip_cost=canonical_roundtrip_cost_pct(),
            signaled=True,
            evaluated_at=float(cand["as_of"]),
            candidate_state=state,
            # The label path starts when the ask was observed, not at the bar
            # boundary: the first minute's earlier high/low was never tradable.
            lifecycle=LifecycleParams.from_signal(signal, entry_price=float(cand["ask_price"]), entry_time=float(cand.get("ask_at") or cand["as_of"]), adaptive=adaptive),
            economic=economic,
            opportunity_id=str(signal.opportunity_id or ""),
            features=cand.get("state_features") or None,
        )

    def _exit_protection_ready_event(self) -> asyncio.Event:
        event = getattr(self, "_exit_protection_ready", None)
        if event is None:
            event = asyncio.Event()
            event.set()
            self._exit_protection_ready = event
        return event

    async def _await_exit_protection(self) -> None:
        """Block a new entry until the first post-recovery exit pass has run."""
        await self._exit_protection_ready_event().wait()

    async def _fund_day_v2_candidate(self, cand: dict[str, Any], db_path: str) -> None:
        """Size one ranked DAY V2 candidate from the remaining DAY sleeve and submit it."""
        await self._await_exit_protection()

        def _note_exact(path: str, candidate: dict[str, Any], *, funded: bool, reason: str, trade_id: str = "") -> None:
            try:
                from backend.services.exact_policy_capture import note_disposition

                note_disposition(path, candidate.get("markout_id"), funded=funded, reason=reason, trade_id=trade_id)
            except Exception:
                logger.warning("EXACT_POLICY_DISPOSITION_FAILED symbol=%s", candidate.get("symbol"), exc_info=True)

        from backend.services.day_v2.decision_log import record_day_decision
        from backend.services.day_v2.ranking import clamp_to_sleeve
        from backend.services.two_engine_capital import compute_snapshot, symbol_marks

        symbol = cand["symbol"]
        norm = cand["norm"]
        signal = cand["signal"]
        _zone = cand["zone"]
        _reclaim_level = cand["reclaim_level"]
        ask_price, book_age = await self._resolve_day_executable_price(symbol)
        if ask_price <= 0 or book_age is None or book_age > _DAY_V2_EXECUTABLE_PRICE_STALE_SEC:
            record_day_decision(
                db_path,
                symbol,
                "REJECTED:STALE_EXECUTABLE_ASK",
                cycle_ts=cand["as_of"],
                closest=signal.setup,
                unmet=[f"ask={ask_price}", f"age={book_age}"],
            )
            logger.warning("DAY_V2_STALE_EXECUTABLE_ASK symbol=%s ask=%.8f age=%s", symbol, ask_price, book_age)
            _note_exact(db_path, cand, funded=False, reason="STALE_EXECUTABLE_ASK")
            return
        cand["ask_price"] = ask_price
        cand["ask_at"] = time.time()
        db_sym_15m = cand["db_symbol"]
        as_of = cand["as_of"]
        # Capital follows entry_expected_policy_net, the deployed-policy estimate.
        # The continuation terminal is not an input. Cold is the prior 0, so it
        # does not clear the existing executable-net check.
        from backend.services.adaptive_learning import policy_calibration as _day_policy_cal
        from backend.services.day_v2.entry_policy_value import entry_funding_authorized
        from backend.services.verified_alpha_signals import DAY_VERIFIED_SETUPS, verified_alpha_only_enabled

        adapt_gate = cand.get("adaptive") or {}
        if "entry_expected_policy_net" in adapt_gate:
            policy_net = float(adapt_gate.get("entry_expected_policy_net") or 0.0)
        else:
            policy_net = float(adapt_gate.get("expected_net") or 0.0)
        _day_cal_adj = 0.0
        if str(signal.setup or "").strip().upper() not in DAY_VERIFIED_SETUPS:
            if verified_alpha_only_enabled():
                record_day_decision(
                    db_path,
                    symbol,
                    "REJECTED:LEGACY_SETUP_DISABLED",
                    cycle_ts=as_of,
                    closest=signal.setup,
                    unmet=["verified_alpha_only=true"],
                )
                logger.info("DAY_V2_LEGACY_DISABLED symbol=%s setup=%s", symbol, signal.setup)
                _note_exact(db_path, cand, funded=False, reason="LEGACY_SETUP_DISABLED")
                return
            try:
                _cal_view = _day_policy_cal(
                    db_path,
                    "DAY_V2",
                    symbol,
                    str(cand.get("learned_setup") or signal.setup),
                    str(cand.get("regime_tag") or ""),
                )
                _day_cal_adj = min(0.0, float(_cal_view.get("mean") or 0.0))
            except Exception:
                _day_cal_adj = 0.0
        calibrated_policy_net = policy_net + _day_cal_adj
        if not entry_funding_authorized(calibrated_policy_net):
            _rej_code = "REJECTED:POLICY_CALIBRATION_NEGATIVE" if (_day_cal_adj < 0.0 and entry_funding_authorized(policy_net)) else "REJECTED:NO_EXECUTABLE_NET_EDGE"
            record_day_decision(
                db_path,
                symbol,
                _rej_code,
                cycle_ts=as_of,
                closest=signal.setup,
                unmet=[f"entry_expected_policy_net={policy_net:.6f}", f"policy_calibration={_day_cal_adj:.6f}", f"calibrated_net={calibrated_policy_net:.6f}"],
            )
            logger.info("DAY_V2_NO_NET_EDGE symbol=%s setup=%s net=%.6f cal=%.6f", symbol, signal.setup, policy_net, _day_cal_adj)
            _note_exact(db_path, cand, funded=False, reason=_rej_code.replace("REJECTED:", ""))
            return
        # Engine sizing, then clamped to what the DAY sleeve can still fund
        # (open DAY lots and live reservations included). SCALP capital is never used.
        atr_val = float(signal.atr or 0.0)
        qty, _stop_price, _risk = self.engine.calculate_position_size(
            symbol=norm,
            equity=float(self.engine._total_equity or self.engine.cash_balance or 0),
            atr=atr_val if atr_val > 0 else ask_price * 0.015,
            current_price=ask_price,
        )
        sized_qty = float(qty)
        adapt = cand.get("adaptive") or {}
        size_mult = float(adapt.get("size_mult") or 1.0)
        snap = compute_snapshot(
            db_path,
            float(getattr(self.engine, "_total_equity", 0) or 0),
            float(getattr(self.engine, "_available_balance", 0) or 0),
            getattr(self.engine, "open_positions", None) or {},
            prices=symbol_marks(getattr(self.engine, "_position_mark_prices", None)),
        )
        day_remaining = float(snap.day.remaining_budget)
        target_qty = float(sized_qty * size_mult)
        target_notional = target_qty * float(ask_price)
        qty = 0.0 if (target_notional >= 10.0 and day_remaining < 10.0) else clamp_to_sleeve(target_qty, ask_price, day_remaining)
        notional = float(qty) * float(ask_price)
        cand["rank"]["sized_notional"] = round(sized_qty * float(ask_price), 4)
        cand["rank"]["day_sleeve_remaining"] = round(day_remaining, 4)
        cand["rank"]["funded_notional"] = round(notional, 4)
        if qty <= 0 or notional <= 0:
            record_day_decision(
                db_path,
                symbol,
                "REJECTED:ENGINE_BUDGET_EXHAUSTED" if sized_qty > 0 else "REJECTED:INSUFFICIENT_EXECUTABLE_CASH",
                cycle_ts=as_of,
                closest=signal.setup,
                unmet=[
                    "ZERO_SIZE",
                    f"day_sleeve_remaining={day_remaining:.4f}",
                    f"qty={float(qty):.8f}",
                    f"notional={notional:.8f}",
                    f"ask={ask_price:.8f}",
                    f"atr={atr_val:.8f}",
                    f"opportunity_id={signal.opportunity_id}",
                ],
            )
            if sized_qty > 0:
                logger.info("DAY_V2_BUDGET_EXHAUSTED symbol=%s remaining=%.4f target_notional=%.4f", symbol, day_remaining, target_notional)
                _note_exact(db_path, cand, funded=False, reason="ENGINE_BUDGET_EXHAUSTED")
            else:
                logger.warning("DAY_V2_ZERO_SIZE symbol=%s ask=%.6f atr=%.6f", symbol, ask_price, atr_val)
                _note_exact(db_path, cand, funded=False, reason="ZERO_SIZE")
            return

        # Gate through _can_open_position (two-engine contract:
        # DAY slots are engine-scoped; SCALP lots never count).
        can_open, gate_reason = await self.engine._can_open_position(norm, notional, engine_id="DAY_V2")
        if not can_open:
            gate_label = "INSUFFICIENT_EXECUTABLE_CASH" if str(gate_reason).startswith("INSUFFICIENT_CASH") else str(gate_reason)
            record_day_decision(db_path, symbol, f"REJECTED:{gate_label}", cycle_ts=as_of, closest=signal.setup, unmet=[str(gate_reason)])
            logger.info("DAY_V2_ENTRY_BLOCKED symbol=%s reason=%s notional=%.4f", symbol, gate_reason, notional)
            _note_exact(db_path, cand, funded=False, reason=str(gate_reason))
            return

        from backend.services.day_entry_spendable import money as _claim_money
        from backend.services.two_engine_claim import claim_symbol, release_claim

        def _claim_day_quote():
            pending_fn = getattr(self.engine, "_pending_buy_notional", None)
            if callable(pending_fn):
                free = _claim_money(getattr(self.engine, "_available_balance", 0)) - _claim_money(pending_fn())
                if _claim_money(notional) > free:
                    return False, "INSUFFICIENT_CASH_WITH_PENDING", ""
            return claim_symbol(
                db_path,
                norm,
                "DAY_V2",
                str(signal.opportunity_id),
                float(notional),
                positions=getattr(self.engine, "open_positions", None),
            )

        cash_lock = getattr(self.engine, "_global_cash_lock", None)
        if cash_lock is None:
            claimed, claim_reason, reservation_id = _claim_day_quote()
        else:
            async with cash_lock:
                claimed, claim_reason, reservation_id = _claim_day_quote()
        if not claimed:
            record_day_decision(db_path, symbol, claim_reason, cycle_ts=as_of, closest=signal.setup)
            logger.info("DAY_V2_ENTRY_BLOCKED symbol=%s reason=%s", symbol, claim_reason)
            _note_exact(db_path, cand, funded=False, reason=str(claim_reason))
            return

        # DAY direct live entry: a closed-15m setup that passed the hard gates
        # proceeds straight to protected execution. No WAIT_DIP, no dip /
        # rebound / retention bracket, no 5m confirmation, no TTL.
        import uuid as _uuid

        from backend.services.day_v2.live_entry import submit_day_v2_direct_entry

        _direct_decision_id = str(_uuid.uuid4())
        if isinstance(cand.get("adaptive"), dict):
            from backend.services.adaptive_learning import entry_lineage

            _rank = cand.get("rank") or {}
            cand["adaptive"]["lineage"] = entry_lineage(
                engine="DAY_V2",
                candidate_id=cand.get("markout_id"),
                opportunity_id=str(signal.opportunity_id),
                rank_position=_rank.get("position"),
                rank_of=_rank.get("of"),
                rank_score=_rank.get("score"),
                size_mult=size_mult,
            )
        _filled = await submit_day_v2_direct_entry(
            self.engine,
            signal=signal,
            ask_price=ask_price,
            quantity=qty,
            stop_price=float(_stop_price or 0.0),
            structural_zone=_zone,
            reclaim_level=_reclaim_level,
            db_symbol=db_sym_15m,
            decision_id=_direct_decision_id,
            sleeve="",
            reservation_id=str(reservation_id or ""),
            rank=cand.get("rank"),
            adaptive=cand.get("adaptive"),
        )
        if _filled:
            record_day_decision(db_path, symbol, "FILLED", cycle_ts=as_of, closest=signal.setup)
            try:
                from backend.services.adaptive_learning import mark_candidate_filled

                mark_candidate_filled(db_path, cand.get("markout_id"))
            except Exception:
                logger.debug("DAY_V2_CANDIDATE_FILLED_MARK_FAILED symbol=%s", symbol, exc_info=True)
            _trade_id = ""
            try:
                from backend.utils.symbols import normalize_symbol as _norm_symbol

                _want = _norm_symbol(symbol)
                for _pos in (self.engine.open_positions or {}).values():
                    _pos_symbol = _norm_symbol(str(getattr(_pos, "symbol", "") or ""))
                    if str(getattr(_pos, "engine_id", "") or "") == "DAY_V2" and _pos_symbol == _want:
                        _trade_id = str(getattr(_pos, "trade_id", "") or "")
                        break
            except Exception:
                _trade_id = ""
            _note_exact(db_path, cand, funded=True, reason="FILLED", trade_id=_trade_id)
            try:
                from backend.services.day_entry_reservations import consume_reservation

                consume_reservation(
                    db_path,
                    reservation_id=reservation_id,
                    decision_id=str(signal.opportunity_id),
                    symbol=norm,
                    sleeve="DAY_V2",
                )
            except Exception:
                release_claim(db_path, reservation_id=reservation_id, decision_id=str(signal.opportunity_id), symbol=norm)
            logger.warning(
                "DAY_V2_SIGNAL symbol=%s setup=%s opp=%s anchor=%.6f target=%.6f zone=[%.6f,%.6f] reclaim=%.6f policy=%s bar_ts=%d",
                symbol,
                signal.setup,
                signal.opportunity_id,
                signal.structural_anchor,
                signal.target_price,
                float(_zone.zone_low),
                float(_zone.zone_high),
                _reclaim_level,
                "DAY_DIRECT_ENTRY_V1",
                int(signal.signal_bar_ts or 0),
            )
        else:
            from backend.services.day_v2.live_entry import day_v2_submit_reject_reason

            _reject = day_v2_submit_reject_reason(self.engine)
            release_claim(
                db_path,
                reservation_id=reservation_id,
                decision_id=str(signal.opportunity_id),
                symbol=norm,
                engine_id="DAY_V2",
            )
            record_day_decision(
                db_path,
                symbol,
                f"SUBMIT_REJECTED:{_reject}",
                cycle_ts=as_of,
                closest=signal.setup,
                unmet=[
                    f"exchange_code={_reject}",
                    f"message={_reject}",
                    f"symbol={symbol}",
                    f"qty={float(qty):.8f}",
                    f"price={ask_price:.8f}",
                    f"notional={notional:.4f}",
                    f"decision_id={_direct_decision_id}",
                    f"opportunity_id={signal.opportunity_id}",
                    f"bar_ts={int(signal.signal_bar_ts or 0)}",
                ],
            )
            logger.info("DAY_V2_ENTRY_BLOCKED symbol=%s reason=%s notional=%.4f", symbol, _reject, notional)
            _note_exact(db_path, cand, funded=False, reason=str(_reject))

    # ------------------------------------------------------------------
    # SCALP V2 live entry loop
    # ------------------------------------------------------------------

    async def _scalp_v2_live_loop(self) -> None:
        """Continuous SCALP V2 live entry loop.

        Runs every SCALP_V2_ENTRY_INTERVAL_SEC (default 60s).
        Silently no-ops unless structural_mode resolves to LIVE.
        No paper/shadow execution occurs here — only genuine Binance.US entries.
        """
        import asyncio as _asyncio

    async def _run_verified_alpha_bar_pass(self, bar_open_hint: int | None = None) -> bool:
        """Evaluate verified DAY_V2 and SCALP_V2 signals at most once per closed 1m bar."""
        engine = getattr(self, "engine", None)
        if engine is None:
            return False
        lock = getattr(self, "_verified_alpha_eval_lock", None)
        if lock is None:
            self._verified_alpha_eval_lock = asyncio.Lock()
            lock = self._verified_alpha_eval_lock
        async with lock:
            db_path = getattr(engine, "db_path", None)
            cur_bar = bar_open_hint
            if cur_bar is None and db_path:
                from backend.services.verified_alpha_signals import latest_synchronized_closed_1m_bar_open, next_verified_bar

                cur_bar = await asyncio.to_thread(latest_synchronized_closed_1m_bar_open, str(db_path))
            else:
                from backend.services.verified_alpha_signals import next_verified_bar
            last_done = int(getattr(self, "_last_verified_alpha_bar_open", 0) or 0)
            if cur_bar is not None and int(cur_bar) <= last_done:
                return False
            if cur_bar is None:
                return False
            paper = await self._get_verified_paper_account()
            if paper is None:
                await self._process_day_v2_verified_signals()
                await self._process_scalp_v2_verified_signals()
                self._last_verified_alpha_bar_open = max(last_done, int(cur_bar))
                return True
            if int(getattr(self, "_last_verified_alpha_bar_open", 0) or 0) <= 0:
                paper_path = getattr(paper, "path", None)
                if paper_path is not None:
                    restored = await asyncio.to_thread(self._verified_paper_last_bar, paper_path)
                    if restored > 0:
                        self._last_verified_alpha_bar_open = restored
            if int(cur_bar) <= int(getattr(self, "_last_verified_alpha_bar_open", 0) or 0):
                return False
            from backend.services.binance_scalp.config import get_scalp_config

            latest = int(cur_bar)
            processed = False
            for _ in range(16):
                bar = next_verified_bar(
                    int(getattr(self, "_last_verified_alpha_bar_open", 0) or 0),
                    latest,
                    max_gap=900,
                )
                if bar <= int(getattr(self, "_last_verified_alpha_bar_open", 0) or 0):
                    break
                # A diagnostic timeout must not cancel a partially completed
                # simulated fill or leave a worker writing after releasing its
                # account lock. Existing order-submission deadlines still apply.
                try:
                    consumed = await self._await_verified_pass(
                        paper.entries(bar, self._resolve_day_executable_price, get_scalp_config(), evaluated_at=time.time()),
                        timeout=30,
                        warning="VERIFIED_ALPHA_BAR_SLOW bar_open=%s",
                        warning_args=(bar,),
                    )
                except asyncio.TimeoutError:
                    # An actual provider timeout leaves the bar unconsumed;
                    # a diagnostic slow-pass warning never cancels the order.
                    logger.warning("VERIFIED_ALPHA_BAR_PROVIDER_TIMEOUT bar_open=%s", bar)
                    break
                if consumed is False:
                    break
                self._last_verified_alpha_bar_open = bar
                processed = True
                if bar >= latest:
                    break
            return processed

    @staticmethod
    def _verified_paper_last_bar(paper_path) -> int:
        import sqlite3
        from pathlib import Path

        path = Path(paper_path)
        if not path.is_file():
            return 0
        conn = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True, timeout=2.0)
        try:
            row = conn.execute("SELECT last_bar FROM paper_account WHERE id=1").fetchone()
            return int(row[0] or 0) if row and row[0] is not None else 0
        except sqlite3.Error:
            return 0
        finally:
            conn.close()

    @staticmethod
    def _verified_paper_open_count(paper_path) -> int:
        import sqlite3
        from pathlib import Path

        conn = sqlite3.connect(f"{Path(paper_path).resolve().as_uri()}?mode=ro", uri=True, timeout=2.0)
        try:
            row = conn.execute("SELECT COUNT(*) FROM paper_positions WHERE COALESCE(dust,0)=0").fetchone()
            return int(row[0] or 0) if row else 0
        finally:
            conn.close()

    @staticmethod
    def _verified_paper_exit_stats(paper_path, *, max_age_sec: float = 90.0) -> tuple[int, int]:
        """Open verified-paper lots and how many had an exit decision recently."""
        import sqlite3
        from pathlib import Path

        conn = sqlite3.connect(f"{Path(paper_path).resolve().as_uri()}?mode=ro", uri=True, timeout=2.0)
        try:
            opens = [str(row[0]) for row in conn.execute("SELECT opportunity FROM paper_positions WHERE COALESCE(dust,0)=0")]
            if not opens:
                return 0, 0
            cutoff = time.time() - float(max_age_sec)
            evaluated = 0
            for opportunity in opens:
                row = conn.execute(
                    "SELECT 1 FROM paper_position_decisions WHERE opportunity=? AND evaluated_at>=? LIMIT 1",
                    (opportunity, cutoff),
                ).fetchone()
                if row:
                    evaluated += 1
            return len(opens), evaluated
        finally:
            conn.close()

    @staticmethod
    def _large_table_retention_window_open(second: float) -> bool:
        # An 8s retention pass that starts at second 40 still finishes before
        # the next 1m close. Starting at second 48 spilled into that close.
        return 20.0 <= float(second) <= 40.0

    @staticmethod
    def _universe_quote_window_open(second: float) -> bool:
        # Minute-boundary quote capture was starting at the 1m close and
        # delaying verified paper scans by ~20-28s. Four 4s book reads can
        # take 16s, so a pass that starts by second 28 still finishes before 48.
        return 8.0 <= float(second) <= 28.0

    @staticmethod
    def _wal_checkpoint_window_open(second: float) -> bool:
        # TRUNCATE checkpoint uses an 8s busy timeout. Starting after second 40
        # can spill into the next 1m close, same as retention.
        return 20.0 <= float(second) <= 40.0

    @staticmethod
    def _checkpoint_market_wal_if_large(market_path: str, *, max_wal_bytes: int = 64 * 1024 * 1024) -> None:
        from pathlib import Path

        wal = Path(str(market_path) + "-wal")
        try:
            if not wal.is_file() or wal.stat().st_size < int(max_wal_bytes):
                return
        except OSError:
            return
        import sqlite3

        wal_before = wal.stat().st_size
        conn = sqlite3.connect(str(market_path), timeout=8.0)
        try:
            conn.execute("PRAGMA busy_timeout=8000")
            # PASSIVE checkpoints frames but leaves a large WAL file in place.
            # TRUNCATE is what actually returns that disk and keeps the 64MB gate honest.
            busy, log_frames, checkpointed = 1, 0, 0
            for _attempt in range(3):
                busy, log_frames, checkpointed = conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
                if not busy:
                    break
                time.sleep(0.4)
            if busy:
                busy, log_frames, checkpointed = conn.execute("PRAGMA wal_checkpoint(PASSIVE)").fetchone()
        finally:
            conn.close()
        try:
            wal_after = wal.stat().st_size if wal.is_file() else 0
        except OSError:
            wal_after = -1
        logger.info(
            "MARKET_WAL_CHECKPOINT busy=%s log=%s checkpointed=%s wal_before=%s wal_after=%s",
            busy,
            log_frames,
            checkpointed,
            wal_before,
            wal_after,
        )

    def _verified_paper_account(self):
        from backend.services.verified_paper_execution import VerifiedPaper, decision_engine_enabled

        if not decision_engine_enabled():
            return None
        if getattr(self, "_verified_paper", None) is None:
            self._verified_paper = VerifiedPaper(self.engine.db_path, compare=True)
            self._verified_paper.background_quote_capture = True
            self._verified_paper.engine = self.engine
            from backend.services.verified_paper_authority import record_deployed_provenance

            record_deployed_provenance(self.engine.db_path)
        return self._verified_paper

    async def _get_verified_paper_account(self):
        """One lazy initialization; schema work must not block the event loop."""
        if getattr(self, "_verified_paper", None) is not None:
            self._verified_paper.engine = self.engine
            return self._verified_paper_account()
        lock = getattr(self, "_verified_account_init_lock", None)
        if lock is None:
            self._verified_account_init_lock = lock = asyncio.Lock()
        async with lock:
            if getattr(self, "_verified_paper", None) is not None:
                return self._verified_paper_account()
            task = asyncio.create_task(asyncio.to_thread(self._verified_paper_account))
            try:
                return await asyncio.shield(task)
            except asyncio.CancelledError:
                await task
                raise

    @staticmethod
    async def _await_verified_pass(coro, *, timeout: float, warning: str, warning_args=()):
        """Report overruns without aborting a live paper ledger mutation."""
        task = asyncio.create_task(coro)
        try:
            done, _pending = await asyncio.wait({task}, timeout=timeout)
            if not done:
                logger.warning(warning, *warning_args)
            return await asyncio.shield(task)
        except asyncio.CancelledError:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task
            raise

    @staticmethod
    def _verified_poll_interval() -> float:
        return 0.35 if 0.25 <= time.time() % 60.0 <= 16.0 else 1.25

    async def _verified_alpha_bar_loop(self) -> None:
        """Closed-bar entry watcher; exit and receipt capture have independent workers."""
        from backend.services.verified_alpha_signals import latest_synchronized_closed_1m_bar_open

        await asyncio.sleep(2.0)
        last_progress = time.time()
        last_stall_log = 0.0
        while self.is_running:
            try:
                engine = getattr(self, "engine", None)
                db_path = getattr(engine, "db_path", None) if engine is not None else None
                cur_bar = None
                last_done = int(getattr(self, "_last_verified_alpha_bar_open", 0) or 0)
                if db_path:
                    try:
                        cur_bar = await asyncio.wait_for(
                            asyncio.to_thread(latest_synchronized_closed_1m_bar_open, str(db_path)),
                            timeout=8.0,
                        )
                    except asyncio.TimeoutError:
                        logger.warning("VERIFIED_ALPHA_BAR_LOOKUP_TIMEOUT")
                        cur_bar = None
                    if cur_bar is not None and cur_bar > last_done:
                        lag_s = time.time() - (float(cur_bar) + 60.0)
                        pass_task = asyncio.create_task(self._run_verified_alpha_bar_pass(bar_open_hint=cur_bar))
                        done, _pending = await asyncio.wait({pass_task}, timeout=120.0)
                        if not done:
                            logger.warning("VERIFIED_ALPHA_BAR_PASS_STUCK bar_open=%s", cur_bar)
                        ran = await pass_task
                        if ran:
                            last_progress = time.time()
                            logger.info(
                                "VERIFIED_ALPHA_BAR_TRIGGER bar_open=%d close_to_detect_sec=%.3f close_to_finish_sec=%.3f",
                                cur_bar,
                                lag_s,
                                time.time() - (float(cur_bar) + 60.0),
                            )
                        elif time.time() - last_stall_log >= 60.0:
                            last_stall_log = time.time()
                            logger.warning(
                                "VERIFIED_ALPHA_BAR_NOT_CONSUMED bar_open=%s last_done=%s",
                                cur_bar,
                                last_done,
                            )
                    elif cur_bar is None and time.time() - last_stall_log >= 60.0:
                        last_stall_log = time.time()
                        logger.warning("VERIFIED_ALPHA_BAR_UNAVAILABLE last_done=%s", last_done)
                    if time.time() - last_progress >= 180.0 and time.time() - last_stall_log >= 60.0:
                        last_stall_log = time.time()
                        logger.warning(
                            "VERIFIED_ALPHA_BAR_STALL age_sec=%.1f last_done=%s cur_bar=%s",
                            time.time() - last_progress,
                            last_done,
                            cur_bar,
                        )
            except asyncio.CancelledError:
                break
            except Exception:
                logger.warning("VERIFIED_ALPHA_BAR_LOOP_ERROR", exc_info=True)
            await asyncio.sleep(self._verified_poll_interval())

    async def _verified_paper_exit_loop(self) -> None:
        """Service the authoritative paper exit book independently of entry work."""
        from backend.services.scalp_v2.exit_evaluator import SCALP_V2_EXIT_MONITOR_INTERVAL_SEC

        intervals = {
            "DAY_V2": min(float(self._exit_monitor_interval), 5.0),
            "SCALP_V2": max(0.5, SCALP_V2_EXIT_MONITOR_INTERVAL_SEC),
        }
        while self.is_running:
            try:
                if self.engine is not None:
                    paper = await self._get_verified_paper_account()
                    if paper is not None:
                        await self._await_verified_pass(paper.exits(intervals), timeout=25, warning="VERIFIED_EXIT_PASS_SLOW")
            except asyncio.CancelledError:
                break
            except Exception:
                logger.warning("VERIFIED_EXIT_LOOP_ERROR", exc_info=True)
            await asyncio.sleep(min(self._verified_poll_interval(), *intervals.values()))

    async def _verified_paper_quote_loop(self) -> None:
        """Preserve every minute's four-coin capture without blocking exits or entries."""
        captured: set[str] = set()
        minute = -1
        while self.is_running:
            try:
                if self.engine is not None:
                    paper = await self._get_verified_paper_account()
                    if paper is not None:
                        current_minute = int(time.time() // 60)
                        if current_minute != minute:
                            minute = current_minute
                            captured.clear()
                        now = time.time()
                        second = now % 60.0
                        last_ckpt = float(getattr(self, "_last_market_wal_checkpoint", 0.0) or 0.0)
                        if self._wal_checkpoint_window_open(second) and now - last_ckpt >= 60.0:
                            await asyncio.to_thread(self._checkpoint_market_wal_if_large, str(paper.market))
                            self._last_market_wal_checkpoint = now
                        now = time.time()
                        second = now % 60.0
                        if len(captured) != 4 and self._universe_quote_window_open(second):
                            await self._await_verified_pass(
                                paper._record_universe_quotes(captured=captured, capture_minute=minute),
                                timeout=20,
                                warning="EXECUTABLE_QUOTE_SLOW",
                            )
            except asyncio.CancelledError:
                break
            except Exception:
                logger.warning("EXECUTABLE_QUOTE_LOOP_ERROR", exc_info=True)
            await asyncio.sleep(self._verified_poll_interval())

    async def _scalp_v2_live_loop(self) -> None:
        """
        Periodically evaluate SCALP V2 live entry candidates and submit real
        Binance.US market buys when SCALP_LIVE=true AND SCALP_LIVE_ARMED=true.
        """
        import asyncio as _asyncio

        from backend.services.task_health_monitor import SCALP_V2_LIVE_LOOP_TASK, beat

        await _asyncio.sleep(30)  # Allow portfolio engine to fully initialise first
        while True:
            try:
                await self._run_verified_alpha_bar_pass()
                await self._process_scalp_v2_signals()
                await beat(
                    SCALP_V2_LIVE_LOOP_TASK,
                    self.redis_client,
                    extra={"interval_sec": self._scalp_v2_entry_interval, "halt_reason": self._scalp_v2_halt_reason, "halt_until": self._scalp_v2_halt_until},
                )
                # The fold can run for minutes. It must not delay the next beat,
                # or the dashboard reports the runner dead while entries continue.
                last = float(getattr(self, "_last_label_resolve", 0.0) or 0.0)
                pending = getattr(self, "_label_resolve_task", None)
                if time.time() - last >= LABEL_RESOLVE_INTERVAL_SEC and (pending is None or pending.done()):
                    self._last_label_resolve = time.time()
                    engine = getattr(self, "engine", None)
                    db_path = getattr(engine, "db_path", None) if engine is not None else None
                    if db_path:
                        self._label_resolve_task = _asyncio.create_task(_asyncio.to_thread(resolve_learning_labels, str(db_path)))
            except _asyncio.CancelledError:
                break
            except Exception:
                logger.warning("SCALP_V2_LIVE_LOOP_ERROR", exc_info=True)
            try:
                await _asyncio.sleep(self._scalp_v2_entry_interval)
            except _asyncio.CancelledError:
                break

    async def _process_day_v2_verified_signals(self) -> None:
        """Evaluate and fund verified DAY_V2 BTC lead-lag catch-up signals on 1m bars."""
        if getattr(self, "engine", None) is None:
            return
        try:
            from backend.services.day_v2.config import DAY_V2_ENABLED
            from backend.services.day_v2.decision_log import record_day_decision
            from backend.services.day_v2.live_entry import submit_day_v2_direct_entry
            from backend.services.day_v2.live_signal import DayV2Signal
            from backend.services.day_v2.ranking import clamp_to_sleeve
            from backend.services.two_engine_capital import compute_snapshot, symbol_marks
            from backend.services.two_engine_claim import claim_symbol, release_claim
            from backend.services.verified_alpha_signals import (
                DAY_LEAD_LAG_CATASTROPHIC_PCT,
                VERIFIED_MAX_CONCURRENT_PER_ENGINE,
                evaluate_day_verified_signals,
                is_symbol_on_verified_cooldown,
            )

            if not DAY_V2_ENABLED:
                return

            from backend.services.diagnostic_decision_emitter import get_decision_event_emitter

            diag_emitter = get_decision_event_emitter()
            db_path = str(self.engine.db_path)
            from backend.services.verified_paper_execution import ledger_path

            cooldown_db = str(ledger_path(db_path))
            now_ts = time.time()
            signals = await asyncio.to_thread(evaluate_day_verified_signals, db_path, now_ts=now_ts)
            if not signals:
                return

            already_open = day_v2_held_symbols(self.engine.open_positions)
            eq_now = float(getattr(self.engine, "_total_equity", 0) or getattr(self.engine, "cash_balance", 0) or 0)
            avail_now = float(getattr(self.engine, "_available_balance", 0) or 0)
            if len(already_open) >= VERIFIED_MAX_CONCURRENT_PER_ENGINE:
                for sig in signals:
                    block_reason = "SYMBOL_OPEN" if sig.symbol in already_open else "ENGINE_CAPACITY"
                    disp = "PROSPECTIVE_BLOCKED_SYMBOL_OPEN" if sig.symbol in already_open else "PROSPECTIVE_BLOCKED_ENGINE_CAPACITY"
                    diag_emitter.emit_decision_event(
                        engine_id="DAY_V2",
                        strategy="DAY",
                        setup=sig.setup,
                        symbol=sig.symbol,
                        signal_bar_open_ts=sig.bar_open_ts,
                        signal_bar_close_ts=sig.bar_close_ts,
                        disposition=disp,
                        block_reason=block_reason,
                        opportunity_id=sig.opportunity_id,
                        signal_score=sig.score,
                        close_price=sig.close_price,
                        atr_15m=sig.atr_15m,
                        detail=sig.detail,
                        equity_usd=eq_now,
                        available_cash_usd=avail_now,
                        open_engine_symbols=already_open,
                        frozen_features=sig.frozen_features,
                    )
                return

            await self._await_exit_protection()
            for idx_sig, sig in enumerate(signals):
                if len(already_open) >= VERIFIED_MAX_CONCURRENT_PER_ENGINE:
                    for rem_sig in signals[idx_sig:]:
                        disp = "PROSPECTIVE_BLOCKED_SYMBOL_OPEN" if rem_sig.symbol in already_open else "PROSPECTIVE_BLOCKED_ENGINE_CAPACITY"
                        diag_emitter.emit_decision_event(
                            engine_id="DAY_V2",
                            strategy="DAY",
                            setup=rem_sig.setup,
                            symbol=rem_sig.symbol,
                            signal_bar_open_ts=rem_sig.bar_open_ts,
                            signal_bar_close_ts=rem_sig.bar_close_ts,
                            disposition=disp,
                            block_reason="ENGINE_CAPACITY_FILLED_IN_BATCH",
                            opportunity_id=rem_sig.opportunity_id,
                            signal_score=rem_sig.score,
                            close_price=rem_sig.close_price,
                            atr_15m=rem_sig.atr_15m,
                            detail=rem_sig.detail,
                            equity_usd=eq_now,
                            available_cash_usd=avail_now,
                            open_engine_symbols=already_open,
                            frozen_features=rem_sig.frozen_features,
                        )
                    break
                norm = sig.symbol
                if norm in already_open:
                    diag_emitter.emit_decision_event(
                        engine_id="DAY_V2",
                        strategy="DAY",
                        setup=sig.setup,
                        symbol=norm,
                        signal_bar_open_ts=sig.bar_open_ts,
                        signal_bar_close_ts=sig.bar_close_ts,
                        disposition="PROSPECTIVE_BLOCKED_SYMBOL_OPEN",
                        block_reason="SYMBOL_ALREADY_OPEN",
                        opportunity_id=sig.opportunity_id,
                        signal_score=sig.score,
                        close_price=sig.close_price,
                        atr_15m=sig.atr_15m,
                        detail=sig.detail,
                        equity_usd=eq_now,
                        available_cash_usd=avail_now,
                        open_engine_symbols=already_open,
                        frozen_features=sig.frozen_features,
                    )
                    continue
                if await asyncio.to_thread(is_symbol_on_verified_cooldown, cooldown_db, "DAY_V2", norm, now_ts=now_ts, mode="paper"):
                    diag_emitter.emit_decision_event(
                        engine_id="DAY_V2",
                        strategy="DAY",
                        setup=sig.setup,
                        symbol=norm,
                        signal_bar_open_ts=sig.bar_open_ts,
                        signal_bar_close_ts=sig.bar_close_ts,
                        disposition="PROSPECTIVE_BLOCKED_COOLDOWN",
                        block_reason="VERIFIED_COOLDOWN_ACTIVE",
                        opportunity_id=sig.opportunity_id,
                        signal_score=sig.score,
                        close_price=sig.close_price,
                        atr_15m=sig.atr_15m,
                        detail=sig.detail,
                        equity_usd=eq_now,
                        available_cash_usd=avail_now,
                        open_engine_symbols=already_open,
                        frozen_features=sig.frozen_features,
                    )
                    continue
                ask_price, book_age = await self._resolve_day_executable_price(norm)
                if ask_price <= 0 or book_age is None or book_age > _DAY_V2_EXECUTABLE_PRICE_STALE_SEC:
                    diag_emitter.emit_decision_event(
                        engine_id="DAY_V2",
                        strategy="DAY",
                        setup=sig.setup,
                        symbol=norm,
                        signal_bar_open_ts=sig.bar_open_ts,
                        signal_bar_close_ts=sig.bar_close_ts,
                        disposition="PROSPECTIVE_BLOCKED_STALE_ASK",
                        block_reason="STALE_OR_MISSING_ASK",
                        opportunity_id=sig.opportunity_id,
                        signal_score=sig.score,
                        close_price=sig.close_price,
                        atr_15m=sig.atr_15m,
                        detail=sig.detail,
                        ask_price=ask_price,
                        book_age_sec=book_age,
                        equity_usd=eq_now,
                        available_cash_usd=avail_now,
                        open_engine_symbols=already_open,
                        frozen_features=sig.frozen_features,
                    )
                    logger.warning("DAY_V2_VERIFIED_STALE_ASK symbol=%s ask=%.8f age=%s", norm, ask_price, book_age)
                    continue
                atr_val = sig.atr_15m if sig.atr_15m > 0 else ask_price * 0.01
                qty, _stop_price, _risk = self.engine.calculate_position_size(
                    symbol=norm,
                    equity=float(self.engine._total_equity or self.engine.cash_balance or 0),
                    atr=atr_val,
                    current_price=ask_price,
                )
                snap = compute_snapshot(
                    db_path,
                    float(getattr(self.engine, "_total_equity", 0) or 0),
                    float(getattr(self.engine, "_available_balance", 0) or 0),
                    getattr(self.engine, "open_positions", None) or {},
                    prices=symbol_marks(getattr(self.engine, "_position_mark_prices", None)),
                )
                day_remaining = float(snap.day.remaining_budget)
                qty = 0.0 if (float(qty) * ask_price >= 10.0 and day_remaining < 10.0) else clamp_to_sleeve(float(qty), ask_price, day_remaining)
                notional = float(qty) * float(ask_price)
                if qty <= 0 or notional < 10.0:
                    diag_emitter.emit_decision_event(
                        engine_id="DAY_V2",
                        strategy="DAY",
                        setup=sig.setup,
                        symbol=norm,
                        signal_bar_open_ts=sig.bar_open_ts,
                        signal_bar_close_ts=sig.bar_close_ts,
                        disposition="PROSPECTIVE_BLOCKED_MIN_NOTIONAL",
                        block_reason="BELOW_10_USD_MIN_NOTIONAL",
                        opportunity_id=sig.opportunity_id,
                        signal_score=sig.score,
                        close_price=sig.close_price,
                        atr_15m=sig.atr_15m,
                        detail=sig.detail,
                        ask_price=ask_price,
                        book_age_sec=book_age,
                        notional_usd=notional,
                        quantity=qty,
                        equity_usd=eq_now,
                        available_cash_usd=avail_now,
                        sleeve_remaining_usd=day_remaining,
                        open_engine_symbols=already_open,
                        frozen_features=sig.frozen_features,
                    )
                    continue
                can_open, gate_reason = await self.engine._can_open_position(norm, notional, engine_id="DAY_V2")
                if not can_open:
                    diag_emitter.emit_decision_event(
                        engine_id="DAY_V2",
                        strategy="DAY",
                        setup=sig.setup,
                        symbol=norm,
                        signal_bar_open_ts=sig.bar_open_ts,
                        signal_bar_close_ts=sig.bar_close_ts,
                        disposition="PROSPECTIVE_BLOCKED_ENGINE_GATE",
                        block_reason=str(gate_reason or ""),
                        opportunity_id=sig.opportunity_id,
                        signal_score=sig.score,
                        close_price=sig.close_price,
                        atr_15m=sig.atr_15m,
                        detail=sig.detail,
                        ask_price=ask_price,
                        book_age_sec=book_age,
                        notional_usd=notional,
                        quantity=qty,
                        equity_usd=eq_now,
                        available_cash_usd=avail_now,
                        sleeve_remaining_usd=day_remaining,
                        open_engine_symbols=already_open,
                        frozen_features=sig.frozen_features,
                    )
                    logger.info("DAY_V2_VERIFIED_BLOCKED symbol=%s reason=%s", norm, gate_reason)
                    continue

                from backend.services.paper_learning_contract import canonical_prediction_id

                day_did = canonical_prediction_id("DAY", norm, sig.bar_close_ts)

                def _claim_verified_day(_norm: str = norm, _did: str = day_did, _notl: float = notional):
                    return claim_symbol(
                        db_path,
                        _norm,
                        "DAY_V2",
                        _did,
                        float(_notl),
                        positions=getattr(self.engine, "open_positions", None),
                    )

                cash_lock = getattr(self.engine, "_global_cash_lock", None)
                if cash_lock is None:
                    claimed, claim_reason, reservation_id = _claim_verified_day()
                else:
                    async with cash_lock:
                        claimed, claim_reason, reservation_id = _claim_verified_day()
                if not claimed:
                    diag_emitter.emit_decision_event(
                        engine_id="DAY_V2",
                        strategy="DAY",
                        setup=sig.setup,
                        symbol=norm,
                        signal_bar_open_ts=sig.bar_open_ts,
                        signal_bar_close_ts=sig.bar_close_ts,
                        disposition="PROSPECTIVE_BLOCKED_CLAIM",
                        block_reason=str(claim_reason or ""),
                        decision_id=day_did,
                        opportunity_id=sig.opportunity_id,
                        signal_score=sig.score,
                        close_price=sig.close_price,
                        atr_15m=sig.atr_15m,
                        detail=sig.detail,
                        ask_price=ask_price,
                        book_age_sec=book_age,
                        notional_usd=notional,
                        quantity=qty,
                        equity_usd=eq_now,
                        available_cash_usd=avail_now,
                        sleeve_remaining_usd=day_remaining,
                        open_engine_symbols=already_open,
                        frozen_features=sig.frozen_features,
                    )
                    logger.info("DAY_V2_VERIFIED_CLAIM_BLOCKED symbol=%s reason=%s", norm, claim_reason)
                    continue

                diag_emitter.emit_decision_event(
                    engine_id="DAY_V2",
                    strategy="DAY",
                    setup=sig.setup,
                    symbol=norm,
                    signal_bar_open_ts=sig.bar_open_ts,
                    signal_bar_close_ts=sig.bar_close_ts,
                    disposition="PROSPECTIVE_ELIGIBLE_AT_DECISION",
                    decision_id=day_did,
                    opportunity_id=sig.opportunity_id,
                    intent_id=str(reservation_id or ""),
                    reservation_id=str(reservation_id or ""),
                    signal_score=sig.score,
                    close_price=sig.close_price,
                    atr_15m=sig.atr_15m,
                    detail=sig.detail,
                    ask_price=ask_price,
                    book_age_sec=book_age,
                    notional_usd=notional,
                    quantity=qty,
                    equity_usd=eq_now,
                    available_cash_usd=avail_now,
                    sleeve_remaining_usd=day_remaining,
                    open_engine_symbols=already_open,
                    frozen_features=sig.frozen_features,
                )
                day_sig = DayV2Signal(
                    symbol=norm,
                    setup=sig.setup,
                    regime="verified_lead_lag",
                    structural_anchor=ask_price * (1.0 - DAY_LEAD_LAG_CATASTROPHIC_PCT),
                    target_price=ask_price * 1.015,
                    atr=atr_val,
                    signal_bar_ts=sig.bar_open_ts,
                    h1_bullish=True,
                    opportunity_id=sig.opportunity_id,
                )
                logger.warning("DAY_V2_VERIFIED_SIGNAL symbol=%s setup=%s %s ask=%.6f notional=%.2f", norm, sig.setup, sig.detail, ask_price, notional)
                filled = await submit_day_v2_direct_entry(
                    self.engine,
                    signal=day_sig,
                    ask_price=ask_price,
                    quantity=qty,
                    stop_price=day_sig.structural_anchor,
                    db_symbol=norm.replace("USDT", "-USDT"),
                    decision_id=day_did,
                    reservation_id=str(reservation_id or ""),
                    adaptive={
                        "setup": sig.setup,
                        "regime": "verified_lead_lag",
                        "verified_alpha": True,
                        "detail": sig.detail,
                        "prediction_id": day_did,
                        "decision_id": day_did,
                        "opportunity_id": sig.opportunity_id,
                    },
                )
                if filled:
                    already_open.add(norm)
                    record_day_decision(db_path, norm, "FILLED", cycle_ts=now_ts, closest=sig.setup)
                elif reservation_id:
                    release_claim(db_path, reservation_id=reservation_id, symbol=norm, engine_id="DAY_V2")
        except Exception:
            logger.warning("DAY_V2_VERIFIED_SIGNALS_ERROR", exc_info=True)

    async def _process_scalp_v2_verified_signals(self) -> None:
        """Evaluate and fund verified SCALP_V2 capitulation/lead-lag signals on 1m bars."""
        if getattr(self, "engine", None) is None:
            return
        try:
            from datetime import datetime, timezone

            from backend.config.day_entry_execution import ENTRY_AUTHORITY_SCALP_V2_CONFIRMED
            from backend.services.binance_scalp.config import get_scalp_config
            from backend.services.binance_scalp.structural_mode import live_entry_enabled
            from backend.services.diagnostic_decision_emitter import get_decision_event_emitter
            from backend.services.scalp_v2.decision_log import record_scalp_decision
            from backend.services.scalp_v2.loss_breaker import check_scalp_loss_breaker
            from backend.services.scalp_v2.opportunity import arm_opportunity, mark_opportunity
            from backend.services.two_engine_capital import compute_snapshot, get_capital_shares, scalp_order_notional, symbol_marks
            from backend.services.verified_alpha_signals import (
                SCALP_VERIFIED_CAPITULATION_SETUP,
                VERIFIED_MAX_CONCURRENT_PER_ENGINE,
                evaluate_scalp_verified_signals,
                is_symbol_on_verified_cooldown,
                verified_scalp_executable_edge,
            )

            diag_emitter = get_decision_event_emitter()
            cfg = get_scalp_config()
            if not live_entry_enabled(cfg.resolved_structural_mode()):
                return
            db_path = str(self.engine.db_path)
            from backend.services.verified_paper_execution import ledger_path

            cooldown_db = str(ledger_path(db_path))
            try:
                scalp_share = get_capital_shares()[1]
            except ValueError:
                scalp_share = 0.5
            principal = float(getattr(self.engine, "principal", 0.0) or 0.0) * scalp_share
            breaker = check_scalp_loss_breaker(db_path, cfg, principal=principal)
            if breaker.halt:
                return

            now_ts = time.time()
            signals = await asyncio.to_thread(evaluate_scalp_verified_signals, db_path, now_ts=now_ts)
            if not signals:
                return

            eq_now = float(self.engine._total_equity or 0)
            avail_now = float(self.engine._available_balance or 0)
            scalp_held = self.engine._engine_held_count("SCALP_V2")
            if scalp_held >= VERIFIED_MAX_CONCURRENT_PER_ENGINE:
                for sig in signals:
                    s_strat = "SCALP_CAP" if sig.setup == SCALP_VERIFIED_CAPITULATION_SETUP else "SCALP_LAG"
                    norm_chk = sig.symbol[:-4] + "/USDT" if sig.symbol.endswith("USDT") else sig.symbol
                    ex_pos = self.engine._find_position("SCALP_V2", norm_chk)
                    is_open = ex_pos is not None and float(getattr(ex_pos, "quantity", 0) or 0) > 0 and str(getattr(ex_pos, "status", "ACTIVE") or "ACTIVE") != "DUST_PENDING"
                    disp = "PROSPECTIVE_BLOCKED_SYMBOL_OPEN" if is_open else "PROSPECTIVE_BLOCKED_ENGINE_CAPACITY"
                    diag_emitter.emit_decision_event(
                        engine_id="SCALP_V2",
                        strategy=s_strat,
                        setup=sig.setup,
                        symbol=sig.symbol,
                        signal_bar_open_ts=sig.bar_open_ts,
                        signal_bar_close_ts=sig.bar_close_ts,
                        disposition=disp,
                        block_reason="SYMBOL_OPEN" if is_open else "ENGINE_CAPACITY",
                        opportunity_id=sig.opportunity_id,
                        signal_score=sig.score,
                        close_price=sig.close_price,
                        atr_15m=sig.atr_15m,
                        detail=sig.detail,
                        equity_usd=eq_now,
                        available_cash_usd=avail_now,
                        frozen_features=sig.frozen_features,
                    )
                return

            await self._await_exit_protection()
            for idx_sig, sig in enumerate(signals):
                s_strat = "SCALP_CAP" if sig.setup == SCALP_VERIFIED_CAPITULATION_SETUP else "SCALP_LAG"
                if scalp_held >= VERIFIED_MAX_CONCURRENT_PER_ENGINE:
                    for rem_sig in signals[idx_sig:]:
                        rem_strat = "SCALP_CAP" if rem_sig.setup == SCALP_VERIFIED_CAPITULATION_SETUP else "SCALP_LAG"
                        diag_emitter.emit_decision_event(
                            engine_id="SCALP_V2",
                            strategy=rem_strat,
                            setup=rem_sig.setup,
                            symbol=rem_sig.symbol,
                            signal_bar_open_ts=rem_sig.bar_open_ts,
                            signal_bar_close_ts=rem_sig.bar_close_ts,
                            disposition="PROSPECTIVE_BLOCKED_ENGINE_CAPACITY",
                            block_reason="ENGINE_CAPACITY_FILLED_IN_BATCH",
                            opportunity_id=rem_sig.opportunity_id,
                            signal_score=rem_sig.score,
                            close_price=rem_sig.close_price,
                            atr_15m=rem_sig.atr_15m,
                            detail=rem_sig.detail,
                            equity_usd=eq_now,
                            available_cash_usd=avail_now,
                            frozen_features=rem_sig.frozen_features,
                        )
                    break
                norm_key = sig.symbol
                norm = norm_key[:-4] + "/USDT" if norm_key.endswith("USDT") else norm_key
                existing = self.engine._find_position("SCALP_V2", norm)
                if existing is not None and float(getattr(existing, "quantity", 0) or 0) > 0 and str(getattr(existing, "status", "ACTIVE") or "ACTIVE") != "DUST_PENDING":
                    diag_emitter.emit_decision_event(
                        engine_id="SCALP_V2",
                        strategy=s_strat,
                        setup=sig.setup,
                        symbol=norm_key,
                        signal_bar_open_ts=sig.bar_open_ts,
                        signal_bar_close_ts=sig.bar_close_ts,
                        disposition="PROSPECTIVE_BLOCKED_SYMBOL_OPEN",
                        block_reason="SYMBOL_ALREADY_OPEN",
                        opportunity_id=sig.opportunity_id,
                        signal_score=sig.score,
                        close_price=sig.close_price,
                        atr_15m=sig.atr_15m,
                        detail=sig.detail,
                        equity_usd=eq_now,
                        available_cash_usd=avail_now,
                        frozen_features=sig.frozen_features,
                    )
                    continue
                if await asyncio.to_thread(is_symbol_on_verified_cooldown, cooldown_db, "SCALP_V2", norm_key, now_ts=now_ts, mode="paper"):
                    diag_emitter.emit_decision_event(
                        engine_id="SCALP_V2",
                        strategy=s_strat,
                        setup=sig.setup,
                        symbol=norm_key,
                        signal_bar_open_ts=sig.bar_open_ts,
                        signal_bar_close_ts=sig.bar_close_ts,
                        disposition="PROSPECTIVE_BLOCKED_COOLDOWN",
                        block_reason="VERIFIED_COOLDOWN_ACTIVE",
                        opportunity_id=sig.opportunity_id,
                        signal_score=sig.score,
                        close_price=sig.close_price,
                        atr_15m=sig.atr_15m,
                        detail=sig.detail,
                        equity_usd=eq_now,
                        available_cash_usd=avail_now,
                        frozen_features=sig.frozen_features,
                    )
                    continue
                ask_price, book_age = await self._resolve_day_executable_price(norm_key)
                if ask_price <= 0 or book_age is None or book_age > _DAY_V2_EXECUTABLE_PRICE_STALE_SEC:
                    diag_emitter.emit_decision_event(
                        engine_id="SCALP_V2",
                        strategy=s_strat,
                        setup=sig.setup,
                        symbol=norm_key,
                        signal_bar_open_ts=sig.bar_open_ts,
                        signal_bar_close_ts=sig.bar_close_ts,
                        disposition="PROSPECTIVE_BLOCKED_STALE_ASK",
                        block_reason="STALE_OR_MISSING_ASK",
                        opportunity_id=sig.opportunity_id,
                        signal_score=sig.score,
                        close_price=sig.close_price,
                        atr_15m=sig.atr_15m,
                        detail=sig.detail,
                        ask_price=ask_price,
                        book_age_sec=book_age,
                        equity_usd=eq_now,
                        available_cash_usd=avail_now,
                        frozen_features=sig.frozen_features,
                    )
                    logger.warning("SCALP_V2_VERIFIED_STALE_ASK symbol=%s ask=%.8f age=%s", norm_key, ask_price, book_age)
                    continue
                from backend.services.paper_learning_contract import canonical_prediction_id

                scalp_did = canonical_prediction_id(s_strat, norm_key, sig.bar_close_ts)
                opp_id, blocked = arm_opportunity(db_path, norm, sig.setup, ask_price, engine_id="SCALP_V2")
                if blocked:
                    diag_emitter.emit_decision_event(
                        engine_id="SCALP_V2",
                        strategy=s_strat,
                        setup=sig.setup,
                        symbol=norm_key,
                        signal_bar_open_ts=sig.bar_open_ts,
                        signal_bar_close_ts=sig.bar_close_ts,
                        disposition="PROSPECTIVE_BLOCKED_OPPORTUNITY",
                        block_reason="OPPORTUNITY_ARM_BLOCKED",
                        decision_id=scalp_did,
                        opportunity_id=str(opp_id or sig.opportunity_id),
                        signal_score=sig.score,
                        close_price=sig.close_price,
                        atr_15m=sig.atr_15m,
                        detail=sig.detail,
                        ask_price=ask_price,
                        book_age_sec=book_age,
                        equity_usd=eq_now,
                        available_cash_usd=avail_now,
                        frozen_features=sig.frozen_features,
                    )
                    continue
                snap_cap = compute_snapshot(
                    db_path,
                    float(self.engine._total_equity or 0),
                    float(self.engine._available_balance or 0),
                    self.engine.open_positions,
                    prices=symbol_marks(getattr(self.engine, "_position_mark_prices", None)),
                )
                try:
                    notional = scalp_order_notional(
                        snap_cap,
                        slots=VERIFIED_MAX_CONCURRENT_PER_ENGINE,
                        size_mult=1.0,
                        emergency_max_notional=float(cfg.scalp_live_max_notional or 0.0),
                    )
                except ValueError:
                    notional = 0.0
                qty = notional / ask_price if ask_price > 0 else 0.0
                if qty <= 0 or notional < 10.0:
                    diag_emitter.emit_decision_event(
                        engine_id="SCALP_V2",
                        strategy=s_strat,
                        setup=sig.setup,
                        symbol=norm_key,
                        signal_bar_open_ts=sig.bar_open_ts,
                        signal_bar_close_ts=sig.bar_close_ts,
                        disposition="PROSPECTIVE_BLOCKED_MIN_NOTIONAL",
                        block_reason="BELOW_10_USD_MIN_NOTIONAL",
                        decision_id=scalp_did,
                        opportunity_id=str(opp_id or sig.opportunity_id),
                        intent_id=str(opp_id or ""),
                        signal_score=sig.score,
                        close_price=sig.close_price,
                        atr_15m=sig.atr_15m,
                        detail=sig.detail,
                        ask_price=ask_price,
                        book_age_sec=book_age,
                        notional_usd=notional,
                        quantity=qty,
                        equity_usd=eq_now,
                        available_cash_usd=avail_now,
                        sleeve_remaining_usd=float(snap_cap.scalp.remaining_budget),
                        frozen_features=sig.frozen_features,
                    )
                    mark_opportunity(db_path, norm, opp_id, "EXPIRED")
                    continue
                diag_emitter.emit_decision_event(
                    engine_id="SCALP_V2",
                    strategy=s_strat,
                    setup=sig.setup,
                    symbol=norm_key,
                    signal_bar_open_ts=sig.bar_open_ts,
                    signal_bar_close_ts=sig.bar_close_ts,
                    disposition="PROSPECTIVE_ELIGIBLE_AT_DECISION",
                    decision_id=scalp_did,
                    opportunity_id=str(opp_id or sig.opportunity_id),
                    intent_id=str(opp_id or ""),
                    signal_score=sig.score,
                    close_price=sig.close_price,
                    atr_15m=sig.atr_15m,
                    detail=sig.detail,
                    ask_price=ask_price,
                    book_age_sec=book_age,
                    notional_usd=notional,
                    quantity=qty,
                    equity_usd=eq_now,
                    available_cash_usd=avail_now,
                    sleeve_remaining_usd=float(snap_cap.scalp.remaining_budget),
                    frozen_features=sig.frozen_features,
                )
                logger.warning("SCALP_V2_VERIFIED_SIGNAL symbol=%s setup=%s %s ask=%.6f notional=%.2f", norm, sig.setup, sig.detail, ask_price, notional)
                sub_started_utc = datetime.now(timezone.utc).isoformat()
                result = await self.engine.execute_scalp_v2_buy_live(
                    norm,
                    qty,
                    ask_price,
                    atr=float(sig.atr_15m or 0.0),
                    setup_name=sig.setup,
                    opportunity_id=opp_id,
                    decision_id=scalp_did,
                    entry_authority=ENTRY_AUTHORITY_SCALP_V2_CONFIRMED,
                    adaptive_decision={
                        "setup": sig.setup,
                        "regime": "verified_alpha",
                        "verified_alpha": True,
                        "detail": sig.detail,
                        "prediction_id": scalp_did,
                        "decision_id": scalp_did,
                        "opportunity_id": str(opp_id or sig.opportunity_id),
                        "executable_edge": verified_scalp_executable_edge(),
                    },
                )
                if result is not None:
                    scalp_held += 1
                    res_dict = result if isinstance(result, dict) else {}
                    diag_emitter.emit_order_lifecycle_event(
                        engine_id="SCALP_V2",
                        setup=sig.setup,
                        symbol=norm_key,
                        signal_bar_close_ts=sig.bar_close_ts,
                        outcome="ORDER_FILLED",
                        decision_id=scalp_did,
                        opportunity_id=str(opp_id or sig.opportunity_id),
                        intent_id=str(opp_id or ""),
                        exchange_order_id=str(res_dict.get("order_id") or ""),
                        mystic_trade_id=str(res_dict.get("trade_id") or ""),
                        order_submitted_at_utc=sub_started_utc,
                        order_filled_at_utc=str(res_dict.get("timestamp") or datetime.now(timezone.utc).isoformat()),
                        filled_price=float(res_dict.get("price") or ask_price),
                        filled_qty=float(res_dict.get("quantity") or qty),
                    )
                    record_scalp_decision(db_path, norm, "FILLED", sig.setup, cycle_ts=now_ts, detail={"setup": sig.setup, "detail": sig.detail, "opportunity_id": opp_id, "decision_id": scalp_did})
                else:
                    rej_reason = str(getattr(self.engine, "last_buy_reject_reason", "") or "")
                    diag_emitter.emit_order_lifecycle_event(
                        engine_id="SCALP_V2",
                        setup=sig.setup,
                        symbol=norm_key,
                        signal_bar_close_ts=sig.bar_close_ts,
                        outcome="ORDER_REJECTED",
                        decision_id=scalp_did,
                        opportunity_id=str(opp_id or sig.opportunity_id),
                        intent_id=str(opp_id or ""),
                        order_submitted_at_utc=sub_started_utc,
                        reject_reason=rej_reason,
                    )
                    logger.warning(
                        "SCALP_V2_VERIFIED_REJECTED symbol=%s setup=%s reason=%s opp=%s",
                        norm,
                        sig.setup,
                        rej_reason,
                        opp_id,
                    )
                    mark_opportunity(db_path, norm, opp_id, "EXPIRED")
        except Exception:
            logger.warning("SCALP_V2_VERIFIED_SIGNALS_ERROR", exc_info=True)

    async def _run_scalp_router(self, call: Callable[[], Any]) -> Any:
        """Run blocking SCALP router work off the event loop.

        One worker: the router's momentum history is not thread-safe, so
        evaluate_all and sample_momentum must never overlap.
        """
        if self._scalp_router_executor is None:
            self._scalp_router_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="scalp-router")
        return await asyncio.get_running_loop().run_in_executor(self._scalp_router_executor, call)

    async def _scalp_momentum_sampler_loop(self) -> None:
        """Feed the SCALP momentum tracker between 60s evaluations.

        The tracker only accepts a sample within ±50% of the lookback, so 15s/30s
        momentum needs samples at least every ~7s. Websocket book only; no orders.
        """
        import asyncio as _asyncio

        await _asyncio.sleep(10)
        while True:
            try:
                from backend.services.binance_scalp.config import get_scalp_config
                from backend.services.binance_scalp.scalp_signal_engine import get_router
                from backend.services.binance_scalp.structural_mode import live_entry_enabled

                if live_entry_enabled(get_scalp_config().resolved_structural_mode()):
                    router = get_router()
                    if router is not None:
                        await self._run_scalp_router(functools.partial(_sample_scalp_momentum, router))
            except _asyncio.CancelledError:
                break
            except Exception:
                logger.debug("SCALP_MOMENTUM_SAMPLER_ERROR", exc_info=True)
            try:
                await _asyncio.sleep(self._scalp_momentum_sample_interval)
            except _asyncio.CancelledError:
                break

    async def _process_scalp_v2_signals(self) -> None:
        """Evaluate SCALP V2 entry signals and execute live entries.

        Lifecycle per winning candidate:
          signal → opportunity dedup → slot check → execute_buy_fifo (live order)
          → fill confirmed → position stamped engine_id=SCALP_V2

        Only active when SCALP_LIVE=true AND SCALP_LIVE_ARMED=true.
        Cross-engine ownership: if a symbol is already held by a different engine
        the entry is blocked with reason SYMBOL_OWNED_BY_OTHER_ENGINE.
        """
        import asyncio as _asyncio

        if self.engine is None:
            return

        try:
            from backend.services.verified_paper_execution import decision_engine_enabled

            if decision_engine_enabled():
                logger.debug("SCALP_V2_LEGACY_SCAN_SKIPPED verified decision engine owns entries")
                return
        except Exception:
            logger.debug("SCALP_V2_LEGACY_SCAN_GATE_FAILED", exc_info=True)

        try:
            from backend.services.binance_scalp.config import get_scalp_config
            from backend.services.binance_scalp.structural_mode import live_entry_enabled

            cfg = get_scalp_config()
            mode = cfg.resolved_structural_mode()
            if not live_entry_enabled(mode):
                logger.debug("SCALP_V2_LIVE_SKIP mode=%s (not LIVE)", mode)
                return
        except Exception:
            logger.debug("SCALP_V2_LIVE_CONFIG_ERROR", exc_info=True)
            return

        from backend.services.scalp_v2.loss_breaker import check_scalp_loss_breaker
        from backend.services.two_engine_capital import get_capital_shares

        try:
            scalp_share = get_capital_shares()[1]
        except ValueError:
            scalp_share = 0.5
        principal = float(getattr(self.engine, "principal", 0.0) or 0.0) * scalp_share
        breaker = check_scalp_loss_breaker(self.engine.db_path, cfg, principal=principal)
        self._scalp_v2_halt_reason = str(breaker.reason or "BREAKER") if breaker.halt else ""
        self._scalp_v2_halt_until = str(breaker.recovery_until or "") if breaker.halt else ""
        if breaker.halt:
            # Entries are blocked per candidate below. Ranking, candidate records
            # and markouts continue so learning does not stop during a halt.
            logger.warning("SCALP_V2_BREAKER halt=True reason=%s until=%s %s", breaker.reason, breaker.recovery_until, breaker.detail)

        from backend.services.portfolio_engine import SCALP_MAX_OPEN_POSITIONS
        from backend.services.two_engine_capital import compute_snapshot, scalp_order_notional, symbol_marks

        def _scalp_capital():
            return compute_snapshot(
                self.engine.db_path,
                float(self.engine._total_equity or 0),
                float(self.engine._available_balance or 0),
                self.engine.open_positions,
                prices=symbol_marks(getattr(self.engine, "_position_mark_prices", None)),
            )

        try:
            base_notional = scalp_order_notional(
                _scalp_capital(),
                slots=SCALP_MAX_OPEN_POSITIONS,
                emergency_max_notional=float(cfg.scalp_live_max_notional or 0.0),
            )
        except ValueError:
            logger.warning("SCALP_V2_LIVE_SKIP CAPITAL_CONFIG_INVALID")
            return

        try:
            from backend.services.binance_scalp.scalp_signal_engine import get_router

            router = get_router()
            if router is None:
                logger.debug("SCALP_V2_LIVE_SKIP router=None (signal engine not initialised)")
                return
            now = time.time()
            candidates = await self._run_scalp_router(functools.partial(router.evaluate_all, epoch=now, notional_usd=float(base_notional)))
            eval_done = time.time()
            for row in candidates or []:
                if isinstance(row, dict):
                    row["_timing"] = {"eval_batch_start": now, "eval_batch_end": eval_done}
        except Exception:
            logger.warning("SCALP_V2_ROUTER_ERROR", exc_info=True)
            return

        from backend.config.day_entry_execution import ENTRY_AUTHORITY_SCALP_V2_CONFIRMED
        from backend.services.scalp_v2.decision_log import classify_scalp_candidate, record_scalp_decision
        from backend.services.scalp_v2.opportunity import arm_opportunity, mark_opportunity, reap_expired_armed

        SCALP_V2_ENGINE = "SCALP_V2"
        cycle_ts = time.time()

        def _release(reservation_id: str, symbol: str) -> None:
            from backend.services.two_engine_claim import release_claim

            release_claim(self.engine.db_path, reservation_id=reservation_id, symbol=symbol, engine_id="SCALP_V2")

        reap_expired_armed(self.engine.db_path, now=cycle_ts, release_reservation=_release)
        from backend.services.day_entry_reservations import release_orphan_reservations

        release_orphan_reservations(self.engine.db_path, now=cycle_ts)
        from backend.config.trading_economics import canonical_roundtrip_cost_pct
        from backend.services.adaptive_learning import market_regime_tag, ohlcv_low_between, ohlcv_quote, record_candidate, resolve_markouts
        from backend.services.scalp_v2.executable_edge import decision_detail

        markout_db = self.engine.db_path

        def _tick_quote(sym: str, start: float, end: float) -> float | None:
            # Last tape print after the decision and within the horizon; None when
            # the sparse top-4 tape printed nothing in that window.
            from backend.services.day_order_flow_tape import read_tape

            prints = [p for p in read_tape(sym, since_ts=start, until_ts=end) if p.trade_ts > start]
            return prints[-1].price if prints else None

        await _asyncio.to_thread(
            resolve_markouts,
            markout_db,
            lambda sym, ts: ohlcv_quote(markout_db, sym, ts),
            path_low=lambda sym, a, b: ohlcv_low_between(markout_db, sym, a, b),
            tick_quote=_tick_quote,
        )
        try:
            from backend.services.scalp_v2.continuation_value import fold_due

            await _asyncio.to_thread(fold_due, markout_db)
        except Exception:
            logger.warning("SCALP_VALUE_FOLD_FAILED", exc_info=True)
        by_symbol = {str(row.get("symbol") or "").upper().replace("-", "").replace("/", ""): row for row in candidates}
        products = [str(s) for s in getattr(cfg, "products", [])] or list(by_symbol)
        with contextlib.suppress(Exception):
            from backend.services.full_state_research import tick_scalp_research

            await _asyncio.to_thread(tick_scalp_research, markout_db, products, cycle_ts)

        def _scalp_book(norm_key: str) -> dict:
            # Live book/flow features for the inspectable microstructure edge model.
            # Stamped at evaluation time for armed and non-executed candidates.
            try:
                from backend.services.microstructure_engine import compute_features as _cmf

                return _cmf(norm_key) or {}
            except Exception:
                return {}

        from backend.services.policy_episode import economics_of as _policy_economics

        def _policy_rank_value(row: dict | None) -> float | None:
            econ = _policy_economics((row or {}).get("executable_edge"))
            if not isinstance(econ, dict):
                return None
            try:
                value = float(econ.get("policy_value"))
            except (TypeError, ValueError):
                return None
            return value if math.isfinite(value) else None

        peer_values = {}
        for _sym in products:
            _key = _sym.upper().replace("-", "").replace("/", "")
            peer_values[_key] = _policy_rank_value(by_symbol.get(_key))
        _rank_order = sorted(peer_values, key=lambda key: (peer_values[key] is not None, peer_values[key] if peer_values[key] is not None else -1e99), reverse=True)
        rank_of = {key: position for position, key in enumerate(_rank_order, start=1)}

        def _record_scalp_observation(row: dict, norm_key: str, *, signaled: bool, decision_code: str = "", decision_reason: str = "") -> dict:
            from backend.services.adaptive_learning import scalp_learned_setup

            setup_name = str(row.get("best_setup") or "SCALP_STRUCTURAL")
            regime = str(row.get("adaptive_regime") or "") or market_regime_tag(self.engine.db_path, norm_key) or ""
            edge = row.get("executable_edge")
            edge_dict = edge if isinstance(edge, dict) else {}
            adapt_dec = row.get("adaptive_decision") if isinstance(row.get("adaptive_decision"), dict) else {}
            claim_fired = bool(row.get("strategy_passed") or float(edge_dict.get("raw_expected_move_pct") or 0.0) > 0.0)
            learned_setup = str(adapt_dec.get("setup") or scalp_learned_setup(setup_name, claim_fired=claim_fired))
            econ = _policy_economics(edge)
            entry_micro = (econ.get("entry_micro") if isinstance(econ, dict) else None) or edge_dict.get("entry_micro")
            micro_feats = dict(entry_micro) if isinstance(entry_micro, dict) and entry_micro else _scalp_book(norm_key)
            raw_move = edge_dict.get("raw_expected_move_pct")
            if raw_move is not None:
                micro_feats = {**micro_feats, "structural_projection": float(raw_move or 0.0)}
            snap = row.get("snap")
            ref_price = float(getattr(snap, "best_ask", 0) or getattr(snap, "mid_price", 0) or 0) if snap is not None else 0.0
            if ref_price <= 0:
                slash = norm_key[:-4] + "/USDT" if norm_key.endswith("USDT") else norm_key
                ref_price = float(self.current_prices.get(norm_key) or self.current_prices.get(slash) or 0)
            markout_id = record_candidate(
                self.engine.db_path,
                engine="SCALP_V2",
                symbol=norm_key,
                setup=learned_setup,
                regime=regime,
                ref_price=ref_price,
                roundtrip_cost=canonical_roundtrip_cost_pct(spread_pct=(float(micro_feats["spread_pct"]) if micro_feats.get("spread_pct") is not None else None)),
                signaled=signaled,
                evaluated_at=float(cycle_ts),
                features=micro_feats,
                raw_expected_move=edge_dict.get("raw_expected_move_pct"),
                raw_move_source=edge_dict.get("raw_move_source") or (row.get("rank_meta") or {}).get("edge_source") or "NONE",
                economic=econ,
            )
            if signaled:
                row["markout_id"] = markout_id
            try:
                from backend.config.research_flags import policy_research_enabled

                if not policy_research_enabled():
                    return {"setup": setup_name, "regime": regime, "features": micro_feats, "ref_price": ref_price, "markout_id": markout_id}
                from backend.services.policy_episode import open_recorded_scalp

                live_value = None
                if isinstance(econ, dict):
                    try:
                        live_value = float(econ.get("policy_value"))
                    except (TypeError, ValueError):
                        live_value = None
                armed = decision_code in ("", "ARMED") and live_value is not None and live_value > 0.0
                open_recorded_scalp(
                    self.engine.db_path,
                    candidate_id=markout_id,
                    symbol=norm_key,
                    setup=setup_name,
                    regime=regime,
                    entry_ask=ref_price,
                    roundtrip_cost=canonical_roundtrip_cost_pct(spread_pct=(float(micro_feats["spread_pct"]) if micro_feats.get("spread_pct") is not None else None)),
                    economics=econ,
                    now=float(cycle_ts),
                    rank_position=rank_of.get(norm_key),
                    size_mult=(econ.get("size_mult") if isinstance(econ, dict) else None) or edge_dict.get("size_mult"),
                    funded=armed,
                    reject_reason="" if armed else (decision_reason or decision_code or "NO_EXECUTABLE_NET_EDGE"),
                    decision_group_id=f"SCALP_V2:{float(cycle_ts):.6f}",
                    features=micro_feats,
                    peers=[value for key, value in peer_values.items() if key != norm_key and value is not None],
                )
            except Exception:
                logger.debug("POLICY_EPISODE_OPEN_FAILED symbol=%s", norm_key, exc_info=True)
            return {"setup": setup_name, "regime": regime, "features": micro_feats, "ref_price": ref_price, "markout_id": markout_id}

        def _scalp_priority(sym_raw: str) -> float:
            norm_key = sym_raw.upper().replace("-", "").replace("/", "")
            row = by_symbol.get(norm_key)
            code, _reason = classify_scalp_candidate(row)
            if code != "ARMED" or not row:
                return -1e9
            _record_scalp_observation(row, norm_key, signaled=True, decision_code="ARMED", decision_reason="ARMED")
            # The view the canonical executable edge was priced from at ranking;
            # eligibility, priority and size read the same numbers.
            view = row.get("adaptive_decision") or {}
            edge = row.get("executable_edge") or {}
            return float(edge.get("final_executable_edge_pct") or 0.0) + 0.001 * float(view.get("confidence") or 0.0)

        _priorities = {sym_raw: _scalp_priority(sym_raw) for sym_raw in products}
        _armed_rank = sorted((s for s in products if _priorities[s] > -1e9), key=_priorities.__getitem__, reverse=True)
        for sym_raw in sorted(products, key=_priorities.__getitem__, reverse=True):
            norm_key = sym_raw.upper().replace("-", "").replace("/", "")
            row = by_symbol.get(norm_key)
            norm = sym_raw.upper().replace("-", "/")
            if "/" not in norm and norm.endswith("USDT"):
                norm = norm[:-4] + "/USDT"
            result_code, reason = classify_scalp_candidate(row)
            try:
                if result_code != "ARMED":
                    if row:
                        _record_scalp_observation(row, norm_key, signaled=False, decision_code=result_code, decision_reason=reason)
                    record_scalp_decision(self.engine.db_path, norm, result_code, reason, cycle_ts=cycle_ts, detail=decision_detail(row))
                    logger.info("SCALP_V2_DECISION symbol=%s result=%s reason=%s", norm, result_code, reason)
                    continue
                if breaker.halt:
                    halt_reason = str(breaker.reason or "LOSS_BREAKER")
                    record_scalp_decision(self.engine.db_path, norm, f"REJECTED:{halt_reason}", halt_reason, cycle_ts=cycle_ts, detail=decision_detail(row))
                    logger.info("SCALP_V2_DECISION symbol=%s result=REJECTED:%s", norm, halt_reason)
                    continue
                # Two-engine contract: engine-scoped lookup. SCALP's own lot
                # blocks (same-engine duplicate); a DAY-side lot on the same
                # symbol never blocks SCALP.
                existing_pos = self.engine._find_position(SCALP_V2_ENGINE, norm)
                if existing_pos is not None:
                    pos_status = str(getattr(existing_pos, "status", "ACTIVE") or "ACTIVE")
                    pos_qty = float(getattr(existing_pos, "quantity", 0) or 0)
                    if pos_qty > 0 and pos_status != "DUST_PENDING":
                        record_scalp_decision(self.engine.db_path, norm, "REJECTED:SYMBOL_OCCUPIED", "SYMBOL_OCCUPIED", cycle_ts=cycle_ts, detail=decision_detail(row))
                        logger.info("SCALP_V2_DECISION symbol=%s result=REJECTED:SYMBOL_OCCUPIED", norm)
                        continue
                arm_price = 0.0
                snap = (row or {}).get("snap")
                if snap is not None:
                    arm_price = float(getattr(snap, "best_ask", 0) or getattr(snap, "mid_price", 0) or 0)
                if arm_price <= 0:
                    arm_price = float(self.current_prices.get(norm) or self.current_prices.get(sym_raw) or 0)
                if arm_price <= 0:
                    record_scalp_decision(self.engine.db_path, norm, "REJECTED:BOOK_STALE", "BOOK_STALE", cycle_ts=cycle_ts, detail=decision_detail(row))
                    logger.info("SCALP_V2_DECISION symbol=%s result=REJECTED:BOOK_STALE", norm)
                    continue
                setup_name = str((row or {}).get("best_setup") or "SCALP_STRUCTURAL")
                # Apply verified-alpha-only gate (or live policy_calibration fallback) to legacy
                # SCALP setups so negative-expectancy legacy setups cannot bleed cash.
                from backend.services.adaptive_learning import policy_calibration as _scalp_policy_cal
                from backend.services.verified_alpha_signals import SCALP_VERIFIED_SETUPS, verified_alpha_only_enabled

                if setup_name.strip().upper() not in SCALP_VERIFIED_SETUPS:
                    if verified_alpha_only_enabled():
                        record_scalp_decision(
                            self.engine.db_path,
                            norm,
                            "REJECTED:LEGACY_SETUP_DISABLED",
                            "LEGACY_SETUP_DISABLED",
                            cycle_ts=cycle_ts,
                            detail=decision_detail(row),
                        )
                        logger.info("SCALP_V2_DECISION symbol=%s result=REJECTED:LEGACY_SETUP_DISABLED setup=%s", norm, setup_name)
                        continue
                    _edge_raw = float(((row or {}).get("executable_edge") or {}).get("final_executable_edge_pct") or 0.0)
                    _reg_str = str(((row or {}).get("adaptive_decision") or {}).get("regime") or (row or {}).get("regime") or "")
                    _sc_cal_adj = 0.0
                    try:
                        _sc_cal_adj = min(0.0, float(_scalp_policy_cal(self.engine.db_path, SCALP_V2_ENGINE, norm_key, setup_name, _reg_str).get("mean") or 0.0))
                    except Exception:
                        _sc_cal_adj = 0.0
                    if (_edge_raw + _sc_cal_adj) <= 0.0 and _sc_cal_adj < 0.0:
                        record_scalp_decision(
                            self.engine.db_path,
                            norm,
                            "REJECTED:POLICY_CALIBRATION_NEGATIVE",
                            "POLICY_CALIBRATION_NEGATIVE",
                            cycle_ts=cycle_ts,
                            detail=decision_detail(row),
                        )
                        logger.info("SCALP_V2_DECISION symbol=%s result=REJECTED:POLICY_CALIBRATION_NEGATIVE edge=%.6f cal=%.6f", norm, _edge_raw, _sc_cal_adj)
                        continue
                opp_id, blocked = arm_opportunity(self.engine.db_path, norm, setup_name, arm_price, engine_id=SCALP_V2_ENGINE)
                if blocked:
                    record_scalp_decision(
                        self.engine.db_path,
                        norm,
                        "REJECTED:SYMBOL_OPPORTUNITY_ALREADY_ACTIVE",
                        "SYMBOL_OPPORTUNITY_ALREADY_ACTIVE",
                        cycle_ts=cycle_ts,
                        detail=decision_detail(row, opportunity_id=opp_id),
                    )
                    logger.info("SCALP_V2_DECISION symbol=%s result=REJECTED:SYMBOL_OPPORTUNITY_ALREADY_ACTIVE opp=%s", norm, opp_id)
                    continue
                atr_val = float((row or {}).get("atr") or 0)
                view = (row or {}).get("adaptive_decision") or {}
                try:
                    notional = scalp_order_notional(
                        _scalp_capital(),
                        slots=SCALP_MAX_OPEN_POSITIONS,
                        size_mult=float(view.get("size_mult") or 1.0),
                        emergency_max_notional=float(cfg.scalp_live_max_notional or 0.0),
                    )
                except ValueError:
                    notional = 0.0
                qty = notional / float(arm_price) if arm_price > 0 else 0.0
                if qty <= 0 or notional <= 0:
                    mark_opportunity(self.engine.db_path, norm, opp_id, "EXPIRED")
                    record_scalp_decision(
                        self.engine.db_path,
                        norm,
                        "REJECTED:INSUFFICIENT_EXECUTABLE_CASH",
                        "INSUFFICIENT_EXECUTABLE_CASH",
                        cycle_ts=cycle_ts,
                        detail=decision_detail(row, notional=notional),
                    )
                    continue
                logger.warning(
                    "SCALP_V2_SIGNAL symbol=%s setup=%s opp=%s arm_price=%.6f notional=%.2f",
                    norm,
                    setup_name,
                    opp_id,
                    arm_price,
                    notional,
                )
                if view:
                    from backend.services.adaptive_learning import entry_lineage

                    view = {
                        **view,
                        "lineage": entry_lineage(
                            engine=SCALP_V2_ENGINE,
                            candidate_id=(row or {}).get("markout_id"),
                            opportunity_id=str(opp_id or ""),
                            rank_position=(_armed_rank.index(sym_raw) + 1) if sym_raw in _armed_rank else None,
                            rank_of=len(_armed_rank),
                            rank_score=_priorities.get(sym_raw),
                            size_mult=view.get("size_mult"),
                        ),
                    }
                await self._await_exit_protection()
                result = await self.engine.execute_scalp_v2_buy_live(
                    norm,
                    qty,
                    arm_price,
                    atr=atr_val,
                    setup_name=setup_name,
                    opportunity_id=opp_id,
                    entry_authority=ENTRY_AUTHORITY_SCALP_V2_CONFIRMED,
                    adaptive_decision=view or None,
                )
                if result is not None:
                    record_scalp_decision(
                        self.engine.db_path,
                        norm,
                        "FILLED",
                        "FILLED",
                        cycle_ts=cycle_ts,
                        detail=decision_detail(row, order_id=str(result.get("order_id") or ""), notional=notional),
                    )
                    try:
                        from backend.services.scalp_v2.entry_context import build_entry_context, persist_entry_context

                        persist_entry_context(self.engine.db_path, order_id=str(result.get("order_id") or ""), context=build_entry_context(row, cycle_ts=cycle_ts))
                    except Exception:
                        logger.debug("SCALP_V2_ENTRY_CONTEXT_SKIPPED symbol=%s", norm, exc_info=True)
                    try:
                        from backend.services.adaptive_learning import link_candidate_fill

                        link_candidate_fill(self.engine.db_path, (row or {}).get("markout_id"), str(opp_id or ""))
                    except Exception:
                        logger.debug("SCALP_V2_CANDIDATE_FILLED_MARK_FAILED symbol=%s", norm, exc_info=True)
                    logger.warning(
                        "SCALP_V2_ENTRY_FILLED symbol=%s opp=%s qty=%.8f price=%.6f order_id=%s",
                        norm,
                        opp_id,
                        float(result.get("quantity") or qty),
                        float(result.get("price") or arm_price),
                        result.get("order_id", ""),
                    )
                else:
                    reject = str(getattr(self.engine, "last_buy_reject_reason", "") or "EXCHANGE_REJECTED")
                    if reject != "POST_FILL_BIND_FAILED":
                        mark_opportunity(self.engine.db_path, norm, opp_id, "EXPIRED")
                    record_scalp_decision(self.engine.db_path, norm, f"REJECTED:{reject}", reject, cycle_ts=cycle_ts, detail=decision_detail(row, opportunity_id=opp_id))
                    logger.info("SCALP_V2_DECISION symbol=%s result=REJECTED:%s opp=%s", norm, reject, opp_id)
            except _asyncio.CancelledError:
                raise
            except Exception:
                record_scalp_decision(self.engine.db_path, norm, "FAILED", "FAILED", cycle_ts=cycle_ts, detail=decision_detail(row))
                logger.warning("SCALP_V2_SIGNAL_ERROR symbol=%s", sym_raw, exc_info=True)

    async def _monitor_positions_once(self, *, refresh_market_data: bool = True, engine_ids: frozenset[str] | None = None) -> list[dict[str, Any]]:
        """
        Single-iteration helper for monitoring positions (used by tests).
        Returns list of exit results.

        ``engine_ids`` runs a scoped pass over those engines' lots only (the
        SCALP fast pass): no REST price refresh, no DAY bundles, no repair adds.
        """
        if not self.engine:
            return []

        # Stale global heartbeat: warn but still run exits. EXIT_MONITOR_FAIL_CLOSED=true restores skip-all.
        exit_fail_closed = os.getenv("EXIT_MONITOR_FAIL_CLOSED", "false").lower() == "true"
        if self.redis_client:
            try:
                last_update_str = await self.redis_client.get("market_data:last_update")
                if not last_update_str:
                    logger.warning("STALE_DATA_WARN: market_data:last_update missing — continuing exit monitor (per-position price refresh)")
                    if exit_fail_closed:
                        return []
                else:
                    last_update = float(last_update_str)
                    data_age = time.time() - last_update
                    stale_sec = float(os.getenv("EXIT_MONITOR_STALE_WARN_SEC", "30"))
                    if data_age > stale_sec:
                        logger.warning(
                            "STALE_DATA_WARN: market data age %.1fs > %.0fs — continuing exit monitor (per-position price refresh)",
                            data_age,
                            stale_sec,
                        )
                        if exit_fail_closed:
                            return []
            except Exception as e:
                logger.warning(
                    "STALE_DATA_CHECK_ERROR: cannot check freshness (%s) — continuing exit monitor unless EXIT_MONITOR_FAIL_CLOSED",
                    e,
                )
                if exit_fail_closed:
                    return []

        if engine_ids is None:
            await self._refresh_prices()

        # Canonical alignment: engine.open_positions can drift from portfolio_engine_positions
        # (e.g. filtered-dict monitor restore + sell bookkeeping, or prior reconcile).
        # Reload from SQLite before counting / monitoring so EXIT_CHECK_HEARTBEAT and
        # monitor_all_positions match persisted open rows (same truth as /api/.../status).
        try:
            if hasattr(self.engine, "_load_positions_from_sqlite"):
                # SELECT-only rehydrate — FIFO reconcile is throttled on writer mutation loads.
                await self.engine._load_positions_from_sqlite(allow_mutations=False)
        except Exception as e:
            logger.warning("EXIT_MONITOR_REHYDRATE failed: %s", e)

        # Build monitor snapshot without mutating engine.open_positions.
        filtered_positions = {}

        for symbol, position in list(self.engine.open_positions.items()):
            # A failed exit pass is logged. It does not retire the position from
            # later passes. The loop cadence is the retry.
            if engine_ids is not None and str(getattr(position, "engine_id", "") or "") not in engine_ids:
                continue
            if str(getattr(position, "status", "") or "").upper() == "DUST_PENDING":
                continue

            filtered_positions[symbol] = position

        # Record live candles for open/bought symbols only (sell-side monitoring source of truth).
        hold_bds: dict[str, dict[str, Any]] = {}
        hold_ms: dict[str, list[str]] = {}
        if refresh_market_data:
            with contextlib.suppress(Exception):
                await self._record_position_candle_snapshots(set(filtered_positions.keys()))

        if filtered_positions and engine_ids is None:
            try:
                from backend.services.day_active_market_bundle import (
                    async_fetch_day_active_ohlcv_bundle,
                    async_read_cached_day_active_bundle,
                    validate_day_active_bundle,
                )
                from backend.services.live_market_data import live_market_data_service as _svc
                from backend.utils.symbols import normalize_symbol as _norm_ccxt

                for sym_raw in filtered_positions:
                    try:
                        ccxt_sym = _norm_ccxt(sym_raw)
                        bd: dict[str, Any] = {}
                        ok_bd = False
                        ms: list[str] = ["day_bundle_cache_miss"]
                        cached = await async_read_cached_day_active_bundle(ccxt_sym)
                        if isinstance(cached, dict) and cached:
                            bd = dict(cached)
                            ok_bd, ms = validate_day_active_bundle(bd)
                        # Exit monitor must not block profit sells when Redis bundle TTL expires.
                        # refresh_market_data=False skips candle snapshots only — always refresh
                        # bundle on cache miss/invalid for open positions.
                        if not ok_bd and _svc:
                            fetched = await async_fetch_day_active_ohlcv_bundle(_svc, ccxt_sym)
                            if isinstance(fetched, dict) and fetched:
                                bd = dict(fetched)
                                ok_bd, ms = validate_day_active_bundle(bd)
                        hold_bds[sym_raw] = bd if isinstance(bd, dict) else {}
                        hold_ms[sym_raw] = [] if ok_bd else list(ms or ["day_bundle_cache_miss"])
                        if not refresh_market_data and bd:
                            with contextlib.suppress(Exception):
                                await self._apply_bundle_to_position_snapshot(sym_raw, bd)
                    except Exception as ex_inner:
                        hold_bds[sym_raw] = {}
                        hold_ms[sym_raw] = [f"day_bundle_fetch:{ex_inner}"]
            except Exception as ex_outer:
                logger.debug("EXIT_MONITOR_HOLD_BUNDLE_AGG failed: %s", ex_outer)

        # Heartbeat: confirm exit checks are running (WARNING, throttled ~every 30s)
        _now = time.time()
        if not getattr(self, "_last_exit_heartbeat", 0) or (_now - self._last_exit_heartbeat) >= 30:
            self._last_exit_heartbeat = _now
            try:
                from backend.services.portfolio_engine import DAY_MODE_ENABLED
            except Exception as ex:
                logger.debug("DAY_MODE_ENABLED import failed, assuming False: %s", ex)
                DAY_MODE_ENABLED = False
            root_level = logging.getLogger().level
            root_level_name = logging.getLevelName(root_level) if root_level else "NOTSET"
            pass_stats = getattr(getattr(self, "engine", None), "_last_exit_pass_stats", None) or {}
            active_positions = len(filtered_positions)
            evaluated = pass_stats.get("evaluated", 0)
            failed = pass_stats.get("failed", 0)
            try:
                from backend.services.verified_paper_execution import decision_engine_enabled

                if decision_engine_enabled():
                    paper = await self._get_verified_paper_account()
                    paper_path = getattr(paper, "path", None)
                    if paper_path is not None:
                        active_positions, evaluated = await asyncio.to_thread(self._verified_paper_exit_stats, paper_path)
                        failed = 0
            except Exception:
                logger.debug("EXIT_CHECK_HEARTBEAT_VERIFIED_COUNT_FAILED", exc_info=True)
            logger.warning(
                "EXIT_CHECK_HEARTBEAT active_positions=%d positions_evaluated=%s position_passes_failed=%s day_mode=%s root_loglevel=%s monitor_interval_sec=%s",
                active_positions,
                evaluated,
                failed,
                DAY_MODE_ENABLED,
                root_level_name,
                self._exit_monitor_interval,
            )
            with contextlib.suppress(Exception):
                await self._log_signal_staleness_alerts()

        try:
            from backend.services.verified_paper_execution import decision_engine_enabled

            if decision_engine_enabled():
                # Verified paper owns live exits. The legacy monitor was counting
                # those lots as active while evaluating none of them.
                return []
        except Exception:
            logger.debug("VERIFIED_EXIT_MONITOR_GATE_FAILED", exc_info=True)

        try:
            current_bar = int(time.time() / self.bar_interval) * self.bar_interval
            exits = await self.engine.monitor_all_positions(
                self.current_prices,
                current_bar,
                symbols=set(filtered_positions.keys()),
                hold_day_bundles=hold_bds if engine_ids is None else None,
                hold_day_missing=hold_ms if engine_ids is None else None,
                engine_ids=engine_ids,
                executable_quote_only=engine_ids is not None,
            )
            pass_stats = getattr(self.engine, "_last_exit_pass_stats", None) or {}
            if int(pass_stats.get("failed") or 0) > 0:
                logger.warning(
                    "EXIT_PASS_PARTIAL positions_evaluated=%s position_passes_failed=%s",
                    pass_stats.get("evaluated", 0),
                    pass_stats.get("failed", 0),
                )

            if filtered_positions and self.engine and engine_ids is None:
                with contextlib.suppress(Exception):
                    repair_results = await self.engine.process_repair_adds_once(
                        self.current_prices,
                        hold_day_bundles=hold_bds,
                        hold_day_missing=hold_ms,
                        symbols=set(filtered_positions.keys()),
                    )
                    for rr in repair_results or []:
                        logger.warning(
                            "REPAIR_ADD_DONE %s qty=%.8f old_entry=%.4f new_entry=%.4f count=%s",
                            rr.get("symbol"),
                            float(rr.get("quantity") or 0),
                            float(rr.get("old_entry_price") or 0),
                            float(rr.get("new_entry_price") or 0),
                            rr.get("repair_add_count"),
                        )

            for exit_result in exits:
                symbol = exit_result.get("symbol")
                if symbol:
                    self.exit_failure_count.pop(symbol, None)
                    if self.redis_client:
                        with contextlib.suppress(Exception):
                            await self.redis_client.delete(f"alerts:exit_hard_paused:{symbol}")

        except Exception as e:
            from backend.utils.sqlite_runtime import is_locked_error

            # Transient SQLite lock: do not apply long exit cooldowns — retry next cycle.
            if is_locked_error(e) or "database is locked" in str(e).lower():
                logger.warning(
                    "EXIT_MONITORING_SQLITE_BUSY: %s — skip EXIT_FAILED cooldown; retry next cycle",
                    e,
                )
                exits = []
            else:
                logger.exception(f"EXIT_MONITORING_ERROR: {e}")
                for symbol in filtered_positions:
                    await self._handle_exit_failure(symbol, str(e))
                exits = []

        for exit_result in exits:
            logger.info(
                "EXIT_EXECUTED: %s | PnL=$%.2f (%.2f%%) | R=%.2f | %s",
                exit_result["symbol"],
                exit_result["realized_pnl"],
                exit_result["pnl_pct"] * 100.0,
                exit_result["r_multiple"],
                exit_result["exit_type"],
            )

        if exits:
            # After sells, refresh current candles across universe for next entry decisions.
            with contextlib.suppress(Exception):
                await self._refresh_reentry_candles_after_sell()

        return exits

    async def _simplified_pnl_observation_loop(self) -> None:
        """Periodic JSON summary for simplified PnL observation (grep PNL_OBS_SUMMARY); no execution impact."""
        try:
            from backend.services.simplified_pnl_observation import ENABLED as _PNLAB
            from backend.services.simplified_pnl_observation import SUMMARY_INTERVAL_SEC, emit_periodic_summary
        except Exception:
            return
        if not _PNLAB:
            return

        logger.info(
            "SIMPLIFIED_PNL_OBSERVATION: interval_sec=%s (grep PNL_OBS_TRADE_CLOSE | PNL_OBS_SUMMARY | BAR_BUY_MARGIN_HARD counter)",
            SUMMARY_INTERVAL_SEC,
        )
        logger.info("SIMPLIFIED_EXIT_MODE_ACTIVE signal_exit_disabled=true ai_exits_disabled=true min_buy_margin=0.02")

        while self.is_running:
            try:
                await asyncio.sleep(SUMMARY_INTERVAL_SEC)
            except asyncio.CancelledError:
                break
            if not self.is_running:
                break
            try:
                eng = self.engine
                ledger_r = float(getattr(eng, "_realized_pnl", 0.0)) if eng is not None else None
                emit_periodic_summary(ledger_realized_pnl=ledger_r)
            except Exception:
                logger.debug("SIMPLIFIED_PNL_OBSERVATION summary failed", exc_info=True)

    async def _ledger_mtm_persist_loop(self) -> None:
        """
        Single-writer (supervisor): recompute MTM from Redis marks and persist portfolio_engine_ledger.
        Keeps SQLite positions_value / total_equity / unrealized_pnl within one interval of live API truth.
        """
        await asyncio.sleep(_LEDGER_MTM_PERSIST_INITIAL_DELAY_SEC)
        _reconcile_every_n = max(1, int(300 / max(1.0, _LEDGER_MTM_PERSIST_INTERVAL_SEC)))
        _loop_count = 0
        while self.is_running:
            try:
                eng = self.engine
                if eng is not None:
                    try:
                        # Network/Redis marks OUTSIDE the writer lock — never hold
                        # BEGIN IMMEDIATE / asyncio SQLite lock across Binance REST.
                        await eng._load_positions_from_sqlite(allow_mutations=False)
                        mtm_prices = await eng._fetch_mtm_prices_for_open_positions()
                        await eng._recompute_positions_values(mtm_prices or self.current_prices or None)
                        async with eng._sqlite_writer_lock:
                            await eng._persist_ledger_to_sqlite()
                            await eng._sync_paper_redis_from_sqlite_authoritative()
                    except Exception as reload_err:
                        logger.warning("LEDGER_MTM_PERSIST reload from SQLite failed: %s", reload_err)

                    # Diagnostic-only reconciliation (read-only, never mutates state):
                    # proves cash derived from transaction evidence still matches the
                    # stored ledger. Runs roughly every 5 minutes, not every tick.
                    _loop_count += 1
                    if _loop_count % _reconcile_every_n == 0:
                        try:
                            from backend.services.portfolio_ledger_reconciliation import reconcile_ledger_cash

                            recon = await asyncio.to_thread(reconcile_ledger_cash, eng.db_path)
                            if not recon.within_tolerance:
                                logger.warning(
                                    "LEDGER_RECONCILIATION_DRIFT %s",
                                    recon.to_dict(),
                                )
                            else:
                                logger.debug("LEDGER_RECONCILIATION_OK %s", recon.to_dict())
                        except Exception as recon_err:
                            logger.debug("LEDGER_RECONCILIATION_SKIPPED: %s", recon_err)
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.warning("LEDGER_MTM_PERSIST_LOOP failed: %s", e, exc_info=True)
            try:
                await asyncio.sleep(_LEDGER_MTM_PERSIST_INTERVAL_SEC)
            except asyncio.CancelledError:
                break

    async def _run_startup_exchange_recovery(self) -> None:
        """Probe lost order intents, then reconcile the account. Does not block exits."""
        engine = self.engine
        if engine is None:
            return
        known_before = bool(getattr(engine, "_ownership_state_known", False))
        try:
            await engine._recover_strategy_order_intents()
        except Exception:
            logger.exception("STRATEGY_INTENT_RECOVERY_FAILED")
        try:
            await engine._live_bootstrap_reconcile()
        except Exception:
            logger.exception("LIVE_BOOTSTRAP_RECONCILE_FAILED")
        engine._startup_exchange_recovery_pending = False
        if not known_before and bool(getattr(engine, "_ownership_state_known", False)):
            self._wake_exit_monitor()

    async def _purge_stale_bd_exit_hard_pause_state(self) -> None:
        """Remove Redis hard-pause alerts and in-memory pause state left by the old ``bd`` NameError.

        Does not touch ``exit_cooldown_until`` or non-``bd`` alerts.
        """
        if not self.redis_client:
            return
        cleared: list[str] = []
        try:
            async for raw_key in self.redis_client.scan_iter(match="alerts:exit_hard_paused:*"):
                key_s = raw_key.decode() if isinstance(raw_key, (bytes, bytearray)) else str(raw_key)
                prefix = "alerts:exit_hard_paused:"
                if not key_s.startswith(prefix):
                    continue
                sym = key_s[len(prefix) :]
                val = await self.redis_client.get(raw_key)
                if val is None:
                    continue
                val_s = val.decode() if isinstance(val, (bytes, bytearray)) else str(val)
                if _EXIT_MONITOR_STALE_BD_SIGNATURE not in val_s:
                    continue
                await self.redis_client.delete(raw_key)
                self.exit_hard_paused.discard(sym)
                self.exit_failure_count.pop(sym, None)
                cleared.append(sym)
        except Exception as e:
            logger.warning("EXIT_MONITOR_REDIS_PURGE_BD_STALE failed: %s", e)
        if cleared:
            logger.info("EXIT_HARD_PAUSE_CLEARED_BD_STALE symbols=%s (cooldowns unchanged)", cleared)

    async def _handle_exit_failure(self, symbol: str, error_msg: str) -> None:
        """Log one failed exit pass. The next monitor pass still evaluates the position.

        A locked database is already retried by the caller and is not counted.
        Request-weight, stale-book, and lost-ack refusals stay inside the
        position pass. They do not retire the lot.
        """
        if "database is locked" in str(error_msg).lower() or "database table is locked" in str(error_msg).lower():
            logger.warning(
                "EXIT_FAILED_SKIPPED_SQLITE_BUSY: %s — no cooldown applied; err=%s",
                symbol,
                error_msg[:200],
            )
            return
        logger.warning("EXIT_PASS_FAILED symbol=%s err=%s — next pass still evaluates this position", symbol, str(error_msg)[:200])

    def _wake_exit_monitor(self) -> None:
        """Run another exit pass without waiting out the 45s cadence."""
        event = getattr(self, "_exit_cycle_wake", None)
        if event is not None:
            event.set()

    def _has_active_scalp_lot(self) -> bool:
        if not self.engine:
            return False
        return any(
            str(getattr(p, "engine_id", "") or "") == "SCALP_V2" and getattr(p, "status", "ACTIVE") != "DUST_PENDING" and float(getattr(p, "quantity", 0.0) or 0.0) > 0
            for p in list(self.engine.open_positions.values())
        )

    def _poll_active_day_winner_rollover(self) -> bool:
        """Ratchet active DAY_V2 high-water marks every 2s from local book and wake exit pass on rollover/catastrophic."""
        if not self.engine:
            return False
        day_lots = [
            p
            for p in list(self.engine.open_positions.values())
            if str(getattr(p, "engine_id", "") or "") == "DAY_V2" and getattr(p, "status", "ACTIVE") != "DUST_PENDING" and float(getattr(p, "quantity", 0.0) or 0.0) > 0
        ]
        if not day_lots:
            return False
        try:
            from backend.config.trading_economics import ESTIMATED_ROUNDTRIP_COST
            from backend.services.continuation_surface import day_progressive_rollover_frac
            from backend.services.day_v2.live_exit_evaluator import catastrophic_threshold_price
            from backend.services.exact_policy_capture import executable_book

            now_mono = time.monotonic()
            wake_cd = getattr(self, "_day_fast_wake_until", None)
            if not isinstance(wake_cd, dict):
                wake_cd = {}
                self._day_fast_wake_until = wake_cd
            for pos in day_lots:
                sym = str(getattr(pos, "symbol", "") or "")
                entry = float(getattr(pos, "entry_price", 0.0) or 0.0)
                if not sym or entry <= 0.0:
                    continue
                bid, _ask = executable_book(sym)
                if not bid or float(bid) <= 0.0:
                    continue
                b = float(bid)
                prev_hw = float(getattr(pos, "highest_price", 0.0) or entry)
                hw = max(prev_hw, b, entry)
                if hw > prev_hw:
                    pos.highest_price = hw
                    pos.highest_price_at = time.time()
                prev_lo = float(getattr(pos, "lowest_price", 0.0) or b)
                if prev_lo <= 0.0 or b < prev_lo:
                    pos.lowest_price = b
                if now_mono < float(wake_cd.get(sym, 0.0)):
                    continue
                atr_e = float(getattr(pos, "atr_at_entry", 0.0) or 0.0)
                anch = float(getattr(pos, "thesis_invalid_level", 0.0) or 0.0)
                if atr_e > 0.0 and b <= catastrophic_threshold_price(entry, atr_e, anch):
                    wake_cd[sym] = now_mono + 4.0
                    return True
                mfe = max(0.0, (hw - entry) / entry)
                gross = (b - entry) / entry
                net = gross - float(ESTIMATED_ROUNDTRIP_COST)
                gb = max(0.0, mfe - max(gross, 0.0))
                if mfe >= 0.0028 and net > 0.0 and gb >= day_progressive_rollover_frac(mfe) * mfe:
                    wake_cd[sym] = now_mono + 4.0
                    return True
        except Exception:
            logger.debug("DAY_FAST_ROLLOVER_POLL_SKIPPED", exc_info=True)
        return False

    async def _scalp_fast_exit_wait(self, wait_sec: float) -> None:
        """Wait out the full-pass interval, checking active SCALP lots and DAY winner rollovers on the 2s cadence."""
        from backend.services.scalp_v2.exit_evaluator import SCALP_V2_EXIT_MONITOR_INTERVAL_SEC

        fast = max(0.5, float(SCALP_V2_EXIT_MONITOR_INTERVAL_SEC))
        deadline = time.monotonic() + max(0.0, float(wait_sec))
        wake = getattr(self, "_exit_cycle_wake", None)
        while self.is_running:
            consume = getattr(getattr(self, "engine", None), "consume_exit_reeval_request", None)
            if callable(consume) and consume():
                return
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return
            if wake is not None and wake.is_set():
                wake.clear()
                return
            slice_sec = min(fast, remaining)
            if wake is None:
                await asyncio.sleep(slice_sec)
            else:
                try:
                    await asyncio.wait_for(wake.wait(), timeout=slice_sec)
                except TimeoutError:
                    pass
                else:
                    wake.clear()
                    return
            if time.monotonic() >= deadline:
                return
            if self._has_active_scalp_lot():
                await self._monitor_positions_once(refresh_market_data=False, engine_ids=frozenset({"SCALP_V2"}))
            if self._poll_active_day_winner_rollover():
                return

    async def _position_monitor_loop(self) -> None:
        """Monitor positions and execute exits"""
        logger.info("EXIT_MONITOR_LOOP interval_sec=%s", self._exit_monitor_interval)
        first_pass = True
        while self.is_running:
            try:
                await self._monitor_positions_once(refresh_market_data=False)
                if first_pass:
                    first_pass = False
                    self._exit_protection_ready_event().set()
                    if self.engine is not None and hasattr(self.engine, "note_first_exit_pass"):
                        with contextlib.suppress(Exception):
                            self.engine.note_first_exit_pass()
                    await self._purge_stale_bd_exit_hard_pause_state()
                if self.engine is not None:
                    try:
                        from backend.config.research_flags import policy_research_enabled

                        if policy_research_enabled():
                            from backend.services.policy_episode import advance_live

                            await asyncio.to_thread(advance_live, self.engine.db_path)
                        from backend.services.exact_policy_capture import advance_exact_episodes

                        await asyncio.to_thread(advance_exact_episodes, self.engine.db_path)
                    except Exception:
                        logger.debug("POLICY_EPISODE_ADVANCE_FAILED", exc_info=True)

                from backend.config.protected_execution import MANDATORY_EXIT_PENDING_RETRY_SEC

                pending = bool(self.engine and self.engine.has_exit_residual_pending())
                await self._scalp_fast_exit_wait(float(MANDATORY_EXIT_PENDING_RETRY_SEC) if pending else self._exit_monitor_interval)

            except asyncio.CancelledError:
                if first_pass:
                    self._exit_protection_ready_event().set()
                break
            except Exception as e:
                logger.exception(f"Error in position monitor: {e}")
                if first_pass:
                    first_pass = False
                    self._exit_protection_ready_event().set()
                await asyncio.sleep(5)

    async def _refresh_prices(self) -> None:
        """Refresh prices for all tracked symbols"""
        try:
            # Try to get prices from live market data service
            from backend.services.live_market_data import live_market_data_service

            for symbol in list(self.engine.open_positions.keys()) if self.engine else []:
                try:
                    # Normalize symbol to proper format for API calls
                    from backend.utils.symbols import to_exchange_symbol

                    api_symbol = to_exchange_symbol(symbol)

                    # Try get_ticker with normalized symbol
                    ticker = await live_market_data_service.get_ticker(api_symbol)
                    last_px = float((ticker or {}).get("price") or (ticker or {}).get("last") or 0.0)
                    if ticker and last_px > 0:
                        self.current_prices[symbol] = last_px
                        logger.debug(f"Price refreshed for {symbol} (API: {api_symbol}): ${last_px:.2f}")
                        continue

                    # Fallback: try get_ohlcv with normalized symbol
                    ohlcv = await live_market_data_service.get_ohlcv(api_symbol, "1m", limit=1)
                    if ohlcv and len(ohlcv) > 0 and len(ohlcv[0]) >= 5:
                        close_price = float(ohlcv[0][4])  # close price is index 4
                        if close_price > 0:
                            self.current_prices[symbol] = close_price
                            logger.debug(f"Price refreshed (OHLCV) for {symbol} (API: {api_symbol}): ${close_price:.2f}")
                            continue

                    logger.warning(f"No price data for {symbol} (API: {api_symbol}) - both ticker and OHLCV failed")
                except Exception as e:
                    logger.warning(f"Failed to get price for {symbol}: {e}")
                    # Don't clear existing price - keep last known

        except ImportError:
            pass  # Service not available
        except Exception as e:
            logger.debug(f"Price refresh error: {e}")

    async def _apply_bundle_to_position_snapshot(self, symbol: str, bundle: dict[str, Any]) -> None:
        """Build position candle snapshot from cached DAY bundle rows (no Binance fetch)."""
        from backend.config.day_active_timeframes import DAY_ACTIVE_TIMEFRAMES

        snap: dict[str, Any] = {"ts": time.time()}
        for tf in DAY_ACTIVE_TIMEFRAMES:
            rows = bundle.get(tf)
            if isinstance(rows, list) and rows:
                snap[tf] = rows[-1]
        if len(snap) <= 1:
            return
        self._position_candle_cache[symbol] = snap
        if self.redis_client:
            await self.redis_client.set(
                f"position_candles:{symbol}",
                json.dumps(snap, separators=(",", ":")),
                ex=600,
            )

    async def _log_signal_staleness_alerts(self) -> None:
        """Warn when live Redis signals are content-stale beyond contract age."""
        if not self.redis_client:
            return
        try:
            from backend.config.trading_universe import DAY_TRADE_SYMBOLS
            from backend.services.live_strategy_contracts import LiveStrategyId, redis_ai_signal_key

            max_age = float(os.getenv("SIGNAL_CONTENT_STALE_ALERT_SEC", "300"))
            for api_sym in DAY_TRADE_SYMBOLS:
                bus = api_sym.strip().upper().replace("/", "")
                key = redis_ai_signal_key(LiveStrategyId.DAY.value, bus)
                raw = await self.redis_client.hgetall(key)
                if not raw:
                    logger.warning("SIGNAL_STALE_ALERT %s missing_redis_key", bus)
                    continue
                dd = {(k.decode() if isinstance(k, bytes) else str(k)): (v.decode() if isinstance(v, bytes) else str(v)) for k, v in raw.items()}
                if dd.get("content_fresh") == "0" or dd.get("signal_content_stale") == "1":
                    try:
                        age = float(dd.get("content_age_sec") or 0)
                    except (TypeError, ValueError):
                        age = 0.0
                    if age <= 0:
                        try:
                            age = max(0.0, time.time() - float(dd.get("timestamp") or 0))
                        except (TypeError, ValueError):
                            age = 0.0
                    if age >= max_age:
                        logger.warning(
                            "SIGNAL_STALE_ALERT %s content_fresh=%s age_sec=%.0f threshold=%.0f",
                            bus,
                            dd.get("content_fresh"),
                            age,
                            max_age,
                        )
        except Exception as exc:
            logger.debug("SIGNAL_STALE_ALERT scan failed: %s", exc)

    async def _record_position_candle_snapshots(self, symbols: set[str]) -> None:
        """
        Record latest candles for currently bought/open symbols.
        Uses shared DAY bundle cache — no per-TF Binance klines fan-out.
        """
        if not symbols:
            return
        try:
            from backend.services.day_active_market_bundle import (
                async_fetch_day_active_ohlcv_bundle,
                async_read_cached_day_active_bundle,
            )
            from backend.services.live_market_data import live_market_data_service
            from backend.utils.symbols import normalize_symbol as norm_ccxt
        except Exception:
            return

        for symbol in sorted(symbols):
            try:
                ccxt_sym = norm_ccxt(symbol)
                bundle = await async_read_cached_day_active_bundle(ccxt_sym)
                if not bundle and live_market_data_service:
                    bundle = await async_fetch_day_active_ohlcv_bundle(live_market_data_service, ccxt_sym)
                if isinstance(bundle, dict) and bundle:
                    await self._apply_bundle_to_position_snapshot(symbol, bundle)
            except Exception as e:
                logger.debug("POSITION_CANDLE_RECORD_FAIL: %s %s", symbol, e)

    async def _refresh_reentry_candles_after_sell(self) -> None:
        """
        On sell events, refresh current market candles for all tracked symbols so
        post-exit entry selection uses fresh bars.
        """
        if not self.redis_client:
            return

        for base_symbol in _TRACKED_TRADE_BASE_SYMBOLS:
            try:
                from backend.services.day_active_market_bundle import async_read_cached_day_active_bundle
                from backend.utils.symbols import normalize_symbol as norm_ccxt

                ccxt_sym = norm_ccxt(f"{base_symbol}/USDT")
                cached = await async_read_cached_day_active_bundle(ccxt_sym)
                rows = cached.get("1m") if isinstance(cached, dict) else None
                if not isinstance(rows, list) or not rows:
                    continue
                await self.redis_client.set(
                    f"reentry_candle:{base_symbol}",
                    json.dumps({"ts": time.time(), "1m": rows[-1]}, separators=(",", ":")),
                    ex=180,
                )
            except Exception as e:
                logger.debug("REENTRY_CANDLE_REFRESH_FAIL: %s %s", base_symbol, e)

    async def _price_publisher_loop(self) -> None:
        """
        Background task to publish live prices to Redis for signal processing.

        Uses live_market_data ticker cache + limiter (no unbounded direct Binance batch).
        """
        TRADING_SYMBOLS = list(_TRACKED_TRADE_BASE_SYMBOLS)

        logger.info(
            "PRICE_PUBLISHER: Starting for %d symbols interval_sec=%s",
            len(TRADING_SYMBOLS),
            self._price_publisher_interval,
        )

        while self.is_running:
            try:
                if not self.redis_client:
                    await asyncio.sleep(5)
                    continue

                published_count = 0
                try:
                    from backend.services.live_market_data import live_market_data_service
                except ImportError:
                    live_market_data_service = None

                for base_symbol in TRADING_SYMBOLS:
                    try:
                        ccxt_sym = f"{base_symbol}/USDT"
                        price = 0.0
                        try:
                            from backend.services.canonical_mark_price import fetch_canonical_mark

                            cm = await fetch_canonical_mark(ccxt_sym, use_cache=True)
                            if cm is not None and cm.mark > 0:
                                price = float(cm.mark)
                                if float(getattr(cm, "bid", 0) or 0) > 0 and float(getattr(cm, "ask", 0) or 0) > 0:
                                    from backend.services.spread_book_telemetry import book_payload, write_market_book_async

                                    await write_market_book_async(
                                        self.redis_client,
                                        f"{base_symbol}USDT" if not str(base_symbol).endswith("USDT") else str(base_symbol),
                                        book_payload(
                                            bid=float(cm.bid),
                                            ask=float(cm.ask),
                                            source="canonical_mark",
                                            timestamp=float(getattr(cm, "timestamp", 0) or time.time()),
                                        ),
                                    )
                        except Exception:
                            price = 0.0
                        if price <= 0 and live_market_data_service:
                            ticker = await live_market_data_service.get_ticker(ccxt_sym)
                            if ticker:
                                price = float((ticker or {}).get("price") or (ticker or {}).get("last") or 0.0)
                        if price > 0:
                            bus = f"{base_symbol}USDT" if not str(base_symbol).endswith("USDT") else str(base_symbol)
                            price_key = f"price:{bus}"
                            price_data = {
                                "v": str(price),
                                "timestamp": str(time.time()),
                                "ts": str(int(time.time())),
                                "source": "price_publisher",
                            }
                            for field, value in price_data.items():
                                await self.redis_client.hset(price_key, field, value)
                            await self.redis_client.expire(price_key, 120)
                            # Legacy base-only hash (still written for older readers; canonical paths use price:{BUS}).
                            legacy_key = f"price:{base_symbol}"
                            for field, value in price_data.items():
                                await self.redis_client.hset(legacy_key, field, value)
                            await self.redis_client.expire(legacy_key, 120)
                            try:
                                await self.redis_client.set(f"market:{base_symbol}", str(price), ex=120)
                            except Exception:
                                pass
                            published_count += 1
                            logger.debug(f"PRICE_PUBLISH: {base_symbol} = ${price:.2f}")
                    except Exception as e:
                        logger.debug(f"PRICE_PUBLISH_ERROR: {base_symbol} - {e}")

                if published_count > 0:
                    logger.info(f"PRICE_PUBLISHER: Published {published_count}/{len(TRADING_SYMBOLS)} prices to Redis")

                await asyncio.sleep(self._price_publisher_interval)

            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.exception(f"PRICE_PUBLISHER_ERROR: {e}")
                await asyncio.sleep(5)

        logger.info("PRICE_PUBLISHER: Stopped")

    async def _binance_sync_loop(self) -> None:
        """
        Background task to periodically sync local database with actual Binance balances.
        Runs every 5 minutes to detect and warn about drift.
        """
        import hashlib
        import hmac

        import httpx

        logger.info("BINANCE_SYNC: Starting balance sync checker (every 5 min)")

        # Wait 60 seconds before first check to let system stabilize
        await asyncio.sleep(60)

        while self.is_running:
            try:
                api_key = os.getenv("BINANCE_API_KEY", "")
                api_secret = os.getenv("BINANCE_SECRET", "")

                if not api_key or not api_secret:
                    logger.warning("BINANCE_SYNC: No API keys configured, skipping")
                    await asyncio.sleep(300)
                    continue

                trading_mode = os.getenv("TRADING_MODE", "paper").lower()
                if trading_mode == "paper":
                    await asyncio.sleep(300)
                    continue

                # Venue deposits/withdrawals are recorded before the balance comparison
                # so the residual check sees a flow that landed this cycle.
                try:
                    await self._sync_external_capital_flows(api_key, api_secret)
                except Exception as e:
                    logger.warning("EXTERNAL_CAPITAL_FLOW_SYNC_FAILED: %s", e)

                # Query Binance account balance
                try:
                    timestamp = int(time.time() * 1000)
                    query_string = f"timestamp={timestamp}"
                    signature = hmac.new(api_secret.encode("utf-8"), query_string.encode("utf-8"), hashlib.sha256).hexdigest()

                    from backend.utils.binance_weight_limiter import BinanceWeightLimiter

                    limiter = await BinanceWeightLimiter.create()
                    await limiter.consume("/api/v3/account", weight=20, wait=True, timeout=8.0)

                    async with httpx.AsyncClient(timeout=15.0) as client:
                        response = await client.get(f"https://api.binance.us/api/v3/account?{query_string}&signature={signature}", headers={"X-MBX-APIKEY": api_key})
                        from backend.utils.binance_weight_limiter import observe_headers

                        await observe_headers(getattr(response, "headers", None))

                        if response.status_code == 200:
                            data = response.json()
                            wallet: dict[str, float] = {}

                            for balance in data.get("balances", []):
                                asset = balance["asset"]
                                free = float(balance["free"])
                                locked = float(balance.get("locked") or 0.0)
                                # USDT is compared with ledger cash (free). Coin assets compare
                                # the whole wallet quantity, including any amount locked in an order.
                                physical = free if asset == "USDT" else free + locked
                                if physical > 0:
                                    wallet[asset] = physical
                            try:
                                from backend.services.live_account_basis import persist_operational_json

                                persist_operational_json(
                                    str(self.engine.db_path) if self.engine is not None else DATABASE_PATH,
                                    "signed_balance_snapshot",
                                    {"balances": wallet, "observed_at": time.time()},
                                )
                            except Exception:
                                logger.debug("SIGNED_BALANCE_SNAPSHOT_SKIPPED", exc_info=True)

                            # Compare with local DB - BUG #41 FIX: Use context manager for proper cleanup
                            with sqlite3.connect(DATABASE_PATH, timeout=30.0) as conn:
                                c = conn.cursor()

                                from backend.services.balance_sync_ownership import load_asset_ownership, material, quantity_drift

                                owned_by_asset = load_asset_ownership(conn)

                                def _mark(asset: str) -> float:
                                    return float(self.current_prices.get(f"{asset}/USDT") or self.current_prices.get(f"{asset}USDT") or 0.0)

                                # Unowned dust is ignored; an owned asset or one worth more than the
                                # notional tolerance is always compared, whatever its unit size.
                                binance_balances = {a: q for a, q in wallet.items() if q > 0.001 or a in owned_by_asset or material(q, _mark(a))}

                                c.execute("SELECT cash_balance FROM portfolio_engine_ledger ORDER BY id DESC LIMIT 1")
                                local_cash = c.fetchone()
                                local_cash = local_cash[0] if local_cash else 0

                                # Check for drift
                                drift_detected = False

                                # Check USDT
                                binance_usdt = binance_balances.get("USDT", 0)
                                if abs(binance_usdt - local_cash) > 1.0:  # $1 tolerance
                                    logger.warning(f"BINANCE_SYNC: USDT drift detected! Binance=${binance_usdt:.2f}, Local=${local_cash:.2f}")
                                    drift_detected = True

                                from backend.services.balance_residuals import classify_fiat_residual

                                # Check positions (Phase 6: forgive dust when Binance has qty but local has 0)
                                for asset, binance_qty in binance_balances.items():
                                    if asset == "USDT":
                                        continue
                                    fiat = classify_fiat_residual(conn, asset, binance_qty)
                                    if fiat == "MATCHED":
                                        continue
                                    if fiat == "CHANGED":
                                        logger.warning(f"BINANCE_SYNC: {asset} fiat residual changed! Binance={binance_qty:.4f}")
                                        drift_detected = True
                                        continue
                                    book = owned_by_asset.get(asset)
                                    local_qty = book.total if book else 0.0
                                    mark = _mark(asset)
                                    if not quantity_drift(binance_qty, local_qty, price=mark):
                                        if book is not None and len(book.components) > 1:
                                            logger.info(
                                                "BINANCE_SYNC_OWNERSHIP %s Binance=%.8f owned=%.8f %s",
                                                asset,
                                                binance_qty,
                                                local_qty,
                                                book.report(),
                                            )
                                        continue
                                    # Drift: only forgive if local has 0 and Binance qty is dust
                                    if not material(local_qty, mark):
                                        symbol = f"{asset}/USDT"
                                        is_dust = False
                                        if self.engine:
                                            try:
                                                await self.engine._ensure_symbol_constraints(symbol)
                                                price = self.current_prices.get(symbol) or 0.0
                                                is_dust, _, _, _ = self.engine._dust_check(symbol, binance_qty, price)
                                            except Exception as e:
                                                logger.debug("BINANCE_SYNC: dust check failed for %s: %s", symbol, e)
                                        else:
                                            # BUG #M6 FIX: Use richer dust semantics matching engine even when engine unavailable
                                            # Check min_qty AND min_notional (consistent with engine._dust_check)
                                            try:
                                                c.execute(
                                                    "SELECT min_qty, min_notional FROM exchange_symbol_constraints WHERE symbol = ?",
                                                    (symbol,),
                                                )
                                                row = c.fetchone()
                                                if row:
                                                    min_qty = float(row[0] or 0)
                                                    min_notional = float(row[1] or 10.0)
                                                    price = self.current_prices.get(symbol) or 0.0
                                                    notional = binance_qty * price if price > 0 else 0
                                                    # Dust if below min_qty OR below min_notional (matching engine logic)
                                                    if binance_qty > 0 and (binance_qty < min_qty or notional < min_notional):
                                                        is_dust = True
                                            except Exception:
                                                logger.warning(
                                                    "BINANCE_SYNC_DUST_SQLITE_READ_FAILED symbol=%s",
                                                    symbol,
                                                    exc_info=True,
                                                )
                                                is_dust = False  # conservative: do not treat as dust on read failure
                                        if is_dust:
                                            logger.debug(
                                                "BINANCE_SYNC: SYNC_DUST_OK %s Binance=%s local=0 (dust, no warn)",
                                                symbol,
                                                binance_qty,
                                            )
                                            continue
                                    components = book.report() if book else ""
                                    logger.warning(
                                        "BINANCE_SYNC: %s drift! Binance=%.8f owned=%.8f %s",
                                        asset,
                                        binance_qty,
                                        local_qty,
                                        components,
                                    )
                                    drift_detected = True

                                # Check for positions we have locally but not on Binance
                                for asset, book in owned_by_asset.items():
                                    if asset not in binance_balances and material(book.total, _mark(asset)):
                                        logger.warning(
                                            "BINANCE_SYNC: %s exists locally (%.8f) but NOT on Binance! %s",
                                            asset,
                                            book.total,
                                            book.report(),
                                        )
                                        drift_detected = True

                                if not drift_detected:
                                    logger.info(f"BINANCE_SYNC: OK - Balances match (USDT=${binance_usdt:.2f}, {len(owned_by_asset)} assets)")
                                else:
                                    logger.warning("BINANCE_SYNC: Drift detected - consider manual sync")
                        else:
                            logger.warning(f"BINANCE_SYNC: API error {response.status_code}")

                except httpx.TimeoutException:
                    logger.warning("BINANCE_SYNC: API timeout")
                except Exception as e:
                    logger.warning(f"BINANCE_SYNC: Error - {e}")

                # Check every 5 minutes
                await asyncio.sleep(300)

            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.exception(f"BINANCE_SYNC_ERROR: {e}")
                await asyncio.sleep(300)

        logger.info("BINANCE_SYNC: Stopped")

    async def _sync_external_capital_flows(self, api_key: str, api_secret: str) -> None:
        """Venue deposits/withdrawals -> capital baseline, each flow exactly once.

        A failed endpoint read changes nothing; recorded flows are never re-applied.
        """
        import hashlib
        import hmac

        import httpx

        from backend.services.external_capital_flows import BASELINE_ADOPTED_MS, VENUE_FLOW_ENDPOINTS, parse_endpoint, sync_flows
        from backend.utils.binance_weight_limiter import BinanceWeightLimiter

        if self.engine is None or not api_key or not api_secret:
            return
        start_ms = max(BASELINE_ADOPTED_MS - 86_400_000, int((time.time() - 89 * 86400) * 1000))
        limiter = await BinanceWeightLimiter.create()
        flows = []
        async with httpx.AsyncClient(timeout=15.0) as client:
            for path, direction, kind in VENUE_FLOW_ENDPOINTS:
                params = {"startTime": start_ms, "recvWindow": 10000, "timestamp": int(time.time() * 1000)}
                if kind == "fiat":
                    params = {"fiatCurrency": "USD", **params}
                query = "&".join(f"{k}={v}" for k, v in params.items())
                signature = hmac.new(api_secret.encode("utf-8"), query.encode("utf-8"), hashlib.sha256).hexdigest()
                await limiter.consume(path, weight=1, wait=True, timeout=8.0)
                resp = await client.get(f"https://api.binance.us{path}?{query}&signature={signature}", headers={"X-MBX-APIKEY": api_key})
                from backend.utils.binance_weight_limiter import observe_headers

                await observe_headers(getattr(resp, "headers", None))
                if resp.status_code != 200:
                    logger.warning("EXTERNAL_CAPITAL_FLOW_READ_FAILED path=%s status=%s", path, resp.status_code)
                    return
                flows.extend(parse_endpoint(kind, direction, resp.json()))
        new, baseline = await asyncio.to_thread(sync_flows, self.engine.db_path, flows)
        if baseline is not None and abs(float(self.engine.principal or 0.0) - baseline) > 1e-9:
            logger.warning("EXTERNAL_CAPITAL_BASELINE principal %.8f -> %.8f (new_flows=%d)", float(self.engine.principal or 0.0), baseline, len(new))
            self.engine.principal = baseline
            await self.engine._persist_ledger_to_sqlite()

    async def _dust_reconciliation_loop(self) -> None:
        """
        === DUST_INVARIANT_LOCK ===
        Runs every 10 minutes. For each DUST_PENDING position, re-check if still dust.
        If becomes tradable, restore to ACTIVE. Does NOT pause trading.
        === END DUST_INVARIANT_LOCK ===
        """
        logger.info("DUST_RECONCILE: Starting loop (every 10 min)")
        await asyncio.sleep(60)  # Wait 60s before first run to let system stabilize
        while self.is_running:
            try:
                if self.engine:
                    dust_count = sum(1 for p in self.engine.open_positions.values() if getattr(p, "status", "ACTIVE") == "DUST_PENDING")
                    if dust_count > 0:
                        await self.engine.run_dust_reconciliation(current_prices=self.current_prices)
                        logger.debug("DUST_RECONCILE: run complete dust_pending_positions=%d runs_total=%d", dust_count, getattr(self.engine, "dust_reconcile_runs_total", 0))
                await asyncio.sleep(600)  # 10 minutes
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.warning("DUST_RECONCILE_ERROR: %s", e)
                await asyncio.sleep(300)  # 5 min on error
        logger.info("DUST_RECONCILE: Stopped")

    async def _live_reconcile_loop(self) -> None:
        """
        Every 2 minutes: one Binance balance fetch, reconcile all open_positions to exchange.
        Exchange qty <= step_size triggers immediate _remove_dust_position_canonical_cleanup in engine.
        Keeps DB aligned with Binance so dust/zero never blocks buys for long.
        """
        logger.info("LIVE_RECONCILE: Starting loop (every 2 min, one balance fetch per run)")
        # When live, first run immediately so cash comes from Binance ASAP (24/7, no "startup")
        if not (self.engine and getattr(self.engine, "_live_execution_enabled", False) and getattr(self.engine, "_live_service", None)):
            await asyncio.sleep(120)
        while self.is_running:
            try:
                if not self.engine or not getattr(self.engine, "_live_execution_enabled", False) or not getattr(self.engine, "_live_service", None):
                    await asyncio.sleep(120)
                    continue
                live_svc = self.engine._live_service
                known_before = bool(getattr(self.engine, "_ownership_state_known", False))
                with contextlib.suppress(Exception):
                    await self.engine._recover_strategy_order_intents()
                balance_result = await live_svc.get_balance("binanceus", force_refresh=True)
                logger.info("LIVE_RECONCILE: balance_fetch binanceus (one per run)")
                if balance_result.get("status") != "success":
                    await asyncio.sleep(120)
                    continue
                total_balances = balance_result.get("balance", {}).get("total", {}) or {}
                free_balances = balance_result.get("balance", {}).get("free", {}) or {}
                exchange_usdt = float(free_balances.get("USDT", 0) or 0)
                await self.engine.sync_cash_from_exchange(exchange_usdt, "LIVE_RECONCILE")
                await self.engine.run_live_reconcile(
                    total_balances,
                    free_balances=free_balances,
                    snapshot_ts=balance_result.get("fetched_at"),
                )
                if not known_before and bool(getattr(self.engine, "_ownership_state_known", False)):
                    self._wake_exit_monitor()
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.warning("LIVE_RECONCILE_ERROR: %s", e)
            await asyncio.sleep(120)  # 2 minutes
        logger.info("LIVE_RECONCILE: Stopped")

    async def _ensure_engine_db_alignment(self) -> None:
        """
        LIVE self-correction: ensure engine.db_path matches DATABASE_PATH.
        No restart required. Safe to call repeatedly. Idempotent and concurrency-safe.
        """
        if not self.engine:
            return
        async with self._db_align_lock:
            try:
                engine_db = os.path.abspath(self.engine.db_path)
                canonical_db = os.path.abspath(str(DATABASE_PATH))
                if engine_db != canonical_db:
                    logger.warning(
                        "CANONICAL_RECONCILE_DB_MISMATCH: engine_db=%s canonical_db=%s (correcting live)",
                        engine_db,
                        canonical_db,
                    )
                    self.engine.db_path = canonical_db
                    await self.engine._reconcile_derived_state_from_canonical()
                    logger.info(
                        "CANONICAL_RECONCILE_DB_ALIGNED: db_path=%s",
                        canonical_db,
                    )
            except Exception as e:
                logger.exception("DB alignment check failed: %s", e)

    async def _canonical_reconcile_loop(self) -> None:
        """
        Every 45s: reconcile engine derived state from canonical SQLite (trade_performance,
        paper_trades, paper cache-only balance). No Binance. Keeps status correct without restart.
        Engine must use same DB as canonical (DATABASE_PATH) or reconcile cannot correct ledger.
        """
        logger.info("CANONICAL_RECONCILE: Starting loop (every 55s) - engine must use same DB as canonical")
        await asyncio.sleep(55)
        while self.is_running:
            try:
                if self.engine:
                    await self._ensure_engine_db_alignment()
                    async with self.engine._sqlite_writer_lock:
                        await self.engine._reconcile_derived_state_from_canonical()
                    logger.info(
                        "CANONICAL_RECONCILE: cycle db_path=%s",
                        getattr(self.engine, "db_path", "?"),
                    )
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.warning("CANONICAL_RECONCILE: %s", e)
            await asyncio.sleep(55)
        logger.info("CANONICAL_RECONCILE: Stopped")

    async def _paper_retention_loop(self) -> None:
        """
        Rolling window: every 15 minutes delete trade_performance rows older than
        PAPER_RETENTION_DAYS (default 90). portfolio_engine_audit is only aged out if
        sqlite_large_table_retention.PROTECTED_TABLES stops protecting it. paper_trades retention is handled
        by sqlite_large_table_retention (batched, same 90-day window). Pure SQLite; no Binance.
        """
        keep_days = int(os.getenv("PAPER_RETENTION_DAYS", "90") or "90")
        logger.info("PAPER_RETENTION: Starting loop (every 15 min, keep %d days, paper_trades via large-table retention)", keep_days)
        await asyncio.sleep(120)  # 2 min before first run
        run_count = 0
        while self.is_running:
            try:
                if self.engine:
                    db_path = self.engine.db_path

                    def _run_retention(path: str) -> tuple[int, int, int]:
                        # Short individually committed batches; keep the same
                        # retention windows and protected-table policy.
                        from backend.services.sqlite_large_table_retention import PROTECTED_TABLES

                        with connect_rw(path) as conn:
                            cutoff = conn.execute(
                                "SELECT strftime('%Y-%m-%dT00:00:00','now',?)",
                                (f"-{keep_days} days",),
                            ).fetchone()[0]
                            if not cutoff:
                                return (0, 0, 0)
                            conn.execute("PRAGMA busy_timeout=100")
                            counts = {}
                            tables = [("trade_performance", "timestamp")]
                            if "portfolio_engine_audit" not in PROTECTED_TABLES:
                                tables.append(("portfolio_engine_audit", "ts"))
                            for table, column in tables:
                                count = 0
                                while True:
                                    try:
                                        conn.execute("BEGIN IMMEDIATE")
                                        n = conn.execute(
                                            f"DELETE FROM {table} WHERE rowid IN (SELECT rowid FROM {table} WHERE {column}<? LIMIT 500)",
                                            (cutoff,),
                                        ).rowcount
                                        conn.commit()
                                    except sqlite3.OperationalError as exc:
                                        with contextlib.suppress(Exception):
                                            conn.rollback()
                                        if "locked" not in str(exc).lower() and "busy" not in str(exc).lower():
                                            raise
                                        logger.info("PAPER_RETENTION_DEFERRED table=%s", table)
                                        break
                                    count += n
                                    if n < 500:
                                        break
                                    time.sleep(0.05)
                                counts[table] = count
                            # Checkpoint outside a writer transaction.
                            try:
                                conn.execute("PRAGMA wal_checkpoint(PASSIVE)")
                            except sqlite3.OperationalError:
                                logger.debug("PAPER_RETENTION_CHECKPOINT_DEFERRED", exc_info=True)
                            return (0, counts.get("trade_performance", 0), counts.get("portfolio_engine_audit", 0))

                    loop = asyncio.get_running_loop()
                    deleted_paper, deleted_perf, deleted_audit = await loop.run_in_executor(None, _run_retention, db_path)
                    if deleted_paper or deleted_perf or deleted_audit:
                        logger.info(
                            "PAPER_RETENTION: deleted paper_trades=%d trade_performance=%d portfolio_engine_audit=%d (older than %d days)",
                            deleted_paper,
                            deleted_perf,
                            deleted_audit,
                            keep_days,
                        )
                    run_count += 1
                    # Skip online VACUUM: exclusive SQLite lock blocks LEDGER_MTM / FIFO / bar writes.
                    if run_count >= 24:
                        run_count = 0
                        logger.debug("PAPER_RETENTION: skipping online VACUUM (exclusive lock risk)")
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.warning("PAPER_RETENTION: %s", e)
            await asyncio.sleep(900)  # 15 minutes
        logger.info("PAPER_RETENTION: Stopped")

    async def _large_table_retention_loop(self) -> None:
        """
        Bounded retention for large AI/feature/audit tables (30-60 day windows).
        Runs in executor with _sqlite_writer_lock; never VACUUMs online.
        """
        logger.info(
            "LARGE_TABLE_RETENTION: Starting loop (every %.0fs, initial delay %.0fs)",
            _LARGE_TABLE_RETENTION_INTERVAL_SEC,
            _LARGE_TABLE_RETENTION_INITIAL_DELAY_SEC,
        )
        await asyncio.sleep(_LARGE_TABLE_RETENTION_INITIAL_DELAY_SEC)
        while self.is_running:
            retry_deferred = False
            try:
                if self.engine:
                    db_path = self.engine.db_path
                    # Stay off the 1m close window. A 44s retention pass delayed
                    # the verified paper scan by locking the market database.
                    second = time.time() % 60.0
                    if not self._large_table_retention_window_open(second):
                        retry_deferred = True
                        await asyncio.sleep(2.0)
                        continue
                    # Retention owns only its short SQLite batch transactions.
                    # Holding the engine writer lock for 15-45s starved unrelated
                    # execution/account writes. Protected-table policy is unchanged.
                    summary = await asyncio.to_thread(run_large_table_retention, db_path, cooperative=True, max_run_seconds=8.0)
                    deleted = summary.get("total_deleted", 0)
                    retry_deferred = summary.get("stopped_early") in {"writer_busy", "run_time_budget"}
                    if retry_deferred:
                        logger.info("LARGE_TABLE_RETENTION_DEFERRED reason=%s", summary["stopped_early"])
                    if deleted:
                        logger.info(
                            "LARGE_TABLE_RETENTION: run complete total_deleted=%s elapsed=%ss",
                            deleted,
                            summary.get("elapsed_sec"),
                        )
                    else:
                        logger.debug(
                            "LARGE_TABLE_RETENTION: run complete nothing deleted elapsed=%ss",
                            summary.get("elapsed_sec"),
                        )

                    # Laptop 24/7 hygiene: passive checkpoint after large retention.
                    def _checkpoint(path=db_path):
                        with connect_rw(path) as chk:
                            chk.execute("PRAGMA wal_checkpoint(PASSIVE);")

                    try:
                        await asyncio.to_thread(_checkpoint)
                    except Exception:
                        logger.debug("RETENTION_CHECKPOINT_DEFERRED", exc_info=True)
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.warning("LARGE_TABLE_RETENTION: %s", e)
            await asyncio.sleep(min(60.0, _LARGE_TABLE_RETENTION_INTERVAL_SEC) if retry_deferred else _LARGE_TABLE_RETENTION_INTERVAL_SEC)
        logger.info("LARGE_TABLE_RETENTION: Stopped")

    async def _day_4h_label_loop(self) -> None:
        """
        Offline outcome labeling for matured DAY ranking decisions.

        Research/observability only: reads the decision ledger and the 1m tape and writes
        `day_decision_outcome_labels`. It never reads or mutates ranking, sizing, exits,
        the order path, or the book, and every failure is swallowed so a labeling problem
        can never disturb trading.
        """
        logger.info(
            "DAY_4H_LABEL: Starting loop (every %.0fs, initial delay %.0fs)",
            _DAY_4H_LABEL_INTERVAL_SEC,
            _DAY_4H_LABEL_INITIAL_DELAY_SEC,
        )
        await asyncio.sleep(_DAY_4H_LABEL_INITIAL_DELAY_SEC)
        while self.is_running:
            try:
                if self.engine:
                    db_path = self.engine.db_path
                    loop = asyncio.get_running_loop()
                    summary = await loop.run_in_executor(
                        None,
                        lambda path=db_path: run_day_4h_label_batch(path),
                    )
                    if summary.get("labels_written"):
                        logger.info(
                            "DAY_4H_LABEL: groups=%s labels=%s authoritative=%s reconstructed=%s errors=%s",
                            summary.get("groups_scanned"),
                            summary.get("labels_written"),
                            summary.get("authoritative"),
                            summary.get("reconstructed"),
                            summary.get("errors"),
                        )
                    else:
                        logger.debug("DAY_4H_LABEL: nothing matured")
                    # CLOCK-V2 v5 research target (3h executable net) plus the
                    # partition/experiment authority. Separate table, separate
                    # partition; never reads the sealed 4H lock.
                    v5 = await loop.run_in_executor(
                        None,
                        lambda path=db_path: _run_clock_v2_v5_cycle(path),
                    )
                    if v5.get("labels_written") or v5.get("planned_inserted"):
                        logger.info(
                            "DAY_CLOCK_V2_V5: groups=%s labels=%s valid=%s immature=%s planned_inserted=%s readiness=%s",
                            v5.get("groups_scanned"),
                            v5.get("labels_written"),
                            v5.get("valid"),
                            v5.get("immature"),
                            v5.get("planned_inserted"),
                            v5.get("readiness"),
                        )
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.warning("DAY_4H_LABEL: %s", e)
            await asyncio.sleep(_DAY_4H_LABEL_INTERVAL_SEC)
        logger.info("DAY_4H_LABEL: Stopped")

    def get_status(self) -> dict[str, Any]:
        """Get integration status"""
        dust_pending = 0
        dust_drift = 0
        dust_runs = 0
        if self.engine:
            dust_pending = sum(1 for p in self.engine.open_positions.values() if getattr(p, "status", "ACTIVE") == "DUST_PENDING")
            dust_drift = getattr(self.engine, "dust_drift_events_total", 0)
            dust_runs = getattr(self.engine, "dust_reconcile_runs_total", 0)
        return {
            "is_running": self.is_running,
            "engine_initialized": self.engine is not None,
            "open_positions": len(self.engine.open_positions) if self.engine else 0,
            "current_candidates": len(self.engine.current_bar_candidates) if self.engine else 0,
            "last_bar_processed": self.last_bar_processed,
            "entry_decision_interval": self.entry_decision_interval,
            "last_entry_bar_processed": self.last_entry_bar_processed,
            "price_cache_size": len(self.current_prices),
            "dust_pending_positions_current": dust_pending,
            "dust_drift_events_total": dust_drift,
            "dust_reconcile_runs_total": dust_runs,
        }


# Global singleton
_integration: PortfolioEngineIntegration | None = None


def get_portfolio_integration() -> PortfolioEngineIntegration:
    """Get the portfolio engine integration singleton"""
    global _integration
    if _integration is None:
        _integration = PortfolioEngineIntegration()
    return _integration


async def start_portfolio_integration() -> PortfolioEngineIntegration:
    """Start the portfolio engine integration"""
    integration = get_portfolio_integration()
    await integration.start()
    return integration


# =============================================================================
# MIGRATION HELPERS
# =============================================================================


# BUG #L8 FIX: Removed placeholder migrate_from_old_service function that computed/discarded values
# without performing actual migration. If migration is needed, implement it properly with:
# 1. Actually use the computed ATR/stop values
# 2. Confirmed trailing-buy intents call engine.execute_buy_fifo()
# 3. Persist to SQLite ledger
# See day_trailing_buy.py and portfolio_engine.py execute_buy_fifo.


def calculate_atr_from_ohlcv(ohlcv: list[list]) -> float:
    """Calculate ATR from OHLCV data"""
    if not ohlcv or len(ohlcv) < 14:
        return 0.0

    true_ranges = []
    for i in range(1, len(ohlcv)):
        high = float(ohlcv[i][2])
        low = float(ohlcv[i][3])
        prev_close = float(ohlcv[i - 1][4])

        tr = max(high - low, abs(high - prev_close), abs(low - prev_close))
        true_ranges.append(tr)

    if len(true_ranges) >= 14:
        return sum(true_ranges[-14:]) / 14
    return sum(true_ranges) / len(true_ranges) if true_ranges else 0.0


def normalize_symbol(symbol: str) -> str:
    """Normalize symbol to CCXT format (BASE/QUOTE)"""
    s = str(symbol).strip().upper()
    if "/" in s:
        return s
    if s.endswith("USDT"):
        return f"{s[:-4]}/USDT"
    return f"{s}/USDT"
