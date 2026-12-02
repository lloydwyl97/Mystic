"""
backend/services/live_market_data.py

Live Market Data Service (Binance.US only, Top-10 enforced)
- Works with or without API keys (public endpoints if no keys)
- Async-friendly: ccxt sync calls are offloaded via asyncio.to_thread
- Exposes:
    - watchlist_ccxt  -> ["BTC/USDT", ...]  (for ccxt methods / other services)
    - watchlist_pairs -> ["BTCUSDT", ...]   (Binance pair format)
- Provides:
    start(), stop(), get_live_data(), get_ticker(), get_ohlcv(),
    get_order_book(), get_candlestick_data(), get_historical_data(), get_market_overview()
"""

from __future__ import annotations

import asyncio
import logging
import os
import random
import socket
import threading
import time
from datetime import datetime, timezone
from typing import Any

import ccxt
import httpx
from dotenv import load_dotenv

try:
    from backend.services.canonical_http_client import canonical_http_client
except ImportError:
    canonical_http_client = None

from backend.config.mystic_api_schedule import (
    AI_OHLCV_TARGET_WEIGHT_PER_MIN,
    AI_TICKER_TARGET_WEIGHT_PER_MIN,
    LIVE_OHLCV_INTERVAL_SEC,
    LIVE_TICKER_INTERVAL_SEC,
)
from backend.config.trading_universe import EXCHANGE_ID
from backend.config.trading_universe import TRADING_SYMBOLS as TOP10_BINANCEUS_DEFAULT
from backend.services.task_manager import task_manager
from backend.utils.binance_weight_limiter import (
    LIMITER_CONSUME_TIMEOUT_CRITICAL,
    LIMITER_CONSUME_TIMEOUT_LOOP,
    OHLCV_STALE_FALLBACK_MAX_AGE_SEC,
    BinanceWeightLimiter,
    CircuitOpenError,
    RateLimitedError,
)
from backend.utils.position_keys import venue_symbol

# Optional imports - try at top level
try:
    from backend.utils.symbols import to_ccxt_symbol, to_display_symbol, to_exchange_symbol
except (ImportError, ModuleNotFoundError, AttributeError, ValueError, TypeError, RuntimeError):
    to_ccxt_symbol = None
    to_display_symbol = None
    to_exchange_symbol = None

logger = logging.getLogger(__name__)

CCXT_AVAILABLE = True
load_dotenv()

logger = logging.getLogger(__name__)
if not logger.handlers:
    logging.basicConfig(level=logging.INFO)

# Transient REST failures retry. Programmer errors and cancellation do not.
MARKET_DATA_TRANSPORT_BACKOFF_START_SEC = 1.0
MARKET_DATA_TRANSPORT_BACKOFF_CAP_SEC = 30.0


def is_transient_market_data_transport_error(exc: BaseException) -> bool:
    """True for a network/timeout/5xx failure the REST pollers can retry."""
    if isinstance(exc, (asyncio.CancelledError, KeyboardInterrupt, SystemExit)):
        return False
    if isinstance(exc, httpx.HTTPStatusError):
        response = getattr(exc, "response", None)
        status = int(getattr(response, "status_code", 0) or 0)
        return status >= 500
    return isinstance(exc, (httpx.TransportError, TimeoutError, ConnectionError, socket.gaierror))


def next_market_data_transport_backoff(current: float) -> float:
    """Double the pause, starting at 1s and never exceeding the cap."""
    cur = float(current or 0.0)
    if cur <= 0.0:
        return MARKET_DATA_TRANSPORT_BACKOFF_START_SEC
    return min(MARKET_DATA_TRANSPORT_BACKOFF_CAP_SEC, cur * 2.0)


def _to_ccxt_symbol(s: str) -> str:
    """Normalize to ccxt format (BTC/USDT)."""
    if to_ccxt_symbol is None:
        msg = "to_ccxt_symbol not available"
        raise RuntimeError(msg)

    return to_ccxt_symbol(venue_symbol(s))


_PUBLIC_BOOK_CLIENT: Any = None
_PUBLIC_BOOK_LOCK = threading.Lock()


def _fetch_public_order_book(symbol: str, limit: int) -> tuple[dict[str, Any], float, float, Any]:
    """One reused public client, so a depth read does not first reload every market.

    Serialized so ``lastRestRequestTimestamp`` belongs to this call's request.
    """
    global _PUBLIC_BOOK_CLIENT
    with _PUBLIC_BOOK_LOCK:
        if _PUBLIC_BOOK_CLIENT is None:
            _PUBLIC_BOOK_CLIENT = ccxt.binanceus({"enableRateLimit": True, "options": {"defaultType": "spot"}})
        client = _PUBLIC_BOOK_CLIENT
        try:
            call_started = time.time()
            ob = client.fetch_order_book(symbol, limit)
            received_ts = time.time()
        except Exception:
            _PUBLIC_BOOK_CLIENT = None
            raise
        return ob, call_started, received_ts, getattr(client, "lastRestRequestTimestamp", None)


def warm_public_book_client() -> bool:
    """Pre-load Binance.US public market metadata off the live entry hot path.

    Without startup warming, the first ``fetch_order_book`` after process start
    synchronously executes ``/api/v3/exchangeInfo`` (~780ms) inside ``run_protected_preflight``.
    """
    global _PUBLIC_BOOK_CLIENT
    from backend.utils.binance_weight_limiter import observe_headers_sync, try_consume_sync

    with _PUBLIC_BOOK_LOCK:
        if _PUBLIC_BOOK_CLIENT is not None and getattr(_PUBLIC_BOOK_CLIENT, "markets", None):
            return True
        if not try_consume_sync("/api/v3/exchangeInfo", 20, "background"):
            return False
        if _PUBLIC_BOOK_CLIENT is None:
            _PUBLIC_BOOK_CLIENT = ccxt.binanceus({"enableRateLimit": True, "options": {"defaultType": "spot"}})
        started = time.time()
        try:
            _PUBLIC_BOOK_CLIENT.load_markets()
            observe_headers_sync(getattr(_PUBLIC_BOOK_CLIENT, "last_response_headers", None), started_at=started)
            return True
        except Exception:
            _PUBLIC_BOOK_CLIENT = None
            return False


def _to_binance_pair(s: str) -> str:
    """Normalize to Binance pair without slash, default quote USDT."""
    if to_ccxt_symbol is None or to_exchange_symbol is None:
        msg = "symbol conversion functions not available"
        raise RuntimeError(msg)

    return to_exchange_symbol(to_ccxt_symbol(venue_symbol(s)))


def _safe_float(v: Any, default: float = 0.0) -> float:
    if v in (None, False, True):
        return default
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


class LiveMarketDataService:
    """Binance.US-only live market data service."""

    def __init__(self) -> None:
        from backend.utils.binance_credentials import get_binance_us_credentials

        api_key, secret = get_binance_us_credentials()

        # Use CCXT for Binance US API calls (recommended for trading platforms)
        self.base_url = "https://api.binance.us/api/v3"
        self.api_key = api_key
        self.secret = secret
        self.authenticated = bool(api_key and secret)

        # Initialize CCXT Binance US client
        if CCXT_AVAILABLE:
            self.binance = ccxt.binanceus(
                {
                    "apiKey": api_key if api_key else None,
                    "secret": secret if secret else None,
                    "enableRateLimit": True,
                    "options": {"defaultType": "spot"},
                },
            )
            logger.info("CCXT Binance US client initialized")
        else:
            self.binance = None
            logger.error("CCXT not available - market data service will not work!")

        if self.authenticated:
            logger.info("Binance US API keys configured (using CCXT for API calls)")
        else:
            logger.info("No API keys configured, using public endpoints only")

        # Build watchlist from env (BINANCE_US_TOP10_SYMBOLS) or fallback to default Top-10
        raw = os.getenv("BINANCE_US_TOP10_SYMBOLS", "")
        items = [x for x in (p.strip() for p in raw.split(",")) if x] if raw.strip() else TOP10_BINANCEUS_DEFAULT

        # Normalize both formats
        self.watchlist_pairs: list[str] = [_to_binance_pair(s) for s in items]
        self.watchlist_ccxt: list[str] = [_to_ccxt_symbol(s) for s in items]

        # Add watchlist_human for app_factory compatibility (display format: BTC-USD)
        if to_display_symbol is None:
            msg = "to_display_symbol not available"
            raise RuntimeError(msg)

        self.watchlist_human: list[str] = [to_display_symbol(ccxt_sym) for ccxt_sym in self.watchlist_ccxt]

        # Loop cadence / budgeting — see backend/config/mystic_api_schedule.py
        self.ticker_interval = LIVE_TICKER_INTERVAL_SEC
        self.ohlcv_interval = LIVE_OHLCV_INTERVAL_SEC
        self.ticker_weight_per_min = AI_TICKER_TARGET_WEIGHT_PER_MIN
        self.ohlcv_weight_per_min = AI_OHLCV_TARGET_WEIGHT_PER_MIN
        self.ticker_max_conc = int(os.getenv("AI_TICKER_MAX_CONCURRENCY", "8"))
        self.ohlcv_max_conc = int(os.getenv("AI_OHLCV_MAX_CONCURRENCY", "2"))

        # Internal state
        self._running = False
        self._tasks: list[asyncio.Task] = []
        self._lock = asyncio.Lock()
        self._ticker_cache: dict[str, dict] = {}  # key: "BTC/USDT"
        self._ticker_cache_at: dict[str, float] = {}
        self.ticker_cache_ttl_sec = float(os.getenv("LIVE_TICKER_CACHE_TTL_SEC", "30"))
        self._ohlcv_cache: dict[str, list] = {}  # key: "BTC/USDT" (1m loop cache)
        self._ohlcv_tf_cache: dict[tuple[str, str, int], tuple[float, list]] = {}
        self._ohlcv_fetch_failures: int = 0
        self._ohlcv_fetch_success: int = 0
        self._ohlcv_stale_fallback_used: int = 0
        self._ticker_idx = 0
        self._ohlcv_idx = 0
        self._ticker_transport_backoff = 0.0
        self._ohlcv_transport_backoff = 0.0
        self._limiter: BinanceWeightLimiter | None = None
        self._limiter_lock = asyncio.Lock()
        self._cache_guard: Any | None = None
        self._writer_lock: Any | None = None

    async def _persist_latest_1m_candle(self, ccxt_symbol: str, ohlcv: list) -> bool:
        """Hand 1m REST rows to the single canonical candle writer."""
        if not ohlcv:
            return False
        try:
            from backend.services.canonical_candle_pipeline import canonical_candle_pipeline

            klines = []
            for row in ohlcv:
                if not isinstance(row, (list, tuple)) or len(row) < 6:
                    continue
                ts = int(row[0])
                if ts < 10_000_000_000:
                    ts *= 1000
                klines.append([ts, row[1], row[2], row[3], row[4], row[5]])
            if not klines:
                return False
            await canonical_candle_pipeline.ingest_klines(ccxt_symbol, "1m", klines, persist=True)
            return True
        except Exception as exc:
            logger.debug("canonical 1m persist failed %s: %s", ccxt_symbol, exc)
            return False

    async def _mark_market_heartbeat(self) -> None:
        if self._cache_guard is None:
            return
        try:
            await self._cache_guard.mark_market_update("live_market_data")
        except Exception as exc:
            logger.debug("market_data:last_update write failed: %s", exc)

    # ---------------- lifecycle ----------------

    async def start(self) -> None:
        if self._running:
            return
        try:
            # Skip load_markets for Binance.US as it doesn't support margin endpoints
            # and causes 404 errors on /sapi/v1/margin/allAssets
            logger.info("Skipping load_markets for Binance.US (margin endpoints not supported)")
        except (ValueError, TypeError, AttributeError, KeyError, IndexError, RuntimeError) as e:
            logger.warning(f"load_markets failed (continuing): {e}")

        try:
            from backend.utils.cache_guard import CacheGuard

            self._cache_guard = await CacheGuard.create()
        except Exception as exc:
            logger.warning("CacheGuard init failed (heartbeat disabled): %s", exc)
            self._cache_guard = None

        from backend.config.redis_config import get_shared_redis_async
        from backend.utils.redis_helpers import WRITER_ROLES, WriterLock

        redis_client = get_shared_redis_async()
        if redis_client is None:
            raise RuntimeError("Redis unavailable for market-data writer lock")
        self._writer_lock = WriterLock(WRITER_ROLES["MARKET_DATA"], redis_client)
        await self._writer_lock.acquire()
        self._running = True

        self._tasks = [
            await task_manager.create_task(self._ticker_loop(), name="live_market_data:ticker_loop"),
            await task_manager.create_task(self._ohlcv_loop(), name="live_market_data:ohlcv_loop"),
        ]
        from backend.config.research_flags import cross_venue_research_enabled

        if cross_venue_research_enabled():
            self._tasks.append(await task_manager.create_task(self._external_discovery(), name="live_market_data:external_discovery"))
        try:
            from backend.services.canonical_candle_pipeline import canonical_candle_pipeline

            await canonical_candle_pipeline.start()
        except Exception as exc:
            logger.warning("canonical candle pipeline start failed: %s", exc)
        from backend.config.research_flags import cross_venue_research_enabled

        if cross_venue_research_enabled():
            logger.info("LiveMarketDataService started (Binance.US books; Coinbase and Kraken research on)")
        else:
            logger.info("LiveMarketDataService started (Binance.US books; outside-venue research off)")

    async def _external_discovery(self) -> None:
        """Outside-venue prices. A socket failure stays in this task."""
        try:
            from backend.services.external_venue_feed import external_discovery_loop

            await external_discovery_loop()
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.warning("external discovery stopped", exc_info=True)

    async def _get_limiter(self) -> BinanceWeightLimiter:
        """Return shared Binance weight limiter for market data REST calls."""
        if self._limiter is not None:
            return self._limiter

        async with self._limiter_lock:
            if self._limiter is None:
                self._limiter = await BinanceWeightLimiter.create()
        return self._limiter

    def _ohlcv_cache_key(self, ccxt_symbol: str, timeframe: str, limit: int) -> tuple[str, str, int]:
        return (_to_ccxt_symbol(ccxt_symbol), str(timeframe), int(limit))

    def _stale_ohlcv_fallback(self, key: tuple[str, str, int]) -> list | None:
        cached = self._ohlcv_tf_cache.get(key)
        if not cached:
            return None
        fetched_at, rows = cached
        age = time.time() - fetched_at
        if age > OHLCV_STALE_FALLBACK_MAX_AGE_SEC or not rows:
            return None
        logger.info(
            "OHLCV_STALE_FALLBACK %s %s limit=%s age_sec=%.1f rows=%d",
            key[0],
            key[1],
            key[2],
            age,
            len(rows),
        )
        return list(rows)

    def _store_ohlcv_cache(self, key: tuple[str, str, int], rows: list) -> None:
        if rows:
            self._ohlcv_tf_cache[key] = (time.time(), list(rows))

    async def stop(self) -> None:
        self._running = False
        for t in self._tasks:
            if not t.done():
                t.cancel()
        self._tasks.clear()
        if self._writer_lock is not None:
            await self._writer_lock.release()
            self._writer_lock = None
        try:
            from backend.services.canonical_candle_pipeline import canonical_candle_pipeline

            await canonical_candle_pipeline.stop()
        except Exception as exc:
            logger.debug("canonical candle pipeline stop: %s", exc)
        logger.info("LiveMarketDataService stopped")

    # ---------------- loops ----------------

    def _poll_pause(
        self,
        *,
        interval: float,
        elapsed: float,
        backoff: float,
        transport_failed: bool,
        succeeded: bool,
    ) -> tuple[float, float]:
        """Normal cadence on success. Bounded backoff only when the whole cycle failed."""
        if transport_failed and not succeeded:
            backoff = next_market_data_transport_backoff(backoff)
        elif succeeded:
            backoff = 0.0
        pause = max(0.0, float(interval) - elapsed)
        if transport_failed and not succeeded:
            pause = max(pause, backoff)
        return pause, backoff

    def _log_transport_cycle(self, loop_name: str, errors: list[str]) -> None:
        if not errors:
            return
        # Class name and count only. Exception text can contain the request URL.
        logger.warning("LIVE_MD_%s_TRANSPORT failures=%s error=%s", loop_name, len(errors), errors[0])

    async def _ticker_loop(self) -> None:
        # Startup jitter to prevent synchronized bursts after restart
        await asyncio.sleep(2.0 + random.random() * 2.0)
        while self._running:
            t0 = time.time()
            transport_errors: list[str] = []
            succeeded = False
            try:
                # Check if CCXT client is available
                if not self.binance:
                    logger.error("CCXT binance client not initialized, cannot fetch market data")
                    await asyncio.sleep(self.ticker_interval)
                    continue

                symbols = self.watchlist_ccxt
                total = len(symbols)
                if total == 0:
                    await asyncio.sleep(self.ticker_interval)
                    continue

                allowed = max(1, int(self.ticker_weight_per_min * (self.ticker_interval / 60.0)))
                start = self._ticker_idx % total
                end = start + allowed
                batch = symbols[start:end] if end <= total else (symbols[start:] + symbols[: (end % total)])
                self._ticker_idx = (start + allowed) % total
                limiter = await self._get_limiter()

                sem = asyncio.Semaphore(max(1, self.ticker_max_conc))

                async def _fetch(sym: str, semaphore=sem, limiter=limiter, errors=transport_errors) -> None:
                    nonlocal succeeded
                    try:
                        async with semaphore:
                            # Use direct Binance US API call instead of CCXT to avoid margin endpoint issues
                            # Convert symbol format (BTC/USDT -> BTCUSDT)
                            api_symbol = sym.replace("/", "")

                            url = "https://api.binance.us/api/v3/ticker/24hr"
                            params = {"symbol": api_symbol}

                            await limiter.consume(
                                "/api/v3/ticker/24hr",
                                weight=2,
                                wait=True,
                                timeout=LIMITER_CONSUME_TIMEOUT_LOOP,
                            )
                            started = time.time()
                            async with httpx.AsyncClient() as client:
                                response = await client.get(url, params=params, timeout=10.0)
                                from backend.utils.binance_weight_limiter import observe_headers

                                await observe_headers(getattr(response, "headers", None), started_at=started)
                                response.raise_for_status()
                                data = response.json()

                            # Convert to CCXT format
                            ticker_data = {
                                "symbol": sym,
                                "last": float(data.get("lastPrice", 0)),
                                "bid": float(data.get("bidPrice", 0)),
                                "ask": float(data.get("askPrice", 0)),
                                "high": float(data.get("highPrice", 0)),
                                "low": float(data.get("lowPrice", 0)),
                                "volume": float(data.get("volume", 0)),
                                "quoteVolume": float(data.get("quoteVolume", 0)),
                                "change": float(data.get("priceChange", 0)),
                                "percentage": float(data.get("priceChangePercent", 0)),
                                "timestamp": int(data.get("closeTime", 0)),
                            }

                            async with self._lock:
                                self._ticker_cache[sym] = ticker_data
                                self._ticker_cache_at[sym] = time.time()
                            succeeded = True
                            logger.debug(f"Fetched ticker for {sym}: ${ticker_data.get('last', 0)}")
                    except asyncio.CancelledError:
                        raise
                    except (RateLimitedError, CircuitOpenError) as e:
                        logger.warning("Rate limited fetching ticker for %s: %s", sym, e)
                    except (ValueError, TypeError, AttributeError, KeyError, IndexError, RuntimeError) as e:
                        # Handle API key errors gracefully
                        if "Invalid Api-Key ID" in str(e) or "API-key format invalid" in str(e):
                            logger.warning(f"[WARNING] Ticker fetch disabled for {sym}: API key issue - {e}")
                        else:
                            logger.debug(f"ticker fetch failed {sym}: {e}")
                    except Exception as exc:
                        if not is_transient_market_data_transport_error(exc):
                            raise
                        errors.append(type(exc).__name__)

                tasks = [await task_manager.create_task(_fetch(s), name="live_market_data:ticker_fetch") for s in batch]
                await asyncio.gather(*tasks)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                if not is_transient_market_data_transport_error(exc):
                    raise
                transport_errors.append(type(exc).__name__)
            finally:
                self._log_transport_cycle("TICKER", transport_errors)
                elapsed = max(0.0, time.time() - t0)
                pause, self._ticker_transport_backoff = self._poll_pause(
                    interval=self.ticker_interval,
                    elapsed=elapsed,
                    backoff=self._ticker_transport_backoff,
                    transport_failed=bool(transport_errors),
                    succeeded=succeeded,
                )
                await asyncio.sleep(pause)

    async def _ohlcv_loop(self) -> None:
        while self._running:
            t0 = time.time()
            transport_errors: list[str] = []
            succeeded = False
            persisted_any = False
            try:
                # Check if CCXT client is available
                if not self.binance:
                    logger.error("CCXT binance client not initialized, cannot fetch OHLCV data")
                    await asyncio.sleep(self.ohlcv_interval)
                    continue

                symbols = self.watchlist_ccxt
                total = len(symbols)
                if total == 0:
                    await asyncio.sleep(self.ohlcv_interval)
                    continue

                allowed = max(1, int(self.ohlcv_weight_per_min * (self.ohlcv_interval / 60.0)))
                start = self._ohlcv_idx % total
                end = start + allowed
                batch = symbols[start:end] if end <= total else (symbols[start:] + symbols[: (end % total)])
                self._ohlcv_idx = (start + allowed) % total
                limiter = await self._get_limiter()

                sem = asyncio.Semaphore(max(1, self.ohlcv_max_conc))

                async def _fetch(sym: str, semaphore=sem, limiter=limiter, errors=transport_errors) -> None:
                    nonlocal persisted_any, succeeded
                    try:
                        async with semaphore:
                            # Use direct Binance US API call instead of CCXT to avoid margin endpoint issues
                            # Convert symbol format (BTC/USDT -> BTCUSDT)
                            api_symbol = sym.replace("/", "")

                            url = "https://api.binance.us/api/v3/klines"
                            params = {
                                "symbol": api_symbol,
                                "interval": "1m",
                                "limit": 300,
                            }

                            await limiter.consume(
                                "/api/v3/klines",
                                weight=2,
                                wait=True,
                                timeout=LIMITER_CONSUME_TIMEOUT_LOOP,
                            )
                            started = time.time()
                            async with httpx.AsyncClient() as client:
                                response = await client.get(url, params=params, timeout=10.0)
                                from backend.utils.binance_weight_limiter import observe_headers

                                await observe_headers(getattr(response, "headers", None), started_at=started)
                                response.raise_for_status()
                                klines_data = response.json()

                            # Convert to CCXT format
                            ohlcv = []
                            for kline in klines_data:
                                ohlcv.append(
                                    [
                                        int(kline[0]),  # timestamp
                                        float(kline[1]),  # open
                                        float(kline[2]),  # high
                                        float(kline[3]),  # low
                                        float(kline[4]),  # close
                                        float(kline[5]),  # volume
                                    ],
                                )

                            async with self._lock:
                                self._ohlcv_cache[sym] = ohlcv
                            succeeded = True
                            if await self._persist_latest_1m_candle(sym, ohlcv):
                                persisted_any = True
                            logger.debug(f"Fetched {len(ohlcv)} candles for {sym}")
                    except asyncio.CancelledError:
                        raise
                    except (RateLimitedError, CircuitOpenError) as e:
                        logger.warning("Rate limited fetching klines for %s: %s", sym, e)
                    except (ValueError, TypeError, AttributeError, KeyError, IndexError, RuntimeError) as e:
                        # Handle API key errors gracefully
                        if "Invalid Api-Key ID" in str(e) or "API-key format invalid" in str(e):
                            logger.warning(f"[WARNING] OHLCV fetch disabled for {sym}: API key issue - {e}")
                        else:
                            logger.debug(f"ohlcv fetch failed {sym}: {e}")
                    except Exception as exc:
                        if not is_transient_market_data_transport_error(exc):
                            raise
                        errors.append(type(exc).__name__)

                tasks = [await task_manager.create_task(_fetch(s), name="live_market_data:ohlcv_fetch") for s in batch]
                await asyncio.gather(*tasks)
                if persisted_any:
                    await self._mark_market_heartbeat()
                try:
                    from backend.services.task_health_monitor import beat

                    await beat(
                        "live_market_data:ohlcv_loop",
                        self._cache_guard.r if self._cache_guard else None,
                        extra={"batch_size": len(batch), "persisted_any": persisted_any},
                    )
                except Exception:
                    pass
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                if not is_transient_market_data_transport_error(exc):
                    raise
                transport_errors.append(type(exc).__name__)
            finally:
                self._log_transport_cycle("OHLCV", transport_errors)
                elapsed = max(0.0, time.time() - t0)
                pause, self._ohlcv_transport_backoff = self._poll_pause(
                    interval=self.ohlcv_interval,
                    elapsed=elapsed,
                    backoff=self._ohlcv_transport_backoff,
                    transport_failed=bool(transport_errors),
                    succeeded=succeeded,
                )
                await asyncio.sleep(pause)

    # ---------------- getters ----------------

    def _ticker_cache_fresh(self, symbol: str) -> bool:
        cached_at = float(self._ticker_cache_at.get(symbol, 0.0) or 0.0)
        ttl = max(1.0, float(self.ticker_cache_ttl_sec))
        return cached_at > 0.0 and (time.time() - cached_at) < ttl

    async def get_ticker(self, ccxt_symbol: str, *, force_refresh: bool = False) -> dict | None:
        """
        Return a normalized ticker for a ccxt symbol (e.g., 'BTC/USDT').
        Output has convenience fields expected by downstream code (insert_tick):
            { price, bid, ask, volume_24h, change_24h, high, low, source }
        """
        # Normalize symbol to proper CCXT format first
        from backend.utils.symbols import normalize_symbol

        s = normalize_symbol(venue_symbol(ccxt_symbol))
        t: dict | None = None
        try:
            limiter = await self._get_limiter()
            # Cache is process-local. Context/learning import this singleton
            # without running _ticker_loop, so a hit with no TTL froze 24h %.
            async with self._lock:
                t = self._ticker_cache.get(s)
                cache_fresh = (not force_refresh) and t is not None and self._ticker_cache_fresh(s)

            if not cache_fresh:
                # If not in cache, try direct API call
                api_symbol = s.replace("/", "")
                url = "https://api.binance.us/api/v3/ticker/24hr"
                params = {"symbol": api_symbol}

                await limiter.consume(
                    "/api/v3/ticker/24hr",
                    weight=2,
                    wait=True,
                    timeout=LIMITER_CONSUME_TIMEOUT_LOOP,
                )
                started = time.time()
                async with httpx.AsyncClient() as client:
                    response = await client.get(url, params=params, timeout=10.0)
                    from backend.utils.binance_weight_limiter import observe_headers

                    await observe_headers(getattr(response, "headers", None), started_at=started)
                    response.raise_for_status()
                    data = response.json()

                # A 200 response with a missing/zero lastPrice is not a real
                # market read (price is never legitimately 0 for a traded
                # symbol) — treat it the same as a hard failure (item p25)
                # rather than caching/returning a zero-priced ticker that a
                # caller could misread as "market is flat."
                last_price_raw = data.get("lastPrice")
                if last_price_raw is None or float(last_price_raw) <= 0.0:
                    logger.warning("get_ticker %s: 200 response with missing/zero lastPrice — treating as failure", s)
                    async with self._lock:
                        t_stale = self._ticker_cache.get(s)
                    if t_stale:
                        t = t_stale
                    else:
                        return None
                else:
                    # Convert to CCXT format
                    t = {
                        "symbol": s,
                        "last": float(data.get("lastPrice", 0)),
                        "bid": float(data.get("bidPrice", 0)),
                        "ask": float(data.get("askPrice", 0)),
                        "high": float(data.get("highPrice", 0)),
                        "low": float(data.get("lowPrice", 0)),
                        "volume": float(data.get("volume", 0)),
                        "quoteVolume": float(data.get("quoteVolume", 0)),
                        "change": float(data.get("priceChange", 0)),
                        "percentage": float(data.get("priceChangePercent", 0)),
                        "timestamp": int(data.get("closeTime", 0)),
                    }

                    # Cache it for future use
                    async with self._lock:
                        self._ticker_cache[s] = t
                        self._ticker_cache_at[s] = time.time()

        except (RateLimitedError, CircuitOpenError) as e:
            async with self._lock:
                t_stale = self._ticker_cache.get(s)
            if t_stale:
                logger.debug("Rate limited getting ticker for %s, returning cached: %s", s, e)
                t = t_stale
            else:
                logger.warning("Rate limited getting ticker for %s: %s", s, e)
                return None
        except (
            ValueError,
            TypeError,
            AttributeError,
            KeyError,
            IndexError,
            RuntimeError,
            OSError,
            httpx.HTTPError,
        ) as e:
            logger.debug(f"Failed to get ticker for {s}: {e}")
            return None

        if not t:
            return None

        last = _safe_float(t.get("last"))
        bid = _safe_float(t.get("bid"))
        ask = _safe_float(t.get("ask"))
        base_vol = _safe_float(t.get("baseVolume"))
        quote_vol = _safe_float(t.get("quoteVolume"))
        pct = _safe_float(t.get("percentage"))
        high = _safe_float(t.get("high"))
        low = _safe_float(t.get("low"))

        return {
            "symbol": s,
            "price": last,
            "bid": bid,
            "ask": ask,
            "volume_24h": quote_vol if quote_vol > 0 else base_vol,
            "change_24h": pct,
            "baseVolume": base_vol,
            "percentage": pct,
            "high": high,
            "low": low,
            "source": EXCHANGE_ID,
        }

    async def get_ohlcv(
        self,
        ccxt_symbol: str,
        timeframe: str = "1m",
        limit: int = 300,
        *,
        end_time_ms: int | None = None,
    ) -> list | None:
        meta = await self.get_ohlcv_with_meta(ccxt_symbol, timeframe, limit, end_time_ms=end_time_ms)
        return meta.get("rows")

    async def get_ohlcv_with_meta(
        self,
        ccxt_symbol: str,
        timeframe: str = "1m",
        limit: int = 300,
        *,
        end_time_ms: int | None = None,
    ) -> dict[str, Any]:
        """
        Return OHLCV rows plus fetch diagnostics for observability / eval-error separation.
        """
        s = _to_ccxt_symbol(ccxt_symbol)
        cache_key = self._ohlcv_cache_key(s, timeframe, limit)
        symbol = s.replace("/", "").replace("-", "")
        try:
            from backend.services.canonical_candle_store import load_aligned_candles

            stored = load_aligned_candles(symbol, str(timeframe), limit=int(limit))
            if stored and end_time_ms is None:
                rows = [[int(c["open_ms"]), c["open"], c["high"], c["low"], c["close"], c["volume"]] for c in stored]
                self._store_ohlcv_cache(cache_key, rows)
                self._ohlcv_fetch_success += 1
                return {
                    "rows": rows,
                    "used_cache": True,
                    "retry_count": 0,
                    "error_type": None,
                    "endpoint": "canonical_candle_store",
                    "symbol": symbol,
                    "timeframe": timeframe,
                    "recovered": False,
                    "kline_fetch_failed": False,
                }
        except Exception as exc:
            logger.debug("canonical store read miss %s %s: %s", s, timeframe, exc)
        url = f"{self.base_url}/klines"
        endpoint = f"GET {url}"
        retry_count = 0
        error_type: str | None = None
        used_cache = False
        recovered = False

        def _fail_payload(err: str | None = None) -> dict[str, Any]:
            # The cache key carries no end time: a point-in-time request must
            # never be answered with latest rows, nor feed latest requests.
            stale = self._stale_ohlcv_fallback(cache_key) if end_time_ms is None else None
            if stale is not None:
                self._ohlcv_stale_fallback_used += 1
                self._ohlcv_fetch_success += 1
                return {
                    "rows": stale,
                    "used_cache": True,
                    "retry_count": retry_count,
                    "error_type": err,
                    "endpoint": endpoint,
                    "symbol": symbol,
                    "timeframe": timeframe,
                    "recovered": True,
                    "kline_fetch_failed": False,
                }
            self._ohlcv_fetch_failures += 1
            return {
                "rows": None,
                "used_cache": False,
                "retry_count": retry_count,
                "error_type": err,
                "endpoint": endpoint,
                "symbol": symbol,
                "timeframe": timeframe,
                "recovered": False,
                "kline_fetch_failed": True,
            }

        try:
            if canonical_http_client is None:
                logger.warning("canonical_http_client not available")
                return _fail_payload("canonical_http_client_unavailable")

            params: dict[str, Any] = {"symbol": symbol, "interval": timeframe, "limit": limit}
            if end_time_ms is not None:
                params["endTime"] = max(0, int(end_time_ms))

            limiter = await self._get_limiter()
            from backend.utils.binance_weight_limiter import kline_request_weight, observe_headers

            await limiter.consume(
                "/api/v3/klines",
                weight=kline_request_weight(int(limit)),
                wait=True,
                timeout=LIMITER_CONSUME_TIMEOUT_CRITICAL,
            )
            started = time.time()
            response = await canonical_http_client.make_request("GET", url, params=params)
            await observe_headers(getattr(response, "headers", None), started_at=started)
            response.raise_for_status()
            data = response.json()

            ohlcv = []
            for kline in data:
                ohlcv.append(
                    [
                        int(kline[0]),
                        float(kline[1]),
                        float(kline[2]),
                        float(kline[3]),
                        float(kline[4]),
                        float(kline[5]),
                    ],
                )
        except (RateLimitedError, CircuitOpenError) as e:
            error_type = type(e).__name__
            logger.warning("Rate limited getting ohlcv for %s: %s", s, e)
            return _fail_payload(error_type)
        except (OSError, httpx.HTTPError) as e:
            error_type = type(e).__name__
            logger.warning("Network error getting ohlcv for %s %s: %s", s, timeframe, e)
            return _fail_payload(error_type)
        except (ValueError, TypeError, AttributeError, KeyError, IndexError, RuntimeError) as e:
            if "Invalid Api-Key ID" in str(e) or "API-key format invalid" in str(e):
                logger.warning("[WARNING] OHLCV data unavailable for %s: API key issue - %s", s, e)
                logger.info("[INFO] Note: OHLCV data requires valid Binance US API credentials")
            else:
                logger.exception("get_ohlcv failed %s %s limit=%s: %s", s, timeframe, limit, e)
            return _fail_payload(type(e).__name__)
        else:
            if end_time_ms is None:
                self._store_ohlcv_cache(cache_key, ohlcv)
            self._ohlcv_fetch_success += 1
            return {
                "rows": ohlcv,
                "used_cache": used_cache,
                "retry_count": retry_count,
                "error_type": None,
                "endpoint": endpoint,
                "symbol": symbol,
                "timeframe": timeframe,
                "recovered": recovered,
                "kline_fetch_failed": False,
            }

    def get_ohlcv_fetch_stats(self) -> dict[str, Any]:
        total = self._ohlcv_fetch_success + self._ohlcv_fetch_failures
        fail_rate = (self._ohlcv_fetch_failures / total) if total else 0.0
        alert = fail_rate > float(os.getenv("BINANCE_KLINE_FETCH_FAIL_ALERT_RATE", "0.05")) and total >= 20
        return {
            "fetch_success": self._ohlcv_fetch_success,
            "fetch_failures": self._ohlcv_fetch_failures,
            "stale_fallback_used": self._ohlcv_stale_fallback_used,
            "failure_rate": round(fail_rate, 4),
            "alert_threshold_exceeded": alert,
        }

    # ---------------- used by other services / UI ----------------

    async def get_live_data(self) -> dict[str, Any]:
        """
        Return a compact live bundle for the first 10 watchlist symbols:
        [{symbol, price, change_24h, volume, high_24h, low_24h, source}, ...]
        """
        out: list[dict[str, Any]] = []
        async with self._lock:
            for sym in self.watchlist_ccxt[:10]:
                t = self._ticker_cache.get(sym)
                if not t:
                    continue
                out.append(
                    {
                        "symbol": sym,
                        "price": _safe_float(t.get("last")),
                        "change_24h": _safe_float(t.get("percentage")),
                        "volume": _safe_float(t.get("baseVolume")),
                        "high_24h": _safe_float(t.get("high")),
                        "low_24h": _safe_float(t.get("low")),
                        "source": EXCHANGE_ID,
                    },
                )
        return {
            "status": "success",
            "data": out,
            "timestamp": datetime.now(timezone.utc).isoformat() + "Z",
            "source": EXCHANGE_ID,
        }

    async def get_order_book(self, symbol: str, limit: int = 10, *, priority: str = "background") -> dict[str, Any]:
        s = _to_ccxt_symbol(symbol)
        from backend.utils.binance_weight_limiter import RateLimited, depth_request_weight, observe_headers_sync, try_consume_sync

        try:
            if _PUBLIC_BOOK_CLIENT is None or not getattr(_PUBLIC_BOOK_CLIENT, "markets", None):
                if not try_consume_sync("/api/v3/exchangeInfo", 20, priority):
                    raise RateLimited("exchangeInfo weight unavailable")
            if not try_consume_sync("/api/v3/depth", depth_request_weight(limit), priority):
                raise RateLimited("depth weight unavailable")
            started = time.time()
            ob, call_started, received_ts, sent_ms = await asyncio.to_thread(_fetch_public_order_book, s, limit)
            observe_headers_sync(getattr(_PUBLIC_BOOK_CLIENT, "last_response_headers", None), started_at=started)
            # Binance.US REST depth carries lastUpdateId but no event time. The
            # depth request's send time is the oldest the snapshot can be.
            request_sent_ts = call_started
            if isinstance(sent_ms, (int, float)) and call_started <= float(sent_ms) / 1000.0 <= received_ts:
                request_sent_ts = float(sent_ms) / 1000.0
            nonce = ob.get("nonce")
            return {
                "bids": ob.get("bids", [])[:limit],
                "asks": ob.get("asks", [])[:limit],
                "fetch_failed": False,
                "last_update_id": int(nonce) if isinstance(nonce, (int, float)) else None,
                "exchange_ts": (float(ob["timestamp"]) / 1000.0) if isinstance(ob.get("timestamp"), (int, float)) else None,
                "request_sent_ts": request_sent_ts,
                "received_ts": received_ts,
            }
        except RateLimited as e:
            logger.warning("ORDER_BOOK_WEIGHT_REFUSED %s: %s", s, e)
            return {"bids": [], "asks": [], "fetch_failed": True, "error": str(e)}
        except (
            ValueError,
            TypeError,
            AttributeError,
            KeyError,
            IndexError,
            RuntimeError,
            OSError,
            ccxt.BaseError,
        ) as e:
            logger.exception(f"order_book failed {s}: {e}")
            # Explicit failure marker (item p25) — empty bids/asks alone is
            # indistinguishable from a genuinely empty book; callers that care
            # about the difference should check `fetch_failed` rather than
            # inferring failure from emptiness.
            return {"bids": [], "asks": [], "fetch_failed": True, "error": str(e)}

    async def get_historical_data(self, symbol: str, timeframe: str = "1m", limit: int = 300) -> dict[str, Any]:
        s = _to_ccxt_symbol(symbol)
        try:
            from backend.services.canonical_candle_pipeline import get_canonical_candles

            payload = await get_canonical_candles(s, timeframe, limit=limit, include_forming=True)
            candles = payload.get("candles") or []
            if payload.get("success") and candles:
                return {
                    "status": "success",
                    "data": {
                        "timestamps": [c["open_ms"] for c in candles],
                        "opens": [c["open"] for c in candles],
                        "highs": [c["high"] for c in candles],
                        "lows": [c["low"] for c in candles],
                        "closes": [c["close"] for c in candles],
                        "volumes": [c["volume"] for c in candles],
                    },
                    "symbol": s,
                    "timeframe": timeframe,
                    "source": "canonical",
                    "forming": payload.get("forming"),
                    "freshness": payload.get("freshness"),
                }
            ohlcv = await self.get_ohlcv(s, timeframe, limit)
            if not ohlcv:
                return {"status": "error", "message": "no_canonical_data", "symbol": s, "timeframe": timeframe}
            return {
                "status": "success",
                "data": {
                    "timestamps": [c[0] for c in ohlcv],
                    "opens": [c[1] for c in ohlcv],
                    "highs": [c[2] for c in ohlcv],
                    "lows": [c[3] for c in ohlcv],
                    "closes": [c[4] for c in ohlcv],
                    "volumes": [c[5] for c in ohlcv],
                },
                "symbol": s,
                "timeframe": timeframe,
                "source": EXCHANGE_ID,
            }
        except (ValueError, TypeError, AttributeError, KeyError, IndexError, RuntimeError) as e:
            # Handle API key errors gracefully
            if "Invalid Api-Key ID" in str(e) or "API-key format invalid" in str(e):
                logger.warning(f"[WARNING] Historical data unavailable for {s}: API key issue - {e}")
                logger.info("[INFO] Note: Historical data requires valid Binance US API credentials")
                return {
                    "status": "error",
                    "message": "API key required for historical data",
                    "symbol": s,
                }
            logger.exception(f"historical failed {s} {timeframe}: {e}")
            return {"status": "error", "message": str(e), "symbol": s}

    async def get_candlestick_data(self, symbol: str, interval: str = "1m") -> list[dict[str, Any]]:
        tf = {
            "1m": "1m",
            "3m": "3m",
            "5m": "5m",
            "15m": "15m",
            "30m": "30m",
            "1h": "1h",
            "2h": "2h",
            "4h": "4h",
            "6h": "6h",
            "8h": "8h",
            "12h": "12h",
            "1d": "1d",
            "1w": "1w",
        }.get(interval, "")
        if not tf:
            return []
        res = await self.get_historical_data(symbol, tf, 300)
        if res.get("status") != "success":
            return []
        d = res["data"]
        return [
            {
                "timestamp": d["timestamps"][i],
                "open": d["opens"][i],
                "high": d["highs"][i],
                "low": d["lows"][i],
                "close": d["closes"][i],
                "volume": d["volumes"][i],
            }
            for i in range(len(d["timestamps"]))
        ]

    async def get_market_overview(self) -> dict[str, Any]:
        """Lightweight overview wrapper."""
        try:
            live = await self.get_live_data()
            return {
                "status": "success",
                "crypto": {row["symbol"]: row for row in live.get("data", [])},
                "timestamp": datetime.now(timezone.utc).isoformat() + "Z",
                "source": EXCHANGE_ID,
            }
        except (ValueError, TypeError, AttributeError, KeyError, IndexError, RuntimeError) as e:
            logger.exception(f"market_overview failed: {e}")
            return {"status": "error", "message": str(e)}

    async def get_market_summary(self) -> dict[str, Any]:
        """
        Get market summary for the 10 allowlisted symbols.
        Returns: { "symbols": [...], "prices": {...}, "stats_24h": {...}, "last_update": <ts> }
        """
        try:
            symbols = []
            prices = {}
            stats_24h = {}

            # Get data from cache first (most recent)
            async with self._lock:
                ticker_cache = dict(self._ticker_cache)

            # Get latest prices and stats for allowlisted symbols
            for ccxt_symbol in self.watchlist_ccxt:
                try:
                    # Try to get from cache first
                    ticker_data = ticker_cache.get(ccxt_symbol)
                    if not ticker_data:
                        # If not in cache, fetch live
                        ticker_data = await asyncio.to_thread(self.binance.fetch_ticker, ccxt_symbol)

                    if ticker_data:
                        # Convert to display symbol (BTCUSDT -> BTC)
                        display_symbol = ccxt_symbol.replace("/USDT", "").replace("/USD", "")

                        symbols.append(display_symbol)
                        prices[display_symbol] = float(ticker_data.get("last", 0) or 0)

                        # Get 24h stats
                        change_24h = float(ticker_data.get("percentage", 0) or 0)
                        volume_24h = float(ticker_data.get("quoteVolume", 0) or 0)

                        stats_24h[display_symbol] = {
                            "change_24h": change_24h,
                            "volume_24h": volume_24h,
                            "high_24h": float(ticker_data.get("high", 0) or 0),
                            "low_24h": float(ticker_data.get("low", 0) or 0),
                        }
                except (ValueError, TypeError, AttributeError, KeyError, IndexError, RuntimeError) as e:
                    logger.debug(f"Failed to get data for {ccxt_symbol}: {e}")
                    continue

            return {
                "symbols": symbols,
                "prices": prices,
                "stats_24h": stats_24h,
                "last_update": time.time(),
            }
        except (ValueError, TypeError, AttributeError, KeyError, IndexError, RuntimeError) as e:
            logger.exception(f"get_market_summary failed: {e}")
            return {
                "symbols": [],
                "prices": {},
                "stats_24h": {},
                "last_update": time.time(),
            }


# Global singleton expected by other modules
live_market_data_service = LiveMarketDataService()
