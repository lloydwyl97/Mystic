"""
Order Book Data Collector
WebSocket client for Binance order book streams
Connects to Binance WebSocket and forwards order book updates to OrderBookService
All data from Binance US only - Production ready
"""

import asyncio
import contextlib
import json
import logging
import os
import socket
import time
from typing import Any

# Force IPv4 only for Binance US (required) — shared bootstrap patch.
from backend.utils.network_ipv4 import ensure_ipv4_only

ensure_ipv4_only()

import websockets

from backend.services.order_book_service import order_book_service
from backend.services.task_manager import task_manager

logger = logging.getLogger(__name__)

_STREAM_KEY = '"stream"'


def _stream_name(message: str | bytes) -> str | None:
    """Combined-stream name of a frame, read without decoding the depth payload."""
    if isinstance(message, bytes):
        message = message.decode("utf-8", "replace")
    key = message.find(_STREAM_KEY)
    if key < 0:
        return None
    colon = message.find(":", key + len(_STREAM_KEY))
    start = message.find('"', colon + 1) if colon >= 0 else -1
    if start < 0 or message[colon + 1 : start].strip():
        return None
    end = message.find('"', start + 1)
    return message[start + 1 : end] if end > start + 1 else None


class OrderBookCollector:
    """
    Collects real-time order book data from Binance WebSocket
    Forwards to OrderBookService for feature calculation
    """

    def __init__(self) -> None:
        self.is_running = False
        self.ws_url = "wss://stream.binance.us:9443/stream"
        self.symbols = []
        self.websocket = None
        self._last_heartbeat_ts = 0.0
        self._last_compute_log_ts = 0.0

        # Top-4 Binance.US trading symbols only (Mystic day-trade scope)
        symbols_str = os.getenv("TRADING_SYMBOLS", "BTC,ETH,SOL,XRP")
        self.symbols = [s.strip().replace("USDT", "") for s in symbols_str.split(",")]

        # Stats
        self.stats = {
            "messages_received": 0,
            "order_books_processed": 0,
            "snapshots_superseded": 0,
            "errors": 0,
            "reconnects": 0,
            "last_error": None,
        }

        logger.info(f"OrderBookCollector initialized for {len(self.symbols)} symbols")

    async def start(self) -> None:
        """Start collecting order book data from Binance WebSocket"""
        self.is_running = True

        # Start WebSocket connection in background
        self._ws_task = await task_manager.create_task(self._run_websocket(), name="order_book_collector:run_websocket")

        logger.info("OrderBookCollector started - connecting to Binance WebSocket")

    async def stop(self) -> None:
        """Stop the collector"""
        self.is_running = False
        if self.websocket:
            await self.websocket.close()
        logger.info("OrderBookCollector stopped")

    async def _run_websocket(self) -> None:
        """Main WebSocket loop with reconnection"""
        while self.is_running:
            try:
                await self._connect_and_listen()
            except Exception as e:
                logger.warning(f"WebSocket error: {e}, reconnecting in 5s...")
                self.stats["errors"] += 1
                self.stats["last_error"] = str(e)
                self.stats["reconnects"] += 1
                await asyncio.sleep(5)

    async def _connect_and_listen(self) -> None:
        """Connect to Binance WebSocket and listen for order book updates"""
        try:
            # Partial book depth snapshots (top 20) — not incremental deltas
            streams = [f"{symbol.lower()}usdt@depth20@100ms" for symbol in self.symbols]

            # Connect to WebSocket with explicit timeout
            # Binance.US often answers protocol pings late. A 20s timeout equal
            # to the ping interval closed healthy streams with 1011.
            async with websockets.connect(self.ws_url, open_timeout=30, ping_interval=20, ping_timeout=60) as websocket:
                self.websocket = websocket

                # Subscribe to streams
                subscribe_msg = {"method": "SUBSCRIBE", "params": streams, "id": 1}
                await websocket.send(json.dumps(subscribe_msg))
                logger.info(f"Subscribed to {len(streams)} order book streams")

                # Drain the socket continuously and process only the newest snapshot
                # per stream. Processing every snapshot in order falls behind in busy
                # markets: old books get published with a fresh timestamp, and the
                # undrained socket delays keepalive pongs until the connection drops (1011).
                latest: dict[str, tuple[str, float]] = {}
                ready = asyncio.Event()
                worker = asyncio.create_task(self._process_latest(latest, ready), name="order_book_collector:process_latest")
                try:
                    async for message in websocket:
                        if not self.is_running:
                            break
                        if worker.done():
                            worker.result()
                        stream = _stream_name(message)
                        if stream is None:
                            continue
                        self.stats["messages_received"] += 1
                        if stream in latest:
                            self.stats["snapshots_superseded"] += 1
                        latest[stream] = (message, time.time())
                        ready.set()
                finally:
                    worker.cancel()
                    with contextlib.suppress(asyncio.CancelledError):
                        await worker

        except websockets.exceptions.WebSocketException as e:
            logger.warning(f"WebSocket connection error: {e}")
            raise
        except Exception as e:
            err_msg = str(e).strip() or type(e).__name__
            logger.warning("WebSocket error: %s, reconnecting", err_msg)
            raise

    async def _process_latest(self, latest: dict[str, tuple[str, float]], ready: asyncio.Event) -> None:
        while True:
            await ready.wait()
            ready.clear()
            while latest:
                _stream, (message, received_at) = latest.popitem()
                try:
                    await self._process_message(message, source_received_at=received_at)
                except Exception as e:
                    logger.debug(f"Error processing message: {e}")
                    self.stats["errors"] += 1

    async def _process_message(self, message: str, *, source_received_at: float | None = None) -> None:
        """
        Process order book update message from Binance

        Message format (partial book depth snapshot, e.g. btcusdt@depth20@100ms):
        {
            "stream": "btcusdt@depth20@100ms",
            "data": {
                "lastUpdateId": 160,
                "bids": [["9168.00", "1.00"], ...],  # full top-N bids
                "asks": [["9169.00", "1.00"], ...]   # full top-N asks
            }
        }

        Note: this is NOT the incremental diff-depth stream (which uses
        abbreviated "b"/"a" keys). Partial-depth snapshot streams always use
        the full "bids"/"asks" key names.
        """
        try:
            data = json.loads(message)

            # Skip subscription confirmation messages
            if "result" in data:
                return

            if "stream" not in data or "data" not in data:
                return

            stream = data["stream"]
            update = data["data"]

            # Extract symbol from stream name (btcusdt@depth20@100ms -> BTC)
            symbol = stream.split("@")[0].replace("usdt", "").upper()

            # Partial depth snapshot: full top-N bids/asks each tick
            bids = update.get("bids", [])
            asks = update.get("asks", [])

            if not bids or not asks:
                return

            top_bids = [[float(b[0]), float(b[1])] for b in bids]
            top_asks = [[float(a[0]), float(a[1])] for a in asks]
            last_update_id = update.get("lastUpdateId")
            try:
                last_update_id = int(last_update_id) if last_update_id is not None else None
            except (TypeError, ValueError):
                last_update_id = None

            # Forward to order book service for processing
            # Ensure service is started before processing
            if not order_book_service.is_running:
                logger.info(f"Starting OrderBookService for first message from {symbol}")
                await order_book_service.start()
            await order_book_service.process_order_book(symbol, top_bids, top_asks, last_update_id=last_update_id)
            with contextlib.suppress(Exception):
                from backend.services.binance_scalp.market_reader import publish_ws_depth

                publish_ws_depth(symbol, top_bids, top_asks, last_update_id=last_update_id,
                                 source_received_at=source_received_at)

            self.stats["order_books_processed"] += 1
            await self._heartbeat_throttled(symbol)

            # Log first successful processing per symbol
            if self.stats["order_books_processed"] == 1:
                logger.info(f"First order book processed for {symbol}")

        except json.JSONDecodeError as e:
            logger.warning(f"Failed to parse WebSocket message: {e}")
            self.stats["errors"] += 1
        except Exception as e:
            logger.warning(f"Error processing order book message: {e}")
            self.stats["errors"] += 1

    async def get_stats(self) -> dict[str, Any]:
        """Get collector statistics"""
        return {
            "is_running": self.is_running,
            "symbols": self.symbols,
            "stats": self.stats,
        }

    async def _heartbeat_throttled(self, symbol: str) -> None:
        """Emit a task-health heartbeat at most once every 10s (avoid Redis spam at ~40 msg/s)."""
        now = asyncio.get_event_loop().time()
        if now - self._last_heartbeat_ts < 10.0:
            return
        self._last_heartbeat_ts = now
        try:
            from backend.config.redis_config import get_shared_redis_async
            from backend.services.microstructure_engine import compute_stats
            from backend.services.task_health_monitor import beat

            micro = compute_stats()
            await beat(
                "order_book_collector:ws_messages",
                get_shared_redis_async(),
                extra={"last_symbol": symbol, "messages_received": self.stats["messages_received"], **micro},
            )
            if now - self._last_compute_log_ts >= 600.0:
                self._last_compute_log_ts = now
                logger.info(
                    "MICROSTRUCTURE_COMPUTE_STATS orderbook_messages=%d feature_computations=%d feature_computations_per_message=%.4f feature_reuses=%d",
                    micro["orderbook_messages"],
                    micro["feature_computations"],
                    micro["feature_computations_per_message"],
                    micro["feature_reuses"],
                )
        except Exception:
            pass


# Singleton instance
order_book_collector = OrderBookCollector()
