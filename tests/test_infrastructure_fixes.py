import asyncio
import os
from pathlib import Path
from types import SimpleNamespace


def test_db_default_path_and_engine_singleton(monkeypatch):
    from backend import database_schema
    from backend.services import db

    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.delenv("MYSTIC_DB_PATH", raising=False)
    resolved = Path(database_schema.DATABASE_PATH).resolve()
    assert resolved != Path("/home/mystic/mystic/mystic_trading.db").resolve()
    assert db._database_url() == f"sqlite:///{resolved}"
    assert "/home/mystic/mystic/mystic_trading.db" not in db._database_url()

    db._engine = None
    first = db.get_engine()
    second = db.get_engine()
    try:
        assert first is second
    finally:
        first.dispose()
        db._engine = None


def test_suite_env_never_points_at_canonical_book():
    forbidden = str(Path("/home/mystic/mystic/mystic_trading.db").resolve())
    for key in ("DATABASE_PATH", "DATABASE_URL", "MYSTIC_DB_PATH", "TRADING_DB_PATH", "MYSTIC_TRADING_DB_PATH"):
        assert forbidden not in os.environ.get(key, "")


def test_database_url_honors_database_path_env(monkeypatch, tmp_path):
    from backend.services import db

    isolated = tmp_path / "isolated_suite.db"
    isolated.write_text("")
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.delenv("MYSTIC_DB_PATH", raising=False)
    monkeypatch.setenv("DATABASE_PATH", str(isolated))
    assert db._database_url() == f"sqlite:///{isolated.resolve()}"
    assert "/home/mystic/mystic/mystic_trading.db" not in db._database_url()


def test_db_explicit_urls_remain_supported(monkeypatch):
    from backend.services import db

    monkeypatch.setenv("MYSTIC_DB_PATH", "relative/custom.db")
    monkeypatch.delenv("DATABASE_URL", raising=False)
    assert db._database_url() == "sqlite:///relative/custom.db"

    monkeypatch.setenv("DATABASE_URL", "postgres://user:pass@example/db")
    assert db._database_url() == "postgresql://user:pass@example/db"


def test_live_execution_flag_reads_named_environment_variable(monkeypatch):
    from backend.config import live_test_mode

    monkeypatch.setenv("LIVE_EXECUTION", "true")
    assert live_test_mode._live_execution_flag_value() is True
    monkeypatch.setenv("LIVE_EXECUTION", "false")
    assert live_test_mode._live_execution_flag_value() is False


def test_user_stream_starts_with_lazy_trading_client_when_live(monkeypatch):
    from backend.services import binance_user_stream as module

    async def fake_get_http_client():
        return SimpleNamespace()

    async def fake_ensure_listen_key():
        return None

    async def fake_create_task(coro, name):
        coro.close()
        return SimpleNamespace(name=name)

    monkeypatch.setenv("BINANCE_US_API_KEY", "valid-api-key")
    monkeypatch.setenv("BINANCE_US_SECRET_KEY", "valid-secret-key")
    monkeypatch.setattr(module, "is_live_execution_allowed_sync", lambda: True)
    monkeypatch.setattr(module, "get_http_client", fake_get_http_client)
    monkeypatch.setattr(module.task_manager, "create_task", fake_create_task)
    monkeypatch.setattr(module.trading_service, "binance", None)

    worker = module.BinanceUserStreamWorker()
    monkeypatch.setattr(worker, "_ensure_listen_key", fake_ensure_listen_key)
    asyncio.run(worker.start())

    assert worker._running is True
    assert worker._task is not None
    assert worker._keepalive_task is not None


def test_user_stream_remains_disabled_in_paper_mode(monkeypatch):
    from backend.services import binance_user_stream as module

    monkeypatch.setenv("BINANCE_US_API_KEY", "valid-api-key")
    monkeypatch.setenv("BINANCE_US_SECRET_KEY", "valid-secret-key")
    monkeypatch.setattr(module, "is_live_execution_allowed_sync", lambda: False)

    worker = module.BinanceUserStreamWorker()
    asyncio.run(worker.start())

    assert worker._running is False
    assert worker._client is None
