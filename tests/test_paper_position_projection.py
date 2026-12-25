from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

from backend.services.paper_position_projection import project_paper_lots
from backend.services.paper_trading_service import PaperPosition, PaperTradingService


def test_same_symbol_independent_lots_project_without_overwrite():
    rows = [
        ("DAY_V2::ETH/USDT", 2, 100, 1, 0, 0, "day", "ACTIVE", "a", 0.2),
        ("SCALP_V2::ETH/USDT", 1, 130, 2, 1, 3, "scalp", "ACTIVE", "b", 0.13),
    ]
    projected = project_paper_lots(rows)
    assert len(projected) == 1
    lot = next(iter(projected.values()))
    assert lot.quantity == 3
    assert lot.average_price == 110
    assert lot.entry_fee == pytest.approx(0.33)
    assert lot.trade_ids == ("a", "b")
    assert projected == project_paper_lots(reversed(rows))


def test_invalid_authoritative_lot_fails_instead_of_disappearing():
    with pytest.raises(ValueError):
        project_paper_lots([("ETH/USDT", 1, float("nan"), 1, 0, 0, "day", "ACTIVE", "a", 0)])


@pytest.mark.asyncio
async def test_unchanged_redis_position_is_not_rewritten():
    class Redis:
        def __init__(self):
            self.data = {}
            self.writes = 0

        async def hgetall(self, key):
            return self.data.copy()

        async def hset(self, key, *, mapping):
            self.writes += 1
            self.data.update(mapping)

        async def expire(self, *_):
            return True

        async def sadd(self, *_):
            return 1

        async def ttl(self, *_):
            return 86400

        async def sismember(self, *_):
            return True

    redis = Redis()
    service = SimpleNamespace(redis_client=redis)
    now = datetime.now(timezone.utc)
    position = PaperPosition("ETH/USDT", 3, 110, 111, 3, 0, now, now)
    assert await PaperTradingService._persist_position_to_redis(service, "ETH/USDT", position, only_if_changed=True)
    assert not await PaperTradingService._persist_position_to_redis(service, "ETH/USDT", position, only_if_changed=True)
    assert redis.writes == 1
    position.current_price = 112
    assert await PaperTradingService._persist_position_to_redis(service, "ETH/USDT", position, only_if_changed=True)
    assert redis.writes == 2
