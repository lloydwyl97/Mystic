from backend.services.portfolio_engine import snapshot_should_record


def test_unbooked_sell_does_not_become_a_drawdown_snapshot():
    assert snapshot_should_record(accounting_ok=True, equity_bounds_ok=True, settlement_pending=False)
    assert not snapshot_should_record(accounting_ok=True, equity_bounds_ok=True, settlement_pending=True)
    assert not snapshot_should_record(accounting_ok=False, equity_bounds_ok=True, settlement_pending=False)
    assert not snapshot_should_record(accounting_ok=True, equity_bounds_ok=False, settlement_pending=False)
