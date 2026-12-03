import hashlib
import json

from backend.research import adaptive_predecision as pre
from backend.research.prospective_collector import _iso_utc


def test_spool_recovery_requires_exact_durable_untampered_prior_bar(tmp_path):
    closed = 1796000100
    snapshot = {
        "frozen_model_version": pre.MODEL_VERSION,
        "frozen_features": dict.fromkeys(pre.BASE, 1),
        "signal_bar_close_ts": closed,
        "signal_bar_open_ts": closed - 60,
    }
    digest = hashlib.sha256(json.dumps(snapshot, sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:32]
    event = {
        "event_kind": "DECISION_CAPTURED",
        "authority": "DIAGNOSTIC_ONLY",
        "engine_id": "DAY_V2",
        "setup": "BTC_LEAD_LAG_CATCHUP",
        "symbol": "ETHUSDT",
        "decision_epoch": closed,
        "decision_time_utc": _iso_utc(closed),
        "event_emitted_at_utc": _iso_utc(closed + 1),
        "spool_persisted_at_utc": _iso_utc(closed + 2),
        "input_snapshot": snapshot,
        "input_snapshot_sha256": digest,
    }
    file = tmp_path / f"decisions_{_iso_utc(closed)[:10].replace('-', '')}.jsonl"
    targets = {("ETH", closed + 60)}
    for rejected in (
        event | {"spool_persisted_at_utc": _iso_utc(closed + 60)},
        event | {"input_snapshot_sha256": "bad"},
        event | {"decision_epoch": closed - 60},
        event | {"engine_id": "SCALP_V2"},
    ):
        file.write_text(json.dumps(rejected) + "\n")
        assert not pre._recover_spool_vintages(tmp_path, targets, closed + 100)
    file.write_text((json.dumps(event) + "\n") * 2)
    assert pre._recover_spool_vintages(tmp_path, targets, closed + 100) == {("ETH", closed + 60): {tuple([1.0] * len(pre.BASE))}}
