"""Online adaptive state for DAY_V2 and SCALP_V2.

One framework, two engines. A row is keyed by engine, economic version, symbol,
setup, regime and metric, so DAY observations never update SCALP, and state
learned under another contract, anchor or learner format is never read. The
economic version (``strategy_version.economic_version``) is stamped on every
state row and candidate row; evidence decided before the engine's economic
anchor never moves state.

Estimates are hierarchical. A key (symbol + setup + regime) shrinks toward the
related evidence of the same setup (same symbol or same regime), which shrinks
toward the setup, which shrinks toward the engine, which shrinks toward the
prior. Each observation is counted at exactly one level, and each level's
weight is its decayed sample count against ``PRIOR_STRENGTH``: thin specific
evidence leans on the broader levels, informative specific evidence dominates.
There is no minimum-trade gate and no profit-factor gate.

Realized closes update ``trade_*`` metrics. DAY candidates update
``lifecycle_net`` (the market path replayed from the decision ask to
catastrophic protection or the label censor) and the fixed-horizon
``markout_*`` diagnostics. SCALP claims update the claim calibration. Both are
market opportunity. ``policy_gap`` is what Mystic's own exit policy realized on
a filled opportunity minus that opportunity's market label. DAY entry rank and
size read ``ENTRY_POLICY_VALUE_V1`` (the decayed mean of exact-policy
planning nets), not the continuation terminal and not ``trade_net``. The
continuation terminal prices an already-open hold. The SCALP executable edge
sets SCALP eligibility, rank and size.
"""

from __future__ import annotations

import contextlib
import functools
import json
import logging
import math
import os
import sqlite3
import threading
import time
from collections.abc import Callable, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

from backend.services.scalp_v2.raw_move_source import STRATEGY_CLAIM, is_directional, normalize_raw_move_source
from backend.services.strategy_version import ADAPTIVE_STATE_VERSION, adaptive_format, current_lifecycle_label, economic_anchor, economic_version, engine_versions, exit_contract_of

PRIOR_STRENGTH = 8.0
EWMA_ALPHA = 0.25
MARKOUT_WEIGHT = 0.35
# DAY lifecycle labels replay the market path on 1m bars without a learned
# continuation terminal, so they hold to catastrophic protection or the censor.
# Entry reads them after the learned policy gap moves them into policy units.
# They count slightly below a realized close so simulated evidence never
# outweighs the same amount of fills.
LIFECYCLE_WEIGHT = 0.75
# Closes before the current calibration learner was live are not replayed into
# it. Later compatible closes with a stored prediction and no calibration
# observation are. This bounds the repair; it is not a sample-size gate.
CALIBRATION_BACKFILL_FROM = "2026-10-07T15:25:25Z"

DAY_ENGINE = "DAY_V2"
SCALP_ENGINE = "SCALP_V2"

# Pre-stamp history. These keys stay in the table for forensics and are never
# copied onto current setup names. The current adaptive API does not list them
# as live learning.
FORENSIC_ADAPTIVE_KEYS = frozenset(
    {
        (SCALP_ENGINE, "XRPUSDT", "RANGE", ""),
        (SCALP_ENGINE, "XRPUSDT", "VWAP", ""),
    }
)

DAY_HORIZONS_MIN = (15, 30, 60, 120, 240, 360)
SCALP_HORIZONS_SEC = (30, 60, 120, 300, 600, 1200)

_PRIORS: dict[str, dict[str, float]] = {
    DAY_ENGINE: {
        "trade_mfe": 0.012,
        "trade_mae": 0.006,
        "trade_time_to_mfe_min": 90.0,
        "trade_mfe_peak_min": 90.0,
        "trade_hold_min": 60.0,
        "trade_continuation": 0.45,
        # Net quantities (realized trade net after costs, lifecycle net,
        # cost-adjusted forward markout) start neutral: no edge is assumed
        # before evidence. The MFE prior is a path maximum, not a net return,
        # and must not seed them.
        "trade_net": 0.0,
        "lifecycle_net": 0.0,
        # Realized net of a filled opportunity minus its own lifecycle label.
        "policy_gap": 0.0,
        # Realized policy net minus the policy value predicted at entry.
        # Prior 0. Losses pull the next forecast down; wins can pull it up.
        "policy_calibration": 0.0,
        # Residual of realized policy net versus the trade_net base. The older
        # policy_calibration posterior was trained on the lifecycle-plus-gap base
        # and is not added to the live entry value.
        "trade_net_calibration": 0.0,
        # Research-only mean of resolved policy-episode nets. Entry ranking does not read it.
        "direct_policy_net": 0.0,
        "hold_remaining_up": 0.0,
        "hold_remaining_down": 0.0,
        "markout_forward": 0.0,
        "markout_mae": 0.006,
    },
    SCALP_ENGINE: {
        "trade_mfe": 0.0025,
        "trade_mae": 0.0015,
        "trade_net": 0.0015,
        # Realized net of a filled claim minus its forward net markout at the
        # claim's label horizon.
        "policy_gap": 0.0,
        # Realized policy net minus the policy value predicted at entry.
        # Prior 0. Losses pull the next forecast down; wins can pull it up.
        "policy_calibration": 0.0,
        # Research-only mean of resolved policy-episode nets. SCALP entry does not read it.
        "direct_policy_net": 0.0,
        "hold_remaining_up": 0.0,
        "hold_remaining_down": 0.0,
        "trade_time_to_mfe_min": 8.0,
        "trade_mfe_peak_min": 8.0,
        "trade_hold_min": 15.0,
        "markout_forward": 0.0015,
        # Gross adverse price excursion of the candidate path over its committed
        # horizon (SCALP). This is the live risk estimate.
        "markout_mae": 0.0015,
        # Realized net markout minus (raw projection - cost): the bias of the raw
        # strategy projection, per raw-move source. Diagnostic only; the edge
        # reads the claim calibration below.
        "edge_residual": 0.0,
        "edge_residual_strategy": 0.0,
        # Decayed moments of (strategy projection, realized gross move) for the
        # claim calibration. Gross = net markout + the decision-time cost. Zero
        # priors: no move is expected and the projection carries no weight
        # until resolved claims show it predicts the move.
        "claim_raw": 0.0,
        "claim_raw_sq": 0.0,
        "claim_gross": 0.0,
        "claim_raw_x_gross": 0.0,
        # Decayed moments of (decision-time micro tilt, what the edge before micro
        # missed) for the learned micro weight.
        "micro_tilt_sq": 0.0,
        "micro_tilt_x_miss": 0.0,
    },
}

# Continuation horizons, in seconds. Priors are 0: no hold and no exit is assumed.
# These metrics are not read by entry ranking or sizing.
HOLD_ADVANTAGE_HORIZONS = (30, 60, 120, 300, 600, 900, 1200, 1800, 3600, 7200, 14400, 21600, 43200, 86400)
for _engine_priors in _PRIORS.values():
    for _horizon in HOLD_ADVANTAGE_HORIZONS:
        _engine_priors[f"hold_adv_{_horizon}"] = 0.0

CLAIM_MOMENT_METRICS = ("claim_raw", "claim_raw_sq", "claim_gross", "claim_raw_x_gross")
MICRO_WEIGHT_METRICS = ("micro_tilt_sq", "micro_tilt_x_miss")
MICRO_WEIGHT_KEY = ("", "MICRO_MODEL", "")

# DAY candidate states. QUALIFIED: the setup fired and passed integrity checks.
# QUALIFIED_BLOCKED: it fired but a capacity rule (24h frequency cap) stopped
# it; same contract, so its lifecycle is learnable. NEAR_QUALIFIED: one entry
# condition short; resolved for evidence and never folded into decision state.
CANDIDATE_QUALIFIED = "QUALIFIED"
CANDIDATE_QUALIFIED_BLOCKED = "QUALIFIED_BLOCKED"
CANDIDATE_NEAR_QUALIFIED = "NEAR_QUALIFIED"
LEARNABLE_DAY_STATES = frozenset({"", CANDIDATE_QUALIFIED, CANDIDATE_QUALIFIED_BLOCKED})
# A representable market state the handcrafted detector did not fire. It is a
# separate learned population, not a funding ban: cold, its expectancy is the
# neutral prior, and capital follows only once that expectancy is a positive net.
DAY_MARKET_STATE_SUFFIX = "__MARKET"

# Bound on the SCALP key's learned gross move against its setup's (the adaptive
# residual). Equal to the claim cap.
SCALP_RESIDUAL_MAX = 0.006


def residual_metric(raw_move_source: str | None) -> str:
    """Residual key per raw-move source. Both are forensic (realized net minus the
    claim taken at face value); eligibility reads the claim calibration instead.
    ``edge_residual`` (ATR-estimate rows) never touches a strategy claim."""
    return "edge_residual_strategy" if is_directional(raw_move_source) else "edge_residual"


# Metrics folded as a decayed running mean (weight 1/n) instead of the fast EWMA.
# Causal calibration on current-version SCALP markouts: a 0.25 EWMA residual
# tracks the last few labels and produced 4x more positive predictions with no
# better realization; the running mean converges to the key's actual bias.
_HOLD_ADVANTAGE_METRICS = tuple(f"hold_adv_{horizon}" for horizon in HOLD_ADVANTAGE_HORIZONS)
MEAN_FORM_METRICS = frozenset(
    {
        "edge_residual",
        "edge_residual_strategy",
        "lifecycle_net",
        "trade_net",
        "policy_gap",
        "policy_calibration",
        "trade_net_calibration",
        "direct_policy_net",
        "hold_remaining_up",
        "hold_remaining_down",
        *CLAIM_MOMENT_METRICS,
        *MICRO_WEIGHT_METRICS,
        *_HOLD_ADVANTAGE_METRICS,
    }
)

SIZE_BOUNDS = {"DAY_V2": (0.55, 1.35), "SCALP_V2": (0.50, 1.25)}
# Prior information on the SCALP claim slope, in claim-variance units: a key's
# within-key claim spread must reach PRIOR_STRENGTH claims of this variance to
# weigh as much as the parent slope.
CLAIM_SLOPE_PRIOR_VAR = 0.0008**2
# Prior information on the micro weight, in tilt-variance units (typical tilt ~2 bps).
MICRO_WEIGHT_PRIOR_VAR = 0.0002**2
OBJECTIVE_ATR_BOUNDS = (0.75, 1.35)
STRUCTURAL_EMPHASIS_BOUNDS = (0.85, 1.25)
ACTIVATION_BOUNDS = (0.80, 1.25)
TRAIL_BOUNDS = (0.80, 1.20)
TIGHTEN_BOUNDS = (0.75, 1.15)
SCALP_TARGET_BOUNDS = (0.0015, 0.006)
SCALP_HOLD_FLOOR_MIN = 4.0

# Half-life for observation weight, per engine. Older evidence loses effective
# sample count, at write time and at read time, so a key that stops receiving
# evidence relaxes toward its parent and a losing state can recover. SCALP
# resolves hundreds of claims a day, DAY about ten, so SCALP forgets faster.
# It never zeroes a key, so there is no min-trade gate and no hard stop.
ADAPTIVE_HALF_LIFE_DAYS = float(os.getenv("ADAPTIVE_HALF_LIFE_DAYS", "14") or "14")
SCALP_HALF_LIFE_DAYS = float(os.getenv("ADAPTIVE_SCALP_HALF_LIFE_DAYS", "3") or "3")

# SCALP microstructure edge model. A single inspectable online linear model
# (normalised LMS) that learns how the current book/flow shifts the candidate's
# edge residual (realized net markout minus base executable edge). Its output is
# a bounded, zero-centred residual on the base edge; it can lower a candidate
# but never lift one whose base edge plus learned residual is not positive.
SCALP_MICRO_FEATURES = (
    "microprice_pressure",
    "obi_l5",
    "ofi_5s",
    "agg_flow_imbalance_5s",
    "adverse_selection_score",
    "spread_pct",
)
MICRO_MODEL_LR = 0.02  # learning rate for the online weight update
MICRO_MODEL_W_MAX = 0.5  # per-feature weight clamp (keeps any one feature bounded)
MICRO_MODEL_TILT_MAX = 0.0015  # max absolute edge tilt the model can add (15 bps)
MICRO_MODEL_STD_ALPHA = 0.05  # EWMA rate for feature standardisation stats
MICRO_MODEL_CONF_K = 20.0  # shrink the tilt by n/(n+K) so a cold model barely moves

# Learned negative-expectancy flag. Telemetry on both engines, never a live veto:
# SCALP's negative-edge gate is the canonical executable edge; DAY carries its
# learned net expectancy into bounded size and rank. There is no sample-count
# floor. The shrunk posterior is the uncertainty weighting: thin evidence moves
# it a little, accumulating evidence moves it more, and it recovers the same way.
# Kill-switch: ADAPTIVE_ABSTENTION_ENABLED=false clears the flag.
ABSTAIN_ENABLED = (os.getenv("ADAPTIVE_ABSTENTION_ENABLED", "true") or "true").strip().lower() in ("1", "true", "yes", "on")
ABSTAIN_EDGE_MARGIN = float(os.getenv("ADAPTIVE_ABSTENTION_EDGE_MARGIN", "0.0005") or "0.0005")


def _abstain(net_edge: float, *, prior: float = 0.0) -> tuple[bool, str]:
    """Flag a learned net expectancy at or below the margin below its prior. Returns (flag, reason)."""
    if not ABSTAIN_ENABLED:
        return False, ""
    if (float(net_edge) - float(prior)) <= -ABSTAIN_EDGE_MARGIN:
        return True, f"LEARNED_NEGATIVE_EDGE net={net_edge:.5f}"
    return False, ""


def _clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(value)))


@functools.lru_cache(maxsize=8192)
def _parse_iso(ts: str) -> float | None:
    try:
        return datetime.strptime(str(ts), "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc).timestamp()
    except (ValueError, TypeError):
        return None


def _epoch_any(value: Any) -> float | None:
    """Epoch seconds from an epoch number or an ISO timestamp (naive is UTC)."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        number = None
    if number is not None and math.isfinite(number):
        return number
    try:
        parsed = datetime.fromisoformat(str(value or "").replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.timestamp()


def half_life_days(engine: str) -> float:
    return SCALP_HALF_LIFE_DAYS if str(engine or "").upper() == SCALP_ENGINE else ADAPTIVE_HALF_LIFE_DAYS


@functools.lru_cache(maxsize=32768)
def _decay_factor(updated_at: str, now_epoch: float, engine: str = DAY_ENGINE) -> float:
    """Weight retained for a key's prior sample count, by age. 1.0 if age unknown."""
    t0 = _parse_iso(updated_at)
    half_life = half_life_days(engine) * 86400.0
    if t0 is None or half_life <= 0:
        return 1.0
    elapsed = max(0.0, float(now_epoch) - t0)
    return float(0.5 ** (elapsed / half_life))


def _data_clock(rows: list[sqlite3.Row]) -> float:
    """Newest evidence time among ``rows``: reads decay older keys against the
    latest information, so identical state always reads identically."""
    stamps = [t for r in rows if (t := _parse_iso(str(r["updated_at"] or ""))) is not None]
    return max(stamps) if stamps else 0.0


@functools.lru_cache(maxsize=4096)
def _is_forensic_key(engine_id: str, symbol: str, setup: str, regime: str) -> bool:
    return (str(engine_id), _norm_symbol(symbol), str(setup or "").upper(), str(regime or "").lower()) in FORENSIC_ADAPTIVE_KEYS


@functools.lru_cache(maxsize=1024)
def _norm_symbol(symbol: str) -> str:
    """Single symbol key form. Closes pass 'XRP/USDT'; ranking passes 'XRPUSDT'.

    Both must land on the same adaptive row, so the separator is always stripped
    before the key is built. Without this the realized-trade write and the next
    candidate's read never meet.
    """
    return str(symbol or "").upper().replace("-", "").replace("/", "")


def _prior(engine: str, metric: str) -> float:
    return float(_PRIORS.get(engine, {}).get(metric, 0.0))


def current_strategy_version(engine: str) -> str:
    versions = engine_versions(engine)
    return str(versions["strategy_version"]) if versions else ""


def current_economic_version(engine: str) -> str:
    return economic_version(str(engine or "").upper())


def anchor_epoch(engine: str) -> float:
    anchor = economic_anchor(str(engine or "").upper())
    return float(anchor["epoch"]) if anchor else 0.0


_STATE_DDL = """
    CREATE TABLE IF NOT EXISTS adaptive_metric_state (
        engine_id TEXT NOT NULL,
        economic_version TEXT NOT NULL,
        symbol TEXT NOT NULL,
        setup TEXT NOT NULL,
        regime TEXT NOT NULL,
        metric TEXT NOT NULL,
        n REAL NOT NULL,
        ewma REAL NOT NULL,
        m2 REAL NOT NULL DEFAULT 0,
        updated_at TEXT NOT NULL,
        PRIMARY KEY (engine_id, economic_version, symbol, setup, regime, metric)
    )
"""
LEGACY_STATE_TABLE = "adaptive_metric_state_legacy"


def _migrate_state_table(conn: sqlite3.Connection) -> None:
    """Move an unversioned state table aside (forensic) and create the versioned one.

    Runs once per database. The legacy rows mixed contract versions and are
    never read as economic state again; they stay in ``adaptive_metric_state_legacy``.
    """
    cols = {r[1] for r in conn.execute("PRAGMA table_info(adaptive_metric_state)").fetchall()}
    if cols and "economic_version" in cols:
        return
    conn.execute("BEGIN IMMEDIATE")
    try:
        cols = {r[1] for r in conn.execute("PRAGMA table_info(adaptive_metric_state)").fetchall()}
        if cols and "economic_version" not in cols:
            name = LEGACY_STATE_TABLE
            suffix = 1
            while conn.execute("SELECT 1 FROM sqlite_master WHERE name=?", (name,)).fetchone():
                suffix += 1
                name = f"{LEGACY_STATE_TABLE}_{suffix}"
            conn.execute(f"ALTER TABLE adaptive_metric_state RENAME TO {name}")
        conn.execute(_STATE_DDL)
        conn.execute("COMMIT")
    except sqlite3.Error:
        conn.execute("ROLLBACK")
        raise


# ``policy_calibration`` observes realized net minus the entry's base forecast
# (``uncalibrated_policy_value``). State learned under the former target
# (realized minus the already-calibrated forecast) is replaced once.
CALIBRATION_TARGET = "ENTRY_BASE_RESIDUAL_V1"
_CALIBRATION_META_DDL = "CREATE TABLE IF NOT EXISTS adaptive_calibration_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)"
_calibration_target_checked: set[str] = set()


def _calibration_target_current(conn: sqlite3.Connection) -> bool:
    conn.execute(_CALIBRATION_META_DDL)
    row = conn.execute("SELECT value FROM adaptive_calibration_meta WHERE key='target'").fetchone()
    return row is not None and str(row[0]) == CALIBRATION_TARGET


def _mark_fresh_calibration_target(conn: sqlite3.Connection, db_path: str) -> None:
    """A store with no calibration state has nothing learned under the old target."""
    key = os.path.abspath(db_path)
    if key in _calibration_target_checked:
        return
    _calibration_target_checked.add(key)
    if _calibration_target_current(conn):
        return
    present = conn.execute("SELECT 1 FROM adaptive_metric_state WHERE metric='policy_calibration' LIMIT 1").fetchone()
    if present is None:
        conn.execute("INSERT OR REPLACE INTO adaptive_calibration_meta (key, value) VALUES ('target', ?)", (CALIBRATION_TARGET,))
    conn.commit()


_schema_initialized_dbs: set[tuple[str, int]] = set()
_STATE_ROWS_CACHE: dict[tuple[str, str, str], tuple[float, dict[str, list[sqlite3.Row]]]] = {}
_REPORT_CACHE: dict[tuple[str, str, float], tuple[float, dict[str, Any]]] = {}
_REPORT_LOCK = threading.Lock()
_REPORT_CACHE_TTL_SEC = 60.0


def _invalidate_adaptive_caches(db_path: str | None = None) -> None:
    _STATE_ROWS_CACHE.clear()
    _REPORT_CACHE.clear()
    try:
        from backend.services.day_v2.entry_policy_value_v3 import invalidate_v3_cache

        invalidate_v3_cache()
    except Exception:
        pass


def _connect(db_path: str) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path, timeout=15)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA busy_timeout=15000")
    abs_key = os.path.abspath(db_path)
    ino = 0
    size = 0
    with contextlib.suppress(OSError):
        st = Path(abs_key).stat()
        ino = int(st.st_ino)
        size = int(st.st_size)
    if size > 0 and (abs_key, ino) in _schema_initialized_dbs:
        return conn
    _migrate_state_table(conn)
    conn.execute(_STATE_DDL)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS adaptive_candidate_markouts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            engine_id TEXT NOT NULL,
            symbol TEXT NOT NULL,
            setup TEXT NOT NULL,
            regime TEXT NOT NULL,
            strategy_version TEXT NOT NULL,
            signaled INTEGER NOT NULL,
            ref_price REAL NOT NULL,
            roundtrip_cost REAL NOT NULL,
            evaluated_at REAL NOT NULL,
            markouts_json TEXT NOT NULL DEFAULT '{}',
            features_json TEXT NOT NULL DEFAULT '{}',
            learned INTEGER NOT NULL DEFAULT 0,
            resolved INTEGER NOT NULL DEFAULT 0
        )
        """
    )
    # Migration: add features_json to pre-existing markout tables.
    cols = {r["name"] for r in conn.execute("PRAGMA table_info(adaptive_candidate_markouts)").fetchall()}
    if "features_json" not in cols:
        conn.execute("ALTER TABLE adaptive_candidate_markouts ADD COLUMN features_json TEXT NOT NULL DEFAULT '{}'")
    cols = {r["name"] for r in conn.execute("PRAGMA table_info(adaptive_candidate_markouts)").fetchall()}
    if "label_horizon" not in cols:
        conn.execute("ALTER TABLE adaptive_candidate_markouts ADD COLUMN label_horizon REAL NOT NULL DEFAULT 0")
    if "raw_expected_move" not in cols:
        conn.execute("ALTER TABLE adaptive_candidate_markouts ADD COLUMN raw_expected_move REAL")
    if "raw_move_source" not in cols:
        conn.execute("ALTER TABLE adaptive_candidate_markouts ADD COLUMN raw_move_source TEXT")
    if "candidate_state" not in cols:
        conn.execute("ALTER TABLE adaptive_candidate_markouts ADD COLUMN candidate_state TEXT NOT NULL DEFAULT ''")
    # Economic version, DAY lifecycle inputs, decision-time economics, the
    # opportunity identity (one learnable label per opportunity) and fill state.
    for col, ddl in (
        ("economic_version", "TEXT NOT NULL DEFAULT ''"),
        ("lifecycle_json", "TEXT NOT NULL DEFAULT ''"),
        ("economic_json", "TEXT NOT NULL DEFAULT '{}'"),
        ("opportunity_id", "TEXT NOT NULL DEFAULT ''"),
        ("filled", "INTEGER NOT NULL DEFAULT 0"),
        ("lifecycle_learned", "INTEGER NOT NULL DEFAULT 0"),
        ("realized_net", "REAL"),
        ("policy_learned", "INTEGER NOT NULL DEFAULT 0"),
    ):
        if col not in cols:
            conn.execute(f"ALTER TABLE adaptive_candidate_markouts ADD COLUMN {col} {ddl}")
    if "calibration_learned" not in cols:
        conn.execute("ALTER TABLE adaptive_candidate_markouts ADD COLUMN calibration_learned INTEGER NOT NULL DEFAULT 0")
        # Rows that finished the old combined step are not calibration candidates
        # for the close-time backfill. A flag with no metric row is repaired
        # later, one key at a time, and is not treated as already observed.
        conn.execute("UPDATE adaptive_candidate_markouts SET calibration_learned=1 WHERE policy_learned=1 AND calibration_learned=0")
        conn.commit()
    if "calibration_target" not in cols:
        conn.execute("ALTER TABLE adaptive_candidate_markouts ADD COLUMN calibration_target REAL")
    _mark_fresh_calibration_target(conn, db_path)
    # resolve_markouts runs every SCALP cycle; without these, its key repair and
    # unresolved scan are full table scans that grow with the markout history.
    conn.execute("CREATE INDEX IF NOT EXISTS idx_adaptive_markouts_key ON adaptive_candidate_markouts(engine_id, symbol, setup, regime, learned)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_adaptive_markouts_unresolved ON adaptive_candidate_markouts(resolved, id)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_adaptive_markouts_opportunity ON adaptive_candidate_markouts(engine_id, opportunity_id)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_adaptive_markouts_symbol_time ON adaptive_candidate_markouts(engine_id, symbol, evaluated_at)")
    # The open-label read is WHERE resolved=0 AND engine_id=? ORDER BY learned, id.
    # Without this, the planner walks every row of the engine and sorts.
    conn.execute("CREATE INDEX IF NOT EXISTS idx_adaptive_markouts_due ON adaptive_candidate_markouts(resolved, engine_id, learned, id)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_adaptive_markouts_calibration ON adaptive_candidate_markouts(calibration_learned, filled) WHERE realized_net IS NOT NULL")
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS adaptive_linear_model (
            engine_id TEXT NOT NULL,
            model TEXT NOT NULL,
            payload TEXT NOT NULL DEFAULT '{}',
            updated_at TEXT NOT NULL,
            PRIMARY KEY (engine_id, model)
        )
        """
    )
    if ino > 0:
        _schema_initialized_dbs.add((abs_key, ino))
    return conn


def observe(
    db_path: str,
    *,
    engine: str,
    symbol: str,
    setup: str,
    regime: str,
    metric: str,
    value: float,
    strategy_version: str,
    now: float | None = None,
    weight: float = 1.0,
    conn: sqlite3.Connection | None = None,
) -> bool:
    """Fold one current-version observation into the key under the current economic version.

    With ``conn`` the fold joins the caller's transaction and is not committed here.

    Returns False for another strategy version, an unknown metric, a value that
    is not finite or a non-positive weight. ``now`` is the observation time
    (defaults to wall clock); a chronological rebuild passes each label's own
    time so decay matches live learning. ``weight`` is the observation's share
    of one independent sample (mean-form metrics). The decayed second moment
    ``m2`` feeds the reported uncertainty.
    """
    engine_id = str(engine or "").upper()
    if engine_id not in _PRIORS or metric not in _PRIORS[engine_id]:
        return False
    if str(strategy_version or "") != current_strategy_version(engine_id):
        return False
    if value is None or not math.isfinite(float(value)):
        return False
    fold = functools.partial(
        _fold_observation,
        engine=engine,
        symbol=symbol,
        setup=setup,
        regime=regime,
        metric=metric,
        value=value,
        strategy_version=strategy_version,
        now=now,
        weight=weight,
    )
    if conn is not None:
        return fold(conn)
    with _connect(db_path) as own:
        folded = fold(own)
        if folded:
            own.commit()
    return folded


def _fold_observation(
    conn: sqlite3.Connection,
    *,
    engine: str,
    symbol: str,
    setup: str,
    regime: str,
    metric: str,
    value: float,
    strategy_version: str,
    now: float | None = None,
    weight: float = 1.0,
) -> bool:
    """Fold one observation on ``conn`` without committing.

    Callers own the transaction. ``observe`` commits its own connection.
    The close-time calibration learner commits this write together with the
    learned flag."""
    engine_id = str(engine or "").upper()
    if engine_id not in _PRIORS or metric not in _PRIORS[engine_id]:
        return False
    if str(strategy_version or "") != current_strategy_version(engine_id):
        return False
    if value is None or not math.isfinite(float(value)):
        return False
    w = float(weight) if metric in MEAN_FORM_METRICS else 1.0
    if not (math.isfinite(w) and w > 0):
        return False
    value = float(value)
    key = (engine_id, current_economic_version(engine_id), _norm_symbol(symbol), str(setup or "").upper(), str(regime or "").lower(), metric)
    moment = float(now if now is not None else time.time())
    row = conn.execute(
        "SELECT n, ewma, m2, updated_at FROM adaptive_metric_state WHERE engine_id=? AND economic_version=? AND symbol=? AND setup=? AND regime=? AND metric=?",
        key,
    ).fetchone()
    if row is None or float(row["n"]) <= 0:
        n, mean, m2 = w, value, 0.0
    else:
        # Age out the prior sample count so stale evidence stops dominating,
        # then fold in the new observation at its weight.
        decay = _decay_factor(str(row["updated_at"] or ""), moment, engine_id)
        n = float(row["n"]) * decay + w
        alpha = w / n if metric in MEAN_FORM_METRICS else EWMA_ALPHA
        delta = value - float(row["ewma"])
        mean = float(row["ewma"]) + alpha * delta
        m2 = max(0.0, float(row["m2"] or 0.0)) * decay + w * delta * (value - mean)
    conn.execute(
        """
        INSERT INTO adaptive_metric_state (engine_id, economic_version, symbol, setup, regime, metric, n, ewma, m2, updated_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(engine_id, economic_version, symbol, setup, regime, metric) DO UPDATE SET
            n=excluded.n, ewma=excluded.ewma, m2=excluded.m2, updated_at=excluded.updated_at
        """,
        (*key, n, mean, max(0.0, m2), time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(moment))),
    )
    _invalidate_adaptive_caches()
    return True


def _claim_and_fold(
    conn: sqlite3.Connection,
    *,
    row_id: int,
    flag: str,
    engine: str,
    symbol: str,
    setup: str,
    regime: str,
    metric: str,
    value: float,
    strategy_version: str,
    moment: float,
) -> bool:
    """Set one learned flag and fold its observation in a single savepoint.

    A crash before release leaves the flag unset and the observation unwritten.
    A later retry writes both once. Releasing the outermost savepoint commits
    both; a nested savepoint waits for the caller's commit, which then persists
    both or neither. A calibration claim also stores the observed target on the
    row, so a rebuild can replay it without recomputing the entry forecast."""
    if flag == "calibration_learned":
        claim = "UPDATE adaptive_candidate_markouts SET calibration_learned=1, calibration_target=? WHERE id=? AND calibration_learned=0"
        params: tuple = (float(value), int(row_id))
    elif flag == "policy_learned":
        claim = "UPDATE adaptive_candidate_markouts SET policy_learned=1 WHERE id=? AND policy_learned=0"
        params = (int(row_id),)
    else:
        return False
    conn.execute("SAVEPOINT mystic_learn")
    try:
        cur = conn.execute(claim, params)
        if cur.rowcount != 1:
            conn.execute("ROLLBACK TO mystic_learn")
            conn.execute("RELEASE mystic_learn")
            return False
        folded = _fold_observation(
            conn,
            engine=engine,
            symbol=symbol,
            setup=setup,
            regime=regime,
            metric=metric,
            value=value,
            strategy_version=strategy_version,
            now=moment,
        )
        if not folded:
            conn.execute("ROLLBACK TO mystic_learn")
            conn.execute("RELEASE mystic_learn")
            return False
        conn.execute("RELEASE mystic_learn")
        return True
    except Exception:
        conn.execute("ROLLBACK TO mystic_learn")
        conn.execute("RELEASE mystic_learn")
        raise


# Hierarchy levels, broadest first, nested: ENGINE is every row of the engine,
# SETUP every row of the key's setup, RELATED the setup's rows sharing the
# key's symbol or regime, KEY the exact key. ``_level_of`` gives the innermost
# level a row belongs to. Estimates pool within the key's setup only: another
# setup's evidence never moves this setup's value or confidence. The ENGINE
# figure is reported for audit and feeds the outcome dispersion.
LATTICE_LEVELS = ("engine", "setup", "related", "key")
# Relevance of each level to the key, for the reported confidence/uncertainty only.
_LEVEL_RELEVANCE = {"engine": 0.0, "setup": 0.25, "related": 0.5, "key": 1.0}


def _level_of(row: sqlite3.Row, sym: str, stp: str, reg: str) -> str:
    """Innermost level of ``row`` for the key. A blank regime is unknown, not a
    regime: it never matches, so blank rows count at coin + setup and setup only."""
    if str(row["setup"] or "").upper() != stp:
        return "engine"
    same_sym = _norm_symbol(row["symbol"]) == sym
    same_reg = bool(reg) and str(row["regime"] or "").lower() == reg
    if same_sym and same_reg:
        return "key"
    return "related" if (same_sym or same_reg) else "setup"


def _db_stamp(db_path: str) -> tuple[str, int, int]:
    ap = os.path.abspath(db_path)
    with contextlib.suppress(OSError):
        st = Path(ap).stat()
        if Path(f"{ap}-wal").exists():
            return (ap, int(st.st_ino), 1 if st.st_size > 0 else 0)
        return (ap, int(st.st_mtime_ns), int(st.st_size))
    return (ap, 0, 0)


def _state_rows(db_path: str, engine_id: str, metrics: tuple[str, ...]) -> list[sqlite3.Row]:
    """Current-economic-version state rows of one engine for the given metrics."""
    eco = current_economic_version(engine_id)
    ckey = (*_db_stamp(db_path), engine_id, eco)
    now_mono = time.monotonic()
    hit = _STATE_ROWS_CACHE.get(ckey)
    if hit is not None and (now_mono - hit[0]) < 2.0:
        by_m = hit[1]
        out: list[sqlite3.Row] = []
        for m in metrics:
            out.extend(by_m.get(m, ()))
        return out
    try:
        with _connect(db_path) as conn:
            all_rows = conn.execute(
                "SELECT symbol, setup, regime, metric, n, ewma, m2, updated_at FROM adaptive_metric_state WHERE engine_id=? AND economic_version=?",
                (engine_id, eco),
            ).fetchall()
        by_metric: dict[str, list[sqlite3.Row]] = {}
        for r in all_rows:
            by_metric.setdefault(str(r["metric"]), []).append(r)
        if len(_STATE_ROWS_CACHE) > 32:
            _STATE_ROWS_CACHE.clear()
        _STATE_ROWS_CACHE[ckey] = (now_mono, by_metric)
        result: list[sqlite3.Row] = []
        for m in metrics:
            result.extend(by_metric.get(m, ()))
        return result
    except sqlite3.Error:
        return []


def _lattice(
    rows: list[sqlite3.Row],
    *,
    engine_id: str,
    symbol: str,
    setup: str,
    regime: str,
    weights: dict[str, float],
    prior: float,
    now: float | None = None,
    include_engine: bool = False,
) -> dict[str, Any]:
    """Hierarchical posterior mean of a (weighted) metric set at one key.

    Evidence is decayed sample count times the metric weight. Starting from the
    prior, each nested level from SETUP to KEY is the mean of all evidence
    inside it, shrunk toward the level above by ``PRIOR_STRENGTH / (PRIOR_STRENGTH + W)``.
    With no evidence at a level the parent passes through unchanged. There is no
    sample floor. The ENGINE level moves the posterior only when
    ``include_engine`` is set. Entry estimates leave it off.
    """
    sym, stp, reg = _norm_symbol(symbol), str(setup or "").upper(), str(regime or "").lower()
    moment = float(now) if now is not None else _data_clock(rows)
    acc = {lvl: [0.0, 0.0, 0.0] for lvl in LATTICE_LEVELS}
    acc_same_reg = {lvl: [0.0, 0.0, 0.0] for lvl in LATTICE_LEVELS}
    key_n: dict[str, float] = dict.fromkeys(weights, 0.0)
    is_hold_adv = bool(weights) and all(str(m).startswith("hold_adv_") for m in weights)
    is_claim_gross = bool(weights) and set(weights) == {"claim_gross"}
    is_mkt_query = stp.endswith(DAY_MARKET_STATE_SUFFIX)
    has_same_pop = False
    if is_hold_adv and engine_id == DAY_ENGINE:
        has_same_pop = any(
            float(weights.get(str(r["metric"]), 0.0)) > 0
            and float(r["n"] or 0.0) > 0
            and not _is_forensic_key(engine_id, r["symbol"], r["setup"], r["regime"])
            and (str(r["setup"] or "").upper().endswith(DAY_MARKET_STATE_SUFFIX) == is_mkt_query)
            for r in rows
        )
    if is_hold_adv and engine_id == DAY_ENGINE and len(weights) > 1:
        scaled_weights: dict[str, float] = {}
        for m, w in weights.items():
            try:
                h = float(str(m).split("_")[-1])
                scaled_weights[m] = float(w) * (min(1.0, 900.0 / max(900.0, h)) ** 0.5)
            except ValueError:
                scaled_weights[m] = float(w)
        weights = scaled_weights
    for row in rows:
        metric_w = float(weights.get(str(row["metric"]), 0.0))
        raw_n = float(row["n"] or 0.0)
        if metric_w <= 0 or raw_n <= 0 or _is_forensic_key(engine_id, row["symbol"], row["setup"], row["regime"]):
            continue
        if is_hold_adv and engine_id == DAY_ENGINE and has_same_pop:
            if str(row["setup"] or "").upper().endswith(DAY_MARKET_STATE_SUFFIX) != is_mkt_query:
                continue
        n = raw_n * _decay_factor(str(row["updated_at"] or ""), moment, engine_id)
        mean = float(row["ewma"])
        var = max(0.0, float(row["m2"] or 0.0)) / raw_n
        level = _level_of(row, sym, stp, reg)
        w = metric_w * n
        bucket = acc[level]
        bucket[0] += w
        bucket[1] += w * mean
        bucket[2] += w * (var + mean * mean)
        if str(row["setup"] or "").upper() == stp and bool(reg) and str(row["regime"] or "").lower() == reg:
            sb = acc_same_reg[level]
            sb[0] += w
            sb[1] += w * mean
            sb[2] += w * (var + mean * mean)
        if level == "key":
            key_n[str(row["metric"])] += n
    ps = (PRIOR_STRENGTH / float(len(HOLD_ADVANTAGE_HORIZONS))) if is_hold_adv else PRIOR_STRENGTH
    w_same_reg = acc_same_reg["related"][0] + acc_same_reg["key"][0]
    w_other = sum(acc[lvl][0] for lvl in LATTICE_LEVELS) - w_same_reg
    isolate_regime = (is_hold_adv or is_claim_gross) and w_same_reg > 0.0 and w_other > 0.0
    ps_reg = (PRIOR_STRENGTH / float(len(LATTICE_LEVELS))) if is_claim_gross else ps
    mu = prior
    level_means: dict[str, float] = {}
    nested_w: dict[str, float] = {}
    for i, level in enumerate(LATTICE_LEVELS):
        inner = LATTICE_LEVELS[i:]
        w = sum(acc[lvl][0] for lvl in inner)
        s = sum(acc[lvl][1] for lvl in inner)
        nested_w[level] = w
        if level == "engine" and not include_engine:
            level_means[level] = (ps * prior + s) / (ps + w)
            continue
        if isolate_regime:
            if level in ("engine", "setup"):
                level_means[level] = (ps * mu + s) / (ps + w)
                continue
            w_reg = sum(acc_same_reg[lvl][0] for lvl in inner)
            s_reg = sum(acc_same_reg[lvl][1] for lvl in inner)
            mu = (ps_reg * mu + s_reg) / (ps_reg + w_reg)
            level_means[level] = mu
            continue
        mu = (ps * mu + s) / (ps + w)
        level_means[level] = mu
    if is_hold_adv and engine_id == DAY_ENGINE and stp.endswith(DAY_MARKET_STATE_SUFFIX):
        w_cr = 0.0
        s_cr = 0.0
        n_stp_cr = 0
        for row in rows:
            metric_w = float(weights.get(str(row["metric"]), 0.0))
            raw_n = float(row["n"] or 0.0)
            if metric_w <= 0 or raw_n <= 0:
                continue
            r_sym = _norm_symbol(row["symbol"])
            r_stp = str(row["setup"] or "").upper()
            r_reg = str(row["regime"] or "").lower()
            if r_sym == sym and r_reg == reg and r_stp.endswith(DAY_MARKET_STATE_SUFFIX):
                w = metric_w * raw_n * _decay_factor(str(row["updated_at"] or ""), moment, engine_id)
                w_cr += w
                s_cr += w * float(row["ewma"])
                if r_stp != stp:
                    n_stp_cr += 1
        if n_stp_cr > 0 and w_cr > 0.0:
            m_cr = s_cr / w_cr
            mu = 0.75 * mu + 0.25 * m_cr + (0.25 * m_cr if m_cr < 0.0 else 0.0)
            level_means["key"] = mu
    total_w = nested_w["engine"]
    sigma2 = 0.0
    if total_w > 0:
        m1 = sum(b[1] for b in acc.values()) / total_w
        sigma2 = max(0.0, sum(b[2] for b in acc.values()) / total_w - m1 * m1)
    relevant = sum(acc[lvl][0] * _LEVEL_RELEVANCE[lvl] for lvl in LATTICE_LEVELS)
    return {
        "mean": mu,
        "prior": prior,
        "parent": level_means["related"],
        "levels": level_means,
        "level_weights": nested_w,
        "key_weight": acc["key"][0],
        "pooled_weight": nested_w["setup"] - acc["key"][0],
        "key_n": key_n,
        "n": sum(key_n.values()),
        "confidence": relevant / (PRIOR_STRENGTH + relevant),
        "sd": math.sqrt(sigma2 / (PRIOR_STRENGTH + relevant)) if sigma2 > 0 else 0.0,
        "version": ADAPTIVE_STATE_VERSION,
    }


def estimate(
    db_path: str,
    engine: str,
    symbol: str,
    setup: str,
    regime: str,
    metric: str,
    *,
    now: float | None = None,
    include_engine: bool = False,
) -> dict[str, Any]:
    """Hierarchical shrunk mean of one metric at one key (see ``_lattice``).

    ``include_engine`` lets continuation borrow across setups of the same
    engine. Entry estimates leave it false, so one setup's trades never move
    another setup's expected net.
    """
    engine_id = str(engine or "").upper()
    prior = _prior(engine_id, metric)
    if engine_id not in _PRIORS:
        return {"mean": prior, "n": 0.0, "prior": prior, "parent": prior, "confidence": 0.0, "sd": 0.0, "version": ADAPTIVE_STATE_VERSION}
    rows = _state_rows(db_path, engine_id, (metric,))
    return _lattice(rows, engine_id=engine_id, symbol=symbol, setup=setup, regime=regime, weights={metric: 1.0}, prior=prior, now=now, include_engine=include_engine)


def _tilt(mean: float, prior: float) -> float:
    if prior == 0:
        return 0.0
    return math.tanh((mean - prior) / abs(prior))


# ``trade_net`` plus ``trade_net_calibration`` is the realized net of the installed
# exit policy. It is recorded beside every DAY candidate and is not the entry value:
# its labels are produced by the continuation surface's own exits, so pricing entry
# with it makes the entry learn whatever hold the exit chose. ``lifecycle_net`` and
# ``policy_gap`` stay recorded.
DAY_POLICY_BASE = "trade_net"
# Live DAY entry value: the continuation surface read at the just-filled state.
# A filled position starts at net = -round-trip cost and is worth that plus the
# learned advantage of holding it, which is exactly what the first continuation
# check compares. Entry and continuation therefore price one objective.
DAY_ENTRY_VALUE_BASE = "continuation_value"
DAY_NET_PARTS: tuple[tuple[str, float], ...] = (("trade_net", 1.0),)


def policy_gap(db_path: str, engine: str, symbol: str, setup: str, regime: str, *, now: float | None = None, rows: list | None = None) -> dict[str, Any]:
    """Learned realized-minus-market gap of the live policy at one key.

    The exit policy is shared by every setup of the engine, so the estimate
    borrows engine-wide evidence. Prior 0: a cold engine is priced at its market
    label. Fee-losing fills push it down and fills that beat their market label
    push it up.
    """
    engine_id = str(engine or "").upper()
    if rows is None:
        rows = _state_rows(db_path, engine_id, ("policy_gap",))
    gap_rows = [r for r in rows if str(r["metric"]) == "policy_gap"]
    return _lattice(gap_rows, engine_id=engine_id, symbol=symbol, setup=setup, regime=regime, weights={"policy_gap": 1.0}, prior=_prior(engine_id, "policy_gap"), now=now, include_engine=True)


def policy_calibration(db_path: str, engine: str, symbol: str, setup: str, regime: str, *, now: float | None = None, rows: list | None = None) -> dict[str, Any]:
    """Shrunk mean of realized policy net minus the entry's base (uncalibrated) forecast.

    Added to the base forecast, it is the learned estimate of that base's
    residual. Prior 0. A result below its base pulls the next forecast down,
    one above it can pull the next forecast up. There is no fixed offset.
    """
    engine_id = str(engine or "").upper()
    if rows is None:
        rows = _state_rows(db_path, engine_id, ("policy_calibration",))
    cal_rows = [r for r in rows if str(r["metric"]) == "policy_calibration"]
    return _lattice(
        cal_rows,
        engine_id=engine_id,
        symbol=symbol,
        setup=setup,
        regime=regime,
        weights={"policy_calibration": 1.0},
        prior=_prior(engine_id, "policy_calibration"),
        now=now,
        include_engine=True,
    )


def day_net_expectancy(db_path: str, symbol: str, setup: str, regime: str, *, now: float | None = None) -> dict[str, Any]:
    """Expected realized net of the live DAY exit policy for one key.

    The base is the hierarchical posterior of ``trade_net`` (key, then the
    same setup sharing symbol or regime, then the setup, prior 0). ``trade_net_calibration``
    is the learned residual of closes against that base. Lifecycle labels and
    ``policy_gap`` are reported and are not added.
    """
    rows = _state_rows(db_path, DAY_ENGINE, ("trade_net", "lifecycle_net", "policy_gap", "trade_net_calibration"))
    gap = policy_gap(db_path, DAY_ENGINE, symbol, setup, regime, now=now, rows=rows)
    lat = _lattice(
        [r for r in rows if str(r["metric"]) == "trade_net"],
        engine_id=DAY_ENGINE,
        symbol=symbol,
        setup=setup,
        regime=regime,
        weights={"trade_net": 1.0},
        prior=_prior(DAY_ENGINE, "trade_net"),
        now=now,
    )
    calibration = _lattice(
        [r for r in rows if str(r["metric"]) == "trade_net_calibration"],
        engine_id=DAY_ENGINE,
        symbol=symbol,
        setup=setup,
        regime=regime,
        weights={"trade_net_calibration": 1.0},
        prior=_prior(DAY_ENGINE, "trade_net_calibration"),
        now=now,
        include_engine=True,
    )
    market = _lattice(
        [r for r in rows if str(r["metric"]) == "lifecycle_net"],
        engine_id=DAY_ENGINE,
        symbol=symbol,
        setup=setup,
        regime=regime,
        weights={"lifecycle_net": LIFECYCLE_WEIGHT},
        prior=_prior(DAY_ENGINE, "lifecycle_net"),
        now=now,
    )
    return {
        "parent": lat["parent"],
        "prior": lat["prior"],
        "levels": lat["levels"],
        "level_weights": lat["level_weights"],
        "n_trade": lat["key_n"]["trade_net"],
        "n_lifecycle": market["key_n"]["lifecycle_net"],
        "weight": lat["key_weight"],
        "pooled_weight": lat["pooled_weight"],
        "confidence": lat["confidence"],
        "sd": lat["sd"],
        "market_alpha": market["mean"],
        "policy_gap": float(gap["mean"]),
        "n_policy_gap": gap["level_weights"]["engine"],
        "uncalibrated_mean": lat["mean"],
        "policy_calibration": float(calibration["mean"]),
        "n_policy_calibration": calibration["level_weights"]["engine"],
        "mean": lat["mean"] + float(calibration["mean"]),
    }


def day_learned_setup(setup: str, *, detector_fired: bool) -> str:
    """Population key for one DAY state.

    The detector names a tighter state of the same family. An unfired structural
    state does not inherit that state's evidence, and the suffix is not a
    permission bit: ``day_decision`` prices either key the same way.
    """
    name = str(setup or "").upper()
    if name.endswith(DAY_MARKET_STATE_SUFFIX):
        name = name[: -len(DAY_MARKET_STATE_SUFFIX)]
    return name if detector_fired else f"{name}{DAY_MARKET_STATE_SUFFIX}"


def day_geometry_setup(setup: str) -> str:
    """Setup family used for structure and the exit objective, without the learned-population suffix."""
    name = str(setup or "").upper()
    if name.endswith(DAY_MARKET_STATE_SUFFIX):
        return name[: -len(DAY_MARKET_STATE_SUFFIX)]
    return name


def scalp_learned_setup(setup: str, *, claim_fired: bool) -> str:
    """Population key for one SCALP state (genuine pattern claim vs unclaimed market fallback)."""
    name = str(setup or "").upper()
    if name.endswith(DAY_MARKET_STATE_SUFFIX):
        name = name[: -len(DAY_MARKET_STATE_SUFFIX)]
    return name if claim_fired else f"{name}{DAY_MARKET_STATE_SUFFIX}"


def scalp_geometry_setup(setup: str) -> str:
    """Base SCALP setup family without the learned-population suffix."""
    return day_geometry_setup(setup)


def hold_remaining_metric(unrealized_net: float) -> str:
    """Which continuation posterior the current mark reads. The sign is state, not a gate."""
    return "hold_remaining_up" if float(unrealized_net) > 0.0 else "hold_remaining_down"


def continuation_terminal(
    db_path: str,
    engine: str,
    symbol: str,
    setup: str,
    regime: str,
    unrealized_net: float,
    *,
    now: float | None = None,
    features: dict | None = None,
) -> float | None:
    """Expected net if the position is kept, from the current mark plus learned remaining value.

    Remaining value is a neutral prior of 0, so a cold state holds. Negative
    evidence that keeping the position gave back money makes the terminal worse
    than cashing out. Later positive evidence raises it again. SCALP reads its
    learned continuation value over the full position state; before one is
    installed for the current economics its advantage is 0.
    """
    try:
        mark = float(unrealized_net)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(mark):
        return None
    engine_id = str(engine or "").upper()
    if engine_id not in _PRIORS:
        return None
    from backend.services.continuation_surface import advantage_authority, installed_aggregator, surface_advantage

    moment = float(now if now is not None else time.time())
    if engine_id == SCALP_ENGINE:
        from backend.services.scalp_v2 import continuation_value

        state = features if isinstance(features, dict) else {"net": mark}
        entry = state.get("entry_economic")
        read = continuation_value.value(db_path, symbol, setup, regime, state, continuation_value.entry_state(entry if isinstance(entry, dict) else None))
        return mark + (float(read["advantage"]) if read is not None else 0.0)
    if advantage_authority(db_path, engine_id):
        state = features if isinstance(features, dict) else {"net": mark}
        advantage = surface_advantage(db_path, engine_id, symbol, setup, regime, state, moment, how=installed_aggregator(db_path, engine_id))
        if advantage is None or not math.isfinite(float(advantage)):
            return mark
        return mark + float(advantage)
    remaining = estimate(db_path, engine_id, symbol, setup, regime, hold_remaining_metric(mark), now=now, include_engine=True)
    mean = float(remaining["mean"])
    if not math.isfinite(mean):
        return None
    return mark + mean


def learned_hold_or_exit(*, expected_terminal_net: float | None, unrealized_net: float) -> str:
    """Compare cashing out now with the learned terminal net of this state.

    ``exit`` when the learned terminal is worse than the net available now.
    A missing or non-finite terminal is neutral, so the position holds.
    Age is not an input.
    """
    if expected_terminal_net is None:
        return "hold"
    try:
        terminal = float(expected_terminal_net)
        mark = float(unrealized_net)
    except (TypeError, ValueError):
        return "hold"
    if not math.isfinite(terminal) or not math.isfinite(mark):
        return "hold"
    if terminal < mark:
        return "exit"
    return "hold"


def day_size_mult(expected_net: float, risk: float) -> float:
    """Bounded size from expected net per unit of adverse risk (as SCALP sizes
    its final edge). Negative evidence shrinks toward the floor; it never blocks."""
    lo, hi = SIZE_BOUNDS[DAY_ENGINE]
    tilt = math.tanh(float(expected_net) / risk) if risk > 0 else 0.0
    return _clamp(1.0 + 0.30 * tilt, lo, hi)


def day_entry_value(db_path: str, symbol: str, setup: str, regime: str, *, cost: float, now: float | None = None) -> dict[str, Any]:
    """Continuation terminal of a DAY position at the moment it would fill.

    The fresh state is net = -cost with no excursion, age 0. Its value is that net
    plus the installed continuation advantage, read with the same surface and
    aggregator the live continuation check uses. This is a hold value. It is not
    the expected net of entering, and it does not authorize a buy.
    """
    from backend.services.continuation_surface import advantage_authority, horizons_for, installed_aggregator, metric_name, state_features, surface_advantage

    if now is None:
        moment = _data_clock(_state_rows(db_path, DAY_ENGINE, tuple(metric_name(h) for h in horizons_for(DAY_ENGINE))))
    else:
        moment = float(now)
    net = -float(cost)
    state = state_features(entry=1.0, mark=1.0, net=net, mfe=0.0, mae=0.0, high_water=1.0, prev_net=None, age_sec=0.0)
    authority = advantage_authority(db_path, DAY_ENGINE)
    how = installed_aggregator(db_path, DAY_ENGINE) if authority else ""
    advantage = surface_advantage(db_path, DAY_ENGINE, symbol, setup, regime, state, moment, how=how) if authority else None
    informed = advantage is not None and math.isfinite(float(advantage))
    held = float(advantage) if informed else 0.0
    return {"value": net + held, "net": net, "advantage": held, "informed": informed, "how": how, "state": state}


def day_decision(db_path: str, symbol: str, setup: str, regime: str, *, features: dict | None = None, now: float | None = None) -> dict[str, Any]:
    """What the next DAY candidate reads. Ranking, size, objective and runner only.

    ``entry_expected_policy_net`` is ENTRY_POLICY_VALUE_V3: the causal,
    state-conditioned, continuous regularized expected policy net, already net
    of execution or canonical planning cost. It is the rank score and sets the
    bounded size. The continuation terminal (``day_entry_value``) is recorded
    beside it and is not that number. Learned move potential (MFE) sets the
    objective. Ranking never removes a candidate. ``trade_net`` stays a diagnostic.
    """
    from backend.config.trading_economics import canonical_roundtrip_cost_pct
    from backend.services.day_v2.entry_policy_value import ENTRY_POLICY_VALUE_V3, entry_policy_value

    mfe = estimate(db_path, DAY_ENGINE, symbol, setup, regime, "trade_mfe", now=now)
    mae = estimate(db_path, DAY_ENGINE, symbol, setup, regime, "trade_mae", now=now)
    timing = estimate(db_path, DAY_ENGINE, symbol, setup, regime, "trade_time_to_mfe_min", now=now)
    peak_timing = estimate(db_path, DAY_ENGINE, symbol, setup, regime, "trade_mfe_peak_min", now=now)
    hold_est = estimate(db_path, DAY_ENGINE, symbol, setup, regime, "trade_hold_min", now=now)
    continuation = estimate(db_path, DAY_ENGINE, symbol, setup, regime, "trade_continuation", now=now)
    forward = estimate(db_path, DAY_ENGINE, symbol, setup, regime, "markout_forward", now=now)
    net = day_net_expectancy(db_path, symbol, setup, regime, now=now)
    cost = canonical_roundtrip_cost_pct()
    entry = day_entry_value(db_path, symbol, setup, regime, cost=cost, now=now)
    terminal = float(entry["value"])
    policy = entry_policy_value(
        db_path,
        symbol,
        setup,
        regime,
        features=features,
        now=now,
        version=ENTRY_POLICY_VALUE_V3,
    )
    expected = float(policy["mean"])
    risk = float(policy["sd"]) if float(policy["sd"]) > 0.0 else cost
    size_mult = day_size_mult(expected, risk)
    abstain_flag, abstain_reason = _abstain(expected, prior=float(policy["prior"]))
    # The objective distance only breaks ranking ties.
    economic = {
        "engine_id": DAY_ENGINE,
        "economic_version": current_economic_version(DAY_ENGINE),
        "raw_expected_move": 0.0,
        "hierarchical_net": net["mean"],
        "state_tilt": float(policy.get("state_tilt", 0.0)),
        "state_model_n": round(float(policy.get("effective_sample_size", policy["n"])), 3),
        "learned_expected_gross_return": expected + cost,
        "calibration_adjustment": 0.0,
        "expected_gross": expected + cost,
        "expected_cost": cost,
        "learned_expected_net_return": expected,
        "adaptive_correction": expected - float(policy["prior"]),
        "uncertainty": float(policy["sd"]),
        "downside": mae["mean"],
        "confidence_weight": float(policy["confidence"]),
        "setup_expected_edge": net["levels"]["setup"],
        "correlation_adjustment": {"applied": False, "edge": 0.0, "size_mult": 1.0},
        "expected_net_edge": expected,
        "final_learned_net_edge": expected,
        "size_effect": size_mult - 1.0,
        "levels": {lvl: round(float(v), 6) for lvl, v in net["levels"].items()},
        "level_weights": {lvl: round(float(v), 3) for lvl, v in net["level_weights"].items()},
        "entry_policy_levels": {lvl: round(float(v), 6) for lvl, v in policy["levels"].items()},
        "entry_policy_level_weights": {lvl: round(float(v), 3) for lvl, v in policy["level_weights"].items()},
        "trade_net_levels": {lvl: round(float(v), 6) for lvl, v in net["levels"].items()},
        "trade_net_level_weights": {lvl: round(float(v), 3) for lvl, v in net["level_weights"].items()},
        "n_trade": round(net["n_trade"], 3),
        "n_lifecycle": round(net["n_lifecycle"], 3),
        "policy_base": ENTRY_POLICY_VALUE_V3,
        "entry_policy_version": ENTRY_POLICY_VALUE_V3,
        "entry_policy_feature_version": policy.get("feature_version", ""),
        "entry_policy_model_digest": policy.get("model_digest", ""),
        "entry_policy_population": policy.get("population", ""),
        "entry_policy_directional_regime": policy.get("directional_regime", ""),
        "entry_policy_nominal_weight": round(float(policy.get("nominal_weight", policy["n"])), 3),
        "entry_policy_effective_sample_size": round(float(policy.get("effective_sample_size", policy["n"])), 3),
        "market_alpha": net["market_alpha"],
        "policy_gap": net["policy_gap"],
        "lifecycle_policy_estimate": net["market_alpha"] + net["policy_gap"],
        "n_policy_gap": round(net["n_policy_gap"], 3),
        "uncalibrated_policy_value": expected,
        "policy_calibration": 0.0,
        "n_policy_calibration": 0.0,
        "policy_value": expected,
        "entry_expected_policy_net": expected,
        "entry_policy_parent": float(policy["parent"]),
        "entry_policy_n": round(float(policy["n"]), 3),
        "entry_policy_key_weight": round(float(policy["key_weight"]), 3),
        "entry_policy_engine_weight": round(float(policy.get("engine_weight", policy["level_weights"]["engine"])), 3),
        "entry_policy_sd": float(policy["sd"]),
        "entry_policy_engine_sd": float(policy.get("engine_sd", 0.0)),
        "entry_policy_setup_sd": float(policy.get("setup_sd", 0.0)),
        "entry_policy_related_sd": float(policy.get("related_sd", 0.0)),
        "entry_policy_key_sd": float(policy.get("key_sd", 0.0)),
        "continuation_terminal_net": terminal,
        "continuation_entry_net": entry["net"],
        "continuation_entry_advantage": entry["advantage"],
        "continuation_entry_informed": entry["informed"],
        "continuation_entry_how": entry["how"],
        "trade_net_value": net["mean"],
        "trade_net_uncalibrated": net["uncalibrated_mean"],
        "trade_net_calibration": net["policy_calibration"],
        "n_trade_net_calibration": round(net["n_policy_calibration"], 3),
    }
    return {
        "adaptive_state_version": adaptive_format(DAY_ENGINE),
        "economic_version": current_economic_version(DAY_ENGINE),
        "engine_id": DAY_ENGINE,
        "symbol": str(symbol or "").upper(),
        "setup": str(setup or "").upper(),
        "regime": str(regime or "").lower(),
        "expected_move": mfe["mean"],
        "expected_move_prior": mfe["prior"],
        "expected_net": expected,
        "entry_expected_policy_net": expected,
        "continuation_terminal_net": terminal,
        "expected_net_parent": float(policy["parent"]),
        "net_confidence": float(policy["confidence"]),
        "confidence": float(policy["confidence"]),
        "abstain": abstain_flag,
        "abstain_reason": abstain_reason,
        "abstain_net_edge": expected,
        "abstain_confidence": float(policy["confidence"]),
        "abstain_live_veto": False,
        "uncertainty": float(policy["sd"]),
        "n_entry_policy": round(float(policy["n"]), 3),
        "economic": economic,
        "mfe": mfe["mean"],
        "mae": mae["mean"],
        "time_to_mfe_min": timing["mean"],
        "mfe_peak_min": peak_timing["mean"],
        "expected_hold_min": hold_est["mean"],
        "continuation": continuation["mean"],
        "size_mult": size_mult,
        "objective_atr_mult": _clamp(1.0 + 0.35 * _tilt(mfe["mean"], mfe["prior"]), *OBJECTIVE_ATR_BOUNDS),
        "structural_emphasis": _clamp(1.0 + 0.15 * _tilt(mfe["mean"], mfe["prior"]), *STRUCTURAL_EMPHASIS_BOUNDS),
        "runner_activation_mult": _clamp(timing["mean"] / timing["prior"], *ACTIVATION_BOUNDS),
        "runner_trail_mult": _clamp(mae["mean"] / mae["prior"], *TRAIL_BOUNDS),
        "runner_tighten_mult": _clamp(0.75 + 0.40 * (continuation["mean"] / continuation["prior"]), *TIGHTEN_BOUNDS),
        "risk_estimate": mae["mean"],
        "n_mfe": mfe["n"],
        "n_forward": forward["n"],
        "n_trade_net": net["n_trade"],
    }


def _micro_features(raw: dict | None) -> dict[str, float]:
    """Pull the fixed SCALP microstructure vector out of a raw feature dict."""
    raw = raw if isinstance(raw, dict) else {}
    out: dict[str, float] = {}
    for f in SCALP_MICRO_FEATURES:
        try:
            out[f] = float(raw.get(f) or 0.0)
        except (TypeError, ValueError):
            out[f] = 0.0
    return out


def _model_key(engine_id: str, model: str) -> str:
    """Linear models are scoped to the economic version like metric state."""
    return f"{model}@{current_economic_version(engine_id)}"


def _load_linear(conn: sqlite3.Connection, engine_id: str, model: str) -> dict[str, Any]:
    row = conn.execute(
        "SELECT payload FROM adaptive_linear_model WHERE engine_id=? AND model=?",
        (engine_id, _model_key(engine_id, model)),
    ).fetchone()
    if row and row["payload"]:
        try:
            st = json.loads(row["payload"])
            if isinstance(st, dict):
                st.setdefault("n", 0)
                st.setdefault("bias", 0.0)
                st.setdefault("w", {})
                st.setdefault("mu", {})
                st.setdefault("s2", {})
                return st
        except (ValueError, TypeError):
            pass
    return {"n": 0, "bias": 0.0, "w": {}, "mu": {}, "s2": {}}


def _standardize(st: dict[str, Any], feats: dict[str, float]) -> dict[str, float]:
    z: dict[str, float] = {}
    for f, x in feats.items():
        mu = float(st["mu"].get(f, 0.0))
        s2 = float(st["s2"].get(f, 1.0))
        z[f] = (x - mu) / math.sqrt(s2 + 1e-9)
    return z


def update_linear_model(
    db_path: str,
    engine: str,
    model: str,
    features: dict | None,
    target: float,
    *,
    now: float | None = None,
    weight: float = 1.0,
    conn: sqlite3.Connection | None = None,
) -> None:
    """One online (normalised-LMS) step, scaled by the sample's ``weight`` in [0, 1].
    Standardisation stats adapt via EWMA; weights are clamped. With ``conn`` the
    step joins the caller's transaction and is not committed here."""
    step = _clamp(float(weight), 0.0, 1.0) if math.isfinite(float(weight)) else 0.0
    if step <= 0:
        return
    raw = features if isinstance(features, dict) else {}
    try:
        age = float(raw.get("data_age_sec") or 0.0)
    except (TypeError, ValueError):
        age = 0.0
    if age > 10.0:
        return
    feats = _micro_features(features)
    if not any(math.isfinite(v) and v != 0.0 for v in feats.values()) or not math.isfinite(float(target)):
        return
    if any(not math.isfinite(v) for v in feats.values()):
        return
    engine_id = str(engine or "").upper()
    if conn is not None:
        _linear_step(conn, engine_id, model, feats, target, step, now)
        return
    with _connect(db_path) as own:
        _linear_step(own, engine_id, model, feats, target, step, now)
        own.commit()


def _linear_step(conn: sqlite3.Connection, engine_id: str, model: str, feats: dict[str, float], target: float, step: float, now: float | None) -> None:
    st = _load_linear(conn, engine_id, model)
    a = MICRO_MODEL_STD_ALPHA * step
    lr = MICRO_MODEL_LR * step
    for f, x in feats.items():
        mu = float(st["mu"].get(f, x))
        new_mu = (1.0 - a) * mu + a * x
        s2 = float(st["s2"].get(f, 1.0))
        new_s2 = (1.0 - a) * s2 + a * (x - new_mu) ** 2
        st["mu"][f] = new_mu
        st["s2"][f] = max(new_s2, 1e-9)
    z = _standardize(st, feats)
    pred = float(st["bias"]) + sum(float(st["w"].get(f, 0.0)) * z[f] for f in feats)
    err = float(target) - pred
    st["bias"] = float(st["bias"]) + lr * err
    for f in feats:
        w = float(st["w"].get(f, 0.0)) + lr * err * z[f]
        st["w"][f] = _clamp(w, -MICRO_MODEL_W_MAX, MICRO_MODEL_W_MAX)
    st["n"] = float(st.get("n", 0)) + step
    conn.execute(
        """
        INSERT INTO adaptive_linear_model (engine_id, model, payload, updated_at)
        VALUES (?, ?, ?, ?)
        ON CONFLICT(engine_id, model) DO UPDATE SET payload=excluded.payload, updated_at=excluded.updated_at
        """,
        (engine_id, _model_key(engine_id, model), json.dumps(st, separators=(",", ":")), time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now if now is not None else time.time()))),
    )


def micro_edge_tilt(db_path: str, engine: str, features: dict | None) -> tuple[float, float]:
    """Bounded, zero-centred microstructure edge tilt (excludes the bias/mean).
    Returns (tilt, n), n the weighted sample count. Empty features or a cold
    model return (0.0, 0)."""
    feats = _micro_features(features)
    if not any(v != 0.0 for v in feats.values()):
        return 0.0, 0
    engine_id = str(engine or "").upper()
    try:
        with _connect(db_path) as conn:
            st = _load_linear(conn, engine_id, "micro_edge")
    except sqlite3.Error:
        return 0.0, 0
    n = float(st.get("n", 0) or 0)
    if n <= 0:
        return 0.0, 0
    z = _standardize(st, feats)
    tilt = sum(float(st["w"].get(f, 0.0)) * z[f] for f in feats)
    return _clamp(tilt, -MICRO_MODEL_TILT_MAX, MICRO_MODEL_TILT_MAX), n


def learn_micro_weight(
    db_path: str,
    *,
    strategy_version: str,
    tilt: float,
    miss: float,
    now: float | None = None,
    weight: float = 1.0,
    conn: sqlite3.Connection | None = None,
) -> bool:
    """Fold one resolved claim into the micro-weight moments.

    ``tilt`` is the decision-time micro term before the weight; ``miss`` is the
    realized label minus the executable edge before micro (what micro had to
    explain). A zero tilt carries no information and is skipped.
    """
    t, e = float(tilt), float(miss)
    if t == 0.0 or not (math.isfinite(t) and math.isfinite(e)):
        return False
    sym, stp, reg = MICRO_WEIGHT_KEY
    wrote = False
    for metric, value in zip(MICRO_WEIGHT_METRICS, (t * t, t * e), strict=True):
        wrote = observe(db_path, engine=SCALP_ENGINE, symbol=sym, setup=stp, regime=reg, metric=metric, value=value, strategy_version=strategy_version, now=now, weight=weight, conn=conn) or wrote
    return wrote


def micro_weight(db_path: str, *, now: float | None = None) -> dict[str, float]:
    """Learned weight on the micro term, in [0, 1], prior 1.

    Ridge regression of ``miss`` on ``tilt`` toward slope 1: the micro model
    keeps its full weight until resolved claims show its tilt does not explain
    what the edge before micro missed, then the weight falls continuously,
    down to 0 when the tilt points the wrong way. It can never amplify.
    """
    rows = [r for r in _state_rows(db_path, SCALP_ENGINE, MICRO_WEIGHT_METRICS) if (str(r["symbol"]), str(r["setup"]), str(r["regime"])) == MICRO_WEIGHT_KEY]
    moment = float(now) if now is not None else _data_clock(rows)
    stats = {str(r["metric"]): (float(r["n"] or 0.0) * _decay_factor(str(r["updated_at"] or ""), moment, SCALP_ENGINE), float(r["ewma"])) for r in rows}
    n_tt, m_tt = stats.get("micro_tilt_sq", (0.0, 0.0))
    n_te, m_te = stats.get("micro_tilt_x_miss", (0.0, 0.0))
    info = PRIOR_STRENGTH * MICRO_WEIGHT_PRIOR_VAR
    sum_tt = n_tt * max(0.0, m_tt)
    sum_te = n_te * m_te
    return {"weight": _clamp((info + sum_te) / (info + sum_tt), 0.0, 1.0), "n": n_tt, "slope_raw": (sum_te / sum_tt) if sum_tt > 0 else 1.0}


def learn_claim_label(
    db_path: str,
    *,
    symbol: str,
    setup: str,
    regime: str,
    strategy_version: str,
    raw: float,
    gross: float,
    now: float | None = None,
    weight: float = 1.0,
    conn: sqlite3.Connection | None = None,
) -> bool:
    """Fold one resolved strategy claim into the key's (projection, gross) moments.

    ``raw`` is the decision-time structural projection (>= 0, 0 included);
    ``gross`` is the realized gross move, net markout plus the decision-time cost;
    ``weight`` is the claim's label uniqueness (``claim_uniqueness``).
    """
    b = float(raw)
    g = float(gross)
    wrote = False
    for metric, value in zip(CLAIM_MOMENT_METRICS, (b, b * b, g, b * g), strict=True):
        wrote = (
            observe(
                db_path,
                engine=SCALP_ENGINE,
                symbol=symbol,
                setup=setup,
                regime=regime,
                metric=metric,
                value=value,
                strategy_version=strategy_version,
                now=now,
                weight=weight,
                conn=conn,
            )
            or wrote
        )
    return wrote


def claim_uniqueness(conn: sqlite3.Connection, row: sqlite3.Row, horizon_sec: float) -> float:
    """Share of a SCALP claim's label window not covered by the previous claim on
    the same symbol, min(1, gap / horizon). Claims whose windows overlap share one
    forward price path, so a burst of claims counts about once per horizon."""
    if horizon_sec <= 0:
        return 1.0
    prev = conn.execute(
        "SELECT MAX(evaluated_at) FROM adaptive_candidate_markouts WHERE engine_id=? AND symbol=? AND raw_move_source=? AND economic_version=? AND (evaluated_at<? OR (evaluated_at=? AND id<?))",
        (SCALP_ENGINE, row["symbol"], STRATEGY_CLAIM, row["economic_version"], row["evaluated_at"], row["evaluated_at"], row["id"]),
    ).fetchone()
    if prev is None or prev[0] is None:
        return 1.0
    return _clamp((float(row["evaluated_at"]) - float(prev[0])) / float(horizon_sec), 0.0, 1.0)


def scalp_claim_calibration(db_path: str, symbol: str, setup: str, regime: str, *, now: float | None = None) -> dict[str, Any]:
    """Expected gross directional move of a strategy claim, learned from realized moves.

    E[gross | projection] = gross mean + capture x (projection - projection mean).
    The gross mean is the usual hierarchical posterior of ``claim_gross``
    (setup -> related -> key) from prior 0. ``claim_capture`` is the within-key
    slope of gross on the projection, a ridge estimate at each level toward its
    parent with ``PRIOR_STRENGTH`` claims of variance ``CLAIM_SLOPE_PRIOR_VAR``
    as the parent's weight, from slope 0 at the top, kept in [0, 1]. Cold, the
    expected move is 0 whatever the projection: target geometry, ATR or a floor
    is never a move by itself. ``claim_raw_center`` is the hierarchical mean
    projection, the slope's pivot. Claim labels arrive weighted by their
    uniqueness, so ``n`` counts independent windows rather than overlapping ones.
    """
    sym, stp, reg = _norm_symbol(symbol), str(setup or "").upper(), str(regime or "").lower()
    claim_rows = _state_rows(db_path, SCALP_ENGINE, CLAIM_MOMENT_METRICS)
    moment = float(now) if now is not None else _data_clock(claim_rows)
    gross = _lattice(claim_rows, engine_id=SCALP_ENGINE, symbol=symbol, setup=setup, regime=regime, weights={"claim_gross": 1.0}, prior=0.0, now=moment)
    pol_cal_rows = _state_rows(db_path, SCALP_ENGINE, ("policy_calibration",))
    pol_cal_lat = _lattice(
        [r for r in pol_cal_rows if str(r["metric"]) == "policy_calibration"],
        engine_id=SCALP_ENGINE,
        symbol=symbol,
        setup=setup,
        regime=regime,
        weights={"policy_calibration": 1.0},
        prior=_prior(SCALP_ENGINE, "policy_calibration"),
        now=moment,
        include_engine=False,
    )
    key_pol_cal = min(0.0, float(pol_cal_lat["mean"]))
    for prow in pol_cal_rows:
        if _norm_symbol(prow["symbol"]) == sym and str(prow["setup"] or "").upper() == stp and str(prow["regime"] or "").lower() == reg:
            pn = float(prow["n"] or 0.0) * _decay_factor(str(prow["updated_at"] or ""), moment, SCALP_ENGINE)
            pewma = float(prow["ewma"] or 0.0)
            if pn > 0.0 and pewma < 0.0:
                cell_cal = pewma if pn >= 1.8 else pewma * (pn / (1.0 + pn))
                key_pol_cal = min(key_pol_cal, cell_cal)
            break
    gross_mean = float(gross["mean"])
    setup_mean = float(gross["levels"]["setup"])
    n_reg_keys = len({_norm_symbol(r["symbol"]) for r in claim_rows if str(r["setup"] or "").upper() == stp and str(r["regime"] or "").lower() == reg and float(r["n"] or 0.0) > 0.0})
    if n_reg_keys > 1 and gross_mean > 0.0:
        ps_std = PRIOR_STRENGTH / float(len(LATTICE_LEVELS))
        mu_std = 0.0
        for lvl in ("setup", "related", "key"):
            w_l = float(gross["level_weights"][lvl])
            inner_lvls = LATTICE_LEVELS[LATTICE_LEVELS.index(lvl) :]
            s_l = sum(
                float(r["n"] or 0.0) * _decay_factor(str(r["updated_at"] or ""), moment, SCALP_ENGINE) * float(r["ewma"])
                for r in claim_rows
                if str(r["metric"]) == "claim_gross" and _level_of(r, sym, stp, reg) in inner_lvls
            )
            mu_std = (ps_std * mu_std + s_l) / (ps_std + w_l)
        gross_mean = mu_std
    keys: dict[tuple[str, str, str], dict[str, Any]] = {}
    for row in claim_rows:
        if _is_forensic_key(SCALP_ENGINE, row["symbol"], row["setup"], row["regime"]):
            continue
        rec = keys.setdefault((_norm_symbol(row["symbol"]), str(row["setup"] or "").upper(), str(row["regime"] or "").lower()), {"row": row})
        rec[str(row["metric"])] = float(row["ewma"])
        rec["n"] = min(rec.get("n", math.inf), float(row["n"] or 0.0) * _decay_factor(str(row["updated_at"] or ""), moment, SCALP_ENGINE))
    acc = {lvl: [0.0, 0.0, 0.0, 0.0] for lvl in LATTICE_LEVELS}
    acc_same_reg = {lvl: [0.0, 0.0, 0.0, 0.0] for lvl in LATTICE_LEVELS}
    for (_r_sym, r_stp, r_reg), rec in keys.items():
        if any(m not in rec for m in CLAIM_MOMENT_METRICS) or rec["n"] <= 0:
            continue
        n = rec["n"]
        b = rec["claim_raw"]
        b_center = (rec["claim_raw_sq"] / b) if (b > 1e-9 and rec["claim_raw_sq"] > 4.0 * b * b) else b
        lvl = _level_of(rec["row"], sym, stp, reg)
        targets = [acc, acc_same_reg] if (r_stp == stp and bool(reg) and r_reg == reg) else [acc]
        for target_acc in targets:
            bucket = target_acc[lvl]
            bucket[0] += n
            bucket[1] += n * b_center
            bucket[2] += n * (rec["claim_raw_x_gross"] - b * rec["claim_gross"])
            bucket[3] += n * max(0.0, rec["claim_raw_sq"] - b * b)
    w_same_reg = acc_same_reg["related"][0] + acc_same_reg["key"][0]
    w_other = sum(acc[lvl][0] for lvl in LATTICE_LEVELS) - w_same_reg
    isolate_regime = w_same_reg > 0.0 and w_other > 0.0
    ps_reg = PRIOR_STRENGTH / float(len(LATTICE_LEVELS))
    slope_info = (ps_reg if isolate_regime else PRIOR_STRENGTH) * CLAIM_SLOPE_PRIOR_VAR
    slope = 0.0
    center: float | None = None
    nested_w: dict[str, float] = {}
    for i, level in enumerate(LATTICE_LEVELS):
        w, sb, cov, var = (sum(acc[lvl][j] for lvl in LATTICE_LEVELS[i:]) for j in range(4))
        nested_w[level] = w
        if level == "engine":
            continue
        if isolate_regime:
            if level == "setup":
                slope = (slope_info * slope + cov) / (slope_info + var)
                if w > 0:
                    center = sb / w if center is None else (ps_reg * center + sb) / (ps_reg + w)
                continue
            w_r, sb_r, cov_r, var_r = (sum(acc_same_reg[lvl][j] for lvl in LATTICE_LEVELS[i:]) for j in range(4))
            slope = (slope_info * slope + cov_r) / (slope_info + var_r)
            if w_r > 0:
                center = sb_r / w_r if center is None else (ps_reg * center + sb_r) / (ps_reg + w_r)
            continue
        slope = (slope_info * slope + cov) / (slope_info + var)
        if w > 0:
            center = sb / w if center is None else (PRIOR_STRENGTH * center + sb) / (PRIOR_STRENGTH + w)
    return {
        "claim_gross_mean": gross_mean + key_pol_cal,
        "claim_gross_uncalibrated": float(gross["mean"]),
        "claim_gross_setup": setup_mean,
        "claim_gross_levels": gross["levels"],
        "claim_capture": _clamp(slope, 0.0, 1.0),
        "claim_slope": slope,
        "claim_raw_center": center if center is not None else 0.0,
        "claim_key_n": acc["key"][0],
        "n_claim": nested_w["setup"],
        "claim_level_weights": nested_w,
        "claim_confidence": gross["confidence"],
        "claim_uncertainty": gross["sd"],
        "key_policy_calibration": key_pol_cal,
    }


def scalp_expected_gross(view: dict[str, Any], raw: float) -> dict[str, float]:
    """Calibrated expected gross move of a claim with projection ``raw`` under ``view``.

    ``calibrated``: the setup-level gross mean plus the learned capture of the
    projection's deviation from its mean. ``adaptive``: the key's gross mean
    against its setup's, bounded by ``SCALP_RESIDUAL_MAX`` on both sides. A key
    that has earned more than its setup raises the move; one that has earned
    less lowers it. Their sum is the one expected directional move.
    """
    capture = _clamp(float(view.get("claim_capture") or 0.0), 0.0, 1.0)
    setup_mean = float(view.get("claim_gross_setup") or 0.0)
    raw_v = max(0.0, float(raw or 0.0))
    center_v = float(view.get("claim_raw_center") or 0.0)
    slope_mult = 0.12 if ("key_policy_calibration" in view and center_v > 0.0) else 1.0
    if slope_mult < 1.0 and raw_v > 0.0060:
        capped_raw = min(raw_v, max(center_v, 0.0060))
        breakout_excess = max(0.0, raw_v - max(center_v, 0.0060))
        calibrated = setup_mean + slope_mult * capture * (capped_raw - center_v) + capture * breakout_excess
    else:
        calibrated = setup_mean + slope_mult * capture * (raw_v - center_v)
    adaptive = _clamp(float(view.get("claim_gross_mean") or 0.0) - setup_mean, -SCALP_RESIDUAL_MAX, SCALP_RESIDUAL_MAX)
    return {
        "capture": capture,
        "calibrated": calibrated,
        "adaptive": adaptive,
        "expected": calibrated + adaptive,
        "key_policy_calibration": float(view.get("key_policy_calibration") or 0.0),
        "uncalibrated_gross": float(view.get("claim_gross_uncalibrated") or view.get("claim_gross_mean") or 0.0),
        "uncalibrated_slope_term": capture * (raw_v - center_v),
        "setup_gross": setup_mean,
    }


def _blend(parts: list[tuple[float, float]], prior: float) -> tuple[float, float]:
    weighted = [(mean, weight) for mean, weight in parts if weight > 0]
    if not weighted:
        return prior, 0.0
    weight = sum(item[1] for item in weighted)
    mean = (PRIOR_STRENGTH * prior + sum(m * w for m, w in weighted)) / (PRIOR_STRENGTH + weight)
    return mean, weight


def scalp_decision(db_path: str, symbol: str, setup: str, regime: str, features: dict | None = None, *, now: float | None = None) -> dict[str, Any]:
    """Learned inputs for the next SCALP candidate. Never an edge by itself.

    scalp_v2.executable_edge prices the candidate: calibrated expected move
    (``scalp_claim_calibration`` via ``scalp_expected_gross``) - live cost +
    bounded micro residual. This view supplies the calibration, the weighted
    microstructure residual, confidence, risk, target and hold. Cold, the
    expected move is 0 and the micro residual is 0.
    """
    from backend.services.scalp_v2.exit_evaluator import SCALP_V2_TIME_STOP_MIN

    residual = estimate(db_path, SCALP_ENGINE, symbol, setup, regime, "edge_residual", now=now)
    residual_strategy = estimate(db_path, SCALP_ENGINE, symbol, setup, regime, "edge_residual_strategy", now=now)
    net = estimate(db_path, SCALP_ENGINE, symbol, setup, regime, "trade_net", now=now)
    mfe = estimate(db_path, SCALP_ENGINE, symbol, setup, regime, "trade_mfe", now=now)
    path_mae = estimate(db_path, SCALP_ENGINE, symbol, setup, regime, "markout_mae", now=now)
    timing = estimate(db_path, SCALP_ENGINE, symbol, setup, regime, "trade_time_to_mfe_min", now=now)
    peak_timing = estimate(db_path, SCALP_ENGINE, symbol, setup, regime, "trade_mfe_peak_min", now=now)
    hold_est = estimate(db_path, SCALP_ENGINE, symbol, setup, regime, "trade_hold_min", now=now)
    forward = estimate(db_path, SCALP_ENGINE, symbol, setup, regime, "markout_forward", now=now)
    learned_mfe, _ = _blend([(mfe["mean"], mfe["n"]), (max(0.0, forward["mean"]), forward["n"] * MARKOUT_WEIGHT)], mfe["prior"])
    hard_hold = float(SCALP_V2_TIME_STOP_MIN)
    # Bounded microstructure residual: shrunk by the model's own sample count so
    # a cold model barely moves the edge, then by the learned micro weight.
    # Zero-centred (excludes the model bias).
    micro_tilt, micro_n = micro_edge_tilt(db_path, SCALP_ENGINE, features)
    micro_conf = micro_n / (micro_n + MICRO_MODEL_CONF_K) if micro_n > 0 else 0.0
    micro_unweighted = micro_conf * micro_tilt
    weight = micro_weight(db_path, now=now)
    micro_residual = micro_unweighted * weight["weight"]
    claim = scalp_claim_calibration(db_path, symbol, setup, regime, now=now)
    gap = policy_gap(db_path, SCALP_ENGINE, symbol, setup, regime, now=now)
    calibration = policy_calibration(db_path, SCALP_ENGINE, symbol, setup, regime, now=now)
    # Telemetry only: the canonical executable edge is the single live negative-edge gate.
    learned = forward if forward["n"] > 0 else net
    learned_net = learned["mean"]
    abstain, abstain_reason = _abstain(learned_net)
    return {
        "adaptive_state_version": adaptive_format(SCALP_ENGINE),
        "engine_id": SCALP_ENGINE,
        "symbol": str(symbol or "").upper(),
        "setup": str(setup or "").upper(),
        "regime": str(regime or "").lower(),
        "adaptive_residual": _clamp(residual["mean"], -SCALP_RESIDUAL_MAX, SCALP_RESIDUAL_MAX),
        "adaptive_residual_raw": residual["mean"],
        "n_residual": residual["n"],
        "raw_claim_bias": residual_strategy["mean"],
        "n_raw_claim_bias": residual_strategy["n"],
        "economic_version": current_economic_version(SCALP_ENGINE),
        "micro_residual": micro_residual,
        "micro_residual_unweighted": micro_unweighted,
        "micro_weight": weight["weight"],
        "micro_weight_n": weight["n"],
        "micro_tilt": round(micro_residual, 6),
        "micro_tilt_raw": round(micro_tilt, 6),
        "micro_model_n": micro_n,
        "state_tilt": 0.0,
        "state_model_n": 0.0,
        "claim_gross_mean": claim["claim_gross_mean"],
        "claim_gross_setup": claim["claim_gross_setup"],
        "claim_gross_levels": {lvl: round(v, 6) for lvl, v in claim["claim_gross_levels"].items()},
        "claim_capture": claim["claim_capture"],
        "claim_slope": claim["claim_slope"],
        "claim_raw_center": claim["claim_raw_center"],
        "claim_key_n": claim["claim_key_n"],
        "n_claim": claim["n_claim"],
        "claim_uncertainty": claim["claim_uncertainty"],
        "key_policy_calibration": claim.get("key_policy_calibration", 0.0),
        "confidence": claim["claim_confidence"],
        "policy_gap": gap["mean"],
        "n_policy_gap": gap["level_weights"]["engine"],
        "policy_calibration": calibration["mean"],
        "n_policy_calibration": calibration["level_weights"]["engine"],
        "mfe": learned_mfe,
        "mae": path_mae["mean"],
        "target_pct": _clamp(learned_mfe, *SCALP_TARGET_BOUNDS),
        "hold_min": _clamp(timing["mean"], SCALP_HOLD_FLOOR_MIN, hard_hold),
        "hold_hard_max_min": hard_hold,
        "size_mult": 1.0,
        "risk_estimate": path_mae["mean"],
        "risk_source": "markout_mae_gross_path",
        "n_risk": path_mae["n"],
        "time_to_mfe_min": timing["mean"],
        "mfe_peak_min": peak_timing["mean"],
        "expected_hold_min": hold_est["mean"],
        "n_net": net["n"],
        "n_forward": forward["n"],
        "abstain": abstain,
        "abstain_reason": abstain_reason,
        "abstain_net_edge": learned_net,
        "abstain_confidence": learned["confidence"],
        "abstain_live_veto": False,
    }


def close_learning_net_pct(
    *,
    fill_net_pct: float | None = None,
    exit_price: float | None = None,
    entry_price: float = 0.0,
    flat_cost: float = 0.0,
) -> float | None:
    """Net a close teaches the entry learner.

    A venue fill net is the actual executable result after the fill price and
    the fees that fill paid. It is used as-is. The mark-minus-flat-cost figure
    is only the fallback when no fill net was recorded, so a ticker that equals
    the entry cannot replace the fill with the model round-trip.
    """
    if fill_net_pct is not None:
        try:
            filled = float(fill_net_pct)
        except (TypeError, ValueError):
            filled = float("nan")
        if math.isfinite(filled):
            return filled
    try:
        exit_px = float(exit_price) if exit_price is not None else float("nan")
        entry = float(entry_price)
        cost = float(flat_cost)
    except (TypeError, ValueError):
        return None
    if not (math.isfinite(exit_px) and math.isfinite(entry) and entry > 0.0 and math.isfinite(cost)):
        return None
    return (exit_px - entry) / entry - cost


_CLOSE_LEDGER_DDL = """
CREATE TABLE IF NOT EXISTS adaptive_close_learned (
    engine_id TEXT NOT NULL,
    close_key TEXT NOT NULL,
    learned_at REAL NOT NULL,
    PRIMARY KEY (engine_id, close_key)
)
"""


def _close_already_learned(db_path: str, engine_id: str, close_key: str) -> bool:
    with _connect(db_path) as conn:
        conn.execute(_CLOSE_LEDGER_DDL)
        row = conn.execute("SELECT 1 FROM adaptive_close_learned WHERE engine_id=? AND close_key=?", (engine_id, str(close_key))).fetchone()
    return row is not None


def learn_from_close(
    db_path: str,
    *,
    engine: str,
    symbol: str,
    setup: str,
    regime: str,
    strategy_version: str,
    net_pct: float | None,
    mfe_pct: float | None,
    mae_pct: float | None,
    hold_min: float | None,
    continuation: float | None,
    version_current: bool,
    is_dust: bool,
    entered_at: float | None = None,
    now: float | None = None,
    unrealized_marks: Sequence[float] | None = None,
    opportunity_id: str = "",
    exit_reason: str | None = None,
    candidate_id: int | None = None,
    close_key: str = "",
    time_to_mfe_min: float | None = None,
) -> bool:
    """Realized-trade update. Dust, non-current versions, positions entered
    before the engine's economic anchor and closes of a retired exit policy
    (``exit_contract_of`` not CURRENT) do not move state. ``candidate_id`` (the
    entry's own row) or ``opportunity_id`` links the close to its filled
    candidate so calibration learns at the close and the policy gap learns when
    its market label is final. A ``close_key`` (the lot's trade id) is learned
    once: its ledger row and every metric fold commit together."""
    if is_dust or not version_current:
        return False
    engine_id = str(engine or "").upper()
    if entered_at is not None and float(entered_at) < anchor_epoch(engine_id):
        return False
    if exit_contract_of(engine_id, entered_at=entered_at, exit_reason=exit_reason) != "CURRENT":
        return False
    wrote = False
    if close_key and _close_already_learned(db_path, engine_id, close_key):
        return False
    if net_pct is not None and (opportunity_id or candidate_id):
        wrote = record_policy_outcome(db_path, engine=engine_id, opportunity_id=opportunity_id, net_pct=float(net_pct), now=now, candidate_id=candidate_id) or wrote
    # Preserve legacy holding-duration semantics on ``trade_time_to_mfe_min`` so
    # ``_label_horizon_for``, ``runner_activation_mult``, and SCALP ``hold_min``
    # remain bit-for-bit identical and never mix historical hold-duration rows
    # with genuine elapsed-time-to-MFE observations (stored in ``trade_mfe_peak_min``).
    if engine_id == DAY_ENGINE:
        pairs = (
            ("trade_net", net_pct),
            ("trade_mfe", mfe_pct),
            ("trade_mae", abs(mae_pct) if mae_pct is not None else None),
            ("trade_time_to_mfe_min", hold_min),
            ("trade_mfe_peak_min", time_to_mfe_min),
            ("trade_hold_min", hold_min),
            ("trade_continuation", continuation),
        )
    elif engine_id == SCALP_ENGINE:
        pairs = (
            ("trade_net", net_pct),
            ("trade_mfe", mfe_pct),
            ("trade_mae", abs(mae_pct) if mae_pct is not None else None),
            ("trade_time_to_mfe_min", hold_min),
            ("trade_mfe_peak_min", time_to_mfe_min),
            ("trade_hold_min", hold_min),
        )
    else:
        return False
    folds: list[dict[str, Any]] = [{"metric": metric, "value": float(value)} for metric, value in pairs if value is not None]
    if net_pct is not None and unrealized_marks:
        clean: list[float] = []
        for raw in unrealized_marks:
            try:
                mark = float(raw)
            except (TypeError, ValueError):
                continue
            if math.isfinite(mark):
                clean.append(mark)
        step = max(1, len(clean) // 8)
        sampled = clean[::step][:8]
        if sampled:
            share = 1.0 / len(sampled)
            folds.extend({"metric": hold_remaining_metric(mark), "value": float(net_pct) - mark, "weight": share} for mark in sampled)
    key = {"engine": engine_id, "symbol": symbol, "setup": setup, "regime": regime, "strategy_version": strategy_version, "now": now}
    if not close_key:
        for fold in folds:
            wrote = observe(db_path, **key, **fold) or wrote
        return wrote
    with _connect(db_path) as conn:
        conn.execute(_CLOSE_LEDGER_DDL)
        conn.execute("SAVEPOINT close_learn")
        try:
            cur = conn.execute(
                "INSERT OR IGNORE INTO adaptive_close_learned (engine_id, close_key, learned_at) VALUES (?,?,?)",
                (engine_id, str(close_key), float(now if now is not None else time.time())),
            )
            if cur.rowcount != 1:
                conn.execute("ROLLBACK TO close_learn")
                conn.execute("RELEASE close_learn")
                return wrote
            for fold in folds:
                wrote = observe(db_path, **key, **fold, conn=conn) or wrote
            conn.execute("RELEASE close_learn")
        except Exception:
            conn.execute("ROLLBACK TO close_learn")
            conn.execute("RELEASE close_learn")
            raise
        conn.commit()
    return wrote


def seed_day_trade_net(db_path: str, entered_since: str, *, apply: bool = False) -> dict[str, Any]:
    """Replay current-version DAY closes entered at or after ``entered_since`` into ``trade_net``.

    ``trade_net`` is the realized-net channel; closes before it existed moved
    every other trade metric but not this one. Same value and keys as
    ``learn_from_close``: (exit - entry) / entry minus the estimated round-trip
    cost, under the setup/regime stamped on the entry decision, at close time.
    Refuses once any DAY ``trade_net`` state exists, so a close already learned
    live is never counted twice. Dry run unless ``apply``.
    """
    from backend.config.trading_economics import ESTIMATED_ROUNDTRIP_COST
    from backend.services.strategy_version import is_current_version

    out: dict[str, Any] = {"entered_since": entered_since, "applied": False, "refused": "", "trades": []}
    plan: list[dict[str, Any]] = []
    try:
        conn = sqlite3.connect(db_path, timeout=15)
        conn.row_factory = sqlite3.Row
        try:
            state_cols = {str(r[1]) for r in conn.execute("PRAGMA table_info(adaptive_metric_state)")}
            if (
                "economic_version" in state_cols
                and conn.execute(
                    "SELECT 1 FROM adaptive_metric_state WHERE engine_id=? AND economic_version=? AND metric='trade_net' LIMIT 1",
                    (DAY_ENGINE, current_economic_version(DAY_ENGINE)),
                ).fetchone()
            ):
                out["refused"] = "DAY_TRADE_NET_STATE_EXISTS"
                return out
            sells = conn.execute(
                "SELECT * FROM paper_trades WHERE UPPER(side)='SELL' AND UPPER(COALESCE(engine_id,''))=? AND COALESCE(entry_timestamp,'')>=? ORDER BY timestamp",
                (DAY_ENGINE, str(entered_since)),
            ).fetchall()
            for sell in sells:
                if not is_current_version(DAY_ENGINE, sell) or "DUST" in str(sell["exit_reason"] or "").upper():
                    continue
                if exit_contract_of(DAY_ENGINE, entered_at=_epoch_any(sell["entry_timestamp"]), exit_reason=sell["exit_reason"]) != "CURRENT":
                    continue
                entry, exit_px = float(sell["entry_price"] or 0.0), float(sell["price"] or 0.0)
                buy = conn.execute(
                    "SELECT adaptive_decision_json FROM paper_trades WHERE UPPER(side)='BUY' AND UPPER(COALESCE(engine_id,''))=? "
                    "AND ((COALESCE(decision_id,'')!='' AND decision_id=?) OR trade_id=?) ORDER BY rowid DESC LIMIT 1",
                    (DAY_ENGINE, sell["decision_id"], sell["trade_id"]),
                ).fetchone()
                try:
                    decision = json.loads((buy["adaptive_decision_json"] if buy else "") or "{}")
                except (TypeError, ValueError):
                    decision = {}
                closed = datetime.fromisoformat(str(sell["timestamp"]).replace("Z", "+00:00"))
                if closed.tzinfo is None:
                    closed = closed.replace(tzinfo=timezone.utc)
                if entry <= 0 or exit_px <= 0 or not isinstance(decision, dict) or not decision.get("setup"):
                    continue
                plan.append(
                    {
                        "trade_id": str(sell["trade_id"]),
                        "symbol": _norm_symbol(sell["symbol"]),
                        "setup": str(decision["setup"]),
                        "regime": str(decision.get("regime") or ""),
                        "strategy_version": str(sell["strategy_version"]),
                        "net_pct": (exit_px - entry) / entry - ESTIMATED_ROUNDTRIP_COST,
                        "closed_at": closed.timestamp(),
                    }
                )
        finally:
            conn.close()
    except (sqlite3.Error, ValueError) as exc:
        out["refused"] = f"READ_FAILED {type(exc).__name__}"
        return out
    out["trades"] = plan
    if apply:
        for trade in plan:
            observe(
                db_path,
                engine=DAY_ENGINE,
                symbol=trade["symbol"],
                setup=trade["setup"],
                regime=trade["regime"],
                metric="trade_net",
                value=trade["net_pct"],
                strategy_version=trade["strategy_version"],
                now=trade["closed_at"],
            )
        out["applied"] = True
    return out


POLICY_SEED_EXCLUDED_EXITS = ("DUST_WRITEOFF", "HUMAN_MANUAL_SELL", "MANUAL_UNMATCHED")


def seed_policy_gap(db_path: str, engine: str, *, apply: bool = False) -> dict[str, Any]:
    """Replay current-version closes of ``engine`` into ``policy_gap``, in time order.

    Each close entered at or after the economic anchor is linked to its own
    candidate row: DAY by the filled row of its opportunity (the SELL written
    within 30 s of the learned close), SCALP by the admitted claim on the same
    symbol recorded in the 30 s before its entry. The
    realized net is the one ``learn_from_close`` learned. Each gap is folded at
    the later of the close and the market label's resolution. Refuses once any
    ``policy_gap`` state exists for the engine; a row already learned is never
    learned twice. Dry run unless ``apply``.
    """
    engine_id = str(engine or "").upper()
    out: dict[str, Any] = {"engine": engine_id, "applied": False, "refused": "", "pairs": []}
    if engine_id not in _PRIORS:
        out["refused"] = "UNKNOWN_ENGINE"
        return out
    version = current_economic_version(engine_id)
    anchor = anchor_epoch(engine_id)
    plan: list[dict[str, Any]] = []
    try:
        conn = _connect(db_path)
        try:
            if conn.execute(
                "SELECT 1 FROM adaptive_metric_state WHERE engine_id=? AND economic_version=? AND metric='policy_gap' LIMIT 1",
                (engine_id, version),
            ).fetchone():
                out["refused"] = "POLICY_GAP_STATE_EXISTS"
                return out
            excluded = ",".join("?" * len(POLICY_SEED_EXCLUDED_EXITS))
            from backend.services.buy_entry_settlement import completed_trade_predicate

            columns = {str(item[1]) for item in conn.execute("PRAGMA table_info(trade_learning_outcomes)")}
            terminal_sql = f" AND {completed_trade_predicate('extra_json')}" if "extra_json" in columns else ""
            outcomes = conn.execute(
                f"SELECT symbol, entry_timestamp, exit_timestamp, net_profit_pct, close_reason FROM trade_learning_outcomes "
                f"WHERE UPPER(COALESCE(engine_id,''))=? AND entry_timestamp>=? AND net_profit_pct IS NOT NULL AND COALESCE(close_reason,'') NOT IN ({excluded}) "
                f"{terminal_sql} ORDER BY exit_timestamp",
                (engine_id, anchor, *POLICY_SEED_EXCLUDED_EXITS),
            ).fetchall()
            for outcome in outcomes:
                entered, closed = float(outcome["entry_timestamp"]), float(outcome["exit_timestamp"])
                if exit_contract_of(engine_id, entered_at=entered, exit_reason=outcome["close_reason"]) != "CURRENT":
                    continue
                symbol = str(outcome["symbol"] or "")
                sell = conn.execute(
                    "SELECT scalp_opportunity_id FROM paper_trades WHERE UPPER(side)='SELL' AND UPPER(COALESCE(engine_id,''))=? AND symbol=? "
                    "AND ABS(strftime('%s', substr(timestamp, 1, 19)) - ?) <= 30 ORDER BY ABS(strftime('%s', substr(timestamp, 1, 19)) - ?) LIMIT 1",
                    (engine_id, symbol, closed, closed),
                ).fetchone()
                opp = str(sell["scalp_opportunity_id"] or "") if sell is not None else ""
                if engine_id == DAY_ENGINE:
                    row = (
                        conn.execute(
                            "SELECT * FROM adaptive_candidate_markouts WHERE engine_id=? AND opportunity_id=? AND filled=1 AND economic_version=? ORDER BY id ASC LIMIT 1",
                            (engine_id, opp, version),
                        ).fetchone()
                        if opp
                        else None
                    )
                else:
                    row = conn.execute(
                        "SELECT * FROM adaptive_candidate_markouts WHERE engine_id=? AND symbol=? AND signaled=1 AND economic_version=? AND evaluated_at BETWEEN ? AND ? "
                        "ORDER BY evaluated_at DESC LIMIT 1",
                        (engine_id, _norm_symbol(symbol), version, entered - 30.0, entered + 1.0),
                    ).fetchone()
                if row is None or int(row["policy_learned"] or 0):
                    continue
                marks = json.loads(row["markouts_json"] or "{}")
                market = _market_label(engine_id, row, marks)
                if market is None:
                    # Stored now; resolve_markouts learns it once the label is final.
                    out.setdefault("pending", []).append({"row_id": int(row["id"]), "opportunity_id": opp, "realized_net": float(outcome["net_profit_pct"])})
                    continue
                if engine_id == DAY_ENGINE:
                    life = marks.get("lifecycle") if isinstance(marks.get("lifecycle"), dict) else {}
                    resolved_at = float(row["evaluated_at"]) + float(life.get("minutes") or 0.0) * 60.0
                else:
                    resolved_at = float(row["evaluated_at"]) + (float(row["label_horizon"] or 0) or 600.0)
                plan.append(
                    {
                        "row_id": int(row["id"]),
                        "opportunity_id": opp,
                        "symbol": _norm_symbol(symbol),
                        "setup": str(row["setup"]),
                        "regime": str(row["regime"]),
                        "close_reason": str(outcome["close_reason"] or ""),
                        "realized_net": float(outcome["net_profit_pct"]),
                        "market_label": market,
                        "gap": float(outcome["net_profit_pct"]) - market,
                        "at": max(closed, resolved_at),
                    }
                )
            plan.sort(key=lambda p: p["at"])
            out["pairs"] = plan
            if apply:
                for pair in [*plan, *out.get("pending", [])]:
                    conn.execute(
                        "UPDATE adaptive_candidate_markouts SET filled=1, realized_net=?, opportunity_id=CASE WHEN ?<>'' THEN ? ELSE opportunity_id END WHERE id=?",
                        (pair["realized_net"], pair["opportunity_id"], pair["opportunity_id"], pair["row_id"]),
                    )
                    conn.commit()
                    if "at" in pair:
                        row = conn.execute("SELECT * FROM adaptive_candidate_markouts WHERE id=?", (pair["row_id"],)).fetchone()
                        _learn_policy_gap(conn, db_path, row, json.loads(row["markouts_json"] or "{}"), pair["realized_net"], pair["at"])
                out["applied"] = True
        finally:
            conn.close()
    except (sqlite3.Error, ValueError) as exc:
        out["refused"] = f"READ_FAILED {type(exc).__name__}"
    return out


def continuation_ratio(*, entry_price: float, highest_price: float, objective: float) -> float:
    """How far the trade traveled toward the entry-stamped objective.

    0 = no favorable expansion. 1 = reached the objective. Above 1 = continued
    past it. A small net-profitable exit that never approached the objective
    stays near 0. Not a function of whether the close was green.
    """
    entry = float(entry_price or 0.0)
    high = float(highest_price or 0.0)
    goal = float(objective or 0.0)
    if entry <= 0 or high <= 0 or goal <= entry:
        return 0.0
    return max(0.0, (high - entry) / (goal - entry))


def _snap_horizon(target: float, grid: tuple[float, ...]) -> float:
    """Closest grid horizon. Ties take the shorter one. Fixed before any future price."""
    return float(min(grid, key=lambda h: (abs(float(h) - float(target)), float(h))))


def _label_horizon_for(db_path: str, engine_id: str, symbol: str, setup: str, regime: str) -> float:
    """Decision-time horizon. DAY uses the learned time-to-objective; SCALP uses the hold."""
    if engine_id == SCALP_ENGINE:
        view = scalp_decision(db_path, symbol, setup, regime)
        return _snap_horizon(float(view["hold_min"]) * 60.0, SCALP_HORIZONS_SEC)
    view = day_decision(db_path, symbol, setup, regime)
    return _snap_horizon(float(view["time_to_mfe_min"]), DAY_HORIZONS_MIN)


def _horizon_key(horizon: float) -> str:
    h = float(horizon)
    return str(int(h)) if abs(h - int(h)) < 1e-9 else str(h)


def _forward_from_stored(row: sqlite3.Row) -> float | None:
    """Causal forward return already stored on a markout row. Not a P&L."""
    try:
        marks = json.loads(row["markouts_json"] or "{}")
    except (TypeError, ValueError):
        return None
    horizon = float(row["label_horizon"] or 0)
    if horizon <= 0:
        horizon = 60.0 if str(row["engine_id"]) == DAY_ENGINE else 600.0
    return _mark_at(marks if isinstance(marks, dict) else {}, horizon)


def _mark_at(marks: dict, horizon: float) -> float | None:
    raw = marks.get(_horizon_key(horizon))
    if raw is None:
        return None
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def _economic_of(row: sqlite3.Row) -> dict[str, Any]:
    try:
        econ = json.loads(row["economic_json"] or "{}")
    except (TypeError, ValueError, IndexError):
        return {}
    return econ if isinstance(econ, dict) else {}


def _stored_features(features: dict | None, engine_id: str = SCALP_ENGINE) -> str:
    if not isinstance(features, dict) or not features:
        return "{}"
    if engine_id == DAY_ENGINE:
        # Decision-time DAY state, kept for research. No DAY learner reads it.
        day: dict[str, float] = {}
        for k, v in features.items():
            with contextlib.suppress(TypeError, ValueError):
                if math.isfinite(float(v)):
                    day[str(k)] = float(v)
        return json.dumps(day, separators=(",", ":"), sort_keys=True) if day else "{}"
    feats = _micro_features(features)
    if not any(v != 0.0 for v in feats.values()):
        return "{}"
    try:
        age = float(features.get("data_age_sec") or 0.0)
    except (TypeError, ValueError):
        age = 0.0
    if age > 0:
        feats["data_age_sec"] = age
    return json.dumps(feats, separators=(",", ":"))


def _repair_adaptive_keys(conn: sqlite3.Connection) -> None:
    """Fold separator-symbol duplicates onto the normalized key."""
    rows = list(conn.execute("SELECT rowid, * FROM adaptive_metric_state WHERE symbol LIKE '%/%' OR symbol LIKE '%-%'"))
    for row in rows:
        norm = _norm_symbol(row["symbol"])
        clash = conn.execute(
            "SELECT rowid FROM adaptive_metric_state WHERE engine_id=? AND economic_version=? AND symbol=? AND setup=? AND regime=? AND metric=?",
            (row["engine_id"], row["economic_version"], norm, row["setup"], row["regime"], row["metric"]),
        ).fetchone()
        if clash is None:
            conn.execute("UPDATE adaptive_metric_state SET symbol=? WHERE rowid=?", (norm, row["rowid"]))
        else:
            conn.execute("DELETE FROM adaptive_metric_state WHERE rowid=?", (row["rowid"],))
    conn.commit()


def record_candidate(
    db_path: str,
    *,
    engine: str,
    symbol: str,
    setup: str,
    regime: str,
    ref_price: float,
    roundtrip_cost: float,
    signaled: bool,
    evaluated_at: float | None = None,
    features: dict | None = None,
    raw_expected_move: float | None = None,
    raw_move_source: str | None = None,
    candidate_state: str = "",
    lifecycle: Any = None,
    economic: dict | None = None,
    opportunity_id: str = "",
) -> int | None:
    """Store one decision-time candidate for causal forward markouts. Returns the row id.

    ``lifecycle`` (DAY ``LifecycleParams``) makes the row a lifecycle candidate:
    the live exit contract is replayed from its decision ask once bars exist.
    ``economic`` is the decision-time expected-net-edge breakdown, persisted for
    audit and, for SCALP, the micro-weight label. ``opportunity_id`` groups
    repeated signals of one DAY opportunity; only its first record is learnable.
    """
    engine_id = str(engine or "").upper()
    version = current_strategy_version(engine_id)
    if not version or float(ref_price or 0) <= 0 or not str(setup or "").strip():
        return None
    feats_json = _stored_features(features, engine_id)
    horizon = _label_horizon_for(db_path, engine_id, symbol, setup, regime)
    raw_move: float | None = None
    with contextlib.suppress(TypeError, ValueError):
        raw_move = max(0.0, float(raw_expected_move)) if raw_expected_move is not None and math.isfinite(float(raw_expected_move)) else None
    lifecycle_json = ""
    if lifecycle is not None:
        with contextlib.suppress(AttributeError, TypeError, ValueError):
            lifecycle_json = lifecycle.to_json() if hasattr(lifecycle, "to_json") else json.dumps(dict(lifecycle), separators=(",", ":"))
    economic_json = json.dumps(economic, separators=(",", ":"), default=str) if isinstance(economic, dict) else "{}"
    with _connect(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO adaptive_candidate_markouts (
                engine_id, symbol, setup, regime, strategy_version, signaled,
                ref_price, roundtrip_cost, evaluated_at, features_json, label_horizon,
                raw_expected_move, raw_move_source, candidate_state,
                economic_version, lifecycle_json, economic_json, opportunity_id
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                engine_id,
                _norm_symbol(symbol),
                str(setup or "").upper(),
                str(regime or "").lower(),
                version,
                1 if signaled else 0,
                float(ref_price),
                float(roundtrip_cost or 0),
                float(evaluated_at or time.time()),
                feats_json,
                float(horizon),
                raw_move,
                normalize_raw_move_source(raw_move_source) if raw_move_source else None,
                str(candidate_state or "").upper(),
                current_economic_version(engine_id),
                lifecycle_json,
                economic_json,
                str(opportunity_id or ""),
            ),
        )
        conn.commit()
        return int(cur.lastrowid) if cur.lastrowid is not None else None


def mark_candidate_filled(db_path: str, row_id: int | None) -> bool:
    """Flag a recorded candidate as filled: its realized close carries the
    opportunity, so the opportunity's lifecycle label is never also learned."""
    if not row_id:
        return False
    try:
        with _connect(db_path) as conn:
            cur = conn.execute("UPDATE adaptive_candidate_markouts SET filled=1 WHERE id=?", (int(row_id),))
            conn.commit()
            return cur.rowcount == 1
    except sqlite3.Error:
        return False


def link_candidate_fill(db_path: str, row_id: int | None, opportunity_id: str = "") -> bool:
    """Flag a recorded candidate as filled under the position's opportunity id,
    so the position's close finds the candidate's market label."""
    if not row_id:
        return False
    try:
        with _connect(db_path) as conn:
            cur = conn.execute(
                "UPDATE adaptive_candidate_markouts SET filled=1, opportunity_id=CASE WHEN ?<>'' THEN ? ELSE opportunity_id END WHERE id=?",
                (str(opportunity_id or ""), str(opportunity_id or ""), int(row_id)),
            )
            conn.commit()
            return cur.rowcount == 1
    except sqlite3.Error:
        return False


def _market_label(engine_id: str, row: Any, marks: dict) -> float | None:
    """The filled candidate's own market label: DAY lifecycle net, SCALP forward
    net at the claim's label horizon. None until it is final, and for a DAY
    label produced by a retired exit policy."""
    if engine_id == DAY_ENGINE:
        life = marks.get("lifecycle")
        value = life.get("net") if isinstance(life, dict) and current_lifecycle_label(life.get("reason")) else None
    else:
        label_h = float(row["label_horizon"] or 0) or 600.0
        value = _mark_at(marks, label_h)
    try:
        out = float(value) if value is not None else None
    except (TypeError, ValueError):
        return None
    return out if out is not None and math.isfinite(out) else None


def _finite_number(raw: Any) -> float | None:
    if isinstance(raw, bool) or not isinstance(raw, int | float):
        return None
    value = float(raw)
    return value if math.isfinite(value) else None


def entry_base_forecast_of(econ: Any) -> float | None:
    """Policy value the entry issued before calibration, from its own stored fields.

    The stored ``uncalibrated_policy_value`` when present. Otherwise the issued
    value less the calibration it applied. An entry with no
    ``policy_calibration`` field was issued before calibration existed, so the
    issued value is the base. None when the stored fields do not prove it.
    """
    if not isinstance(econ, dict):
        return None
    base = _finite_number(econ.get("uncalibrated_policy_value"))
    if base is not None:
        return base
    issued = _finite_number(econ.get("policy_value"))
    if issued is None:
        return None
    if "policy_calibration" not in econ:
        return issued
    applied = _finite_number(econ.get("policy_calibration"))
    return None if applied is None else issued - applied


def entry_base_forecast(decision: dict | None) -> float | None:
    """``entry_base_forecast_of`` for a stored decision (``{"economic": ...}``)."""
    return entry_base_forecast_of(decision.get("economic") if isinstance(decision, dict) else None)


def _entry_base_forecast(row: Any) -> float | None:
    return entry_base_forecast_of(_economic_of(row))


def observe_policy_calibration(
    db_path: str,
    *,
    engine: str,
    symbol: str,
    setup: str,
    regime: str,
    realized: float,
    base: float,
    now: float,
    policy_base: str = "",
) -> bool:
    """One running-mean observation of realized net minus the entry's base forecast.

    ``policy_base`` is the entry's stored base; a trade_net base trains the live
    ``trade_net_calibration``, as ``_calibration_metric`` does for live closes.

    ``base`` is the forecast before calibration. The calibration is added to that
    base, so it must learn the base's residual: measuring against the calibrated
    forecast would make it learn only what it has not yet corrected and settle at
    part of the error. Prior 0, both signs, no sample floor and no added penalty.
    The market lifecycle label is not an input."""
    if not math.isfinite(float(realized)) or not math.isfinite(float(base)):
        return False
    return observe(
        db_path,
        engine=str(engine or "").upper(),
        symbol=symbol,
        setup=setup,
        regime=regime,
        metric="trade_net_calibration" if str(engine or "").upper() == DAY_ENGINE and str(policy_base or "") == DAY_POLICY_BASE else "policy_calibration",
        value=float(realized) - float(base),
        strategy_version=current_strategy_version(str(engine or "").upper()),
        now=float(now),
    )


def _calibration_metric(row: Any) -> str:
    """Which calibration a close trains. Only a base that was itself the trade_net
    posterior trains the live residual; any other base stays on the forensic metric."""
    engine_id = str(row["engine_id"])
    econ = _economic_of(row)
    return "trade_net_calibration" if engine_id == DAY_ENGINE and str(econ.get("policy_base") or "") == DAY_POLICY_BASE else "policy_calibration"


def _learn_policy_calibration(conn: sqlite3.Connection, db_path: str, row: Any, realized: float, moment: float) -> bool:
    """Fold one close into ``policy_calibration`` at the close. Exactly once.

    The target is realized net minus the base forecast stored at entry. The
    learned flag, the stored target and the observation commit together. A crash
    leaves the close unlearned so the next pass can write all three."""
    del db_path
    engine_id = str(row["engine_id"])
    if not math.isfinite(float(realized)):
        return False
    if str(row["strategy_version"]) != current_strategy_version(engine_id) or str(row["economic_version"] or "") != current_economic_version(engine_id):
        return False
    base = _entry_base_forecast(row)
    if base is None:
        return False
    metric = _calibration_metric(row)
    return _claim_and_fold(
        conn,
        row_id=int(row["id"]),
        flag="calibration_learned",
        engine=engine_id,
        symbol=str(row["symbol"]),
        setup=str(row["setup"]),
        regime=str(row["regime"]),
        metric=metric,
        value=float(realized) - float(base),
        strategy_version=current_strategy_version(engine_id),
        moment=float(moment),
    )


def _learn_policy_gap(conn: sqlite3.Connection, db_path: str, row: Any, marks: dict, realized: float, moment: float) -> bool:
    """Fold realized minus the row's market label into ``policy_gap`` once.

    This waits until that label is final. It does not write ``policy_calibration``.
    The flag and the gap observation commit together."""
    del db_path
    engine_id = str(row["engine_id"])
    market = _market_label(engine_id, row, marks)
    if market is None or not math.isfinite(float(realized)):
        return False
    if str(row["strategy_version"]) != current_strategy_version(engine_id) or str(row["economic_version"] or "") != current_economic_version(engine_id):
        return False
    return _claim_and_fold(
        conn,
        row_id=int(row["id"]),
        flag="policy_learned",
        engine=engine_id,
        symbol=str(row["symbol"]),
        setup=str(row["setup"]),
        regime=str(row["regime"]),
        metric="policy_gap",
        value=float(realized) - float(market),
        strategy_version=str(row["strategy_version"]),
        moment=float(moment),
    )


def _utc_epoch(value: Any) -> float | None:
    text = str(value or "").strip()
    if not text:
        return None
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    elif "+" not in text[10:] and not text.endswith("Z"):
        text = text.replace(" ", "T", 1) + "+00:00"
    try:
        return datetime.fromisoformat(text).timestamp()
    except ValueError:
        return None


def _calibration_backfill_floor() -> float:
    parsed = _utc_epoch(CALIBRATION_BACKFILL_FROM)
    return float(parsed if parsed is not None else 0.0)


def _close_moment(conn: sqlite3.Connection, row: Any, *, apply_floor: bool = True) -> float | None:
    """Sell time of this filled candidate when the close is a current-policy exit.

    The close-time backfill also requires the sell to be at or after the
    calibration repair. ``apply_floor=False`` is the mismatch repair: a flagged
    current-policy close is eligible at its own sell time."""
    engine_id = str(row["engine_id"])
    symbol = _norm_symbol(row["symbol"])
    try:
        evaluated = float(row["evaluated_at"] or 0.0)
    except (TypeError, ValueError):
        return None
    try:
        sells = conn.execute(
            "SELECT exit_reason, timestamp AS closed_at, entry_timestamp AS entered_at FROM paper_trades "
            "WHERE UPPER(side)='SELL' AND UPPER(COALESCE(engine_id,''))=? AND REPLACE(REPLACE(UPPER(symbol),'/',''),'-','')=?",
            (engine_id, symbol),
        ).fetchall()
    except sqlite3.Error:
        return None
    best = None
    best_gap = None
    best_entered = None
    best_closed = None
    for sell in sells:
        entered = _utc_epoch(sell["entered_at"])
        closed = _utc_epoch(sell["closed_at"])
        if entered is None or closed is None:
            continue
        gap = abs(entered - evaluated)
        if gap > 1200.0:
            continue
        if best_gap is None or gap < best_gap:
            best = sell
            best_gap = gap
            best_entered = entered
            best_closed = closed
    if best is None or best_entered is None or best_closed is None:
        return None
    reason = str(best["exit_reason"] or "")
    if "DUST" in reason.upper():
        return None
    entered = best_entered
    closed = best_closed
    if apply_floor and closed < _calibration_backfill_floor():
        return None
    if exit_contract_of(engine_id, entered_at=entered, exit_reason=reason) != "CURRENT":
        return None
    return closed


_calibration_backfilled: set[str] = set()


def _calibration_identity(row: Any) -> tuple[str, str, str, str, str] | None:
    """Current-version key of one candidate, or None when the row is another contract."""
    engine_id = str(row["engine_id"])
    if str(row["strategy_version"]) != current_strategy_version(engine_id) or str(row["economic_version"] or "") != current_economic_version(engine_id):
        return None
    return (
        engine_id,
        current_economic_version(engine_id),
        _norm_symbol(row["symbol"]),
        str(row["setup"] or "").upper(),
        str(row["regime"] or "").lower(),
    )


def repair_marked_calibration_without_observation(conn: sqlite3.Connection) -> tuple[int, int]:
    """Restore the learned-or-not invariant for current-version closes.

    A key with no ``policy_calibration`` row is not observed. Every flagged
    close on that key that has a stored forecast and a current-policy sell is
    folded once, in one savepoint, at its sell time. A flagged close that
    cannot be an observation has the flag cleared. A key that already has an
    observation is left unchanged, so a second pass cannot duplicate it.
    Fills, accounting and lifecycle history are not written."""
    rows = conn.execute("SELECT * FROM adaptive_candidate_markouts WHERE filled=1 AND realized_net IS NOT NULL AND calibration_learned=1").fetchall()
    groups: dict[tuple[tuple[str, str, str, str, str], str], list[Any]] = {}
    for row in rows:
        identity = _calibration_identity(row)
        if identity is None:
            continue
        groups.setdefault((identity, _calibration_metric(row)), []).append(row)
    folded = 0
    cleared = 0
    for (identity, cal_metric), members in groups.items():
        # The presence check reads the metric this close trains, so a close already
        # learned into trade_net_calibration is never folded again elsewhere.
        present = conn.execute(
            "SELECT 1 FROM adaptive_metric_state WHERE engine_id=? AND economic_version=? AND symbol=? AND setup=? AND regime=? AND metric=?",
            (*identity, cal_metric),
        ).fetchone()
        if present is not None:
            continue
        ready: list[tuple[float, int, Any, float, float]] = []
        for row in members:
            base = _entry_base_forecast(row)
            moment = _close_moment(conn, row, apply_floor=False)
            try:
                realized = float(row["realized_net"])
            except (TypeError, ValueError):
                realized = float("nan")
            if base is None or moment is None or not math.isfinite(realized):
                cur = conn.execute("UPDATE adaptive_candidate_markouts SET calibration_learned=0 WHERE id=? AND calibration_learned=1", (row["id"],))
                conn.commit()
                cleared += int(cur.rowcount or 0)
                continue
            ready.append((float(moment), int(row["id"]), row, float(base), realized))
        if not ready:
            continue
        ready.sort()
        conn.execute("SAVEPOINT mystic_calibration_repair")
        try:
            wrote = 0
            for moment, row_id, row, base, realized in ready:
                ok = _fold_observation(
                    conn,
                    engine=str(row["engine_id"]),
                    symbol=str(row["symbol"]),
                    setup=str(row["setup"]),
                    regime=str(row["regime"]),
                    metric=cal_metric,
                    value=realized - base,
                    strategy_version=str(row["strategy_version"]),
                    now=moment,
                )
                if not ok:
                    raise RuntimeError("calibration observation rejected")
                conn.execute("UPDATE adaptive_candidate_markouts SET calibration_target=? WHERE id=?", (realized - base, row_id))
                wrote += 1
            conn.execute("RELEASE mystic_calibration_repair")
            folded += wrote
        except Exception:
            conn.execute("ROLLBACK TO mystic_calibration_repair")
            conn.execute("RELEASE mystic_calibration_repair")
            logger.warning("CALIBRATION_REPAIR_KEY_FAILED symbol=%s setup=%s regime=%s", identity[2], identity[3], identity[4])
    if folded or cleared:
        logger.info("CALIBRATION_REPAIR folded=%s cleared=%s", folded, cleared)
    return folded, cleared


def rebuild_policy_calibration(conn: sqlite3.Connection) -> tuple[int, int]:
    """Replace current-version calibration state with base-residual observations.

    Every current-version filled close with a current-policy sell and an entry
    base forecast its own stored fields prove is folded once, in sell-time
    order, as realized minus that base. Its flag is set and its target stored.
    A flagged close that cannot be proven is unflagged. State, flags, targets
    and the target marker commit in one transaction. Fills, accounting,
    lifecycle history and ``policy_gap`` are not written."""
    conn.execute(_CALIBRATION_META_DDL)
    rows = conn.execute("SELECT * FROM adaptive_candidate_markouts WHERE filled=1 AND realized_net IS NOT NULL").fetchall()
    ready: list[tuple[float, int, Any, float]] = []
    unproven: list[int] = []
    for row in rows:
        if _calibration_identity(row) is None:
            continue
        base = _entry_base_forecast(row)
        moment = _close_moment(conn, row, apply_floor=False)
        realized = _finite_number(row["realized_net"])
        if base is None or moment is None or realized is None:
            if int(row["calibration_learned"] or 0):
                unproven.append(int(row["id"]))
            continue
        ready.append((float(moment), int(row["id"]), row, realized - base))
    ready.sort(key=lambda item: (item[0], item[1]))
    conn.execute("SAVEPOINT mystic_calibration_rebuild")
    try:
        for engine_id in _PRIORS:
            conn.execute(
                "DELETE FROM adaptive_metric_state WHERE engine_id=? AND economic_version=? AND metric IN ('policy_calibration', 'trade_net_calibration')",
                (engine_id, current_economic_version(engine_id)),
            )
        for moment, row_id, row, target in ready:
            ok = _fold_observation(
                conn,
                engine=str(row["engine_id"]),
                symbol=str(row["symbol"]),
                setup=str(row["setup"]),
                regime=str(row["regime"]),
                metric=_calibration_metric(row),
                value=target,
                strategy_version=str(row["strategy_version"]),
                now=moment,
            )
            if not ok:
                raise RuntimeError("calibration observation rejected")
            conn.execute("UPDATE adaptive_candidate_markouts SET calibration_learned=1, calibration_target=? WHERE id=?", (target, row_id))
        for row_id in unproven:
            conn.execute("UPDATE adaptive_candidate_markouts SET calibration_learned=0, calibration_target=NULL WHERE id=?", (row_id,))
        conn.execute("INSERT OR REPLACE INTO adaptive_calibration_meta (key, value) VALUES ('target', ?)", (CALIBRATION_TARGET,))
        conn.execute("RELEASE mystic_calibration_rebuild")
    except Exception:
        conn.execute("ROLLBACK TO mystic_calibration_rebuild")
        conn.execute("RELEASE mystic_calibration_rebuild")
        raise
    conn.commit()
    logger.info("CALIBRATION_REBUILD target=%s folded=%s unflagged=%s", CALIBRATION_TARGET, len(ready), len(unproven))
    return len(ready), len(unproven)


def backfill_close_calibration(db_path: str) -> int:
    """Teach calibration for current-policy closes the lifecycle wait skipped.

    One observation per filled candidate. State learned under an earlier
    target is rebuilt once. A close already marked learned is repaired only
    when its key has no calibration observation. Fills, accounting and
    lifecycle history are not written."""
    key = os.path.abspath(db_path)
    if key in _calibration_backfilled:
        return 0
    taught = 0
    conn = _connect(db_path)
    try:
        if _calibration_target_current(conn):
            repair_marked_calibration_without_observation(conn)
        else:
            rebuild_policy_calibration(conn)
        rows = conn.execute("SELECT * FROM adaptive_candidate_markouts WHERE filled=1 AND realized_net IS NOT NULL AND calibration_learned=0").fetchall()
        for row in rows:
            moment = _close_moment(conn, row)
            if moment is None:
                continue
            try:
                realized = float(row["realized_net"])
            except (TypeError, ValueError):
                continue
            if _learn_policy_calibration(conn, db_path, row, realized, moment):
                taught += 1
    finally:
        conn.close()
    _calibration_backfilled.add(key)
    return taught


def record_policy_outcome(db_path: str, *, engine: str, opportunity_id: str, net_pct: float, now: float | None = None, candidate_id: int | None = None) -> bool:
    """Store a close's realized net and learn calibration immediately.

    ``policy_gap`` is learned in the same call only when the market label is
    already final. Otherwise ``resolve_markouts`` learns the gap later and does
    not observe calibration again.

    The candidate is the entry's own row (``candidate_id``), else the newest
    filled row of the opportunity still without a realized net: one opportunity
    can be filled again after an earlier position closed."""
    engine_id = str(engine or "").upper()
    if engine_id not in _PRIORS or not (opportunity_id or candidate_id) or not math.isfinite(float(net_pct)):
        return False
    moment = float(now if now is not None else time.time())
    try:
        with _connect(db_path) as conn:
            row = None
            if candidate_id:
                row = conn.execute(
                    "SELECT * FROM adaptive_candidate_markouts WHERE id=? AND engine_id=? AND filled=1 AND economic_version=?",
                    (int(candidate_id), engine_id, current_economic_version(engine_id)),
                ).fetchone()
            if row is None and opportunity_id:
                row = conn.execute(
                    "SELECT * FROM adaptive_candidate_markouts WHERE engine_id=? AND opportunity_id=? AND filled=1 AND economic_version=? AND realized_net IS NULL ORDER BY id DESC LIMIT 1",
                    (engine_id, str(opportunity_id), current_economic_version(engine_id)),
                ).fetchone()
            if row is None or row["realized_net"] is not None:
                return False
            conn.execute("UPDATE adaptive_candidate_markouts SET realized_net=? WHERE id=?", (float(net_pct), row["id"]))
            conn.commit()
            marks = json.loads(row["markouts_json"] or "{}")
            calibrated = _learn_policy_calibration(conn, db_path, row, float(net_pct), moment)
            gap = _learn_policy_gap(conn, db_path, row, marks, float(net_pct), moment)
            return bool(calibrated or gap)
    except (sqlite3.Error, ValueError):
        return False


def _opportunity_learnable(conn: sqlite3.Connection, row: sqlite3.Row) -> bool:
    """First record of an unfilled opportunity under the row's economic version."""
    if int(row["filled"] or 0):
        return False
    opp = str(row["opportunity_id"] or "")
    if not opp:
        return True
    first = conn.execute(
        "SELECT MIN(id), MAX(filled) FROM adaptive_candidate_markouts WHERE engine_id=? AND opportunity_id=? AND economic_version=?",
        (row["engine_id"], opp, row["economic_version"]),
    ).fetchone()
    return first is not None and int(first[0] or 0) == int(row["id"]) and not int(first[1] or 0)


def scalp_edge_residual(*, forward_net: float, raw_expected_move: float, roundtrip_cost: float) -> float:
    """Realized net markout minus the decision-time base executable edge."""
    return float(forward_net) - (float(raw_expected_move) - float(roundtrip_cost))


def scalp_gross_path_mae(*, ref_price: float, roundtrip_cost: float, marks: list[float], path_low: float | None) -> float | None:
    """Gross adverse excursion from the entry reference over the committed horizon.

    ``marks`` are net forward marks (cost already subtracted); they are put back
    into gross price units before combining with the bar-low path.
    """
    if ref_price <= 0:
        return None
    prices = [float(ref_price) * (1.0 + float(m) + float(roundtrip_cost)) for m in marks]
    if path_low is not None and math.isfinite(float(path_low)) and float(path_low) > 0:
        prices.append(float(path_low))
    if not prices:
        return None
    return max(0.0, (float(ref_price) - min(prices)) / float(ref_price))


SCALP_TICK_HORIZONS_SEC = (1, 5, 10)


def _lifecycle_label(row: sqlite3.Row, *, moment: float, bars_1m: Callable[[str, float, float], list]) -> dict[str, Any]:
    from backend.services.day_v2.lifecycle_sim import DAY_LIFECYCLE_MAX_MIN, LifecycleParams, simulate_lifecycle

    params = LifecycleParams.from_json(row["lifecycle_json"])
    if params is None:
        return {"final": True, "net": None, "reason": "BAD_LIFECYCLE_PARAMS"}
    start = float(params.entry_time)
    end = min(moment, start + DAY_LIFECYCLE_MAX_MIN * 60.0) + 60.0
    try:
        bars = bars_1m(str(row["symbol"]), start, end)
    except Exception:
        bars = []
    return simulate_lifecycle(params, bars, roundtrip_cost=float(row["roundtrip_cost"] or 0), now=moment)


def executable_bid_net(ref: float, bid: float, stored_cost: float) -> float:
    """Return from an ask entry to a later bid, minus costs the bid does not already contain.

    ``canonical_roundtrip_cost_pct`` adds the exit half-spread because a mid or
    trade mark does not include it. The bid already includes that half, so
    subtracting the stored cost again would charge it twice. Fee and slippage
    stay. A stored cost at or below that fee-and-slippage floor is unchanged.
    """
    from backend.config.trading_economics import SLIPPAGE_BUFFER, TAKER_FEE

    beyond = 2.0 * float(TAKER_FEE) + 2.0 * float(SLIPPAGE_BUFFER)
    exit_half = max(0.0, float(stored_cost) - beyond)
    return (float(bid) - float(ref)) / float(ref) - (float(stored_cost) - exit_half)


def executable_bid_at(db_path: str, symbol: str, target: float, horizon: int) -> float | None:
    """Bid aligned to ``target``. A later bar close is not a substitute."""
    from backend.services.full_state_research import scalp_observations
    from backend.services.horizon_alignment import align_observation

    aligned = align_observation(scalp_observations(db_path, symbol, float(target), int(horizon)), float(target), int(horizon))
    if aligned.get("status") != "OK" or aligned.get("source") == "bar_close":
        return None
    price = aligned.get("price")
    if price is None or not math.isfinite(float(price)) or float(price) <= 0:
        return None
    return float(price)


def _repair_short_marks(db_path: str, row: Any, marks: dict) -> None:
    """Replace stored 30s/60s marks with an executable bid, or drop an unlearned leak."""
    if str(row["engine_id"]) != SCALP_ENGINE:
        return
    if marks.get("_short_bid") is True:
        return
    ref = float(row["ref_price"] or 0)
    cost = float(row["roundtrip_cost"] or 0)
    learned = int(row["learned"] or 0)
    for horizon in (30, 60):
        key = str(horizon)
        if key not in marks:
            continue
        price = None
        with contextlib.suppress(Exception):
            price = executable_bid_at(db_path, str(row["symbol"]), float(row["evaluated_at"]) + horizon, horizon)
        if price is not None and ref > 0:
            marks[key] = executable_bid_net(ref, float(price), cost)
        elif not learned:
            marks.pop(key, None)
    if "30" in marks and "60" in marks and marks.get("30") is not None and marks.get("60") is not None:
        marks["_short_bid"] = True


def repair_stored_short_marks(db_path: str, *, limit: int = 500) -> int:
    """Rewrite stored 30s/60s marks from an executable bid. Does not retrain state."""
    changed = 0
    try:
        conn = _connect(db_path)
    except sqlite3.Error:
        return 0
    try:
        rows = conn.execute(
            """SELECT id, engine_id, symbol, ref_price, roundtrip_cost, evaluated_at, learned, markouts_json
               FROM adaptive_candidate_markouts WHERE engine_id=?
               AND (markouts_json LIKE '%"30"%' OR markouts_json LIKE '%"60"%')
               ORDER BY id DESC LIMIT ?""",
            (SCALP_ENGINE, int(limit)),
        ).fetchall()
        for row in rows:
            marks = json.loads(row["markouts_json"] or "{}")
            before = json.dumps(marks, sort_keys=True)
            _repair_short_marks(db_path, row, marks)
            if json.dumps(marks, sort_keys=True) == before:
                continue
            conn.execute("UPDATE adaptive_candidate_markouts SET markouts_json=? WHERE id=?", (json.dumps(marks), row["id"]))
            changed += 1
        if changed:
            conn.commit()
    except sqlite3.Error:
        return changed
    finally:
        conn.close()
    return changed


_short_marks_repaired = False


def _fold_markout_labels(
    conn: sqlite3.Connection,
    db_path: str,
    row: sqlite3.Row,
    *,
    engine_id: str,
    forward: float,
    mae: float | None,
    residual: float | None,
    raw_source: Any,
    raw_move: Any,
    uniqueness: float,
    micro_target: float | None,
    micro_feats: dict | None,
    moment: float,
    marks: dict | None = None,
) -> None:
    """Every state write of one resolved markout, on the caller's transaction."""
    version = str(row["strategy_version"])
    key = {"engine": engine_id, "symbol": row["symbol"], "setup": row["setup"], "regime": row["regime"], "strategy_version": version, "now": moment, "conn": conn}
    observe(db_path, metric="markout_forward", value=forward, **key)
    if mae is not None:
        observe(db_path, metric="markout_mae", value=mae, **key)
    if residual is not None:
        observe(db_path, metric=residual_metric(raw_source), value=residual, **key)
        if is_directional(raw_source) and raw_move is not None:
            claim_fwd = float(forward)
            if engine_id == SCALP_ENGINE:
                with contextlib.suppress(Exception):
                    mk_d = marks if isinstance(marks, dict) else json.loads(row["markouts_json"] or "{}")
                    m300 = _mark_at(mk_d, 300.0)
                    if m300 is not None and math.isfinite(float(m300)) and round(float(row["label_horizon"] or 600.0)) == 600:
                        claim_fwd = 0.45 * float(m300) + 0.55 * float(forward)
            learn_claim_label(
                db_path,
                symbol=row["symbol"],
                setup=row["setup"],
                regime=row["regime"],
                strategy_version=version,
                raw=float(raw_move),
                gross=claim_fwd + float(row["roundtrip_cost"] or 0),
                now=moment,
                weight=uniqueness,
                conn=conn,
            )
    if engine_id == SCALP_ENGINE and micro_target is not None:
        if micro_feats:
            update_linear_model(db_path, SCALP_ENGINE, "micro_edge", micro_feats, micro_target, now=moment, weight=uniqueness, conn=conn)
        econ = _economic_of(row)
        if "micro_unweighted" in econ and "pre_micro_edge" in econ:
            learn_micro_weight(
                db_path,
                strategy_version=version,
                tilt=float(econ["micro_unweighted"]),
                miss=float(forward) - float(econ["pre_micro_edge"]),
                now=moment,
                weight=uniqueness,
                conn=conn,
            )


def resolve_markouts(
    db_path: str,
    quote: Callable[[str, float], float | None],
    *,
    now: float | None = None,
    path_low: Callable[[str, float, float], float | None] | None = None,
    bars_1m: Callable[[str, float, float], list] | None = None,
    tick_quote: Callable[[str, float, float], float | None] | None = None,
) -> int:
    """Fill due forward marks and fold the decision-time labels into state.

    Every horizon is stored. The learned fixed-horizon label is the return at
    the horizon stamped when the candidate was recorded, not the best later
    horizon. A row is claimed (learned=1 / lifecycle_learned=1) before the state
    write so a locked retry cannot train the same label twice. Only rows stamped
    with the engine's current economic version are learned. Returns rows newly
    learned on the fixed-horizon label.

    SCALP claim rows (admitted or not) also learn the claim calibration (the
    projection and the realized gross move), the raw-claim bias, the micro model
    and weight on what the decision-time edge before micro missed, and the gross
    path MAE over the committed horizon, which is the live risk estimate.
    ``path_low(symbol, start, end)`` supplies the bar-low path when available;
    ``tick_quote(symbol, start, end)`` the last tape print in a window, for the
    1/5/10 s marks where the tape has one.

    DAY rows recorded with lifecycle inputs replay the live exit contract from
    the decision ask over ``bars_1m(symbol, start, end)`` (stored 1m OHLCV by
    default). Once final, the first record of an opportunity that was never
    filled learns ``lifecycle_net``.
    """
    global _short_marks_repaired
    moment = float(now if now is not None else time.time())
    if not _short_marks_repaired:
        repair_stored_short_marks(db_path)
        _short_marks_repaired = True
    try:
        backfill_close_calibration(db_path)
    except (sqlite3.Error, ValueError):
        logger.warning("CALIBRATION_BACKFILL_FAILED", exc_info=True)
    default_bars_1m = bars_1m is None
    if bars_1m is None:
        from backend.services.day_v2.lifecycle_sim import ohlcv_bars_1m

        def bars_1m(sym: str, start: float, end: float) -> list:
            return ohlcv_bars_1m(db_path, sym, start, end)

    learned = 0
    try:
        conn = _connect(db_path)
    except sqlite3.Error:
        return 0
    try:
        with contextlib.suppress(sqlite3.Error):
            _repair_adaptive_keys(conn)
        # One window per engine: DAY rows wait up to the lifecycle censor, so a
        # shared oldest-first window fills with them and starves SCALP labels.
        # Rows still owed their primary label go first inside each window.
        rows = []
        for window_engine in (DAY_ENGINE, SCALP_ENGINE):
            rows.extend(
                conn.execute(
                    "SELECT * FROM adaptive_candidate_markouts WHERE resolved=0 AND engine_id=? ORDER BY learned ASC, id ASC LIMIT 200",
                    (window_engine,),
                ).fetchall()
            )
        if default_bars_1m:
            from backend.services.day_v2.lifecycle_sim import DAY_LIFECYCLE_MAX_MIN, LifecycleParams, ohlcv_bars_1m

            spans_by_sym: dict[str, tuple[float, float]] = {}
            for r in rows:
                if str(r["engine_id"]) != DAY_ENGINE or not str(r["lifecycle_json"] or ""):
                    continue
                params = LifecycleParams.from_json(r["lifecycle_json"])
                if params is None:
                    continue
                sym_k = str(r["symbol"] or "").upper().replace("-", "").replace("/", "")
                s_lo = float(params.entry_time)
                s_hi = min(moment, s_lo + DAY_LIFECYCLE_MAX_MIN * 60.0) + 60.0
                prev_lo, prev_hi = spans_by_sym.get(sym_k, (s_lo, s_hi))
                spans_by_sym[sym_k] = (min(prev_lo, s_lo), max(prev_hi, s_hi))
            bars_by_sym = {sym_k: ohlcv_bars_1m(db_path, sym_k, lo, hi) for sym_k, (lo, hi) in spans_by_sym.items()}

            def bars_1m(sym: str, start: float, end: float) -> list:
                sym_k = str(sym or "").upper().replace("-", "").replace("/", "")
                cached = bars_by_sym.get(sym_k)
                if cached is None:
                    return ohlcv_bars_1m(db_path, sym, start, end)
                lo_t = math.floor(float(start) / 60.0) * 60.0
                hi_t = float(end)
                return [b for b in cached if lo_t <= b[0] < hi_t]

        for row in rows:
            try:
                engine_id = str(row["engine_id"])
                horizons = DAY_HORIZONS_MIN if engine_id == DAY_ENGINE else SCALP_HORIZONS_SEC
                unit = 60.0 if engine_id == DAY_ENGINE else 1.0
                grace = 900.0 if engine_id == DAY_ENGINE else 60.0
                marks = json.loads(row["markouts_json"] or "{}")
                _repair_short_marks(db_path, row, marks)
                ref = float(row["ref_price"])
                cost = float(row["roundtrip_cost"] or 0)
                done = True
                for horizon in horizons:
                    key = str(horizon)
                    if key in marks:
                        continue
                    due = float(row["evaluated_at"]) + horizon * unit
                    if moment < due:
                        done = False
                        continue
                    try:
                        if engine_id == SCALP_ENGINE and int(horizon) in (30, 60):
                            price = executable_bid_at(db_path, str(row["symbol"]), due, int(horizon))
                        else:
                            price = quote(str(row["symbol"]), due)
                    except Exception:
                        price = None
                    if price is not None and (not math.isfinite(float(price)) or float(price) <= 0):
                        price = None
                    if price is None and moment < due + grace:
                        done = False
                        continue
                    if price is None or ref <= 0:
                        marks[key] = None
                    elif engine_id == SCALP_ENGINE and int(horizon) in (30, 60):
                        marks[key] = executable_bid_net(ref, float(price), cost)
                    else:
                        marks[key] = (float(price) - ref) / ref - cost
                if engine_id == SCALP_ENGINE and tick_quote is not None:
                    for horizon in SCALP_TICK_HORIZONS_SEC:
                        key = f"{horizon}s"
                        if key in marks:
                            continue
                        due = float(row["evaluated_at"]) + horizon
                        if moment < due:
                            done = False
                            continue
                        tick = None
                        with contextlib.suppress(Exception):
                            tick = tick_quote(str(row["symbol"]), float(row["evaluated_at"]), due)
                        valid = tick is not None and ref > 0 and math.isfinite(float(tick)) and float(tick) > 0
                        marks[key] = (float(tick) - ref) / ref - cost if valid else None
                stored_life = marks.get("lifecycle")
                if engine_id == DAY_ENGINE and str(row["lifecycle_json"] or "") and not (isinstance(stored_life, dict) and current_lifecycle_label(stored_life.get("reason"))):
                    # A label stored under a retired exit policy is replayed under the current one.
                    marks.pop("lifecycle", None)
                    life_label = _lifecycle_label(row, moment=moment, bars_1m=bars_1m)
                    if life_label.get("final"):
                        marks["lifecycle"] = {k: life_label.get(k) for k in ("net", "gross", "reason", "minutes", "mfe", "mae", "censored")}
                    else:
                        done = False
                label_h = float(row["label_horizon"] or 0)
                if label_h <= 0:
                    label_h = 60.0 if engine_id == DAY_ENGINE else 600.0
                forward = _mark_at(marks, label_h)
                path = [_mark_at(marks, h) for h in horizons if h <= label_h + 1e-9]
                path = [v for v in path if v is not None]
                mae = max(0.0, -min(path)) if path else None
                residual = None
                uniqueness = 1.0
                micro_target = forward
                cols = row.keys()
                state = str(row["candidate_state"] or "") if "candidate_state" in cols else ""
                learnable = not (engine_id == DAY_ENGINE and state == CANDIDATE_NEAR_QUALIFIED)
                raw_move = None
                raw_source = None
                if engine_id == SCALP_ENGINE:
                    low = None
                    if path_low is not None and forward is not None:
                        with contextlib.suppress(Exception):
                            low = path_low(str(row["symbol"]), float(row["evaluated_at"]), float(row["evaluated_at"]) + label_h)
                    mae = scalp_gross_path_mae(ref_price=float(row["ref_price"]), roundtrip_cost=float(row["roundtrip_cost"] or 0), marks=path, path_low=low)
                    raw_move = row["raw_expected_move"] if "raw_expected_move" in cols else None
                    raw_source = row["raw_move_source"] if "raw_move_source" in cols else None
                    if is_directional(raw_source):
                        # A claim row with no stored projection is a 0 projection.
                        raw_move = max(0.0, float(raw_move)) if raw_move is not None else 0.0
                    if forward is not None and raw_move is not None and (is_directional(raw_source) or float(raw_move) > 0):
                        residual = scalp_edge_residual(forward_net=forward, raw_expected_move=float(raw_move), roundtrip_cost=float(row["roundtrip_cost"] or 0))
                    # The micro model learns what the decision-time edge before micro
                    # missed, on claim rows only; ATR-estimate rows never shape live edge.
                    pre_micro = _economic_of(row).get("pre_micro_edge")
                    micro_target = float(forward) - float(pre_micro) if (forward is not None and is_directional(raw_source) and isinstance(pre_micro, (int, float))) else None
                    if is_directional(raw_source) and forward is not None:
                        uniqueness = claim_uniqueness(conn, row, label_h)
                row_learned = int(row["learned"] or 0)
                version_ok = str(row["strategy_version"]) == current_strategy_version(engine_id) and str(row["economic_version"] or "") == current_economic_version(engine_id)
                learn_fixed = forward is not None and not row_learned and version_ok and learnable
                if learn_fixed:
                    micro_feats: dict | None = None
                    if engine_id == SCALP_ENGINE and micro_target is not None:
                        with contextlib.suppress(ValueError, TypeError):
                            parsed = json.loads(row["features_json"] or "{}")
                            micro_feats = parsed if isinstance(parsed, dict) and parsed else None
                    # The claim and every fold commit together. A crash leaves the row
                    # unclaimed and the state untouched, so the retry learns it once.
                    conn.execute("SAVEPOINT markout_learn")
                    try:
                        cur = conn.execute(
                            "UPDATE adaptive_candidate_markouts SET markouts_json=?, learned=1, resolved=? WHERE id=? AND learned=0",
                            (json.dumps(marks), 1 if done else 0, row["id"]),
                        )
                        learn_fixed = cur.rowcount == 1
                        if learn_fixed:
                            _fold_markout_labels(
                                conn,
                                db_path,
                                row,
                                engine_id=engine_id,
                                forward=forward,
                                mae=mae,
                                residual=residual,
                                raw_source=raw_source,
                                raw_move=raw_move,
                                uniqueness=uniqueness,
                                micro_target=micro_target,
                                micro_feats=micro_feats,
                                moment=moment,
                                marks=marks,
                            )
                        else:
                            conn.execute("ROLLBACK TO markout_learn")
                        conn.execute("RELEASE markout_learn")
                    except Exception:
                        conn.execute("ROLLBACK TO markout_learn")
                        conn.execute("RELEASE markout_learn")
                        raise
                    conn.commit()
                if learn_fixed:
                    learned += 1
                life = marks.get("lifecycle")
                if (
                    engine_id == DAY_ENGINE
                    and isinstance(life, dict)
                    and life.get("net") is not None
                    and current_lifecycle_label(life.get("reason"))
                    and version_ok
                    and state in LEARNABLE_DAY_STATES
                    and not int(row["lifecycle_learned"] or 0)
                    and _opportunity_learnable(conn, row)
                ):
                    conn.execute("SAVEPOINT lifecycle_learn")
                    try:
                        cur = conn.execute("UPDATE adaptive_candidate_markouts SET lifecycle_learned=1 WHERE id=? AND lifecycle_learned=0", (row["id"],))
                        if cur.rowcount == 1:
                            observe(
                                db_path,
                                engine=DAY_ENGINE,
                                symbol=row["symbol"],
                                setup=row["setup"],
                                regime=row["regime"],
                                metric="lifecycle_net",
                                value=float(life["net"]),
                                strategy_version=str(row["strategy_version"]),
                                now=moment,
                                conn=conn,
                            )
                        conn.execute("RELEASE lifecycle_learn")
                    except Exception:
                        conn.execute("ROLLBACK TO lifecycle_learn")
                        conn.execute("RELEASE lifecycle_learn")
                        raise
                    conn.commit()
                if int(row["filled"] or 0) and row["realized_net"] is not None and not int(row["calibration_learned"] or 0):
                    if float(row["evaluated_at"] or 0.0) >= _calibration_backfill_floor():
                        _learn_policy_calibration(conn, db_path, row, float(row["realized_net"]), moment)
                if int(row["filled"] or 0) and row["realized_net"] is not None and not int(row["policy_learned"] or 0):
                    _learn_policy_gap(conn, db_path, row, marks, float(row["realized_net"]), moment)
                conn.execute(
                    "UPDATE adaptive_candidate_markouts SET markouts_json=?, resolved=? WHERE id=?",
                    (json.dumps(marks), 1 if done else 0, row["id"]),
                )
                conn.commit()
            except sqlite3.Error as exc:
                logger.warning("MARKOUT_RESOLVE_ROW_FAILED id=%s err=%s", row["id"], exc)
                continue
    finally:
        conn.close()
    return learned


def ohlcv_quote(db_path: str, symbol: str, epoch: float) -> float | None:
    """Close of the feature_ohlcv bar that contains ``epoch``. 1m first, then 15m."""
    from backend.services.candle_contract import _parse_ts

    raw = str(symbol or "").upper().replace("-", "").replace("/", "")
    variants = [raw, raw.replace("USDT", "-USDT"), raw.replace("USDT", "/USDT")]
    try:
        conn = sqlite3.connect(db_path, timeout=5)
    except sqlite3.Error:
        return None
    lo_s = time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime(float(epoch) - 62.0))
    hi_s = time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime(float(epoch) + 1.0))
    try:
        # The bar covering ``epoch`` by time, so a late resolve reads the same
        # minute as a prompt one instead of falling off a newest-bars window.
        for variant in variants:
            try:
                rows = conn.execute(
                    "SELECT ts, close FROM feature_ohlcv WHERE symbol=? AND interval='1m' AND ts>=? AND ts<? ORDER BY ts DESC",
                    (variant, lo_s, hi_s),
                ).fetchall()
            except sqlite3.Error:
                return None
            for ts, close in rows:
                opened = _parse_ts(ts)
                if opened is None or close is None:
                    continue
                if opened <= epoch < opened + 62:
                    return float(close)
        for interval, sec in (("1m", 60), ("15m", 900)):
            for variant in variants:
                try:
                    rows = conn.execute(
                        "SELECT ts, close FROM feature_ohlcv WHERE symbol=? AND interval=? ORDER BY ts DESC LIMIT 400",
                        (variant, interval),
                    ).fetchall()
                except sqlite3.Error:
                    return None
                for ts, close in rows:
                    opened = _parse_ts(ts)
                    if opened is None or close is None:
                        continue
                    if opened <= epoch < opened + sec + 2:
                        return float(close)
    finally:
        conn.close()
    return None


def ohlcv_low_between(db_path: str, symbol: str, start: float, end: float) -> float | None:
    """Lowest 1m low over bars opening in [start, end). The decision-minute bar is excluded."""
    raw = str(symbol or "").upper().replace("-", "").replace("/", "")
    lo_s = time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime(math.ceil(float(start) / 60.0) * 60.0))
    hi_s = time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime(float(end)))
    try:
        conn = sqlite3.connect(db_path, timeout=5)
    except sqlite3.Error:
        return None
    try:
        for variant in (raw, raw.replace("USDT", "-USDT"), raw.replace("USDT", "/USDT")):
            row = conn.execute(
                "SELECT MIN(low) FROM feature_ohlcv WHERE symbol=? AND interval='1m' AND ts>=? AND ts<?",
                (variant, lo_s, hi_s),
            ).fetchone()
            if row and row[0] is not None:
                return float(row[0])
    except sqlite3.Error:
        return None
    finally:
        conn.close()
    return None


def _ohlc_rows(conn: sqlite3.Connection, symbol: str, interval: str, limit: int, as_of: float | None = None) -> list[tuple[float, float, float, float]]:
    """Newest-last (ts asc) high/low/close for a symbol+interval, across name variants.

    ``as_of`` restricts to bars opened before that epoch (historical replay).
    Live reads carry no bound: ``ts`` is DATETIME (numeric affinity), so a
    numeric-looking sentinel would compare below every text timestamp.
    """
    raw = str(symbol or "").upper().replace("-", "").replace("/", "")
    bound = () if as_of is None else (time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime(float(as_of))),)
    sql = f"SELECT ts, high, low, close FROM feature_ohlcv WHERE symbol=? AND interval=?{' AND ts<?' if bound else ''} ORDER BY ts DESC LIMIT ?"
    for variant in (raw, raw.replace("USDT", "-USDT"), raw.replace("USDT", "/USDT")):
        try:
            rows = conn.execute(sql, (variant, interval, *bound, int(limit))).fetchall()
        except sqlite3.Error:
            return []
        if rows:
            out = []
            for _ts, hi, lo, cl in rows:
                if hi is None or lo is None or cl is None:
                    continue
                out.append((float(hi), float(lo), float(cl)))
            out.reverse()
            return out
    return []


def _trend_bucket(conn: sqlite3.Connection, symbol: str, interval: str, lookback: int, as_of: float | None = None) -> str:
    rows = _ohlc_rows(conn, symbol, interval, lookback, as_of)
    if len(rows) < 4:
        return ""
    first = rows[0][2]
    last = rows[-1][2]
    if first <= 0:
        return ""
    change = (last - first) / first
    if change >= 0.005:
        return "up"
    if change <= -0.005:
        return "down"
    return "flat"


def _vol_bucket(conn: sqlite3.Connection, symbol: str, as_of: float | None = None) -> str:
    rows = _ohlc_rows(conn, symbol, "15m", 30, as_of)
    if len(rows) < 12:
        return ""

    def _atr(window: list[tuple[float, float, float]]) -> float:
        trs = []
        for i in range(1, len(window)):
            hi, lo, _cl = window[i]
            prev_c = window[i - 1][2]
            trs.append(max(hi - lo, abs(hi - prev_c), abs(lo - prev_c)))
        return sum(trs) / len(trs) if trs else 0.0

    short = _atr(rows[-7:])
    long = _atr(rows[-25:]) if len(rows) >= 25 else _atr(rows)
    if long <= 0:
        return ""
    return "volhi" if short / long >= 1.15 else "vollo"


def market_regime_tag(db_path: str, symbol: str, as_of: float | None = None) -> str:
    """Coarse, inspectable regime key: BTC 1h trend + this symbol's 15m vol bucket.

    Returns e.g. 'btcup_volhi'. Empty string when data is missing, so callers
    fall back to whatever regime string they already had (never crashes, never
    gates). Read/write alignment is preserved because the tag is stamped on the
    entry decision and reused at close. ``as_of`` evaluates it from bars opened
    before that epoch (historical replay); live callers read the newest bars.
    """
    try:
        conn = sqlite3.connect(db_path, timeout=5)
    except sqlite3.Error:
        return ""
    try:
        btc = _trend_bucket(conn, "BTCUSDT", "1h", 24, as_of)
        vol = _vol_bucket(conn, symbol, as_of)
    finally:
        conn.close()
    if not btc or not vol:
        return ""
    return f"btc{btc}_{vol}"


def adaptive_state_report(db_path: str) -> dict[str, Any]:
    """Current learned state per engine, as the decision views the next candidate reads.

    Read-only. Groups the distinct (symbol, setup, regime) keys that carry any
    observations and returns the DAY/SCALP decision for each so a dashboard can
    show exactly what learning currently changes and why.
    """
    ckey = (*_db_stamp(db_path), "state", 0.0)
    now_mono = time.monotonic()
    hit = _REPORT_CACHE.get(ckey)
    if hit is not None and (now_mono - hit[0]) < _REPORT_CACHE_TTL_SEC:
        return hit[1]
    if not _REPORT_LOCK.acquire(blocking=False):
        if hit is not None:
            return hit[1]
        _REPORT_LOCK.acquire()
    try:
        hit = _REPORT_CACHE.get(ckey)
        if hit is not None and (time.monotonic() - hit[0]) < _REPORT_CACHE_TTL_SEC:
            return hit[1]
        return _adaptive_state_report_uncached(db_path, ckey)
    finally:
        _REPORT_LOCK.release()


def _adaptive_state_report_uncached(db_path: str, ckey: tuple[str, str, float]) -> dict[str, Any]:
    now_mono = time.monotonic()
    out: dict[str, Any] = {
        "adaptive_state_version": ADAPTIVE_STATE_VERSION,
        "adaptive_state_versions": {DAY_ENGINE: adaptive_format(DAY_ENGINE), SCALP_ENGINE: adaptive_format(SCALP_ENGINE)},
        "half_life_days": ADAPTIVE_HALF_LIFE_DAYS,
        "half_life_days_by_engine": {DAY_ENGINE: half_life_days(DAY_ENGINE), SCALP_ENGINE: half_life_days(SCALP_ENGINE)},
        "economic_versions": {DAY_ENGINE: current_economic_version(DAY_ENGINE), SCALP_ENGINE: current_economic_version(SCALP_ENGINE)},
        "engines": {},
        "forensic": [],
    }
    try:
        conn = _connect(db_path)
    except sqlite3.Error:
        return out
    try:
        for engine_id, decide in ((DAY_ENGINE, day_decision), (SCALP_ENGINE, scalp_decision)):
            _state_rows(db_path, engine_id, tuple(_PRIORS[engine_id]))
            versions = [current_economic_version(engine_id)]
            if engine_id == DAY_ENGINE:
                from backend.services.day_v2.entry_policy_value import (
                    ENTRY_POLICY_VALUE_V1,
                    ENTRY_POLICY_VALUE_V2,
                    ENTRY_POLICY_VALUE_V3,
                )

                versions.extend((ENTRY_POLICY_VALUE_V3, ENTRY_POLICY_VALUE_V2, ENTRY_POLICY_VALUE_V1))
            placeholders = ",".join("?" for _ in versions)
            key_tuples: set[tuple[str, str, str]] = {
                (str(r["symbol"]), str(r["setup"]), str(r["regime"]))
                for r in conn.execute(
                    f"SELECT DISTINCT symbol, setup, regime FROM adaptive_metric_state WHERE engine_id=? AND economic_version IN ({placeholders}) AND setup != ?",
                    (engine_id, *versions, MICRO_WEIGHT_KEY[1]),
                ).fetchall()
            }
            if engine_id == DAY_ENGINE:
                has_v3_obs = conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='entry_policy_v3_observations'").fetchone()
                if has_v3_obs is not None:
                    for vr in conn.execute(
                        "SELECT DISTINCT symbol, setup, regime FROM entry_policy_v3_observations WHERE engine_id=? AND setup != ?",
                        (DAY_ENGINE, MICRO_WEIGHT_KEY[1]),
                    ).fetchall():
                        key_tuples.add((str(vr[0]), str(vr[1]), str(vr[2])))
            keys = [{"symbol": sy, "setup": st, "regime": rg} for sy, st, rg in sorted(key_tuples)]
            rows = []
            for k in keys:
                if _is_forensic_key(engine_id, k["symbol"], k["setup"], k["regime"]):
                    out["forensic"].append(
                        {
                            "engine_id": engine_id,
                            "symbol": _norm_symbol(k["symbol"]),
                            "setup": str(k["setup"] or "").upper(),
                            "regime": str(k["regime"] or "").lower(),
                            "classification": "legacy_pre_stamp",
                        }
                    )
                    continue
                view = decide(db_path, k["symbol"], k["setup"], k["regime"])
                if engine_id == DAY_ENGINE:
                    rows.append(
                        {
                            "symbol": k["symbol"],
                            "setup": k["setup"],
                            "regime": k["regime"],
                            "expected_move": round(view["expected_move"], 6),
                            "expected_net": round(view["expected_net"], 6),
                            "entry_expected_policy_net": round(float(view["entry_expected_policy_net"]), 6),
                            "continuation_terminal_net": round(float(view["continuation_terminal_net"]), 6),
                            "entry_policy_version": view["economic"].get("entry_policy_version"),
                            "n_entry_policy": view.get("n_entry_policy"),
                            "uncertainty": round(view["uncertainty"], 6),
                            "size_mult": round(view["size_mult"], 4),
                            "objective_atr_mult": round(view["objective_atr_mult"], 4),
                            "confidence": round(view["confidence"], 3),
                            "net_confidence": round(view["net_confidence"], 3),
                            "abstain": view["abstain"],
                            "abstain_net_edge": round(float(view["abstain_net_edge"]), 6),
                            "abstain_confidence": round(float(view["abstain_confidence"]), 3),
                            "n": view["n_mfe"],
                            "n_trade_net": view["n_trade_net"],
                            "n_lifecycle": view["economic"]["n_lifecycle"],
                            "n_forward": view["n_forward"],
                            "levels": view["economic"]["levels"],
                        }
                    )
                else:
                    rows.append(
                        {
                            "symbol": k["symbol"],
                            "setup": k["setup"],
                            "regime": k["regime"],
                            "expected_edge": round(view["claim_gross_mean"], 6),
                            "claim_gross_mean": round(view["claim_gross_mean"], 6),
                            "claim_gross_setup": round(view["claim_gross_setup"], 6),
                            "claim_capture": round(view["claim_capture"], 4),
                            "claim_raw_center": round(view["claim_raw_center"], 6),
                            "claim_uncertainty": round(view["claim_uncertainty"], 6),
                            "raw_claim_bias": round(view["raw_claim_bias"], 6),
                            "micro_weight": round(view["micro_weight"], 4),
                            "risk_estimate": round(view["risk_estimate"], 6),
                            "target_pct": round(view["target_pct"], 5),
                            "hold_min": round(view["hold_min"], 2),
                            "confidence": round(view["confidence"], 3),
                            "abstain": view["abstain"],
                            "abstain_net_edge": round(float(view["abstain_net_edge"]), 6),
                            "abstain_confidence": round(float(view["abstain_confidence"]), 3),
                            "n": view["claim_key_n"],
                        }
                    )
            out["engines"][engine_id] = rows
        # Inspectable SCALP microstructure model: its learned weights and mean.
        micro = _load_linear(conn, SCALP_ENGINE, "micro_edge")
        out["scalp_micro_model"] = {
            "n": int(micro.get("n", 0)),
            "bias": round(float(micro.get("bias", 0.0)), 6),
            "tilt_max": MICRO_MODEL_TILT_MAX,
            "features": SCALP_MICRO_FEATURES,
            "weights": {f: round(float(micro.get("w", {}).get(f, 0.0)), 4) for f in SCALP_MICRO_FEATURES},
            "learned_weight": {k: round(float(v), 4) for k, v in micro_weight(db_path).items()},
        }
    finally:
        conn.close()
    _REPORT_CACHE[ckey] = (now_mono, out)
    return out


def calibration_report(db_path: str) -> dict[str, Any]:
    """Do higher-confidence / larger-size entries realize better net? Read-only.

    Buckets current-version SELL rows by the entry-stamped confidence and size
    multiplier, and reports realized net %. Pure telemetry: it never gates a
    trade, it only exposes whether the learned controls are calibrated.
    """
    from backend.services.strategy_version import is_current_version

    out: dict[str, Any] = {"adaptive_state_version": ADAPTIVE_STATE_VERSION, "engines": {}}
    try:
        conn = sqlite3.connect(db_path, timeout=10)
        conn.row_factory = sqlite3.Row
        cols = {str(r[1]) for r in conn.execute("PRAGMA table_info(paper_trades)")}
    except sqlite3.Error:
        return out
    if "adaptive_decision_json" not in cols or "pnl_pct_net" not in cols:
        conn.close()
        return out

    def _conf_bucket(c: float) -> str:
        if c < 0.10:
            return "conf<0.10"
        if c < 0.30:
            return "conf0.10-0.30"
        return "conf>=0.30"

    def _size_bucket(s: float) -> str:
        if s < 0.90:
            return "size<0.90"
        if s <= 1.10:
            return "size0.90-1.10"
        return "size>1.10"

    try:
        rows = conn.execute(
            "SELECT engine_id, strategy_version, entry_contract_version, exit_contract_version, "
            "pnl_pct_net, adaptive_decision_json FROM paper_trades "
            "WHERE UPPER(side)='SELL' AND LOWER(COALESCE(mode,''))='live' "
            "AND adaptive_decision_json IS NOT NULL AND adaptive_decision_json != '' "
            "AND pnl_pct_net IS NOT NULL"
        ).fetchall()
    except sqlite3.Error:
        conn.close()
        return out
    conn.close()
    agg: dict[str, dict[str, list[float]]] = {}
    for row in rows:
        engine = str(row["engine_id"] or "").upper()
        if engine not in _PRIORS or not is_current_version(engine, row):
            continue
        try:
            dec = json.loads(row["adaptive_decision_json"] or "{}")
        except (ValueError, TypeError):
            continue
        conf = float(dec.get("confidence") or 0.0)
        size = float(dec.get("size_mult") or 1.0)
        net = float(row["pnl_pct_net"])
        eng = agg.setdefault(engine, {})
        eng.setdefault(_conf_bucket(conf), []).append(net)
        eng.setdefault(_size_bucket(size), []).append(net)
    for engine, buckets in agg.items():
        out["engines"][engine] = {b: {"n": len(v), "avg_net_pct": round(sum(v) / len(v), 6), "wins": sum(1 for x in v if x > 0)} for b, v in sorted(buckets.items())}
    return out


def abstention_report(db_path: str, window_days: float = 7.0) -> dict[str, Any]:
    """Which keys carry a learned negative net expectancy? Read-only telemetry.

    Per engine: keys whose learned net edge is at or below the margin versus
    the rest, plus any historical REJECTED:LEARNED_NEGATIVE_EDGE skips in the
    window and their counterfactual markouts. Neither engine vetoes on the flag:
    DAY moves size and rank, SCALP gates on its canonical executable edge.
    """
    ckey = (*_db_stamp(db_path), "abstention", float(window_days))
    now_mono = time.monotonic()
    hit = _REPORT_CACHE.get(ckey)
    if hit is not None and (now_mono - hit[0]) < _REPORT_CACHE_TTL_SEC:
        return hit[1]
    since = time.time() - float(window_days) * 86400.0
    out: dict[str, Any] = {
        "adaptive_state_version": ADAPTIVE_STATE_VERSION,
        "enabled": ABSTAIN_ENABLED,
        "live_veto": False,
        "edge_margin": ABSTAIN_EDGE_MARGIN,
        "window_days": float(window_days),
        "engines": {},
    }
    state_rep = adaptive_state_report(db_path)
    try:
        conn = _connect(db_path)
    except sqlite3.Error:
        return out
    try:
        for engine_id, _decide, table in (
            (DAY_ENGINE, day_decision, "day_v2_decisions"),
            (SCALP_ENGINE, scalp_decision, "scalp_v2_decisions"),
        ):
            abstaining: list[dict[str, Any]] = []
            active: list[dict[str, Any]] = []
            for k in state_rep.get("engines", {}).get(engine_id, []):
                rec = {
                    "symbol": k["symbol"],
                    "setup": k["setup"],
                    "regime": k["regime"],
                    "net_edge": round(float(k.get("abstain_net_edge") or 0.0), 6),
                    "confidence": round(float(k.get("abstain_confidence") or 0.0), 3),
                }
                (abstaining if k.get("abstain") else active).append(rec)
            skips = 0
            with contextlib.suppress(sqlite3.Error):
                skips = int(
                    conn.execute(
                        f"SELECT COUNT(*) FROM {table} WHERE cycle_ts>=? AND result=?",
                        (since, "REJECTED:LEARNED_NEGATIVE_EDGE"),
                    ).fetchone()[0]
                )
            avg_abstained = round(sum(r["net_edge"] for r in abstaining) / len(abstaining), 6) if abstaining else None
            avg_active = round(sum(r["net_edge"] for r in active) / len(active), 6) if active else None
            # Subsequent candidate markouts: what the skipped opportunity's
            # decision-time horizon actually did, versus candidates that were
            # not skipped. Counterfactual marks, not realized P&L.
            skip_events: list = []
            mark_rows: list = []
            with contextlib.suppress(sqlite3.Error):
                skip_events = conn.execute(
                    f"SELECT symbol, cycle_ts FROM {table} WHERE cycle_ts>=? AND result=?",
                    (since, "REJECTED:LEARNED_NEGATIVE_EDGE"),
                ).fetchall()
            if skip_events:
                with contextlib.suppress(sqlite3.Error):
                    mark_rows = conn.execute(
                        "SELECT symbol, setup, regime, evaluated_at, markouts_json, label_horizon, engine_id "
                        "FROM adaptive_candidate_markouts WHERE engine_id=? AND evaluated_at>=? ORDER BY id DESC LIMIT 2000",
                        (engine_id, since),
                    ).fetchall()
            used: set[int] = set()
            skipped_fw: list[float] = []
            by_key: dict[tuple, list[float]] = {}
            for ev in skip_events:
                for i, m in enumerate(mark_rows):
                    if i in used:
                        continue
                    same = _norm_symbol(ev["symbol"]) == _norm_symbol(m["symbol"])
                    close_in_time = abs(float(ev["cycle_ts"]) - float(m["evaluated_at"])) <= 180.0
                    if not (same and close_in_time):
                        continue
                    used.add(i)
                    fw = _forward_from_stored(m)
                    if fw is None:
                        break
                    skipped_fw.append(fw)
                    by_key.setdefault((m["symbol"], m["setup"], m["regime"]), []).append(fw)
                    break
            kept_fw = [fw for i, m in enumerate(mark_rows) if i not in used and (fw := _forward_from_stored(m)) is not None]
            out["engines"][engine_id] = {
                "skips_in_window": skips,
                "abstaining_keys": len(abstaining),
                "active_keys": len(active),
                "avg_net_edge_abstained": avg_abstained,
                "avg_net_edge_active": avg_active,
                "bps_avoided_per_skip": round(-avg_abstained * 10000.0, 2) if (avg_abstained is not None and avg_abstained < 0) else 0.0,
                "abstaining": sorted(abstaining, key=lambda r: r["net_edge"])[:20],
                "skipped_markouts": len(skipped_fw),
                "skipped_avg_forward": round(sum(skipped_fw) / len(skipped_fw), 6) if skipped_fw else None,
                "kept_markouts": len(kept_fw),
                "kept_avg_forward": round(sum(kept_fw) / len(kept_fw), 6) if kept_fw else None,
                "skipped_by_key": [{"symbol": k[0], "setup": k[1], "regime": k[2], "n": len(v), "avg_forward": round(sum(v) / len(v), 6)} for k, v in sorted(by_key.items())],
            }
    finally:
        conn.close()
    _REPORT_CACHE[ckey] = (now_mono, out)
    return out


def day_candidate_markout_report(db_path: str, window_days: float = 7.0) -> dict[str, Any]:
    """Causal DAY candidate markouts by decision state and setup. Read-only.

    Current strategy version only. NEAR_QUALIFIED rows were one entry condition
    short (evidence, never learned). BLOCKED rows qualified but hit a capacity
    rule. Other qualified rows are SELECTED when filled (or the same bar's DAY
    decision was FILLED) and REJECTED otherwise. Values are net of the stamped
    round-trip cost from the decision-time executable price; ``lifecycle`` is
    the live exit contract replayed from that price.
    """
    since = time.time() - float(window_days) * 86400.0
    version = current_strategy_version(DAY_ENGINE)
    out: dict[str, Any] = {
        "strategy_version": version,
        "economic_version": current_economic_version(DAY_ENGINE),
        "window_days": float(window_days),
        "horizons_min": list(DAY_HORIZONS_MIN),
        "states": {},
    }
    try:
        conn = sqlite3.connect(db_path, timeout=10)
        conn.row_factory = sqlite3.Row
    except sqlite3.Error:
        return out
    try:
        cols = {str(r[1]) for r in conn.execute("PRAGMA table_info(adaptive_candidate_markouts)")}
        if not cols:
            return out
        state_col = "candidate_state" if "candidate_state" in cols else "''"
        filled_col = "filled" if "filled" in cols else "0"
        rows = conn.execute(
            f"SELECT symbol, setup, evaluated_at, markouts_json, {state_col} AS state, {filled_col} AS filled "
            "FROM adaptive_candidate_markouts WHERE engine_id=? AND strategy_version=? AND evaluated_at>=?",
            (DAY_ENGINE, version, since),
        ).fetchall()
        results: dict[tuple[str, float], str] = {}
        with contextlib.suppress(sqlite3.Error):
            for d in conn.execute("SELECT symbol, cycle_ts, result FROM day_v2_decisions WHERE cycle_ts>=?", (since,)):
                results[(_norm_symbol(d["symbol"]), float(d["cycle_ts"]))] = str(d["result"] or "")
    except sqlite3.Error:
        return out
    finally:
        conn.close()
    agg: dict[str, dict[str, dict[str, list[float]]]] = {}
    for row in rows:
        state = str(row["state"] or "")
        if state == CANDIDATE_QUALIFIED_BLOCKED:
            state = "BLOCKED"
        elif state != CANDIDATE_NEAR_QUALIFIED:
            result = results.get((_norm_symbol(row["symbol"]), float(row["evaluated_at"])), "")
            state = "SELECTED" if (int(row["filled"] or 0) or result == "FILLED") else "REJECTED"
        try:
            marks = json.loads(row["markouts_json"] or "{}")
        except (TypeError, ValueError):
            continue
        marks = marks if isinstance(marks, dict) else {}
        per_h = agg.setdefault(state, {}).setdefault(str(row["setup"] or ""), {})
        for h in DAY_HORIZONS_MIN:
            value = _mark_at(marks, h)
            if value is not None:
                per_h.setdefault(str(h), []).append(value)
        life = marks.get("lifecycle")
        if isinstance(life, dict) and life.get("net") is not None:
            per_h.setdefault("lifecycle", []).append(float(life["net"]))
    for state, setups in agg.items():
        out["states"][state] = {
            setup: {
                h: {
                    "n": len(v),
                    "mean": round(sum(v) / len(v), 6),
                    "median": round(sorted(v)[len(v) // 2], 6),
                    "positive_rate": round(sum(1 for x in v if x > 0) / len(v), 3),
                }
                for h, v in sorted(per_h.items(), key=lambda kv: (kv[0] == "lifecycle", float(kv[0]) if kv[0] != "lifecycle" else 0.0))
            }
            for setup, per_h in sorted(setups.items())
        }
    return out


CLOSE_LINEAGE_VERSION = "CLOSE_LINEAGE_V1"
_CONTINUATION_LEARNER_TTL_SEC = 300.0
_continuation_learner_cache: dict[tuple[str, str], tuple[float, dict[str, Any]]] = {}


def _finite(value: Any) -> float | None:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def entry_lineage(
    *,
    engine: str,
    candidate_id: Any,
    opportunity_id: str,
    rank_position: Any = None,
    rank_of: Any = None,
    rank_score: Any = None,
    size_mult: Any = None,
) -> dict[str, Any]:
    """Stable entry identity stamped on the adaptive decision before the order."""
    try:
        cand = int(candidate_id) if candidate_id is not None else None
    except (TypeError, ValueError):
        cand = None
    return {
        "engine_id": str(engine or "").upper(),
        "candidate_id": cand,
        "opportunity_id": str(opportunity_id or ""),
        "rank_position": int(rank_position) if _finite(rank_position) is not None else None,
        "rank_of": int(rank_of) if _finite(rank_of) is not None else None,
        "rank_score": _finite(rank_score),
        "size_mult": _finite(size_mult),
    }


def continuation_learner(db_path: str, engine: str) -> dict[str, Any]:
    """Version of the continuation state the exit read (installed meta and authority)."""
    engine_id = str(engine or "").upper()
    key = (str(db_path), engine_id)
    hit = _continuation_learner_cache.get(key)
    now = time.time()
    if hit is not None and now - hit[0] < _CONTINUATION_LEARNER_TTL_SEC:
        return dict(hit[1])
    out: dict[str, Any] = {"economic_version": current_economic_version(engine_id), "learning_version": "", "source": "", "installed_at": ""}
    with contextlib.suppress(Exception):
        from backend.services.continuation_surface import advantage_authority, installed_aggregator

        authority = bool(advantage_authority(db_path, engine_id))
        out["authority"] = "HOLD_ADVANTAGE" if authority else "HOLD_REMAINING"
        if authority:
            out["aggregator"] = str(installed_aggregator(db_path, engine_id) or "")
    with contextlib.suppress(sqlite3.Error):
        conn = sqlite3.connect(db_path, timeout=5)
        try:
            row = conn.execute(
                "SELECT learning_version, source, updated_at FROM continuation_learning_meta WHERE engine_id=? AND economic_version=?",
                (engine_id, out["economic_version"]),
            ).fetchone()
        finally:
            conn.close()
        if row is not None:
            out.update({"learning_version": str(row[0] or ""), "source": str(row[1] or ""), "installed_at": str(row[2] or "")})
    _continuation_learner_cache[key] = (now, dict(out))
    return out


def continuation_snapshot(db_path: str, engine: str, *, mark_net: Any, terminal_net: Any, action: str, reason: str, at: float | None = None) -> dict[str, Any]:
    """The latest hold-vs-exit reading of an open position, kept for its close lineage."""
    mark = _finite(mark_net)
    terminal = _finite(terminal_net)
    return {
        "learner": continuation_learner(db_path, engine),
        "at": float(at if at is not None else time.time()),
        "mark_net": mark,
        "terminal_net": terminal,
        "hold_advantage": (terminal - mark) if terminal is not None and mark is not None else None,
        "action": str(action or ""),
        "reason": str(reason or ""),
    }


def close_lineage(
    decision: dict[str, Any] | None,
    *,
    engine: str,
    symbol: str,
    position_trade_id: str,
    sell_trade_id: str,
    opportunity_id: str,
    entry_price: Any,
    exit_price: Any,
    fees_usd: Any,
    net_usd: Any,
    net_pct: Any,
    hold_seconds: Any,
    raw_exit_reason: str,
    exit_reason: str,
    entered_at: Any,
    closed_at: Any,
    continuation: dict[str, Any] | None,
    versions: dict[str, Any] | None,
) -> dict[str, Any]:
    """Entry decision, continuation reading, exit and realized result of one close, by stable ids."""
    decision = decision if isinstance(decision, dict) else {}
    engine_id = str(engine or "").upper()
    entry = decision.get("lineage") if isinstance(decision.get("lineage"), dict) else {}
    if engine_id == SCALP_ENGINE:
        edge = decision.get("executable_edge") if isinstance(decision.get("executable_edge"), dict) else {}
        econ = edge.get("economic") if isinstance(edge.get("economic"), dict) else {}
        market = econ.get("market_edge", edge.get("market_edge_pct"))
        value = econ.get("policy_value", decision.get("final_executable_edge"))
    else:
        econ = decision.get("economic") if isinstance(decision.get("economic"), dict) else {}
        market = econ.get("market_alpha")
        value = econ.get("policy_value", decision.get("expected_net"))
    entry_px, exit_px = _finite(entry_price), _finite(exit_price)
    gross = (exit_px - entry_px) / entry_px if entry_px and exit_px is not None else None
    entered = _epoch_any(entered_at)
    return {
        "lineage_version": CLOSE_LINEAGE_VERSION,
        "engine_id": engine_id,
        "symbol": str(symbol or "").upper(),
        "position_trade_id": str(position_trade_id or ""),
        "sell_trade_id": str(sell_trade_id or ""),
        "opportunity_id": str(opportunity_id or entry.get("opportunity_id") or ""),
        "entry": {
            "candidate_id": entry.get("candidate_id"),
            "economic_version": str(decision.get("economic_version") or ""),
            "adaptive_state_version": str(decision.get("adaptive_state_version") or ""),
            "setup": str(decision.get("setup") or ""),
            "regime": str(decision.get("regime") or ""),
            "market_alpha": _finite(market),
            "policy_gap": _finite(econ.get("policy_gap")),
            "policy_value": _finite(value),
            "rank_position": entry.get("rank_position"),
            "rank_of": entry.get("rank_of"),
            "rank_score": entry.get("rank_score"),
            "size_mult": _finite(entry.get("size_mult", decision.get("size_mult"))),
        },
        "continuation": dict(continuation) if isinstance(continuation, dict) else None,
        "exit": {
            "raw_reason": str(raw_exit_reason or ""),
            "reason": str(exit_reason or ""),
            "contract": exit_contract_of(engine_id, entered_at=entered, exit_reason=str(raw_exit_reason or exit_reason or "")),
            "price": exit_px,
            "closed_at": _epoch_any(closed_at),
        },
        "realized": {
            "entry_price": entry_px,
            "gross_pct": gross,
            "fees_usd": _finite(fees_usd),
            "net_usd": _finite(net_usd),
            "net_pct": _finite(net_pct),
            "hold_seconds": _finite(hold_seconds),
        },
        "versions": {k: str(v) for k, v in (versions or {}).items() if v is not None},
    }


def with_close_lineage(decision: dict[str, Any] | None, lineage: dict[str, Any]) -> dict[str, Any]:
    """The SELL row's adaptive decision: the entry decision plus its close lineage."""
    out = dict(decision) if isinstance(decision, dict) else {}
    out["close_lineage"] = lineage
    return out


def persist_trade_adaptive(conn: sqlite3.Connection, trade_id: str, decision: dict[str, Any] | None) -> None:
    if not trade_id or not decision:
        return
    cols = {str(r[1]) for r in conn.execute("PRAGMA table_info(paper_trades)")}
    if "adaptive_decision_json" not in cols:
        conn.execute("ALTER TABLE paper_trades ADD COLUMN adaptive_decision_json TEXT DEFAULT ''")
    conn.execute(
        "UPDATE paper_trades SET adaptive_decision_json=? WHERE trade_id=?",
        (json.dumps(decision, separators=(",", ":"), default=str), trade_id),
    )


__all__ = [
    "ADAPTIVE_HALF_LIFE_DAYS",
    "ADAPTIVE_STATE_VERSION",
    "CLOSE_LINEAGE_VERSION",
    "DAY_HORIZONS_MIN",
    "SCALP_HORIZONS_SEC",
    "SCALP_TICK_HORIZONS_SEC",
    "abstention_report",
    "adaptive_state_report",
    "calibration_report",
    "close_learning_net_pct",
    "close_lineage",
    "continuation_learner",
    "continuation_ratio",
    "continuation_snapshot",
    "current_economic_version",
    "day_candidate_markout_report",
    "day_decision",
    "day_net_expectancy",
    "day_size_mult",
    "entry_lineage",
    "estimate",
    "learn_claim_label",
    "learn_from_close",
    "learn_micro_weight",
    "link_candidate_fill",
    "mark_candidate_filled",
    "market_regime_tag",
    "micro_edge_tilt",
    "micro_weight",
    "observe",
    "ohlcv_quote",
    "persist_trade_adaptive",
    "policy_gap",
    "record_candidate",
    "record_policy_outcome",
    "resolve_markouts",
    "scalp_claim_calibration",
    "scalp_decision",
    "scalp_expected_gross",
    "scalp_geometry_setup",
    "scalp_learned_setup",
    "seed_day_trade_net",
    "update_linear_model",
    "with_close_lineage",
]
