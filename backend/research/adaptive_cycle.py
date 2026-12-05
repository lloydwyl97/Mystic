"""Chronological research feedback loop. Nothing in this module can submit an order."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import time
from collections import Counter, defaultdict
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote

import numpy as np

from backend.research.incremental_posterior import MODEL, Posterior
from backend.research.prospective_collector import SETUP_TO_STRATEGY, STRATEGY_FIXED_FORECAST, _parse_epoch
from backend.research.prospective_ledger import FROZEN_SPEC, assert_research_path
from backend.services.paper_learning_contract import venue_step_size

ENGINE = {"DAY": "DAY_V2", "SCALP_LAG": "SCALP_V2", "SCALP_CAP": "SCALP_V2"}
SYMBOLS = {"BTC", "ETH", "SOL", "XRP"}
BASE = tuple(FROZEN_SPEC["features"])
BASE_SCALES = (0.01, 0.01, 0.03, 0.01, 0.01, 0.03, 0.01, 0.0001, 2.0, 0.002, 0.005, 0.01, 0.01)
FLOW = (
    "trade_flow_imbalance_1m",
    "window_5m_trade_flow_imbalance",
    "whale_ntl_share_1m",
)
ARMS = ("ohlcv", "ohlcv_on_flow_population", "ohlcv_plus_finalized_flow")
SPEC = json.dumps(
    {
        "revision": 4,
        "base": BASE,
        "flow": FLOW,
        "arms": ARMS,
        "target": "broker_confirmed_booked_net_per_sold_cost_basis",
        "learner": MODEL,
        "feature_scales": BASE_SCALES,
        "ridge_lambda": FROZEN_SPEC["ridge_lambda"],
    },
    sort_keys=True,
)
VERSION = hashlib.sha256(SPEC.encode()).hexdigest()[:16]

SCHEMA = """
CREATE TABLE IF NOT EXISTS adaptive_registry (
    version TEXT PRIMARY KEY, specification TEXT NOT NULL, registered_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS adaptive_forecasts (
    version TEXT NOT NULL, prediction_id TEXT NOT NULL, arm TEXT NOT NULL,
    cohort TEXT NOT NULL, cutoff REAL NOT NULL, generated_at REAL NOT NULL,
    estimate REAL NOT NULL, training_ids_json TEXT NOT NULL, parameters_json TEXT NOT NULL,
    evidence_digest TEXT NOT NULL,
    PRIMARY KEY (version, prediction_id, arm, cohort, evidence_digest)
);
CREATE TABLE IF NOT EXISTS adaptive_cycles (
    id INTEGER PRIMARY KEY, version TEXT NOT NULL, observed_at REAL NOT NULL,
    evidence_digest TEXT NOT NULL, results_json TEXT NOT NULL,
    UNIQUE(version, evidence_digest)
);
CREATE TABLE IF NOT EXISTS adaptive_attributions (
    cycle_id INTEGER NOT NULL REFERENCES adaptive_cycles(id),
    prediction_id TEXT NOT NULL, status TEXT NOT NULL, buy_ids_json TEXT NOT NULL,
    broker_outcome_json TEXT,
    PRIMARY KEY (cycle_id, prediction_id)
);
"""


def _read_only(path: str | Path) -> sqlite3.Connection:
    conn = sqlite3.connect(f"file:{quote(str(Path(path).resolve()), safe='/')}?mode=ro", uri=True, timeout=5)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA query_only=ON")
    return conn


def _symbol(value: str | None) -> str:
    return str(value or "").upper().replace("/", "").replace("-", "").removesuffix("USDT")


def _client_id(value: str | None) -> str:
    value = str(value or "")
    if len(value) == 34 and value[-2:] in ("-i", "-g") and all(c in "0123456789abcdef" for c in value[:32]):
        return value[:32]
    return value


def _json(raw: str | None) -> dict:
    try:
        val = json.loads(raw or "{}")
    except (ValueError, TypeError):
        return {}
    return val if isinstance(val, dict) else {}


def _digest(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


@dataclass(frozen=True)
class Outcome:
    buy_id: str
    close_orders: tuple[str, ...]
    submit: float
    filled: float
    ready: float
    net_usd: float
    cost_basis: float
    residual_conversion_ref: str | None = None

    @property
    def net(self) -> float:
        return self.net_usd / self.cost_basis


def _venue_conversions(conn):
    """Require a lot allocation and a coherent, non-overallocated venue conversion."""
    groups = defaultdict(list)
    for r in conn.execute("""
        SELECT * FROM external_balance_events WHERE event_class='EXTERNAL_BALANCE_CONVERSION' AND venue_ref<>''
    """):
        groups[r["venue_ref"], r["asset"]].append(r)
    allocations = defaultdict(list)
    for (ref, asset), rows in groups.items():
        evidence = [_json(r["venue_evidence_json"]) for r in rows]
        if any(e != evidence[0] for e in evidence):
            continue
        proof = evidence[0]
        try:
            amount = float(proof["amount"])
            venue_time = float(proof["operate_time_ms"]) / 1000
        except (KeyError, TypeError, ValueError):
            continue
        times = [_parse_epoch(r["detected_at"]) for r in rows]
        if (
            proof.get("tran_id") != ref
            or proof.get("from_asset") != asset
            or proof.get("to_asset") != "USDT"
            or not np.isfinite(amount)
            or not np.isfinite(venue_time)
            or not 0 < venue_time <= min(times)
            or any(not 0 < r["quantity"] <= amount or _parse_epoch(r["venue_time_utc"]) != venue_time for r in rows)
            or sum(r["quantity"] for r in rows) > amount + 1e-10
            or len({r["source_trade_id"] for r in rows}) != len(rows)
        ):
            continue
        for r, available in zip(rows, times, strict=True):
            if _symbol(r["symbol"]) == asset:
                allocations[r["source_trade_id"], r["engine_id"], asset].append((r["quantity"], venue_time, available, ref))
    return {key: items[0] for key, items in allocations.items() if len(items) == 1}


def _broker_records(conn: sqlite3.Connection) -> tuple[list[dict], dict[str, Outcome]]:
    """Venue fills establish the lot; the close writer supplies booked net and availability."""
    tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    if not {"live_exchange_fills", "strategy_order_intents", "paper_trades", "trade_learning_outcomes"} <= tables:
        return [], {}
    archived_dust = (
        {r["source_trade_id"]: (r["quantity"], _parse_epoch(r["created_at"])) for r in conn.execute("SELECT source_trade_id, quantity, created_at FROM engine_strategy_dust")}
        if "engine_strategy_dust" in tables
        else {}
    )
    conversions = _venue_conversions(conn) if "external_balance_events" in tables else {}
    active_open_ids: set[str] = set()
    if "portfolio_engine_positions" in tables:
        pos_cols = {r[1] for r in conn.execute("PRAGMA table_info(portfolio_engine_positions)")}
        if {"trade_id", "quantity", "dust_detected_at", "last_updated"} <= pos_cols:
            for r in conn.execute("SELECT trade_id, quantity, dust_detected_at, last_updated FROM portfolio_engine_positions WHERE status='DUST_PENDING'"):
                archived_dust.setdefault(r["trade_id"], (r["quantity"], _parse_epoch(r["dust_detected_at"] or r["last_updated"])))
        if {"trade_id", "status", "quantity"} <= pos_cols:
            active_open_ids = {
                str(r["trade_id"]) for r in conn.execute("SELECT trade_id FROM portfolio_engine_positions WHERE COALESCE(status,'ACTIVE')<>'DUST_PENDING' AND COALESCE(quantity,0)>0") if r["trade_id"]
            }
    buys = [
        dict(row)
        for row in conn.execute("""
            SELECT DISTINCT f.mystic_trade_id AS buy_id, f.symbol, f.decision_id,
                   f.intent_id, f.exchange_order_id, f.client_order_id,
                   p.entry_bar_timestamp, p.quantity AS booked_quantity, i.engine_id, i.setup,
                   f.event_ts_submitted, f.event_ts_exchange
            FROM live_exchange_fills f
            JOIN strategy_order_intents i ON i.trade_id=f.mystic_trade_id AND i.side='BUY'
                 AND (i.client_order_id=f.client_order_id OR (
                      length(i.client_order_id)=32
                      AND f.client_order_id IN (i.client_order_id||'-i',i.client_order_id||'-g')))
            JOIN paper_trades p ON p.trade_id=f.mystic_trade_id AND p.side='BUY'
                 AND lower(p.mode)='live' AND p.engine_id=i.engine_id
            WHERE f.side='BUY' AND f.executed_qty>0
        """)
        if row["setup"] in SETUP_TO_STRATEGY
    ]
    if "day_v2_opportunity_state" in tables:
        consumed = defaultdict(set)
        for r in conn.execute("SELECT trade_id, opportunity_id, symbol, setup FROM day_v2_opportunity_state WHERE consumed=1 AND trade_id<>''"):
            consumed[r["trade_id"], _symbol(r["symbol"]), r["setup"]].add(r["opportunity_id"])
        for buy in buys:
            ids = consumed[buy["buy_id"], _symbol(buy["symbol"]), buy["setup"]]
            if len(ids) == 1:
                buy["consumed_opportunity"] = next(iter(ids))
    exits = defaultdict(list)
    for row in conn.execute("""
        SELECT DISTINCT f.mystic_trade_id AS buy_id, f.symbol, f.exchange_order_id,
               f.event_ts_exchange, f.event_ts_recorded, l.engine_id, l.setup, l.written_at_utc,
               l.exit_timestamp, l.net_profit_usd, l.quantity, l.entry_price,
               f.executed_qty, l.dust_remaining_qty
        FROM live_exchange_fills f
        JOIN trade_learning_outcomes l ON l.event_key='live-close:' || f.exchange_order_id
        WHERE f.side='SELL' AND f.executed_qty>0 AND lower(l.mode)='live'
          AND l.realized_profit_unknown=0 AND l.manual_sell_flag=0
          AND l.net_profit_usd IS NOT NULL AND l.quantity>0 AND l.entry_price>0
          AND replace(replace(upper(l.symbol),'/',''),'-','') =
              replace(replace(upper(f.symbol),'/',''),'-','')
    """):
        exits[row["buy_id"]].append(row)
    outcomes = {}
    buy_counts = Counter(buy["buy_id"] for buy in buys)
    for buy in buys:
        if buy_counts[buy["buy_id"]] != 1:
            continue
        own = [r for r in exits[buy["buy_id"]] if r["engine_id"] == buy["engine_id"] and r["setup"] == buy["setup"]]
        orders = tuple(sorted(str(r["exchange_order_id"]) for r in own))
        if not orders or len(set(orders)) != len(orders):
            continue
        # A partial execution is not a closed-lot label. Only accounted-for
        # quantity (including explicitly written dust) can close the label.
        if buy["booked_quantity"] is None or any(not np.isclose(r["quantity"], r["executed_qty"], rtol=1e-8, atol=1e-12) for r in own):
            continue
        sold = sum(r["quantity"] for r in own)
        dust = max(r["dust_remaining_qty"] or 0 for r in own)
        dust_ready = 0.0
        conversion_ref = None
        if not dust and not np.isclose(sold, buy["booked_quantity"], rtol=1e-8, atol=1e-12):
            dust, dust_ready = archived_dust.get(buy["buy_id"], (0, 0.0))
            if not dust_ready:
                conversion = conversions.get((buy["buy_id"], buy["engine_id"], _symbol(buy["symbol"])))
                if conversion:
                    dust, event_time, dust_ready, conversion_ref = conversion
                    if event_time < max(_parse_epoch(r["event_ts_exchange"]) for r in own):
                        continue
                else:
                    rem_sub = float(buy["booked_quantity"]) - float(sold)
                    step_sz = venue_step_size(buy["symbol"])
                    if step_sz > 0.0 and 0.0 < rem_sub <= step_sz * 1.000001 and buy["buy_id"] not in active_open_ids:
                        dust = rem_sub
                        dust_ready = max(_parse_epoch(r["event_ts_exchange"]) for r in own)
                        conversion_ref = "VENUE_SUB_STEP_FEE_RESIDUAL"
                    else:
                        continue
        if not np.isclose(sold + dust, buy["booked_quantity"], rtol=1e-8, atol=1e-12):
            continue
        submit, filled = (_parse_epoch(buy[k]) for k in ("event_ts_submitted", "event_ts_exchange"))
        clocks = [_parse_epoch(r[k]) for r in own for k in ("event_ts_exchange", "event_ts_recorded", "written_at_utc", "exit_timestamp")]
        if not filled > 0 or submit > filled or min(clocks) <= 0 or min(_parse_epoch(r["event_ts_exchange"]) for r in own) < filled:
            continue
        # A conversion proves no residual still belongs to the lot. Its proceeds
        # are external; the training target remains booked net / sold cost basis.
        outcomes[buy["buy_id"]] = Outcome(
            buy["buy_id"],
            orders,
            submit,
            filled,
            max(*clocks, dust_ready),
            sum(r["net_profit_usd"] for r in own),
            sum(r["quantity"] * r["entry_price"] for r in own),
            conversion_ref,
        )
    return buys, outcomes


def _attribute(row: dict, buys: list[dict], events: tuple[dict, ...] = ()) -> set[str]:
    """No nearest-fill matching. Weak decision IDs must also match the actual signal bar."""
    decision = _parse_epoch(row["decision_time_utc"])
    matches = set()
    for buy in buys:
        if buy["engine_id"] != ENGINE[row["strategy"]] or SETUP_TO_STRATEGY[buy["setup"]] != row["strategy"] or _symbol(buy["symbol"]) != _symbol(row["symbol"]):
            continue
        sub = _parse_epoch(buy["event_ts_submitted"])
        if not 0 < decision <= (sub or _parse_epoch(buy["event_ts_exchange"])):
            continue
        explicit = (
            (str(row["exchange_order_id"] or ""), str(buy["exchange_order_id"] or "")),
            (_client_id(row["client_order_id"]), _client_id(buy["client_order_id"])),
        )
        exact_order = any(a and a == b for a, b in explicit)
        decision_id = row["original_decision_id"]
        # DAY persists the signal open in entry_bar_timestamp. SCALP's reused
        # IDs require a corroborating order identity (the submission is not the signal bar).
        exact_bar = _parse_epoch(buy["entry_bar_timestamp"]) == decision - 60
        decision_matches = bool(decision_id and decision_id == buy["decision_id"])
        canonical_id_match = bool(
            decision_matches
            and row.get("prediction_id")
            and decision_id == row.get("prediction_id")
            and len(str(decision_id)) == 32
            and (sub or _parse_epoch(buy["event_ts_exchange"])) <= decision + 60
        )
        # A conflicting explicit order cannot be overridden by a weaker match.
        has_order = any(a for a, _ in explicit)
        staged_order = False
        durable_day_lot = False
        for event in events:
            exchange = str(event["exchange_order_id"] or "")
            lot = event["mystic_trade_id"]
            client = _client_id(event["client_order_id"])
            if (exchange and exchange != explicit[0][1]) or (lot and lot != buy["buy_id"]):
                continue
            staged_order |= bool(lot or exchange or (client and client == explicit[1][1]))
            # Legacy DAY diagnostics logged a caller-generated UUID before FIFO
            # allocated the venue client ID. Require independently consumed lot,
            # exact persisted signal bar and exact filled event to bypass it.
            opportunity = buy.get("consumed_opportunity")
            durable_day_lot |= bool(
                row["strategy"] == "DAY"
                and exact_bar
                and lot == buy["buy_id"]
                and opportunity
                and opportunity == row.get("opportunity_id") == event.get("opportunity_id")
                and (not explicit[0][0] or explicit[0][0] == explicit[0][1])
            )
        if (
            (exact_order and all(not a or not b or a == b for a, b in explicit))
            or durable_day_lot
            or (not has_order and (staged_order or canonical_id_match or (exact_bar and (decision_matches or row["strategy"] == "DAY"))))
        ):
            matches.add(buy["buy_id"])
    return matches


def _vector(row: dict, arm: str) -> tuple[float, ...] | None:
    meta = _json(row["features_json"])
    snap = (meta.get("spool_decision_snapshot") or {}).get("input_snapshot") or {}
    vals = snap.get("frozen_features") or {}
    emitted = _parse_epoch(row["event_emitted_at_utc"])
    if not 0 < emitted <= _parse_epoch(row["submitted_at_utc"]):
        return None
    try:
        x = tuple(float(vals[key]) for key in BASE)
        if arm != "ohlcv":
            context = meta.get("derivatives_context") or {}
            for name in ("btc_ws_continuous_flow", "follower_ws_continuous_flow"):
                flow = context.get(name) or {}
                if flow.get("availability") != "VERIFIED_FINALIZED_BEFORE_DECISION" or not 0 < _parse_epoch(flow.get("first_finalized_available_at_utc")) <= _parse_epoch(row["decision_time_utc"]):
                    return None
                x += tuple(float(flow[key]) for key in FLOW)
    except (KeyError, TypeError, ValueError):
        return None
    if not np.isfinite(x).all():
        return None
    return x[: len(BASE)] if arm == "ohlcv_on_flow_population" else x


def _learner(strategy: str, dimensions: int = len(BASE)) -> Posterior:
    scales = BASE_SCALES + (1.0,) * (dimensions - len(BASE))
    return Posterior(STRATEGY_FIXED_FORECAST[strategy], scales, float(FROZEN_SPEC["ridge_lambda"]), float(FROZEN_SPEC["training_cost_bps"]) / 1e4)


def _metrics(records: list[tuple[float, float, float, float]]) -> dict:
    if not records:
        return {"n": 0}
    array = np.asarray(records)
    actual, learned, fixed, frozen = array.T
    return {
        "n": len(actual),
        "learned_mae_bps": float(np.mean(np.abs(learned - actual)) * 1e4),
        "fixed_mae_bps": float(np.mean(np.abs(fixed - actual)) * 1e4),
        "frozen_mae_bps": float(np.mean(np.abs(frozen - actual)) * 1e4),
    }


def run_adaptive_cycle(trading_path: str | Path, ledger_path: str | Path, state_path: str | Path, *, now: float | None = None) -> dict:
    """Read both sources and transactionally persist research-only forecasts and comparisons."""
    observation_time = time.time() if now is None else now
    state = assert_research_path(Path(state_path))
    if state == Path(ledger_path).resolve() or state == Path(trading_path).resolve() or (state.exists() and any(Path(p).exists() and state.samefile(p) for p in (ledger_path, trading_path))):
        raise ValueError("adaptive state must not alias an input database")
    with closing(_read_only(ledger_path)) as ledger, closing(_read_only(trading_path)) as broker:
        broker.execute("BEGIN")
        ledger.execute("BEGIN")
        rows = [
            dict(r)
            for r in ledger.execute("""
                SELECT e.*, p.features_json, p.fixed_forecast
                FROM effective_research_predictions e
                JOIN research_predictions p ON p.prediction_id=e.prediction_id
                WHERE p.authority='DIAGNOSTIC_ONLY'
                ORDER BY e.decision_time_utc, e.prediction_id
            """)
            if r["strategy"] in ENGINE and _symbol(r["symbol"]) in SYMBOLS and 0 < _parse_epoch(r["submitted_at_utc"]) <= observation_time
        ]
        buys, broker_outcomes = _broker_records(broker)
        staged = defaultdict(list)
        if ledger.execute("SELECT 1 FROM sqlite_master WHERE name='staged_spool_order_events'").fetchone():
            for event in ledger.execute("SELECT * FROM staged_spool_order_events"):
                if event["setup"] in SETUP_TO_STRATEGY and event["disposition"] == "ORDER_FILLED" and 0 < _parse_epoch(event["staged_at_utc"]) <= observation_time:
                    staged[SETUP_TO_STRATEGY[event["setup"]], _symbol(event["base_sym"]), event["decision_epoch"]].append(dict(event))

    buy_index = defaultdict(list)
    for buy in buys:
        buy_index[SETUP_TO_STRATEGY[buy["setup"]], _symbol(buy["symbol"])].append(buy)
    matches = {}
    attribution_ready = {}
    for r in rows:
        pid = r["prediction_id"]
        key = r["strategy"], _symbol(r["symbol"])
        choices = [] if r.get("is_invalidated_live_claim") else buy_index[key]
        direct = _attribute(r, choices)
        events = tuple(staged[(*key, _parse_epoch(r["decision_time_utc"]))])
        matches[pid] = direct | _attribute(r, choices, events)
        if direct:
            attribution_ready[pid] = _parse_epoch(r["submitted_at_utc"])
        else:
            attribution_ready[pid] = min((_parse_epoch(e["staged_at_utc"]) for e in events if _attribute(r, choices, (e,))), default=0.0)
    owners = Counter(buy_id for ids in matches.values() for buy_id in ids)
    outcomes = {pid: broker_outcomes.get(next(iter(ids))) for pid, ids in matches.items() if len(ids) == 1 and owners[next(iter(ids))] == 1}
    outcomes = {pid: o for pid, o in outcomes.items() if o is not None and o.ready <= observation_time}
    fingerprint = _digest([rows, sorted((pid, vars(o)) for pid, o in outcomes.items()), sorted((pid, sorted(ids), attribution_ready[pid]) for pid, ids in matches.items())])

    state.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(state, timeout=5)) as store:
        store.executescript(SCHEMA)
        with store:
            # Serialize the evidence check and all forecasts for this cycle.
            store.execute("INSERT OR IGNORE INTO adaptive_registry VALUES (?, ?, ?)", (VERSION, SPEC, observation_time))
            prior = store.execute("SELECT results_json FROM adaptive_cycles WHERE version=? AND evidence_digest=?", (VERSION, fingerprint)).fetchone()
            if prior:
                return json.loads(prior[0]) | {"unchanged": True}
            result = {
                "authority": "DIAGNOSTIC_ONLY",
                "DAY_V2": {},
                "SCALP_V2": {},
                "validated_portfolio_profit_improvement": None,
                "counterfactual_status": "NO_EXECUTABLE_ALTERNATE_FILLS_PROVEN",
            }
            close_counts = Counter(order for o in outcomes.values() for order in o.close_orders)
            outcomes = {pid: o for pid, o in outcomes.items() if all(close_counts[order] == 1 for order in o.close_orders)}
            authoritative_lots = {o.buy_id: pid for pid, o in outcomes.items()}
            for strategy, engine in ENGINE.items():
                cohort = [r for r in rows if r["strategy"] == strategy]
                by_id = {r["prediction_id"]: r for r in cohort}
                actual = {pid: outcomes[pid] for pid in by_id if pid in outcomes}
                stats = result[engine][strategy] = {
                    "broker_labels": len(actual),
                    "broker_booked_net_usd": round(sum(o.net_usd for o in actual.values()), 8),
                    "broker_label_count_with_frozen_inputs": sum(_vector(by_id[pid], "ohlcv") is not None for pid in actual),
                    "broker_label_count_with_finalized_flow": sum(_vector(by_id[pid], "ohlcv_plus_finalized_flow") is not None for pid in actual),
                    "fixed_book_reused_for_prediction_comparison": True,
                    "unfunded_paths_not_used": sum(r["effective_resolved_provenance"] == "UNFUNDED_COUNTERFACTUAL" for r in cohort),
                    "unverified_live_attributions": sum(r["effective_resolved_provenance"] == "LIVE_EXECUTED" and r["prediction_id"] not in actual for r in cohort),
                    "unresolved_or_ambiguous_prediction_ids": [
                        r["prediction_id"] for r in cohort if r["prediction_id"] not in actual and (matches[r["prediction_id"]] or r["effective_resolved_provenance"] == "LIVE_EXECUTED")
                    ],
                    "predictions": {},
                }
                paired = defaultdict(dict)
                pair_arms = ARMS[1:]
                for arm in ARMS:
                    vectors = {r["prediction_id"]: _vector(r, arm) for r in cohort}
                    evals: dict[str, list] = {"historical_reconstruction": [], "forward_pre_order": []}
                    for r in cohort:
                        pid = r["prediction_id"]
                        x = vectors[pid]
                        if x is None:
                            continue
                        decision = _parse_epoch(r["decision_time_utc"])
                        submit_feature = _parse_epoch(r["submitted_at_utc"])
                        for timing, cutoff in (("historical_reconstruction", decision), ("forward", observation_time)):
                            o = actual.get(pid)
                            fixed, frozen = r["fixed_forecast"], r["predicted_net"]
                            if timing == "historical_reconstruction" and (o is None or fixed is None or frozen is None or _parse_epoch(r["event_emitted_at_utc"]) > (o.submit or o.filled)):
                                continue
                            if timing == "forward":
                                previous = store.execute(
                                    """SELECT generated_at, estimate FROM adaptive_forecasts
                                       WHERE version=? AND prediction_id=? AND arm=? AND cohort='forward'""",
                                    (VERSION, pid, arm),
                                ).fetchone()
                                if previous:
                                    if o and fixed is not None and frozen is not None and submit_feature <= previous[0] < o.submit:
                                        record = (o.net, previous[1], fixed, frozen)
                                        evals["forward_pre_order"].append(record)
                                        if arm in pair_arms:
                                            paired["forward_pre_order", pid][arm] = record
                                    continue
                                if r["outcome_status"] != "PENDING" or matches[pid] or not decision <= submit_feature <= observation_time:
                                    continue
                            train = [
                                (other, vectors[other], label.net)
                                for other, label in actual.items()
                                if other != pid
                                and max(label.ready, attribution_ready[other], _parse_epoch(by_id[other]["submitted_at_utc"])) < min(cutoff, decision)
                                and 0 < _parse_epoch(by_id[other]["event_emitted_at_utc"]) <= (label.submit or label.filled)
                                and vectors[other] is not None
                            ]
                            if not train:
                                continue
                            digest = _digest([x, train])
                            saved = store.execute(
                                """SELECT estimate FROM adaptive_forecasts WHERE version=? AND prediction_id=?
                                   AND arm=? AND cohort=? AND evidence_digest=?""",
                                (VERSION, pid, arm, timing, digest),
                            ).fetchone()
                            if saved:
                                estimate = saved[0]
                            else:
                                learner = _learner(strategy, len(x))
                                for _, vector, net in train:
                                    learner.update(vector, net)
                                estimate, params = learner.predict(x)
                                store.execute(
                                    "INSERT INTO adaptive_forecasts VALUES (?,?,?,?,?,?,?,?,?,?)",
                                    (VERSION, pid, arm, timing, cutoff, time.time() if now is None else now, estimate, json.dumps([t[0] for t in train]), json.dumps(params), digest),
                                )
                            if timing == "historical_reconstruction" and o is not None:
                                record = (o.net, estimate, fixed, frozen)
                                evals[timing].append(record)
                                if arm in pair_arms:
                                    paired[timing, pid][arm] = record
                    stats["predictions"][arm] = {name: _metrics(records) for name, records in evals.items()}
                stats["paired_feature_comparison"] = {
                    timing: {arm: _metrics([arms[arm] for (t, _), arms in paired.items() if t == timing and len(arms) == 2]) for arm in pair_arms}
                    for timing in ("historical_reconstruction", "forward_pre_order")
                }
            cycle = store.execute("INSERT INTO adaptive_cycles(version,observed_at,evidence_digest,results_json) VALUES (?,?,?,?)", (VERSION, observation_time, fingerprint, json.dumps(result)))
            for r in rows:
                pid = r["prediction_id"]
                ids = matches[pid]
                outcome = outcomes.get(pid)
                if outcome:
                    status = "BROKER_RECONCILED"
                elif not ids:
                    if r["effective_resolved_provenance"] != "LIVE_EXECUTED":
                        continue
                    if authoritative_lots.get(r.get("effective_resolved_buy_trade_id")):
                        status = "SUPERSEDED_BY_BROKER_IDENTITY"
                    else:
                        status = "NO_BROKER_ID"
                elif len(ids) != 1 or any(owners[buy_id] > 1 for buy_id in ids):
                    status = "AMBIGUOUS"
                else:
                    status = "AWAITING_VERIFIED_CLOSE"
                store.execute(
                    "INSERT INTO adaptive_attributions VALUES (?,?,?,?,?)",
                    (cycle.lastrowid, pid, status, json.dumps(sorted(ids)), json.dumps(vars(outcome)) if outcome else None),
                )
    return result | {"unchanged": False}
