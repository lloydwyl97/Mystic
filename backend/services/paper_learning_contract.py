"""Shared identifiers and canonical identity helpers for execution and forward learning."""

from __future__ import annotations

import hashlib
from datetime import datetime, timezone

from backend.services.verified_alpha_signals import (
    DAY_PAPER_BTC_SETUP,
    DAY_VERIFIED_LEAD_LAG_SETUP,
    SCALP_PAPER_BTC_SETUP,
    SCALP_VERIFIED_CAPITULATION_SETUP,
    SCALP_VERIFIED_LEAD_LAG_SETUP,
)

RESEARCH_MODEL_VERSION = "research_ridge_continuous_v1"
FORECAST_SPEC = "next_closed_minute_ohlcv_posterior_v2"
PAPER_POSTERIOR = "VERIFIED_FORWARD_PAPER_EXECUTION"
BROKER_OUTCOME_POSTERIOR = "BROKER_OUTCOME_LEARNING"
COUNTERFACTUAL_POSTERIOR = "COUNTERFACTUAL_EVALUATION"

FORECAST_SCHEMA = """
CREATE TABLE IF NOT EXISTS adaptive_predecision (
    specification TEXT NOT NULL, strategy TEXT NOT NULL, symbol TEXT NOT NULL,
    decision_at INTEGER NOT NULL, features_closed_at INTEGER NOT NULL,
    calculated_at REAL NOT NULL, observed_committed_at REAL,
    features_json TEXT NOT NULL, estimate REAL, model_json TEXT,
    training_ids_json TEXT NOT NULL, model_digest TEXT,
    PRIMARY KEY (specification, strategy, symbol, decision_at)
);
"""
BTC_PAPER_SERIES = {DAY_PAPER_BTC_SETUP: "DAY_BTC_IMPULSE", SCALP_PAPER_BTC_SETUP: "SCALP_BTC_CAP"}
BTC_PAPER_ENGINES = {"DAY_BTC_IMPULSE": "DAY_V2", "SCALP_BTC_CAP": "SCALP_V2"}
PAPER_SERIES = {
    DAY_VERIFIED_LEAD_LAG_SETUP: "DAY",
    "HTF_TREND_PULLBACK": "HTF_TREND_PULLBACK",
    "BREAKOUT_CONTINUATION": "BREAKOUT_CONTINUATION",
    "RANGE_BOUNCE": "RANGE_BOUNCE",
    "VWAP_REVERSION": "VWAP_REVERSION",
    "EXHAUSTION_MR": "EXHAUSTION_MR",
    "EARLY_TREND_CONTINUATION": "EARLY_TREND_CONTINUATION",
    "STRUCTURED_PULLBACK_RECLAIM": "STRUCTURED_PULLBACK_RECLAIM",
    SCALP_VERIFIED_LEAD_LAG_SETUP: "SCALP_LAG",
    SCALP_VERIFIED_CAPITULATION_SETUP: "SCALP_CAP",
    **BTC_PAPER_SERIES,
}

# Apply the same existing protective exit contracts, without assigning a
# verified strategy ID to the BTC trial in positions, trades, or learning.
BTC_PAPER_EXIT_SETUP = {
    DAY_PAPER_BTC_SETUP: DAY_VERIFIED_LEAD_LAG_SETUP,
    SCALP_PAPER_BTC_SETUP: SCALP_VERIFIED_CAPITULATION_SETUP,
}

VENUE_STEP_SIZES: dict[str, float] = {
    "BTC": 1e-5,
    "ETH": 1e-4,
    "SOL": 1e-3,
    "XRP": 0.1,
}

MTF_CONTEXT_FEATURES: tuple[str, ...] = (
    "rs_1h",
    "rs_4h",
    "rs_24h",
    "htf_trend_score",
    "eff_4h",
    "broad_sell_centered",
    "wick_absorption",
    "vol_compression",
)
MTF_CONTEXT_SCALES: tuple[float, ...] = (0.015, 0.03, 0.06, 0.40, 0.35, 0.25, 0.25, 0.35)


def base_asset(symbol: str | None) -> str:
    return str(symbol or "").strip().upper().replace("/", "").replace("-", "").removesuffix("USDT")


def venue_step_size(symbol: str | None) -> float:
    return float(VENUE_STEP_SIZES.get(base_asset(symbol), 0.0))


def canonical_prediction_id(
    strategy: str,
    symbol: str,
    decision_epoch: int | float,
    *,
    model_version: str = RESEARCH_MODEL_VERSION,
) -> str:
    """Deterministic pre-decision/decision identity matching ``prospective_ledger.prediction_id``."""
    base = base_asset(symbol)
    decision_iso = datetime.fromtimestamp(float(decision_epoch), tz=timezone.utc).isoformat()
    raw = f"{model_version}|{strategy}|{base}|{decision_iso}".encode()
    return hashlib.sha256(raw).hexdigest()[:32]
