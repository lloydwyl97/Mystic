"""Shared identifiers for the paper executor and its forward learner."""

from backend.services.verified_alpha_signals import (
    DAY_PAPER_BTC_SETUP,
    DAY_VERIFIED_LEAD_LAG_SETUP,
    SCALP_PAPER_BTC_SETUP,
    SCALP_VERIFIED_CAPITULATION_SETUP,
    SCALP_VERIFIED_LEAD_LAG_SETUP,
)

FORECAST_SPEC = "next_closed_minute_ohlcv_posterior_v2"
PAPER_POSTERIOR = "VERIFIED_FORWARD_PAPER_EXECUTION"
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
