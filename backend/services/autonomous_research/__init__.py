"""Autonomous Strategy Discovery, Evolution, Purged Validation, Regime Intelligence & Counterfactual Learning.

Strictly deterministic, causal, long-only spot crypto research and adaptive intelligence integrated into
Mystic's permanent PAPER-ONLY `VerifiedPaper` (`DAY_V2` and `SCALP_V2`) architecture.
"""

from backend.services.autonomous_research.cost_and_validation import (
    CostAssumptions,
    EconomicScorecard,
    MarketBars,
    PurgedSplit,
    evaluate_candidate_purged,
    load_aligned_market_bars,
    purged_chronological_split,
)
from backend.services.autonomous_research.counterfactual_learning import (
    get_counterfactual_forecast_adjustment,
    record_bar_hold_observation,
    resolve_verified_paper_counterfactuals,
)
from backend.services.autonomous_research.discovery_and_evolution import (
    AutonomousResearchDesk,
    evaluate_active_autonomous_signals,
    get_autonomous_research_status,
    get_promoted_strategy_prior,
    is_autonomous_setup,
    run_autonomous_research_cycle,
)
from backend.services.autonomous_research.dsl import (
    CausalEvaluator,
    ExprValidationError,
    StrategyCandidateSpec,
    max_expr_lookback,
    parse_safe_expr,
)
from backend.services.autonomous_research.regime_intelligence import (
    RegimeSnapshot,
    analyze_research_brief_causal,
    classify_causal_regime,
    compute_regime_continuation_adjustment,
    compute_regime_entry_adjustment,
)

__all__ = [
    "AutonomousResearchDesk",
    "CausalEvaluator",
    "CostAssumptions",
    "EconomicScorecard",
    "ExprValidationError",
    "MarketBars",
    "PurgedSplit",
    "RegimeSnapshot",
    "StrategyCandidateSpec",
    "analyze_research_brief_causal",
    "classify_causal_regime",
    "compute_regime_continuation_adjustment",
    "compute_regime_entry_adjustment",
    "evaluate_active_autonomous_signals",
    "evaluate_candidate_purged",
    "get_autonomous_research_status",
    "get_counterfactual_forecast_adjustment",
    "get_promoted_strategy_prior",
    "is_autonomous_setup",
    "load_aligned_market_bars",
    "max_expr_lookback",
    "parse_safe_expr",
    "purged_chronological_split",
    "record_bar_hold_observation",
    "resolve_verified_paper_counterfactuals",
    "run_autonomous_research_cycle",
]
