# Mystic Repository-Level Agent & Cursor Instructions

## Permanent Adaptive Paper Trading Directive (Effective December 6, 2026)

1. **No Shadow Modes or Automatic Shadow Fallbacks**:
   - Never introduce shadow modes, `SHADOW_ONLY` authority, automatic shadow fallback mechanisms, or equivalent restrictions under different names.
   - Never gate adaptive intelligence behind observation-only periods, minimum sample-count waiting periods, or silent fallback-to-structural switches.

2. **Active Adaptive Paper Authority (`ACTIVE_PAPER`)**:
   - Adaptive intelligence must actively participate in actual paper-trading candidate ranking, selection, and execution decisions across both `DAY_V2` and `SCALP_V2` on `BTCUSDT`, `ETHUSDT`, `SOLUSDT`, and `XRPUSDT`.
   - Integrated multi-timeframe market intelligence and verified paper trade outcomes must directly inform subsequent paper-trading decisions without contamination from retired legacy simulators.

3. **Structural Comparison for Performance Measurement Only**:
   - Parallel structural baselines (`PaperPolicyComparison` / `verified_paper_structural.db`) exist strictly for side-by-side performance measurement and attribution. They must never restrict, block, or override active adaptive paper decisions.

4. **Permanent Real-Money Trading Lockout**:
   - Real-money trading must remain disabled permanently unless explicitly authorized by the operator:
     - `TRADING_MODE=paper`
     - `MYSTIC_TRADING_MODE=paper`
     - `EXECUTION_MODE=paper`
     - `MYSTIC_VERIFIED_PAPER_ENABLED=true`
     - `LIVE_EXECUTION=false`
     - `LIVE_TRADES_ALLOWED=false`
     - `FULL_LIVE_CONFIRMED=false`
     - `SCALP_LIVE=false`
     - `SCALP_LIVE_ARMED=false`

5. **Mandatory Preservation**:
   - Keep `DAY_V2` and `SCALP_V2` running concurrently as separate engines with separate P&L and learner series.
   - Maintain `BTCUSDT`, `ETHUSDT`, `SOLUSDT`, and `XRPUSDT` as the tradable universe.
   - Preserve existing strategies, models, filters, thresholds, stops, horizons, sizing, and financial safeguards unless explicitly directed otherwise.
   - Never delete historical learning data.
