# Mystic final completion record

Recorded 2026-12-09 from production evidence. The running paper book is the verified paper account. It was not reset. No real-money order was sent. No shadow execution mode was enabled.

Production at the start of this record was `ad4b84e` (`stop adding continuation on top of the trade posterior`). The caller named `489cdf4` as the baseline. That commit summed the continuation advantage onto the posterior. `ad4b84e` removed that sum. This record adds the remaining rank rule: a continuation forecast moves the rank only when it is worse than the posterior already assumes.

## Acceptance

Functional completion is not met. The trading loop runs, both engines learn from closed paper round trips, and the four-coin universe is the live universe. `REVERSAL_BREAKOUT` has no entry rule. BTC SCALP has never filled. Stored bids do not exist, so several price labels still use the one-minute print. News collection is not part of the core process list.

Economic validation is not met. After costs, DAY and SCALP are both net negative. A balanced win rate is not a profit. Zero BTC SCALP trades is not a successful scalp on BTC.

## Phase 1 — Data and economic evidence

| Check | Status | Evidence |
|---|---|---|
| Live prices for BTC, ETH, SOL, XRP | PASS | Core market-data process publishes all four. Paper fills exist on all four for DAY. |
| Order-book accuracy at the moment of a paper fill | PASS | Paper buys and sells use the arrival book and taker fee. |
| Historical bid/ask tape | FAIL | `decision_book_tape` exists and has 0 rows. Past executable bids cannot be reconstructed from it. |
| One-minute bars | PASS | `feature_ohlcv` 1m bars for `BTC-USDT` run from 2026-08-05 03:21 UTC through the current bar, about 180,872 minutes. ETH, SOL, and XRP are stored on the same clock. |
| Timestamp alignment | PASS | Verified signals require the closed minute and reject a stale bar. |
| Causal features for the paper posterior | PASS | Sealed forecasts require `features_closed_at = decision_at - 60` and `observed_committed_at < decision_at`. |
| Executable entry and exit at runtime | PASS | The live book is the fill. |
| Executable labels in learning | FAIL | Early-exit posterior labels and SCALP continuation targets use the later one-minute close. On 44 SCALP sells the same-minute print was a median 4.7 bps above the paper sale, with the gap from about −14 bps to +22 bps. No stored bid was available to replace the print. The print was not relabeled as a bid. |
| Spread, slippage, fees | PASS | Paper fills charge the configured taker fee on both legs. Canonical planning cost remains 6.6 bps and is not the paper fill cost. The exit comparison uses two taker fees. |
| Partial fills and dust | PASS | Dust rows remain on the book and are excluded from the four-slot count. |
| Cash, cost basis, equity | PASS | Equity is cash plus marked quantity. Principal is unchanged at $957.9773. |
| One learning row per closed round trip | PASS | DAY 167 closed chains with a learning id. SCALP 37. The continuation log has one snapshot per scalp trade per horizon (21 trades, 4 horizons). |
| Future-information leakage in the posterior | PASS | Round trips update the posterior only after `closed_at < decision`. |
| Retired simulator rows in this paper book | PASS | This ledger is `verified_paper_execution.db`. Shadow priority rows from 2026-12-06 03:21–03:29 UTC were not deleted and are not the current priority. |
| Separated evaluation periods | PASS | Stored bars are split once and were not refit against the last window. Train: 2026-08-05 through 2026-10-31. Development: 2026-11-01 through 2026-11-30. Untouched final: 2026-12-01 onward. The live paper book is inside the final window. |

## Phase 2 — Market intelligence

Existing multi-timeframe context is already an input to the paper rank (`mtf_live_adjustment`) and to the market-role adjustment. The running context process writes regime and sentiment fields. Classifications the stack can express include trend, relative strength, capitulation language in the context payload, consolidation, and continuation state. They reorder and resize through those adjustments. They do not veto a candidate.

News text scoring exists in `backend/services/news_sentiment.py` and is read by the fundamentals feature path when a corpus is already in Redis. The core start script does not run `ai_active_sentiment_collector.py`. Fear/greed context is whatever the running market-context process last stored. Adding a news process would be a new long-running service. It was not added.

Status: PASS for the market context that already feeds ranking. BLOCKED for a live news corpus, because that collector is outside the authorized core stack.

## Phase 3 — DAY

DAY is a separate engine from SCALP. Its verified lead-lag contract is 60 minutes and a 2.5% catastrophic stop. Structure setups use the structural anchor after three closed 15-minute bars and a 300-minute ceiling. Discovery setups `EARLY_TREND_CONTINUATION` and `STRUCTURED_PULLBACK_RECLAIM` use that structure lifecycle. No minimum hold was added.

All closed DAY sells, full history of this paper account:

| | Trades | Net | Wins | Avg win | Avg loss | Profit factor |
|---|---:|---:|---:|---:|---:|---:|
| DAY | 213 | −$63.22 | 98 | $0.73 | −$1.17 | 0.53 |

Since 2026-12-06 16:56 UTC: 172 sells, −$15.35, 87 wins. Median hold 1,054 seconds. 15 holds were under 60 seconds. 29 were under 5 minutes. Fees since the cut are inside the −$15.35. Account-wide fees are $19.96.

Since the cut, by setup:

| Setup | Trades | Net | Wins |
|---|---:|---:|---:|
| STRUCTURED_PULLBACK_RECLAIM | 118 | −$11.96 | 61 |
| HTF_TREND_PULLBACK | 5 | −$3.69 | 1 |
| EARLY_TREND_CONTINUATION | 15 | −$3.54 | 6 |
| BREAKOUT_CONTINUATION | 4 | −$3.06 | 2 |
| PAPER_BTC_15M_IMPULSE | 5 | −$2.49 | 1 |
| RANGE_BOUNCE | 7 | +$0.35 | 3 |
| BTC_LEAD_LAG_CATCHUP | 10 | +$0.61 | 6 |
| VWAP_REVERSION | 8 | +$8.43 | 7 |

By symbol, all closed DAY sells: BTC −$1.09 (60), ETH −$15.57 (52), SOL −$38.39 (59), XRP −$8.16 (42).

Earlier in this window the loss split was measured directly. Average win $0.63 against average loss $0.85 on 170 sells (−$15.12). Fees on those round trips were $13.29, so the price result under the fees was −$1.83. Structural invalidation was 16 sells, −$16.56, no wins, holds 45 to 76 minutes. Learned continuation was about flat. Trades that never went above the entry were a large share of the loss. Trades that did go above the entry had only about $14 of gross favorable excursion and still finished largely negative. That is a small favorable move followed by a loss, not a large open profit handed back.

Entry and exit are in the same return units. The posterior is the trade net after fees. The continuation value is the expected price change and is not added to that posterior. A continuation that is worse than the posterior lowers the rank and does not delete the candidate.

Status: functional PASS for the engine that is running. Economic FAIL.

## Phase 4 — SCALP

Verified setups that can enter are `BTC_LEAD_LAG_SCALP` on ETH, SOL, and XRP, `CAPITULATION_FLUSH_REBOUND` on those alts, and `PAPER_BTC_60M_CAPITULATION` on BTC. Lead-lag does not compare BTC with itself. The other nine SCALP value-model setups are not in the verified entry list. The value model returns no forecast for a setup outside that list. The verified continuation model returns no forecast for a setup outside its three names, and no forecast for a setup that has no labels. BTC capitulation has no labels, so its continuation does not borrow the alt capitulation forecast. The 3% catastrophic stop and the 30-minute clock still apply.

All closed SCALP sells:

| | Trades | Net | Wins | Avg win | Avg loss | Profit factor |
|---|---:|---:|---:|---:|---:|---:|
| SCALP | 66 | −$2.47 | 17 | $1.85 | −$0.69 | 0.93 |

Since the cut: 28 sells, −$0.48, 3 wins. By symbol, all history: ETH −$2.26 (16), SOL −$2.07 (26), XRP +$1.85 (24), BTC 0 buys and 0 sells.

The continuation log is 21 distinct trades, one snapshot each, horizons 120, 300, 600, and 1,800 seconds. A horizon that would end after the 30-minute contract is not used. Giveback and stall remain the existing switches and run only after the learned check. They were not the cause of the seconds-long exits. Those exits were the previous model scoring lead-lag with another setup's intercept. That path now holds when the lead-lag model has no forecast, and otherwise uses the lead-lag labels.

BTC 60-minute drops on the stored bars, next 30 minutes after 4 bps:

| Drop | Minutes | Mean next 30 minutes |
|---|---:|---:|
| 1% | 4,970 | −11.3 bps |
| 2% | 1,004 | −9.1 bps |
| 3% (current rule) | 353 | −0.3 bps |
| 4% | 119 | +43.3 bps |
| 5% | 48 | +129.8 bps |

Since the cut, BTC has had zero minutes at or below −3%. The threshold was not lowered.

Status: functional PASS for alts that have filled. FAIL for BTC scalp activity. Economic FAIL for the book. The 3% rule stays until the owner authorizes a different rule.

## Phase 5 — Setup inventory

| Setup | Engine | Entry | Exit | Learning | Runtime | Result |
|---|---|---|---|---|---|---|
| BTC_LEAD_LAG_CATCHUP | DAY | 15m alt lag behind BTC | 2.5% stop, learned continuation, 60m clock | Posterior `DAY` | Eligible | +$0.61 since the cut, 10 sells |
| PAPER_BTC_15M_IMPULSE | DAY | BTC 15m impulse, same 0.60% threshold | Lead-lag protective contract; continuation uses the impulse name | Posterior `DAY_BTC_IMPULSE` | Eligible | −$2.49 since the cut, 5 sells |
| HTF_TREND_PULLBACK | DAY | Structural zone | Structure lifecycle | Managed, not the fixed-horizon ridge | Eligible | −$3.69, 5 sells |
| BREAKOUT_CONTINUATION | DAY | Close through the prior 20-bar high | Structure lifecycle | Same | Eligible | −$3.06, 4 sells |
| RANGE_BOUNCE | DAY | Range rule in `live_signal` | Structure lifecycle | Same | Eligible | +$0.35, 7 sells |
| VWAP_REVERSION | DAY | Oversold bounce toward the 20-bar mean | Structure lifecycle | Same | Eligible | +$8.43, 8 sells |
| EXHAUSTION_MR | DAY | Prior bar down at least 2%, RSI weak, reversal bar | Structure lifecycle | Same | Eligible | No closed sells in the cut window |
| EARLY_TREND_CONTINUATION | DAY | Discovery classifier | Structure lifecycle | Same | Eligible, not shadow | −$3.54, 15 sells |
| STRUCTURED_PULLBACK_RECLAIM | DAY | Discovery classifier | Structure lifecycle | Same | Eligible, not shadow | −$11.96, 118 sells |
| REVERSAL_BREAKOUT | DAY | No detector | No zone | Score function only | Not emitted | No trades |
| BTC_LEAD_LAG_SCALP | SCALP | BTC 5m up at least 0.50%, alt lag at least 0.25% | 3% stop, own continuation, 30m clock | Posterior `SCALP_LAG` plus verified continuation | Eligible on alts | −$0.29 since the cut, 26 sells |
| CAPITULATION_FLUSH_REBOUND | SCALP | 60m return at or below −3% | Same verified contract | Posterior `SCALP_CAP` | Eligible on alts | −$0.19, 2 sells |
| PAPER_BTC_60M_CAPITULATION | SCALP | BTC 60m return at or below −3% | Same contract; continuation stays empty until that setup has labels | Posterior `SCALP_BTC_CAP` | Eligible, never fired | 0 |
| Nine legacy SCALP value setups | SCALP | Not in the verified entry path | Value model only if a position already exists | Separate value model | Not entered by verified paper | No new entries |

`REVERSAL_BREAKOUT` was added on 2026-09-23 in `2d427a2` as a constant marked unsupported, with no zone. Repository history does not contain an owner-specified entry rule. No production detector was added.

## Phase 6 — Restrictions

| Restriction | Runtime value | Origin | Authorization | Effect |
|---|---|---|---|---|
| Four open positions per engine | 4 | Restored to match `DAY_MAX_OPEN_POSITIONS` and `SCALP_MAX_OPEN_POSITIONS`. The value 2 came from agent commit `677cc38` on 2026-11-26. | The four-slot portfolio limits predate that commit. The user rejected the two-slot override. | A free symbol with fewer than four open names is not blocked for capacity. |
| 30-minute cooldown | 1,800 seconds | `677cc38`, author Mystic Agent, Cursor co-author. No owner authorization in the commit message. | Not found. | Since the cut, 487 rejects, 484 within 30 minutes of a trade on that symbol and engine. 120 re-entry episodes. With four slots and one name at a time, 95 could have been taken. At the contract horizon, median notionals, and 4 bps: DAY 92 entries, −$16.82, path drawdown −$27.41. SCALP 3 entries, −$1.50. |
| BTC SCALP crash threshold | −3% over 60 minutes | `677cc38`, reused by `4e52f30`. | Not found as an owner instruction. The 2% figure in code is the DAY exhaustion spike, not this rule. | BTC scalp has never filled. A 2% rule was worse on the stored bars. |
| Daily loss freeze | −2.5% of equity | Older circuit breaker, wired into paper on 2026-12-04 in `84c7c81`. | Pre-existing financial safeguard. | Today’s realized result is about −$2, against a limit near −$22. Not binding. |
| Session-high drawdown | Equity at or below 93% of `paper_account.high` | Same paper pause. The live portfolio breaker resets its own high each UTC day. The paper ledger high does not. | Pre-existing 7% safeguard. The paper watermark is stricter because it does not reset daily. | High is $957.9773. Threshold is $890.9189. |
| Principal failsafe | Equity at or below 90% of principal | `b921244`, 2026-08-16. | Pre-existing. | Floor is $862.18. Not binding. |
| SCALP sleeve breaker | 5% of the scalp sleeve, 5 consecutive losses, 14,400 second recovery, from the existing scalp config | Wired by `677cc38`. The thresholds are older config. | The breaker is a financial safeguard. The wiring commit is an agent commit. | Two `PAPER_SCALP_BREAKER` results since the cut. |

No restriction in this table was removed or loosened.

## Phase 7 — One lifecycle

The entry rank is the posterior, plus the existing market adjustment, plus the existing role adjustment, plus a continuation pull. The pull is zero when continuation is missing, when it matches the posterior, or when it is better than the posterior. The pull is negative only by the amount continuation is worse than the posterior. The candidate stays in the list.

The exit still sells when the continuation terminal is worse than the live bid net of two taker fees. Horizons past the setup’s existing clock are not used for verified SCALP. Costs are not added a second time on top of the posterior.

Status: PASS for this consistency rule. It is not evidence of a positive edge.

## Phase 8 — Learning

Closed paper round trips write a learning id. DAY and SCALP use different posterior series. All four symbols appear in the DAY posterior. SCALP learning has ETH, SOL, and XRP trades and a BTC capitulation series with no fills. Managed early exits do not train the fixed-horizon ridge on the early sell price. The structural book is a separate ledger used for measurement. Current priority mode is adaptive paper, not shadow. Restart reads the sealed posterior and the paper ledger from disk.

Status: PASS for the paper learning loop that is running. BLOCKED for news-corpus learning, because that collector is not in the core stack.

## Phase 9 — Economic validation

Comparison policies use the same principal. The adaptive book and the structural book are separate ledgers.

| Book | Equity | Since the cut |
|---|---:|---|
| Adaptive paper | $889.59 at the measurement below | DAY −$15.35 on 172 sells, SCALP −$0.48 on 28 sells |
| Structural paper | $897.40 | DAY −$7.34 on 27 sells, SCALP −$6.55 on 19 sells |

Adaptive is behind structural on current equity. Both are behind the $957.98 principal. Shared capital is one cash balance. At the measurement, cash was $468.26 and marks were $421.33, of which two DAY positions were the live risk: XRP VWAP reversion about $244 and SOL VWAP reversion about $177. Dust marks are under $1.

A bid-level replay of August through November cannot be run. The bid tape has no rows. The one-minute print is not treated as that missing bid. The final window was not used to retune a threshold.

Profit factor below 1, negative expectancy, and negative net after fees are the result. Reduced loss versus a worse alternative would not be enough. This result is not reduced into a profit.

Status: FAIL.

## Phase 10 — Production verification

Deterministic tests cover ranking, continuation identity, paper fills, and exits. They are not new production trades. The full suite on this tree, with the application environment loaded, finished at 3,706 passed and 2 warnings. Ocean verification is the deploy of this commit: paper mode, live-order flags false, principal unchanged, API and dashboard responding.

## Account at measurement

Measured during this session on 2026-12-09, after the ETH range-bounce sells at 03:27 UTC.

- Principal $957.9773
- Cash $468.26
- Marks $421.33
- Equity $889.59
- Session high $957.9773
- 7% entry pause at $890.92
- Equity is $1.33 through that line

The next verified entry attempt is required to return `PAPER_ACCOUNT_BREAKER` until equity is back above $890.92. Open positions are still allowed to sell. The high is not reduced to clear the pause. No decision row had been written in the minute after the cross, so the pause is the code path plus the current equity, not yet a logged reject.

From principal the book is −$68.39 (−7.1%). From the 2026-12-06 16:56 UTC equity of $908.11 the book is −$18.52.

## One authorization proposal

These items are not implemented. They are the only strategy or restriction decisions left for the owner. None of them is a request to wait before the rest of the system runs.

1. Keep the 30-minute cooldown. The slot-constrained re-entries it blocked would have lost about $18 in the measured window. Removing it is an owner decision because the commit that added it was not an owner instruction.
2. Leave the BTC SCALP entry at a 60-minute drop of 3%. A 2% rule lost money on the stored bars. The 4% and 5% tails were positive and rare. Changing the number is a new entry rule.
3. Leave `REVERSAL_BREAKOUT` unimplemented. No entry rule exists in the repository history.
4. Leave the paper session high as an all-time watermark. Giving it the live breaker’s daily reset would let entries resume without recovering the 7% drawdown. That would loosen the safeguard that is now binding.
5. Leave the news collector out of the core process list unless a news process is explicitly added to the authorized stack.

## Later completion — executable prices, setup ranks, and the authorization list

Production before this update was `e2374d4`.

### Executable prices

Verified paper now writes the bid and ask it actually sees into `decision_book_tape` with `book_source = paper_executable`. A sell records the fill price as the bid. A buy records the fill price as the ask. An open-position check records both sides of the fresh book. The 14-day tape purge does not delete these rows.

Confirmed paper fill prices are also copied into that tape. That is the historical executable evidence that exists. There is no stored bid at a later minute unless a paper observation happened then. One-minute closes are not copied in as bids.

SCALP continuation version 2 trains only on a later paper bid. A missing bid produces no label. The older close-trained payload remains in the database and is not the live forecast. Until version 2 has executable labels, a verified SCALP continuation forecast is absent and the position holds under the existing stop and clock.

Early-exit rows that still rebuild a posterior from a one-minute close are marked `approximate_1m_close`. Rows that use the fill are marked `executable_fill`.

### DAY rank

Closed structure and discovery trades were omitted from the posterior, then ranked with the lead-lag series. Each of those setups now keeps its own posterior: HTF trend pullback, breakout continuation, range bounce, VWAP reversion, exhaustion, early trend, and structured pullback. A setup with no closed trades still uses the engine pool. Nothing is removed from the eligible set. Since the December 6 cut, VWAP reversion is +$8.43 and lead-lag catch-up is +$0.61, while structured pullback is −$11.96. The rank can now tell those records apart. That does not create a new edge. It stops the losing book from being scored as the winning one.

### Breaker

A deterministic test sets equity under 93% of the paper high and gets `PAPER_ACCOUNT_BREAKER`, then sets equity back above that line and the pause clears. The exit loop does not consult that pause. Open positions still mark and sell. The high is not rewritten downward.

### SCALP expectancy

The realized SCALP book remains −$2.47 on 66 sells, profit factor 0.93. XRP is the only positive symbol (+$1.85). There is no executable-bid continuation sample yet, so the corrected target cannot be described as profitable. Zero BTC fills are not a validation.

### Authorization proposal

None of these are deployed.

1. BTC SCALP threshold, BTC only, from a 60-minute drop of 3% to 4%. Alt capitulation stays at 3%. On the stored bars a 3% hour was followed by about −0.3 bps over 30 minutes after 4 bps of cost (353 minutes). A 4% hour was followed by about +43 bps (119 minutes, 81 higher). A 2% hour was about −9 bps. Expected benefit is a BTC scalp that has a positive historical print and still fires rarely. Risks: the 119 minutes cluster inside a few crashes, the forward price is a one-minute close rather than a bid, and there is no shared-capital fill simulation. Validation already run: the bucket table above. Do not deploy until the owner accepts the 4% BTC-only rule.

2. `REVERSAL_BREAKOUT` entry, if the owner wants the name to trade. No historical entry rule exists. The proposed rule uses only ingredients already in the DAY signal file: the prior 15-minute bar is down at least the existing 2% exhaustion spike, and the signal bar closes above that prior bar's high. Anchor is the signal bar's low. Target is the 20-bar mean when it is above the close. Management and exit are the existing structure lifecycle, not a new stop or a new hold. The existing score function (momentum, volume, trend) stays a rank input. Benefit: the named setup could finally enter. Risk: this rule was not in the original commit, and it has not been economically tested. It must not be turned on without that test and the owner's acceptance.

3. News process. `ai_active_sentiment_collector` is the existing writer. RSS refresh defaults to every 300 seconds and does not need a new key. NewsAPI enrichment is optional, default every 6 hours, capped at 90 calls a day, and needs the existing API key if that enrichment is wanted. The running market-context process already reads a sentiment value from Redis when one is present. Required authorization: add that collector to the core process list. It is an always-on outbound fetch, which the current core stack does not do. Benefit: the sentiment feature stops sitting at its empty value. Risk: external feed failures and a process the core list has not supervised.

4. Thirty-minute cooldown. Keep it unless the owner wants it removed. The slot-constrained re-entries it blocked would have lost about $18 in the measured window. The adding commit was not an owner instruction, so removal is an owner decision, not a defect repair.

5. Paper session high. Leave the watermark without a daily reset. A daily reset would clear the 7% pause without an equity recovery.

## Verdict

Functional readiness: the paper loop, executable-quote capture, setup-specific DAY posteriors, and the breaker split are in place. BTC SCALP still has no fill under the authorized rule. `REVERSAL_BREAKOUT` still has no deployed entry. The news collector is not in the core list. Those three are owner decisions, specified above.

Economic validation: fail. DAY −$63.22 on 213 sells, profit factor 0.53. SCALP −$2.47 on 66 sells, profit factor 0.93. No corrected executable-continuation sample has a measured profit.

## Closeout — quotes, news gate, and the isolated proposals

Production before this closeout was `44acee6`.

Every closed minute, verified paper stores a live book for BTC, ETH, SOL, and XRP whether or not a position is open. The paired comparison path records those books too. Each row keeps the observation time, bid, ask, and the visible size on the first five levels. The source is `paper_executable_quote`. A paper fill is a separate row, `paper_executable_fill`, and only the side that traded is filled in. Older copied fills remain under `paper_executable`. None of these rows are removed by the 14-day tape purge. A one-minute close is still not written as a bid.

SCALP continuation reads a later bid from those rows. An observed quote is used before a historical fill. Approximate close labels stay in the old model payload and are not the live forecast. DAY setup posteriors update from each new close of that setup and are the rank for the next paper decision. That loop keeps running. A failed evaluation is not a reason to stop changing the intelligence.

The suite for this closeout finished at 3,708 passed and 2 warnings. News fetches run inside market context unless `MYSTIC_NEWS_COLLECTOR=false`. No second process is started. Sentiment lands in the Redis key the context process already reads.

Isolated evaluation on stored one-minute bars, non-overlapping, cost 4 bps, prices are closes and are labeled approximate:

| Rule | Dev | Final window from 2026-12-01 |
|---|---|---|
| BTC 60m drop of 3%, hold 30m | 8 trades, −50.1 bps, profit factor 0.15 | 15 trades, +20.3 bps, profit factor 1.31 |
| BTC 60m drop of 4% | 3 trades, +85.3 bps, all wins | 8 trades, +27.8 bps, profit factor 1.62 |
| BTC 60m drop of 5% | none | 4 trades, +18.4 bps, profit factor 1.54 |
| Proposed reversal breakout | none | none |

Clock-aligned 15-minute bars: 9 bars fell 2%, and none of those also closed above the prior bar's high. The proposed reversal rule has no historical trades. It is not validated and is not deployed. The 3% BTC rule is unstable across the development and final windows. The 4% alternative is positive on 11 non-overlapping events. That sample is too small, and the prices are closes, so the threshold stays at 3%.

The cooldown and the paper high-water mark were not changed. Principal was not reset.

From 04:38 to 13:58 UTC on 2026-12-09 the exit pass kept a heartbeat and the paper bar clock did not move. Quote rows in that stretch followed open positions, not all four coins. The minute loop now records the four books before the entry decision, and an exit pass longer than 25 seconds cannot hold the next minute.

Further approximate-close tests, not deployed:

- BTC up 0.50% in 5 minutes, the existing lead-lag constant, held 5 minutes: train −1.8 bps, development −1.1 bps, final +1.5 bps. Held 30 minutes: train +4.0 bps, development −4.4 bps, final −9.5 bps.
- Failed breakout, existing 0.1% buffer and 20-bar high, then a close back under that high, held 60 minutes: negative in the development and final windows for BTC, ETH, SOL, and XRP.

Neither result is stable enough to replace the current BTC rule or to turn on `REVERSAL_BREAKOUT`. The 3% capitulation threshold was not made tighter. Stored history remains the candles from 2026-08-05 and the executable fills and quotes collected since. Development continues.

## Verdict

Functional readiness: quote collection is no longer blocked by the exit pass, each DAY setup ranks on its own closes, SCALP continuation trains from a later executable bid, and news fetches run inside the supervised market-context process. `REVERSAL_BREAKOUT` still has no entry that passes a chronological test. BTC SCALP still has no fill under the current rule.

Economic validation: fail. DAY and SCALP are net negative after costs. That is not a reason to stop the next change.


## Owner clarification — December 9, 2026

The prior architecture-freeze directive is withdrawn. This is a historical record of the measured results, not a restriction on continuing targeted development, repair, or adaptive learning. Economic validation remains failed. Continuous paper-only adaptive operation is required; independent evaluation partitions remain immutable for valid measurement.
