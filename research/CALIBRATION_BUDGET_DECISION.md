# T9k — Operational calibration-budget decision rules (v4.6)

Scope: prospective interpretation of frozen v3.7 transfer outputs, not a new experiment. Retain all existing scripts and thresholds. Read together with CALIBRATION_CONTRIBUTION_GATE.md and EVALUATION_VALIDITY_CONTRACT.md.

## Fixed exploratory estimand
For each registration method separately, each of the 12 conditions, policy and K in {1,2,4,8,16,23}, define S(K)=1 iff all 22 predetermined even-frame reference-relative absolute errors are <= 0.1 um. Threshold illustrative; not a certified physical requirement. Stage A's nonnested budget schedule is distinct from transfer's nested schedule. Do not merge their curves. Source-only K=0 has separate 184 source label uses; target-only policies have zero source label uses. Conditions are correlated, not independent setups.

For each predeclared comparison A vs B at the same K, report counts n11,n10,n01,n00 (both pass, only A, only B, neither), with sum 12 when all valid. Report net pass difference (n10-n01)/12, not a significance claim. Comparisons: fixed_source_phase vs scale; adaptive_source_phase vs joint; joint vs scale as target-only baseline. Also compare both source-aware policies against both target-only policies descriptively to avoid weak-baseline selection. No pooling registration methods as independent replicates. All budgets and both MAE/max metrics remain visible; no tuning on even labels.

Define minimum tested successful budget as min{K:S(K)=1}; empty set is 'not achieved on tested grid', not 24 or infinity-valued observed cost. Nonmonotonic success patterns must be retained. For paired budget reduction, report both-achieved pairs with their exact budget ratios separately from candidate-only, baseline-only and neither-achieved. Never average ratios over only favorable pairs without the denominator. A successful K and failed 2K does not establish monotonicity.

## Operational decision sequence
1. BLOCKED: missing archive/manual reference audit, invalid numerical support or unobservable scale. Do not score blocked cells as ordinary tolerance failures or successes; primary complete comparison is unavailable. Retain intended denominator and blocked counts. Frozen CLI abort may not produce a report: log process error separately.
2. NO HEADROOM (condition-specific): a strong applicable conventional policy already succeeds at K=1. This leaves no positive-budget label-count reduction on that condition; K=0 source-only is a distinct cost regime.
3. HEADROOM ONLY: conventional policy fails at low budget. This does not establish transferability or AI necessity.
4. TRANSFER SIGNAL (exploratory): matched registration and target K, source-aware policy shows favorable discordance relative to target-only policies. Record unfavorable discordance as well; no arbitrary numerical go threshold asserted for 12 dependent conditions.
5. CLASSICAL SUFFICIENT: if matched classical phase transfer or bias-reduced registration accounts for useful savings, do not escalate to deep learning on this evidence.
6. CONDITIONAL FOLLOW-ON: only if remaining errors have an observable descriptor-linked mechanism, compare strong classical predictors and low-capacity conditional priors using independent development setups before a learned architecture. Confirmatory K, tau, margin and sample size must be locked before independent test (T9e); not selected from this one-setup dataset for a confirmatory claim.

## Reporting template
method | policy A | policy B | K | intended conditions | blocked | both pass | A only | B only | both fail | net pass difference (only for complete comparison)
Also retain per-condition curves, paired minimum-budget categories, source/target label uses, and reference uncertainty status. Compare end-to-end registration separately from fixed-registration calibration. No new data, experiments, implementation or novelty claim in this step. Existing transfer CLI already emits per-cell metrics and minima; paired interpretation above is prospective, not implemented by that CLI.

Next: actual DIC archive audit and frozen evaluation. No additional theoretical variants while blocked.
