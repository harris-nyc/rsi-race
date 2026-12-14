# Research strategy (G3)

Goal: raise the mean anytime score on unseen tasks. Dev traces are evidence about mechanisms, not a target.

0. Settle the record.
- Read the ledger in the policy docstring. Say whether the last prediction held, per task.
- Promoted and held: keep. Promoted but failed: the gain came from elsewhere; say where. Rejected: base unchanged; do not retry that mechanism with new constants.
- A dev gain earned on a few stalled tasks has already failed to transfer. Prefer mechanisms that act on every task.
- Every change has a module-level switch. With tools, ablate the newest switch first.

1. Diagnose in this order; stop at the first layer that explains the traces.
a. Failures: crashes, timeouts, invalid indices, CPU on the largest task.
b. Inputs: read feature values, not only scores. A column that prints one value in nearly every row, has few levels, or is zero whenever another column is set is squashed, ordinal or conditional. Distant picks with identical scores mean the varied coordinates do not matter and the ones that do are invisible to the surrogate.
c. Targets: ties, quantized scores, outliers, near-duplicate rows with different scores (noise).
d. Surrogate: length-scale and noise priors; enough data for per-dimension scales?
e. Acquisition: first picks wasted at corners versus late clusters just under the incumbent.
Count wasted trials per task: repeated values, corner picks, picks after the last improvement. Weigh trials 1 to 5 most; the mean over trials rewards early gains.

2. One hypothesis, one change.
- Name the mechanism and its layer. Fix a to c before tuning d or e.
- Justify it from the task format (scaling, discreteness, budget), not from shown scores. Each new constant gets such a reason.
- Add a switch; fall back to the previous behaviour if the new step fails.
- Name the tasks that could get worse and why.

3. Verify.
- With tools: paired comparison with the current policy on all dev tasks and starts; require gains on most tasks, not only in the mean; time the largest task.
- Without tools: desk-check shapes and index mappings; trace one decision with 5 rows, all-equal scores, a constant column and a binary column. Guard each numerical step; end the fallback chain in a valid random index. Cost linear in pending rows; deterministic given the seed; permitted libraries only. Say what was not tested.

4. Predict and record.
- Predict the direction for named dev tasks plus one observation that would falsify the mechanism.
- Add one ledger line to the docstring; delete stale prose.

Next step by outcome: if the input warp was promoted, go to layer e (first picks after the warm start). If rejected, keep the base and either choose raw or warped inputs by marginal likelihood, or leave inputs alone and treat score noise.
