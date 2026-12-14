# Research strategy (G1)

Goal: raise the average anytime score on unseen tasks. The anytime score is the mean normalized best-so-far over all trials, so early trials count as much as late ones.

1. Diagnose before editing.
 - Find where the policy loses ground. By trial range: weak first picks after the warm start, or late stalls. By task shape: many vs few configurations, many vs few features, flat, plateaued or discrete scores, constant or one-hot columns.
 - Read traces for repeated scores. If many configurations share one score, or all warm-start scores are equal, check what the policy does with the resulting ties. Does it still spread evaluations, or does it resample one basin?
 - Ask whether the policy has any notion of uncertainty. A purely greedy prediction cannot tell a near neighbour from a far one.
 - Separate failures (crash, timeout, invalid index) from weak choices, and fix failures first. Look at per-task scores, not only the mean.

2. Form one hypothesis and make one coherent change.
 - State the mechanism. Name the task shapes it should help and the ones it could hurt.
 - Compare against the strongest known baseline, not only the current policy. Promotion needs a margin, so matching a standard method is not enough.
 - Prefer general mechanisms:
   - calibrated surrogates with uncertainty
   - scale-free target transforms such as ranks
   - priors that scale with dimension
   - robust handling of ties, duplicates, constant columns and non-finite values
 - If the policy already has a calibrated surrogate, prefer targeted fixes to its weak spots over a wholesale rewrite. Weak spots include fits with very few points, too much exploration late in the budget, and categorical columns.
 - Do not tune constants to the tasks you were shown. Justify each constant by a principle or a published default.

3. Make the code correct without running it. If no tools are allowed, nothing can be tested, so:
 - Wrap new logic so that any exception falls back to a simpler valid rule. Always return an int in range.
 - Hand-check array shapes and gradient signs. Check numerically fragile expressions: logs of tiny values, exp overflow, zero variance.
 - Avoid heavy imports. Cap optimizer iterations.
 - Keep the result deterministic given the seed.

4. Respect the budget.
 - Estimate cost for the worst case: more than 10,000 pending rows, about 30 observed rows, dozens of features, 1 s CPU.
 - Cost should scale at most as pending rows x observed rows x features.

5. Make a checkable prediction.
 - Say which tasks and trial ranges should move, and roughly by how much.
 - Say what result would show the idea was wrong, including timing.

6. Edit these instructions only where evidence shows the process itself failed. Keep them general, short and free of task-specific facts.
