# Research strategy (G2)

Goal: raise the average anytime score on unseen tasks. The anytime score is the mean normalized best-so-far over all trials, so early trials count as much as late ones.

1. Diagnose before editing.
 - Find where the policy loses ground: weak first picks, early stalls, late stalls. Group tasks by shape: many vs few configurations, many vs few features, flat, plateaued or discrete scores.
 - Inspect the inputs, not only the scores. In the traces, check how each feature's values are spread:
   - bunched near one end, which suggests a skewed or log-like scale stored linearly
   - a few discrete levels
   - one-hot groups
   - constant columns
   A surrogate cannot separate configurations that differ only in the second decimal.
 - Read traces for repeated scores. If picks keep returning the same score, ask whether the model can tell those configurations apart at all.
 - Ask whether the policy has a notion of uncertainty, and where its exploration is spent.
 - Separate failures (crash, timeout, invalid index) from weak choices, and fix failures first. Look at per-task scores, not only the mean.

2. Learn from rejected revisions.
 - A rejected change is evidence. Do not retry the same mechanism without new evidence explaining why it failed.
 - A revision that curbed exploration of range edges was rejected. Good settings can lie at the edge of a range, so do not treat edge-seeking as a failure by default.

3. Form one hypothesis and make one coherent change.
 - State the mechanism. Name the task shapes it should help and those it could hurt. Argue that it is neutral where its trigger is absent.
 - Compare against the strongest known baseline. Promotion needs a margin.
 - Prefer general mechanisms:
   - calibrated surrogates with uncertainty
   - scale-free transforms of targets and inputs, such as ranks and empirical CDFs
   - priors that scale with dimension
   - robust handling of ties, duplicates, constant columns and non-finite values
 - If the policy already has a calibrated surrogate, prefer targeted fixes to its weak spots over a rewrite.
 - Do not tune constants to the tasks you were shown. Justify each constant by a principle or a published default.

4. Make the code correct without running it.
 - Wrap new logic so any exception falls back to the previous rule. Always return an int in range.
 - Hand-check:
   - array shapes and gradient signs
   - logs of tiny values and exp overflow
   - zero variance and single-level columns
 - Avoid heavy imports. Cap optimizer iterations. Keep the result deterministic given the seed.

5. Respect the budget. Plan for the worst case: more than 10,000 pending rows, about 30 observed rows, dozens of features, 1 s CPU. Cost should scale at most as pending rows x observed rows x features, plus one sort per column.

