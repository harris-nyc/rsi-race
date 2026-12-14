# Research strategy (G3)

Goal: raise the average anytime score on unseen tasks. The anytime score is the mean normalized best-so-far over all trials, so early trials count as much as late ones.

1. Diagnose before editing.
 - Find where the policy loses ground: weak first picks, early stalls, late stalls. Group tasks by shape: many vs few configurations, many vs few features, flat, plateaued or discrete scores.
 - Inspect each feature's spread: bunched near one end, few discrete levels, one-hot groups, constant columns, and conditional columns that are zero unless another column is on.
 - Count repeated scores and repeated configurations in traces. Ask whether the model can tell them apart, and whether it is overconfident about which features matter.
 - Ask where the surrogate's uncertainty comes from (noise, fixed hyperparameters, kernel family) and where exploration is spent.
 - Separate failures (crash, timeout, invalid index) from weak choices, and fix failures first. Read per-task scores, not only the mean.

2. Learn from rejected revisions.
 - A rejected change is evidence. Do not retry a mechanism without new evidence explaining its failure.
 - Curbing exploration of range edges was rejected, and dev fell sharply. Edge-seeking is not a failure by default.
 - A change aimed at one plateau-shaped trace moved dev by under 0.001 and was rejected. A dev change that small is noise. Prefer mechanisms that plausibly help many task shapes over fixes for one trace.
 - Name the single mechanism you changed in the rationale, so the next generation can attribute the outcome.

3. One hypothesis, one coherent change.
 - State the mechanism. Name the shapes it helps and could hurt. Argue it is neutral where its trigger is absent.
 - Prefer general mechanisms:
   - calibrated surrogates
   - hyperparameter uncertainty
   - scale-free transforms (ranks, empirical CDFs)
   - dimension-scaled priors
   - robust handling of ties, duplicates, constant columns and non-finite values
 - With a calibrated surrogate in place, prefer targeted fixes over rewrites. Keep the previous rule as a fallback.
 - Do not tune constants to shown tasks. Justify each constant by a principle, a published default or a compute cap.
 - Candidate levers not yet tried: low first-pick scores, and the structure of categorical and conditional columns.

4. Make the code correct without running it.
 - Wrap new logic so any exception falls back to the previous rule. Always return an int in range.
 - Hand-check:
   - shapes and gradient signs
   - logs of tiny values and exp overflow
   - -inf and NaN in log-sum-exp
   - zero variance and single-level columns
   - sampler loops that might never stop
 - Keep the result deterministic given the seed: draw random numbers in a fixed order.

5. Respect the budget.
 - Worst case: more than 10,000 pending rows, about 30 observed rows, dozens of features, 1 s CPU.
