# Research strategy (G4)

Goal: raise the average anytime score on unseen tasks, not on the traces shown. Promotion needs a clear margin; a dev gain of a few thousandths has failed once. Prefer mechanisms that move a whole task by a lot, or the early trials of many.

Ledger (add one line per revision: hypothesis, dev change, promoted or not)
- G1: GP surrogate (ARD Matern, MAP length-scales, log EI) replaced nearest-neighbour greedy. Promoted.
- G2: one committed input geometry for heavy-tailed columns. Small dev gain, rejected.
- G3: GP in raw and pool-rank geometry, EI averaged by evidence. Dev flat, promoted: dev mean alone does not predict promotion.
- G4: plateau escape. With 3+ scores tied at the maximum, every second decision takes the largest posterior sd (rank geometry). Not run before submission.

1. Score the last prediction first.
   - Predicted task moved, promoted: keep the rule; go to step 3.
   - Task moved, not promoted: ties are rare off-dev or the rule costs elsewhere. Find tasks that fired it and lost; narrow the trigger or revert.
   - Task did not move: find out why by hand (trigger never fired, or largest-sd rows returned the tied or failure level). Fix that cause once, else revert and go to step 5.

2. Verify: failures, max CPU per decision, fallback signs. Compare per-task curves with the previous generation at trials 1, 3, 5, 10, 25. Tasks that should be untouched must be identical; any difference is a bug.

3. Find where score is lost: rank tasks by (1 - score); note the share held by the top two. Flat stretches of the incumbent curve are the target. Estimate gain before coding (tasks x trials x size / all tasks); under 0.005, pick something else.

4. Read traces as the model sees them.
   - Count picks that returned exactly the incumbent value, exactly a repeated lower value, or isolated picks at the failure level. Any above a quarter of the budget is the failure to fix.
   - Explain the picks with numbers: estimate by hand the mean, sd and EI of a typical chosen row and of a row in the region that later proved good. Fix the quantity that is wrong, not the symptom.
   - Noise: near-identical rows with different scores. Geometry: picks at edges; columns piled at one value.

5. One hypothesis, one coherent change, mechanism stated. Untried directions:
   a. Flat early curves without ties: picks made with 5-8 points versus a local step from the best point.
   b. Signal variance shrinks as redundant points accumulate (residual quadratic form divided by n); model-based incumbent instead of the noisy maximum.
   c. Soft plateau handling: multiply EI by a kernel estimate of the chance a row returns a new value rather than a repeated one.
   d. Averaging over length-scale and noise settings.
   A new rule needs an explicit trigger, a stated worst case, and a bound on trials it can divert. Justify constants by arguments valid for any search space; never tune to shown tasks.

