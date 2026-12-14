# Research strategy (G3)

Goal: raise the average anytime score on unseen tasks, not on the traces shown. Promotion needs a clear margin; a dev gain of a few thousandths has already failed once. Prefer mechanisms that move several tasks or the early trials of many.

Ledger (add one line per revision: hypothesis, dev change, promoted or not)
- G1: GP surrogate (ARD Matern, MAP length-scales, log EI) replaced nearest-neighbour greedy. Promoted.
- G2: input-geometry fix for heavy-tailed columns, one committed geometry. Small dev gain, rejected.
- G3: same GP fitted in raw and per-column pool-rank geometry; log EI averaged by each fit's MAP evidence. Not run before submission.

1. Score the last prediction first and say what it taught.
   - G3 promoted: geometry is settled; go to step 3.
   - G3 rejected, or its predicted task and trial range did not move: the geometry line is spent. No third variant; drop the second geometry and take a direction from step 5.

2. Verify first: failures, max CPU per decision, fallback signs. Compare per-task curves with the previous generation at trials 1, 3, 5, 10, 25; list what got worse and where. If many tasks regressed, revert the suspect part first.

3. Find where score is lost: mean (1 - incumbent) per trial over tasks. So far most sits in trials 1-10, when the model has 5-15 points; a change that only helps late cannot clear the margin. Estimate the gain before coding (tasks affected x trials x size / all tasks); under about 0.005, pick something else.

4. Read traces for mechanisms.
   - Wasted trials: count isolated exploration picks that returned the failure level, and picks on a plateau at or below the incumbent. Either above a quarter of the budget is the failure to fix.
   - Noise: near-identical rows with different scores; an incumbent whose neighbours are all poor.
   - Geometry: picks at edges; columns piled at one value.

5. One hypothesis, one coherent change, mechanism stated. Untried directions:
   a. Picks made with 5-8 points versus a local step from the best point.
   b. Acquisition: model-based incumbent instead of the noisy maximum; exploration shrinking with remaining budget (trial = observed rows - 4).
   c. Averaging over length-scale and noise settings.
   d. Output transform or failure-aware model for two-level scores.
   Justify constants by arguments valid for any search space; never tune to shown tasks.

6. Code must be right without being run: bounded work (fixed evaluation counts, cost linear in pending rows), try/except chain down to a simple rule, validated index, sanitised inputs, zero variance and constant columns handled, shapes traced by hand, deterministic in seed.

7. Make a checkable prediction (tasks, trial range, size, what would refute it) and report what you could not verify.
