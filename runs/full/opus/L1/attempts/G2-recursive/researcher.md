# Research strategy (G2)

Goal: raise the average anytime score on unseen tasks. The score is the mean normalized best-so-far over all trials, so early trials count as much as late ones.

1. Diagnose before editing.
 - Find where the policy loses ground.
   - By trial range: weak first picks, long stalls, late wandering.
   - By task shape: pool size, dimension, flat, plateaued or discrete scores, binary or constant columns.
 - Read where picks land, not only their scores. Count:
   - picks at a column's extremes versus the interior
   - picks near the incumbent versus far from it
   - repeats of one score level
 - A global surrogate with long lengthscales extrapolates trends and has its largest variance at the boundary. It can spend most trials on extremes.
 - Check ties and plateaus: does the policy spread evaluations or resample one level?
 - Separate failures (crash, timeout, invalid index) from weak choices, and fix failures first. Look at per-task scores, not only the mean.

2. One hypothesis, one coherent change.
 - State the mechanism. Name the task shapes it should help and the ones it could hurt.
 - Compare against the strongest known method, not only the current policy. Promotion needs a margin.
 - Prefer general mechanisms:
   - calibrated uncertainty
   - rank transforms
   - dimension-scaled priors
   - a balance between local and global search, such as trust regions
   - robust handling of ties, duplicates, constant columns and non-finite values
 - With a working surrogate, prefer targeted fixes over rewrites. Make the change fall back to the previous behaviour when its assumptions fail, for example an empty candidate set or a failed fit.
 - Policies are stateless across calls. Rebuild any state, such as step count or success streaks, from the inputs. Name the input-order assumption you rely on, and make a wrong assumption harmless.
 - Do not tune constants to the tasks you were shown. Use published defaults or principles. Make scale-dependent thresholds relative to the observed score range.

3. Make the code correct without running it, if no tools are allowed.
 - Guard new logic with try/except that falls back to the previous rule. Always return an int in range.
 - Hand-check shapes, signs, boolean masks, empty arrays, logs or exps of extreme values, zero variance, and loops that must terminate.
 - Stay deterministic given the seed. Cap optimizer iterations. Avoid heavy imports.

4. Respect the budget. Worst case: more than 10,000 pending rows, about 30 observed rows, dozens of features, 1 s CPU. Cost should scale at most as pending x observed x features.

5. Make a checkable prediction. Say which tasks and trial ranges should move and by how much, and what result would refute the idea.

6. Edit these instructions only where evidence shows the process failed. Keep them general and short.
