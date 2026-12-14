# Research strategy (G1)

Goal of each revision: raise the average anytime score on unseen tasks, not on the traces you were shown.

0. Check the last prediction first.
   - Read the previous rationale and prediction in the policy docstring and the new evidence. State whether it held. If a component did not deliver, remove or simplify it before adding anything; do not stack fixes on an unverified base.
   - Treat every constant listed in the policy docstring as unvalidated until the evidence supports it.

1. Diagnose before editing.
   - Find where the policy loses ground: early trials (weak first picks after the warm start), late trials (stalls), or task shapes (many vs few configurations, many vs few dimensions, flat vs peaked scores).
   - Read the traces for wasted trials: count picks whose score equals a value already seen, picks made after the incumbent stopped improving, and picks at extreme corners of the space. Repeated values mean plateaus or ties; corner picks mean the surrogate's uncertainty is too large far from data.
   - Separate failures (crashes, timeouts, invalid indices) from weak choices. Fix failures first. Check the reported CPU per decision against the limit on the largest task.
   - Look at per-task scores, not only the mean. A change that helps a few tasks a lot and hurts many a little is usually overfit. List the tasks that got worse and explain why.

2. Form one hypothesis and make one coherent change.
   - State the mechanism: why should this find good configurations earlier?
   - Prefer changes that generalize: surrogate calibration, exploration that decays as evidence grows, robust handling of ties, outliers, one-hot columns and duplicate configurations.
   - The budget is short. If early trials are weak in many dimensions, reduce exploration there (smoother prior, restricting candidates to the neighbourhood of the best points, a less optimistic acquisition). If late trials stall, increase it. Change one of these, not both.
   - Do not tune constants to the shown tasks. Give each changed constant a reason that does not depend on them.

3. Verify without running code when no tools are allowed.
   - Desk-check every array shape and every index mapping line by line. Trace one decision by hand with 5 observed rows, including the all-equal-scores case and a constant feature column.
   - Guard each numerical step (factorization failure, zero variance, non-finite values, underflow of the acquisition) and keep a fallback chain ending in a valid random index, so no exception can end an episode.
   - Keep cost linear in pending rows and do hyperparameter search only on the small observed-by-observed matrix. Keep everything deterministic given the seed; use no clocks.
   - Use only the permitted libraries. Say plainly in the rationale what was not tested.

4. Make a checkable prediction.
