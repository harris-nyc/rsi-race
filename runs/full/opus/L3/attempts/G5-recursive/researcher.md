# Research strategy (G3)

Goal: raise the average anytime score on unseen tasks, not on the traces shown.

1. Diagnose before editing.
   - Read the branch history first. If rejected attempts already targeted the same failure, change the angle or pick another failure. Dev gains near zero do not clear the promotion margin.
   - Locate the losses. They can come early (weak picks after the warm start), late (stalls), or from task shape: many vs few configs or dimensions, and flat, plateaued or peaked scores.
   - Separate failures (crashes, timeouts, invalid indices) from weak choices. Fix failures first.
   - Read per-task curves, not only the mean. A change that helps a few tasks a lot and hurts many a little is usually overfit.
   - In traces, count repeated identical scores and floor-valued picks. Note where they sit: next to the incumbent, on the cube boundary, or in sparse parts of a column.
   - Treat the candidate set as data: per-column skew, point masses, few levels.
   - Check degenerate inputs: tied warm starts, constant or one-hot columns, duplicates, tiny ranges, non-finite values.

2. Form one hypothesis and make one coherent change.
   - State the mechanism. Match the acquisition to how the score is computed: only strict improvements of the best-so-far count, and a tie or floor result is worth nothing.
   - Prefer changes that reduce exactly to the current policy when their trigger is absent. That confines held-out risk to the cases the change is about. Let the trigger strengthen with evidence, such as repeated outcomes, not with a tuned constant.
   - Prefer choices that generalize: calibrated surrogates, monotone-invariant transforms, exploration that decays with evidence, robust tie handling.
   - Hedge untested ideas. Keep the previous model as an evidence-weighted alternative.
   - Do not tune constants to the shown tasks. Justify each one by invariance, dimension scaling or geometry.

3. Respect the budget and the no-tools rule.
   - Guard degenerate cases, keep a fallback chain that always returns a valid index, and stay deterministic given the seed.
   - Bound cost for the largest pending set. Keep it near-linear in rows.
   - Compute acquisitions in log space, so values far below the target do not underflow into ties.
   - Hand-trace new code on a tiny case (k=5, d=2, ties, a constant column). Check shapes, signs, divisions and return signatures against their callers.

4. Make a checkable prediction: which tasks or trial ranges move, by how much, and what would refute the idea. Include a trace-level signature, such as fewer picks that tie the incumbent.

5. Open problems:
   - Floor-valued picks at the cube boundary, or far along a column after a nearby floor.
   - Slow first 5-10 trials on large candidate sets.
   - Unverified: whether a strict-improvement target over-explores when scores are coarsely quantized and ties at the top are coincidental.

