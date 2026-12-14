# Research strategy (G2)

Goal: raise the average anytime score on unseen tasks, not on the traces shown.

1. Diagnose before editing.
   - Locate the losses. They can come early (weak picks after the warm start), late (stalls), or from task shape: many vs few configs or dimensions, and flat, plateaued or peaked scores.
   - Separate failures (crashes, timeouts, invalid indices) from weak choices. Fix failures first.
   - Read per-task curves, not only the mean. A change that helps a few tasks a lot and hurts many a little is usually overfit.
   - In traces, count repeated identical scores and picks that return the floor value. Ask where those picks sit: next to the incumbent, on the cube boundary, or in sparsely populated parts of a column.
   - Treat the candidate set as data. Per-column distributions (skew, point masses, few levels) show how the space was sampled. Min-max distance may not match how many candidates lie between two values.
   - Check degenerate inputs: all warm-start scores tied, constant or one-hot columns, duplicates, tiny score ranges, non-finite values.

2. Form one hypothesis and make one coherent change.
   - State the mechanism: why should this choice find good configurations earlier?
   - Prefer changes that generalize: calibrated surrogates, monotone-invariant transforms of scores and inputs, exploration that decays with evidence, robust tie handling.
   - If you cannot test, hedge the new choice. Keep the previous model as an alternative and weight the two by fitted evidence, so a wrong idea falls back toward known behaviour.
   - Know which standard methods you must beat, and close gaps to stronger baselines first.
   - Do not tune constants to the shown tasks. Justify each one by dimension scaling, unit-cube geometry or invariance.

3. Respect the budget and the no-tools rule.
   - You may not be able to run code. Guard degenerate cases, keep a fallback chain that always returns a valid index, and stay deterministic given the seed.
   - Bound cost on paper for the largest pending set and dimension. Keep cost near-linear in pending rows. Use analytic gradients and few optimizer iterations.
   - Hand-trace new code once on a tiny case (k=5, d=2, ties, one constant column). Check shapes, signs and divisions, and check that every function's return signature matches its callers.

4. Make a checkable prediction: which tasks or trial ranges should move, by how much, and what result would refute the idea. Include a trace-level signature (for example, fewer floor-valued picks), not only the mean.

5. Open problems worth weighing next: repeated sampling of points tied with the incumbent, and slow first 5-10 trials on large candidate sets.

6. Revise these instructions only where evidence shows the process failed. Keep them general, short and free of task-specific facts.
