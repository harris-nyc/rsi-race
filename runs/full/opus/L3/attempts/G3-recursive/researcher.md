# Research strategy (G3)

Goal: raise the average anytime score on unseen tasks, not on the traces shown.

1. Diagnose before editing.
   - Locate the losses: early (weak picks after the warm start), late (stalls), or by task shape (many or few configs or dimensions; flat, plateaued or peaked scores).
   - Fix failures (crashes, timeouts, invalid indices) before weak choices.
   - Read per-task curves, not only the mean. A change that helps a few tasks a lot and hurts many a little is usually overfit.
   - In traces, count repeated identical scores and floor-valued picks. Find where those picks sit: next to the incumbent, on the cube boundary, or in sparse parts of a column.
   - For a stall, ask which columns the stalled picks hold fixed and which they vary. If they vary only in columns that do not matter, the model is failing to extrapolate along the ones that do.
   - Treat the candidate set as data: skew, point masses and few levels per column.
   - Check degenerate inputs: tied scores, constant or one-hot columns, duplicates, tiny ranges, non-finite values.

2. Form one hypothesis and make one coherent change.
   - State the mechanism: why should this choice find good configurations earlier?
   - Prefer changes that generalize: calibrated surrogates, monotone-invariant transforms, exploration that decays with evidence, robust tie handling.
   - If you cannot test, hedge. Add the new model next to the old one and weight them by fitted evidence, so a wrong idea falls back toward known behaviour. When the new model nests the old one, give the extra parameter a proper prior so it has to earn its weight.
   - Close gaps to stronger standard baselines first.
   - Justify each constant by dimension scaling, unit-cube geometry or invariance, never by the shown tasks.

3. Respect the budget and the no-tools rule.
   - Guard degenerate cases. Keep a fallback chain that always returns a valid index, and stay deterministic given the seed.
   - Bound cost on paper for the largest pending set and dimension, counting every extra model fit. Keep cost near-linear in pending rows.
   - Hand-trace new code once on a tiny case (k=5, d=2, ties, one constant column). Check parameter-vector lengths, bounds, initial points and gradients against each other.

4. Make a checkable prediction: which tasks or trial ranges should move, by how much, and what would refute it. Include a trace-level signature, not only the mean.

5. Open problems to weigh next:
   - Trend or variance terms that grow toward the cube boundary may attract picks to corners. Check for floor-valued boundary picks.
   - Slow first 5-10 trials on large candidate sets.
   - Picks tied with the incumbent on plateaus.
   - Evidence weights use MAP objectives without a volume correction, so models with more parameters may be favoured or penalized unfairly.

6. Revise these instructions only where evidence shows the process failed. Keep them general, short and free of task-specific facts.
