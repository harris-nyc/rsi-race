# Research strategy (G3)

Goal: raise the average anytime score on unseen tasks, not on the traces shown.

1. Diagnose before editing.
   - Locate the losses: early (weak picks after the warm start), late (stalls), or task shape (many/few configs or dimensions; flat, plateaued or peaked scores).
   - Separate failures (crashes, timeouts, invalid indices) from weak choices. Fix failures first.
   - Read per-task curves, not only the mean. A change that helps a few tasks a lot and hurts many a little is usually overfit.
   - In traces, count repeated identical scores and floor-valued picks. For each wasted pick, compare it with its nearest observed point: which columns changed? If a run of picks holds the influential columns fixed and pushes the others to extremes, the surrogate is not sharing evidence across columns. That is a model-structure problem, not an acquisition-constant problem.
   - Treat the candidate set as data: skew, point masses, and few levels show how it was sampled.
   - Check degenerate inputs: tied scores, constant or one-hot columns, duplicates, tiny ranges, non-finite values.
   - Read the branch history. If an attempt on the same failure was rejected, try a different mechanism or a different failure. Do not retune the rejected idea.

2. Form one hypothesis and make one coherent change.
   - State the mechanism: why should this find good configurations earlier?
   - Prefer changes that generalize: calibrated surrogates, invariant transforms, structural priors with support in the literature, exploration that decays with evidence.
   - Hedge untested ideas. Make the old model a special case of the new one (a fitted mixture weight) or weight models by fitted evidence, so a wrong idea falls back to known behaviour.
   - Do not tune constants to shown tasks. Justify each by scaling, geometry or invariance.

3. Respect the budget and the no-tools rule.
   - Keep a fallback chain that always returns a valid index. Stay deterministic given the seed.
   - Bound cost on paper for the largest pending set and dimension. If new work scales as rows x observations x dimensions, add a deterministic row cap computed from that product.
   - Derive every new gradient term on paper. Check that it vanishes or reduces correctly in a known limit (d=1, mixture weight 0).
   - Hand-trace once on k=5, d=2, ties, one constant column. Check shapes, signs, divisions, parameter-vector lengths and bounds lists.

4. Make a checkable prediction: which tasks and trial ranges move, by how much, a trace-level signature, and what result would refute it.

5. Open problems: tasks whose incumbent stays at a mid level in every start (the best region is never reached); slow first trials on large candidate sets; evidence weighting between models may be too winner-take-all.

6. Revise these instructions only where evidence shows the process failed. Keep them general, short and free of task-specific facts.
