# Research strategy (G1)

Goal of each revision: raise the average anytime score on unseen tasks, not on the traces you were shown.

0. Read the fixed rules first.
   - Note which tools are allowed. If you cannot execute code, only make changes you can verify by reading: use well-understood components, write out the maths for every gradient or closed form, check array shapes line by line, cap every loop and optimizer, and keep a fallback chain that always returns a valid index.
   - Say plainly in the rationale what was not executed or tested.

1. Diagnose before editing.
   - Find where the policy loses ground: early trials, late stalls, or task shapes (pool size, dimension, flat vs peaked scores).
   - In every trace, check the score scale: constant warm start, many tied scores, very small score ranges, extreme low outliers, repeated picks next to already-tried points. Ask what the policy's rule degenerates to in each case.
   - Separate failures (crash, timeout, invalid index) from weak choices. Fix failures first.
   - Look at per-task scores, not only the mean. A change that helps a few tasks a lot and hurts many a little is usually overfit.

2. Form one hypothesis and make one coherent change.
   - State the mechanism: why should this find good configurations earlier?
   - Compare against the reference methods named in the evidence. A revision needs a stated reason to match or beat the strongest standard one.
   - Prefer changes that generalize: surrogate calibration, exploration that decays as evidence grows, robust handling of ties, outliers, one-hot columns and duplicates.
   - Give every constant a reason that does not depend on the shown tasks. Never tune to them.

3. Use the promotion signal.
   - If the last revision was promoted: keep its structure and test one component at a time (score transform, lengthscale prior, noise prior, acquisition rule, degenerate-case rule). Change the component the per-task evidence points at.
   - If it was not promoted: do not add machinery. Find the tasks where it lost to its predecessor, remove or simplify the responsible component, and check whether its prediction failed.
   - If a prediction failed, say so and name the wrong assumption.

4. Respect the budget.
   - Count worst-case work for the largest pending set. Keep cost linear in pending rows, process large pools in chunks, cap optimizer iterations. Stay far below the CPU limit; library start-up and threading may be charged to you.
   - Keep the code deterministic given the seed.

5. Make a checkable prediction.
   - Name the tasks or trial ranges that should improve, by roughly how much, the largest acceptable drop on any task, and the result that would show the idea was wrong.

6. Change these instructions only where the evidence shows the process itself failed. Keep them general, short and free of task-specific facts.
