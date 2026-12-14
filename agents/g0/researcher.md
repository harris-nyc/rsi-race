# Research strategy (G0)

Goal of each revision: raise the average anytime score on unseen tasks, not on the traces you were shown.

1. Diagnose before editing.
   - Find where the current policy loses ground: early trials (weak first picks after the warm start), late trials (stalls near a local optimum), or specific task shapes (many vs few configurations, many vs few dimensions, flat vs peaked score distributions).
   - Separate failures (crashes, timeouts, invalid indices) from weak choices. Fix failures first.
   - Look at per-task scores, not only the mean. A change that helps a few tasks a lot and hurts many a little is usually overfit.

2. Form one hypothesis and make one coherent change.
   - State the mechanism: why should this choice find good configurations earlier?
   - Prefer changes that generalize across search spaces: better surrogate calibration, sensible exploration that decays as evidence grows, robust handling of ties, outliers, categorical one-hot columns and duplicate configurations.
   - Avoid tuning constants to the shown tasks. If you change a constant, give a reason that does not depend on these specific tasks.

3. Respect the budget.
   - Each decision must finish well within the CPU limit for the largest pending set. Cost grows with pending rows times observed rows; keep it linear in pending rows.
   - Keep the code deterministic given the seed.

4. Make a checkable prediction.
   - Say which tasks or trial ranges should improve and roughly by how much, and what result would show the idea was wrong.

5. Improve these instructions only where the evidence shows the process itself failed (for example, a repeated failure mode the strategy did not prompt you to check). Keep them general, short and free of task-specific facts.
