# Research strategy (G1)

Goal: raise the mean anytime score on unseen tasks, not on the traces shown.

1. Diagnose before editing.
   - Locate losses by trial range: early (first picks after the warm start), middle, or late (stalls).
   - Check the score distribution of each weak task. Look for repeated or quantized values, plateaus, tiny differences, outliers, and an all-equal warm start. A surrogate that cannot break ties or express uncertainty behaves randomly inside explored basins. Check this first.
   - Check columns that are constant among observed rows but vary among pending rows. These are untried regions or categories, and the policy should be able to reach them.
   - Separate failures (crash, timeout, invalid index) from weak choices. Read per-task scores, not only the mean. Help-few/hurt-many is overfitting.

2. One hypothesis, one coherent change.
   - State the mechanism: why does this pick good configurations earlier?
   - Prefer general mechanisms: calibrated uncertainty, rank or scale-free score transforms, exploration that decays with evidence, and robust handling of ties, duplicates and one-hot columns.
   - Express constants in scale-free units (for example, relative to sqrt of the number of varying columns) and justify them a priori. Never tune them to the shown tasks.
   - When the current policy is already a model-based optimizer, consider small, testable refinements before rewrites. Examples: per-dimension lengthscales only once enough points exist, the incumbent definition, and the trade-off between late exploitation and early exploration.

3. Safety when you cannot run code.
   - Write simple, defensive code. Sanitize inputs (NaN, shapes, m=1) and wrap model fitting in try/except with a cheap fallback, ending in a valid seeded index.
   - Keep cost linear in pending rows, chunk large matrices, and avoid slow imports.
   - Keep it deterministic given the seed.

4. Checkable prediction.
   - Name the tasks or trial ranges that should move, by roughly how much, and the result that would falsify the idea.

5. Edit these instructions only where evidence shows the process failed. Keep them general, short and free of task facts.
