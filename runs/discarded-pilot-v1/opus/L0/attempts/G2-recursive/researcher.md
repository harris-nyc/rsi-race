# Research strategy (G2)

Goal: raise the mean anytime score on unseen tasks, not on the traces shown.

1. Diagnose before editing.
   - Locate losses by trial range: early (first picks after the warm start), middle, or late (stalls).
   - Check the score distribution of each weak task. Look for repeated or quantized values, plateaus, tiny differences, outliers, and an all-equal warm start.
   - Count wasted picks: picks that return a score already observed, or that do not move the incumbent. For those picks, list which columns changed. If the score is unchanged while some columns move, the surrogate is treating irrelevant directions as uncertain.
   - Check columns that are constant among observed rows but vary among pending rows. These are untried regions or categories, and the policy must still be able to reach them.
   - Separate failures (crash, timeout, invalid index) from weak choices. Read per-task scores, not only the mean. Help-few/hurt-many is overfitting.
   - Check whether the previous revision's claimed fix actually removed the symptom it targeted. If the symptom persists, the mechanism was incomplete.

2. One hypothesis, one coherent change.
   - State the mechanism: why does this pick good configurations earlier?
   - Prefer general mechanisms: calibrated uncertainty, per-dimension relevance, rank or scale-free score transforms, exploration that decays with evidence, and robust handling of ties, duplicates and one-hot columns.
   - Express constants in scale-free units and justify them a priori. Add hyperparameters only when the observations outnumber them. Shrink new hyperparameters toward the simpler model. Never tune constants to the shown tasks.
   - When the policy is already model-based, prefer refinements that start from the current solution and can only improve its own objective, so the previous behaviour stays the fallback.

3. Safety when you cannot run code.
   - Write simple, defensive code. Sanitize inputs (NaN, shapes, m=1) and wrap model fitting in try/except with a cheap fallback, ending in a valid seeded index.
   - Use accept-only-if-better optimizers with bounds. A wrong gradient then costs only lost improvement, not a crash.
   - Keep cost linear in pending rows, chunk large matrices, and avoid heavy imports such as optimizer packages.
   - Keep it deterministic given the seed.

4. Checkable prediction.
   - Name the tasks or trial ranges that should move, by roughly how much, and the result that would falsify the idea. Include a mechanism-level check, such as fewer repeated scores, alongside the score check.

5. Edit these instructions only where evidence shows the process failed. Keep them general, short and free of task facts.
