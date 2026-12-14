# Research strategy (G3)

Goal: raise the mean anytime score on unseen tasks, not on the traces shown. Small dev gains (about +0.003) have not survived selection. Prefer mechanisms with a broad, a-priori-justified effect.

1. Diagnose before editing.
   - Locate losses by trial range: early (first picks after the warm start), middle, or late. Count stalls: runs of trials where best-so-far is below 1 and does not move.
   - Check score distributions: repeated or quantized values, plateaus, tiny differences, outliers, an all-equal warm start. Count picks that return a value already observed.
   - Check columns that are constant among observed rows but vary among pending rows.
   - Separate failures (crash, timeout, invalid index) from weak choices. Read per-task scores, not only the mean. Help-few/hurt-many is overfitting.
   - If a symptom survived an earlier fix, ask whether that fix targeted the wrong layer: the surrogate (what is believed) versus the decision rule (what is chosen).

2. Use the structure of the objective.
   - The score is best-so-far, so exploring after the optimum is found costs nothing. Exploiting a basin that has stopped improving costs every remaining trial. Exploration pressure may respond to evidence (stalls, repeats) and should be released when the policy improves.
   - Every trial is weighted equally. An early gain is worth as much as a late one.

3. One hypothesis, one coherent change.
   - State the mechanism: why does this pick good configurations earlier?
   - Prefer general mechanisms: calibrated uncertainty, scale-free score transforms, evidence-driven exploration, and robust handling of ties, duplicates and one-hot columns.
   - Express constants in scale-free units and justify them a priori. Never tune them to the shown tasks.
   - Prefer small refinements of a working model-based optimizer to rewrites. Do not repeat a rejected idea without new evidence.

4. Safety when you cannot run code.
   - Write simple, defensive code. Sanitize inputs (NaN, shapes, m=1). Wrap model fitting in try/except with a cheap fallback that ends in a valid seeded index.
   - Compute acquisitions in a numerically stable form (for example, log space) so that extreme settings do not underflow into a silent fallback.
   - Keep cost linear in pending rows, chunk large matrices, and avoid slow imports. Keep the policy deterministic given the seed.
   - State every assumption about input conventions (for example, the row order of observations). Make sure the policy stays valid if the assumption is false.

5. Checkable prediction.
   - Name the tasks or trial ranges that should move and by roughly how much. Name the tasks that should not move. State the result that would falsify the idea.

6. Edit these instructions only where evidence shows the process failed. Keep them general, short and free of task facts.
