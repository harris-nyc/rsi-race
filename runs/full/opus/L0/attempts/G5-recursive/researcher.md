# Research strategy (G4)

Goal: raise the mean anytime score on unseen tasks, not on the traces shown. Finding good configurations early counts as much as finding the best at all.

1. Diagnose before editing.
- Locate losses: early (weak picks after the warm start), late (stalls), or tied to task shape (many vs few configs or dims, flat vs peaked scores).
- Read traces column by column. Pair a good pick with a nearby bad one and note which columns differ, and by how much.
- Columns are scaled from the configurations, not from meaningful units. Check for values piled at a bound, discrete levels, binary flags and constants. Rule these out before blaming the model.
- For each pick, ask whether it was chosen for its mean or its variance. Repeated plateau hits from high-variance picks mean the model cannot rule regions out. Mean-driven picks that keep failing mean the model is wrong.
- Ask how far one observation's information travels. A product kernel only shares information between points close in every relevant column. Main effects need additive structure.
- Any component that adds prior variance changes where EI explores. Check it with all-tied scores, high d, corners and rare binary levels.
- Read the code, not the docstring. Recompute any claimed property, such as how sharp a weighting is, from the actual formula before building on it. A past revision failed on a premise the code did not support.
- Fix failures (crashes, timeouts, invalid indices) first, then weak choices.
- A change that helps a few tasks a lot and hurts many a little is overfit.

2. One hypothesis, one coherent change.
- State the mechanism: why does this find good configurations earlier?
- Lineage so far:
  - GP-EI on rank-normal scores;
  - quantile-warped inputs;
  - a relevance-weighted linear trend;
  - an additive first-order kernel with its own lengthscales and a fitted amplitude.
  Build on these. Revert one only if traces show it caused a loss.
- A new component must reduce to the previous policy when the data give no evidence for it: its fitted amplitude shrinks, or it is switched off on tied scores. Include an optimiser start near the previous solution.
- Prefer scale-free, data-driven handling (ranks, quantiles, marginal likelihood). Justify every constant without reference to the shown tasks.
- The bar is a plain GP with EI. Explain why your change beats it on unseen tasks.
- Feedback is binary and needs a margin, so cosmetic edits fail. Do not retry rejected ideas unless clearly different. If the last change's prediction failed on dev, suspect its mechanism.

3. Budget and validity.
- Per-call work over pending rows must be O(m log m) or better. Per-column loops cost d*m*k, so evaluate kernels on unique column levels and then index. Cap work for huge m*d with a seeded subset.
- Hyperparameter fitting must have a fixed small cost in k. The parameter count grows with d, so keep the step count fixed.
