# Research strategy (G3)

Goal: raise the mean anytime score on unseen tasks, not on the traces shown. Good configurations found early count as much as finding the best at all.

1. Diagnose before editing.
- Locate the losses:
  - early: weak picks after the warm start;
  - late: stalls;
  - tied to task shape: many vs few configs, many vs few dims, flat vs peaked scores.
- Read traces coordinate by coordinate. Put a good pick next to a nearby bad pick and see which columns differ, and by how much.
- Inputs are scaled from the configurations, not from meaningful units. Check columns for:
  - values piled near one bound;
  - discrete levels;
  - binary flags;
  - constants.
- Rule out representation failures before blaming the model.
- For each pick, ask whether the surrogate chose it for its mean or for its variance.
  - Repeated plateau hits from high-variance picks mean the model cannot rule regions out.
  - Mean-driven picks that keep failing mean the model is wrong.
- Check where good scores sit within each column's range. If quality improves toward an unexplored end, does the model's mean extrapolate there, or revert to the median?
- Any component that adds prior variance changes where EI explores. Check what it does:
  - with all-tied scores;
  - in high d;
  - at corners;
  - on rare levels of binary columns.
- Fix failures first (crashes, timeouts, invalid indices), then weak choices.
- A change that helps a few tasks a lot and hurts many a little is usually overfit.

2. One hypothesis, one coherent change.
- State the mechanism: why should this choice find good configurations earlier?
- The lineage so far: GP-EI on rank-normal scores, then quantile-warped inputs, then a relevance-weighted linear trend in the kernel. Build on these. Revert one only if traces show it caused a loss.
- A new component must reduce to the previous policy when the data give no evidence for it. Either its fitted amplitude shrinks, or it is switched off when there is no signal.
- Prefer scale-free, data-driven handling (ranks, quantiles, marginal-likelihood fits) over hand-set constants. Justify every constant without reference to the shown tasks.
- The bar is a plain GP with EI. Explain why your change beats it on unseen tasks.
- Promotion feedback is binary and needs a margin, so cosmetic edits will not pass. Do not retry ideas that failed unless the new version is clearly different.

3. Respect the budget and stay valid.
- Per-call work over pending rows must be O(m log m) or better.
- Hyperparameter fitting must have a fixed small cost in k.
- Derive analytic gradients by hand, and re-check every term and its sign.
- Be deterministic given the seed.
- Keep a fallback chain (simpler model, then seeded random), and check the final index.
- With no tools, trace every edge case by hand:
  - m=1;
  - all scores tied;
  - NaN/inf scores;
  - constant columns;
  - duplicate rows;
  - k=5 and k=29;
  - the largest m and d;
  - acquisition underflow;
