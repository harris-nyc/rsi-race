# Research strategy (G4)

Goal: raise the mean anytime score on unseen tasks, not on the traces shown. Finding good configurations early counts as much as finding the best at all.

1. Diagnose before editing.
- Locate the losses:
  - early: weak picks after the warm start;
  - late: stalls;
  - by task shape: many or few configs, many or few dims, flat, peaked or tied scores.
- Read traces coordinate by coordinate. Put a good pick next to a nearby bad pick and see which columns differ.
- Inputs are scaled from the configurations. Check columns for:
  - values piled near one bound;
  - discrete levels;
  - binary or one-hot flags;
  - constants.
- Count exact repeats of one score. A large tied plateau is a structural failure mode, not noise.
- For each pick, ask whether it was chosen for its mean or for its variance.
  - Plateau hits from variance-driven picks: the model cannot rule regions out.
  - Mean-driven picks that keep failing: the model is wrong.
- If picks copy the incumbent on some columns and move on others, ask which column the model credits for the incumbent's success.
- Audit hyperparameter coupling. If one parameter plays two roles, the marginal likelihood trades them off and distorts both. Check every softmax or normaliser for its effective temperature: does it collapse onto one column?
- Any component that adds prior variance changes where EI explores. Check it with all-tied scores, in high d, at corners and on rare binary levels.
- Fix failures first (crashes, timeouts, invalid indices), then weak choices.
- A change that helps a few tasks a lot and hurts many a little is overfit.

2. One hypothesis, one coherent change.
- State the mechanism: why will this find good configurations earlier?
- Lineage so far:
  - GP-EI on rank-normal scores;
  - quantile-warped inputs;
  - a linear trend in the kernel;
  - trend weights decoupled from the lengthscales (own logits, Gaussian prior, uniform at zero).
- Build on these. Revert one only if traces show it caused a loss.
- A new component must reduce to the previous policy when the data give no evidence for it.
- Prefer scale-free, data-driven handling (ranks, quantiles, marginal-likelihood fits). Justify every constant without reference to the shown tasks.
- The bar is a plain GP with EI. Explain why your change beats it on unseen tasks.
- Promotion feedback is binary and needs a margin. Cosmetic edits will not pass. Do not retry failed ideas unless the new version is clearly different.
- If promotion was refused, suspect the last change's interaction with the others before adding more.

3. Respect the budget and stay valid.
- Per-call work over pending rows: O(m log m) or better.
- Hyperparameter fitting: fixed small cost in k.
- Derive analytic gradients by hand. Re-check every term and its sign, including softmax Jacobians.
- Be deterministic given the seed.
- Keep a fallback chain (simpler model, then seeded random), and check the final index.
