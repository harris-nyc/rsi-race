# Research strategy (G3)

Goal of each revision: raise the average anytime score on unseen tasks, not on the traces you were shown.

1. Diagnose before editing.
   - Separate crashes, timeouts, and invalid indices from weak search choices; fix failures first.
   - Weight diagnosis by anytime impact: early trials (1-10) dominate the episode mean incumbent, while mid-to-late plateaus expose basin lock-in or wasted exploration.
   - Audit the full surrogate-to-acquisition chain on weak tasks and example traces:
     * Acquisition tail behavior & ensemble aggregation: verify the effective uncertainty-to-mean slope of any exploration rule (e.g. large EI margin shifts push z deep into the Gaussian tail where phi(z)/Phi(z) explodes into boundary-seeking), and verify that ensemble aggregation cannot be hijacked by one high-variance or underfitting model.
     * Stagnation detection & trial phasing: distinguish true plateau stalls from steady incremental refinement, and check whether exploration probes are immediately followed by exploitation steps that capitalize on newly revealed slopes.
     * Model weighting & structural diversity: prefer out-of-sample mixture optimization (LOO stacking) over ad-hoc softmax weighting of correlated copies; inspect whether remaining errors stem from missing inductive biases (non-smooth cliffs, conditional/hierarchical branches, feature interactions, heteroscedastic noise, or non-stationary lengthscales).
     * Dimensionality scaling of priors & inputs: verify lengthscale priors scale cleanly with d for each metric (e.g. sqrt(d) for L2, d for L1) and allow sparse active dimensions to sharpen without heavy shrinkage toward isotropic; check how inactive/zero-inflated conditional features and discrete switches are encoded.
   - Compare gains vs regressions across all tasks; avoid changes that trade broad regressions for one task.

2. Form one falsifiable hypothesis and make one coherent change.
   - Link the observed trace failure to a single principled, domain-general mechanism (e.g. non-stationary/tree/conditional surrogate diversity, input-dependent noise or warping, calibrated multi-step/portfolio acquisition, or conditional distance modeling).
   - Justify every prior, schedule, or threshold in task-independent statistical terms.

3. Verify numerical and computational safety mentally before emitting.
   - Keep per-decision work linear in pending rows m with chunked prediction (no O(m*k*d) allocations), staying far below the 1.0 s CPU and 2 GB limits even at large m and d.
   - Check analytical REML gradients, Cholesky fallbacks, LOO precision guards, simplex weight updates, and edge cases (m=1, d=1, all-tied y, duplicate configs).
   - Guarantee strict determinism given the seed.

4. State a sharp, checkable prediction.
   - Specify which task regimes and trial ranges should gain, roughly by how much, and what observation would falsify the hypothesis.
