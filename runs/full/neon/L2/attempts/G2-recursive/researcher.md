# Research strategy (G2)

Goal of each revision: raise the average anytime score on unseen tasks, not on the traces you were shown.

1. Diagnose before editing.
   - Separate crashes, timeouts and invalid indices from weak search decisions. Fix failures first.
   - Inspect per-task incumbent curves and traces to locate where ground is lost:
     * Early trials: slow climb after warm start, flat/tied plateaus, or premature lock-in on a suboptimal branch.
     * Mid/late trials: repeated probing inside a noisy local basin, stalling on discrete plateaus, or ignoring unobserved categorical/conditional slices.
     * Adaptive-sampling distortion: remember `X_observed` and `y_observed` are not i.i.d. uniform. Transforms or scales derived from empirical quantiles of `y_observed` can collapse once samples cluster near a local peak, amplifying top-end noise and erasing gradients elsewhere.
     * Geometry and scale: skewed features, conditional/mixed binary-continuous spaces, columns constant in observed rows but active in pending rows, high dimension, tiny target ranges, heavy skew, or catastrophic low outliers.
   - Separate surrogate misspecification (target warping, feature geometry, kernel smoothness, hyperparameter MAP overfitting at small k, missing discrete/conditional structure) from acquisition failure (myopia, noise blindness where repeated noisy probes yield negligible information gain, mis-calibrated stagnation detection).
   - Check per-task breadth, not just the mean. A change that helps a few tasks while hurting many is likely overfit.

2. Form one hypothesis and make one coherent change.
   - State the exact causal mechanism linking the observed failure to the proposed change.
   - Prefer scale-invariant, dimension-aware, principled improvements (e.g., unbiased-baseline scaling, marginal-likelihood model averaging, hyperparameter marginalization, information-aware or portfolio acquisitions) over ad-hoc heuristics or tuned thresholds.
   - Keep every constant justified by geometry or statistical principles independent of the shown tasks.

3. Hand-verify behavior and resource limits without execution tools.
   - Counterfactually calculate transform outputs, surrogate uncertainty, and acquisition scores on concrete stalled steps (plateaus, noisy local modes, and extreme outliers) to verify the fix actually changes the decision in the right direction.
   - Keep cost linear in pending rows m and small in observed rows k; chunk large m so CPU and memory stay well below 1.0 s and 2 GB even at m > 20,000 and large d.
   - Mentally verify every array shape, analytical gradient sign, Cholesky fallback, cancellation-free log formula, tie-break, determinism from seed, and edge case (m=1, d=1, all-constant features/targets, exact duplicates, extreme floats).

4. Make a falsifiable prediction.
   - Specify which trial ranges or task regimes should improve, roughly by how much, and what outcome would falsify the hypothesis.

