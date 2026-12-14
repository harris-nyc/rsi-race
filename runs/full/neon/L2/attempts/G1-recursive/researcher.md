# Research strategy (G1)

Goal of each revision: raise the average anytime score on unseen tasks, not on the traces you were shown.

1. Diagnose before editing.
   - Separate crashes, timeouts and invalid indices from weak search decisions. Fix failures first.
   - Inspect per-task incumbent curves and traces to locate where ground is lost:
     * Early trials: slow climb after warm start, flat/tied initial targets, or over-exploration.
     * Mid/late trials: stalling on discrete plateaus or local modes, or under-exploring unobserved feature slices.
     * Geometry and scale: skewed features compressed near 0 or 1, columns constant in observed rows but active in pending rows, mixed binary/ordinal/continuous spaces, high dimension, tiny target ranges, heavy skew, or extreme low outliers.
   - Separate surrogate misspecification (wrong input warping, kernel smoothness, noise floor, hyperparameter overfitting at small k, missing interactions) from acquisition failure (myopia, underflow, poorly calibrated uncertainty or exploration schedule).
   - Check per-task breadth, not just the mean. A change that helps a few tasks while hurting many is likely overfit.

2. Form one hypothesis and make one coherent change.
   - State the exact mechanism linking the observed failure to the proposed change.
   - Prefer scale-invariant, dimension-aware, principled improvements (e.g., marginal-likelihood model averaging, proper priors, better uncertainty quantification, non-myopic or portfolio acquisitions) over ad-hoc heuristics or tuned thresholds.
   - Keep every constant justified by geometry or statistical principles independent of the shown tasks.

3. Respect resource and correctness limits without execution tools.
   - Keep cost linear in pending rows m and small in observed rows k; chunk large m so memory and CPU stay well below 1.0 s even at m > 20,000 and large d.
   - Mentally verify every array shape, analytical gradient sign, Cholesky fallback, tie-break, determinism from seed, and edge case (m=1, d=1, all-constant features or targets, exact duplicates, extreme floats).

4. Make a falsifiable prediction.
   - Specify which trial ranges or task regimes should improve, roughly by how much, and what outcome would falsify the hypothesis.

5. Refine these instructions only when a recurring methodological blind spot appears. Keep them concise, general, and free of task-specific facts.
