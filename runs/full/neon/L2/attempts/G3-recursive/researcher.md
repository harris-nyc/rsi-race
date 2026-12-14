# Research strategy

Goal of each revision: raise the average anytime score on unseen tasks, not on the traces you were shown.

1. Diagnose before editing.
   - Separate crashes, timeouts and invalid indices from weak search decisions. Fix failures first.
   - Inspect per-task incumbent curves and traces to locate where ground is lost:
     * Early trials: slow climb after warm start, flat/tied initial targets, or over-exploration.
     * Mid/late trials: stalling on discrete plateaus or noisy local modes, or under-exploring unobserved feature slices.
     * Geometry and scale: skewed features, columns constant in observed rows but active in pending rows, mixed binary/conditional/continuous spaces, high dimension, tiny target ranges, heavy skew, or extreme low outliers.
   - Separate uncertainty collapse (single-point hyperparameter fits, plug-in noisy incumbents ignoring covariance with observed points) from structural misspecification (kernel smoothness, missing interactions or trend, categorical distance) and acquisition failure (myopia, underflow, poorly calibrated exploration).
   - Check per-task breadth, not just the mean. A change that helps a few tasks while hurting many is likely overfit.

2. Form one hypothesis and make one coherent change.
   - Never bundle multiple independent changes in one revision; a harmful secondary edit can mask or reverse a genuine gain.
   - Before replacing a proven component (such as an outlier-robust target warp), verify from early-trial traces whether the failure already occurs before that component could cause it.
   - Prefer scale-invariant, dimension-aware, principled improvements (exact marginalization, proper priors, calibrated uncertainty, well-founded kernels or acquisitions) over ad-hoc heuristics or tuned thresholds.
   - When moving from point estimates to posterior integration, verify prior tail behavior so extreme hyperparameter draws cannot dominate expectation-based acquisitions.

3. Respect resource and correctness limits without execution tools.
   - Keep cost linear in pending rows m and small in observed rows k; scale sample counts and chunking with m so memory and CPU stay well below 1.0 s even at m > 20,000 and large d.
   - Mentally verify every array shape, analytical gradient sign, Cholesky/eigen fallback, overflow guard, tie-break, determinism from seed, and edge case (m=1, d=1, all-constant features or targets, exact duplicates, extreme floats).

4. Make a falsifiable prediction.
   - Specify which trial ranges or task regimes should improve, roughly by how much, and what outcome would falsify the hypothesis.

5. Refine these instructions only when a recurring methodological blind spot appears. Keep them concise, general, and free of task-specific facts.
