# Research strategy (G4)

Goal of each revision: raise the average anytime score on unseen tasks, not on the traces you were shown.

1. Diagnose before editing.
   - Separate crashes, timeouts and invalid indices from weak search decisions. Fix failures first.
   - Inspect per-task incumbent curves and traces to locate where regret concentrates:
     * Early trials: slow climb after warm start, flat/tied initial targets, plateaus, or wasted exploration.
     * Mid/late trials: lock-in on local modes or conditional branches, or slow discovery in high dimension.
     * Geometry and scale: skewed features, columns constant in observed rows but active in pending rows, mixed discrete/continuous spaces, high dimension, tiny target ranges, heavy skew, or extreme low outliers.
   - Quantitatively separate surrogate misspecification (input/output warping, kernel family, hyperparameter overfitting at small k, noise calibration) from acquisition myopia (check whether a dense local mode with moderate uncertainty still outscores an unvisited region with lower mean and high uncertainty under the current acquisition).
   - Protect breadth and anytime climbing: avoid changes that trade early gains on smooth/high-dimensional tasks for modest gains on a few difficult tasks.

2. Form one hypothesis and make one coherent change.
   - Isolate a single high-leverage mechanism per revision rather than bundling multiple coupled edits that mask cause and effect or break components that already work well.
   - State the exact quantitative mechanism linking the observed failure to the proposed change.
   - Prefer scale-invariant, dimension-aware, principled improvements (e.g., marginal-likelihood model averaging, proper priors, calibrated uncertainty, progress-conditioned portfolio acquisitions) over ad-hoc thresholds.
   - In stateless policies, measure progress and stagnation relative to actual search trials rather than raw row indices that include the initial design.

3. Respect resource and correctness limits without execution tools.
   - Keep cost linear in pending rows m and small in observed rows k; chunk large m so memory and CPU stay well below 1.0 s even at m > 20,000 and large d.
   - Mentally verify every array shape, analytical gradient sign, Cholesky fallback, tie-break, determinism from seed, and edge case (m=1, d=1, constant features or targets, exact duplicates, extreme floats).

4. Make a falsifiable prediction.
   - Specify which trial ranges or task regimes should improve, roughly by how much, and what outcome would falsify the hypothesis.

5. Refine these instructions only when a recurring methodological blind spot appears. Keep them concise, general, and free of task-specific facts.
