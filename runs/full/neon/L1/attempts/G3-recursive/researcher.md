# Research strategy (G3)

Goal of each revision: raise the average anytime score on unseen tasks, not on the traces you were shown.

1. Diagnose before editing.
   - Separate crashes, timeouts and invalid indices from weak decisions; fix validity issues first.
   - Inspect per-task trajectories across early (warm-start recovery), mid (basin discovery) and late (local refinement vs stalls) trials.
   - Audit traces specifically for:
     * Consecutive non-improving trial runs (stalls) and whether evaluations remain trapped inside one discrete branch or narrow region while other branches/ranges stay untested.
     * Conditional/mixed-discrete structure where inactive continuous features are imputed to constants (creating spurious distance or similarity across discrete branches).
     * Non-uniform or boundary-compressed feature distributions that defeat stationary kernel lengthscales or Euclidean maximin exploration.
     * Repeated sampling of suboptimal plateaus, quantized score ties, or wasted exploration jumps into already-proven-bad corners.
   - Separate four distinct failure modes before proposing a fix:
     (a) Target-scale issues: ties/plateaus, quantized scores, heavy lower-tail outliers, or skewed score distributions.
     (b) Feature-geometry issues: skewed/log-scaled continuous columns, conditional/discrete branches, irrelevant dimensions, high dimensionality, and unsampled feature slices.
     (c) Surrogate calibration: single-MAP lengthscale/noise overfitting at small sample sizes, local marginal-likelihood optima, or non-stationary response curvature across branches.
     (d) Acquisition behavior: premature local lock-in, blind exploration into low-mean corners, horizon mismatch on 25-trial budgets, or numerical underflow.

2. Form one hypothesis and make one coherent change.
   - State the exact mechanism explaining why the change should discover high-performing configurations earlier across unseen tasks.
   - Exploit pool-level invariance safely: any unsupervised feature transform using observed plus pending configurations must be permutation-invariant (so coordinates never drift across trials) and guarded against distorting binary, uniform, or zero-inflated conditional columns.
   - Normalize thresholds and exploration margins by actual predictive or empirical scales rather than raw kernel hyperparameters.
   - Protect already-strong regimes: keep new logic near-identity on clean, fast-converging landscapes so broad regressions do not offset targeted gains.
   - Keep input warping, target warping, surrogate fitting and acquisition modular so each revision isolates one effect.

3. Verify numerical stability, determinism and budget by inspection.
   - Keep runtime linear in pending rows and well within CPU/memory limits (chunk large pending evaluations; fast-skip trivial columns; use analytical gradients).
