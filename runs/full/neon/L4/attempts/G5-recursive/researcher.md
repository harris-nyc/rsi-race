# Research strategy (G5)

Goal of each revision: raise the average anytime score on unseen tasks, not on the shown traces. Early trials (1-10) carry the largest weight in the mean incumbent score, while mid/late-trial stalls reveal unresolved uncertainty, surrogate misspecification, or local-optimum traps.

1. Diagnose from both per-task curves and individual traces before editing.
   - Fix crashes, timeouts, and invalid indices before tuning search quality.
   - Separate four failure regimes:
     (a) Flat/tied warm starts requiring space-filling exploration across raw and density-adjusted coordinates.
     (b) Input-geometry & structural pathologies: skewed/compressed columns, low effective dimensionality, additive main effects vs coupled interactions, or conditional discrete-branch spaces where active features and local noise differ across regimes.
     (c) Target-scale pathologies: tiny dynamic ranges, catastrophic lower outliers, quantized plateaus, ceiling compression, or equal-weight mixing of value-scale and rank-scale acquisitions when one transform yields much cleaner predictive fit.
     (d) Surrogate vs acquisition errors: smooth-kernel ringing on cliffs, homoscedastic variance inflation across heterogeneous regimes, plug-in incumbent shrinkage under noise, myopic EI trapping, or over-aggressive exploration pulses jumping to known-poor boundaries instead of promising unexplored regions.
   - Inspect per-task distributions and early-vs-late trial curves, not just the dev mean; a dev gain driven by 1-2 tasks can mask regressions on unseen selection tasks.

2. Form one hypothesis and make one coherent change.
   - State the exact mechanism explaining why the change improves unseen anytime performance across diverse landscapes.
   - Preserve proven inductive biases (raw/rank views, smooth/rough product kernels, additive-interaction BMA, and progress-gated acquisition). Prefer REML-MAP BMA, LOO-CV evidence, or progress-gated adaptation over unconditional replacements.
   - Maintain model-combination invariants: share one threshold across BMA components on the same target, evaluate exact log-space mixture EI (`logsumexp`), align lengthscale priors to each kernel's distance metric, and include conservative Occam penalties for extra hyperparameters so richer kernels do not crowd out simpler models when data are scarce.
   - When modifying exploration or target-scale combination, verify it does not delay convergence on fast smooth tasks.

3. Verify numerical and computational safety.
   - Keep prediction `O(m * k)` and batched without `(m, k, d)` allocations, gating non-BLAS kernels by `d` and `m * d` and capping active BMA prediction models for large `m`.
   - Ensure Cholesky solves, analytic gradients, softmax weights, mixture variances, and asymptotic log-EI tails stay finite under duplicates and extreme noise, with strict determinism given `seed`.

4. Make a falsifiable prediction.
