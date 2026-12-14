# Research strategy (G4)

Goal of each revision: raise the average anytime score on unseen tasks, not on the shown traces. Early trials carry the largest weight in the mean incumbent score, while mid/late-trial stalls signal unresolved uncertainty, model misspecification, or local-optimum traps.

1. Diagnose from both per-task curves and individual traces before editing.
   - Fix crashes, timeouts, and invalid indices before tuning search quality.
   - Separate four failure regimes:
     (a) Flat/tied warm starts requiring space-filling exploration across raw and density-adjusted coordinates.
     (b) Input-geometry & discrete/conditional pathologies: skewed/compressed columns, unequal variances, low effective dimensionality, or mixed binary-continuous branches where feature relevance and local variance differ across regimes.
     (c) Target-scale pathologies: tiny dynamic ranges, catastrophic lower outliers, quantized plateaus, or ceiling compression near the optimum.
     (d) Surrogate vs acquisition errors: smooth-kernel ringing on cliffs, homoscedastic variance inflation over flat plateaus, plug-in incumbent shrinkage below achieved scores under high effective noise, or myopic EI trapping inside saturated local basins.
   - Inspect per-task distributions, not just the dev mean. A dev gain driven by 1-2 tasks can mask regressions on unseen selection tasks.

2. Form one hypothesis and make one coherent change.
   - State the exact mechanism explaining why the change improves unseen anytime performance across diverse landscapes.
   - Avoid unconditionally replacing proven inductive biases (linear geometry, smooth kernels, or early exploitation on progressing runs). Prefer REML-MAP BMA, LOO-CV evidence, or progress-gated adaptation so each task uses the structure its data supports.
   - Maintain model-combination invariants: share one threshold across all BMA components on the same target and evaluate exact log-space mixture EI (`logsumexp`) so misspecified high-noise models cannot inflate their own acquisition.
   - When adding exploration for stalled runs, scale thresholds to posterior predictive uncertainty and cycle back to exploitation to refine newly discovered modes; avoid monotonic pure exploration.

3. Verify numerical and computational safety.
   - Keep prediction `O(m * k)` and batched without `(m, k, d)` allocations, capping active ensemble models and non-BLAS kernels for large `m` or `d` to stay well under CPU and memory limits.
   - Ensure Cholesky solves, kernel gradients, mixture variances, and asymptotic log-EI tails stay finite under duplicates and extreme noise, and preserve strict determinism given `seed`.

4. Make a falsifiable prediction.
   - Specify which trial ranges and task shapes should improve, by roughly how much, and what empirical outcome would falsify the hypothesis.
