# Research strategy (G3)

Goal of each revision: raise the average anytime score on unseen tasks, not on the shown traces. Early trials carry the largest weight in the mean incumbent score, while late-trial stalls signal unresolved uncertainty, model misspecification, or local-optimum traps.

1. Diagnose from both per-task curves and individual traces before editing.
   - Check failures (crashes, timeouts, invalid indices) first and fix them before tuning search quality.
   - Distinguish the failure regime:
     (a) Flat/tied initial observations (zero variance or plateaus) requiring space-filling exploration across both raw and density-adjusted coordinates.
     (b) Input-geometry & feature-relevance pathologies: skewed/log-compressed columns aliased under linear [0, 1] scaling, unequal feature variances biasing isotropic priors, or low effective dimensionality trapped in high-noise isotropic local optima.
     (c) Target-scale pathologies: tiny dynamic ranges, catastrophic lower outliers, bimodal steps, or ceiling compression near the optimum.
     (d) Surrogate vs acquisition errors: smooth-kernel ringing/noise inflation on cliffs or discrete plateaus, mis-calibrated variance, or premature exploitation vs over-exploration.
   - Inspect per-task distributions, not just the dev mean. A large dev gain driven by 1-2 extreme tasks can mask regressions on unseen selection tasks.

2. Form one hypothesis and make one coherent change.
   - State the exact mechanism explaining why the change should improve unseen anytime performance across diverse landscapes.
   - Avoid unconditionally replacing a proven inductive bias (e.g., raw linear geometry or smooth kernels) to fix a dev-visible pathology. Prefer evidence-weighted Bayesian Model Averaging (REML marginal likelihood) or adaptive gating so each task uses the structural view supported by its data.
   - Maintain model-combination invariants: when averaging EI over a posterior mixture on the same target, use a single shared incumbent and exact log-space mixture EI (`logsumexp`) so high-noise misspecified components cannot inflate their own EI.
   - Align hyperparameter priors across compared models (matched correlation scales, standardized features, heavy-tailed ARD priors that resist small-k overfitting without blocking true sparsity).

3. Verify numerical and computational safety.
   - Keep prediction `O(m * k)` and batched without allocating `(m, k, d)` arrays, and cap active ensemble predictions/preprocessing for very large `m` or `d` to stay far below CPU and memory limits.
   - Ensure Cholesky solves and kernel derivatives tolerate duplicate points and extreme noise regimes, and evaluate all mixtures and acquisitions in log-space.
   - Preserve strict determinism given `seed`.

4. Make a falsifiable prediction.
   - Specify which trial ranges and task shapes should improve, by roughly how much, and what empirical outcome would falsify the hypothesis.

