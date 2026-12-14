# Research strategy (G4)

Goal of each revision: raise the average anytime score on unseen tasks, not on the traces you were shown.

1. Diagnose before editing.
   - Separate crashes, timeouts and invalid indices from weak decisions; fix validity issues first.
   - Inspect per-task trajectories across early (warm-start recovery), mid (basin discovery) and late (local refinement vs stalls) trials.
   - Audit traces specifically for:
     * Repeated sampling of already-proven-bad or flat-plateau slices on both greedy (stall=0) and exploratory (stall>=2) trials: distinguish surrogate failure (posterior reverts to global mean/high variance when other coordinates change) from acquisition failure (large exploration margins chasing extreme-variance boundary corners despite low predicted mean).
     * Conditional/mixed-discrete structure where discrete switches activate disjoint continuous subsets and impute inactive features to constants, leaving whole branches unexplored or leaking effects across branches.
     * Non-stationary response regimes where sharp narrow peaks coexist with large flat plateaus or sudden cliffs, defeating homoscedastic stationary variance assumptions.
     * Single-MAP hyperparameter lock-in at small sample sizes (k=5..25), where multimodal marginal likelihood surfaces over lengthscales, noise, and kernel mixing yield overconfident or over-smoothed uncertainty.
   - Classify each candidate fix into one primary failure mode:
     (a) Target-scale: ties/plateaus, quantized outputs, heavy lower-tail outliers, skewed score scales.
     (b) Feature-geometry: boundary-compressed/skewed continuous columns, conditional branches, irrelevant dims.
     (c) Surrogate structure & calibration: pure-product curse of dimensionality, single-MAP uncertainty collapse, non-stationary curvature/noise across regions.
     (d) Acquisition behavior: target-shifted LogEI degenerating into mean-blind corner variance maximization on stalls, premature local lock-in, horizon mismatch on 25-trial budgets.

2. Form one hypothesis and make one coherent change.
   - State the exact mechanism explaining why the change should discover strong configurations earlier on unseen tasks.
   - Nest the current policy as a smooth special case recoverable by marginal likelihood (or activate new behavior smoothly) so already-strong landscapes do not regress.
   - Keep pool-level transforms and structural guards strictly permutation-invariant and constant across trials of an episode (depending on k+m, not m alone).
   - Keep input warping, target warping, surrogate fitting, and acquisition cleanly modular so each revision tests one isolated hypothesis.

3. Verify numerical stability, determinism and budget by inspection.
   - Check analytical gradients term-by-term (including chain-rule terms and small-argument Taylor limits) and edge cases (d=1, tied y, huge d*n).
   - Guard worst-case runtime in both d and m to stay far below CPU and memory limits.
