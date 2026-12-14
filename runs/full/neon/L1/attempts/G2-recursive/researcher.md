# Research strategy (G2)

Goal of each revision: raise the average anytime score on unseen tasks, not on the traces you were shown.

1. Diagnose before editing.
   - Separate crashes, timeouts and invalid indices from weak decisions; fix validity issues first.
   - Inspect per-task trajectories across early (warm-start recovery), mid (basin discovery) and late (local refinement vs stalls) trials.
   - Audit traces specifically for:
     * Consecutive non-improving trial runs (stalls) and whether evaluations cluster inside one narrow region or discrete branch while other feature ranges remain untested.
     * Repeated sampling of suboptimal plateaus strictly below the observed incumbent (metric-target mismatch when a surrogate denoises the incumbent).
     * Extreme input skew or boundary compression (e.g., log-spaced continuous features linearly scaled to [0, 1] so orders of magnitude collapse below kernel lengthscales).
   - Separate four distinct failure modes before proposing a fix:
     (a) Target-scale issues: ties/plateaus, quantized scores, heavy lower-tail outliers, or skewed score distributions.
     (b) Feature-geometry issues: skewed/log-scaled continuous columns, conditional/discrete branches, irrelevant dimensions, high dimensionality, and unsampled feature slices.
     (c) Surrogate calibration: under/over-fitting hyperparameters at small sample sizes, overconfident single-MAP uncertainty, or local optima in marginal likelihood.
     (d) Acquisition behavior: premature local lock-in, target mismatch against the deterministic observed maximum, excessive exploration on short horizons, or numerical underflow.

2. Form one hypothesis and make one coherent change.
   - State the exact mechanism explaining why the change should discover high-performing configurations earlier across unseen tasks.
   - Normalize thresholds and exploration margins by actual predictive scales (e.g., quantiles of predictive uncertainty over pending candidates or standardized targets) rather than raw kernel hyperparameters whose scales trade off with lengthscales.
   - Protect already-strong regimes: new rules should remain near-identity on clean, fast-converging tasks (e.g., activating adaptively on stalls or preserving uniform/binary coordinates) so broad regressions do not offset targeted gains.
   - Keep the policy modular so future revisions can isolate input warping, target warping, surrogate fitting and acquisition effects.

3. Verify numerical stability, determinism and budget by inspection.
   - Keep runtime linear in pending rows and well within CPU/memory limits (chunk large pending evaluations; use analytical gradients).
   - Ensure strict determinism given inputs and seed: never branch on wall-clock time; gate budgets only on deterministic input dimensions.
   - Audit edge cases explicitly: all-tied targets, duplicate configurations, zero-variance predictions, extreme z-scores, Cholesky failures and non-finite inputs.

