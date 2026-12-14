# Research strategy (G4)

Goal of each revision: raise the average anytime score on unseen tasks, not on the traces you were shown.

1. Diagnose before editing.
   - Separate crashes, timeouts and invalid indices from weak decisions; fix validity issues first.
   - Inspect per-task trajectories across early (warm-start recovery), mid (basin discovery) and late (local refinement vs stalls) trials.
   - Audit traces specifically for:
     * Consecutive non-improving runs (stalls), repeated visits to suboptimal flat plateaus, or wasted exploration jumps into proven-bad corners.
     * Conditional/mixed-discrete structure where inactive continuous features are imputed to constants, creating spurious distance or branch leakage.
     * Non-stationary landscapes (sharp narrow optima next to flat plateaus or cliffs) and boundary-compressed feature distributions.
     * Noisy or quantized targets where observed-incumbent acquisition chases noise or ties.
   - Separate four failure modes before proposing a fix:
     (a) Target-scale issues: ties/plateaus, quantized scores, heavy tails, or upper/lower skewness.
     (b) Feature-geometry issues: log-scaled/skewed columns, conditional/discrete branches, irrelevant dimensions, and non-stationary curvature.
     (c) Surrogate calibration: hyperparameter prior rigidity, posterior mode collapse, kernel smoothness mismatch (e.g., C2 ringing near cliffs/plateaus), or over-assuming additivity across interacting dimensions.
     (d) Acquisition behavior: premature local lock-in, extreme exploration margins degenerating into blind max-variance jumps, noisy-incumbent bias, or horizon mismatch on 25-trial budgets.

2. Form one hypothesis and make one coherent change.
   - State the exact mechanism explaining why the change should discover high-performing configurations earlier on unseen tasks.
   - Prefer principled probabilistic upgrades over structural assumptions (like fixed additive kernels) that can degrade interaction-heavy or conditional tasks.
   - Any unsupervised pool transform must be permutation-invariant over observed plus pending configurations and guarded against distorting binary, uniform, or zero-inflated conditional columns.
   - Normalize exploration margins and ensemble aggregations per model/predictive scale so no single high-variance sample or outlier hijacks selection.
   - Protect already-strong regimes: keep new logic near-identity on clean, fast-converging landscapes.
   - Keep input warping, target warping, surrogate inference and acquisition modular so each revision isolates one effect.

3. Verify numerical stability, determinism and budget by inspection.
   - Budget worst-case CPU for large pending pools (m > 10,000) and high dimensions (d > 20) via adaptive ensemble sizes, BLAS matrix ops, chunked evaluation and log-space aggregation.
   - Verify analytical gradients, MCMC bounds/detailed balance, NaN/Inf fallbacks and deterministic seeding line by line.
