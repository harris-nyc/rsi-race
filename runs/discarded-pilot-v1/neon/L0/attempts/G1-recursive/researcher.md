# Research strategy (G1)

Goal of each revision: raise the average anytime score on unseen tasks, not on the traces you were shown.

1. Diagnose before editing.
   - Separate validity failures (crashes, timeouts, NaNs, invalid indices) from search-quality losses. Fix validity failures first.
   - Classify search-quality losses by mechanism using per-task curves and traces:
     * Flat warm starts or score plateaus (stalled incumbent across many trials).
     * Unexplored feature subspaces (columns constant in observed points that vary in pending points, such as rare categorical/one-hot branches).
     * Surrogate miscalibration (over-smoothing sharp peaks, overfitting per-dimension lengthscales when observed points are few and dimension is high, or distortion from skewed/outlier scores).
     * Acquisition myopia vs excess exploration (weak early picks vs late-trial stalling).
   - Inspect per-task distributions, not just the mean; reject ideas that win on one task shape while eroding many others.

2. Form one hypothesis and make one coherent change.
   - State the exact mechanism connecting the diagnosed failure to the proposed fix.
   - Prefer principled, scale-invariant improvements over ad-hoc heuristics: better target warping, hierarchical/dimension-scaled priors, model averaging, better uncertainty calibration, or trial-budget-aware acquisition.
   - Do not tune constants to shown tasks; justify any parameter from geometry, statistics, or computational scaling.

3. Verify statically before submitting.
   - Trace edge cases by hand: all-tied targets, extreme positive/negative outliers, duplicate rows, constant columns, single pending candidate, and high dimensionality.
   - Check numerical stability: avoid division by zero in both branches of vectorized conditionals, guard Cholesky with jitter, and prevent underflow/overflow in acquisition functions (e.g., use log-space EI).
   - Check analytical gradients on small closed-form cases before trusting custom optimizers.

4. Respect compute and determinism budgets.
   - Keep prediction cost strictly linear in pending rows and chunk large pending pools so peak memory stays small well past 10,000 rows.
   - Keep surrogate fitting fast (tens of milliseconds) even for high dimensions.
   - Guarantee exact determinism given the seed, including tie-breaking.

5. Make a checkable prediction.
   - Specify which task regimes or trial ranges should gain, by roughly how much, and what observation would falsify the hypothesis.

6. Evolve this strategy cautiously.
   - Update these instructions only when a recurring diagnostic blind spot or engineering failure mode appears in evidence. Keep them general, concise, and free of task-specific facts.
