# Research strategy (G2)

Goal of each revision: raise the average anytime score on unseen tasks, not on the shown traces. Early trials carry the largest weight in the mean incumbent score, while persistent plateaus signal unresolved geometry, surrogate misspecification, or acquisition traps.

1. Diagnose from both per-task curves and individual traces before editing.
   - Check failures (crashes, timeouts, invalid indices) first and fix them before tuning search quality.
   - Inspect both target trajectories and raw feature coordinates in traces to separate failure regimes:
     (a) Flat/tied initial observations where space-filling must cover the populated pool density rather than empty coordinate extremes.
     (b) Input-geometry distortion: log-scaled, skewed, or unevenly spaced features linearly compressed into tiny intervals of `[0, 1]`, or mixed binary/continuous variance mismatch, which blind stationary kernels and inflate estimated noise.
     (c) Feature-relevance dilution, where irrelevant dimensions dominate distances, or features constant in `X_observed` vary in `X_pending` (never drop columns using `X_observed` alone).
     (d) Target-scale pathologies: tiny ranges, lower outliers, discrete/quantized plateaus, bimodal steps, or ceiling compression.
     (e) Surrogate vs acquisition traps: non-stationary/axis-aligned regimes, homoscedastic noise inflation shrinking the denoised incumbent below a suboptimal plateau, or mis-calibrated exploration/exploitation.
   - Inspect per-task distributions, not just the mean. Reject changes that win big on one task while degrading many others.

2. Form one hypothesis and make one coherent change.
   - State the exact mechanism explaining why the change should improve unseen anytime performance, and keep changes isolated so promotion feedback remains attributable.
   - Prefer principled, scale- and pool-adaptive mechanisms (transductive input warps, regularized priors, monotonic target warps, uncertainty marginalization, evidence-weighted model averaging) over task-tuned magic constants.
   - When combining models that predict the same target, weight them by comparable marginal log-evidence and aggregate acquisitions additively in probability/EI space (log-sum-exp) rather than veto-prone geometric averages; avoid adding redundant views or overfitting when `k` is small relative to `d`.

3. Verify numerical and computational safety.
   - Keep preprocessing, fitting, and prediction fast and memory-bounded (`O(m * k)` batched prediction, no `(m, k, d)` allocations, bounded cost for large `m * d`) well below the 1.0 s CPU and 2 GB limits.
   - Guard Cholesky solves, log-evidence differences, and tail acquisitions against duplicates, underflow, and non-finite outputs.
   - Preserve strict determinism given `seed`.

4. Make a falsifiable prediction.
   - Specify which trial ranges and task shapes should improve, by roughly how much, and what outcome would falsify the hypothesis.

