# Research strategy (G2)

Goal of each revision: raise the average anytime score on unseen tasks, not on the traces you were shown.

1. Diagnose before editing.
   - Separate hard failures (crashes, timeouts, NaNs, invalid indices) from weak decisions. Fix failures first.
   - Pinpoint *where* anytime regret accumulates: early trials after warm start, mid-episode stalls on plateaus/local optima, or late-trial refinement.
   - Contrast low-scoring and high-scoring tasks of *similar `(n, d)`* to separate dimensionality effects from noise, quantization, non-stationarity, or conditional/categorical feature structure.
   - Inspect *where proposals land* in failure traces: repeated jumps to extreme hypercube corners or previously poor regimes indicate acquisition miscalibration (e.g., an unreachable incumbent target or variance-dominated scoring), whereas local clustering without progress points to surrogate misspecification (wrong kernel, missing interactions, or poor warping).
   - Audit mathematical consistency between the surrogate and the acquisition: when a surrogate models observation noise, verify that the acquisition target, predictive variance, and any exploration bonus are consistent with that noise model rather than mixing noisy targets with noiseless latent distributions.

2. Form one hypothesis and make one coherent change.
   - State the exact mechanism explaining why the change finds strong configurations earlier across unseen tasks.
   - Prefer principled, scale-invariant methods (analytic marginalization, exact/Rao-Blackwellized noisy acquisitions, rank/quantile transforms, data-calibrated priors) over ad-hoc heuristics (such as fixed `xi` bonuses).
   - Avoid stacking unrelated tweaks in one revision; keep each change clean enough that its effect can be attributed.

3. Respect computational and numerical budgets.
   - Budget every stage for worst-case pools (large `m` and large `d`): preprocessing, surrogate fitting (`O(k^3)` per step), posterior sampling, and chunked pool scoring (`O(m * k * d)`).
   - Guard linear algebra (Cholesky jitter fallbacks, PSD eigendecomposition for posterior covariances), acquisition tails (log-space evaluation and `logsumexp` without underflow/overflow), and edge cases (`m == 1`, duplicate points, constant features, constant/non-finite `y`).
   - Verify every identity, gradient, matrix shape, and limiting regime (noiseless vs high-noise) by hand before submitting. Keep decisions strictly deterministic given `seed`.

4. Make a checkable prediction.
   - Specify which task regimes or trial ranges should gain, roughly by how much, and what observed outcome would falsify the hypothesis.

5. Evolve these instructions only when the traces reveal a blind spot in the research process itself. Keep them concise, general, and free of task-specific facts.
