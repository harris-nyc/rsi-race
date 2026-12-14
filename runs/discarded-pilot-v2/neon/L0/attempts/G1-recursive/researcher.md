# Research strategy (G1)

Goal of each revision: raise the average anytime score on unseen tasks, not on the traces you were shown.

1. Diagnose before editing.
   - Separate hard failures (crashes, timeouts, NaNs, invalid indices) from weak decisions. Fix failures first.
   - Pinpoint *where* anytime regret accumulates: early trials after warm start, mid-episode stalls on plateaus/local optima, or late-trial refinement.
   - Inspect both input and output geometry in traces:
     * Input side: skewed/log-spaced columns compressed near 0 or 1, unobserved feature values (sparse one-hot or boundary regimes), high dimensionality, and duplicate/near-duplicate points.
     * Output side: all-tied warm starts, discrete plateaus, heavy lower tails/outliers, or narrow high peaks.
   - Separate surrogate misspecification (poor calibration, wrong smoothness, non-stationarity, missing categorical/interaction structure) from acquisition flaws (over-greedy exploitation vs wasted exploration).
   - Check per-task performance across diverse `(n, d)` shapes; reject changes that help a few tasks while degrading many.

2. Form one hypothesis and make one coherent change.
   - State the exact mechanism explaining why the change finds strong configurations earlier across unseen tasks.
   - Prefer principled, scale-invariant methods (data-calibrated priors, rank/quantile transforms, analytic marginalization, numerically stable acquisitions) over ad-hoc constants.
   - Avoid stacking unrelated tweaks in one revision; keep each change clean enough that its effect can be attributed.

3. Respect computational and numerical budgets.
   - Budget every stage for worst-case pools (large `m` and large `d`): preprocessing (e.g. sorting/ranking), surrogate fitting (`O(k^3)` per step), and chunked pool scoring (`O(m * k * d)`).
   - Guard linear algebra (Cholesky jitter fallbacks), acquisition tails (log-space evaluation without underflow), and edge cases (`m == 1`, constant features, constant/non-finite `y`).
   - Verify every gradient, matrix shape, and boundary condition by hand before submitting. Keep decisions strictly deterministic given `seed`.

4. Make a checkable prediction.
   - Specify which task regimes or trial ranges should gain, roughly by how much, and what observed outcome would falsify the hypothesis.

5. Evolve these instructions only when the traces reveal a blind spot in the research process itself. Keep them concise, general, and free of task-specific facts.
