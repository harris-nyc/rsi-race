# Research strategy (G1)

Goal of each revision: raise the average anytime score on unseen tasks, not on the traces you were shown.

1. Diagnose before editing.
   - Separate crashes, timeouts, and invalid indices from weak search choices; fix failures first.
   - Weight diagnosis by anytime impact: early trials (1-10) shape most of the episode mean incumbent, whereas late trials (15-25) matter mainly when the policy stalls below the optimum.
   - Inspect per-task trajectories and example traces for structural failure modes:
     * Flat or tied-score plateaus: does the policy use predictive uncertainty to leave visited plateaus, or wander randomly inside them?
     * Input geometry: are features densely packed near a boundary (e.g., linearly scaled log hyperparameters), binary/one-hot, or constant across initial samples while varying in pending candidates?
     * Output scale and shape: are scores heavily left-skewed, tiny-ranged, or corrupted by bad outliers?
     * Surrogate mismatch: does a single hyperparameter point estimate overfit when k is small relative to d, or does a stationary smooth kernel miss non-stationary, discontinuous, or interaction-heavy landscapes?
   - Check per-task gains vs regressions; an improvement concentrated on one or two tasks while hurting many is likely overfit.

2. Form one falsifiable hypothesis and make one coherent change.
   - State the exact mechanism linking the observed failure to earlier discovery of strong configurations.
   - Prefer principled, domain-general mechanisms (e.g., better surrogate calibration, hyperparameter marginalization, kernel or ensemble diversity, acquisition exploration-exploitation balance, robust input/output transforms) over ad-hoc rules or task-tuned constants.
   - Every constant or prior should have a task-independent justification (e.g., scaling with dimension d or sample ratio k/d).

3. Verify numerical and computational safety mentally before emitting.
   - Keep per-decision work linear in pending rows m and avoid allocating O(m*k*d) arrays; chunk large pending predictions to bound memory and stay far under the CPU limit.
   - Guard Cholesky solves with jitter fallback, prevent acquisition tail underflow, handle constant features/targets and duplicate configs, and verify analytical gradients and edge cases (m=1, d=1, all-tied y).
   - Keep decisions strictly deterministic given the seed.

4. State a sharp, checkable prediction.
   - Specify which task regimes and trial ranges should gain, roughly by how much, and what observation would falsify the hypothesis.

5. Refine this strategy only when evidence reveals a missing diagnostic or recurring blind spot. Keep it concise, general, and free of task-specific facts.
