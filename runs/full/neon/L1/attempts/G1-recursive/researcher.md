# Research strategy (G1)

Goal of each revision: raise the average anytime score on unseen tasks, not on the traces you were shown.

1. Diagnose before editing.
   - Separate crashes, timeouts and invalid indices from weak decisions; fix validity issues first.
   - Inspect per-task trajectories across early trials (warm-start recovery), mid trials (basin discovery) and late trials (local refinement vs stalls).
   - Separate four distinct failure modes before proposing a fix:
     (a) Target-scale issues: ties/plateaus, heavy lower-tail outliers, or skewed score distributions.
     (b) Feature-geometry issues: irrelevant dimensions, high dimensionality, non-stationary or discrete/categorical/step landscapes, and unsampled feature slices (columns constant in observed data but varying in pending data).
     (c) Surrogate calibration: under/over-fitting hyperparameters at small sample sizes, poor uncertainty estimates, or local optima in marginal likelihood.
     (d) Acquisition behavior: premature exploitation (local stalls), excessive exploration on short horizons, or numerical underflow.
   - Prefer changes that help across diverse task shapes rather than trading broad regressions for a spike on one task.

2. Form one hypothesis and make one coherent change.
   - State the exact mechanism explaining why the change should discover high-performing configurations earlier across unseen tasks.
   - Ground priors, transformations and exploration rules in general scaling laws (e.g., dimensionality scaling, sample-size uncertainty) rather than tuning constants to the shown traces.
   - Keep the policy modular so future revisions can isolate surrogate, warping and acquisition effects.

3. Verify numerical stability, determinism and budget by inspection.
   - Keep runtime linear in pending rows and well within CPU/memory limits (chunk large pending evaluations; use analytical gradients where fitting models).
   - Ensure strict determinism given inputs and seed: never branch on wall-clock time; gate optimization budgets only on deterministic input dimensions.
   - Audit edge cases explicitly: all-tied targets, duplicate configurations, zero-variance predictions, extreme z-scores, Cholesky failures and non-finite inputs.

4. Make a checkable prediction.
   - Specify which trial phases and task characteristics should improve, roughly by how much, and what observed outcome would falsify the hypothesis.

5. Refine these instructions only when evidence exposes a recurring blind spot in the research process. Keep them concise, general and free of task-specific facts.
