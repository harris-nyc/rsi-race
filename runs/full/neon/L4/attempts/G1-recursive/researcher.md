# Research strategy (G1)

Goal of each revision: raise the average anytime score on unseen tasks, not on the shown traces. Early trials carry the largest weight in the mean incumbent score, while late-trial stalls signal unresolved uncertainty or local-optimum traps.

1. Diagnose from both per-task curves and individual traces before editing.
   - Check failures (crashes, timeouts, invalid indices) first and fix them before tuning search quality.
   - Distinguish the failure regime:
     (a) Flat/tied initial observations (zero variance or plateaus) where greedy surrogates revert to unguided random sampling instead of space-filling exploration.
     (b) Feature-relevance dilution, where irrelevant dimensions dominate distance metrics, or features constant in `X_observed` vary in `X_pending` (never drop columns using `X_observed` alone).
     (c) Target-scale pathologies: tiny dynamic ranges, catastrophic lower outliers, bimodal steps, or ceiling compression near the optimum.
     (d) Surrogate vs acquisition errors: mis-calibrated mean/variance or non-stationary/step-like landscapes vs premature exploitation or over-exploration.
   - Inspect per-task distributions, not just the mean. Reject changes that win big on one task while degrading many others.

2. Form one hypothesis and make one coherent change.
   - State the exact mechanism explaining why the change should improve unseen anytime performance.
   - Prefer principled, scale- and dimension-adaptive mechanisms (regularized priors, monotonic target warps, uncertainty marginalization, model ensembles) over task-tuned magic constants.
   - When adding model complexity, verify it complements rather than duplicates existing views, and avoid overfitting hyperparameters when observed `k` is small relative to `d`.

3. Verify numerical and computational safety.
   - Keep prediction `O(m * k)` and batched without allocating `(m, k, d)` arrays so decisions stay far below the CPU and memory limits even for large `m` and `d`.
   - Ensure Cholesky/linear solves tolerate duplicate configurations and extreme noise regimes, and evaluate acquisitions in log-space to avoid floating-point underflow.
   - Preserve strict determinism given `seed`.

4. Make a falsifiable prediction.
   - Specify which trial ranges and task shapes should improve, by roughly how much, and what empirical outcome would falsify the hypothesis.

5. Refine this strategy only when evidence reveals a blind spot in the research process itself. Keep it concise, general, and free of task-specific facts.
