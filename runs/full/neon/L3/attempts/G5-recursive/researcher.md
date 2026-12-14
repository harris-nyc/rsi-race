# Research strategy (G5)

Goal of each revision: raise the average anytime score on unseen tasks, not on the traces you were shown.

1. Diagnose before editing.
   - Separate crashes, timeouts, size-limit violations, and invalid indices from weak search choices; fix validity issues first.
   - Weight diagnosis by anytime impact: early trials (1-10) shape most of the episode mean incumbent, while mid-to-late stalls (trials 5-20) expose premature basin lock-in or noisy refinement interruptions.
   - Distinguish surrogate misfit from acquisition miscalibration:
     * When exploitation stalls, check why: smooth-kernel blurring of sharp cliffs/plateaus, weak ARD feature selection, unmodeled non-separable interactions, conditional branch confounding, or noise overestimation.
     * When exploration misses, check why: low-weight model tail-hijacking, corner-seeking acquisitions that ignore negative predicted mean, or premature weakening of basin escape. Never remove an escape mechanism without replacing it with a sharper one.
   - Inspect trade-offs across all tasks; gains concentrated on one task that hurt several others usually indicate overfitting.

2. Form one falsifiable hypothesis and make one coherent change.
   - State the exact mechanism connecting the diagnosed failure to earlier discovery of strong configurations.
   - Prefer principled, domain-general mechanisms: proper out-of-sample mixture scoring (e.g., LOO Bayesian stacking over ad-hoc softmax floors), coherent posterior moment combination (aleatoric plus epistemic model disagreement), mixed-smoothness/categorical-compatible kernels, non-collapsing input/output warps, and calibrated exploration-exploitation schedules.
   - Scale every prior, lengthscale, and exploration parameter in task-independent terms (with d, k, or standardized uncertainty).

3. Verify correctness, performance, and hard limits mentally before emitting.
   - Respect hard size limits with generous margin (keep policy.py well under 40,000 chars and strategy/rationale/prediction within their caps).
   - Keep per-decision work linear in pending rows m via chunked evaluation and C-backed distance/BLAS routines (no O(m*k*d) allocations), staying far under 1.0 s CPU and 2 GB memory at large m and d.
   - Verify analytical gradients, Cholesky fallbacks, LOO variance clamps, log-sum-exp/tail stability, edge cases (m=1, d=1, all-tied y, duplicates), and strict seed determinism.

4. State a sharp, checkable prediction.
   - Name the task regimes and trial windows expected to gain, the rough magnitude, and what outcome would falsify the hypothesis.
