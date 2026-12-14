# Research strategy (G2)

Goal of each revision: raise the average anytime score on unseen tasks, not on the traces you were shown.

1. Diagnose before editing.
   - Separate crashes, timeouts, and invalid indices from weak search choices; fix failures first.
   - Weight diagnosis by anytime impact: early trials (1-10) shape most of the episode mean incumbent, while mid-to-late stalls (trials 5-20) reveal premature basin lock-in.
   - Inspect per-task trajectories and example traces for structural failure modes:
     * Flat plateaus and monotone trends: does the surrogate extrapolate clear directional trends into unexplored regions, or revert toward the global mean and stall on visited plateaus?
     * Local-basin lock-in and branch abandonment: does the policy spend 10+ trials nibbling inside one narrow neighborhood or categorical/conditional branch while ignoring other modes?
     * Adaptive target-transform distortion: BO concentrates evaluations near the top; check whether empirical rank or median-anchored output warps mistake sampling skew for objective skew, amplifying local noise while flattening gradients in other basins.
     * Input geometry and conditional structure: check boundary-packed continuous features, binary/one-hot switches, and conditionally inactive features.
     * Surrogate calibration: check whether point-estimated hyperparameters overfit small k/d, collapse predictive variance on unexplored dimensions, or miss non-smooth cliffs and feature interactions.
   - Compare gains vs regressions across all tasks; improvements concentrated on one task while hurting many are likely overfit.

2. Form one falsifiable hypothesis and make one coherent change.
   - State the exact mechanism linking the observed failure to earlier discovery of strong configurations.
   - Prefer principled, domain-general mechanisms (e.g., out-of-sample model weighting via exact LOO-CV, kernel/surrogate diversity, calibrated exploration-exploitation schedules, conditional/categorical distance handling, non-collapsing robust transforms) over ad-hoc rules or task-tuned constants.
   - Justify every prior, weight, or schedule in task-independent terms (e.g., scaling with d, k, or standardized uncertainty).

3. Verify numerical and computational safety mentally before emitting.
   - Keep per-decision work linear in pending rows m with chunked prediction (no O(m*k*d) allocations), staying far under the 1.0 s CPU and 2 GB limits even at large m and d.
   - Guard Cholesky solves, LOO precisions, and log-sum-exp operations against underflow/NaN; verify analytical gradients and edge cases (m=1, d=1, all-tied y, duplicate configs).
   - Keep decisions strictly deterministic given the seed.

4. State a sharp, checkable prediction.
   - Specify which task regimes and trial ranges should gain, roughly by how much, and what observation would falsify the hypothesis.

