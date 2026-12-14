# Research strategy (G3)

Goal of each revision: raise the average 25-trial anytime score on unseen tasks, not on the shown traces.

1. Diagnose before editing.
   - Separate validity failures (crashes, timeouts, NaNs, invalid indices) from weak decisions; fix validity first.
   - Locate where anytime score is lost: early trials (slow active-subspace discovery or flat-init recovery), mid/late stalls (re-sampling flat plateaus, local pockets, or wasted boundary/corner picks), or structural regimes (conditional/hierarchical branches, non-stationary input scales, high dimension with few active variables, large pools).
   - Inspect per-task trajectories across starts and individual trial choices, not only means. Reject changes that trade broad small losses for a win on one trace.

2. Check structural and probabilistic blind spots.
   - Prior-geometry & unobserved-column alignment: symmetric priors on log-lengthscales pull irrelevant features back to medium scales (phantom variance on plateaus) and over-penalize sharp active features; sparsity-inducing priors fix this only if columns constant in observed data yet varying in pending data are protected from shrinkage so unseen branches stay explorable.
   - Inference-prediction consistency & BMA fairness: align marginal likelihood (REML under flat mean) with predictive kriging, and verify identical prior normalization across kernel families in BMA.
   - Non-stationary & conditional structure: global ARD kernels (even Markovian L1-Exponential) share one lengthscale vector across the entire domain. If traces still repeat pockets because a feature is active in one discrete branch and inactive in another, or because smoothness/scale varies sharply across input regions, investigate branch-conditional/hierarchical kernels, parametric input warping, or calibrated non-stationary ensembles.
   - Exploration vs boundary degeneracy: audit stall-escape picks for extreme-corner bias on [0, 1]^d; excessive EI target margins, high UCB betas, or uncalibrated high-d sampling degenerate into pure variance maximization at known-bad corners.

3. Make one coherent, principled change.
   - Form one clear mechanism-based hypothesis explaining how better configurations will be found earlier across unseen spaces.
   - Prefer exact probabilistic identities, matched priors, and self-calibrating model averaging over ad-hoc rules; simplify or replace weak parts rather than stacking heuristics.

4. Verify rigorously and respect resource budgets.
   - Keep prediction O(m) with chunked ops and capped BMA components so worst-case CPU stays far below 1.0 s even for large pools and high dimension.
   - Hand-verify gradients (e.g., on a 2x2 case), array shapes, overflow/underflow guards, edge cases (all-tied/non-finite targets, duplicate or identical observed points, unobserved-varying columns, negative seeds, m=1), Cholesky fallbacks, and strict determinism.

5. Make a falsifiable prediction.
