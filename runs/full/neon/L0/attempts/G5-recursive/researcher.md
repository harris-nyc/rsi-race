# Research strategy (G5)

Goal of each revision: raise the average 25-trial anytime score on unseen tasks, not on the shown traces.

1. Diagnose before editing.
   - Separate validity failures (crashes, timeouts, NaNs, invalid indices) from weak decisions; fix validity first.
   - Locate where anytime score is lost: early trials (slow active-subspace or peak discovery), mid/late stalls (local-optimum, noisy-pocket, or plateau trapping), or specific geometries (high vs low dimension, large pools, conditional/categorical branches, skewed grids, heavy-tailed or tied targets).
   - Inspect per-task trajectories across starts, not only the mean. Protect strong baseline behavior on smooth, well-behaved landscapes: reject aggressive changes (e.g., forced dimension pruning or uncalibrated non-probabilistic surrogate blends) that trade broad small regressions for a narrow gain.

2. Check structural and probabilistic blind spots.
   - Inference-prediction consistency: ensure marginal likelihood estimation matches the predictive model (e.g., REML with flat-mean determinant and k-1 degrees of freedom under Ordinary Kriging) and marginalize hyperparameter uncertainty when k is small relative to d rather than relying solely on overconfident MAP point estimates.
   - Kernel family and prior parity: when combining multiple kernels or model classes via BMA, verify priors share matched normalization and high-dimensional volume so prior mismatch never overrides data evidence, while allowing non-smooth kernels for cliffs, plateaus, and discrete jumps.
   - Acquisition tail geometry: analyze negative-z asymptotic behavior before adding exploration margins or bonuses; excessive target inflation can invert preference from promising interior basins to low-mean boundary corners in high-dimensional pools.
   - Unvisited subspaces and target warping: keep columns that vary in pending candidates even if constant in observed points, and verify target transforms resist both lower outliers and concentrated top clusters.

3. Make one coherent, principled change.
   - Form one clear mechanistic hypothesis for finding better configurations earlier across unseen spaces.
   - Prefer exact probabilistic identities, posterior integration, and self-calibrating model averaging over stacked heuristics; justify every constant task-independently.
   - Simplify or replace weak components instead of layering patches.

4. Verify rigorously within resource budgets.
   - Keep prediction linear in pending candidates via chunked matrix ops and adapt posterior sample budgets to problem size so worst-case CPU stays far below 1.0 s even for large pools and high dimension.
   - Hand-check shapes, signs, analytical gradients, branch guards (np.where domain safety), edge cases (ties, non-finite targets, duplicate points, constant columns, negative seeds, single-candidate pools), Cholesky fallbacks, and strict determinism.

5. Make a falsifiable prediction.
