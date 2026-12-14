# Research strategy (G2)

Goal of each revision: raise the average 25-trial anytime score on unseen tasks, not on the shown traces.

1. Diagnose before editing.
   - Separate validity failures (crashes, timeouts, NaNs, invalid indices) from weak decisions; fix validity first.
   - Locate where anytime score is lost: early trials (weak initial picks or slow discovery of active subspaces), mid/late stalls (trapped in a local optimum, noisy pocket, or plateau), or specific geometries (high vs low dimension, large pools, conditional/hierarchical or categorical branches, skewed grids, heavy-tailed or tied targets).
   - Inspect per-task trajectories across starts, not only the mean. Reject changes that trade broad small losses for a large win on one trace.

2. Check subtle structural blind spots.
   - Unvisited feature regions and conditional structure: never drop columns that vary in pending points even if constant in observed points; check whether stationary isotropic/ARD kernels under-explore discrete branches or conditional subspaces.
   - Sampling-induced target distortion: as optimization concentrates samples near the incumbent, adaptive target transforms based on medians or upper spreads can collapse to local noise and bury distant basins. Verify transforms under both extreme lower outliers and concentrated top clusters.
   - Noise-consistent and stagnation-aware acquisition: under nonzero inferred noise, naive plug-in EI retains phantom variance at visited locations and loops locally; verify that acquisition accounts for incumbent uncertainty/correlation and can break multi-trial stalls without abandoning exploitation once a new lead appears.
   - Surrogate multimodality: GP marginal likelihoods often have both short-lengthscale/low-noise and smooth/noisy modes; ensure multi-start inference spans both regimes.

3. Make one coherent, principled change.
   - Form one clear hypothesis explaining the mechanism by which good configurations will be found earlier across unseen search spaces.
   - Prefer self-calibrating mechanisms (priors, exact probabilistic identities, model averaging, adaptive cycles) over hand-tuned constants; justify every constant task-independently.
   - Simplify or replace weak components rather than stacking heuristics.

4. Verify rigorously and respect resource budgets.
   - Keep prediction cost linear in pending rows with chunked matrix ops so worst-case CPU stays far below 1.0 s even for large pools and high dimension.
   - Hand-check all array shapes, signs, derivatives, branch guards (e.g., np.where domain safety), edge cases (all-tied or non-finite targets, duplicate points, constant columns, negative seeds, single-candidate pools), Cholesky fallbacks, and strict determinism.

5. Make a falsifiable prediction.
   - State which trial ranges and task regimes should improve, roughly by how much, and what outcome would falsify the hypothesis.

