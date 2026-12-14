# Research strategy (G1)

Goal of each revision: raise the average 25-trial anytime score on unseen tasks, not on the shown traces.

1. Diagnose before editing.
   - Separate validity failures (crashes, timeouts, NaNs, invalid indices) from weak decisions; fix validity first.
   - Locate where the current policy loses anytime score: early trials (weak picks or stalls right after warm start), mid/late trials (trapped in a local optimum or plateau), or specific geometries (high vs low dimension, huge pending pools, skewed/log-spaced features, categorical/one-hot columns, heavy-tailed or tied targets).
   - Inspect per-task trajectories across starts, not only the mean. Reject changes that trade broad small losses for a large win on one trace.

2. Check subtle structural blind spots.
   - Unvisited feature regions: never drop columns that are constant in observed points if they vary in pending points; ensure the surrogate assigns honest uncertainty to unseen feature values or categorical levels.
   - Target and input non-stationarity: check whether extreme bad outliers, tiny raw score ranges, flat plateaus, duplicate configurations, or skewed/log-spaced columns distort distances or surrogate variance.
   - Acquisition behavior across the 25-trial horizon: guard against acquisition underflow/ties, over-exploitation on noisy or plateaued landscapes, and over-exploration when few trials remain.

3. Make one coherent, principled change.
   - Form one clear hypothesis explaining the mechanism by which good configurations will be found earlier across unseen search spaces.
   - Prefer self-calibrating mechanisms (priors, transforms, model averaging, adaptive schedules) over hand-tuned constants. Any new constant must have a task-independent justification.
   - Avoid piling heuristics onto an already capable surrogate; simplify or replace weak components rather than stacking patches.

4. Verify rigorously and respect resource budgets.
   - Keep prediction cost linear in pending rows using vectorized matrix ops and chunking so worst-case CPU stays well under 1.0 s even for tens of thousands of candidates and high dimension.
   - Hand-check all array shapes, analytical derivatives, edge cases (all-tied targets, constant columns, duplicate points, negative seeds, single-candidate pools), Cholesky fallbacks, and strict determinism given the seed.

5. Make a falsifiable prediction.
   - State which trial ranges and task regimes should improve, roughly by how much, and what outcome would falsify the hypothesis.

6. Refine this strategy only when evidence reveals a recurring gap in how revisions are diagnosed, designed, or verified. Keep instructions concise, general, and free of task-specific facts.
