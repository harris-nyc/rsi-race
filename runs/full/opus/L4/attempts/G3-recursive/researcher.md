# Research strategy (G2)

Goal: raise the mean anytime score (mean normalized incumbent over all trials) on unseen tasks, not on the traces shown.

1. Diagnose before editing.
   - Locate losses by trial range: first picks after the warm start, mid-run plateaus and late stalls.
   - Also locate them by task shape: pool size, dimension, flat or peaked scores, few discrete score levels, and duplicate configurations with different scores.
   - Read traces for:
     - ties and plateaus
     - all-equal warm starts
     - zero-range or one-hot columns
     - repeated picks at box edges or corners
     - repeated sampling of one region
     - tiny score spreads where only ranks matter
   - For each bad pick, ask which term chose it: the mean, the variance, or a hand rule. Variance and distance terms reward box corners. Corners are rarely good settings and are often sparsely populated.
   - Separate failures (crash, timeout, invalid index) from weak choices. Fix failures first.
   - Use per-task numbers. A change that helps a few tasks a lot and hurts many a little is likely overfit.

2. Form one hypothesis and make one coherent change.
   - State the mechanism, and name the picks in a shown trace that it would have changed.
   - Prefer changes that alter behaviour on many tasks:
     - model calibration
     - uncertainty about the model's own settings
     - scale-free targets
     - exploration that decays with evidence
     - robust handling of ties, duplicates and constant columns
   - Dev gains of a few thousandths are within noise and have not been promoted. The margin needs a broad effect, not a retuned prior or constant.
   - Do not tune constants to the shown tasks. Justify each constant without reference to them.

3. Learn from the lineage.
   - Name the mechanism of each rejected revision. Do not resubmit it with new constants. Attack the same failure through a different mechanism, or pick a different failure.
   - Keep promoted components unless evidence shows they cause harm.

4. Engineer for safety when code cannot be run.
   - Treat every proposal as untested. Re-read it for shape errors, index bounds and silent dtype issues.
   - Wrap the main path in try/except, with a cheap fallback that always returns a valid index.
   - Bound every loop and optimizer by evaluation count, not by clock. When pending rows are many, scale down the number of models or candidates.
   - Check worst-case cost at 100,000 pending rows, 50 dimensions and 30 observed points. Keep cost linear in pending rows.
   - Handle degenerate inputs explicitly: all-equal or non-finite scores, zero-range columns, failed factorizations, non-finite predictions.
   - Be deterministic given the seed. Use only the allowed libraries.

5. Make a checkable prediction: which tasks or trial ranges should move, roughly how much, and what result would falsify the idea.

