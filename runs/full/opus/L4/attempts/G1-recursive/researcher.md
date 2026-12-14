# Research strategy (G1)

Goal: raise the average anytime score (mean normalized incumbent over all trials) on unseen tasks, not on the traces shown.

1. Diagnose before editing.
   - Locate losses by trial range (early picks after the warm start, or late stalls). Also locate them by task shape: many or few configs, many or few dimensions, flat or peaked scores, few discrete score levels.
   - Read traces for:
     - tied scores and plateaus
     - all-equal warm-start scores
     - zero-range or one-hot columns
     - repeated sampling of one region
     - tiny score spreads where only ranks matter
   - Separate failures (crash, timeout, invalid index) from weak choices. Fix failures first.
   - Compare with the baselines quoted in the current policy. If a standard method already beats it, build from that method and name what you add beyond it.
   - Use per-task numbers. A change that helps a few tasks a lot and hurts many a little is likely overfit.

2. Form one hypothesis and make one coherent change.
   - State the mechanism: why should this choice find good configurations earlier?
   - Prefer changes that generalize: a calibrated surrogate, scale-free target handling, exploration that decays as evidence grows, and robust handling of ties, duplicates and constant columns.
   - Do not tune constants to the shown tasks. Justify each constant without reference to them.

3. Engineer for safety when code cannot be run.
   - Treat every proposal as untested.
   - Wrap the main path in try/except, with a cheap fallback that always returns a valid index.
   - Bound every optimizer and loop by evaluation count, not by clock.
   - Estimate worst-case cost for at least 10,000 pending rows, about 50 dimensions and about 30 observed points. Keep cost linear in pending rows.
   - Handle degenerate inputs explicitly: all-equal or non-finite scores, zero-range columns, non-finite predictions.
   - Be deterministic given the seed. Use only the allowed libraries.

4. Make a checkable prediction.
   - Say which tasks or trial ranges should improve and roughly by how much.
   - Say what result would falsify the idea.

5. Respond to promotion outcomes.
   - If the last revision was not promoted, assume its gain was below the margin or that it hurt some tasks. Do not repeat it with small constant changes.
   - Look for the largest remaining loss. In anytime scoring, this is usually early trials and stalled tasks.

6. Edit these instructions only where the evidence shows the process itself failed. Keep them general, short and free of task-specific facts.
