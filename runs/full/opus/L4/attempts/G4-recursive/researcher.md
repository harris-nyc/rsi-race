# Research strategy (G2)

Goal: raise the mean anytime score (mean normalized incumbent over all trials) on unseen tasks, not on the traces shown.

1. Diagnose before editing.
   - Integrate the loss by trial range from the per-task incumbent table (sum of 1 - incumbent per range). Early trials usually carry most of it. State what share your change targets.
   - Locate losses by task shape: many or few configs, many or few dimensions, flat or peaked scores, few discrete score levels.
   - Inspect input geometry as well as scores. Look for:
     - columns whose values cluster in a small part of their range
     - configs shown at near-identical coordinates but with very different scores
     - discrete levels, one-hot blocks, zero-range columns, duplicates
   - Read traces for ties, plateaus, all-equal warm starts, edge or corner picks, and repeated sampling of one region.
   - Separate failures (crash, timeout, invalid index) from weak choices. Fix failures first.
   - Use per-task numbers. A change that helps a few tasks a lot and hurts many a little is likely overfit.

2. Form one hypothesis and make one coherent change.
   - State the mechanism: why should this choice find good configurations earlier?
   - Read the branch history first. If earlier revisions attacked the same symptom through the same component and were rejected, do not submit another variant of that component. Change a different component (input representation, target handling, acquisition, candidate set) or target a different loss.
   - Dev gains of a few thousandths have not cleared the promotion margin. Prefer changes that alter many decisions on the tasks where their premise holds and are near no-ops where it does not.
   - Prefer changes that generalize: scale-free handling of inputs and targets, calibrated uncertainty, exploration that decays with evidence, and robust handling of ties, duplicates and constant columns.
   - Do not tune constants to the shown tasks. Justify each constant without reference to them.

3. Engineer for safety when code cannot be run.
   - Treat every proposal as untested. Keep the promoted code path intact except for the change.
   - Wrap new steps in try/except, with fallback to the previous behaviour and then to a valid index.
   - Bound every optimizer and loop by evaluation count, not by clock.
   - Estimate worst-case cost for at least 10,000 pending rows, about 50 dimensions and about 30 observed points. Keep cost near-linear in pending rows.
   - Handle degenerate inputs explicitly. Be deterministic given the seed. Use only the allowed libraries.

4. Make a checkable prediction.
   - Say which task shapes or trial ranges should improve, by roughly how much, and which should be unchanged.
   - Say what result would falsify the idea.

5. Respond to promotion outcomes.
   - If not promoted, assume the gain was below the margin or that some tasks were hurt. Do not repeat it with small constant changes.

