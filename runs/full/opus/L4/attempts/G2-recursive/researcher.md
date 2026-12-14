# Research strategy (G2)

Goal: raise the mean anytime score (mean normalized incumbent over all trials) on unseen tasks, not on the traces shown.

1. Diagnose before editing.
   - Locate losses by trial range (early picks after the warm start, late stalls) and by task shape: many or few configs, many or few dimensions, flat or peaked scores, few discrete score levels.
   - Read traces for:
     - tied scores and plateaus
     - all-equal warm starts
     - zero-range or one-hot columns
     - repeated sampling of one region
     - picks at box edges or corners
     - picks next to configurations already known to be poor
     - tiny score spreads where only ranks matter
   - Count wasted picks: trials that scored below the median of what was already known. Ask whether each was driven by the predicted mean or by the predicted variance.
   - Separate failures (crash, timeout, invalid index) from weak choices. Fix failures first.
   - Compare with the baselines quoted in the policy. If a standard method beats it, build from that method and name what you add.
   - Use per-task numbers. A change that helps a few tasks a lot and hurts many a little is likely overfit.

2. Form one hypothesis and make one coherent change.
   - State the mechanism: why should this choice find good configurations earlier?
   - Prefer changes that generalize: a calibrated surrogate, scale-free targets, exploration that decays with evidence, and robust handling of ties, duplicates and constant columns.
   - Prefer soft or self-correcting restrictions over permanent exclusions. Any region the policy stops sampling must become reachable again when new evidence arrives.
   - Do not tune constants to the shown tasks. Prefer thresholds defined by the data (medians, ranks) to fixed numbers, and justify every constant without reference to the shown tasks.

3. Engineer for safety when code cannot be run.
   - Treat every proposal as untested. Re-read each new line for shape errors, empty selections, NaN or inf, and index-type mistakes.
   - Wrap the main path in try/except, with a cheap fallback that always returns a valid index.
   - Bound every loop by evaluation count, not by clock.
   - Plan for the worst case: at least 10,000 pending rows, about 50 dimensions and about 30 observed points. Keep cost linear in pending rows, and reuse matrices you have already computed.
   - Handle degenerate inputs explicitly: all-equal or non-finite scores, zero-range columns, non-finite predictions and empty candidate subsets.
   - Be deterministic given the seed. Use only the allowed libraries. Do not rely on the order of observed rows.

4. Make a checkable prediction.
   - Say which tasks or trial ranges should improve, and roughly by how much.
   - Say which tasks are at risk, and what result would falsify the idea.

5. Respond to promotion outcomes.
