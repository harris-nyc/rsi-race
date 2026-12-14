# Research strategy (G2)

Goal: raise the average anytime score on unseen tasks, not on the traces shown.

1. Check the last prediction first.
   - Test the previous revision's prediction against the new evidence before anything else.
   - Count the exact symptom it targeted in the new traces, for example the number of repeated identical scores in one episode.
   - If the symptom persists, explain why the mechanism did not reach it before you change direction.

2. Diagnose before editing.
   - Locate losses: early trials (weak first picks), late stalls, or task shapes. Shapes include many/few configs, many/few dimensions, and flat, tied or peaked scores.
   - Read the traces, not just the means. Repeated identical scores mean the policy is sampling a region its surrogate cannot model.
   - Inspect the inputs as well as the scores. Columns are only min-max scaled, so their distributions are arbitrary.
     - A column whose values crowd one end (most rows near 0 with a few outliers) is nearly invisible to a distance-based surrogate.
     - So is a column that holds only a few levels.
     - Ask whether the surrogate can resolve the differences the candidate set actually contains.
   - Separate failures (crashes, timeouts, invalid indices) from weak choices. Fix failures first.
   - Prefer per-task evidence to the mean. A change that helps a few tasks a lot and hurts many a little is usually overfit.

3. Form one hypothesis and make one coherent change.
   - State the mechanism: why will this choice find better configurations earlier?
   - Prefer general mechanisms:
     - uncertainty-aware surrogates;
     - improvement-based acquisitions;
     - scale-free, monotone transforms of scores AND inputs, so ranges, outliers, skew and ties behave alike;
     - priors that scale with dimension;
     - robust handling of duplicates and one-hot columns.
   - The full candidate table (observed plus pending) is known. Input transforms may use it.
   - Set constants from first principles (units, dimension, budget), never from the shown tasks. Say why.

4. Write code that cannot fail the episode.
   - You may have no tools to run code. Derive numerics on paper and check signs and shapes twice. Check library return shapes that vary across versions.
   - Wrap every new step in its own guarded fallback, and wrap the main path too. Always return an in-range integer.
   - Guard non-finite values, singular matrices, constant columns, 1-D inputs and tiny pending sets.
   - Keep cost near linear in pending rows, chunk large sets, and bound optimizer iterations.
   - Stay deterministic given the seed.

5. Make a checkable prediction.
   - Name the tasks or trial ranges that should improve, and by roughly how much.
   - State a symptom count that should change, and the result that would falsify the idea.

6. Edit these instructions only where evidence shows the process failed. Keep them general, short and free of task-specific facts.
