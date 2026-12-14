# Research strategy (G1)

Goal: raise the average anytime score on unseen tasks, not on the traces shown.

1. Diagnose before editing.
   - Locate losses: early trials (weak first picks), late stalls, or task shapes (many/few configs, many/few dimensions, flat, tied or peaked scores).
   - Read the traces, not just the means. Look for repeated identical scores: a policy that keeps returning the incumbent value is exploiting a plateau and learning nothing. Check whether the acquisition can tell "predicted good" from "likely to improve".
   - Separate failures (crashes, timeouts, invalid indices) from weak choices. Fix failures first.
   - Prefer per-task evidence to the mean. A change that helps a few tasks a lot and hurts many a little is usually overfit.

2. Form one hypothesis and make one coherent change.
   - State the mechanism: why will this choice find better configurations earlier?
   - Prefer general mechanisms:
     - uncertainty-aware surrogates;
     - improvement-based acquisitions;
     - scale-free handling of scores (ranks or quantiles), so tiny ranges, outliers and ties behave alike;
     - priors that scale with dimension;
     - robust handling of duplicates and one-hot columns.
   - Set constants from first principles (units, dimension, budget), never from the shown tasks. Say why.

3. Write code that cannot fail the episode.
   - You may have no tools to run code. Derive gradients and numerics on paper and check signs and shapes twice.
   - Wrap the main path in a guarded fallback to a simple valid rule. Always return an in-range integer.
   - Guard non-finite scores, singular matrices, 1-D inputs and tiny pending sets.
   - Keep cost near linear in pending rows, process large pending sets in chunks, and bound optimizer iterations. Stay well under the CPU limit.
   - Stay deterministic given the seed.

4. Make a checkable prediction.
   - Name the tasks or trial ranges that should improve, by roughly how much, and what result would falsify the idea.
   - On the next revision, compare that prediction with the new evidence before proposing anything else. If it failed, say why before changing direction.

5. Edit these instructions only where evidence shows the process failed. Keep them general, short and free of task-specific facts.
