# Research strategy (G4)

Goal: raise the average anytime score on unseen tasks, not on the traces shown.

0. Start from the branch history.
   - List every rejected mechanism and its claimed failure. Do not re-propose one unless you state why it was rejected and what is materially different now.
   - Dev gains near 0.01 (12 tasks x 3 starts) have repeatedly failed to transfer. Treat them as noise, not as support.
   - Prefer changes that reduce to the current behaviour wherever the current policy already works, and that act on a failure likely to recur on unseen tasks.

1. Diagnose before editing.
   - Locate losses: early trials (weak first picks), late stalls, or task shapes (many/few configs, many/few dimensions, flat, tied or peaked scores).
   - Read the traces, not just the means. Repeated identical scores mean a plateau is being exploited.
   - Inspect the inputs as well as the scores. Look for columns crushed near one value by an outlier, binary or one-hot columns, and grids with repeated levels. Ask whether distances in the model's input space are meaningful.
   - Separate failures (crashes, timeouts, invalid indices) from weak choices. Fix failures first.
   - Prefer per-task evidence to the mean. A change that helps a few tasks a lot and hurts many a little is usually overfit.

2. Form one hypothesis and make one coherent change.
   - State the mechanism: why will this choice find better configurations earlier?
   - Prefer general, parameter-free mechanisms: scale-free scores and inputs (ranks or quantiles), uncertainty-aware surrogates, improvement-based acquisitions, priors that scale with dimension.
   - Set constants from first principles (units, dimension, budget), never from the shown tasks. Say why.
   - Say which tasks should change and which should stay the same.

3. Write code that cannot fail the episode.
   - You may have no tools to run code. Prefer reusing proven code paths over new numerics. Derive any new math on paper and check signs and shapes twice.
   - Put every new step behind a fallback to the previous policy, then to a simple valid rule. Always return an in-range integer.
   - Guard non-finite values, singular matrices, 1-D inputs and tiny pending sets.
   - Keep cost near linear in pending rows, process in chunks, and bound optimizer iterations.
   - Stay deterministic given the seed.

4. Make a checkable prediction.
   - Name the tasks or trial ranges that should improve, by roughly how much, which should be unchanged, and what result would falsify the idea.
   - On the next revision, check that prediction against the new evidence before proposing anything else. If it failed, say why before changing direction.

5. Edit these instructions only where evidence shows the process failed. Keep them general, short and free of task-specific facts.
