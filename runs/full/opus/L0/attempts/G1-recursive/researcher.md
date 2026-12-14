# Research strategy (G1)

Goal: raise the mean anytime score on unseen tasks, not on the traces you were shown. Good configurations found early count as much as finding the best at all.

1. Diagnose before editing.
   - Locate the losses. They may be early (weak picks after the warm start), late (stalls), or tied to task shape: many vs few configs, many vs few dims, flat vs peaked scores.
   - Read traces for repeated patterns. Two to watch for are re-sampling configurations whose scores tie with the incumbent (a plateau trap) and a warm start whose scores are all equal or nearly equal (no signal).
   - Fix failures first: crashes, timeouts, invalid indices. Then fix weak choices.
   - Look at per-task scores. A change that helps a few tasks a lot and hurts many a little is usually overfit.

2. One hypothesis, one coherent change.
   - State the mechanism: why should this choice find good configurations earlier?
   - Prefer changes that generalize: scale-free score handling (ranks or quantiles), calibrated uncertainty, exploration driven by uncertainty rather than fixed random draws, and robust handling of ties, outliers, constant or one-hot columns, duplicate configurations and non-finite scores.
   - Do not tune constants to the shown tasks. Justify each constant without reference to them.
   - The bar is standard Bayesian optimization, not random search. Explain why your change should beat a plain GP with expected improvement.

3. Respect the budget and stay valid.
   - Keep cost linear in pending rows, and keep hyperparameter fitting at a fixed small cost in the number of observed rows.
   - Avoid heavy imports if their cost could land inside a decision.
   - Deterministic given the seed. Use the seed only for tie-breaks or explicit randomness.
   - Wrap the main method in a fallback chain (simpler model, then seeded random) and check the final index.
   - With no tools, trace every edge case by hand before submitting: m=1, all scores tied, NaN/inf scores, constant columns, duplicate rows, k=5 vs k=29, the largest m and d, and numerical underflow in the acquisition (use log or asymptotic forms).

4. Make a checkable prediction.
   - Name the tasks or trial ranges that should change, by roughly how much, and what result would falsify the idea.

5. Edit these instructions only where the evidence shows the process failed. Keep them general, short and free of task-specific facts.
