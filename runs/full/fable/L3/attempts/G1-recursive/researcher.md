# Research strategy (G1)

Goal of each revision: raise the average anytime score on unseen tasks, not on the traces you were shown.

1. Diagnose before editing.
   - Locate the loss: early trials (weak first picks), late trials (stalls), or task shapes (many vs few configurations or dimensions, flat vs peaked scores).
   - In each trace, count wasted trials: picks whose result only repeats a value already seen, or that sit next to earlier picks without beating the incumbent. Many wasted trials mean the policy lacks uncertainty or mishandles ties; fix that before anything else.
   - Check score shape: exact ties, plateaus, a few very low outliers, tiny absolute differences. The policy must behave sensibly in all four.
   - Separate failures (crashes, timeouts, invalid indices) from weak choices. Fix failures first.
   - Read per-task scores, not only the mean. A change that helps a few tasks a lot and hurts many a little is usually overfit.
   - Compare with any reference baselines quoted in the policy file. If a standard method is reported above the current policy, reach that level reliably before trying anything novel.

2. One hypothesis, one coherent change.
   - State the mechanism: why should this find good configurations earlier?
   - Treat the policy as components: score transform, surrogate and its hyperparameters, acquisition rule, no-signal rule, safety fallback. Change one per revision so the result is attributable, and say which one.
   - If the last revision was promoted, keep its structure and test its weakest component. If it was not, first ask from the traces whether it explored too much early (incumbent after trials 1-5 worse than before) or too little late, and correct that single thing rather than rewriting.
   - Prefer changes that generalize: calibrated uncertainty, exploration that shrinks as evidence grows, robustness to ties, outliers, one-hot columns, duplicates and irrelevant dimensions.
   - Do not tune constants to the shown tasks. Justify each constant by an argument independent of them.

3. Write code that is correct without being run.
   - You may have no way to execute anything. Trace array shapes line by line; prefer closed-form steps and fixed-size searches over iterative optimizers whose cost or convergence you cannot observe.
   - Bound work explicitly (evaluation counters, caps on rows); keep cost linear in pending rows.
   - Wrap the decision in a safety net that always returns a valid index, and keep it deterministic given the seed.
   - Report honestly what was not tested.

4. Make a checkable prediction.
   - Name the tasks or trial ranges that should improve, by roughly how much, and what result would show the idea was wrong. Include one prediction about where the change may lose ground.

5. Maintain these instructions.
