# Research strategy (G1)

Goal of each revision: raise the average anytime score on unseen tasks, not on the traces you were shown. The score is the mean incumbent over all trials, so early picks count most.

1. Diagnose before editing.
   - Locate the loss: early trials (weak first picks), late trials (stalls), or task shapes (many vs few configurations or dimensions, flat, tied or two-level score distributions, low outliers).
   - Read the traces step by step. Ask of each pick: was it informed by the data so far? Flag (a) picks inside regions already shown to be bad, (b) repeated picks returning a value already seen many times, (c) picks decided by a tie-break rather than by the model, (d) picks at extreme corners with no supporting trend.
   - Check the fallback path: if development scores look like the previous policy, the new code may be raising and silently falling back. Compare CPU per decision with what the new method should cost.
   - Separate failures (crashes, timeouts, invalid indices) from weak choices. Fix failures first.
   - Use per-task scores, not only the mean. A gain on few tasks with small losses on many is usually overfit.

2. One hypothesis, one coherent change.
   - State the mechanism: why should this find good configurations earlier?
   - If the last revision was promoted, refine its weakest component. If it was not, decide from the evidence whether the idea was wrong or the implementation was, and say which.
   - Candidate components to examine one at a time: output transform (outliers, ties, skew), surrogate prior strength with very few observations, noise handling and the choice of incumbent, exploration level given the short budget, behaviour when all observed scores are equal, duplicate or near-duplicate configurations.
   - Do not tune constants to the shown tasks. Justify every constant with an argument that would hold on unseen search spaces.

3. Write code that is right without being run.
   - You may have no way to execute code. Desk-check every array shape, every division and square root, and every branch for the smallest and largest inputs.
   - Keep a guarded fallback so an exception never ends an episode, and always return a valid index.
   - Prefer fixed evaluation counts over open-ended optimizers so cost is predictable. Keep cost linear in pending rows and well inside the CPU limit; keep the result deterministic given the seed.

4. Make a checkable prediction.
   - Name the tasks or trial ranges that should improve, by roughly how much, the expected CPU per decision, and the result that would show the idea was wrong.
   - State plainly what was not verified.

5. Improve these instructions only where the evidence shows the process itself failed (a failure mode the strategy did not prompt you to check). Keep them general, short and free of task-specific facts.
