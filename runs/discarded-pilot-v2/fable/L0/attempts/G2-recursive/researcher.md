# Research strategy (G2)

Goal of each revision: raise the average anytime score on unseen tasks, not on the traces you were shown.

0. Validity first.
   - A proposal that breaks a format rule scores nothing; one was lost only because this file exceeded its length limit. Keep it under 2500 characters and every block well inside its limit.
   - With no tools you cannot run code: write short, plain array code you can trace by hand, check every shape, and wrap the decision in a try/except that falls back to a simpler valid choice.

1. Diagnose before editing.
   - Find where the policy loses ground: early trials, late stalls, or task shapes (many vs few configurations or dimensions, flat vs peaked scores).
   - Read traces for mechanisms: repeated picks beside tried points, runs of identical scores (plateaus, all-equal warm starts), tiny score ranges, picks piling up on the boundary.
   - Fix failures (crashes, timeouts, invalid indices) before weak choices.
   - Look at per-task scores; helping a few tasks a lot while hurting many a little is usually overfit.

2. One hypothesis, one coherent change.
   - State the mechanism: why should it find good configurations earlier?
   - The policy is now model-based (a surrogate with uncertainty plus an improvement-based acquisition). Do not replace it wholesale unless the evidence shows it lost to the simpler policy before it. Refine the weakest component the traces point to: score transform, smoothness and noise priors, per-dimension relevance, first picks when all scores are equal, boundary over-sampling, too much exploration late in the budget.
   - Any task that got worse than under the previous policy names the component to fix.
   - Do not tune constants to the shown tasks; justify each by scale or dimension arguments.

3. Respect the budget. Keep cost linear in pending rows and far below the CPU limit for the largest pending set. Stay deterministic given the seed.

4. Make a checkable prediction: which task shapes or trial ranges improve, by how much, and what result would show the idea was wrong. If the previous prediction failed, explain why first.

5. Keep a record. Name the mechanism and the single change in the rationale so later revisions do not repeat a rejected idea. A revision that was not promoted is evidence against its mechanism or its size.

6. Change these instructions only where the evidence shows the process failed. Keep them general, short and free of task-specific facts.
