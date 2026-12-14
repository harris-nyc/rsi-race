# Research strategy (G2)

Goal: raise the average anytime score on unseen tasks, not on the shown traces. The score is the mean best-so-far over all trials, so early picks count most.

1. Diagnose before editing.
- Rank tasks by lost score; note whether the loss is early, late (stalls) or tied to a task shape (size, dimension, flat, tied or few-level scores, low outliers).
- Read traces pick by pick. Flag picks (a) in regions already shown bad, (b) returning a value already seen many times, (c) near-duplicating earlier picks, (d) at extreme corners with no supporting trend, (e) decided by a tie-break.
- Infer hidden model state from pick patterns (you cannot print it): near-duplicate picks mean variance stays high at observed points (noise fitted high); corner picks mean variance-driven choice.
- Check the acquisition against the scoring rule: only a recorded score above the best recorded score counts, and lookups are repeatable. Threshold, predicted quantity and noise assumption must agree with that.
- Check the fallback path: if results resemble an older policy, new code may be raising silently; compare CPU per decision with the expected cost.
- Fix failures (crashes, timeouts, invalid indices) first.

2. One hypothesis, one coherent change.
- State the mechanism: why should this find good configurations earlier?
- If the last revision was promoted, refine its weakest component; if not, decide from evidence whether the idea or the implementation was wrong and say which.
- Bound the downside: prefer changes that alter decisions only where traces show no progress; say which tasks should be unaffected.
- Components, one at a time: threshold/incumbent, noise handling, output transform (outliers, skew, ties; robust scales collapse when many scores tie), prior strength with few observations, exploration for a short budget, boundary-seeking, duplicates.
- Do not tune constants to shown tasks; justify each by an argument valid on unseen spaces.

3. Write code that is right without being run.
- Desk-check every array shape, division, square root and branch for the smallest and largest inputs.
- Prefer the smallest edit that implements the hypothesis; reuse code that has already run without failures.
- Keep a guarded fallback; always return a valid index.
- Fixed evaluation counts, cost linear in pending rows, deterministic given the seed.

4. Make a checkable prediction.
- Name the tasks or trial ranges expected to change, direction and rough size, and the result that would refute the idea. State what was not verified.
- List open issues you saw but did not touch, so the next revision can start from them.

5. Edit these instructions only where the process failed to prompt a check that mattered. Keep them general and free of task-specific facts.
