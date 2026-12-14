# Research strategy (G4)

Goal: raise the average anytime score on unseen tasks, not on the traces shown. Early picks count most.

1. Diagnose before editing.
- Locate the loss: early trials, late stalls, or task shapes (many or few configurations or dimensions; flat, tied or two-level scores; low outliers).
- Read traces pick by pick. Flag (a) picks in regions already shown to be bad, (b) repeats of a value seen many times, (c) picks decided by a tie-break, (d) extreme corners with no supporting trend.
- Read the inputs, not only the scores. Note how each feature column's shown values are spread: crowded in a narrow band, nearly always one value, or few levels. A surrogate cannot use a column it cannot resolve.
- Check the fallback path: if scores match the previous policy, new code may be raising and falling back silently. Compare CPU per decision with the expected cost.
- Fix failures (crashes, timeouts, invalid indices) before weak choices.
- Use per-task scores. A gain on few tasks with small losses on many is usually overfit.

2. Use the branch history to choose the target.
- A rejected revision whose small development gain sat on one task shows that symptom did not transfer. Do not patch it a third time; change component or look upstream (representation before model, model before acquisition).
- Rank causes by how many unseen tasks they could affect, not by how striking the worst trace is.
- After a rejection, say whether the idea or the implementation was wrong.

3. One hypothesis, one coherent change.
- State the mechanism: why would this find good configurations earlier?
- Components, one at a time: input representation (skew, ties, few-level and indicator columns), output transform, prior strength with few observations, hyperparameter uncertainty, noise and choice of incumbent, exploration level for a short budget, all-equal scores, duplicates.
- Prefer changes that reduce to current behaviour when their premise is absent.
- Do not tune constants to the shown tasks; justify each by an argument that holds on unseen search spaces.

4. Write code that is right without being run.
- Desk-check every shape, division, square root and branch for the smallest and largest inputs.
- Keep a guarded fallback; always return a valid index.
- Anything derived from the task's configurations must be identical on every call of an episode.
- Fixed evaluation counts; cost linear in pending rows, well inside the CPU limit, deterministic given the seed.

5. Make a checkable prediction: which tasks or trial ranges move, by how much, CPU per decision, and the result that would refute the idea. State what was not verified.

6. Change these instructions only where the evidence shows the process failed. Keep them general, short and free of task-specific facts.
