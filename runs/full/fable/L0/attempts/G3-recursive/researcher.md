# Research strategy (G3)

Goal: raise the average anytime score on unseen tasks, not on the traces shown. The score is the mean incumbent over all trials, so early picks count most.

1. Diagnose before editing.
- Locate the loss: early trials, late stalls, or task shapes (many vs few configurations or dimensions; flat, tied or few-level scores; low outliers).
- Read traces step by step. Flag picks (a) in regions already shown to be bad, (b) returning a value already seen many times, (c) decided by a tie-break, (d) at extreme corners with no supporting trend.
- Name the model assumption each flagged pick violates (smooth response, equal noise everywhere, continuous scores, reward on the latent mean instead of the recorded value). Fix the assumption, not the symptom.
- Rank failures by shortfall per task times the share of tasks likely to show it. Use the per-task incumbent curves, not only the traces.
- If scores match the previous policy, suspect a silent fallback; compare CPU per decision with the expected cost.
- Fix crashes, timeouts and invalid indices before weak choices.

2. One hypothesis, one coherent change.
- State the mechanism: why should this find good configurations earlier?
- Read the branch history first. A rejected attempt with a small development gain had too small or too narrow an effect: do not resubmit its mechanism; attack the failure through a different assumption or take the next-largest failure.
- Prefer a change with a data-driven trigger that leaves decisions exactly unchanged when the trigger is absent; risk stays confined to the intended tasks and the prediction is sharper.
- Let the data set the strength of the change (for example by cross-validation) rather than a hand-set constant.
- Components to examine one at a time: output transform, prior strength with few observations, noise and incumbent choice, exploration level, ties and score levels, duplicates, corner-chasing in early trials.
- Do not tune constants to the shown tasks; justify each with an argument that holds on unseen search spaces.

3. Write code that is right without being run.
- Desk-check every array shape, division, logarithm and square root, and each branch for the smallest and largest inputs.
- Keep a guarded fallback so an exception never ends an episode; always return a valid index.
- Use fixed evaluation counts; keep cost linear in pending rows, well inside the CPU limit, deterministic given the seed.

4. Make a checkable prediction.
- Name what should change, what must stay identical, the expected size, the CPU per decision, and the result that would show the idea was wrong.
- State plainly what was not verified.

5. Change these instructions only where the evidence shows the process failed. Keep them general, short and free of task-specific facts.
