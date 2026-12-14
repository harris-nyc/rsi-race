# Research strategy (G5)

Goal: raise the average anytime score on unseen tasks, not on the traces shown. Early picks count most.

1. Diagnose before editing.
- Rank tasks by lost score. Locate the loss: early trials, late stalls, or task shapes (size, dimension; flat, tied or two-level scores; low outliers). Prefer one mechanism that explains several weak tasks over a patch for one trace.
- Read traces step by step. Flag picks (a) in regions already shown to be bad, (b) returning a value already seen many times, (c) decided by a tie-break, (d) at extreme corners with no supporting trend, (e) repeating an evaluated configuration.
- Compare what the acquisition optimizes with what the score rewards: recorded values from a deterministic lookup. Check its threshold, its spread, and whether ties and disappointing results change later picks.
- If dev scores match the previous policy, the new code may be failing and falling back silently; compare CPU per decision with the expected cost.
- Fix failures (crashes, timeouts, invalid indices) before weak choices. Use per-task scores, not only the mean.

2. Use the branch history.
- Promotion needs a clear margin on unseen tasks; small dev gains from fixes aimed at one trace have been rejected repeatedly. If two rejected revisions attacked the same symptom, do not patch it the same way again: explain why they fell short, then fix the broader mechanism or move to the next largest loss.
- For each rejected attempt say whether the idea or the implementation was wrong. If the record does not show what was changed, say so; do not assume.

3. One hypothesis, one coherent change, with a stated mechanism.
- Components to examine one at a time: output transform, scaling of crowded input columns, prior strength with few observations, noise and the incumbent, exploration level for the short budget, all-equal scores, duplicates.
- Do not tune constants to the shown tasks; justify each by an argument that holds on unseen search spaces. Prefer changes that reduce to the previous behaviour where the model is already well calibrated.

4. Write code that is right without being run.
- Desk-check every array shape, division, square root and branch for the smallest and largest inputs.
- Keep a guarded fallback; always return a valid index. Use fixed evaluation counts, cost linear in pending rows, determinism given the seed.

5. Report for the next revision.
- Start the rationale with the change itself in one sentence; later revisions see only its first few hundred characters. Then the failure, then what was not verified.
- Prediction: tasks or trial ranges that should improve, by how much, CPU per decision, and the result that would disprove the idea.

6. Change these instructions only where the evidence shows the process itself failed; keep them general and short.
