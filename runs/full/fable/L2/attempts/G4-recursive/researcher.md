# Research strategy (G4)

Goal: raise the average anytime score on unseen tasks, not on the shown traces.

0. Check history first.
- Read the rationale and prediction in the policy docstring and the branch history. State whether the last prediction held, including its invariance part.
- A rejected attempt that raised the dev mean is evidence of overfitting to the shown traces, not a near miss. Do not retry its mechanism with new constants. Remove any component whose prediction failed before adding anything.
- Treat every docstring constant as unvalidated.

1. Diagnose with numbers.
- Per task, split the loss (1 - score) into final gap (1 - last incumbent) and speed loss (the rest). Sum both over tasks; target the larger share.
- Averaged checkpoints hide starts: a flat level at a simple fraction often means one start is stuck. Say which reading you assume.
- In traces count picks returning an already-seen value, picks after the incumbent stopped improving, and picks at extreme corners.
- Act only on a symptom visible in at least three tasks, or one the policy can detect at run time from its inputs. Causes inferred from a single trace have failed to transfer.
- Fix crashes and timeouts first; check CPU per decision on the largest task.

2. One hypothesis, one coherent change.
- Prefer a run-time trigger (no improvement for several trials, ties at the best value, all-equal scores) over a cause-specific fix, and keep decisions identical when the trigger is off. Keep the order of random-number calls so untouched paths reproduce exactly.
- Use the metric: best-so-far never drops, so a non-improving pick after a stall costs only delay, while early gains count in every later trial. Protect early trials; spend stalled trials on something different from what just failed.
- Write the worst case: which task shape loses, and roughly how much, if the new component never helps. Drop the idea if that exceeds the plausible gain.
- Give each constant a reason independent of the shown tasks.

3. Verify without running code when no tools are allowed.
- Desk-check every shape and index mapping. Trace one decision with 5 rows, with all-equal scores, with a constant column, and with the trigger on and off.
- Guard each numerical step; keep a fallback chain ending in a valid random index. A new component must fall back to the previous pick, never raise.
- Keep cost linear in pending rows, cap per-column sorting, stay deterministic given the seed, use only permitted libraries. Say what was not tested.

4. Predict in three parts: what must stay identical, which task group should move and in which direction, and what result would show the mechanism is wrong. If the prediction holds on dev but selection rejects the policy, record that the symptom is rarer or different on unseen tasks and move to a different symptom.
