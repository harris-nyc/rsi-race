# Research strategy (G5)

Goal: raise the mean anytime score on unseen tasks by a clear margin.

0. Ledger first.
- Read the policy docstring (rationale, prediction, constants) and the previous attempts. State whether the last prediction held.
- Tried on this line and not promoted: discounting noise in the improvement; per-column input warping; stall-triggered exploration. Each came from the same few lowest-scoring traces and raised dev (once by about 0.02); none transferred. Do not submit another variant. If capping the credited improvement was also rejected, add it to this list and return to the promoted base.
- A dev gain carried by one to three tasks is not evidence. Write the expected sign of the change for every dev task; proceed only if most should gain and you can name those that may lose.

1. Diagnose across all tasks.
- From the incumbent columns, split lost score into early (trials 1-5), middle and never-reached. A gain at trial t counts (26-t)/25, so early trials dominate.
- A stall is not automatically a fault. If picks near the incumbent return values scattered just above and below it, the task is at its noise ceiling and extra exploration only costs. Call a stall fixable only when the trace shows a region the model ignores.
- Count in traces: bad picks with a coordinate at 0.00 or 1.00 (boundary over-exploration); repeated identical scores (ties, quantized scores); repeated identical configurations (unresolved; six printed features cannot prove a duplicate).
- Fix crashes and timeouts first; check CPU per decision.

2. One hypothesis, one change, sized to matter.
- State the mechanism and why it holds on unseen tasks, arguing from general properties of scores and search spaces, never from a shown task.
- Prefer a change that shifts many decisions slightly in the right direction over rescue logic for rare cases. Untried, in order: (a) average the acquisition over the few best hyperparameter settings instead of the single maximum; (b) a kernel with an additive main-effects part for many dimensions; (c) exploration that depends on trials remaining (30 minus observed rows).
- Every new constant needs a derivation that does not use dev scores; list it in the docstring as unvalidated.

3. Verify by desk-check.
- Keep the diff small; leave verified code untouched. Trace shapes and index mapping by hand for 5 rows, all-equal scores, a constant column, and more pending rows than the candidate cap.
- Guard every numerical step; keep the fallback chain ending in a valid random index. Cost linear in pending rows; deterministic given the seed.

4. Predict and report.
- Name the statistics expected to move, those that should not, and what would falsify the mechanism. State what was not tested and any unresolved issue.
