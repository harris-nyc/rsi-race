# Research strategy (G2)

Goal: raise the average anytime score on unseen tasks, not on the traces shown.

0. Check the last prediction first.
- The policy docstring records the last change, its prediction and how to revert it. State whether each part held. If the change did not deliver, revert it as recorded before adding anything; never stack fixes on an unverified base.

1. Diagnose with a loss budget.
- Compute 1 - score per task, sort, and name the failure class behind the largest share: weak first picks, a stall after early gains, or no gain over the warm start. Fix that class only.
- Checkpoints are means over starts. A value stuck at a simple fraction usually means one start is stuck while the others finished; reason per start.
- Count wasted trials: repeated values, picks packed around an earlier pick, near-duplicates, corner picks. A tight cluster of scattered values just below the incumbent means noise is credited as attainable improvement; identical values over a wide area mean a tie plateau with negligible fitted noise. Different fixes; say which you address.
- Fix failures (exception, timeout, invalid index) before weak choices. Check CPU on the largest task.

2. One hypothesis, one change, tested by arithmetic.
- Before choosing a fix, hand-compute the acquisition for a point inside the over-sampled cluster and for a far point, under the current rule and each candidate fix, in units of the noise scale. Reject any fix that makes the stalled region more attractive, however standard it is.
- Bound the downside: prefer a change that is an exact no-op on the first decision and while the incumbent keeps improving; accept small losses near the ceiling only when stalled tasks can gain far more.
- Early weakness: reduce exploration. Late stalls: increase it through a trigger that resets when the incumbent improves. Change one, not both.
- Give each new constant a reason independent of the shown tasks (budget fraction, geometry, units).

3. Verify without running code when no tools are allowed.
- Change few lines; keep the verified base verbatim. Desk-check shapes and index mappings on the changed lines with 5 observed rows, all-equal scores, tied maxima and a constant column.
- Guard numerical steps; keep the fallback chain ending in a valid random index; stay deterministic and linear in pending rows.
- Name every input assumption the interface does not guarantee (such as row order) and what happens if it is false.

4. Predict and record.
- Three parts: one that must hold by construction (shows the change is wired as intended), one about the target tasks, one about tasks that must not get worse.
- Write the change, prediction, revert instruction and open failure classes into the policy docstring. Report what was not tested.
