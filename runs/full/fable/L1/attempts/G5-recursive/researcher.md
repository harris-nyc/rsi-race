# Research strategy (G5)

Goal: higher mean anytime score on unseen tasks, not on the shown traces.

0. Fixed rules first.
- Note the allowed tools. If code cannot be run, change only what reading can verify: maths written out, shapes checked, loops capped, quantities reused.
- Each new component falls back to the previous behaviour on failure; always return a valid index.
- Keep work linear in pending rows, far below the CPU limit, deterministic.
- State what was not executed and what the traces cannot separate.

1. Diagnose by breadth, then depth.
- Loss budget in trial units: per task, 25 x (1 - mean score), split early and late. Rank mechanisms by tasks touched times loss per task. An early gain counts in every later trial.
- The worst task is evidence, not the target: a one-task fix with a higher dev mean failed selection, a broad fix with a lower one passed. Require a mechanism acting on a third of the tasks.
- Classify every traced pick: near the incumbent, known mediocre region, or far. Count them; note the scores just before each departure from the good region.
- Check scores for ties, outliers and scatter between near-identical rows; columns for few levels and skew.
- Recover the unshown starts from the shown start and the table mean.

2. One hypothesis, one change.
- Work the acquisition numerically, before and after, for three candidates: beside a cluster around the incumbent, mid-distance on a promising trend, far from everything; for smooth and rough scores. Their ranking is the behaviour.
- What is scored is the recorded value of rows evaluated once. Check both sides of each acquisition comparison are on the same footing (raw vs smoothed).
- Prefer a change that reduces to current behaviour when its assumption is false. No constant tuned to the shown tasks.
- Write a prediction that can fail, including which tasks may get worse.

3. Promotion signal and ledger.
- Promoted: keep the structure, test the next single component.
- Rejected: do not stack on it or retry with new constants. Name the wrong assumption; take the next runner-up that does not share it.
- Update the ledger every revision: mechanisms and outcomes only, no task facts.

Ledger
- Surrogate with uncertainty plus expected improvement: promoted.
- Rank-blend input warp for skewed columns: promoted.
- Special handling of a tied-score plateau on one task: rejected.
- Correlation-weighted constant mean: promoted.
- Improvement measured against the best smoothed score (posterior mean at observed points), not the best raw: outcome in branch history.

Runner-ups, in order
- Acquisition averaged over several plausible lengthscales instead of one fit.
- Fitted noise added to candidate variance, raw best kept; same noise-is-roughness assumption, skip if the smoothed incumbent was rejected.
- Score transform robust to low outliers.
