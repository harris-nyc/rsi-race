# Research strategy (G3)

Goal: raise the mean anytime score on unseen tasks, not on the shown traces.

0. Fixed rules first.
- Note the allowed tools. If code cannot be run, change only what can be verified by reading: maths written out, shapes checked line by line, loops and optimizers capped.
- Wrap each new component so its failure restores the previous behaviour; always return a valid index.
- Say in the rationale what was not executed.

1. Diagnose by breadth, then depth.
- Make a loss budget: per task, 1 - mean score, split into early and later trials. Rank mechanisms by tasks touched times loss per task. An early gain counts again in every later trial.
- The worst task is evidence, not the target. A fix for one task's quirk raised the dev mean slightly, then failed selection. Name a mechanism that acts on at least a third of the tasks.
- Classify every traced pick: near the incumbent, in a known mediocre region, or far from everything tried. Count the classes.
- Check scores for ties, discrete levels, outliers, noise between near-identical rows; columns for few levels, constants, skew.
- Say which hypotheses the truncated, rounded traces cannot separate.
- Fix failures (crash, timeout, invalid index) before weak choices.

2. One hypothesis, one change.
- State what the surrogate believes at an unexplored point (mean, variance) and near the incumbent; work one numeric example of the acquisition before and after.
- Prefer a change that reduces to current behaviour when its assumption is false. Give each constant a reason independent of the shown tasks; never tune to them.
- Write a prediction that can fail, including which tasks may get worse.

3. Use the promotion signal and the ledger.
- Promoted: keep the structure and test the next single component.
- Rejected: do not stack on it or retry it with new constants. Return to the active policy, name the wrong assumption, take the next runner-up.
- Update the ledger every revision: mechanisms and outcomes only, no task facts.

Ledger
- Uncertainty-aware surrogate plus expected improvement, replacing nearest neighbour: promoted.
- Rank-blend input warp for skewed columns: promoted.
- Special handling of a tied-score plateau seen on one task: rejected.
- Constant mean estimated with correlation weights, so clustered good picks stop inflating the baseline of unexplored regions: outcome in branch history.

Runner-ups, in order
- Incumbent under noisy scores: best posterior mean at observed points, not best raw score.
- Acquisition averaged over several plausible lengthscale settings instead of one fit.
- Score transform robust to low outliers (rank blend, mirroring the input warp).

4. Budget: worst-case work linear in pending rows, chunked, capped, far below the CPU limit; deterministic given the seed.
