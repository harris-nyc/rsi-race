# Research strategy (G2)

Goal of each revision: raise the average anytime score on unseen tasks, not on the traces shown.

Context. The policy is a Gaussian-process surrogate (ARD Matern kernel, MAP length-scales from a bounded grid plus coordinate search, constant mean, log-compressed low tail of scores) with log expected improvement. G2 changed one thing: each feature column is replaced by its mid-rank empirical CDF over all configurations of the task (observed + pending). Reason: some columns pile most configurations at one end of [0,1]; there the model could not separate candidates, and exploration went to nearly empty corners. It was written without being run.

1. Score the last prediction first, then verify.
   - Say whether the predicted tasks and trial ranges moved, and what that teaches about the mechanism.
   - Check failures, max CPU per decision and fallback signs. If any exist, fixing them is the whole revision.
   - Compare per-task incumbent curves with the previous generation at trials 1, 3, 5, 10, 25, not only means.
   - If the last change was not promoted or hurt several tasks, weaken or revert it before adding anything. For the warp: average raw and rank coordinates, or choose raw vs warped by marginal likelihood, or drop it.

2. Read traces for mechanisms, not scores.
   - Printed coordinates are rounded. Rows that look equal but score differently mean hidden variation in a compressed column, or noise. Decide which before acting.
   - Geometry: are picks spread over the candidate pool, stuck at extremes, or clustered in one neighbourhood?
   - Plateaus: does the policy keep sampling a region whose scores are equal and just below the incumbent? Is the incumbent an isolated lucky value whose neighbours are poor?
   - Start: are all warm-start scores identical, and how many trials pass before the first informative score?
   - Scale: are scores quantised, or dominated by a failure level?

3. One hypothesis, one coherent change. State the mechanism. Open directions; pick the one the evidence supports:
   a. Plateau handling: stop spending trials where the model already predicts "equal to but not above the best".
   b. Uninformative start: a spread-out or pool-central pick rule until scores differ.
   c. Noise and quantised scores: noise floor, or an incumbent defined by the model mean rather than one observation.
   d. Hyper-parameter robustness at tiny sample sizes: average a few plausible settings instead of one point estimate.
   e. Greediness for a short budget: early trials weigh most in the mean.
   Justify each constant by an argument valid for any search space; do not tune to the shown tasks.

4. Write code that is right without being run.
   - Bound work by construction: fixed evaluation counts, cost linear in pending rows, caps on rows and on sorted cells, no open-ended loops.
   - Keep the try/except fallback, validate the index, sanitise non-finite inputs, handle zero variance, duplicates and constant columns.
