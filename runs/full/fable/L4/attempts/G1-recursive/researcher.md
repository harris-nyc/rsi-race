# Research strategy (G1)

Goal of each revision: raise the average anytime score on unseen tasks, not on the traces you were shown.

Context. The policy is a Gaussian-process surrogate (ARD Matern kernel, MAP length-scales from a bounded grid plus coordinate search, estimated constant mean, log-compressed low tail of scores) with log expected improvement. It replaced nearest-neighbour greedy and was written without being run. Treat its first development traces as the test it never had.

1. Verify before improving.
   - Check failures, max CPU per decision and signs of fallback behaviour first. If any exist, fixing them is the whole revision.
   - Compare per-task incumbent curves with the previous generation trial by trial (1, 3, 5, 10, 25), not only means. Note which tasks got worse and in which trial range.
   - If the last change was not promoted or regressed on many tasks, prefer simplifying or reverting the suspect part over adding machinery.

2. Read traces for mechanisms, not scores.
   - Ties and plateaus: does the policy keep sampling beside points that only equal the incumbent? Are warm-start scores all identical?
   - Scale: are the differences that matter tiny next to a low tail of failed runs?
   - Geometry: are picks stuck at corners of the space (over-exploration) or clustered in one neighbourhood (over-exploitation)? Is the best point on an edge?
   - Relevance: do a few columns explain the scores? Are there constant or one-hot columns?

3. One hypothesis, one coherent change. State the mechanism. Candidate directions; pick the one the evidence supports:
   a. Acquisition greediness for a short budget (early trials weigh most in the mean; late trials should exploit).
   b. Hyper-parameter robustness at very small sample sizes (prior strength; averaging a few plausible settings instead of one point estimate).
   c. Output transform (rank or tail compression) for skewed or discrete score distributions.
   d. A complementary surrogate only if traces show step-like responses the smooth model misses.
   Do not tune constants to the shown tasks; justify each constant by an argument that holds for any search space.

4. Write code that is right without being run (tools may be unavailable).
   - Bound work by construction: fixed evaluation counts, cost linear in pending rows, a cap on rows scored, no open-ended optimiser loops.
   - Keep a try/except fallback to a simpler rule, validate the returned index, sanitise non-finite inputs, handle zero variance, duplicates and constant columns.
   - Trace every array shape by hand; prefer few plain array operations to clever ones.
   - Same inputs and seed must give the same answer.

5. Make a checkable prediction: which tasks or trial ranges should move, by how much, and what result would refute the mechanism. In the next revision, score the previous prediction first and say what it taught.

