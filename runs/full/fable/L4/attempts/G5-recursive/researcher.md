# Research strategy (G5)

Goal: raise the average anytime score on unseen tasks, not on the traces shown. Promotion needs a clear margin; dev mean alone does not predict it.

Ledger (one line per revision)
- G1: GP surrogate with log EI. Promoted.
- G2: one committed geometry for heavy-tailed columns. Rejected.
- G3: GP in raw and pool-rank geometry, EI averaged by evidence. Dev flat, promoted.
- G4: plateau escape: with 3+ scores tied at the maximum, every second decision takes the largest sd (rank geometry). Dev +0.002, promoted. Residual: one start never escaped; escape picks mostly hit known-low regions; a sparse column range was never visited.
- G5: escape picks alternate raw sd and rank sd (raw first) and skip rows whose nearest observed point scored in the lower half of the observed range. Not run before submission.

1. Score the last prediction first. In plateau episodes label each pick (EI, raw escape, rank escape) and tabulate returns: new, tied, low.
  - Raw escapes reached unvisited column ranges and the stuck start escaped: keep; go to 3.
  - Reached them, got tied or low: no gain in sparse tails; restore G4 escapes, go to 5.
  - Never reached them: fitted-metric sd does not target unseen coordinate values. Use the largest single-column gap instead (row with a coordinate farthest from every observed value of that column).
  - Dev moved, not promoted: raw tails cost elsewhere; make them rarer or revert.
  - Episodes without 3+ ties at the maximum must match G4 exactly; a difference is a bug.

2. Verify: failures, max CPU per decision, fallback signs. Compare curves per start, not only per task; a mean can hide one start that never moves.

3. Find where score is lost: rank tasks by (1 - score); flat incumbent stretches are the target. Estimate gain before coding (tasks x trials x size / all tasks); under 0.005, pick something else.

4. Read traces as the model sees them.
  - Count picks returning exactly the incumbent, a repeated lower value, or isolated low values; above a quarter of the budget is the failure to fix.
  - Coverage: per column, note the interval of values picked. A wide unvisited interval while visited picks return repeated values is a coverage failure, whatever sd says.
  - Explain picks with numbers: mean, sd, EI by hand for a chosen row and for a row in the region that later proved good.

5. One hypothesis, one coherent change, mechanism stated. Untried:
  a. Flat early curves without ties: local step from the best point.
  b. Noisy optimum: model-based incumbent instead of the noisy maximum.
  c. More escape turns as ties accumulate.
  d. Averaging over length-scale and noise settings.
  A new rule needs an explicit trigger, a worst case and a bound on trials it can divert. Justify constants for any search space; never tune to shown tasks.
