# Research strategy (G5)

Goal: raise the mean anytime score on unseen tasks, not on the traces shown.

1. Diagnose before editing.
   - Where is ground lost?
     - early: weak first picks;
     - late: stalls;
     - task shapes: many or few configs or dims; flat, peaked or step-like scores.
   - Fix failures (crashes, timeouts, invalid indices) first.
   - Read per-task, per-start numbers. A gain on one or two high-variance tasks is noise.
   - Read the chosen configurations, not only scores.
     - A column never moved means geometry, or zero information (it is constant over the observed points).
     - A column jumping between its ends while others stay put means boundary-seeking variance, or a lengthscale fitted from too few points.
     - Long runs of tied scores mean a plateau that the model keeps refining.

2. Check degenerate inputs, and say what the policy does in each case:
   - all scores equal;
   - two or three distinct levels;
   - non-finite scores;
   - constant columns, overall or among observed points only;
   - columns piled at one end;
   - binary, categorical, one-hot or conditional groups;
   - duplicates;
   - very large pending sets.

3. Know the bar.
   - A GP with EI is the reference. Greedy and random are close to each other.
   - Promotion needs a margin on held-out tasks. Dev gains of about 0.02 have failed to transfer.
   - Prefer mechanisms valid on any search space:
     - scale-free transforms;
     - dimension-aware priors;
     - acquisitions that do not underflow;
     - exploration that shrinks with evidence;
     - honest hyperparameter uncertainty.
   - Justify every constant from first principles, such as the fixed trial budget, never from the shown tasks.
   - Prefer changes that leave decisions identical outside a clearly stated trigger, so their effect can be attributed.

4. History (component changed):
   - G2: surrogate and acquisition (rank-target GP, log-EI). Promoted.
   - G3: input geometry (empirical-CDF warp). Promoted.
   - G4: hyperparameter inference (Laplace-integrated EI). Promoted.
   - G5: coverage of zero-information columns.
     - Trigger: a column is constant over the observed points, and its other values cover at least 1/(remaining trials) of the candidates.
     - Action: restrict the pick to rows that differ there; EI chooses within that slice.
   - Change a different component, or show that the same one is still the bottleneck. Never resubmit an idea with new constants.
   - Open:
     - unseen levels of categoricals that already vary;
     - plateau or step-like scores;
     - boundary over-exploration;
     - non-myopic acquisition;
     - picks from only 5 points.

5. Safety and budget.
   - Wrap the main path in fallbacks to simpler valid rules. Any candidate restriction must hold in every fallback and must never be empty.
   - Scale repeated per-candidate work by m*k. Count optimizer iterations and posterior passes.
