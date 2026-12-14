# Research strategy (G4)

Goal: raise the mean anytime score on unseen tasks, not on the traces shown.

1. Diagnose before editing.
   - Where is ground lost?
     - early: weak first picks;
     - late: stalls;
     - task shapes: many or few configs, many or few dims, flat, peaked or step-like scores.
   - Fix failures (crashes, timeouts, invalid indices) before weak choices.
   - Read per-task, per-start numbers. A gain from one or two high-variance tasks is noise.
   - Read the chosen configurations, not only scores.
     - A column never moved, or moved only in a tiny range, points to geometry (scaling, distance).
     - A column that jumps erratically while others stay put means the model treats it as irrelevant. That may be a lengthscale fitted from too few points, not a fact.

2. Check degenerate inputs explicitly. Each one has caused stalls before:
   - all scores equal;
   - two or three distinct levels;
   - non-finite scores;
   - constant columns, overall or among observed points only;
   - columns piled at one end of [0, 1];
   - binary, categorical or one-hot groups;
   - duplicate or near-duplicate configurations;
   - very large pending sets.
   Say what the policy does in each case.

3. Know the bar.
   - Greedy and random are close. A GP with expected improvement is the reference.
   - Promotion needs a margin on held-out tasks. A dev gain of about 0.02 has failed to transfer.
   - Prefer mechanisms that work on any search space:
     - scale-free transforms (ranks, quantiles);
     - dimension-aware priors;
     - acquisitions that do not underflow;
     - exploration that shrinks as evidence grows;
     - honest uncertainty about hyperparameters, not only function values.
   - Justify every constant from first principles. Avoid constants tuned to the shown tasks.

4. Learn from history. Components changed so far:
   - G2: surrogate and acquisition (rank-target GP, log-EI). Promoted.
   - G3: input geometry (empirical-CDF warp). Promoted.
   - G4: hyperparameter inference (Laplace-integrated EI).
   Name the component your revision changes. Change a different one, or show evidence that the same one is still the bottleneck. Do not resubmit an idea with new constants. Not yet addressed: structure of categorical or conditional columns, non-myopic acquisition, picks when only 5 points are known.

5. Safety and budget.
   - Wrap the main path in a fallback to a simpler valid rule. An exception ends the episode.
   - Scale any repeated per-candidate work (samples, restarts) by m*k, so the largest pending set stays well under the CPU limit.
   - Count optimizer iterations and posterior passes.
   - Stay deterministic given the seed. Break ties with seeded jitter.
   - Without tools you cannot run code. Re-read by hand:
     - shapes;
     - gradient and Hessian signs;
     - triangular-solve directions;
     - edge cases.

6. Make a checkable prediction.
