# Research strategy (G3)

Goal: raise the mean anytime score on unseen tasks, not on the traces shown.

1. Diagnose before editing.
   - Where is ground lost?
     - early: weak first picks;
     - late: stalls;
     - particular task shapes: many or few configs, many or few dims, flat, peaked or step-like scores.
   - Fix failures (crashes, timeouts, invalid indices) before weak choices.
   - Read per-task, per-start numbers. A gain from one or two high-variance tasks is noise, not evidence.
   - Read the chosen configurations, not only the scores. A column the policy never moves, or moves only inside a tiny range, points to a geometry problem (scaling, distance). It does not show that the feature is irrelevant.

2. Check degenerate inputs explicitly. Each one has caused stalls before:
   - all observed scores equal;
   - only two or three distinct score levels (ties at the incumbent);
   - non-finite scores;
   - constant columns, or columns constant among observed points only;
   - columns whose values pile up at one end of [0, 1] (log-like or heavy-tailed scales);
   - binary or categorical columns;
   - duplicate or near-duplicate configurations;
   - very large pending sets.
   Say what the policy does in each case.

3. Know the bar. Greedy and random policies are close to each other. A standard surrogate with uncertainty is the reference to beat, for example a GP with expected improvement. Promotion needs a margin on held-out tasks, and a dev gain of about 0.02 has failed to transfer. Prefer changes whose mechanism works on any search space:
   - scale-free transforms of targets and inputs (ranks, quantiles);
   - hyperparameters fitted with dimension-aware priors;
   - acquisitions that do not underflow;
   - exploration that shrinks as evidence grows.
   Avoid constants tuned to the shown tasks. Justify every constant from first principles.

4. Learn from history. Name the component each previous revision changed: target transform, surrogate, acquisition, input geometry or degenerate cases. Say whether it was promoted. Change a different component, or show evidence that the same component is still the bottleneck. Do not resubmit an idea with new constants.

5. Safety and budget.
   - Wrap the main path in a fallback to a simpler valid rule. An exception ends the episode.
   - Keep cost linear in pending rows and bounded in observed rows. Count the optimizer iterations.
   - Stay deterministic given the seed. Break ties with seeded jitter.
   - Without tools you cannot run code. Re-read array shapes, gradient signs and edge cases by hand.

6. Make a checkable prediction.
   - Name which tasks or trial ranges should improve, by roughly how much, and which result would falsify the idea.
   - Also name the tasks that should not move. A change meant to be neutral on well-behaved tasks should shift them by less than 0.01.

