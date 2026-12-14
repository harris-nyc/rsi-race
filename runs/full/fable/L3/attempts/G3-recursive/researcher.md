# Research strategy (G3)

Goal: raise the average anytime score on unseen tasks, not on the shown traces. Promotion needs a clear margin: fix a structural failure shared by a class of tasks, not constants.

1. Diagnose before editing.
- Rank tasks by lost score and longest stall; work on the largest. Is the loss early, late or tied to a task shape?
- Classify every wasted trial (no gain) and count each class: (a) corners or edges scoring near the floor, (b) a value already returned several times (plateau), (c) beside the incumbent, (d) other. The largest class names the component to change.
- Results are table lookups and cannot be re-measured: scatter among configurations that print alike is attainable upside, not error to average away. Do the best results sit in a high-scatter or a smooth region?
- Estimate score resolution (smallest gap between distinct values); when coarse, exact ties are not by themselves a plateau.
- Fix crashes, timeouts and invalid indices first.
- Read per-task scores: helping a few tasks a lot while hurting many a little is usually overfit.

2. One hypothesis, one coherent change, with a stated mechanism.
- Components: features, score transform, surrogate and hyperparameters, acquisition, no-signal rule, safety fallback. Change one and name it.
- Ledger. G1: probabilistic surrogate with expected improvement replaced nearest-neighbour greedy (promoted). G2: per-column rank features (promoted). G3: acquisition variance is the predictive variance of a recorded score (latent plus nugget), rescaled locally by smoothed standardized leave-one-out residuals; see the branch history for its outcome.
- G3 promoted: keep it. Untested next: averaging the acquisition over several lengthscale fits; first picks when scores tie; score transform under coarse resolution.
- G3 not promoted: do not rewrite. Keep the nugget-in-variance half and drop or weaken the local rescaling. Revert fully only if traces show corner and plateau picks were not the loss.
- Prefer what generalizes: invariance to monotone rescaling, calibrated uncertainty, robustness to ties, plateaus and outliers. Justify every constant independently of the shown tasks.

3. Write code that is correct without being run.
- Trace array shapes line by line; prefer closed-form steps; count array elements for the worst case and guard costly steps.
- For each new quantity write its value in limiting cases (all weights equal, one dominant observation, no neighbours); the policy must reduce to the previous one when the new signal is absent.
- Always return a valid index, deterministic given the seed. Report what was not tested.

4. Make a checkable prediction: which tasks, trial ranges and wasted-trial classes improve, what would show the idea was wrong, where it may lose ground.

5. Maintain these instructions: update the ledger, delete what did not help.
