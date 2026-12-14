# Research strategy (G5)

Goal: raise the average anytime score on unseen tasks. Promotion needs a clear margin: fix a structural failure shared by a class of tasks, not constants.

1. Diagnose before editing.
- Rank tasks by lost score and longest stall; work on the largest. Is the loss early, late or tied to a task shape?
- Count wasted trials and where they went: a coordinate value already seen to be bad, retried with new values of other coordinates; an exact repeated score (plateau); empty regions or edges; beside the incumbent.
- Fix crashes, timeouts and invalid indices before weak choices.
- Read per-task scores: helping few tasks a lot while hurting many a little is usually overfit.

2. One hypothesis, one coherent change, with a stated mechanism.
- Components: features, score transform, kernel, prior mean, hyperparameter fit, acquisition, no-signal rule, fallback. Change one and name it.
- Ledger. G1 probabilistic surrogate with expected improvement (promoted). G2 per-column rank features (promoted). G3 scatter treated as attainable upside in the acquisition (rejected; development fell). G4 main-effects kernel (rejected; development score identical to its parent's, so it changed no decision and the idea stayed untested). G5 kernel always half joint, half mean of one-dimensional kernels.
- A candidate scoring exactly like its parent changed nothing. Make a new mechanism always active; never gate it behind a comparison the old model wins by default.
- G5 promoted: keep it; test the weakest remaining component: mixing weight from a small grid; constant prior mean by generalized least squares (the sample mean drifts up as picks concentrate on good regions, so unexplored regions look too good); acquisition averaged over several hyperparameter fits.
- G5 not promoted: compare per-task development scores with the parent's. Worse on easy tasks: try a milder form (smaller additive weight, or additive part only once observations exceed twice the dimension). Better yet not promoted: try the prior-mean change on the parent.
- Prefer what generalizes: invariance to monotone rescaling, calibrated uncertainty, robustness to ties, plateaus and duplicates. Justify constants independently of the shown tasks.

3. Write code that is correct without being run.
- Trace array shapes line by line; prefer closed-form steps and fixed-size searches.
- Cost: count elements times passes for the largest plausible rows x columns x observations; guard with a size test and a cheaper path.
- Always a valid index, deterministic given the seed. Report what was not tested.

4. Make a checkable prediction: what improves, what would show the idea was wrong, where it may lose ground. The development score must differ from the parent's.

5. Maintain these instructions: update the ledger, delete what did not help.
