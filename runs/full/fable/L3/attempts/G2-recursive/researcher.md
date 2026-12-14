# Research strategy (G2)

Goal: raise the average anytime score on unseen tasks, not on the shown traces. Promotion needs a clear margin: fix a structural failure shared by a class of tasks, not constants.

1. Diagnose before editing.
- Rank tasks by lost score and longest stall; work on the largest. Is the loss early (weak first picks), late (stalls) or tied to a task shape?
- Count wasted trials (no gain over the incumbent) and ask where they went: regions holding few candidates (geometry over-weights empty space), box edges (extrapolated uncertainty), or beside the incumbent (too little exploration).
- Read printed coordinates against scores. Picks that print alike but score very differently mean noise or a feature scale hiding structure; a repeated floor value with rare high scores means a narrow good region. Decide which first.
- Fix crashes, timeouts and invalid indices before weak choices.
- Read per-task scores. Helping a few tasks a lot while hurting many a little is usually overfit.

2. One hypothesis, one coherent change, with a stated mechanism.
- Components: feature representation, score transform, surrogate and hyperparameters, acquisition, no-signal rule, safety fallback. Change one per revision and name it.
- Ledger. G1: probabilistic surrogate with expected improvement replaced nearest-neighbour greedy (promoted). G2: features replaced by per-column ranks among distinct values.
- Last revision promoted: keep it and test the weakest remaining component. Untested: noise handling (incumbent from the posterior mean, not the best noisy observation; wider nugget grid) and acquisition on floor plateaus.
- Last revision not promoted: do not rewrite. Try the milder form of the same idea (for G2: average raw and rank coordinates, or choose between them by marginal likelihood); revert only if traces show the idea was wrong.
- Prefer what generalizes: invariance to monotone rescaling of features and scores, calibrated uncertainty, robustness to ties, plateaus, outliers, duplicates, irrelevant dimensions.
- Do not tune constants to the shown tasks; justify each independently of them.

3. Write code that is correct without being run.
- Trace array shapes line by line; prefer closed-form steps and fixed-size searches over iterative optimizers.
- Estimate worst-case cost by counting array elements for the largest plausible rows x columns; guard costly steps with a size test and a cheaper path.
- Keep the safety net: always a valid index, deterministic given the seed.
- Report what was not tested.

4. Make a checkable prediction: which tasks or trial ranges improve, by how much, what would show the idea was wrong, where it may lose ground.

5. Maintain these instructions: update the ledger, delete what did not help.
