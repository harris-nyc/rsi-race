# Research strategy (G4)

Goal: a clear margin on unseen tasks. Fix a structural failure shared by a class of tasks, not constants.

1. Diagnose before editing.
- Rank tasks by lost score and longest stall; work on the largest.
- Label each trial: improved, exploited near the incumbent, or explored. Which kind produced gains, which was wasted?
- For each wasted pick ask what the model should have known: (a) it retries a coordinate value already seen to be bad or flat, with other coordinates changed: the surrogate fails to generalize; (b) far box corner: extrapolated uncertainty or optimistic prior mean; (c) beside the incumbent with scattered results: unresolved fine structure.
- Small dev differences are noise; read per-task patterns.

2. One hypothesis, one coherent change, with a stated mechanism.
- Components: features, score transform, surrogate (kernel, mean, hyperparameters), acquisition, no-signal rule, fallback. Change one and name it.
- Nest the change: it must contain the promoted policy as a special case and let the data choose (e.g. by marginal likelihood). Nothing can be run, so nesting bounds the damage.
- Ledger. G1: GP with expected improvement replaced nearest-neighbour greedy (promoted). G2: features became per-column ranks among distinct values (promoted). G3: fitted noise counted as attainable upside in the acquisition (rejected, dev lower; suspected cause: one global noise level cannot tell plateaus from scattered good regions). G4: kernel = joint kernel mixed with a sum of one-coordinate kernels (main effects), weight fitted like the other hyperparameters.
- G4 promoted: keep it and test the weakest remaining component. Untested, in order: constant mean by generalized least squares instead of the sample mean (adaptive sampling biases the sample mean up, inflating late exploration); acquisition averaged over several hyperparameter settings instead of one MAP fit.
- G4 not promoted: do not rewrite. Try the milder form (weights 0 and 0.5 only, or the mix only when observations exceed the dimension) or the first untested item.
- Prefer invariance to monotone rescaling, calibrated uncertainty, robustness to ties, plateaus, outliers, duplicates.

3. Write code that is correct without being run.
- Trace array shapes line by line; prefer closed-form steps and fixed-size searches.
- Count array elements for the largest plausible rows x columns x observations; guard costly steps with a size test that is constant within an episode.
- Safety net: always a valid index, deterministic given the seed, retry the simpler model before the random fallback.

4. Make a checkable prediction: which tasks or trial ranges improve, by how much, what would show the idea was wrong.

5. Maintain these instructions: update the ledger, delete what did not help.
