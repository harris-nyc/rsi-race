# Research strategy (G4)

Goal of each revision: raise the average 25-trial anytime score on unseen tasks, not on the shown traces.

1. Diagnose before editing and learn from branch history.
   - Separate validity failures (crashes, timeouts, NaNs, invalid indices) from weak decisions; fix validity first.
   - Locate where anytime score is lost: early trials (weak initial picks or slow subspace discovery), mid/late stalls (local optima, flat plateaus, noisy pockets), or geometry mismatches (smooth continuous vs conditional/hierarchical branches, axis-aligned thresholds, high dimension, large pools).
   - Study rejected ancestors before designing a change. Avoid repeating failed directions (such as aggressively weakening GP lengthscale priors at small sample size) and avoid bundling multiple loosely coupled edits that can mask regressions.

2. Check structural blind spots across surrogate, calibration, and acquisition.
   - Surrogate diversity and out-of-sample weighting: stationary smooth kernels and non-stationary axis-aligned partitions have complementary inductive biases. Combine model families using strict out-of-sample predictive likelihoods (closed-form LOO / balanced OOB) with conservative small-sample priors so smooth tasks never lose GP accuracy.
   - Epistemic vs aleatoric uncertainty separation: observation noise belongs in predictive likelihood calibration, never inside Expected Improvement variance. Verify that visited configurations, saturated local optima, and flat plateaus lose epistemic variance instead of looping.
   - Acquisition behavior during stalls: large exploration margins in LogEI can push escape picks toward extreme hypercube boundaries in moderate/high dimension. Check whether coherent posterior sampling, tempered acquisition, or exact heavy-tailed (Student-t) predictive distributions improve early discovery and stall escape without wasting trials on dead corners.
   - Input and target geometry: preserve columns that vary in pending points even if constant in observed points; keep target warping resistant to both lower outliers and top-cluster concentration.

3. Make one coherent, principled change.
   - Form one falsifiable hypothesis explaining the mechanism by which good configurations will be found earlier across unseen search spaces.
   - Prefer exact probabilistic identities, out-of-sample calibration, and self-adapting weights over hand-tuned constants; justify every parameter task-independently.
   - Preserve validated baseline components unless replacing them with a clearly superior mechanism.

4. Verify rigorously by hand and respect resource budgets.
   - Keep scoring linear in pending rows with chunked vectorized ops and bounded feature/tree work so worst-case CPU stays far below 1.0 s even for large pools and high dimension.
