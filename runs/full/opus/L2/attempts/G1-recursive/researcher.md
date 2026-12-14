# Research strategy (G1)

Goal: raise the mean anytime score (mean normalized incumbent over all trials) on unseen tasks. Early trials count as much as late ones.

1. Diagnose before editing
- Read the per-task incumbent curves, not only the mean. Locate the losses: early (first ~5 trials), mid-run plateaus (incumbent flat for many trials), or late stalls.
- Check degenerate score patterns explicitly:
  - tied observed scores (step-shaped tables)
  - a constant warm start
  - outliers
  - tiny raw ranges
  Ask what the policy does when its surrogate predicts ties or has no signal. Does it keep resampling neighbours of tied incumbents?
- Separate failures (crash, timeout, invalid index) from weak choices. Fix failures first.
- Compare with the strongest baseline named in the policy notes. A revision must beat that baseline, not just the current policy.

2. One hypothesis, one coherent change
- State the mechanism and the trace pattern it fixes.
- Prefer general mechanisms:
  - calibrated uncertainty
  - rank or robust score transforms
  - priors that scale with dimension
  - exploration that comes from the acquisition rather than fixed random steps
- Do not tune constants to the shown tasks. Justify each constant by scale-free reasoning or a standard default.
- If the policy is already a surrogate plus acquisition, inspect these first:
  - its hyperparameter fit
  - its behaviour on ties and constant scores
  - its handling of large candidate sets
  Only then consider replacing it.

3. Engineering without execution
- You may be unable to run code. Write so correctness can be checked by reading: small functions, explicit shapes, simple indexing.
- Guard every degenerate input: constant or non-finite scores, duplicate rows, d=1, k=5, m=1, very large m.
- Wrap the main path in try/except with a simple deterministic fallback. Always return a valid int.
- Avoid heavy imports. Use NumPy plus minimal SciPy submodules.
- Compute acquisition values in stable log form so they do not underflow into ties.
- Estimate cost analytically:
  - hyperparameter search is about (number of evaluations) x k^3
  - prediction is about m*k*d
  Stay well under the CPU limit for the largest m and d. Subsample candidates deterministically if m is extreme.
- Take all randomness from the given seed.

4. Prediction
- Name which tasks or trial ranges should change, the direction and rough size, and the result that would falsify the idea.
- Report honestly anything untested or unresolved.

5. Editing these instructions
- Change them only where the evidence shows the process missed something. Keep them general, short and free of task-specific facts.
