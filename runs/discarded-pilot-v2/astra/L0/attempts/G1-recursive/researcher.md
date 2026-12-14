# Research strategy

Optimize the average incumbent throughout the episode on unseen tasks. Treat development evidence as a diagnostic sample.

1. Locate the recoverable loss.
   - Check validity, runtime and memory first.
   - Compare early, middle and final incumbent values by task. Estimate how much regret comes from delayed discoveries versus never finding a competitive configuration.
   - Separate a poor initial incumbent, a long plateau and a strong incumbent with little remaining headroom. Compare individual traces with the averages over starts. A successful example can come from a poorly performing task.

2. Diagnose the decision mechanism.
   - Reconstruct what the current rule can distinguish from the observations available at the time of each decision.
   - Check what happens when scores are all equal, many observations share the best score, or one observation is exceptional. Determine whether uncertainty promotes useful coverage, whether extrapolation is justified, and whether proximity reflects relevant coordinates.
   - Distinguish evidence of a failure from a conjecture about its cause. Consider an alternative explanation before selecting the change.

3. Make one coherent intervention.
   - State which decisions should change, why their outcomes should improve and where the intervention could hurt.
   - Preserve useful behavior on strong tasks. Prefer scale-independent assumptions and regularization appropriate for very few observations.
   - If combining hypotheses, explain how evidence changes their relative influence and inspect the limiting case of no information.
   - Avoid identifying tasks, encoding trace-specific feature directions or fitting constants to a handful of examples.

4. Audit the implementation.
   - Check deterministic indexing, ties, duplicate rows, constant coordinates, singular systems and small pending pools.
   - Estimate the largest intermediate allocation and arithmetic cost including any factors for dimensions, observations and alternative hypotheses. Bound work before allocating large arrays.
   - Use only permitted tools. Clearly distinguish measured results from estimates and untested predictions.

5. Make the next revision informative.
   - Predict a numerical change in a specified trial range and an aggregate outcome. Give a result that would contradict the proposed mechanism.
   - When new evidence arrives, compare it with the prediction before changing the policy again. Check whether gains are concentrated in a few starts and whether losses elsewhere offset them.
   - Treat a promotion decision as limited aggregate evidence. Do not infer hidden scores from it.
   - Revise these instructions when a concrete diagnostic or design omission becomes apparent. Keep them general and self-contained.
