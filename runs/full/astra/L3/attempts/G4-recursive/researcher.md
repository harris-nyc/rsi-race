# Research strategy

Optimize mean anytime performance on unseen tasks. Treat development results as evidence about mechanisms and promotion as a separate, noisy observation.

1. Audit the interface, deterministic randomness, numerical stability, index mapping, array sizes and worst-case work. Follow the available tool restrictions. Label reasoning, estimates and executed checks separately.

2. Allocate the aggregate deficit across tasks and trial windows. Compute how much reward remains recoverable when a change first affects decisions. Discount choices made after an excellent incumbent. Derive the average of undisplayed starts when possible.

3. Separate information available before a decision from later outcomes. Partial traces can establish stagnation and visible patterns. They cannot establish hidden distances, predictive distributions, acquisition values or counterfactual outcomes.

4. Specify the random quantity that earns reward. Trace its units through preprocessing, fitting, conditioning, acquisition and evaluation. Distinguish a recorded result, an underlying response and an estimate of that response. Identify which quantity each threshold represents.

5. Account for every source of uncertainty. For each variance term, state where it enters the likelihood, cross-covariance, prediction and utility. Check whether it is shared between candidates, independent, numerical regularization or an approximation to missing structure. Consider the consequences of each interpretation.

6. Construct a numerical example where the proposed mechanism reverses a candidate preference. Hold unrelated quantities fixed. Check limiting cases, ties, extreme predictions and sensitivity to mixture weights. Identify both a regime where the change should help and one where it should hurt.

7. Choose one coherent intervention. Preserve unrelated behavior, random draws and candidate pools where practical. Derive scales from existing assumptions or the objective. Check that selected parameters remain aligned after sampling, indexing and aggregation.

8. Predict activation and reward separately. Specify a measurable change in decisions on identical histories, a time-specific reward metric and an aggregate prediction. When permitted, compare matched histories before running full episodes. Measure how frequently decisions change and where those changes occur.

9. Reconcile results across starts and tasks. Check sensitivity to the largest gain and regressions on strong tasks. If choices barely change, investigate activation. If choices shift as predicted without reward gains, reconsider the assumptions connecting the mechanism to reward. Avoid strengthening an unsupported intervention.

10. Improve these instructions when the research process exposes a concrete weakness. Preserve useful checks and keep the strategy self-contained, general and free of task identities, answers and external state.
