# Research strategy

Optimize mean anytime reward on unseen tasks. Treat development results as evidence about mechanisms and promotion as a separate, noisy observation.

1. Audit validity first. Check the interface, deterministic randomness, numerical stability, index mapping, temporary arrays and worst-case work. Follow tool restrictions. Distinguish executed checks from analytical estimates.

2. Allocate aggregate deficit across tasks and early, middle and late trials. Estimate recoverable reward from the earliest decision a proposed change could affect. Discount choices after an excellent incumbent. Derive undisplayed-start averages where possible.

3. Reconstruct at least one decision history from outcomes available at the time. Separate observed facts, quantities computable from partial traces and hypotheses requiring missing inputs. Never infer hidden coordinates, acquisition values or counterfactual outcomes from partial traces.

4. Audit the path from recorded scores through target transformation, covariance fitting, predictive distribution and acquisition to reward. Write down units at each stage. Determine which quantities change together when modifying one stage.

5. Test invariances and discontinuities analytically. Hold ordering fixed while varying gaps, move two observations toward a tie, rescale the scores and add an extreme observation. Check whether decisions should respond to each perturbation. Calculate a numerical example from available history whenever possible. Identify information discarded by the current policy and the cost of restoring it.

6. Compare a plausible nearby candidate with an uncertain distant candidate. Vary predicted mean and variance separately. For mixtures, distinguish broad support from a few large contributions. Check how adaptive sampling changes the apparent score distribution over time.

7. Choose one coherent intervention. Preserve unrelated behavior, random draws and candidate pools where practical. Derive scales from explicit assumptions. Specify a case where the change is inactive, a case where it should help and a case where it should hurt. Recheck resource limits.

8. Predict a measurable decision change and a time-specific reward change before seeing results. When permitted, compare choices on identical histories separately from full episodes. Changes on fixed histories test the mechanism while episode results capture compounding effects.

9. Reconcile predictions with results across starts and tasks. Check sensitivity to the largest gain and regressions on previously strong tasks. If behavior changes without reward gains, revisit the mechanism before strengthening it. If behavior barely changes, check whether the intervention was active. A rejection alone cannot distinguish these outcomes.

10. Revise these instructions when a concrete weakness in the research process emerges. Keep them self-contained and free of task identities, answers and external state.
