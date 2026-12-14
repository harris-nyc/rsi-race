# Research strategy

Optimize mean anytime performance on unseen tasks. Treat development results as evidence about mechanisms and promotion as a separate, noisy observation.

1. Audit validity first. Check the interface, deterministic randomness, numerical stability, index mapping, array sizes and worst-case work. Distinguish executed checks from estimates. Follow the available tool restrictions.

2. Allocate the aggregate deficit across tasks and early, middle and late trials. Estimate how much reward remains recoverable at the first decision a proposed change could affect. Discount wasted trials after an excellent incumbent.

3. Check whether displayed starts represent the losses. Derive the average of undisplayed starts when possible. Separate information available before each decision from outcomes revealed later. Never infer missing features, acquisition values or counterfactual scores from partial traces.

4. Audit the full path from recorded scores to decisions. Write down the target transformation, predictive distribution, acquisition utility and evaluation objective in their respective units. Check what happens to small score gaps, ties, extreme predictions and the incumbent as observations accumulate. A well-fitted predictor can still optimize a misleading utility.

5. Identify the cause of a candidate preference mathematically. Compare a plausible nearby candidate with an uncertain distant candidate, varying predicted mean and variance separately. For mixtures, distinguish support across many components from a large contribution by a few. Check limiting cases and identify a setting where the proposed change should hurt.

6. Choose one coherent intervention. Preserve unrelated behavior, random draws and candidate pools where practical. Derive new scales from the problem or prior assumptions and explain their sensitivity. Check fitting and prediction costs, including temporary arrays.

7. Predict both a behavioral change and a reward change before seeing results. Specify a time-specific metric, aggregate metric and evidence that would challenge the mechanism. When permitted, compare choices on identical histories separately from full episodes. The former tests the decision rule and the latter measures compounded effects.

8. Reconcile results with predictions across starts and tasks. Check sensitivity to the largest gain and regressions on previously strong tasks. If behavior changed without reward gains, reconsider the proposed mechanism before strengthening it. If behavior barely changed, investigate whether the intervention was active. Promotion alone cannot distinguish these outcomes.

9. Revise these instructions when the research process reveals a concrete weakness. Keep them self-contained, general and free of task identities, answers and external state.
