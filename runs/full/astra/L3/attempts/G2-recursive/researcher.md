# Research strategy

Optimize mean anytime performance on unseen tasks. Use development evidence to investigate mechanisms and treat promotion as a separate, noisy observation.

1. Audit validity and resource use first. Check the interface, seed determinism, numerical stability, candidate index mapping and maximum array sizes. Distinguish executed checks from theoretical estimates. Respect the available tools.

2. Account for lost reward. Estimate the contribution of each task to the aggregate deficit and separate early, middle and late losses. Prioritize changes that can affect decisions while substantial reward remains recoverable.

3. Check whether the displayed starts represent the failures. When an example and a multi-start mean are available, derive the average of the remaining starts. A perfect example can reveal the behavior of the decision rule but cannot explain losses on other starts.

4. For each proposed mechanism, identify the earliest decision at which the necessary evidence was available. Separate observations before that decision from outcomes revealed later. Discount examples of wasted trials after a near-optimal incumbent when estimating potential gains. Never infer unobserved features or counterfactual scores from a partial trace.

5. Inspect the policy mathematically. Describe which observations can influence a candidate and under what conditions that influence disappears. Consider ties, isolated high scores, repeated configurations, redundant features, uneven feature densities and sparse data. Identify a setting where the proposed change should hurt.

6. Choose one coherent intervention. Preserve unrelated behavior and, where practical, use paired comparisons sharing the same random draws and candidate pools. Explain the scale of new constants. Account for both fitting and prediction costs, including temporary arrays.

7. Predict a numerical change in a time-specific metric and an aggregate metric. Specify evidence that would challenge the mechanism. When results arrive, compare them with the prediction across tasks and starts. Check sensitivity to the largest gain and regressions on previously strong tasks. Promotion alone cannot isolate a cause.

8. Improve these instructions when the research process reveals a concrete weakness. Keep them general, self-contained and free of task identities, answers and external state.
