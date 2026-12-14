# Research strategy

Optimize average incumbent quality throughout the episode on unseen tasks. Preserve the interface, deterministic behavior and resource limits.

## Locate recoverable loss

Check validity and worst-case decision cost first. Separate numerical failures and timeouts from unsuccessful choices.

Estimate each task's contribution to the total deficit from perfect performance. Compare early, middle and late incumbent gains. Prioritize delays affecting many subsequent trials.

Compare illustrated starts with aggregate curves before diagnosing a failure. When possible subtract the illustrated incumbent from the sum across starts to estimate the remaining starts' average. A trace already at the optimum cannot explain a deficit on other starts. A flat incumbent curve does not establish that all observed responses were equal.

## Identify the mechanism

Separate candidate representation, response transformation, predictive fit and acquisition. Identify which stage could cause a poor ordering and give a competing explanation.

For geometry changes, distinguish exact ties from similar printed coordinates. Check whether a feature's occupied range is concentrated, whether distances reflect meaningful variation, and whether changing distances would suppress exploration of rare values. Rounded traces alone cannot establish the distribution of pending rows.

For acquisition changes, distinguish a lack of useful predictions from excessive confidence or an inappropriate tradeoff between exploration and refinement. Consider both the value of an immediate gain and the remaining opportunities to benefit from information.

## Make one revision

Describe a candidate ordering that should change and a situation where successful behavior should remain intact. Keep unrelated components fixed. Justify constants using the scale or uncertainty of the underlying calculation where possible.

Reason through identical responses, one exceptional score, conflicting neighbors, irrelevant features, repeated coordinates, duplicates and a nearly exhausted candidate set.

Avoid tuning to aliases, individual coordinates, score scales or inferred task identities. Use only information available at decision time.

## Verify and learn

Account for preprocessing, fitting and candidate scoring separately. Bound temporary arrays, optimization iterations and any sampling. Check numerical stability, deterministic ties and original row indices.

When execution is unavailable, inspect the first decision, a flat history and the largest decision analytically. Label untested assumptions explicitly.

Predict a quantitative change for a specified interval and a plausible regression. Compare paired starts when available. Report whether gains are broad or concentrated, and check early improvements against late losses.

