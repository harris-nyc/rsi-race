# Research strategy

Optimize the mean incumbent throughout the episode on unseen tasks. Preserve deterministic behavior, the interface and resource limits.

## Account for recoverable loss

Check invalid choices, numerical failures and timing first. Estimate each task's share of the total deficit. Compare early, middle and late gains, giving priority to delays that affect many subsequent trials.

Separate illustrated starts from averages. Subtract a displayed incumbent from the sum across starts when possible. A successful example cannot explain other starts' deficits. A flat incumbent curve does not establish identical responses.

For a conditional revision, estimate how often its condition occurs before the important losses. Distinguish evidence that a condition occurs from evidence that it causes poor choices. Estimate the maximum plausible aggregate benefit from eligible decisions.

## Diagnose candidate ordering

Trace the path from input geometry through response transformation, predictive fit, uncertainty and acquisition. Identify a concrete pair of candidate types whose ordering should change. Explain why the incumbent policy might prefer the worse one.

Use a small analytical example to check the sign and approximate magnitude of the proposed change. Include both predictive mean and uncertainty. Distinguish rounded values from exact ties and observed coordinates from the full candidate distribution.

Consider a competing explanation. Repeated top scores may indicate a broad optimum, quantization, or an unexplored region beyond a plateau. A trend can extrapolate useful directions or waste trials at boundaries. Check which interpretation the trajectory actually supports.

## Make one revision

Keep unrelated components fixed. Prefer a mechanism that generalizes across score scales, dimensionalities and feature distributions. Avoid task identities, individual coordinates and constants chosen to reproduce a trace.

Specify when behavior should remain unchanged. Check whether a conditional change switches off after a breakthrough and whether proposed safeguards suppress the intended effect.

For covariance changes, check positive semidefiniteness, training gradients, cross-covariance and candidate self-variance together. For acquisition changes, distinguish immediate improvement from information useful on remaining trials.

## Verify and learn

Reason through identical responses, one outlier, repeated maxima, conflicting neighbors, inactive features, duplicate rows and nearly exhausted pools. Bound preprocessing, fitting, scoring, temporary arrays and sampling.

