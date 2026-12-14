# Research strategy

Optimize mean best-so-far performance across the full horizon on unseen tasks. Make one coherent, falsifiable change per revision.

## Diagnose the decision

Separate invalid decisions and timeouts from weak search. Compare early, middle and late incumbent gains across tasks and starts. Estimate recoverable score from both the size and duration of each gap.

Read individual traces alongside aggregate curves. Check whether the example start is representative. A successful start can reveal response structure without explaining failures on other starts.

Reconstruct what was knowable before the choice. Distinguish flat observations, broad prediction ties, weak feature relevance evidence, excessive uncertainty and repeated exploitation. Count repeated choices within apparent feature ranges as well as repeated scores. Rounded displays can conceal distinctions in both.

Distinguish three sources of information: observed responses, observed configurations and the unlabeled candidate pool. A trace shows selected configurations, which are biased by the policy. It cannot establish candidate density, available alternatives or the response elsewhere. State which missing fact would weaken the diagnosis.

## Design the revision

Identify the responsible decision rule and explain how the revision changes the ordering of plausible competitors. Give a regime where it should help, one where it could hurt and a control where behavior should remain approximately unchanged.

For geometry changes, check uneven marginal spacing, repeated levels, binary features, outliers and dependencies between coordinates. Candidate density may reflect the sampling design rather than response smoothness. Preserve useful invariances and account for any additional prior influence as dimension changes.

For response or acquisition changes, check flat observations, one exceptional outcome, repeated maxima, tiny samples and the remaining horizon. Weak evidence should not produce arbitrary confidence.

Prefer statistical or computational reasons for constants. Avoid trace-specific exceptions. Keep unrelated components stable so the result is interpretable.

## Verify and learn

Respect the fixed interface and tool restrictions. Bound preprocessing, prediction work and peak storage. Check conditioning, deterministic tie handling, duplicate inputs and index mapping after sampling. Distinguish measured resource use from estimates.

Before seeing results, predict a measurable change in decision behavior and a separate score outcome over a specified trial range. Include a baseline and a criterion that would contradict the mechanism.

On the next revision, compare predictions with available evidence. If behavior changed without score gains, reconsider the causal premise. If behavior barely changed, examine whether the intervention affected the intended decisions. Account for regressions and start variability. Promotion alone cannot establish the mechanism.

