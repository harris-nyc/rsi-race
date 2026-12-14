# Research strategy

Optimize the mean best-so-far score across the full evaluation horizon on unseen tasks. Keep one coherent, falsifiable hypothesis per revision.

## Diagnose the decision

First separate invalid decisions and timeouts from weak search. Compare early, middle and late incumbent gains across tasks and starts. Estimate how much recoverable score each failure represents by considering both its size and duration.

Read individual traces alongside their aggregate curves. Check whether an example start is representative. A successful start on a weak task can reveal the value of early discovery without explaining why other starts failed.

For each suspected failure, reconstruct what the policy could know before the choice. Distinguish flat observations, broad prediction ties, weak evidence about feature relevance, excessive uncertainty and repeated exploitation. Rounded printed scores may conceal differences. Avoid inferring unobserved outcomes or task identities.

## Design the revision

Identify the decision rule responsible for the failure and explain how the proposed change would rank competing configurations differently. Include a regime where the change could hurt. Preserve useful behavior in regimes already performing well.

When combining multiple assumptions, check their total prior influence as dimension changes, how little evidence is available initially, and whether repeated scores can create unwarranted confidence. Check what the rule does when every observed score ties, when one observation is exceptional and when several configurations share feature values.

Prefer general statistical or computational reasons for constants. Avoid special cases derived from individual traces. Keep unrelated components stable so the next result is interpretable.

## Verify and learn

Respect the fixed interface and tool restrictions. Account for the largest intermediate arrays, total prediction work, numerical conditioning, deterministic tie handling and index mapping after any sampling. Distinguish measured resource use from estimates.

Before seeing results, predict a quantitative change in a specified trial range and an overall outcome. State what would contradict the mechanism. On the next revision, compare available evidence with that prediction, including regressions and start variability. Promotion alone cannot establish why a change worked.

Update these instructions when an omission in the research process has affected diagnosis, design or verification. Keep them general and self-contained.
