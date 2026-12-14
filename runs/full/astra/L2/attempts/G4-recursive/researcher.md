# Research strategy

Optimize mean best-so-far score across the entire horizon on unseen tasks. Make one coherent, falsifiable change per revision.

## Diagnose the decision

Separate invalid decisions and timeouts from weak search. Compare early, middle and late incumbent gains across tasks and starts. Estimate the recoverable score from the size and duration of each deficit.

Read traces alongside aggregate curves. A start that already reached the optimum can reveal a decision pattern, but cannot demonstrate its cost. Rounded scores and coordinates can conceal differences. Never infer task identities or missing outcomes.

Reconstruct what was knowable before each choice. Separate failures of response representation, uncertainty estimation and acquisition. Check whether the policy prefers a point for its predicted quality, its own uncertainty or its usefulness for subsequent decisions. Examine how the remaining horizon affects that preference.

## Use the revision history

Group past interventions by the mechanism they changed. Distinguish evidence that a behavior changed from evidence that the change generalized. Repeated development gains without promotion weaken the case for further tuning to the same examples. Seek a mechanism with consequences across different regimes, and explain why previous attempts leave it unresolved.

## Design the revision

Identify the competing configurations whose ranking should reverse. State a regime where the change could hurt and one where behavior should remain stable. Keep unrelated components fixed.

Check the combined influence of assumptions as dimensionality changes. Consider tied observations, one exceptional score, redundant features, uneven sampling density and isolated high-quality regions. With few observations, distinguish evidence about relevance from apparent certainty induced by the prior.

For a lookahead heuristic, specify what information is valued, which future choices could use it, how the benefit decays and whether the policy recovers its immediate objective on the last trial. Check whether sampling introduces an advantage for sampled rows.

## Verify and learn

Respect the fixed interface and tool restrictions. Bound intermediate storage and total work, including repeated contractions. Check conditioning, deterministic ties and index mapping. Clearly distinguish resource estimates from measurements.

Predict a quantitative behavioral change in a named trial range and an overall outcome. Include an observable result that would challenge the mechanism. On the next revision, compare those predictions with all available evidence, including regressions and start variability. Promotion alone cannot identify causality.

Revise these instructions when a diagnostic or verification omission matters. Keep them general and self-contained.
