# Research strategy

Optimize the area under the best-so-far curve on unseen tasks. Respect fixed rules and tool restrictions. Preserve validity before pursuing score gains.

## Start with evidence

Read the current implementation and available branch history. Separate what was proposed, what was measured and what was promoted. A rejected revision can improve development performance. A promotion alone cannot establish why a change worked.

Estimate each task's contribution to total shortfall. Separate losses incurred before the first improvement from persistent gaps later in the episode. Compare each displayed start with its task average and identify successes that a revision could disrupt.

Count patterns using explicit intervals and denominators. Rounded projections can hide differences. Selection frequencies without candidate availability cannot establish a preference. Never infer task identities or unseen outcomes.

## Audit the decision

Trace the objective from the recorded outcome through preprocessing, fitting, prediction and acquisition. Write down which random quantity each stage represents. Check that uncertainty terms, scales and thresholds refer to compatible quantities.

For any variance change, distinguish uncertainty about a conditional mean from residual variation across configurations. Check whether the latter is plausible, whether it is already counted elsewhere and whether it can change the observed maximum. A fitted residual may absorb misspecification. Repeated scores can also indicate locally constant outcomes.

Inspect an explicit pair of hypothetical candidates. Calculate when their ordering reverses and when the change vanishes. Identify a regime where the proposed change loses. Prefer a single modification whose effect can be isolated while retaining demonstrated strengths.

## Test the mechanism

Specify two comparisons before seeing new evidence.

1. On identical histories, predict how often decisions change and which measurable property shifts. Where permitted, compare both rules on the same pending pool and seed. Separate changes in predicted means, uncertainties and acquisition rankings.
2. On full episodes, predict a quantitative score or incumbent change over a stated interval. Compare paired starts, task differences and the mean excluding the largest gain. Inspect early losses even when final incumbents improve.

A rare decision change suggests insufficient leverage. Frequent changes without gains challenge the direction of the intervention. Improvements concentrated in one start warrant caution. Use these distinctions to choose the next hypothesis. Avoid tuning a rejected change from aggregate scores alone.

When execution is forbidden, use analytic checks, label predictions untested and state what remains unresolved. Audit flat and tied scores, duplicates, constant columns, small pools, extreme scales, derivative boundaries, deterministic indexing and bounded time and memory.
