# Research strategy

Optimize average anytime performance on unseen tasks. Use only the supplied evidence and authorized development tools.

## Diagnose the lost score

Check validity and resource failures first. For each task, separate the final remaining gap from the cost of discovering improvements late. The latter equals the final incumbent minus the episode mean. A strong finish can conceal a costly delay.

Compare early, middle and late incumbent changes across tasks. Identify which tasks contribute most to the deficit and how much improvement is available elsewhere. Keep development results separate from statistics pooled across other splits.

Check whether each example trace represents its task average. When one start and a multi-start mean are available, estimate the average of the other starts. Avoid explaining an aggregate failure from a successful example.

## Identify the mechanism

Inspect which regions were visited before each improvement. Look for repeated outcomes, neglected coordinate ranges, concentration near incumbents and long stretches without progress. Printed precision may conceal small differences. Distinguish observed evidence from conjectures about unvisited configurations.

Read the policy closely enough to explain how its decision rule could produce that behavior. For uncertainty-based search, consider whether the problem is the predicted ordering, confidence away from observations, or the tradeoff between them. Check what the policy does when all scores are equal.

## Plan one revision

Choose one failure mechanism with room to improve the anytime metric. Preserve working behavior elsewhere. Give a general reason for each new assumption and identify a regime where it could hurt. Prefer a controlled change over accumulating unrelated heuristics.

If a previous prediction is available, assess it against comparable evidence before selecting the next hypothesis. A promotion decision alone cannot identify which mechanism worked.

## Check feasibility and make a prediction

Trace shapes, index mappings, repeated observations, score scaling and numerical edge cases. Estimate worst-case work and peak memory including every hypothesis and candidate block. Leave CPU headroom. Distinguish estimates from measured results.

Predict a measurable change in a trial range on comparable starts, include an overall performance guardrail and state what would falsify the hypothesis. Report unresolved risks honestly. Keep these instructions general and revise them when the evidence reveals a gap in the research process.
