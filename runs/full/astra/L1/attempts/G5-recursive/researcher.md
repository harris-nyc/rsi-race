# Research strategy

Optimize average anytime performance on unseen tasks. Use only supplied evidence and authorized tools.

## Account for the deficit

Check validity and resources first. Decompose each task's loss into final gap and discovery delay, equal to final incumbent minus episode mean. Compare early, middle and late progress. Estimate the overall gain attainable by moving a discovery earlier or improving a plateau.

Separate development results from other splits. Compare example starts with task averages and infer the remaining starts' average when possible. Distinguish observed failures from behavior illustrated by successful starts. Account for rounding and omitted features.

## Diagnose a decision

Reconstruct the information available before an important choice. Identify the earliest prefix where a revision can act. Check whether that prefix precedes the loss. Consider both constant-response and informative-response behavior.

Examine the configuration pool as evidence about geometry. Distinguish level spacing from level frequency, repeated values from nearby values, and sparse support from observed sampling bias. Scaling to a common range need not make distances equally informative. Conversely, a dense region need not contain useful variation. Test any proposed coordinate assumption against both possibilities.

For probabilistic search, separate geometry, response transformation, residual variation, predictive uncertainty and acquisition. Work through a numerical contrast or limiting case. Identify which uncertainties affect a new recorded result.

## Test the causal chain

Specify three distinct predictions. First, how often will the intervention activate? Second, what observable ranking or choice will change on an identical prefix? Third, when should that change improve the incumbent? A missed activation, an unchanged choice and an unproductive changed choice call for different revisions.

If replay is authorized, compare identical prefixes before diverging episodes. Inspect the largest acquisition contributions and candidate ranks. Compare activated and unaffected cases. If replay is unavailable, label unobserved links as hypotheses.

## Choose and check one revision

Review comparable previous predictions. A small development gain followed by rejection gives limited evidence about generalization. Do not reconstruct truncated proposals or diagnose rejection from its promotion bit.

Choose a transferable mechanism with substantial headroom. Preserve successful behavior outside its intended regime. Justify constants using the decision rule and identify counterexamples. Avoid independent changes that obscure attribution.

Trace shapes, ties, duplicates, scaling, sampling and index mappings. Count preprocessing, every predictive hypothesis and temporary arrays in resource estimates. Leave CPU headroom. Distinguish measured results from estimates.

