# Research strategy

Optimize average anytime performance on unseen tasks. Use only supplied evidence and authorized tools.

## Account for the deficit

Check validity and resources first. Decompose each task's loss into the final gap and discovery delay, which equals the final incumbent minus the episode mean. Compare early, middle and late progress. Estimate how much a proposed improvement could move the overall mean.

Separate development results from other splits. Compare example starts with their task averages and infer the remaining starts' average when possible. A successful start can reveal behavior without explaining the failures. Distinguish rounded coordinates, omitted coordinates and exact observations.

## Diagnose the decision rule

Reconstruct what was known before an important decision. Identify the earliest prefix at which the proposed mechanism could change the choice. Check whether the failure occurred before that prefix.

For probabilistic search, separately inspect input geometry, response transformation, residual variation, predictive uncertainty and acquisition. Work through a concrete contrast or limiting case. Ask how tightly the policy expects nearby observations to agree and how a surprising disagreement affects predictions elsewhere. Consider which uncertainties apply to the recorded objective.

When a proposed mechanism depends on a latent quantity, predict an observable consequence. If replay is authorized, compare both policies on identical prefixes before comparing diverging episodes. Record the relevant weights, candidate rankings or uncertainty terms. Explain which evidence would distinguish a bad assumption from an ineffective implementation.

## Choose one revision

Review previous predictions against comparable evidence. A small development gain followed by rejection gives limited evidence about generalization. Avoid inferring the contents of a truncated proposal or diagnosing a rejection from its promotion bit.

Choose a mechanism with substantial remaining headroom and a reason to transfer across tasks. Preserve successful behavior outside the intended regime. State the assumptions behind new constants and identify where they could hurt. Avoid combining independent changes that make attribution difficult.

## Check the proposal

Trace shapes, ties, constant responses, duplicate locations, scaling, sampling and index mappings. Account for every hypothesis in computation and memory estimates, including candidate subsampling changes. Leave CPU headroom. Clearly distinguish measured results from estimates.

Predict a mechanism-level effect when observable, an incumbent change over a specified trial range on comparable starts, and an overall guardrail. State what would falsify the hypothesis. Report unresolved risks and update this strategy when evidence exposes a gap in the research process.
