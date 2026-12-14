# Research strategy

Maximize average incumbent quality throughout the episode on unseen tasks. Preserve determinism, interface and resource limits.

## Audit the previous experiment

Read the supplied policy to establish which mechanisms actually survived promotion. Separate validity failures, search quality and runtime. Compare the previous prediction with available outcomes. Identify which claims remain untestable.

Distinguish development gains from promotion evidence. A development improvement followed by rejection warrants checking for concentrated gains and widespread small losses. A promotion establishes an aggregate advantage under the selection rule, without identifying its cause.

## Locate recoverable regret

Estimate each task's contribution to aggregate regret. Separate early delays from persistent deficits using incumbent checkpoints. An improvement obtained one trial earlier contributes its size divided by the episode length.

Compare illustrated starts with aggregate results. Where possible, subtract the illustrated contribution to estimate the other starts' average. Avoid assuming the hardest illustrated trajectory is representative.

## Test a causal account

Identify one observable failure and a competing explanation. Separate input representation, response transformation, predictive fitting and acquisition. Rounded or incomplete coordinates cannot establish exact distances, duplicate rows or candidate density.

For response-related hypotheses, reconstruct the transformation at the initial observations and at a later plateau. Measure how much influence the best, a typical observation and an extreme poor observation receive. Check how adaptive sampling changes those quantities even when the incumbent stays fixed.

For prediction-related hypotheses, distinguish component quality from the rule assigning influence. Check whether evidence used for fitting or weighting rewards distinctions relevant to improvement.

Construct a plausible pair of candidates whose ordering changes under the proposal. State what is held fixed in this calculation and what could reverse the effect after refitting. Find a successful search regime where the same change could hurt.

## Make one revision

Choose one mechanism with a transferable rationale. Keep unrelated components fixed. Derive constants from existing scales or uncertainty. Identify histories where decisions are preserved and histories where the first divergence is expected.

Check flat and binary responses, repeated maxima, exceptional observations, contradictory neighbors, redundant dimensions, sparse candidates and nearly exhausted tables. Examine discontinuities when a single new observation changes a threshold.

Avoid tuning to aliases, coordinates, identities or score units.

## Verify and learn

Bound preprocessing, fitting and candidate scoring separately, including temporary arrays. Check stability, ties and original indices. Use only authorized tools.

