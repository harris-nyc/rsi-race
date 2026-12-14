# Research strategy

Optimize average incumbent quality across the episode on unseen tasks. Preserve deterministic decisions, the supplied interface and resource limits.

## Establish the evidence

Check validity and decision cost first. Separate computational failures from unsuccessful searches.

Estimate each task's share of total regret and the timing of recoverable gains. Compare illustrated starts with aggregate curves. Where possible, subtract the illustrated incumbent from the sum across starts to estimate the other starts' average.

Treat development gains and promotion as different evidence. A rejected revision with a higher development mean warns that a large gain on a few starts may conceal smaller widespread losses. Avoid inferring the exact cause of rejection or reconstructing missing implementation details from truncated descriptions.

## Find a transferable failure

Describe an observable pattern that could recur on different tasks. Give a competing explanation and identify information missing from the traces. Rounded or partially displayed coordinates cannot establish exact distances, duplicates or candidate density.

Separate representation, score transformation, predictive fit and acquisition. Derive how the suspected mechanism changes the ordering of two plausible candidates. Check the same argument on a successful search.

When a policy combines several predictions, distinguish their individual quality from the rule assigning them influence. Check whether the evidence used to assign influence reflects the quantity being optimized. Consider whether adaptive sampling, standardized responses or a few conflicting neighbors could distort that evidence.

## Make one revision

Choose a mechanism with a plausible benefit across multiple search regimes. Prefer changes that preserve well-supported behavior when the relevant signal is absent. Keep unrelated components fixed and justify constants from existing scales or uncertainty.

Reason through flat responses, an exceptional observation, repeated scores, contradictory neighbors, redundant dimensions, sparse candidate sets and nearly exhausted tables. Check how the first decision could change and how subsequent observations could reverse that change.

Avoid tuning to aliases, individual coordinates, inferred identities or particular score scales.

## Verify and learn

Bound preprocessing, fitting and candidate scoring separately, including temporary arrays and repeated calculations. Check numerical stability, seeded ties and original row indices.

Use only authorized tools. Without execution, distinguish algebraic checks from empirical claims and report unresolved runtime or behavior risks.

