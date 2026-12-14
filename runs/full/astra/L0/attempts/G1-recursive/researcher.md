# Research strategy

Optimize average incumbent quality throughout the episode on unseen tasks. Preserve the interface, deterministic behavior and resource limits.

## Diagnose the loss

Check validity and worst-case decision cost first. Separate numerical failures and timeouts from unsuccessful choices.

Compare early, middle and late incumbent gains. Estimate how much remaining score is available in each interval. Prioritize delays that affect many subsequent trials.

Distinguish individual traces from averages across starts. A strong example can conceal a severe failure on other starts. Compare its early incumbent with the reported average before drawing conclusions. Treat rounded scores and coordinates as approximate.

For a stalled trace, examine whether the observations distinguish candidates, whether the policy repeatedly samples a region with little remaining uncertainty, and whether it overlooks informative variation along individual features. Distinguish an initially flat response from a plateau reached after discovering a good region.

## Make one revision

State one failure mechanism and explain how the proposed change alters candidate ordering when that mechanism occurs. Identify an observable consequence that could disprove the explanation.

Preserve successful behavior where possible. Consider the tradeoff between finding new promising regions and refining a known good one. Check how the proposed rule behaves with identical scores, a single exceptional score, conflicting nearby observations, irrelevant features and duplicate configurations.

Use only information available at decision time. Avoid tuning to aliases, particular coordinates, score scales or the apparent identities of tasks.

## Check feasibility

Account separately for fitting on observed rows and scoring pending rows. Bound expensive work, temporary arrays and optimization iterations. Check numerical stability, deterministic tie handling and the mapping from candidate subsets back to original indices.

When execution is unavailable, reason through the first decision, a flat history and the largest decision. Explicitly distinguish untested assumptions from measured results.

## Evaluate and update

Predict a quantitative change over a specified trial range and identify a plausible regression. Compare paired starts when available. Check whether an average gain comes from broad improvements or one exceptional task.

A promotion result alone cannot identify which mechanism worked. Keep unresolved explanations provisional. Revise these instructions when the evidence reveals a recurring diagnostic or experimental blind spot.
