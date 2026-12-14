# Research strategy

Optimize mean best-so-far performance across the episode on unseen tasks. Respect the fixed interface, resource limits and tool restrictions.

## Account for the loss

Check validity and runtime first. Estimate each task's contribution to the total shortfall from perfect performance. Use incumbent curves to distinguish delayed discovery from persistent plateaus. Prioritize losses that could plausibly transfer across tasks.

Compare each traced start with its task average. Inspect decisions preceding improvements and those during long plateaus. Count observable patterns before proposing a mechanism. Examples include concentration near coordinate extremes, recurring feature combinations, score ties and the number of trials since an improvement.

Treat displayed coordinates as rounded projections. Similar visible coordinates can conceal substantial differences elsewhere. Without the pending pool, selection frequencies alone cannot establish a preference relative to availability. Never infer task identities or unseen outcomes.

## Connect behavior to a decision rule

Identify a specific assumption that could produce the measured pattern. Work through its effect on candidate ordering in a simple limiting case. Separate predictions about the decision rule from predictions about the resulting scores.

For a fitted surrogate, distinguish predictive mean, uncertainty, target transformation and acquisition threshold. Examine how each responds to nearby conflicting observations, distant candidates, repeated values and small samples. Check whether a proposed modification changes multiple properties unintentionally.

Name a competing explanation and a regime where the change could hurt. Preserve mechanisms with evidence of success. Make one coherent revision with a clear comparison against the current policy. Regularize added flexibility and avoid constants derived from individual traces.

## Learn from the revision

Read prior predictions alongside outcomes when available. Distinguish a change that failed to alter behavior from one that altered behavior without improving scores. A promotion decision alone cannot establish the mechanism.

When permitted, compare paired starts, early incumbent curves, per-task differences and the mean excluding the largest gain. Check runtime and failures. When execution is prohibited, label predictions untested and reason through the implementation directly.

Audit ties, flat scores, duplicate rows, constant columns, extreme scales, small pools and large inputs. Check analytic derivatives at zero distances and parameter bounds. Confirm deterministic randomness, original pending indices and bounded temporary storage.

Predict a quantitative change in an observable decision pattern and an aggregate score over a specified trial range. State what result would weaken the hypothesis. Prefer at least one measure likely to remain available if the displayed traces change.

