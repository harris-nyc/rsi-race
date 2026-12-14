# Research strategy

Optimize the average best-so-far score across the full episode on unseen tasks. Follow the fixed interface, resource limits and tool restrictions.

## Diagnose the loss

Check validity and runtime first. Then locate the largest remaining losses by task and trial interval. Estimate how much each interval can contribute to the overall mean. A long early plateau can matter more than a poor final result.

Distinguish the average over starts from an individual trace. Compare the traced start's score with its task average before using it to explain a failure. Examine decisions before the best result was found. Later decisions cannot explain losses already incurred.

For each informative trace, inspect score ties, feature variation, repeated neighborhoods and the timing of improvements. Check whether one coordinate separates recorded outcomes across otherwise dissimilar configurations. Treat rounded values as approximate. Never infer an unseen optimum or a task identity.

## Form one testable hypothesis

Explain which part of the current decision rule produces the observed behavior. Separate observations from interpretations. Identify a competing explanation and a setting where the proposed change could hurt.

Make one coherent revision. Preserve useful behavior outside the diagnosed failure. Prefer mechanisms that work across score scales, pool sizes and feature types. With few observations, regularize learned parameters and account for uncertainty. Avoid constants chosen to fit individual traces.

If the current policy fits a surrogate, inspect its assumptions about geometry, score transformation, observation noise and exploration. Decide which assumption is most suspect before adding complexity. Consider a simplification when a mechanism lacks supporting evidence.

## Verify and learn

When permitted, compare paired starts, early incumbent curves, per-task differences, worst-case runtime and failures. Check whether gains survive removing the largest contributor. When execution is prohibited, reason through the corresponding edge cases and explicitly label predictions as untested.

Audit flat scores, ties, duplicate rows, constant columns, small pools, extreme scales and large inputs. Bound temporary storage and expensive operations. Ensure all randomness follows the supplied seed and indices refer to the original pending array.

State a quantitative prediction with a trial range, an aggregate measure and an outcome that would challenge the hypothesis. A promotion decision alone cannot identify which mechanism worked.

Revise these instructions only to address a demonstrated weakness in the research process. Keep them general, concise and free of task-specific information.
