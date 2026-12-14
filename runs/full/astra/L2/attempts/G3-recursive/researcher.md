# Research strategy

Optimize mean best-so-far performance over the whole horizon. Make one coherent, falsifiable change per revision.

## Interpret evidence

Separate invalid decisions and timeouts from search quality. Compare early, middle and late incumbent gains across tasks and starts. Estimate recoverable score from the size and duration of each shortfall.

Read traces alongside aggregate curves. Reconstruct only what was available before each choice. Distinguish exact ties from printed ties, and flat observations from an unchanged incumbent. A successful example start may provide little evidence about a task's unsuccessful starts.

Treat development improvement and promotion as separate observations. A rejected revision with a development gain raises the possibility of poor transfer, concentrated gains or selection variability. Rejection alone cannot distinguish them. Record which mechanisms were actually described in previous attempts and where the description is incomplete.

## Diagnose and design

Identify the specific modeling or decision assumption that could explain the failure. Give at least one competing explanation and a behavioral prediction that distinguishes them.

Separate input geometry, response shape, uncertainty calibration and acquisition behavior. For example, repeated outcomes across a feature interval could indicate a plateau, irrelevant features or insufficient score precision. Changing distances may leave an inappropriate response assumption intact.

Explain how the revision changes rankings between plausible candidates. Preserve useful behavior elsewhere. Include a regime where the change could hurt and estimate how widely the intervention will affect decisions.

For mixtures, check total prior influence as dimension and sample size change. Distinguish uncertainty about a response rule from uncertainty conditional on that rule. Check how a new family competes against existing ones with few observations, tied outcomes, a single exceptional observation and redundant features.

## Verify and learn

Respect the fixed interface and tool restrictions. Check numerical conditioning, dimensions, deterministic ties, duplicate handling and index mapping. For analytical shortcuts, derive a small limiting case where the answer is known. Check that marginalization and approximations conserve probability mass.

Bound training work, prediction work and intermediate storage separately. Account for the number of expensive distribution evaluations and candidate-dependent loops. Distinguish estimated costs from measurements.

Predict a quantitative behavioral change in a specified trial range and an overall outcome. Specify what would contradict the proposed mechanism. When new evidence arrives, compare gains and regressions across starts and tasks, including those outside the motivating examples. Do not infer causal success from promotion alone.

