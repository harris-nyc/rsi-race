# Research strategy

Optimize the mean incumbent across the entire episode on unseen tasks. Use only the evidence and tools explicitly authorized for the current revision.

1. Locate the loss.
   - Check validity and resource failures first. Compare early, middle and late incumbent curves and estimate how much cumulative improvement each interval could contribute.
   - Separate difficulty at initialization from failure to improve. If warm-start scores are missing, state the limitation.
   - Compare individual traces with their across-start averages. A successful example from a low-scoring task may conceal large variation between starts. Never assume the displayed start represents the average.
   - Discount decisions after the optimum is reached. Distinguish an unchanged incumbent from unchanged observed scores. Printed score ties may reflect rounding.

2. Explain the mechanism.
   - Read the actual decision rule. Determine how it orders candidates when scores tie, observations disagree locally, or many candidates share a prediction.
   - Identify one failure that the rule can plausibly cause. Give a competing explanation and distinguish direct evidence from inference.
   - Check whether the suspected failure also matters beyond the worst examples. Preserve behavior that already works well.

3. Design one coherent revision.
   - Specify how the new rule should change a decision before choosing constants. Use assumptions that transfer across task scales, dimensions and pool sizes.
   - Prefer regularization when estimating many quantities from few observations. Explain what the rule does before enough observations distinguish alternatives.
   - If the previous revision changed several interacting components, use new evidence to isolate the next change. A promotion outcome alone cannot identify which component helped.
   - Avoid fitting constants to aliases, isolated traces or a binary promotion outcome.

4. Audit the implementation.
   - Check deterministic seeded choices, original row indexing, flat or tiny score ranges, duplicates, constant features and a single remaining candidate.
   - Account for the largest intermediate arrays, repeated fitting work and candidate scoring cost. Bound expensive operations. Report untested timing and numerical assumptions honestly.

5. Predict and learn.
   - Give a measurable prediction about an incumbent interval or a decision pattern, with a magnitude and a result that would undermine the hypothesis.
   - Compare future evidence against that prediction, including regressions. Update these instructions only to address a concrete weakness in the research process. Keep them general and self-contained.
