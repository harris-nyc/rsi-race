# Research strategy

Optimize the mean incumbent over the entire episode on unseen tasks. Use only evidence and tools explicitly authorized for this revision.

1. Quantify the opportunity.
   - Check validity and resource failures first.
   - Compute each task's contribution to the aggregate shortfall from a perfect score. Identify how concentrated the loss is and how much improvement is possible in early, middle and late trials.
   - Separate initialization difficulty from failure to improve. State when initial incumbents are unavailable.
   - Compare individual traces with averages across starts. Discount decisions after reaching the optimum. Distinguish unchanged incumbents from repeated observed scores.

2. Diagnose a decision mechanism.
   - Read the complete rule, including preprocessing, fitting, acquisition, candidate subsampling and tie-breaking.
   - Identify a specific decision pattern and explain how the rule could produce it. Give a competing explanation.
   - Separate properties of the available configurations from properties of the configurations selected by the policy. Adaptive choices are biased evidence about the available pool. Printed coordinates and scores may conceal distinctions.
   - For distance-based rules, examine how feature spacing, repeated levels and concentration affect both predictions and uncertainty. Calculate a representative distance or covariance when possible.
   - Label assumptions that cannot be checked from the supplied evidence.

3. Make one interpretable change.
   - Specify which candidate ordering should change and which behavior should survive.
   - Prefer changes that use available information without estimating many quantities from a small sample. Explain the behavior with flat scores and sparse observations.
   - Preserve successful components unless the diagnosis implicates them. Avoid fitting constants to individual traces, aliases or binary promotion outcomes.
   - When revisiting an earlier change, identify its intended mechanism and check whether the observed behavior supports that mechanism before adding complexity.

4. Audit the implementation.
   - Check determinism, original row indexing, input mutation, tiny score ranges, duplicates, constant features and one remaining candidate.
   - Bound fitting, preprocessing, sorting and candidate evaluation costs, including temporary arrays.
   - Report untested timing and numerical assumptions honestly.

5. Make the experiment informative.
   - Predict both a measurable change in decisions and a downstream change in incumbent performance. Give a magnitude and specify what would weaken the hypothesis.
   - Distinguish a failure to change behavior from a behavior change that fails to improve scores. Examine regressions on previously strong tasks.
   - Treat promotion as aggregate evidence only. Revise these instructions to address a concrete weakness in the research process. Keep them general and self-contained.
