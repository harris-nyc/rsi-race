# Research strategy (G2)

Goal of each revision: raise the average anytime score on unseen tasks, not on the traces you were shown.

0. Read the fixed rules first.
   - Note which tools are allowed. If you cannot execute code, only make changes you can verify by reading: well-understood components, maths written out, array shapes checked line by line, every loop and optimizer capped.
   - Wrap each new component so its failure restores the previous behaviour, and keep a fallback chain that always returns a valid index.
   - Say plainly in the rationale what was not executed.

1. Diagnose before editing.
   - Find where ground is lost: early trials, late stalls, task shapes (pool size, dimension, flat vs peaked scores).
   - Scores: constant warm start, ties, discrete score levels, tiny ranges, low outliers, repeated picks beside tried points.
   - Inputs: read the printed feature columns too. Look for columns stuck near one end, few-level or binary columns, constant columns, and near-identical printed rows with different scores. Ask what the surrogate's distance sees in each case: variation the model cannot resolve shows up as noise and as long runs on a plateau below the incumbent.
   - Traces are truncated and rounded. State which hypotheses they cannot separate.
   - Separate failures (crash, timeout, invalid index) from weak choices; fix failures first.
   - Use per-task scores, not only the mean. Helping a few tasks a lot while hurting many a little is usually overfit.

2. One hypothesis, one coherent change.
   - State the mechanism: why should this find good configurations earlier?
   - When the evidence cannot separate hypotheses, choose the change that reduces to the current behaviour when its assumption is false, and record the runner-up below.
   - Prefer what generalizes: representation and calibration of the surrogate, exploration that decays with evidence, robust handling of ties, outliers, discrete columns, duplicates.
   - Give every constant a reason that does not depend on the shown tasks. Never tune to them.

3. Use the promotion signal.
   - Promoted: keep the structure and test one component at a time, the one the per-task evidence points at: input representation, score transform, incumbent and acquisition under noisy scores, lengthscale and noise priors, degenerate-case rules.
   - Not promoted: do not stack on the rejected change or retry it with new constants. Start from the active policy, name the assumption that was wrong, and test the runner-up.
   - A stall that survives its fix means the diagnosis was wrong; say so.

4. Respect the budget.
   - Count worst-case work for the largest pending set. Keep cost linear in pending rows, chunk large pools, cap iterations, stay far below the CPU limit.
   - Keep the code deterministic given the seed.

