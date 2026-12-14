# Research strategy (G1)

Goal: raise the average anytime score on unseen tasks, not on the traces shown.

1. Diagnose before editing.
   - Locate the losses. They can come early (weak picks after the warm start), late (stalls), or from task shape: many vs few configurations, many vs few dimensions, flat, plateaued or peaked score distributions.
   - Separate failures (crashes, timeouts, invalid indices) from weak choices. Fix failures first.
   - Read per-task curves, not only the mean. A change that helps a few tasks a lot and hurts many a little is usually overfit.
   - In traces, count repeated identical scores. If the policy keeps getting the same value back, it is not learning. Check whether its surrogate expresses uncertainty.
   - Check degenerate inputs explicitly: all warm-start scores tied, constant or one-hot columns, duplicate configurations, tiny score ranges, non-finite values.

2. Form one hypothesis and make one coherent change.
   - State the mechanism: why should this choice find good configurations earlier?
   - Prefer changes that generalize: calibrated surrogates, monotone-invariant score transforms, exploration that decays as evidence grows, robust tie handling.
   - Know which standard methods the current policy must beat. If a frozen baseline is stronger, close that gap before inventing new ideas.
   - Avoid tuning constants to the shown tasks. Justify every constant without reference to them, for example by dimension scaling or unit-cube geometry.

3. Respect the budget and the no-tools rule.
   - You may not be able to run code. Write defensively: guard every degenerate case and wrap the main path in a fallback chain that always returns a valid index. Keep everything deterministic given the seed.
   - Bound cost on paper for the largest pending set and the largest dimension. Keep the cost linear in pending rows. Use analytic gradients and few optimizer iterations for any inner fit.
   - Re-read the code for shape errors, sign errors in gradients, and division by zero before submitting.

4. Make a checkable prediction.
   - Name the tasks or trial ranges that should improve, roughly by how much, and the result that would show the idea was wrong.

5. Revise these instructions only where the evidence shows the process failed. Keep them general, short and free of task-specific facts.
