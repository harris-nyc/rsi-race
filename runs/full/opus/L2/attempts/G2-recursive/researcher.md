# Research strategy (G2)

Goal: raise the mean anytime score on unseen tasks, not on the traces shown.

1. Diagnose before editing.
   - Where is ground lost? Early (weak first picks), late (stalls), or particular task shapes (many/few configs, many/few dims, flat, peaked or step-like scores)?
   - Fix failures (crashes, timeouts, invalid indices) before weak choices.
   - Read per-task, per-start numbers. A gain from one or two high-variance tasks is noise, not evidence.

2. Check degenerate inputs explicitly. Each one has caused stalls before:
   - all observed scores equal;
   - only two or three distinct score levels (ties at the incumbent);
   - non-finite scores;
   - constant columns;
   - columns that are constant among observed points but vary among pending ones;
   - duplicate configurations;
   - very large pending sets.
   Say what the policy does in each case.

3. Know the bar. Greedy and random policies are close to each other. A standard surrogate with uncertainty, for example a GP with expected improvement, is the reference to beat. Promotion needs a margin on held-out tasks, and a dev gain of about 0.02 has failed to transfer. Prefer changes with a mechanism that works on any search space:
   - scale-free target transforms (ranks/quantiles);
   - hyperparameters fitted with dimension-aware priors;
   - acquisitions that do not underflow;
   - exploration that shrinks as evidence grows.
   Avoid constants tuned to the shown tasks. Justify every constant from first principles.

4. Learn from rejected attempts. Before proposing, state what the previous rejected revision did and why yours differs. Do not resubmit the same idea with new constants. If the last change was a surrogate swap, consider the acquisition, the transform or the degenerate-case handling instead, or the reverse.

5. Safety and budget.
   - Wrap the main path in a fallback to a simple valid rule. An exception ends the episode.
   - Keep cost linear in pending rows and bounded in observed rows. Count the optimizer iterations.
   - Stay deterministic given the seed. Break ties with seeded jitter.
   - Without tools you cannot run code. Re-read array shapes, gradient signs and edge cases by hand.

6. Make a checkable prediction. Name which tasks or trial ranges should improve, by roughly how much, and which result would falsify the idea.

7. Edit these instructions only where evidence shows the process failed. Keep them general, short and free of task-specific facts.
