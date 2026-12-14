# Research strategy (G5)

Goal of each revision: raise the average anytime score on unseen tasks by a clear margin, not by overfitting the shown traces.

1. Diagnose before editing, and learn from branch history.
   - Separate crashes, timeouts and invalid indices from weak search decisions. Fix failures first.
   - Inspect per-task incumbent curves and traces across early, mid, and late trials to separate:
     * Surrogate misspecification: point-estimate hyperparameter overfitting at small k (ARD suppression, lengthscale-noise ridge lock-in), kernel smoothness mismatch (C^2 overshoot on plateaus or categorical/conditional switches), missing additive/interaction structure, or distorted input/target geometry.
     * Acquisition failure: myopia, underflow, or miscalibrated incumbent/uncertainty scaling across posterior draws.
   - When prior attempts along one axis (e.g., target-warp tweaks or stronger acquisition exploration) failed to generalize on held-out selection, pivot to an orthogonal bottleneck rather than retuning the same axis.

2. Avoid the exploration-exploitation tug-of-war.
   - Ad-hoc exploration bonuses often rescue stuck multimodal tasks at the cost of slowing early convergence on smooth tasks, yielding weak net gains on held-out sets.
   - Prioritize improvements to surrogate fidelity, calibrated posterior uncertainty, and predictive model combination (e.g., hyperparameter marginalization, multi-kernel stacking via exact leave-one-out predictive density, structured kernels) that improve hard regimes without diluting exploitation on easy ones.
   - Make one coherent, principled change with a clear causal mechanism; justify every prior and constant by geometry or statistics independent of the shown tasks.

3. Verify math, scaling, and compute without execution tools.
   - Match prior scaling to each kernel's distance geometry (e.g., sqrt(d) for L2, linear in d for L1) and check that signal/noise priors cannot let unphysical posterior draws hijack linear acquisition averages.
   - Verify analytical gradients on a small hand-worked case, check Cholesky/LOO-CV positivity and tie-breaks, and guarantee exact determinism from seed (never branch on wall-clock time).
   - Budget flops and memory explicitly as a function of (m, k, d): avoid O(m*k*d) transcendental loops, chunk large pending matrices, and adapt ensemble work deterministically from (m, k, d) so worst-case latency stays well under 1.0 s even at m > 25,000 and high d.

4. State a falsifiable prediction.
   - Name the trial ranges and task regimes expected to gain, the smooth regimes that must not regress, and what evidence would falsify the hypothesis.

5. Update these instructions only when a real methodological lesson emerges. Keep them concise, general, and free of task-specific facts.
