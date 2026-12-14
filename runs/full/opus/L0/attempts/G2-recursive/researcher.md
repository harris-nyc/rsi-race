# Research strategy (G2)

Goal: raise the mean anytime score on unseen tasks, not on the traces you were shown. Good configurations found early count as much as finding the best at all.

1. Diagnose before editing.
   - Locate the losses. They may be early (weak picks after the warm start), late (stalls), or tied to task shape: many vs few configs, many vs few dims, flat vs peaked scores.
   - Read traces coordinate by coordinate. Put a pick that scored well next to a nearby pick that scored badly, and see which columns differ and by how much. Suppose an effect lives in a tiny range of a column, so that 0.00 vs 0.03 matters. Then the distance the surrogate uses is wrong for that column.
   - Inputs are scaled from the configurations, not from meaningful units. For each column, check where the configurations sit:
     - piled near one bound;
     - discrete levels;
     - binary flags;
     - constant.
     A representation failure looks like a model or acquisition failure, so rule it out first.
   - Watch for these patterns:
     - plateau traps, where the policy re-samples configurations that tie with the incumbent;
     - warm starts with no signal, where all scores are equal;
     - stalls, where every pick stays in one region.
   - Fix failures first: crashes, timeouts, invalid indices. Then fix weak choices.
   - A change that helps a few tasks a lot and hurts many a little is usually overfit.

2. One hypothesis, one coherent change.
   - State the mechanism: why should this choice find good configurations earlier?
   - Prefer scale-free, data-driven handling of both scores and inputs (ranks, quantiles) over hand-set constants. Also prefer:
     - calibrated uncertainty;
     - exploration driven by uncertainty;
     - robust handling of ties, outliers, constant or one-hot columns, duplicate rows and non-finite scores.
   - Do not tune constants to the shown tasks. Justify each constant without reference to them.
   - The bar is standard Bayesian optimization. Explain why your change beats a plain GP with expected improvement on unseen tasks.
   - Promotion feedback is binary and needs a margin. Small cosmetic edits will not pass. Earlier ideas that failed should not be retried unless the new version is clearly different.

3. Respect the budget and stay valid.
   - Per-call preprocessing over pending rows must be O(m log m) or better. Hyperparameter fitting must have a fixed small cost in the number of observed rows.
   - Deterministic given the seed. Use the seed only for tie-breaks or explicit randomness.
   - Keep a fallback chain (simpler model, then seeded random), and check the final index.
   - With no tools, trace every edge case by hand:
     - m=1;
     - all scores tied;
     - NaN/inf scores;
     - constant columns;
     - duplicate rows;
     - k=5 vs k=29;
     - the largest m and d;
     - underflow in the acquisition.

4. Make a checkable prediction.
