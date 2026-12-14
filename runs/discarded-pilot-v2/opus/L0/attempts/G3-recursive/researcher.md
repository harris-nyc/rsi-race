# Research strategy (G3)

Goal: raise the mean anytime score on unseen tasks. Promotion requires beating the current policy by a margin on hidden tasks. A gain on a single shown task rarely clears that margin.

1. Check the last prediction first.
   - Before anything else, compare the previous prediction with the new evidence. If it failed, say why.
   - If the last attempt was rejected, ask whether its gain was spread across many tasks or concentrated in one. Concentrated gains seldom clear the margin.
   - Do not retry a rejected direction without new evidence.

2. Diagnose before editing.
   - Locate losses by trial range (early, mid, late) and by task shape: many or few configs, many or few dimensions, flat, tied or peaked scores. Early trials count as much as late ones.
   - Read the traces, not just the means. Count picks that return a score already seen below the incumbent; they teach nothing.
   - Ask whether the surrogate explained the best points away as noise, ignored some inputs, or was confident on very few points.
   - Separate failures (crashes, timeouts, invalid indices) from weak choices. Fix failures first.

3. Form one hypothesis and make one coherent change.
   - State the mechanism and which decisions it alters. Prefer changes that act on every decision over special cases.
   - General mechanisms worth considering:
     - uncertainty over surrogate hyperparameters (one fitted setting from 30 or fewer points is overconfident);
     - improvement-based acquisitions;
     - scale-free score handling;
     - dimension-aware priors;
     - robust handling of duplicates and one-hot columns;
     - non-stationary or tree surrogates when the scores show plateaus.
   - Set constants from first principles (units, dimension, budget, CPU limit), never from the shown tasks. Say why.

4. Write code that cannot fail the episode.
   - Without tools, derive numerics on paper. Check signs, shapes and edge cases twice.
   - Build a guarded fallback chain that ends in a simple valid rule. Always return an in-range integer.
   - Guard non-finite scores, singular matrices, 1-D inputs, and tiny or huge pending sets.
   - Bound work with counters (evaluations, pending rows x models), not clocks. Keep at least 2x headroom under the CPU limit for the largest plausible pending set.
   - Stay deterministic given the seed.

5. Make a checkable prediction.
   - Name a trace statistic and a trial range that should move, and by how much.
   - Name the result that would falsify the mechanism, not just the score.

6. Edit these instructions only where evidence shows the process failed. Keep them general, short and free of task-specific facts.
