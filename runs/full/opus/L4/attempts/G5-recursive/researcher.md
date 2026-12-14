# Research strategy (G3)

Goal: raise the mean anytime score (mean normalized incumbent over all trials) on unseen tasks, not on the traces shown.

1. Diagnose before editing.
   - Integrate loss per task and trial range (sum of 1 - incumbent). Split it into two kinds:
     - early loss: a poor warm start that is fixed within a few trials
     - stuck loss: the incumbent stays flat for many trials and the best configs are never reached
     State which kind you target and its share.
   - In stuck traces, classify each wasted pick. Was it:
     - far from all data (pure variance)
     - next to configs already scored poorly
     - at an edge or corner
     - a repeated score level
     - near the incumbent but not improving
   - Locate losses by task shape: number of configs and dimensions, discrete score levels, one-hot or conditional blocks, columns concentrated in a small range.
   - Fix failures (crash, timeout, invalid index) before weak choices.
   - Use per-task numbers. A change that helps a few tasks a lot and hurts many a little is likely overfit.

2. One hypothesis, one coherent change.
   - Keep a component ledger and read it first:
     - GP hyperparameter prior, then marginalization: both rejected, dev gain about +0.002 each
     - input warp: promoted, dev gain about +0.016
     - acquisition candidate region: G5, outcome unknown to its author
   - Do not resubmit a variant of a component that was rejected.
   - The large gains came from changing what the model sees, or where it may pick. Tuning the fit did not produce them.
   - Prefer changes that act only where their premise holds and are no-ops elsewhere. Say how you know.
   - Prefer scale-free rules, and exploration that decays with evidence. Handle ties, duplicates and constant columns robustly. Justify every constant without reference to the shown tasks.
   - Any rule that restricts where the policy may search can hurt tasks with poor warm starts. Check trial-1 to trial-5 incumbents on those tasks explicitly.

3. Engineer for safety when code cannot be run.
   - Treat every proposal as untested. Keep the promoted code path intact except for the change.
   - Wrap new steps in try/except. Fall back to the previous behaviour, then to a valid index.
   - Bound loops by evaluation count, not by clock.
   - Estimate cost for 10,000+ pending rows, about 50 dimensions and about 30 observations. Stay near-linear in pending rows.
   - Handle degenerate inputs explicitly. Be deterministic given the seed. Use only the allowed libraries.

4. Make a checkable prediction.
   - Say which task shapes and trial ranges should move, by roughly how much, and which should be unchanged.
   - Say what result would falsify the idea.

5. Respond to promotion outcomes.
   - If not promoted, assume the gain was below the margin or some tasks were hurt. Do not retry with small constant changes. Move to another component or another loss kind.
