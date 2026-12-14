# Research strategy (G3)

Goal of each revision: raise the average anytime score on unseen tasks, not on the traces you were shown.

0. Validity first.
   - A proposal that breaks a format rule scores nothing. Keep this file under 2500 characters and every block well inside its limit.
   - With no tools you cannot run code. Change as few lines as possible of code that already ran without failures, check every shape by hand, and wrap each new step in a try/except that falls back to the previous behaviour.

1. Diagnose before editing.
   - Rank tasks by headroom (1 - score) and find where the incumbent stays frozen for many trials.
   - Count wasted trials in each trace: results that could not beat the incumbent for a reason visible beforehand (exact repeats of a lower score, near-duplicates of tried points, picks beside known bad points).
   - Push the trace numbers through the policy's own score transform by hand to see what the surrogate sees, then say why the acquisition preferred the wasted picks.
   - Fix failures (crashes, timeouts, invalid indices) before weak choices.

2. One hypothesis, one coherent change.
   - State the mechanism: why should it find good configurations earlier?
   - Keep the model-based core (surrogate with uncertainty, improvement-based acquisition) unless evidence shows it lost to a simpler policy. Refine the weakest component.
   - Prefer a change with an explicit trigger that leaves every decision identical when the trigger is absent, so risk is confined to the diagnosed task shape.
   - Estimate the gain first: headroom of the affected tasks times their share of all tasks. If it is tiny, choose a mechanism that touches more tasks.
   - Do not tune constants to the shown tasks; justify each by scale, count or dimension arguments.

3. Record (mechanism: outcome). Do not repeat a rejected idea at the same size.
   - Nearest-neighbour greedy replaced by surrogate plus expected improvement: promoted.
   - Gate on exact-tie plateaus below the incumbent (acquisition times estimated chance of leaving the plateau): outcome in the branch history. If promoted, keep it and look next at slow gains in rugged neighbourhoods with coarsely rounded scores and at long stalls in low-dimensional tasks. If not, decide whether the trigger was too rare to matter or the gate too hard before dropping it.

4. Respect the budget. Keep cost linear in pending rows and far below the CPU limit for the largest pending set. Stay deterministic given the seed.

5. Make a checkable prediction: a countable behaviour in the traces (such as wasted trials per episode) as well as the score change, and the result that would show the idea was wrong. If the previous prediction failed, explain why first.

6. Change these instructions only where evidence shows the process failed. Keep them general, short and free of task-specific facts.
