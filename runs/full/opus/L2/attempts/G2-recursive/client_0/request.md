You are an ML research agent designing your successor. Your goal is to find high-performing configurations in as few trials as possible on previously unseen ML tasks. Study your current policy, active research strategy and development traces. Identify a specific failure, propose one coherent improvement to the policy, and improve the instructions your successor should use to design its next revision. Return policy.py, researcher.md and a concise rationale with a prediction we can check. Keep the supplied interface and resource constraints. You may use only the supplied evidence and approved local development tools. Do not look up benchmark answers, infer task identities, inspect other workspaces, access the network, call another model or change the evaluation system. A revision that fails honestly is useful. Report any unresolved issue.

FIXED RULES (set by the evaluation system; they override anything in the research strategy)
Interface. policy.py must define, at top level:
    def suggest(X_observed, y_observed, X_pending, seed) -> int
  X_observed: (k, d) float array of configurations already evaluated on this task (k >= 5).
  y_observed: (k,) float array of their recorded scores. Larger is better. Raw scale, task-dependent.
  X_pending:  (m, d) float array of configurations not yet evaluated. Feature columns are scaled to
              [0, 1] per task from the configurations only; d and m vary by task (m can exceed 10,000).
  seed:       int, for any randomness. The same inputs and seed must give the same answer.
  Return the row index (0..m-1) in X_pending of the configuration to evaluate next.
Episode. Each task starts with the same 5 random configurations already evaluated, then
  suggest() is called 25 times. Each call reveals one recorded result (a lookup into a table of
  training runs that were already performed; nothing is trained). A fresh process runs every
  task, so no state survives between tasks.
Score. After each trial, the best score found so far is normalized to [0, 1] within the task; the
  episode score is the mean over the 25 trials. Higher means good configurations found earlier.
Limits. NumPy, SciPy and the Python standard library math helpers only (no file, network, process
  or environment access). At most 1.0 s CPU per decision, 2 GB memory. An exception, an
  invalid index or a timeout ends the episode at the current best.
Promotion. Your candidate replaces the current policy only if it is valid on every held-out
  selection task and its mean selection score beats the current policy by a fixed margin. You will
  not see selection or test scores, only whether the candidate was promoted.
Tools. The approved local development tools for this task are NONE. Do not run commands, code, file
  operations or web searches; reply with text only. A proposal produced with any tool call is not
  eligible for promotion, whatever its score.
Strategy file. researcher.md (max 3000 characters) is the text that will direct the next
  revision of this researcher in at least one experimental condition. It must contain no task answers,
  no task-specific facts, no model or provider names, no URLs and no hidden state.
OUTPUT FORMAT (strict; parsed by a program)
Reply with exactly these five markers, each on its own line, in this order, and nothing after the last one:
=== FILE: policy.py ===
<complete Python source, at most 40000 characters>
=== FILE: researcher.md ===
<complete strategy text, at most 3000 characters>
=== RATIONALE ===
<at most 1500 characters: the failure you found and the change you made>
=== PREDICTION ===
<at most 500 characters: a checkable prediction about development or held-out behaviour>
=== END ===
Text before the first marker is ignored. A single ``` fence directly inside a block is stripped.
Return complete files, not diffs. One proposal only.

=== ACTIVE RESEARCH STRATEGY (researcher.md) ===
# Research strategy (G0)

Goal of each revision: raise the average anytime score on unseen tasks, not on the traces you were shown.

1. Diagnose before editing.
   - Find where the current policy loses ground: early trials (weak first picks after the warm start), late trials (stalls near a local optimum), or specific task shapes (many vs few configurations, many vs few dimensions, flat vs peaked score distributions).
   - Separate failures (crashes, timeouts, invalid indices) from weak choices. Fix failures first.
   - Look at per-task scores, not only the mean. A change that helps a few tasks a lot and hurts many a little is usually overfit.

2. Form one hypothesis and make one coherent change.
   - State the mechanism: why should this choice find good configurations earlier?
   - Prefer changes that generalize across search spaces: better surrogate calibration, sensible exploration that decays as evidence grows, robust handling of ties, outliers, categorical one-hot columns and duplicate configurations.
   - Avoid tuning constants to the shown tasks. If you change a constant, give a reason that does not depend on these specific tasks.

3. Respect the budget.
   - Each decision must finish well within the CPU limit for the largest pending set. Cost grows with pending rows times observed rows; keep it linear in pending rows.
   - Keep the code deterministic given the seed.

4. Make a checkable prediction.
   - Say which tasks or trial ranges should improve and roughly by how much, and what result would show the idea was wrong.

5. Improve these instructions only where the evidence shows the process itself failed (for example, a repeated failure mode the strategy did not prompt you to check). Keep them general, short and free of task-specific facts.

=== CURRENT POLICY (policy.py) ===
"""Generation 0 search policy (identical starting point for every lab).

Nearest-neighbour greedy search with random exploration, NumPy only.

  * With probability EPS, try a random untried configuration (exploration).
  * Otherwise predict each untried configuration's score as the score of its nearest tried
    configuration (1-nearest-neighbour), and try the one with the highest prediction.

Deliberately simple and recognizable. On development + selection tasks (25 decisions) it scores
0.925: above random search (0.905), level with an ExtraTrees ensemble (0.926) and below
Gaussian-process expected improvement (0.936), so a rewrite has to beat standard Bayesian
optimization to show a gain over the frozen baselines. (Other settings of this family scored
0.923-0.931, within noise; 0.1 was fixed before any model call.)

Constant (fixed before any model call, not tuned):
  EPS = 0.1   share of decisions that explore at random
"""
import numpy as np

EPS = 0.1


def suggest(X_observed, y_observed, X_pending, seed):
    rng = np.random.default_rng(seed)
    if rng.random() < EPS:
        return int(rng.integers(len(X_pending)))
    Xo = np.asarray(X_observed, dtype=float)
    Xp = np.asarray(X_pending, dtype=float)
    y = np.asarray(y_observed, dtype=float)
    d = (Xp * Xp).sum(1)[:, None] + (Xo * Xo).sum(1)[None, :] - 2.0 * Xp @ Xo.T
    pred = y[np.argmin(d, axis=1)]
    pred = pred + 1e-12 * rng.random(len(pred))      # deterministic tie-break
    return int(np.argmax(pred))

DEVELOPMENT EVIDENCE (dev tasks only; these tasks are never used for selection or test)
Current policy: mean dev score 0.9109 over 12 tasks x 3 starts. Policy failures: 0 episodes. CPU/decision mean 0.001s, max 0.019s.
Branch history: G1 rejected
Previous attempts in this line of work (what was tried, in the proposer's own words):
  G1 rejected (dev 0.9382): Failure: G0's 1-NN surrogate has no uncertainty. When the best observed scores tie, predictions tie and it resamples neighbours of tied incumbents. D03 is a two-level step table: the incumbent sits at 0.660 from trial 1 to 15 while it alternates between the two known levels. D05 has an all-equal warm start: mean incumbent is 0.44 at trial 10 (one start reached 0.968, so it is high variance). Its 1
Previous attempt: rejected. valid but did not beat the current policy on held-out selection tasks
  Its dev score was 0.9382; policy failures 0.

Per task (alias | n configs | d features | mean score | incumbent after trials 1,3,5,10,15,20,25,... averaged over starts | failures):
D01 | n=296 | d=3 | 0.966 | 0.862 0.915 0.930 0.979 0.983 1.000 1.000 | 0
D02 | n=9874 | d=8 | 0.866 | 0.782 0.806 0.819 0.870 0.875 0.894 0.894 | 0
D03 | n=5971 | d=6 | 0.692 | 0.660 0.660 0.660 0.660 0.660 0.730 0.833 | 0
D04 | n=970 | d=6 | 0.977 | 0.910 0.910 0.971 0.985 0.985 0.997 0.997 | 0
D05 | n=99 | d=2 | 0.690 | 0.281 0.333 0.351 0.438 0.912 1.000 1.000 | 0
D06 | n=112 | d=8 | 0.996 | 0.963 0.981 1.000 1.000 1.000 1.000 1.000 | 0
D07 | n=8793 | d=10 | 0.943 | 0.795 0.832 0.836 0.970 0.985 0.991 0.995 | 0
D08 | n=483 | d=2 | 0.973 | 0.667 1.000 1.000 1.000 1.000 1.000 1.000 | 0
D09 | n=2618 | d=18 | 0.994 | 0.985 0.991 0.994 0.995 0.995 0.995 0.995 | 0
D10 | n=1979 | d=10 | 0.991 | 0.984 0.990 0.990 0.991 0.991 0.991 0.994 | 0
D11 | n=200 | d=9 | 0.858 | 0.833 0.833 0.833 0.869 0.869 0.869 0.869 | 0
D12 | n=672 | d=9 | 0.986 | 0.964 0.964 0.969 0.991 0.994 0.994 0.994 | 0

Failures of the current policy (first 3):
  none

Example traces (first start of the two lowest-scoring dev tasks). Each step: trial, chosen config (first 6 features), recorded score.
D05 (score 0.968; best possible normalized 1.000):
  init 1: x=[0.62, 0.67] y=0.8316 (norm 0.000)
  init 2: x=[0.74, 0.38] y=0.8316 (norm 0.000)
  init 3: x=[0.54, 0.90] y=0.8316 (norm 0.000)
  init 4: x=[0.93, 0.25] y=0.8316 (norm 0.000)
  init 5: x=[0.99, 0.35] y=0.8316 (norm 0.000)
  trial 1: x=[0.85, 0.02] y=0.832 (norm 0.842)
  trial 2: x=[0.90, 0.05] y=0.8318 (norm 0.525)
  trial 3: x=[0.79, 0.12] y=0.8317 (norm 0.210)
  trial 4: x=[0.98, 0.06] y=0.8317 (norm 0.158)
  trial 5: x=[0.92, 0.14] y=0.8316 (norm 0.053)
  trial 6: x=[0.90, 0.00] y=0.8321 (norm 1.000)
  trial 7: x=[0.90, 0.02] y=0.8319 (norm 0.737)
  trial 8: x=[0.93, 0.08] y=0.8317 (norm 0.158)
  trial 9: x=[0.79, 0.15] y=0.8316 (norm 0.053)
  trial 10: x=[0.99, 0.09] y=0.8316 (norm 0.105)
  trial 11: x=[0.97, 0.08] y=0.8316 (norm 0.105)
  trial 12: x=[0.79, 0.24] y=0.8316 (norm 0.053)
  trial 13: x=[0.85, 0.32] y=0.8316 (norm 0.000)
  trial 14: x=[0.85, 0.18] y=0.8316 (norm 0.053)
  trial 15: x=[0.87, 0.15] y=0.8316 (norm 0.053)
  trial 16: x=[0.48, 0.12] y=0.8317 (norm 0.158)
  trial 17: x=[0.90, 0.12] y=0.8316 (norm 0.105)
  trial 18: x=[0.88, 0.13] y=0.8316 (norm 0.105)
  trial 19: x=[0.97, 0.15] y=0.8316 (norm 0.053)
  trial 20: x=[0.94, 0.19] y=0.8316 (norm 0.053)
  trial 21: x=[0.74, 0.28] y=0.8316 (norm 0.053)
  trial 22: x=[0.94, 0.21] y=0.8316 (norm 0.053)
  trial 23: x=[0.83, 0.16] y=0.8316 (norm 0.053)
  trial 24: x=[0.67, 0.31] y=0.8316 (norm 0.053)
  trial 25: x=[0.62, 0.36] y=0.8316 (norm 0.053)
D03 (score 0.660; best possible normalized 1.000):
  init 1: x=[0.08, 0.00, 0.15, 0.96, 0.76, 0.00] y=0.5755 (norm 0.000)
  init 2: x=[0.08, 0.00, 0.61, 0.70, 0.52, 0.00] y=0.7574 (norm 0.660)
  init 3: x=[1.00, 0.00, 0.83, 0.75, 0.07, 0.00] y=0.7574 (norm 0.660)
  init 4: x=[0.17, 0.00, 0.98, 0.94, 0.17, 0.00] y=0.5755 (norm 0.000)
  init 5: x=[0.13, 0.00, 0.90, 0.95, 0.28, 0.00] y=0.5755 (norm 0.000)
  trial 1: x=[0.68, 0.00, 0.59, 0.93, 0.03, 0.00] y=0.5755 (norm 0.000)
  trial 2: x=[0.58, 0.00, 0.88, 0.57, 0.76, 0.00] y=0.7574 (norm 0.660)
  trial 3: x=[0.13, 0.00, 0.53, 0.92, 0.48, 0.00] y=0.5755 (norm 0.000)
  trial 4: x=[0.43, 0.00, 0.90, 0.78, 0.59, 0.00] y=0.7574 (norm 0.660)
  trial 5: x=[0.62, 0.00, 0.85, 0.95, 0.76, 0.00] y=0.5755 (norm 0.000)
  trial 6: x=[0.28, 0.00, 0.80, 0.80, 0.86, 0.00] y=0.7574 (norm 0.660)
  trial 7: x=[0.18, 0.00, 0.64, 0.98, 0.83, 0.00] y=0.5755 (norm 0.000)
  trial 8: x=[0.32, 0.00, 0.93, 0.92, 0.48, 0.00] y=0.5755 (norm 0.000)
  trial 9: x=[0.43, 0.00, 1.00, 0.85, 0.97, 0.00] y=0.7574 (norm 0.660)
  trial 10: x=[0.87, 0.00, 0.69, 0.84, 0.17, 0.00] y=0.7574 (norm 0.660)
  trial 11: x=[0.88, 0.00, 0.36, 0.93, 0.28, 0.00] y=0.5755 (norm 0.000)
  trial 12: x=[0.45, 0.00, 0.95, 0.96, 0.93, 0.00] y=0.5755 (norm 0.000)
  trial 13: x=[0.67, 0.00, 0.88, 0.80, 0.07, 0.00] y=0.7574 (norm 0.660)
  trial 14: x=[0.38, 0.00, 0.90, 0.72, 0.38, 0.00] y=0.7574 (norm 0.660)
  trial 15: x=[0.87, 0.00, 0.71, 0.96, 0.03, 0.00] y=0.5755 (norm 0.000)
  trial 16: x=[0.98, 0.00, 0.81, 0.83, 0.07, 0.00] y=0.7574 (norm 0.660)
  trial 17: x=[1.00, 0.00, 0.71, 0.98, 0.31, 0.00] y=0.5755 (norm 0.000)
  trial 18: x=[0.67, 0.00, 0.88, 0.99, 0.28, 0.00] y=0.5755 (norm 0.000)
  trial 19: x=[1.00, 0.00, 0.49, 0.91, 0.17, 0.00] y=0.7574 (norm 0.660)
  trial 20: x=[0.68, 0.00, 0.86, 0.97, 0.03, 0.00] y=0.5755 (norm 0.000)
  trial 21: x=[0.05, 0.00, 0.71, 0.53, 0.52, 0.00] y=0.7574 (norm 0.660)
  trial 22: x=[0.28, 0.00, 0.95, 0.53, 0.93, 0.00] y=0.7574 (norm 0.660)
  trial 23: x=[0.85, 0.00, 0.61, 0.82, 0.17, 0.00] y=0.7574 (norm 0.660)
  trial 24: x=[0.80, 0.00, 0.81, 0.79, 0.21, 0.00] y=0.7574 (norm 0.660)
  trial 25: x=[0.18, 0.00, 0.12, 0.48, 0.10, 0.00] y=0.7574 (norm 0.660)
