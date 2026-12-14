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
<complete Python source, at most 20000 characters>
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
# Research strategy (G1)

Goal: raise the mean anytime score on unseen tasks, not on the traces shown.

1. Diagnose before editing.
   - Locate losses by trial range: early (first picks after the warm start), middle, or late (stalls).
   - Check the score distribution of each weak task. Look for repeated or quantized values, plateaus, tiny differences, outliers, and an all-equal warm start. A surrogate that cannot break ties or express uncertainty behaves randomly inside explored basins. Check this first.
   - Check columns that are constant among observed rows but vary among pending rows. These are untried regions or categories, and the policy should be able to reach them.
   - Separate failures (crash, timeout, invalid index) from weak choices. Read per-task scores, not only the mean. Help-few/hurt-many is overfitting.

2. One hypothesis, one coherent change.
   - State the mechanism: why does this pick good configurations earlier?
   - Prefer general mechanisms: calibrated uncertainty, rank or scale-free score transforms, exploration that decays with evidence, and robust handling of ties, duplicates and one-hot columns.
   - Express constants in scale-free units (for example, relative to sqrt of the number of varying columns) and justify them a priori. Never tune them to the shown tasks.
   - When the current policy is already a model-based optimizer, consider small, testable refinements before rewrites. Examples: per-dimension lengthscales only once enough points exist, the incumbent definition, and the trade-off between late exploitation and early exploration.

3. Safety when you cannot run code.
   - Write simple, defensive code. Sanitize inputs (NaN, shapes, m=1) and wrap model fitting in try/except with a cheap fallback, ending in a valid seeded index.
   - Keep cost linear in pending rows, chunk large matrices, and avoid slow imports.
   - Keep it deterministic given the seed.

4. Checkable prediction.
   - Name the tasks or trial ranges that should move, by roughly how much, and the result that would falsify the idea.

5. Edit these instructions only where evidence shows the process failed. Keep them general, short and free of task facts.

=== CURRENT POLICY (policy.py) ===
"""Generation 1 search policy: Gaussian-process expected improvement on rank-transformed scores.

Failure addressed: the 1-nearest-neighbour greedy surrogate has no notion of uncertainty
and no way to break ties. On tasks whose recorded scores are quantized or form plateaus,
many pending configurations share the best prediction. The pick is then effectively
random inside already-explored basins. The same happens when every warm-start score is
equal, where all predictions are tied.

Mechanism of this revision:
  * Scores are replaced by normal scores of their average ranks (a copula transform). This
    makes the surrogate invariant to the raw scale and robust to outliers, tiny score
    differences and repeated values.
  * An isotropic Matern-5/2 GP is fitted by maximum marginal likelihood over a fixed grid.
    The lengthscale is expressed relative to sqrt(number of varying columns), so it carries
    no task-specific constant. A weak log-normal prior is placed on the lengthscale, and a
    small noise grid lets plateaus and ties be explained as noise.
  * Expected improvement trades off the predicted mean against posterior uncertainty.
    Unexplored regions, including columns or one-hot categories never seen in the observed
    set, get high variance and so get visited.
  * If all observed scores are equal, there is no ordering information. The policy then picks
    the pending configuration farthest from everything tried (space filling).
  * Every numerical path is guarded. On any exception it falls back to 1-NN greedy, then to
    a seeded random index, so the episode never ends on an error.
Cost is O(m*k*d + m*k^2) per decision, computed in chunks. k <= 30, so it stays linear in m.
"""
import numpy as np
from scipy.linalg import cholesky, solve_triangular
from scipy.special import ndtr, ndtri

# Fixed, generic constants (chosen a priori, not tuned to any task):
LS_GRID_REL = np.exp(np.linspace(np.log(0.03), np.log(2.0), 14))  # x sqrt(d_eff)
NOISE_GRID = (1e-4, 1e-2, 1e-1)   # noise variance relative to unit signal variance
LS_PRIOR_CENTER = 0.3             # prior median lengthscale, units of sqrt(d_eff)
LS_PRIOR_SD = 1.5                 # prior sd of log lengthscale (weak)
JITTER = 1e-8
CHUNK = 4096
_INV_SQRT_2PI = 1.0 / np.sqrt(2.0 * np.pi)


def _sqdist(A, B):
    d2 = (A * A).sum(1)[:, None] + (B * B).sum(1)[None, :] - 2.0 * (A @ B.T)
    return np.maximum(d2, 0.0)


def _matern52(d2, ls):
    r = np.sqrt(d2) / ls
    s5r = np.sqrt(5.0) * r
    return (1.0 + s5r + (5.0 / 3.0) * r * r) * np.exp(-s5r)


def _avg_rank(y):
    n = len(y)
    order = np.argsort(y, kind="mergesort")
    ys = y[order]
    ranks = np.empty(n, dtype=float)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and ys[j + 1] == ys[i]:
            j += 1
        ranks[order[i:j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    return ranks


def _copula(y):
    n = len(y)
    u = (_avg_rank(y) - 0.5) / n
    z = ndtri(u)
    sd = z.std()
    if not np.isfinite(sd) or sd <= 1e-12:
        return None
    return (z - z.mean()) / sd


def _fit(Xo, z, d_eff):
    k = Xo.shape[0]
    D2 = _sqdist(Xo, Xo)
    scale = np.sqrt(float(max(d_eff, 1)))
    eye = np.eye(k)
    best = None
    for rel in LS_GRID_REL:
        ls = rel * scale
        K0 = _matern52(D2, ls)
        prior = -0.5 * (np.log(rel / LS_PRIOR_CENTER) / LS_PRIOR_SD) ** 2
        for nz in NOISE_GRID:
            K = K0 + (nz + JITTER) * eye
            try:
                L = cholesky(K, lower=True)
            except Exception:
                continue
            a = solve_triangular(L, z, lower=True)
            ll = -0.5 * float(a @ a) - float(np.log(np.diag(L)).sum()) + prior
            if not np.isfinite(ll):
                continue
            if best is None or ll > best[0]:
                best = (ll, ls, nz, L)
    return best


def _min_sqdist(Xp, Xo):
    m = Xp.shape[0]
    out = np.empty(m)
    for s in range(0, m, CHUNK):
        out[s:s + CHUNK] = _sqdist(Xp[s:s + CHUNK], Xo).min(1)
    return out


def _gp_ei(Xo, y, Xp, rng):
    m = Xp.shape[0]
    tie = 1e-12 * rng.random(m)
    z = _copula(y) if np.ptp(y) > 0 else None
    if z is None:
        # No ordering information yet: go where nothing has been tried.
        return int(np.argmax(_min_sqdist(Xp, Xo) + tie))
    rng_cols = np.maximum(Xp.max(0), Xo.max(0)) - np.minimum(Xp.min(0), Xo.min(0))
    d_eff = int((rng_cols > 1e-12).sum())
    fit = _fit(Xo, z, d_eff)
    if fit is None:
        raise RuntimeError("GP fit failed")
    _, ls, _, L = fit
    alpha = solve_triangular(L.T, solve_triangular(L, z, lower=True), lower=False)
    fbest = float(z.max())
    ei = np.empty(m)
    ucb = np.empty(m)
    for s in range(0, m, CHUNK):
        Ks = _matern52(_sqdist(Xp[s:s + CHUNK], Xo), ls)
        mu = Ks @ alpha
        v = solve_triangular(L, Ks.T, lower=True)
        var = np.maximum(1.0 - (v * v).sum(0), 1e-12)
        sd = np.sqrt(var)
        imp = mu - fbest
        zz = imp / sd
        ei[s:s + CHUNK] = imp * ndtr(zz) + sd * _INV_SQRT_2PI * np.exp(-0.5 * zz * zz)
        ucb[s:s + CHUNK] = mu + 2.0 * sd
    if np.all(np.isfinite(ei)) and ei.max() > 0.0:
        return int(np.argmax(ei + tie * max(float(ei.max()), 1e-300)))
    ucb = np.where(np.isfinite(ucb), ucb, -np.inf)
    return int(np.argmax(ucb + tie))


def _nn(Xo, y, Xp, rng):
    m = Xp.shape[0]
    best = np.empty(m)
    for s in range(0, m, CHUNK):
        best[s:s + CHUNK] = y[np.argmin(_sqdist(Xp[s:s + CHUNK], Xo), axis=1)]
    return int(np.argmax(best + 1e-12 * rng.random(m)))


def _valid(i, m):
    return isinstance(i, int) and 0 <= i < m


def suggest(X_observed, y_observed, X_pending, seed):
    Xp = np.asarray(X_pending, dtype=float)
    m = int(Xp.shape[0])
    if m <= 1:
        return 0
    rng = np.random.default_rng(seed)
    try:
        Xp = Xp.reshape(m, -1)
        Xp = np.nan_to_num(Xp, nan=0.5, posinf=1.0, neginf=0.0)
        y = np.asarray(y_observed, dtype=float).ravel()
        Xo = np.asarray(X_observed, dtype=float).reshape(len(y), -1)
        Xo = np.nan_to_num(Xo, nan=0.5, posinf=1.0, neginf=0.0)
        fin = np.isfinite(y)
        if not fin.all():
            y = np.where(fin, y, y[fin].min() if fin.any() else 0.0)
    except Exception:
        return int(np.random.default_rng(seed).integers(m))
    try:
        i = _gp_ei(Xo, y, Xp, np.random.default_rng(seed))
        if _valid(i, m):
            return i
    except Exception:
        pass
    try:
        i = _nn(Xo, y, Xp, np.random.default_rng(seed))
        if _valid(i, m):
            return i
    except Exception:
        pass
    return int(rng.integers(m))

DEVELOPMENT EVIDENCE (dev tasks only; these tasks are never used for selection or test)
Current policy: mean dev score 0.9283 over 12 tasks x 3 starts. Policy failures: 0 episodes. CPU/decision mean 0.002s, max 0.006s.
Branch history: G1 promoted; G2 rejected; G3 rejected
Previous attempts in this line of work (what was tried, in the proposer's own words):
  G1 promoted (dev 0.9283): Failure: the 1-NN greedy surrogate has no uncertainty and cannot break ties. On D03 the scores take two values, and the policy kept resampling configurations next to 0.7574 points, finding the same value 13 times. Its incumbent stayed at 0.660 from trial 1 to trial 15. On D05 all five warm-start scores were identical, so every prediction tied and early picks were random (incumbent 0.28 at trial 1,
  G2 rejected (dev 0.9314): Failure: G1 claimed to fix repeated resampling, but the symptom persists. In the D11 trace, 10 of 25 picks returned exactly 0.7136. Those picks slid along two columns (feature 0 roughly 0.01 to 0.89, feature 4 roughly 0.19 to 0.95) while the score stayed fixed. The isotropic kernel must treat any column that varies as relevant. So a known plateau that extends along an irrelevant column keeps a mea
  G3 rejected (dev 0.9397): Failure: G1's GP-EI keeps exploiting basins and plateaus after they stop paying off. In the D11 trace, 10 of 25 picks returned the same value, 0.7136, which is below the incumbent, and best-so-far never moved. D04 (flat to trial 10), D08 (flat to trial 10) and D03 (flat early) show the same long flat stretches before a late jump. Ties and plateaus inflate the fitted lengthscale and shrink uncertai
Previous attempt: rejected. valid but did not beat the current policy on held-out selection tasks
  Its dev score was 0.9397; policy failures 0.

Per task (alias | n configs | d features | mean score | incumbent after trials 1,3,5,10,15,20,25,... averaged over starts | failures):
D01 | n=296 | d=3 | 0.975 | 0.823 0.907 0.944 1.000 1.000 1.000 1.000 | 0
D02 | n=9874 | d=8 | 0.839 | 0.782 0.810 0.833 0.838 0.838 0.843 0.866 | 0
D03 | n=5971 | d=6 | 0.845 | 0.660 0.660 0.697 0.816 0.875 0.988 1.000 | 0
D04 | n=970 | d=6 | 0.951 | 0.910 0.910 0.910 0.910 0.989 0.989 0.996 | 0
D05 | n=99 | d=2 | 0.933 | 0.333 0.667 1.000 1.000 1.000 1.000 1.000 | 0
D06 | n=112 | d=8 | 1.000 | 1.000 1.000 1.000 1.000 1.000 1.000 1.000 | 0
D07 | n=8793 | d=10 | 0.933 | 0.816 0.816 0.884 0.961 0.975 0.975 0.977 | 0
D08 | n=483 | d=2 | 0.853 | 0.667 0.667 0.667 0.667 1.000 1.000 1.000 | 0
D09 | n=2618 | d=18 | 0.994 | 0.982 0.994 0.995 0.995 0.995 0.995 0.995 | 0
D10 | n=1979 | d=10 | 0.991 | 0.982 0.984 0.984 0.991 0.992 0.995 0.995 | 0
D11 | n=200 | d=9 | 0.832 | 0.821 0.821 0.821 0.833 0.833 0.833 0.857 | 0
D12 | n=672 | d=9 | 0.993 | 0.970 0.982 0.992 0.996 0.996 0.997 0.997 | 0

Failures of the current policy (first 3):
  none

Example traces (first start of the two lowest-scoring dev tasks). Each step: trial, chosen config (first 6 features), recorded score.
D11 (score 0.821; best possible normalized 1.000):
  init 1: x=[0.32, 0.00, 0.00, 0.28, 0.13, 1.00] y=0.705 (norm 0.571)
  init 2: x=[0.85, 0.00, 0.00, 0.37, 0.81, 1.00] y=0.7084 (norm 0.643)
  init 3: x=[0.74, 0.00, 0.01, 0.35, 0.10, 0.00] y=0.7153 (norm 0.786)
  init 4: x=[0.20, 0.00, 0.00, 0.23, 0.86, 1.00] y=0.717 (norm 0.821)
  init 5: x=[0.62, 0.00, 0.01, 0.10, 0.88, 1.00] y=0.6775 (norm 0.000)
  trial 1: x=[0.14, 0.00, 0.00, 0.10, 0.93, 1.00] y=0.6913 (norm 0.286)
  trial 2: x=[0.39, 0.00, 0.01, 0.30, 0.87, 1.00] y=0.6827 (norm 0.107)
  trial 3: x=[0.89, 0.00, 0.00, 0.28, 0.17, 0.00] y=0.7067 (norm 0.607)
  trial 4: x=[0.10, 0.00, 0.00, 0.38, 0.68, 1.00] y=0.6998 (norm 0.464)
  trial 5: x=[0.79, 0.00, 0.00, 0.32, 0.10, 0.00] y=0.7015 (norm 0.500)
  trial 6: x=[0.89, 0.00, 0.00, 0.26, 0.75, 1.00] y=0.6998 (norm 0.464)
  trial 7: x=[0.81, 0.00, 0.00, 0.44, 0.91, 1.00] y=0.6964 (norm 0.393)
  trial 8: x=[0.58, 0.00, 0.00, 0.46, 0.20, 0.00] y=0.7136 (norm 0.750)
  trial 9: x=[0.56, 0.00, 0.00, 0.26, 0.02, 0.00] y=0.705 (norm 0.571)
  trial 10: x=[0.72, 0.00, 0.01, 0.28, 0.33, 0.00] y=0.7033 (norm 0.536)
  trial 11: x=[0.79, 0.00, 0.00, 0.58, 0.23, 0.00] y=0.7136 (norm 0.750)
  trial 12: x=[1.00, 0.00, 0.00, 0.32, 0.30, 0.00] y=0.6964 (norm 0.393)
  trial 13: x=[0.36, 0.00, 0.00, 0.53, 0.32, 0.00] y=0.7136 (norm 0.750)
  trial 14: x=[0.20, 0.00, 0.01, 0.50, 0.19, 0.00] y=0.7136 (norm 0.750)
  trial 15: x=[0.09, 0.00, 0.00, 0.53, 0.24, 0.00] y=0.7136 (norm 0.750)
  trial 16: x=[0.01, 0.00, 0.00, 0.59, 0.24, 0.00] y=0.7136 (norm 0.750)
  trial 17: x=[0.45, 0.00, 0.00, 0.49, 0.51, 0.00] y=0.7136 (norm 0.750)
  trial 18: x=[0.39, 0.00, 0.00, 0.26, 0.52, 0.00] y=0.6895 (norm 0.250)
  trial 19: x=[0.56, 0.00, 0.00, 0.47, 0.76, 0.00] y=0.7084 (norm 0.643)
  trial 20: x=[0.74, 0.00, 0.00, 0.56, 0.65, 0.00] y=0.7136 (norm 0.750)
  trial 21: x=[0.89, 0.00, 0.00, 0.57, 0.71, 0.00] y=0.7136 (norm 0.750)
  trial 22: x=[0.91, 0.00, 0.00, 0.47, 0.64, 0.00] y=0.7101 (norm 0.679)
  trial 23: x=[0.85, 0.00, 0.00, 0.56, 0.81, 0.00] y=0.7136 (norm 0.750)
  trial 24: x=[0.82, 0.00, 0.00, 0.50, 0.95, 0.00] y=0.7033 (norm 0.536)
  trial 25: x=[0.06, 0.00, 0.01, 0.52, 0.99, 1.00] y=0.693 (norm 0.321)
D02 (score 0.819; best possible normalized 1.000):
  init 1: x=[0.05, 0.25, 0.00, 0.00, 1.00, 1.00] y=0.731 (norm 0.486)
  init 2: x=[0.23, 0.39, 0.00, 0.00, 1.00, 1.00] y=0.753 (norm 0.792)
  init 3: x=[0.46, 0.00, 1.00, 0.80, 0.00, 0.00] y=0.71 (norm 0.194)
  init 4: x=[0.38, 0.00, 1.00, 0.40, 0.00, 0.00] y=0.734 (norm 0.528)
  init 5: x=[0.57, 0.00, 1.00, 1.00, 0.00, 0.00] y=0.709 (norm 0.181)
  trial 1: x=[0.37, 0.51, 0.00, 0.00, 1.00, 1.00] y=0.718 (norm 0.306)
  trial 2: x=[0.15, 0.43, 0.00, 0.00, 1.00, 1.00] y=0.748 (norm 0.722)
  trial 3: x=[0.26, 0.31, 0.00, 0.00, 1.00, 1.00] y=0.748 (norm 0.722)
  trial 4: x=[0.24, 0.41, 0.00, 0.00, 1.00, 1.00] y=0.752 (norm 0.778)
  trial 5: x=[0.99, 0.00, 1.00, 0.00, 1.00, 0.00] y=0.743 (norm 0.653)
  trial 6: x=[0.20, 0.35, 0.00, 0.00, 1.00, 1.00] y=0.754 (norm 0.806)
  trial 7: x=[0.17, 0.31, 0.00, 0.00, 1.00, 1.00] y=0.744 (norm 0.667)
  trial 8: x=[0.19, 0.37, 0.00, 0.00, 1.00, 1.00] y=0.75 (norm 0.750)
  trial 9: x=[0.99, 0.00, 1.00, 0.00, 1.00, 0.00] y=0.732 (norm 0.500)
  trial 10: x=[0.00, 0.00, 1.00, 0.00, 1.00, 0.00] y=0.746 (norm 0.694)
  trial 11: x=[0.20, 0.00, 1.00, 0.00, 1.00, 0.00] y=0.742 (norm 0.639)
  trial 12: x=[0.00, 0.00, 1.00, 0.00, 1.00, 0.00] y=0.712 (norm 0.222)
  trial 13: x=[1.00, 0.99, 0.00, 0.00, 1.00, 1.00] y=0.7 (norm 0.056)
  trial 14: x=[0.66, 0.00, 1.00, 0.00, 1.00, 0.00] y=0.747 (norm 0.708)
  trial 15: x=[0.47, 0.00, 1.00, 0.00, 1.00, 0.00] y=0.745 (norm 0.681)
  trial 16: x=[0.99, 0.16, 0.00, 0.00, 1.00, 1.00] y=0.751 (norm 0.764)
  trial 17: x=[0.88, 0.17, 0.00, 0.00, 1.00, 1.00] y=0.755 (norm 0.819)
  trial 18: x=[0.81, 0.18, 0.00, 0.00, 1.00, 1.00] y=0.755 (norm 0.819)
  trial 19: x=[0.85, 0.25, 0.00, 0.00, 1.00, 1.00] y=0.754 (norm 0.806)
  trial 20: x=[0.81, 0.15, 0.00, 0.00, 1.00, 1.00] y=0.754 (norm 0.806)
  trial 21: x=[0.69, 0.23, 0.00, 0.00, 1.00, 1.00] y=0.759 (norm 0.875)
  trial 22: x=[0.60, 0.17, 0.00, 0.00, 1.00, 1.00] y=0.748 (norm 0.722)
  trial 23: x=[0.70, 0.30, 0.00, 0.00, 1.00, 1.00] y=0.753 (norm 0.792)
  trial 24: x=[0.73, 0.21, 0.00, 0.00, 1.00, 1.00] y=0.758 (norm 0.861)
  trial 25: x=[0.70, 0.19, 0.00, 0.00, 1.00, 1.00] y=0.76 (norm 0.889)
