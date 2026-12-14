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
# Research strategy (G1)

Goal of each revision: raise the average anytime score on unseen tasks, not on the traces you were shown.

Context. The policy is a Gaussian-process surrogate (ARD Matern kernel, MAP length-scales from a bounded grid plus coordinate search, estimated constant mean, log-compressed low tail of scores) with log expected improvement. It replaced nearest-neighbour greedy and was written without being run. Treat its first development traces as the test it never had.

1. Verify before improving.
   - Check failures, max CPU per decision and signs of fallback behaviour first. If any exist, fixing them is the whole revision.
   - Compare per-task incumbent curves with the previous generation trial by trial (1, 3, 5, 10, 25), not only means. Note which tasks got worse and in which trial range.
   - If the last change was not promoted or regressed on many tasks, prefer simplifying or reverting the suspect part over adding machinery.

2. Read traces for mechanisms, not scores.
   - Ties and plateaus: does the policy keep sampling beside points that only equal the incumbent? Are warm-start scores all identical?
   - Scale: are the differences that matter tiny next to a low tail of failed runs?
   - Geometry: are picks stuck at corners of the space (over-exploration) or clustered in one neighbourhood (over-exploitation)? Is the best point on an edge?
   - Relevance: do a few columns explain the scores? Are there constant or one-hot columns?

3. One hypothesis, one coherent change. State the mechanism. Candidate directions; pick the one the evidence supports:
   a. Acquisition greediness for a short budget (early trials weigh most in the mean; late trials should exploit).
   b. Hyper-parameter robustness at very small sample sizes (prior strength; averaging a few plausible settings instead of one point estimate).
   c. Output transform (rank or tail compression) for skewed or discrete score distributions.
   d. A complementary surrogate only if traces show step-like responses the smooth model misses.
   Do not tune constants to the shown tasks; justify each constant by an argument that holds for any search space.

4. Write code that is right without being run (tools may be unavailable).
   - Bound work by construction: fixed evaluation counts, cost linear in pending rows, a cap on rows scored, no open-ended optimiser loops.
   - Keep a try/except fallback to a simpler rule, validate the returned index, sanitise non-finite inputs, handle zero variance, duplicates and constant columns.
   - Trace every array shape by hand; prefer few plain array operations to clever ones.
   - Same inputs and seed must give the same answer.

5. Make a checkable prediction: which tasks or trial ranges should move, by how much, and what result would refute the mechanism. In the next revision, score the previous prediction first and say what it taught.

=== CURRENT POLICY (policy.py) ===
"""Generation 1 search policy: Gaussian-process surrogate with log expected improvement.

Replaces the 1-nearest-neighbour greedy rule. That rule cannot tell two untried
configurations apart when their nearest tried neighbours tie (plateaus, identical
warm-start scores), so it keeps sampling beside points that merely equal the incumbent.

Mechanism
  * y transform: scores far below the median are log-compressed (relative to the
    median-to-best gap), then standardised. Order is preserved; failed runs no longer
    set the scale on which good configurations are compared.
  * Surrogate: ordinary-kriging GP (estimated constant mean, profiled signal variance),
    ARD Matern-5/2 kernel, small noise term.
  * Hyper-parameters: MAP estimate with a log-normal prior on each length-scale centred
    at 0.5*sqrt(d) (about the typical distance between two random points of the unit
    cube). Found by a fixed isotropic grid followed by a bounded coordinate search, so
    the work per decision is bounded by construction (no open-ended optimiser).
  * Acquisition: log expected improvement over the best observed score, evaluated on
    every pending row (cost linear in pending rows), tiny seeded tie-break.
  * If all observed scores are equal the model is uninformative and the rule reduces to
    picking the pending configuration with the largest posterior uncertainty
    (farthest from what was tried).
  * Any numerical failure falls back to the previous nearest-neighbour rule; the
    returned index is always validated.

Constants are set by argument, not tuned on the development tasks (see comments).
"""
import math

import numpy as np
from scipy.linalg import solve_triangular
from scipy.special import ndtr

SQRT5 = math.sqrt(5.0)
LOG_SQRT_2PI = 0.5 * math.log(2.0 * math.pi)
INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)

JITTER = 1e-6                       # numerical floor on the diagonal (correlation units)
ELL_CENTER = 0.5                    # prior median length-scale, in units of sqrt(d)
ELL_PRIOR_SD = 1.0                  # prior sd of log length-scale
ELL_HALF_RANGE = 3.0                # hard bounds: prior median * exp(+-3)
ISO_OFFSETS = (-1.8, -1.2, -0.6, 0.0, 0.6, 1.2, 1.8)   # isotropic grid (log units)
COORD_STEPS = (1.0, 1.0, 0.5)       # coordinate-search step per sweep (log units)
LOG_ETA_GRID = tuple(math.log(v) for v in (1e-5, 1e-3, 1e-2, 1e-1))  # noise / signal
LOG_ETA_CENTER = math.log(1e-3)
LOG_ETA_SD = 2.5
MAX_COORD_EVALS = 480               # hard cap on likelihood evaluations in the search
MAX_PENDING = 60000                 # rows scored per decision (seeded subsample above)
WINSOR = 2.0                        # compress scores below median - 2*(best - median)


def _transform_y(y):
    """Monotone, robust standardisation. Returns (ys, informative)."""
    y = np.array(y, dtype=float).ravel()
    ok = np.isfinite(y)
    if not ok.all():
        fill = float(y[ok].min()) if ok.any() else 0.0
        y = np.where(ok, y, fill)
    med = float(np.median(y))
    top = float(y.max())
    s = top - med
    if s > 1e-12 * max(1.0, abs(top)):
        lo = med - WINSOR * s
        below = y < lo
        if below.any():
            y = y.copy()
            y[below] = lo - s * np.log1p((lo - y[below]) / s)
    mean = float(y.mean())
    sd = float(y.std())
    if not (sd > 1e-12 * max(1.0, abs(mean))):
        return np.zeros_like(y), False
    ys = (y - mean) / sd
    if not np.all(np.isfinite(ys)):
        return np.zeros_like(y), False
    return ys, True


def _matern52(r2):
    r2 = np.maximum(r2, 0.0)
    a = SQRT5 * np.sqrt(r2)
    return (1.0 + a + (5.0 / 3.0) * r2) * np.exp(-a)


def _neg_log_post(D2, rhs, log_ell, log_eta, center):
    """Negative concentrated log marginal likelihood plus log-normal priors."""
    n = rhs.shape[0]
    w = np.exp(-2.0 * log_ell)
    K = _matern52((D2 @ w).reshape(n, n))
    K.flat[:: n + 1] += math.exp(log_eta) + JITTER
    try:
        L = np.linalg.cholesky(K)
    except np.linalg.LinAlgError:
        return np.inf
    A = solve_triangular(L, rhs, lower=True, check_finite=False)
    a = A[:, 0]
    b = A[:, 1]
    bb = float(b @ b)
    if not (bb > 0.0):
        return np.inf
    mu = float(b @ a) / bb
    res = a - mu * b
    s2 = max(float(res @ res) / n, 1e-10)
    val = 0.5 * n * math.log(s2) + float(np.log(np.diag(L)).sum())
    val += 0.5 * float((((log_ell - center) / ELL_PRIOR_SD) ** 2).sum())
    val += 0.5 * ((log_eta - LOG_ETA_CENTER) / LOG_ETA_SD) ** 2
    if not np.isfinite(val):
        return np.inf
    return float(val)


def _fit(Xo, ys, rng):
    """MAP length-scales (log) and noise ratio (log); bounded number of evaluations."""
    n, d = Xo.shape
    diff = Xo[:, None, :] - Xo[None, :, :]
    D2 = np.ascontiguousarray((diff * diff).reshape(n * n, d))
    rhs = np.column_stack([ys, np.ones(n)])
    center = math.log(ELL_CENTER * math.sqrt(d))
    lo = center - ELL_HALF_RANGE
    hi = center + ELL_HALF_RANGE

    best_val = np.inf
    best_ell = np.full(d, center)
    best_eta = LOG_ETA_GRID[1]
    for off in ISO_OFFSETS:
        ell = np.full(d, center + off)
        for le in LOG_ETA_GRID:
            v = _neg_log_post(D2, rhs, ell, le, center)
            if v < best_val:
                best_val, best_ell, best_eta = v, ell, le

    if np.isfinite(best_val):
        order = rng.permutation(d)
        evals = 0
        for step in COORD_STEPS:
            for j in order:
                if evals >= MAX_COORD_EVALS:
                    break
                cur = float(best_ell[j])
                for delta in (-step, step):
                    new = min(max(cur + delta, lo), hi)
                    if abs(new - cur) < 1e-9:
                        continue
                    cand = best_ell.copy()
                    cand[j] = new
                    v = _neg_log_post(D2, rhs, cand, best_eta, center)
                    evals += 1
                    if v < best_val - 1e-9:
                        best_val, best_ell = v, cand
        for le in LOG_ETA_GRID:
            v = _neg_log_post(D2, rhs, best_ell, le, center)
            if v < best_val - 1e-9:
                best_val, best_eta = v, le
    return best_ell, best_eta


def _posterior(Xo, ys, Xp, log_ell, log_eta):
    """Ordinary-kriging posterior mean and latent standard deviation at Xp."""
    n = Xo.shape[0]
    sw = np.exp(-log_ell)
    Xos = Xo * sw
    Xps = Xp * sw
    diff = Xos[:, None, :] - Xos[None, :, :]
    K = _matern52((diff * diff).sum(axis=2))
    K.flat[:: n + 1] += math.exp(log_eta) + JITTER
    L = np.linalg.cholesky(K)
    rhs = np.column_stack([ys, np.ones(n)])
    A = solve_triangular(L, rhs, lower=True, check_finite=False)
    a = A[:, 0]
    b = A[:, 1]
    bb = float(b @ b)
    mu = float(b @ a) / bb
    res = a - mu * b
    s2 = max(float(res @ res) / n, 1e-10)

    r2 = (Xps * Xps).sum(axis=1)[:, None] + (Xos * Xos).sum(axis=1)[None, :] \
        - 2.0 * (Xps @ Xos.T)
    Kpo = _matern52(r2)                                        # (m, n)
    V = solve_triangular(L, np.ascontiguousarray(Kpo.T), lower=True,
                         check_finite=False)                   # (n, m)
    mean = mu + res @ V                                        # (m,)
    q = (V * V).sum(axis=0)
    u = 1.0 - b @ V
    var = s2 * np.maximum(1.0 - q + (u * u) / bb, 1e-12)
    sd = np.sqrt(var)
    if not (np.all(np.isfinite(mean)) and np.all(np.isfinite(sd))):
        raise FloatingPointError("non-finite posterior")
    return mean, sd


def _log_ei(mean, sd, best):
    """log of expected improvement, stable for very negative z."""
    z = (mean - best) / sd
    out = np.empty_like(z)
    hi = z > -6.0
    zh = z[hi]
    h = INV_SQRT_2PI * np.exp(-0.5 * zh * zh) + zh * ndtr(zh)
    out[hi] = np.log(np.maximum(h, 1e-300))
    lo = ~hi
    z2 = z[lo] * z[lo]
    out[lo] = -0.5 * z2 - LOG_SQRT_2PI - np.log(z2) \
        + np.log1p(-3.0 / z2 + 15.0 / (z2 * z2))
    return out + np.log(sd)


def _gp_suggest(Xo, y, Xp, rng):
    m = Xp.shape[0]
    Xo = np.nan_to_num(Xo, nan=0.5, posinf=1.0, neginf=0.0)
    Xp = np.nan_to_num(Xp, nan=0.5, posinf=1.0, neginf=0.0)

    cand = None
    if m > MAX_PENDING:
        cand = np.sort(rng.choice(m, size=MAX_PENDING, replace=False))
        Xp = Xp[cand]

    lo = np.minimum(Xo.min(axis=0), Xp.min(axis=0))
    hi = np.maximum(Xo.max(axis=0), Xp.max(axis=0))
    keep = (hi - lo) > 1e-12
    if not keep.any():
        return int(rng.integers(m))
    Xo = np.ascontiguousarray(Xo[:, keep])
    Xp = np.ascontiguousarray(Xp[:, keep])
    d = Xo.shape[1]

    ys, informative = _transform_y(y)
    if informative:
        log_ell, log_eta = _fit(Xo, ys, rng)
    else:
        log_ell = np.full(d, math.log(ELL_CENTER * math.sqrt(d)))
        log_eta = LOG_ETA_GRID[1]

    mean, sd = _posterior(Xo, ys, Xp, log_ell, log_eta)
    acq = _log_ei(mean, sd, float(ys.max()))
    acq = np.where(np.isfinite(acq), acq, -np.inf)
    acq = acq + 1e-9 * rng.random(acq.shape[0])               # deterministic tie-break
    j = int(np.argmax(acq))
    if cand is not None:
        j = int(cand[j])
    return j


def _nn_fallback(Xo, y, Xp, rng):
    """Previous generation's rule (without random exploration)."""
    Xo = np.nan_to_num(Xo, nan=0.5, posinf=1.0, neginf=0.0)
    Xp = np.nan_to_num(Xp, nan=0.5, posinf=1.0, neginf=0.0)
    y = np.nan_to_num(y, nan=-1e300, posinf=1e300, neginf=-1e300)
    d2 = (Xp * Xp).sum(axis=1)[:, None] + (Xo * Xo).sum(axis=1)[None, :] \
        - 2.0 * (Xp @ Xo.T)
    pred = y[np.argmin(d2, axis=1)]
    pred = pred + 1e-12 * rng.random(pred.shape[0])
    return int(np.argmax(pred))


def suggest(X_observed, y_observed, X_pending, seed):
    try:
        s = int(seed) % (2 ** 32)
    except Exception:
        s = 0
    Xp = np.asarray(X_pending, dtype=float)
    m = int(Xp.shape[0])
    if m <= 1:
        return 0
    Xp = Xp.reshape(m, -1)
    y = np.asarray(y_observed, dtype=float).ravel()
    Xo = np.asarray(X_observed, dtype=float).reshape(y.shape[0], -1)

    try:
        with np.errstate(all="ignore"):
            idx = _gp_suggest(Xo, y, Xp, np.random.default_rng(s))
        if 0 <= idx < m:
            return int(idx)
    except Exception:
        pass
    try:
        with np.errstate(all="ignore"):
            idx = _nn_fallback(Xo, y, Xp, np.random.default_rng(s))
        if 0 <= idx < m:
            return int(idx)
    except Exception:
        pass
    return 0

DEVELOPMENT EVIDENCE (dev tasks only; these tasks are never used for selection or test)
Current policy: mean dev score 0.9399 over 12 tasks x 3 starts. Policy failures: 0 episodes. CPU/decision mean 0.004s, max 0.011s.
Branch history: G1 promoted; G2 rejected
Previous attempts in this line of work (what was tried, in the proposer's own words):
  G1 promoted (dev 0.9399): Failure: 1-nearest-neighbour greedy cannot rank untried configurations when their nearest tried neighbours tie. On the lowest dev task it spent 25 trials inside a plateau whose points only equal the incumbent (0.660 flat through trial 15). On the second lowest, all five warm-start scores were identical, so its picks were effectively random (0.281 after trial 1, 0.438 after 10). Two other tasks sta
  G2 rejected (dev 0.9435): Failure: input geometry. Both lowest dev traces contain heavy-tailed columns under min-max scaling. In D08, three of five random warm-start rows print 0.00 in feature 2, and rows that print identically ([0.98, 0.00], [0.01, 0.00]) score anywhere from the failure level to the best. The variation that decides the outcome lies below the shortest length-scale the model may use, so it cannot separate t
Previous attempt: rejected. valid but did not beat the current policy on held-out selection tasks
  Its dev score was 0.9435; policy failures 0.

Per task (alias | n configs | d features | mean score | incumbent after trials 1,3,5,10,15,20,25,... averaged over starts | failures):
D01 | n=296 | d=3 | 0.979 | 0.857 0.920 0.967 0.992 1.000 1.000 1.000 | 0
D02 | n=9874 | d=8 | 0.859 | 0.769 0.819 0.819 0.870 0.880 0.880 0.894 | 0
D03 | n=5971 | d=6 | 0.907 | 0.741 0.808 0.821 0.883 0.887 1.000 1.000 | 0
D04 | n=970 | d=6 | 0.971 | 0.910 0.910 0.910 0.970 1.000 1.000 1.000 | 0
D05 | n=99 | d=2 | 0.938 | 0.333 0.719 1.000 1.000 1.000 1.000 1.000 | 0
D06 | n=112 | d=8 | 0.999 | 0.972 1.000 1.000 1.000 1.000 1.000 1.000 | 0
D07 | n=8793 | d=10 | 0.976 | 0.814 0.944 0.970 0.972 0.994 0.994 0.995 | 0
D08 | n=483 | d=2 | 0.854 | 0.667 0.667 0.667 0.676 1.000 1.000 1.000 | 0
D09 | n=2618 | d=18 | 0.993 | 0.982 0.988 0.988 0.995 0.997 0.997 0.997 | 0
D10 | n=1979 | d=10 | 0.991 | 0.982 0.982 0.988 0.990 0.994 0.997 0.997 | 0
D11 | n=200 | d=9 | 0.821 | 0.821 0.821 0.821 0.821 0.821 0.821 0.821 | 0
D12 | n=672 | d=9 | 0.991 | 0.964 0.972 0.981 0.995 0.997 0.998 0.998 | 0

Failures of the current policy (first 3):
  none

Example traces (first start of the two lowest-scoring dev tasks). Each step: trial, chosen config (first 6 features), recorded score.
D11 (score 0.821; best possible normalized 1.000):
  init 1: x=[0.32, 0.00, 0.00, 0.28, 0.13, 1.00] y=0.705 (norm 0.571)
  init 2: x=[0.85, 0.00, 0.00, 0.37, 0.81, 1.00] y=0.7084 (norm 0.643)
  init 3: x=[0.74, 0.00, 0.01, 0.35, 0.10, 0.00] y=0.7153 (norm 0.786)
  init 4: x=[0.20, 0.00, 0.00, 0.23, 0.86, 1.00] y=0.717 (norm 0.821)
  init 5: x=[0.62, 0.00, 0.01, 0.10, 0.88, 1.00] y=0.6775 (norm 0.000)
  trial 1: x=[0.03, 0.00, 0.00, 0.27, 0.43, 1.00] y=0.6895 (norm 0.250)
  trial 2: x=[0.90, 0.00, 0.00, 0.27, 0.04, 0.00] y=0.7118 (norm 0.714)
  trial 3: x=[0.89, 0.00, 0.00, 0.28, 0.17, 0.00] y=0.7067 (norm 0.607)
  trial 4: x=[0.73, 0.00, 0.00, 0.59, 0.12, 0.00] y=0.7136 (norm 0.750)
  trial 5: x=[0.20, 0.00, 0.00, 0.39, 0.99, 0.00] y=0.6964 (norm 0.393)
  trial 6: x=[0.21, 0.00, 0.00, 0.25, 0.99, 1.00] y=0.6878 (norm 0.214)
  trial 7: x=[0.74, 0.00, 0.00, 0.31, 0.94, 0.00] y=0.6964 (norm 0.393)
  trial 8: x=[0.90, 0.00, 0.01, 0.45, 0.08, 1.00] y=0.7136 (norm 0.750)
  trial 9: x=[0.75, 0.00, 0.00, 0.37, 0.07, 1.00] y=0.7118 (norm 0.714)
  trial 10: x=[0.56, 0.00, 0.00, 0.26, 0.02, 0.00] y=0.705 (norm 0.571)
  trial 11: x=[0.29, 0.00, 0.00, 0.41, 0.78, 1.00] y=0.693 (norm 0.321)
  trial 12: x=[0.00, 1.00, 0.00, 0.34, 0.20, 1.00] y=0.7101 (norm 0.679)
  trial 13: x=[0.26, 0.00, 0.00, 0.54, 0.01, 0.00] y=0.7136 (norm 0.750)
  trial 14: x=[0.12, 0.00, 0.00, 0.59, 0.08, 0.00] y=0.7136 (norm 0.750)
  trial 15: x=[0.85, 0.00, 0.00, 0.23, 0.03, 0.00] y=0.7101 (norm 0.679)
  trial 16: x=[0.90, 0.00, 0.00, 0.42, 0.08, 1.00] y=0.7136 (norm 0.750)
  trial 17: x=[0.88, 0.00, 0.00, 0.52, 0.04, 1.00] y=0.7136 (norm 0.750)
  trial 18: x=[0.67, 0.00, 0.00, 0.57, 0.14, 0.00] y=0.7136 (norm 0.750)
  trial 19: x=[0.79, 0.00, 0.00, 0.58, 0.23, 0.00] y=0.7136 (norm 0.750)
  trial 20: x=[0.57, 0.00, 0.00, 0.37, 0.02, 1.00] y=0.7136 (norm 0.750)
  trial 21: x=[0.01, 0.00, 0.00, 0.59, 0.24, 0.00] y=0.7136 (norm 0.750)
  trial 22: x=[0.24, 0.00, 0.00, 0.41, 0.01, 0.00] y=0.7136 (norm 0.750)
  trial 23: x=[0.03, 0.00, 0.00, 0.10, 0.07, 1.00] y=0.7118 (norm 0.714)
  trial 24: x=[0.16, 0.00, 0.00, 0.31, 0.05, 0.00] y=0.7118 (norm 0.714)
  trial 25: x=[0.22, 0.00, 0.00, 0.35, 0.11, 1.00] y=0.7118 (norm 0.714)
D08 (score 1.000; best possible normalized 1.000):
  init 1: x=[0.01, 0.15] y=0.6533 (norm 0.000)
  init 2: x=[0.94, 0.00] y=1 (norm 1.000)
  init 3: x=[0.75, 0.00] y=0.6533 (norm 0.000)
  init 4: x=[0.76, 0.03] y=0.6533 (norm 0.000)
  init 5: x=[0.64, 0.00] y=0.6533 (norm 0.000)
  trial 1: x=[0.99, 0.00] y=0.6625 (norm 0.027)
  trial 2: x=[0.27, 0.95] y=0.6533 (norm 0.000)
  trial 3: x=[0.90, 0.62] y=0.6533 (norm 0.000)
  trial 4: x=[0.00, 0.00] y=0.6533 (norm 0.000)
  trial 5: x=[0.09, 0.80] y=0.6533 (norm 0.000)
  trial 6: x=[0.99, 0.45] y=0.6533 (norm 0.000)
  trial 7: x=[0.61, 0.85] y=0.6533 (norm 0.000)
  trial 8: x=[0.99, 0.00] y=0.6533 (norm 0.000)
  trial 9: x=[0.00, 0.00] y=0.866 (norm 0.614)
  trial 10: x=[0.00, 0.45] y=0.6533 (norm 0.000)
  trial 11: x=[0.00, 0.00] y=0.9995 (norm 0.999)
  trial 12: x=[0.01, 0.00] y=0.9995 (norm 0.999)
  trial 13: x=[0.01, 0.00] y=0.7568 (norm 0.299)
  trial 14: x=[0.01, 0.00] y=0.6533 (norm 0.000)
  trial 15: x=[0.01, 0.36] y=0.6533 (norm 0.000)
  trial 16: x=[0.01, 0.01] y=0.6533 (norm 0.000)
  trial 17: x=[0.98, 0.00] y=1 (norm 1.000)
  trial 18: x=[0.98, 0.00] y=0.6533 (norm 0.000)
  trial 19: x=[0.22, 0.87] y=0.6533 (norm 0.000)
  trial 20: x=[0.99, 0.34] y=0.6533 (norm 0.000)
  trial 21: x=[0.98, 0.00] y=1 (norm 1.000)
  trial 22: x=[0.98, 0.00] y=1 (norm 1.000)
  trial 23: x=[0.98, 0.00] y=0.6533 (norm 0.000)
  trial 24: x=[0.03, 0.00] y=0.999 (norm 0.997)
  trial 25: x=[0.02, 0.00] y=0.6533 (norm 0.000)
