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
# Research strategy (G2)

Goal of each revision: raise the average anytime score on unseen tasks, not on the traces you were shown.

0. Read the fixed rules first.
   - Note which tools are allowed. If you cannot execute code, only make changes you can verify by reading: well-understood components, maths written out, array shapes checked line by line, every loop and optimizer capped.
   - Wrap each new component so its failure restores the previous behaviour, and keep a fallback chain that always returns a valid index.
   - Say plainly in the rationale what was not executed.

1. Diagnose before editing.
   - Find where ground is lost: early trials, late stalls, task shapes (pool size, dimension, flat vs peaked scores).
   - Scores: constant warm start, ties, discrete score levels, tiny ranges, low outliers, repeated picks beside tried points.
   - Inputs: read the printed feature columns too. Look for columns stuck near one end, few-level or binary columns, constant columns, and near-identical printed rows with different scores. Ask what the surrogate's distance sees in each case: variation the model cannot resolve shows up as noise and as long runs on a plateau below the incumbent.
   - Traces are truncated and rounded. State which hypotheses they cannot separate.
   - Separate failures (crash, timeout, invalid index) from weak choices; fix failures first.
   - Use per-task scores, not only the mean. Helping a few tasks a lot while hurting many a little is usually overfit.

2. One hypothesis, one coherent change.
   - State the mechanism: why should this find good configurations earlier?
   - When the evidence cannot separate hypotheses, choose the change that reduces to the current behaviour when its assumption is false, and record the runner-up below.
   - Prefer what generalizes: representation and calibration of the surrogate, exploration that decays with evidence, robust handling of ties, outliers, discrete columns, duplicates.
   - Give every constant a reason that does not depend on the shown tasks. Never tune to them.

3. Use the promotion signal.
   - Promoted: keep the structure and test one component at a time, the one the per-task evidence points at: input representation, score transform, incumbent and acquisition under noisy scores, lengthscale and noise priors, degenerate-case rules.
   - Not promoted: do not stack on the rejected change or retry it with new constants. Start from the active policy, name the assumption that was wrong, and test the runner-up.
   - A stall that survives its fix means the diagnosis was wrong; say so.

4. Respect the budget.
   - Count worst-case work for the largest pending set. Keep cost linear in pending rows, chunk large pools, cap iterations, stay far below the CPU limit.
   - Keep the code deterministic given the seed.

=== CURRENT POLICY (policy.py) ===
"""Generation 2 search policy: GP + expected improvement on rank-warped inputs.

Change from generation 1 (one component: the input representation).
  Feature columns arrive min-max scaled. A column whose raw values span several orders of
  magnitude then has most of the pool squeezed into a sliver next to 0 (configurations that
  print as 0.00 / 0.01), far below the smallest lengthscale the surrogate may use. The
  surrogate cannot tell those configurations apart, so real structure is absorbed as noise
  and the search stalls on a plateau below the incumbent.
  Fix: every column is replaced by an equal blend of its original value and its dense rank
  among the distinct values present in the task's pool (rank / (levels - 1), interpolated).
    - skewed columns are spread out, so the bulk of the pool becomes resolvable;
    - columns that are already evenly spread are left (almost) unchanged;
    - binary and constant columns are left exactly unchanged;
    - evenly spaced discrete levels stay evenly spaced.
  The map is monotone per column and is rebuilt from observed + pending rows at each call
  (that union is the same pool every call, so the map is stable within an episode).

Pipeline per decision (NumPy / SciPy only, deterministic given the seed):
  0. Inputs: rank-blend warp described above (falls back to raw inputs on any problem).
  1. Scores: soft-compress the low tail (monotone, scale-free), then standardize.
  2. Surrogate: zero-mean GP, Matern-5/2 kernel with one lengthscale per feature (ARD),
     unit signal variance, learned noise. Hyperparameters by MAP (L-BFGS-B, analytic
     gradient, two starts, hard iteration caps) with weak log-normal priors.
  3. Acquisition: log expected improvement over the best observed score, evaluated on
     every pending configuration in chunks (cost linear in pending rows).
  4. Degenerate case (all observed scores equal): pick the pending configuration
     farthest from everything tried (space-filling), since no trend exists yet.
  5. Any numerical failure falls back to the nearest-neighbour rule, then to a
     seeded random index, so a valid index is always returned.

Constants (reasons do not depend on the development tasks):
  RANK_WEIGHT 0.5: nothing tells us in advance whether the scaled value or the rank is the
             better geometry for a column; an equal blend keeps apart any two points that
             either view keeps apart, and is the identity for evenly spread columns.
  GRID_ROWS  40000: rows used to build the per-column level grid (strided subsample of
             larger pools) so the cost stays bounded; other rows are interpolated.
  ROUND_DEC  12: merges values that differ only by floating-point scaling error.
  LS_CENTER  0.5*sqrt(d): random points in the unit cube are about 0.41*sqrt(d) apart,
             so the prior makes typical pairs moderately correlated.
  NOISE_MU   -4 (log variance, about 2% of score variance): small, lets ties and rough
             spots be absorbed instead of forcing tiny lengthscales.
  LOW_TAIL   3: scores more than 3 x (best - median) below the median are compressed.
"""
import math

import numpy as np
from scipy.linalg import cho_solve, solve_triangular
from scipy.optimize import minimize
from scipy.special import ndtr

RANK_WEIGHT = 0.5
GRID_ROWS = 40000
ROUND_DEC = 12

LOW_TAIL = 3.0
LS_CENTER = 0.5
LS_SIGMA = 1.0
LS_MIN = 0.05
LS_MAX = 20.0
NOISE_MU = -4.0
NOISE_SIGMA = 1.0
NOISE_MIN = 1e-6
NOISE_MAX = 1.0
JITTER = 1e-8
CHUNK = 16384
MAX_CAND = 150000
OPT_MAXITER = 40
OPT_MAXFUN = 80

SQRT5 = math.sqrt(5.0)
SQRT2PI = math.sqrt(2.0 * math.pi)
LOG_SQRT2PI = math.log(SQRT2PI)
BIG = 1e25


def _warp_inputs(Xo, Xc):
    """Blend each column with its dense rank among the distinct pool values.

    Xo: (k, d) observed rows, Xc: (m, d) candidate rows. Returns arrays of the same shapes.
    For a column with distinct sorted values u_0 < ... < u_{L-1} (L >= 3) a value x maps to
        (1 - RANK_WEIGHT) * x + RANK_WEIGHT * interp(x; u_i -> i / (L - 1)).
    Columns with fewer than 3 distinct values (constant, binary) are returned unchanged.
    """
    k, d = Xo.shape
    m = Xc.shape[0]
    step = max(1, int(math.ceil(m / float(GRID_ROWS))))
    ref = np.vstack([Xo, Xc[::step]])
    Wo = np.array(Xo, dtype=float, copy=True)
    Wc = np.array(Xc, dtype=float, copy=True)
    for j in range(d):
        u = np.unique(np.round(ref[:, j], ROUND_DEC))
        nu = int(u.shape[0])
        if nu < 3:
            continue
        g = np.linspace(0.0, 1.0, nu)
        ro = np.interp(Xo[:, j], u, g)
        rc = np.interp(Xc[:, j], u, g)
        Wo[:, j] = (1.0 - RANK_WEIGHT) * Xo[:, j] + RANK_WEIGHT * ro
        Wc[:, j] = (1.0 - RANK_WEIGHT) * Xc[:, j] + RANK_WEIGHT * rc
    return Wo, Wc


def _warp_y(y):
    """Monotone, scale-free score transform. Returns standardized scores or None if constant."""
    y = np.array(y, dtype=float).ravel()
    finite = np.isfinite(y)
    if not finite.all():
        if finite.any():
            y[~finite] = y[finite].min()
        else:
            return None
    top = float(y.max())
    bot = float(y.min())
    scale = max(abs(top), abs(bot), 1e-300)
    if (top - bot) <= 1e-12 * scale:
        return None
    sd = float(y.std())
    if not (sd > 0.0):
        return None
    med = float(np.median(y))
    spread = top - med
    if spread <= 1e-9 * sd:
        spread = sd
    lo = med - LOW_TAIL * spread
    below = y < lo
    if below.any():
        y[below] = lo - spread * np.log1p((lo - y[below]) / spread)
    mu = float(y.mean())
    sd2 = float(y.std())
    if not (sd2 > 0.0) or not np.isfinite(sd2):
        return None
    z = (y - mu) / sd2
    if not np.all(np.isfinite(z)):
        return None
    return z


def _matern(r2):
    u = SQRT5 * np.sqrt(np.maximum(r2, 0.0))
    return (1.0 + u + u * u / 3.0) * np.exp(-u)


def _nll(theta, D, y, mu_l):
    """Negative log posterior (up to a constant) and its gradient.

    theta = [log lengthscale_1..d, log noise variance]; D has shape (d, k, k) holding
    per-feature squared differences between observed points.
    """
    d = D.shape[0]
    k = y.shape[0]
    ll = theta[:d]
    ln = float(theta[d])
    w = np.exp(-2.0 * ll)
    r2 = np.tensordot(w, D, axes=([0], [0]))
    u = SQRT5 * np.sqrt(np.maximum(r2, 0.0))
    e = np.exp(-u)
    K = (1.0 + u + u * u / 3.0) * e
    noise = math.exp(ln)
    eye = np.eye(k)
    try:
        L = np.linalg.cholesky(K + (noise + JITTER) * eye)
    except np.linalg.LinAlgError:
        return BIG, np.zeros_like(theta)
    alpha = cho_solve((L, True), y, check_finite=False)
    Kinv = cho_solve((L, True), eye, check_finite=False)
    val = 0.5 * float(y @ alpha) + float(np.log(np.diag(L)).sum())
    G = np.outer(alpha, alpha) - Kinv
    Kr = -(5.0 / 6.0) * (1.0 + u) * e
    M = G * Kr
    g_l = w * np.tensordot(D, M, axes=([1, 2], [0, 1]))
    g_n = -0.5 * noise * float(np.trace(G))
    zl = (ll - mu_l) / LS_SIGMA
    zn = (ln - NOISE_MU) / NOISE_SIGMA
    val += 0.5 * float(zl @ zl) + 0.5 * zn * zn
    grad = np.empty(d + 1, dtype=float)
    grad[:d] = g_l + zl / LS_SIGMA
    grad[d] = g_n + zn / NOISE_SIGMA
    if not np.isfinite(val) or not np.all(np.isfinite(grad)):
        return BIG, np.zeros_like(theta)
    return float(val), grad


def _fit(Xo, y):
    """MAP hyperparameters; always returns a finite theta inside the bounds."""
    k, d = Xo.shape
    XT = Xo.T
    diff = XT[:, :, None] - XT[:, None, :]
    D = diff * diff
    sqrt_d = math.sqrt(d)
    mu_l = math.log(LS_CENTER * sqrt_d)
    lo_l = math.log(LS_MIN)
    hi_l = math.log(LS_MAX * sqrt_d)
    lo_n = math.log(NOISE_MIN)
    hi_n = math.log(NOISE_MAX)
    bounds = [(lo_l, hi_l)] * d + [(lo_n, hi_n)]
    lower = np.array([b[0] for b in bounds], dtype=float)
    upper = np.array([b[1] for b in bounds], dtype=float)

    t0 = np.empty(d + 1, dtype=float)
    t0[:d] = mu_l
    t0[d] = NOISE_MU
    t1 = np.empty(d + 1, dtype=float)
    t1[:d] = mu_l - 1.0
    t1[d] = NOISE_MU - 2.0
    starts = [np.clip(t0, lower, upper), np.clip(t1, lower, upper)]

    best_f = None
    best_t = starts[0].copy()
    for s in starts:
        try:
            res = minimize(_nll, s, args=(D, y, mu_l), jac=True, method="L-BFGS-B",
                           bounds=bounds,
                           options={"maxiter": OPT_MAXITER, "maxfun": OPT_MAXFUN})
            th = np.clip(np.asarray(res.x, dtype=float), lower, upper)
        except Exception:
            th = s.copy()
        if not np.all(np.isfinite(th)):
            continue
        f, _ = _nll(th, D, y, mu_l)
        if not np.isfinite(f) or f >= BIG:
            continue
        if best_f is None or f < best_f:
            best_f = f
            best_t = th
    return best_t


def _posterior(Xo, y, Xc, theta):
    """Posterior mean and latent variance at candidate rows Xc (chunked, linear in rows)."""
    k, d = Xo.shape
    inv_l = np.exp(-theta[:d])
    noise = math.exp(float(theta[d]))
    A = Xo * inv_l
    dA = A[:, None, :] - A[None, :, :]
    K = _matern((dA * dA).sum(-1))
    eye = np.eye(k)
    L = None
    for jit in (JITTER, 1e-6, 1e-4, 1e-2):
        try:
            L = np.linalg.cholesky(K + (noise + jit) * eye)
            break
        except np.linalg.LinAlgError:
            L = None
    if L is None:
        raise np.linalg.LinAlgError("kernel matrix not positive definite")
    alpha = cho_solve((L, True), y, check_finite=False)
    a2 = (A * A).sum(1)
    m = Xc.shape[0]
    mu = np.empty(m, dtype=float)
    var = np.empty(m, dtype=float)
    for s in range(0, m, CHUNK):
        t = min(s + CHUNK, m)
        B = Xc[s:t] * inv_l
        r2 = (B * B).sum(1)[:, None] + a2[None, :] - 2.0 * (B @ A.T)
        Ks = _matern(r2)
        mu[s:t] = Ks @ alpha
        V = solve_triangular(L, Ks.T, lower=True, check_finite=False)
        var[s:t] = 1.0 - (V * V).sum(0)
    var = np.maximum(var, 1e-10)
    return mu, var


def _log_ei(mu, sigma, best):
    """Numerically stable log expected improvement (maximization)."""
    z = (mu - best) / sigma
    out = np.empty_like(z)
    hi = z > -6.0
    if hi.any():
        zh = z[hi]
        h = np.exp(-0.5 * zh * zh) / SQRT2PI + zh * ndtr(zh)
        out[hi] = np.log(np.maximum(h, 1e-300))
    lo = ~hi
    if lo.any():
        zl = z[lo]
        z2 = zl * zl
        iz2 = 1.0 / z2
        out[lo] = -0.5 * z2 - LOG_SQRT2PI - np.log(z2) + np.log1p(-3.0 * iz2 + 15.0 * iz2 * iz2)
    return out + np.log(sigma)


def _min_sqdist(Xc, Xo):
    m = Xc.shape[0]
    out = np.empty(m, dtype=float)
    o2 = (Xo * Xo).sum(1)
    for s in range(0, m, CHUNK):
        t = min(s + CHUNK, m)
        B = Xc[s:t]
        d2 = (B * B).sum(1)[:, None] + o2[None, :] - 2.0 * (B @ Xo.T)
        out[s:t] = d2.min(axis=1)
    return np.maximum(out, 0.0)


def _clean(X):
    X = np.asarray(X, dtype=float)
    if not np.all(np.isfinite(X)):
        X = np.nan_to_num(X, nan=0.5, posinf=1.0, neginf=0.0)
    return X


def _gp_suggest(Xo, y, Xp, rng):
    m, d = Xp.shape
    if m > MAX_CAND:
        cand = np.sort(rng.choice(m, size=MAX_CAND, replace=False))
        Xc = Xp[cand]
    else:
        cand = None
        Xc = Xp

    # Input warp; any problem leaves the raw inputs in place (generation-1 behaviour).
    Wo, Wc = Xo, Xc
    try:
        if d > 0 and Xo.shape[1] == d:
            A, B = _warp_inputs(Xo, Xc)
            if (A.shape == Xo.shape and B.shape == Xc.shape
                    and np.all(np.isfinite(A)) and np.all(np.isfinite(B))):
                Wo, Wc = A, B
    except Exception:
        Wo, Wc = Xo, Xc

    z = _warp_y(y)
    if z is None or d == 0:
        # No trend information yet: go where we know least (farthest from all tried points).
        score = _min_sqdist(Wc, Wo)
        score = score + 1e-9 * rng.random(score.shape[0])
        j = int(np.argmax(score))
        return j if cand is None else int(cand[j])

    theta = _fit(Wo, z)
    mu, var = _posterior(Wo, z, Wc, theta)
    sigma = np.sqrt(var)
    acq = _log_ei(mu, sigma, float(z.max()))
    ok = np.isfinite(acq)
    if not ok.any():
        raise ValueError("no finite acquisition value")
    acq = np.where(ok, acq, -np.inf)
    acq = acq + 1e-9 * rng.random(acq.shape[0])
    j = int(np.argmax(acq))
    return j if cand is None else int(cand[j])


def _nearest_fallback(Xo, y, Xp, rng):
    d2 = (Xp * Xp).sum(1)[:, None] + (Xo * Xo).sum(1)[None, :] - 2.0 * (Xp @ Xo.T)
    pred = y[np.argmin(d2, axis=1)]
    pred = pred + 1e-12 * rng.random(len(pred))
    return int(np.argmax(pred))


def suggest(X_observed, y_observed, X_pending, seed):
    rng = np.random.default_rng(seed)
    Xp = np.asarray(X_pending, dtype=float)
    m = int(Xp.shape[0])
    if m <= 1:
        return 0
    try:
        if Xp.ndim != 2:
            Xp = Xp.reshape(m, -1)
        Xp = _clean(Xp)
        y = np.asarray(y_observed, dtype=float).ravel()
        Xo = np.asarray(X_observed, dtype=float)
        Xo = _clean(Xo.reshape(Xo.shape[0], -1))
        k = min(Xo.shape[0], y.shape[0])
        Xo = Xo[:k]
        y = y[:k]
    except Exception:
        return int(rng.integers(m))
    try:
        idx = int(_gp_suggest(Xo, y, Xp, rng))
        if 0 <= idx < m:
            return idx
    except Exception:
        pass
    try:
        yf = np.where(np.isfinite(y), y, -np.inf)
        idx = _nearest_fallback(Xo, yf, Xp, rng)
        if 0 <= idx < m:
            return idx
    except Exception:
        pass
    return int(rng.integers(m))

DEVELOPMENT EVIDENCE (dev tasks only; these tasks are never used for selection or test)
Current policy: mean dev score 0.9512 over 12 tasks x 3 starts. Policy failures: 0 episodes. CPU/decision mean 0.008s, max 0.023s.
Branch history: G1 promoted; G2 promoted; G3 rejected
Previous attempts in this line of work (what was tried, in the proposer's own words):
  G1 promoted (dev 0.9385): Failure: the 1-nearest-neighbour rule has no uncertainty and no trend model. When observed scores tie, its prediction is identical across most of the pool and the pick becomes a random draw near tried points. The two-valued task sat at 0.660 for 15+ trials while re-sampling both plateaus. The task with a constant warm start averaged 0.28 to 0.44 for ten trials. Two other tasks stalled below 0.90.

  G2 promoted (dev 0.9512): Failure: on the worst dev task the incumbent never moved from the warm start in any start (0.821 at every checkpoint). The trace shows two columns printing as 0.00 or 0.01 for every row, so min-max scaling has squeezed most of the pool into a sliver far below the 0.05 lengthscale floor. The GP cannot tell those configurations apart. Near-identical rows score 0.717 and 0.696, the difference is abso
  G3 rejected (dev 0.9540): Failure: on D11 (n=200), 13 of 25 picks in the shown start returned the same exact score (norm 0.750), all below the incumbent from trial 4 on. The table mean sits at 0.869 from trial 5 to 25, so the other two starts probably never left 0.821. Printed scores fall on a grid of step 0.0017, so the ties are exact. Every pick with the fourth feature >= 0.5 returns that one value. A stationary GP canno
Previous attempt: rejected. valid but did not beat the current policy on held-out selection tasks
  Its dev score was 0.9540; policy failures 0.

Per task (alias | n configs | d features | mean score | incumbent after trials 1,3,5,10,15,20,25,... averaged over starts | failures):
D01 | n=296 | d=3 | 0.985 | 0.852 0.934 0.982 1.000 1.000 1.000 1.000 | 0
D02 | n=9874 | d=8 | 0.850 | 0.769 0.769 0.838 0.852 0.852 0.884 0.884 | 0
D03 | n=5971 | d=6 | 0.932 | 0.674 0.809 0.860 0.931 1.000 1.000 1.000 | 0
D04 | n=970 | d=6 | 0.967 | 0.910 0.928 0.928 0.943 0.989 1.000 1.000 | 0
D05 | n=99 | d=2 | 0.935 | 0.105 0.719 1.000 1.000 1.000 1.000 1.000 | 0
D06 | n=112 | d=8 | 0.999 | 0.981 1.000 1.000 1.000 1.000 1.000 1.000 | 0
D07 | n=8793 | d=10 | 0.930 | 0.800 0.874 0.888 0.894 0.961 0.975 0.985 | 0
D08 | n=483 | d=2 | 0.973 | 0.667 1.000 1.000 1.000 1.000 1.000 1.000 | 0
D09 | n=2618 | d=18 | 0.992 | 0.981 0.987 0.987 0.992 0.994 0.996 0.996 | 0
D10 | n=1979 | d=10 | 0.997 | 0.988 0.992 0.996 0.999 0.999 0.999 0.999 | 0
D11 | n=200 | d=9 | 0.863 | 0.821 0.821 0.869 0.869 0.869 0.869 0.869 | 0
D12 | n=672 | d=9 | 0.991 | 0.964 0.978 0.984 0.993 0.997 0.998 0.999 | 0

Failures of the current policy (first 3):
  none

Example traces (first start of the two lowest-scoring dev tasks). Each step: trial, chosen config (first 6 features), recorded score.
D02 (score 0.827; best possible normalized 1.000):
  init 1: x=[0.05, 0.25, 0.00, 0.00, 1.00, 1.00] y=0.731 (norm 0.486)
  init 2: x=[0.23, 0.39, 0.00, 0.00, 1.00, 1.00] y=0.753 (norm 0.792)
  init 3: x=[0.46, 0.00, 1.00, 0.80, 0.00, 0.00] y=0.71 (norm 0.194)
  init 4: x=[0.38, 0.00, 1.00, 0.40, 0.00, 0.00] y=0.734 (norm 0.528)
  init 5: x=[0.57, 0.00, 1.00, 1.00, 0.00, 0.00] y=0.709 (norm 0.181)
  trial 1: x=[0.37, 0.49, 0.00, 0.00, 1.00, 1.00] y=0.728 (norm 0.444)
  trial 2: x=[0.22, 0.00, 1.00, 0.00, 1.00, 0.00] y=0.714 (norm 0.250)
  trial 3: x=[0.20, 0.86, 0.00, 0.00, 1.00, 1.00] y=0.7 (norm 0.056)
  trial 4: x=[0.65, 0.36, 0.00, 0.00, 1.00, 1.00] y=0.753 (norm 0.792)
  trial 5: x=[0.02, 0.37, 0.00, 0.00, 1.00, 1.00] y=0.749 (norm 0.736)
  trial 6: x=[0.97, 0.39, 0.00, 0.00, 1.00, 1.00] y=0.746 (norm 0.694)
  trial 7: x=[0.42, 0.37, 0.00, 0.00, 1.00, 1.00] y=0.75 (norm 0.750)
  trial 8: x=[0.99, 0.32, 0.00, 0.00, 1.00, 1.00] y=0.744 (norm 0.667)
  trial 9: x=[1.00, 0.00, 1.00, 0.00, 1.00, 0.00] y=0.744 (norm 0.667)
  trial 10: x=[0.00, 0.00, 1.00, 0.00, 1.00, 0.00] y=0.746 (norm 0.694)
  trial 11: x=[0.01, 0.38, 0.00, 0.00, 1.00, 1.00] y=0.747 (norm 0.708)
  trial 12: x=[0.98, 1.00, 0.00, 0.00, 1.00, 1.00] y=0.7 (norm 0.056)
  trial 13: x=[0.01, 0.35, 0.00, 0.00, 1.00, 1.00] y=0.745 (norm 0.681)
  trial 14: x=[0.93, 0.15, 0.00, 0.00, 1.00, 1.00] y=0.751 (norm 0.764)
  trial 15: x=[0.27, 0.15, 0.00, 0.00, 1.00, 1.00] y=0.742 (norm 0.639)
  trial 16: x=[1.00, 0.18, 0.00, 0.00, 1.00, 1.00] y=0.756 (norm 0.833)
  trial 17: x=[1.00, 0.20, 0.00, 0.00, 1.00, 1.00] y=0.757 (norm 0.847)
  trial 18: x=[0.99, 0.21, 0.00, 0.00, 1.00, 1.00] y=0.76 (norm 0.889)
  trial 19: x=[0.96, 0.23, 0.00, 0.00, 1.00, 1.00] y=0.752 (norm 0.778)
  trial 20: x=[0.98, 0.67, 0.00, 0.00, 1.00, 1.00] y=0.701 (norm 0.069)
  trial 21: x=[1.00, 0.00, 1.00, 0.40, 0.00, 0.00] y=0.714 (norm 0.250)
  trial 22: x=[0.98, 0.19, 0.00, 0.00, 1.00, 1.00] y=0.753 (norm 0.792)
  trial 23: x=[0.48, 0.00, 1.00, 0.00, 1.00, 0.00] y=0.745 (norm 0.681)
  trial 24: x=[0.77, 0.20, 0.00, 0.00, 1.00, 1.00] y=0.757 (norm 0.847)
  trial 25: x=[0.77, 0.19, 0.00, 0.00, 1.00, 1.00] y=0.757 (norm 0.847)
D11 (score 0.947; best possible normalized 1.000):
  init 1: x=[0.32, 0.00, 0.00, 0.28, 0.13, 1.00] y=0.705 (norm 0.571)
  init 2: x=[0.85, 0.00, 0.00, 0.37, 0.81, 1.00] y=0.7084 (norm 0.643)
  init 3: x=[0.74, 0.00, 0.01, 0.35, 0.10, 0.00] y=0.7153 (norm 0.786)
  init 4: x=[0.20, 0.00, 0.00, 0.23, 0.86, 1.00] y=0.717 (norm 0.821)
  init 5: x=[0.62, 0.00, 0.01, 0.10, 0.88, 1.00] y=0.6775 (norm 0.000)
  trial 1: x=[0.09, 0.00, 0.00, 0.53, 0.24, 0.00] y=0.7136 (norm 0.750)
  trial 2: x=[0.90, 0.00, 0.00, 0.00, 0.31, 0.00] y=0.6998 (norm 0.464)
  trial 3: x=[0.20, 0.00, 0.01, 0.50, 0.19, 0.00] y=0.7136 (norm 0.750)
  trial 4: x=[0.36, 0.00, 0.00, 0.06, 0.32, 1.00] y=0.7238 (norm 0.964)
  trial 5: x=[0.98, 0.00, 0.00, 0.06, 0.51, 1.00] y=0.7187 (norm 0.857)
  trial 6: x=[0.26, 0.00, 0.00, 0.54, 0.01, 0.00] y=0.7136 (norm 0.750)
  trial 7: x=[0.22, 0.00, 0.00, 0.35, 0.11, 1.00] y=0.7118 (norm 0.714)
  trial 8: x=[0.45, 0.00, 0.01, 0.21, 0.29, 0.00] y=0.7084 (norm 0.643)
  trial 9: x=[0.83, 0.00, 0.00, 0.51, 0.35, 1.00] y=0.7136 (norm 0.750)
  trial 10: x=[0.00, 1.00, 0.00, 0.34, 0.20, 1.00] y=0.7101 (norm 0.679)
  trial 11: x=[0.26, 0.00, 0.00, 0.00, 0.93, 0.00] y=0.7015 (norm 0.500)
  trial 12: x=[0.12, 0.00, 0.00, 0.59, 0.08, 0.00] y=0.7136 (norm 0.750)
  trial 13: x=[0.85, 0.00, 0.00, 0.56, 0.81, 0.00] y=0.7136 (norm 0.750)
  trial 14: x=[0.01, 0.00, 0.00, 0.59, 0.24, 0.00] y=0.7136 (norm 0.750)
  trial 15: x=[0.89, 0.00, 0.00, 0.57, 0.71, 0.00] y=0.7136 (norm 0.750)
  trial 16: x=[0.57, 0.00, 0.00, 0.10, 0.27, 1.00] y=0.7067 (norm 0.607)
  trial 17: x=[0.02, 0.00, 0.00, 0.13, 0.43, 0.00] y=0.705 (norm 0.571)
  trial 18: x=[0.90, 0.00, 0.00, 0.57, 0.56, 0.00] y=0.7136 (norm 0.750)
  trial 19: x=[0.57, 0.00, 0.00, 0.52, 0.37, 0.00] y=0.7136 (norm 0.750)
  trial 20: x=[0.60, 0.00, 0.00, 0.56, 1.00, 1.00] y=0.7136 (norm 0.750)
  trial 21: x=[0.98, 0.00, 0.00, 0.15, 0.96, 1.00] y=0.7221 (norm 0.929)
  trial 22: x=[0.71, 0.00, 0.00, 0.24, 0.95, 1.00] y=0.7153 (norm 0.786)
  trial 23: x=[0.62, 0.00, 0.00, 0.06, 0.74, 1.00] y=0.7221 (norm 0.929)
  trial 24: x=[0.49, 0.00, 0.00, 0.59, 0.30, 1.00] y=0.7136 (norm 0.750)
  trial 25: x=[0.06, 0.00, 0.00, 0.51, 0.68, 1.00] y=0.7136 (norm 0.750)
