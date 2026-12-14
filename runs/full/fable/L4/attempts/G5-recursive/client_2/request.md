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
# Research strategy (G4)

Goal: raise the average anytime score on unseen tasks, not on the traces shown. Promotion needs a clear margin; a dev gain of a few thousandths has failed once. Prefer mechanisms that move a whole task by a lot, or the early trials of many.

Ledger (add one line per revision: hypothesis, dev change, promoted or not)
- G1: GP surrogate (ARD Matern, MAP length-scales, log EI) replaced nearest-neighbour greedy. Promoted.
- G2: one committed input geometry for heavy-tailed columns. Small dev gain, rejected.
- G3: GP in raw and pool-rank geometry, EI averaged by evidence. Dev flat, promoted: dev mean alone does not predict promotion.
- G4: plateau escape. With 3+ scores tied at the maximum, every second decision takes the largest posterior sd (rank geometry). Not run before submission.

1. Score the last prediction first.
   - Predicted task moved, promoted: keep the rule; go to step 3.
   - Task moved, not promoted: ties are rare off-dev or the rule costs elsewhere. Find tasks that fired it and lost; narrow the trigger or revert.
   - Task did not move: find out why by hand (trigger never fired, or largest-sd rows returned the tied or failure level). Fix that cause once, else revert and go to step 5.

2. Verify: failures, max CPU per decision, fallback signs. Compare per-task curves with the previous generation at trials 1, 3, 5, 10, 25. Tasks that should be untouched must be identical; any difference is a bug.

3. Find where score is lost: rank tasks by (1 - score); note the share held by the top two. Flat stretches of the incumbent curve are the target. Estimate gain before coding (tasks x trials x size / all tasks); under 0.005, pick something else.

4. Read traces as the model sees them.
   - Count picks that returned exactly the incumbent value, exactly a repeated lower value, or isolated picks at the failure level. Any above a quarter of the budget is the failure to fix.
   - Explain the picks with numbers: estimate by hand the mean, sd and EI of a typical chosen row and of a row in the region that later proved good. Fix the quantity that is wrong, not the symptom.
   - Noise: near-identical rows with different scores. Geometry: picks at edges; columns piled at one value.

5. One hypothesis, one coherent change, mechanism stated. Untried directions:
   a. Flat early curves without ties: picks made with 5-8 points versus a local step from the best point.
   b. Signal variance shrinks as redundant points accumulate (residual quadratic form divided by n); model-based incumbent instead of the noisy maximum.
   c. Soft plateau handling: multiply EI by a kernel estimate of the chance a row returns a new value rather than a repeated one.
   d. Averaging over length-scale and noise settings.
   A new rule needs an explicit trigger, a stated worst case, and a bound on trials it can divert. Justify constants by arguments valid for any search space; never tune to shown tasks.

=== CURRENT POLICY (policy.py) ===
"""Generation 4 search policy: GP surrogate + log expected improvement averaged over
two input geometries, with a plateau-escape rule for tied incumbents.

What changed from generation 3 (everything else is unchanged)
  Failure addressed: when several observed scores are exactly equal to the best one,
  the incumbent sits on a plateau (a degenerate outcome that many configurations
  share). A pick that the model predicts to be "like the incumbent" then returns the
  same value again, so its true improvement is zero, yet expected improvement credits
  it with about 0.4 * sd. Each extra tied point also shrinks the fitted signal
  variance, which makes unexplored regions look hopeless. The policy therefore keeps
  sampling the plateau for a large part of the budget.

  Rule: if at least TIE_MIN observed scores are tied at the maximum, every second
  decision (even number of observed rows) ignores expected improvement and takes the
  pending row with the largest posterior standard deviation, i.e. the row least
  explained by anything observed so far under the fitted length-scales. The standard
  deviation is taken from the pool-rank geometry when it is available, because in raw
  units isolated rows in sparse tails look unexplored merely for being isolated.
  The other decisions are ordinary expected improvement.

  Why alternate: ties at the maximum cannot distinguish a degenerate plateau (leave it)
  from a rounded flat optimum (stay). Splitting decisions equally bounds the cost of
  the wrong guess at half of the trials made while the tie lasts. The rule switches
  itself off as soon as a strictly better score is observed, and never fires when
  fewer than TIE_MIN scores share the maximum, so behaviour on tasks without such
  ties is identical to generation 3.

Unchanged mechanism
  * Two geometries: raw columns, and per-column pool mid-rank (empirical CDF).
  * y transform: scores far below the median are log-compressed, then standardised.
  * Surrogate: ordinary-kriging GP, ARD Matern-5/2 kernel, small noise term.
  * Hyper-parameters: MAP with a log-normal prior on each length-scale centred at
    0.5*sqrt(d); fixed isotropic grid followed by a bounded coordinate search.
  * Acquisition: evidence-weighted average of the two expected improvements.
  * All observed scores equal -> largest posterior uncertainty.
  * Any numerical failure in one geometry drops that geometry; failure of both falls
    back to the nearest-neighbour rule; the returned index is always validated.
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

# Rows used to estimate each column's empirical CDF. With 20000 rows the CDF error is
# at most about 0.5/sqrt(20000) = 0.0035, far below the shortest length-scale the
# model can use (0.5*sqrt(d)*exp(-3) >= 0.025), so a larger reference adds nothing.
REF_CAP = 20000
GEOM_TOL = 1e-6                     # geometries closer than this are the same model
BAD_FIT = 1e6                       # evidence value given to a fit with no finite optimum

# Plateau escape. Two equal scores can be a coincidence of rounding; three at the
# maximum is a pattern. Scores closer than a millionth of the observed range are
# indistinguishable for the normalised score, so they count as tied.
TIE_MIN = 3
TIE_REL = 1e-6


def _ties_at_max(y):
    """Number of finite observed scores tied with the best one."""
    y = np.asarray(y, dtype=float).ravel()
    y = y[np.isfinite(y)]
    if y.size == 0:
        return 0
    top = float(y.max())
    low = float(y.min())
    tol = max(1e-12 * max(1.0, abs(top)), TIE_REL * (top - low))
    return int(np.count_nonzero(y >= top - tol))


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


def _rank_warp(Xo, Xp):
    """Per-column empirical CDF (mid-rank) over the pool, rescaled to [0, 1].

    Xo: (n, d), Xp: (m, d). Returns (Wo, Wp) with the same shapes.
    Ties share one value; a two-level column maps to {0, 1}; an evenly spread column
    is returned (almost) unchanged. Cost: one sort and two binary searches per column.
    """
    n = Xo.shape[0]
    X = np.vstack([Xo, Xp])                                   # (N, d)
    N, d = X.shape
    ref_idx = None
    if N > REF_CAP:
        ref_idx = np.linspace(0, N - 1, REF_CAP).astype(np.int64)
    W = np.empty_like(X)
    for j in range(d):
        col = X[:, j]
        ref = np.sort(col if ref_idx is None else col[ref_idx])
        left = np.searchsorted(ref, col, side="left")
        right = np.searchsorted(ref, col, side="right")
        r = 0.5 * (left + right)                              # mid-rank, float (N,)
        lo = float(r.min())
        hi = float(r.max())
        if hi - lo > 1e-9:
            W[:, j] = (r - lo) / (hi - lo)
        else:
            W[:, j] = col
    return np.ascontiguousarray(W[:n]), np.ascontiguousarray(W[n:])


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
    """MAP length-scales (log), noise ratio (log) and the attained objective value."""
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
    return best_ell, best_eta, float(best_val)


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
    n_obs = int(Xo.shape[0])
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
    best = float(ys.max())

    # Candidate geometries: raw always; rank only if it differs from raw.
    geoms = [(Xo, Xp)]
    try:
        Wo, Wp = _rank_warp(Xo, Xp)
        if np.all(np.isfinite(Wo)) and np.all(np.isfinite(Wp)):
            gap = max(float(np.abs(Wo - Xo).max()), float(np.abs(Wp - Xp).max()))
            if gap > GEOM_TOL:
                geoms.append((Wo, Wp))
    except Exception:
        pass

    default_ell = np.full(d, math.log(ELL_CENTER * math.sqrt(d)))
    vals = []
    leis = []
    sds = []
    for Ao, Ap in geoms:
        try:
            if informative:
                log_ell, log_eta, val = _fit(Ao, ys, rng)
            else:
                log_ell, log_eta, val = default_ell, LOG_ETA_GRID[1], 0.0
            if not np.isfinite(val):
                val = BAD_FIT
            mean, sd = _posterior(Ao, ys, Ap, log_ell, log_eta)
            lei = _log_ei(mean, sd, best)                      # (rows scored,)
            lei = np.where(np.isfinite(lei), lei, -np.inf)
            vals.append(float(val))
            leis.append(lei)
            sds.append(sd)
        except Exception:
            continue
    if not leis:
        raise FloatingPointError("no usable surrogate")

    # Plateau escape: the incumbent value has been returned at least TIE_MIN times, so
    # rows the model thinks are "like the incumbent" return that same value. On every
    # second decision take the row least explained by the data instead. The last
    # successful geometry is the rank one whenever it exists and fitted.
    if informative and (n_obs % 2 == 0):
        try:
            if _ties_at_max(y) >= TIE_MIN:
                sd = sds[-1]                                   # (rows scored,)
                top_sd = float(sd.max())
                if np.isfinite(top_sd) and top_sd > 0.0:
                    score = sd / top_sd + 1e-9 * rng.random(sd.shape[0])
                    j = int(np.argmax(score))
                    if cand is not None:
                        j = int(cand[j])
                    return j
        except Exception:
            pass

    # Evidence-weighted average of expected improvement, computed in log space.
    vmin = min(vals)
    acq = leis[0] - (vals[0] - vmin)
    for i in range(1, len(leis)):
        acq = np.logaddexp(acq, leis[i] - (vals[i] - vmin))
    acq = np.where(np.isfinite(acq), acq, -np.inf)
    acq = acq + 1e-9 * rng.random(acq.shape[0])               # deterministic tie-break
    j = int(np.argmax(acq))
    if cand is not None:
        j = int(cand[j])
    return j


def _nn_fallback(Xo, y, Xp, rng):
    """Generation-0 rule (without random exploration)."""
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
Current policy: mean dev score 0.9414 over 12 tasks x 3 starts. Policy failures: 0 episodes. CPU/decision mean 0.009s, max 0.025s.
Branch history: G1 promoted; G2 rejected; G3 promoted; G4 promoted
Previous attempts in this line of work (what was tried, in the proposer's own words):
  G2 rejected (dev 0.9435): Failure: input geometry. Both lowest dev traces contain heavy-tailed columns under min-max scaling. In D08, three of five random warm-start rows print 0.00 in feature 2, and rows that print identically ([0.98, 0.00], [0.01, 0.00]) score anywhere from the failure level to the best. The variation that decides the outcome lies below the shortest length-scale the model may use, so it cannot separate t
  G3 promoted (dev 0.9397): Failure: the surrogate measures distance in min-max units, but both lowest traces have columns whose pool is piled into a sliver of the range. In the 2-feature trace, rows that print identically score anywhere from the failure level to the best, and 9 of 25 trials went to isolated rows in the sparse tail of feature 2, all returning the failure level. Those rows look most uncertain only because the
  G4 promoted (dev 0.9414): Failure: picks on a plateau at the incumbent. On the lowest dev task (D03, 0.769) all three starts sit at exactly 0.660 through trial 10, and the final mean of 0.887 fits two starts escaping and one never leaving. In the shown trace, 13 consecutive picks returned a score identical to the incumbent, all in the band of one feature already known to give that value. The first pick outside that band (t
Previous attempt: promoted. beat the current policy on held-out selection tasks
  Its dev score was 0.9414; policy failures 0.

Per task (alias | n configs | d features | mean score | incumbent after trials 1,3,5,10,15,20,25,... averaged over starts | failures):
D01 | n=296 | d=3 | 0.983 | 0.852 0.916 0.982 1.000 1.000 1.000 1.000 | 0
D02 | n=9874 | d=8 | 0.831 | 0.769 0.769 0.769 0.782 0.866 0.884 0.884 | 0
D03 | n=5971 | d=6 | 0.787 | 0.660 0.660 0.660 0.660 0.875 0.887 0.887 | 0
D04 | n=970 | d=6 | 0.944 | 0.910 0.910 0.910 0.910 0.943 1.000 1.000 | 0
D05 | n=99 | d=2 | 0.926 | 0.105 0.667 1.000 1.000 1.000 1.000 1.000 | 0
D06 | n=112 | d=8 | 0.998 | 0.974 0.993 1.000 1.000 1.000 1.000 1.000 | 0
D07 | n=8793 | d=10 | 0.967 | 0.800 0.904 0.969 0.971 0.987 0.987 0.995 | 0
D08 | n=483 | d=2 | 0.987 | 0.667 1.000 1.000 1.000 1.000 1.000 1.000 | 0
D09 | n=2618 | d=18 | 0.996 | 0.988 0.992 0.994 0.996 0.997 0.997 0.999 | 0
D10 | n=1979 | d=10 | 0.994 | 0.982 0.991 0.992 0.993 0.995 0.999 0.999 | 0
D11 | n=200 | d=9 | 0.894 | 0.821 0.845 0.845 0.893 0.905 0.917 0.940 | 0
D12 | n=672 | d=9 | 0.991 | 0.965 0.967 0.984 0.996 0.996 0.998 0.998 | 0

Failures of the current policy (first 3):
  none

Example traces (first start of the two lowest-scoring dev tasks). Each step: trial, chosen config (first 6 features), recorded score.
D03 (score 0.660; best possible normalized 1.000):
  init 1: x=[0.08, 0.00, 0.15, 0.96, 0.76, 0.00] y=0.5755 (norm 0.000)
  init 2: x=[0.08, 0.00, 0.61, 0.70, 0.52, 0.00] y=0.7574 (norm 0.660)
  init 3: x=[1.00, 0.00, 0.83, 0.75, 0.07, 0.00] y=0.7574 (norm 0.660)
  init 4: x=[0.17, 0.00, 0.98, 0.94, 0.17, 0.00] y=0.5755 (norm 0.000)
  init 5: x=[0.13, 0.00, 0.90, 0.95, 0.28, 0.00] y=0.5755 (norm 0.000)
  trial 1: x=[0.98, 0.00, 0.08, 0.56, 0.76, 0.00] y=0.7574 (norm 0.660)
  trial 2: x=[0.23, 0.00, 0.95, 1.00, 0.00, 1.00] y=0.5755 (norm 0.000)
  trial 3: x=[0.97, 0.00, 0.86, 0.65, 0.07, 0.00] y=0.7574 (norm 0.660)
  trial 4: x=[0.00, 1.00, 0.53, 0.72, 0.00, 1.00] y=0.7574 (norm 0.660)
  trial 5: x=[0.85, 0.00, 0.15, 0.66, 0.00, 1.00] y=0.7574 (norm 0.660)
  trial 6: x=[0.00, 1.00, 0.39, 0.89, 0.93, 0.00] y=0.7574 (norm 0.660)
  trial 7: x=[0.00, 1.00, 0.10, 0.71, 0.93, 0.00] y=0.7574 (norm 0.660)
  trial 8: x=[0.00, 1.00, 0.15, 1.00, 0.97, 0.00] y=0.5755 (norm 0.000)
  trial 9: x=[0.00, 1.00, 0.15, 0.84, 0.62, 0.00] y=0.7574 (norm 0.660)
  trial 10: x=[0.00, 1.00, 0.39, 0.97, 0.00, 1.00] y=0.5755 (norm 0.000)
  trial 11: x=[0.83, 0.00, 0.93, 0.80, 1.00, 0.00] y=0.7574 (norm 0.660)
  trial 12: x=[0.73, 0.00, 0.00, 0.90, 0.00, 1.00] y=0.7574 (norm 0.660)
  trial 13: x=[0.42, 0.00, 0.34, 0.87, 0.00, 1.00] y=0.7574 (norm 0.660)
  trial 14: x=[0.95, 0.00, 0.90, 0.98, 1.00, 0.00] y=0.5755 (norm 0.000)
  trial 15: x=[0.98, 0.00, 0.00, 0.84, 0.00, 1.00] y=0.7574 (norm 0.660)
  trial 16: x=[0.92, 0.00, 0.76, 0.96, 0.00, 1.00] y=0.5755 (norm 0.000)
  trial 17: x=[0.58, 0.00, 0.00, 0.88, 0.93, 0.00] y=0.7574 (norm 0.660)
  trial 18: x=[0.95, 0.00, 0.00, 1.00, 0.00, 1.00] y=0.5755 (norm 0.000)
  trial 19: x=[0.98, 0.00, 0.07, 0.78, 0.97, 0.00] y=0.7574 (norm 0.660)
  trial 20: x=[0.00, 1.00, 0.41, 0.93, 0.00, 1.00] y=0.5755 (norm 0.000)
  trial 21: x=[0.97, 0.00, 0.39, 0.89, 0.10, 0.00] y=0.7574 (norm 0.660)
  trial 22: x=[0.00, 1.00, 0.14, 0.99, 0.10, 0.00] y=0.5755 (norm 0.000)
  trial 23: x=[0.07, 0.00, 0.05, 0.89, 0.00, 1.00] y=0.7574 (norm 0.660)
  trial 24: x=[0.08, 0.00, 0.86, 0.98, 0.00, 1.00] y=0.5755 (norm 0.000)
  trial 25: x=[0.00, 1.00, 0.12, 0.80, 0.10, 0.00] y=0.7574 (norm 0.660)
D02 (score 0.840; best possible normalized 1.000):
  init 1: x=[0.05, 0.25, 0.00, 0.00, 1.00, 1.00] y=0.731 (norm 0.486)
  init 2: x=[0.23, 0.39, 0.00, 0.00, 1.00, 1.00] y=0.753 (norm 0.792)
  init 3: x=[0.46, 0.00, 1.00, 0.80, 0.00, 0.00] y=0.71 (norm 0.194)
  init 4: x=[0.38, 0.00, 1.00, 0.40, 0.00, 0.00] y=0.734 (norm 0.528)
  init 5: x=[0.57, 0.00, 1.00, 1.00, 0.00, 0.00] y=0.709 (norm 0.181)
  trial 1: x=[0.55, 0.68, 0.00, 0.00, 1.00, 1.00] y=0.7 (norm 0.056)
  trial 2: x=[0.21, 0.00, 1.00, 0.00, 1.00, 0.00] y=0.716 (norm 0.278)
  trial 3: x=[0.21, 0.99, 0.00, 0.00, 1.00, 1.00] y=0.7 (norm 0.056)
  trial 4: x=[1.00, 0.36, 0.00, 0.00, 1.00, 1.00] y=0.75 (norm 0.750)
  trial 5: x=[0.97, 0.44, 0.00, 0.00, 1.00, 1.00] y=0.742 (norm 0.639)
  trial 6: x=[0.02, 0.37, 0.00, 0.00, 1.00, 1.00] y=0.749 (norm 0.736)
  trial 7: x=[0.01, 0.42, 0.00, 0.00, 1.00, 1.00] y=0.753 (norm 0.792)
  trial 8: x=[1.00, 0.00, 1.00, 0.00, 1.00, 0.00] y=0.744 (norm 0.667)
  trial 9: x=[0.00, 0.00, 1.00, 0.00, 1.00, 0.00] y=0.746 (norm 0.694)
  trial 10: x=[0.24, 0.41, 0.00, 0.00, 1.00, 1.00] y=0.752 (norm 0.778)
  trial 11: x=[0.03, 0.41, 0.00, 0.00, 1.00, 1.00] y=0.747 (norm 0.708)
  trial 12: x=[0.51, 0.38, 0.00, 0.00, 1.00, 1.00] y=0.757 (norm 0.847)
  trial 13: x=[0.99, 0.16, 0.00, 0.00, 1.00, 1.00] y=0.751 (norm 0.764)
  trial 14: x=[0.72, 0.31, 0.00, 0.00, 1.00, 1.00] y=0.755 (norm 0.819)
  trial 15: x=[0.99, 0.27, 0.00, 0.00, 1.00, 1.00] y=0.737 (norm 0.569)
  trial 16: x=[0.94, 0.37, 0.00, 0.00, 1.00, 1.00] y=0.745 (norm 0.681)
  trial 17: x=[0.48, 0.37, 0.00, 0.00, 1.00, 1.00] y=0.759 (norm 0.875)
  trial 18: x=[1.00, 0.00, 1.00, 0.40, 0.00, 0.00] y=0.714 (norm 0.250)
  trial 19: x=[0.51, 0.35, 0.00, 0.00, 1.00, 1.00] y=0.76 (norm 0.889)
  trial 20: x=[0.53, 0.34, 0.00, 0.00, 1.00, 1.00] y=0.761 (norm 0.903)
  trial 21: x=[0.62, 0.15, 0.00, 0.00, 1.00, 1.00] y=0.739 (norm 0.597)
  trial 22: x=[0.01, 0.52, 0.00, 0.00, 1.00, 1.00] y=0.709 (norm 0.181)
  trial 23: x=[0.48, 0.35, 0.00, 0.00, 1.00, 1.00] y=0.757 (norm 0.847)
  trial 24: x=[1.00, 0.85, 0.00, 0.00, 1.00, 1.00] y=0.698 (norm 0.028)
  trial 25: x=[0.43, 0.34, 0.00, 0.00, 1.00, 1.00] y=0.748 (norm 0.722)
