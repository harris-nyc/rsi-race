"""Generation 3 search policy: GP + expected improvement, with a tied-level (plateau) gate.

Change from generation 2 (one component: the acquisition when one exact score value dominates).
  Some tasks contain a region of configurations that all return exactly the same score
  (the scores lie on a discrete grid, so these are exact ties, not rounding). When that
  level is below the incumbent, sampling it again cannot improve anything. A stationary GP
  cannot express "exactly this value here": roughness elsewhere keeps its variance high on
  the plateau, and when the plateau level sits above the prior mean, expected improvement
  keeps returning to it (long runs of identical scores below the incumbent).
  Fix: detect a dominant tied level among the observed scores, fit a second GP (same fit
  and posterior code) to the 0/1 indicator "this observation is on the level", and add
  log P(not on the level) to the log expected improvement:
      acquisition = log EI(x) + log max(1 - p(x), 1 / (n_level + 2)).
  With probability p the result is the known level (zero improvement); otherwise the score
  model applies. When no dominant tied level exists nothing is added, no random number is
  drawn, and the decision is identical to generation 2.

Pipeline per decision (NumPy / SciPy only, deterministic given the seed):
  0. Inputs: every column is an equal blend of its value and its dense rank among the
     distinct pool values (falls back to raw inputs on any problem).
  1. Scores: soft-compress the low tail (monotone, scale-free), then standardize.
  2. Surrogate: zero-mean GP, Matern-5/2 kernel with one lengthscale per feature (ARD),
     unit signal variance, learned noise. Hyperparameters by MAP (L-BFGS-B, analytic
     gradient, two starts, hard iteration caps) with weak log-normal priors.
  3. Acquisition: log expected improvement over the best observed score, evaluated on
     every pending configuration in chunks (cost linear in pending rows), plus the
     plateau gate above when a dominant tied level exists.
  4. Degenerate case (all observed scores equal): pick the pending configuration
     farthest from everything tried (space-filling), since no trend exists yet.
  5. Any numerical failure falls back to the nearest-neighbour rule, then to a
     seeded random index, so a valid index is always returned. A failure inside the
     plateau gate only removes the gate (generation-2 behaviour).

Constants (reasons do not depend on the development tasks):
  TIE_MIN    3: two equal scores are a coincidence on any discrete grid; three is the
             smallest count that can be called a level.
  TIE_DOMINANCE 2: the level must hold at least twice as many observations as any other
             level, so coarse score grids (many pairs and triples) do not trigger the gate.
  TIE_ABOVE  2: at least two distinct better score values must have been seen, so the
             level is neither the incumbent nor the runner-up (not the saturated top).
  TIE_RTOL   1e-9: relative tolerance for "equal" (floating-point error only).
  floor 1/(n_level + 2): rule of succession; after n identical outcomes the chance that
             the next one differs is about 1/(n + 2). The penalty is therefore bounded
             and tightens only as evidence for the plateau accumulates.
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

TIE_MIN = 3
TIE_DOMINANCE = 2.0
TIE_ABOVE = 2
TIE_RTOL = 1e-9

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


def _tied_level(y):
    """Boolean mask (k,) of the observations on the dominant tied score level, or None.

    A level is a group of scores equal up to TIE_RTOL (relative). It is reported only if
      - it holds at least TIE_MIN observations,
      - it holds at least TIE_DOMINANCE times as many observations as any other level,
      - at least TIE_ABOVE distinct levels with a better score have been observed.
    """
    y = np.asarray(y, dtype=float).ravel()
    k = int(y.shape[0])
    if k < TIE_MIN + TIE_ABOVE:
        return None
    if not np.all(np.isfinite(y)):
        return None
    order = np.argsort(y, kind="stable")
    ys = y[order]
    scale = max(abs(float(ys[0])), abs(float(ys[-1])), 1e-300)
    tol = TIE_RTOL * scale
    # Group id of each sorted score: a new group starts wherever the gap exceeds tol.
    gid = np.concatenate(([0], np.cumsum(np.diff(ys) > tol))).astype(int)
    counts = np.bincount(gid)
    ng = int(counts.shape[0])
    if ng < TIE_ABOVE + 1:
        return None
    top = int(np.argmax(counts))
    c1 = int(counts[top])
    if c1 < TIE_MIN:
        return None
    rest = np.delete(counts, top)
    c2 = int(rest.max()) if rest.size > 0 else 0
    if c1 < TIE_DOMINANCE * c2:
        return None
    # Groups are ordered by score, so groups with a larger id are better levels.
    if (ng - 1 - top) < TIE_ABOVE:
        return None
    mask = np.zeros(k, dtype=bool)
    mask[order[gid == top]] = True
    return mask


def _plateau_logq(Wo, y, Wc):
    """log P(candidate is not on the dominant tied level), shape (m,), or None if no level.

    The probability comes from a GP regression on the standardized 0/1 indicator (same
    fit and posterior code as the score model); far from data it reverts to the base rate.
    It is floored at 1 / (n_level + 2) so the penalty is bounded by the evidence.
    """
    m = int(Wc.shape[0])
    mask = _tied_level(y)
    if mask is None:
        return None
    k = int(mask.shape[0])
    if k != Wo.shape[0]:
        return None
    n_l = int(mask.sum())
    if n_l < TIE_MIN or n_l >= k:
        return None
    t = mask.astype(float)
    p0 = float(t.mean())
    sd = float(t.std())
    if not (sd > 0.0) or not np.isfinite(sd):
        return None
    zt = (t - p0) / sd
    theta = _fit(Wo, zt)
    mu, _ = _posterior(Wo, zt, Wc, theta)
    p = np.clip(p0 + sd * mu, 0.0, 1.0)
    floor = 1.0 / (n_l + 2.0)
    q = np.maximum(1.0 - p, floor)
    logq = np.log(q)
    if logq.shape[0] != m or not np.all(np.isfinite(logq)):
        return None
    return logq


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

    # Plateau gate; any problem leaves the acquisition untouched (generation-2 behaviour).
    # It draws no random numbers, so decisions without a dominant tied level are unchanged.
    try:
        logq = _plateau_logq(Wo, y, Wc)
        if logq is not None and logq.shape == acq.shape:
            acq = acq + logq
    except Exception:
        pass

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
