"""Revision G5 search policy: GP + expected improvement measured against a smoothed incumbent.

Change from the active policy (one component: the level that improvement is measured against).
  Expected improvement used to compare the noise-free latent prediction at a candidate
  with the best RAW observed score. When scores are rough (near-identical rows score
  differently) the surrogate explains part of the best raw score as noise, so the raw
  best sits above anything the latent function is believed to reach nearby. After a few
  local picks the latent uncertainty beside the incumbent shrinks, expected improvement
  there collapses, and trials go to far or known-mediocre rows instead.
  Fix: the target is the largest posterior mean at the observed points,
        T = max_i [ m0 + K alpha ]_i = max_i [ y_i - (noise + jitter) * alpha_i ],
  where alpha = C^-1 (y - m0) and C = K + (noise + jitter) I (the identity follows from
  C alpha = y - m0). Both sides of the comparison are then latent values.
    - small fitted noise: T equals the best raw score, the previous behaviour;
    - rough scores: T drops to what the surrogate believes the best region is worth,
      and rows with a good predicted mean win over far rows.
  T is clipped to the observed range and never exceeds the best raw score, so the change
  can only lower the target. Any numerical problem returns the best raw score.
  Worked example (standardized units, raw best 1.8, its posterior mean 1.3):
      candidate (mean, sd)           before     after
      beside cluster (1.2, 0.2)      0.00008    0.040
      mid-distance   (0.8, 0.5)      0.0042     0.042
      far            (-0.2, 1.0)     0.0085     0.029
  PLUGIN_INCUMBENT = False switches the change off.

Unchanged:
  0. Inputs: each column is an equal blend of its scaled value and its dense rank among
     the distinct pool values (falls back to raw inputs on any problem).
  1. Scores: soft-compress the low tail (monotone, scale-free), then standardize.
  2. Surrogate: Matern-5/2 kernel, one lengthscale per feature (ARD), unit signal
     variance, learned noise, constant mean m with prior m ~ N(0, MEAN_PRIOR_VAR)
     set to its posterior mode (a correlation-weighted mean, clipped to the observed
     range). Hyperparameters by MAP (L-BFGS-B, analytic gradient, two starts, hard
     iteration caps) with weak log-normal priors.
  3. Acquisition: log expected improvement, evaluated on every pending configuration
     in chunks (cost linear in pending rows).
  4. Degenerate case (all observed scores equal): pick the pending configuration
     farthest from everything tried.
  5. Any numerical failure falls back to the nearest-neighbour rule, then to a seeded
     random index, so a valid index is always returned.

Constants (reasons do not depend on the development tasks):
  MEAN_PRIOR_VAR 1.0: scores are standardized, so the sample mean is 0 with unit spread;
             the mean of the whole pool is unlikely to lie more than about one observed
             standard deviation from it. A non-positive value switches the estimate off.
  RANK_WEIGHT 0.5: an equal blend keeps apart any two points that either the scaled value
             or the rank keeps apart, and is the identity for evenly spread columns.
  GRID_ROWS  40000: rows used to build the per-column level grid (strided subsample).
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

PLUGIN_INCUMBENT = True

MEAN_PRIOR_VAR = 1.0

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


def _const_mean(s, y):
    """Posterior mode of the constant mean m under the prior m ~ N(0, MEAN_PRIOR_VAR).

    s: (k,) vector C^-1 1, y: (k,) standardized scores.
        m = (s . y) / (sum(s) + 1 / MEAN_PRIOR_VAR), clipped to [min(y), max(y)].
    Returns 0.0 when switched off or on any numerical problem.
    """
    try:
        if not (MEAN_PRIOR_VAR > 0.0):
            return 0.0
        tot = float(np.sum(s))
        num = float(np.dot(s, y))
        if not (np.isfinite(tot) and np.isfinite(num)) or tot <= 0.0:
            return 0.0
        m = num / (tot + 1.0 / MEAN_PRIOR_VAR)
        m = min(max(m, float(np.min(y))), float(np.max(y)))
        if not np.isfinite(m):
            return 0.0
        return float(m)
    except Exception:
        return 0.0


def _incumbent_level(y, alpha, noise_tot):
    """Level that expected improvement is measured against.

    y: (k,) standardized scores, alpha: (k,) vector C^-1 (y - m0), noise_tot: the scalar
    added to the kernel diagonal (noise variance plus jitter). The posterior mean at the
    observed points is m0 + K alpha = y - noise_tot * alpha. The level is its maximum,
    clipped to [min(y), max(y)], so it never exceeds the best raw score.
    Returns the best raw score when switched off or on any numerical problem.
    """
    raw = float(np.max(y))
    try:
        if not PLUGIN_INCUMBENT:
            return raw
        mu_obs = y - float(noise_tot) * alpha
        if mu_obs.shape != y.shape or not np.all(np.isfinite(mu_obs)):
            return raw
        t = float(np.max(mu_obs))
        lo = float(np.min(y))
        t = min(max(t, lo), raw)
        if not np.isfinite(t):
            return raw
        return float(t)
    except Exception:
        return raw


def _nll(theta, D, y, mu_l):
    """Negative log posterior (up to a constant) and its gradient.

    theta = [log lengthscale_1..d, log noise variance]; D has shape (d, k, k) holding
    per-feature squared differences between observed points. The constant mean is
    profiled out: it is set to its posterior mode for the given theta, so the gradient
    with respect to theta is the fixed-mean gradient evaluated on the residual.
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
    Kinv = cho_solve((L, True), eye, check_finite=False)
    m0 = _const_mean(Kinv.sum(axis=1), y)
    r = y - m0
    alpha = cho_solve((L, True), r, check_finite=False)
    val = 0.5 * float(r @ alpha) + float(np.log(np.diag(L)).sum())
    if MEAN_PRIOR_VAR > 0.0:
        val += 0.5 * m0 * m0 / MEAN_PRIOR_VAR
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
    """Posterior mean and latent variance at candidate rows Xc, plus the incumbent level.

    The mean is m0 + k(x)' C^-1 (y - m0) with m0 the estimated constant mean, so far from
    all observations the prediction returns to m0 instead of the sample mean.
    Returns (mu, var, best): mu and var have shape (m,), best is a float (see
    _incumbent_level). Work is chunked and linear in the number of candidate rows.
    """
    k, d = Xo.shape
    inv_l = np.exp(-theta[:d])
    noise = math.exp(float(theta[d]))
    A = Xo * inv_l
    dA = A[:, None, :] - A[None, :, :]
    K = _matern((dA * dA).sum(-1))
    eye = np.eye(k)
    L = None
    noise_tot = noise + JITTER
    for jit in (JITTER, 1e-6, 1e-4, 1e-2):
        try:
            L = np.linalg.cholesky(K + (noise + jit) * eye)
            noise_tot = noise + jit
            break
        except np.linalg.LinAlgError:
            L = None
    if L is None:
        raise np.linalg.LinAlgError("kernel matrix not positive definite")
    m0 = 0.0
    try:
        s1 = cho_solve((L, True), np.ones(k, dtype=float), check_finite=False)
        m0 = _const_mean(s1, y)
    except Exception:
        m0 = 0.0
    alpha = cho_solve((L, True), y - m0, check_finite=False)
    best = _incumbent_level(y, alpha, noise_tot)
    a2 = (A * A).sum(1)
    m = Xc.shape[0]
    mu = np.empty(m, dtype=float)
    var = np.empty(m, dtype=float)
    for s in range(0, m, CHUNK):
        t = min(s + CHUNK, m)
        B = Xc[s:t] * inv_l
        r2 = (B * B).sum(1)[:, None] + a2[None, :] - 2.0 * (B @ A.T)
        Ks = _matern(r2)
        mu[s:t] = m0 + Ks @ alpha
        V = solve_triangular(L, Ks.T, lower=True, check_finite=False)
        var[s:t] = 1.0 - (V * V).sum(0)
    var = np.maximum(var, 1e-10)
    return mu, var, best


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

    # Input warp; any problem leaves the raw inputs in place.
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
    mu, var, best = _posterior(Wo, z, Wc, theta)
    if not np.isfinite(best):
        best = float(z.max())
    sigma = np.sqrt(var)
    acq = _log_ei(mu, sigma, float(best))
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
