"""Generation 4 search policy: GP expected improvement on rank-transformed scores, with
empirical-CDF (rank) warping of the input features, weighted by the probability that a
candidate does NOT land on a recurring score plateau.

Failure addressed: in many hyperparameter tables a whole region of the space returns the
exact same recorded score, for example a degenerate model that always predicts the same
thing. A stationary GP shares one set of lengthscales and one signal variance over the whole
space. It cannot represent "flat here, varying there". It keeps expecting variation inside
the flat region and spends picks on new combinations of the other features there. Every such
pick returns the identical score and cannot improve the incumbent.
Dev trace D11 shows this: 13 of 25 picks return one identical score, which is below the
incumbent. All of them share one feature in its upper range while the other features vary
widely. The incumbent stalls from trial 1 to trial 13.

Change (one coherent decision-theoretic correction; the surrogate is unchanged):
  * Model each outcome as a mixture: with probability p(x) the configuration lands on the
    plateau value v, otherwise its score follows the GP. Landing on v gives improvement
    max(0, v - best) = 0, because v <= best. So EI(x) = (1 - p(x)) * EI_gp(x), which is
    the same structure as EI times probability of feasibility in constrained BO.
  * Trigger: a score value recorded for at least 3 distinct observed configurations, with at
    least 2 observations off the plateau. A single coincidental pair does not trigger it.
    Until the trigger fires, the policy is identical to the previous generation.
  * p(x) is the posterior mean of a second GP fitted to the plateau indicator, using the same
    warped inputs, kernel, priors and MAP fit. This is least-squares probabilistic
    classification. The mean is clipped to [0, 1]. Away from the data it reverts to the base
    rate, which is a uniform factor and does not change the argmax.
  * Any exception in the plateau step leaves the previous acquisition untouched.

Constants are published defaults or numerical safeguards. None were tuned to any task.
"""
import math
import numpy as np
from scipy.linalg import cholesky, cho_solve, solve_triangular
from scipy.optimize import minimize
from scipy.special import ndtr, ndtri, erfcx

SQ5 = math.sqrt(5.0)
LOG_2PI = math.log(2.0 * math.pi)
SQRT_2PI = math.sqrt(2.0 * math.pi)
SQRT_HALF_PI = math.sqrt(0.5 * math.pi)
INV_SQRT2 = 1.0 / math.sqrt(2.0)

LS_MU0 = math.sqrt(2.0)          # dimension-scaled lengthscale prior (log-space mean offset)
LS_SIG = math.sqrt(3.0)          # its log-space std (broad)
SF2_PRIOR_SIG = 1.0              # signal variance prior: log sf2 ~ N(0, 1) on standardized targets
SN2_PRIOR_MU = math.log(1e-2)    # noise prior: small noise relative to unit signal
SN2_PRIOR_SIG = 2.0
LOG_LS_BOUNDS = (math.log(1e-2), math.log(1e2))
LOG_SF2_BOUNDS = (math.log(0.05), math.log(20.0))
LOG_SN2_BOUNDS = (math.log(1e-6), math.log(1.0))
JITTER = 1e-8
MAXITER = 80
MAXFUN = 200
ROUND_DEC = 12                   # merge float-noise duplicates before ranking features
PLATEAU_MIN = 3                  # smallest repeat count that is not a coincidental pair
PLATEAU_MIN_OFF = 2              # need at least two off-plateau points to contrast against
P_FLOOR = 1e-3                   # numerical floor on 1 - p so logs stay finite


def _avg_rank(y):
    k = y.shape[0]
    order = np.argsort(y, kind="mergesort")
    ys = y[order]
    ranks = np.empty(k, dtype=float)
    i = 0
    while i < k:
        j = i
        while j + 1 < k and ys[j + 1] == ys[i]:
            j += 1
        ranks[order[i:j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    return ranks


def _copula(y):
    k = y.shape[0]
    if k < 2 or not (np.max(y) > np.min(y)):
        return None
    r = _avg_rank(y)
    z = ndtri((r - 0.5) / k)
    s = float(z.std())
    if not np.isfinite(s) or s < 1e-12:
        return None
    return (z - z.mean()) / s


def _warp_inputs(Xo, Xp):
    """Mid-rank empirical CDF of each column over observed + pending rows, rescaled to [0, 1].

    Returns (warped observed, warped pending, keep mask). Columns with a single level are dropped.
    """
    k = Xo.shape[0]
    allX = np.vstack([Xo, Xp])
    n, d = allX.shape
    W = np.zeros((n, d), dtype=float)
    keep = np.zeros(d, dtype=bool)
    for j in range(d):
        col = np.round(allX[:, j], ROUND_DEC)
        u, inv, cnt = np.unique(col, return_inverse=True, return_counts=True)
        if u.shape[0] < 2:
            continue
        cnt = cnt.astype(float)
        mid = np.cumsum(cnt) - 0.5 * (cnt - 1.0)      # average 1-based rank of each level
        span = float(mid[-1] - mid[0])
        if not (span > 0.0):
            continue
        v = (mid - mid[0]) / span
        W[:, j] = v[np.asarray(inv).ravel()]
        keep[j] = True
    return W[:k][:, keep], W[k:][:, keep], keep


def _nll_factory(Dsq, z, mu_ls):
    k = Dsq.shape[0]
    d = Dsq.shape[2]
    I = np.eye(k)
    bad = (1e10, np.zeros(d + 2))

    def f(theta):
        ll = theta[:d]
        lsf = float(theta[d])
        lsn = float(theta[d + 1])
        S = Dsq * np.exp(-2.0 * ll)                 # (k, k, d) scaled squared diffs
        r2 = S.sum(axis=2)
        s = SQ5 * np.sqrt(np.maximum(r2, 0.0))
        e = np.exp(-s)
        sf2 = math.exp(lsf)
        sn2 = math.exp(lsn)
        Kf = sf2 * (1.0 + s + (5.0 / 3.0) * r2) * e
        K = Kf + (sn2 + JITTER) * I
        try:
            L = cholesky(K, lower=True, check_finite=False)
        except Exception:
            return bad
        a = cho_solve((L, True), z, check_finite=False)
        Kinv = cho_solve((L, True), I, check_finite=False)
        W = np.outer(a, a) - Kinv
        nll = 0.5 * float(z @ a) + float(np.log(np.diag(L)).sum())
        # dK/dlog(ell_j) = (5/3) sf2 (1 + sqrt5 r) exp(-sqrt5 r) * D_j^2 / ell_j^2
        G = (5.0 / 3.0) * sf2 * (1.0 + s) * e
        g = np.empty(d + 2)
        g[:d] = -0.5 * np.einsum("ab,abj->j", W * G, S)
        g[d] = -0.5 * float(np.sum(W * Kf))
        g[d + 1] = -0.5 * float(np.trace(W)) * sn2
        dl = (ll - mu_ls) / LS_SIG
        nll += 0.5 * float(dl @ dl)
        g[:d] += dl / LS_SIG
        nll += 0.5 * (lsf / SF2_PRIOR_SIG) ** 2
        g[d] += lsf / (SF2_PRIOR_SIG ** 2)
        dn = (lsn - SN2_PRIOR_MU) / SN2_PRIOR_SIG
        nll += 0.5 * dn * dn
        g[d + 1] += dn / SN2_PRIOR_SIG
        if not np.isfinite(nll) or not np.all(np.isfinite(g)):
            return bad
        return float(nll), g

    return f


def _fit(Xo, z):
    k, d = Xo.shape
    diff = Xo[:, None, :] - Xo[None, :, :]
    Dsq = diff * diff
    mu_ls = LS_MU0 + 0.5 * math.log(d)
    f = _nll_factory(Dsq, z, mu_ls)
    bounds = [LOG_LS_BOUNDS] * d + [LOG_SF2_BOUNDS, LOG_SN2_BOUNDS]
    lo = np.array([b[0] for b in bounds])
    hi = np.array([b[1] for b in bounds])
    starts = []
    for ls0 in (mu_ls, mu_ls - LS_SIG):
        x0 = np.concatenate([np.full(d, ls0), [0.0, SN2_PRIOR_MU]])
        starts.append(np.clip(x0, lo, hi))
    best_x = starts[0]
    best_v = f(best_x)[0]
    for x0 in starts:
        try:
            res = minimize(f, x0, jac=True, method="L-BFGS-B", bounds=bounds,
                           options={"maxiter": MAXITER, "maxfun": MAXFUN})
            x = np.clip(np.asarray(res.x, dtype=float), lo, hi)
            v = f(x)[0]
            if np.isfinite(v) and v < best_v:
                best_x, best_v = x, v
        except Exception:
            continue
    return best_x


def _posterior(Xo, z, Xp, theta):
    k, d = Xo.shape
    ell = np.exp(theta[:d])
    sf2 = math.exp(float(theta[d]))
    sn2 = math.exp(float(theta[d + 1]))
    A = Xo / ell
    B = Xp / ell
    diff = A[:, None, :] - A[None, :, :]
    r2o = (diff * diff).sum(axis=2)
    so = SQ5 * np.sqrt(r2o)
    K = sf2 * (1.0 + so + (5.0 / 3.0) * r2o) * np.exp(-so) + (sn2 + JITTER) * np.eye(k)
    L = cholesky(K, lower=True, check_finite=False)
    alpha = cho_solve((L, True), z, check_finite=False)
    a2 = (A * A).sum(axis=1)
    r2 = (B * B).sum(axis=1)[:, None] + a2[None, :] - 2.0 * (B @ A.T)
    r2 = np.maximum(r2, 0.0)
    s = SQ5 * np.sqrt(r2)
    Ks = sf2 * (1.0 + s + (5.0 / 3.0) * r2) * np.exp(-s)       # (m, k)
    mu = Ks @ alpha
    V = solve_triangular(L, Ks.T, lower=True, check_finite=False)  # (k, m)
    var = np.maximum(sf2 - (V * V).sum(axis=0), 1e-10 * sf2)
    return mu, np.sqrt(var)


def _log_ei(mu, sd, best):
    u = (mu - best) / sd
    out = np.empty_like(u)
    pos = u >= 0.0
    neg = ~pos
    with np.errstate(all="ignore"):
        up = u[pos]
        out[pos] = np.log(up * ndtr(up) + np.exp(-0.5 * up * up) / SQRT_2PI)
        un = u[neg]
        # h(u) = phi(u) * (1 + u * Phi(u)/phi(u)),  Phi/phi = sqrt(pi/2) * erfcx(-u/sqrt2)
        ratio = 1.0 + un * SQRT_HALF_PI * erfcx(-un * INV_SQRT2)
        ratio = np.maximum(ratio, 1e-300)
        out[neg] = -0.5 * un * un - 0.5 * LOG_2PI + np.log(ratio)
    return out + np.log(sd)


def _plateau_mask(y):
    """Boolean mask of observations whose score equals the most repeated value, or None.

    Fires only if that value occurs at least PLATEAU_MIN times and at least PLATEAU_MIN_OFF
    observations lie off it. If several values share the top count, all of them form the plateau.
    """
    k = y.shape[0]
    if k < PLATEAU_MIN + PLATEAU_MIN_OFF:
        return None
    u, inv, cnt = np.unique(y, return_inverse=True, return_counts=True)
    c = int(cnt.max())
    if c < PLATEAU_MIN:
        return None
    lvl = cnt == c
    mask = lvl[np.asarray(inv).ravel()]
    n_on = int(mask.sum())
    if k - n_on < PLATEAU_MIN_OFF:
        return None
    return mask


def _log_not_plateau(Wo, y, Wp):
    """log(1 - p(x)) where p is a GP label-regression estimate of landing on the plateau."""
    mask = _plateau_mask(y)
    if mask is None:
        return None
    t = mask.astype(float)
    tm = float(t.mean())
    ts = float(t.std())
    if not (ts > 1e-12):
        return None
    zt = (t - tm) / ts
    th = _fit(Wo, zt)
    mu_t, _ = _posterior(Wo, zt, Wp, th)
    p = np.clip(tm + ts * mu_t, 0.0, 1.0)
    out = np.log(np.maximum(1.0 - p, P_FLOOR))
    if not np.all(np.isfinite(out)):
        return None
    return out


def _maximin(Xo, Xp, tie):
    a2 = (Xo * Xo).sum(axis=1)
    d2 = (Xp * Xp).sum(axis=1)[:, None] + a2[None, :] - 2.0 * (Xp @ Xo.T)
    dmin = np.maximum(d2, 0.0).min(axis=1)
    return int(np.argmax(dmin + tie))


def _raw_keep(Xo, Xp):
    allX = np.vstack([Xo, Xp])
    span = allX.max(axis=0) - allX.min(axis=0)
    keep = span > 1e-12
    return Xo[:, keep], Xp[:, keep], keep


def _suggest_gp(Xo, y, Xp, rng):
    m = Xp.shape[0]
    tie = 1e-9 * rng.random(m)
    try:
        Wo, Wp, keep = _warp_inputs(Xo, Xp)
        if not (np.all(np.isfinite(Wo)) and np.all(np.isfinite(Wp))):
            raise ValueError("non-finite warped inputs")
    except Exception:
        Wo, Wp, keep = _raw_keep(Xo, Xp)
    if not np.any(keep):
        return int(np.argmax(tie))
    z = _copula(y)
    if z is None:
        return _maximin(Wo, Wp, tie)
    theta = _fit(Wo, z)
    mu, sd = _posterior(Wo, z, Wp, theta)
    lei = _log_ei(mu, sd, float(z.max()))
    lei = np.where(np.isfinite(lei), lei, -np.inf)
    if not np.any(np.isfinite(lei)):
        raise ValueError("no finite acquisition value")
    # Plateau weighting: EI(x) = (1 - p(x)) * EI_gp(x). Inactive unless a score recurs.
    try:
        lp = _log_not_plateau(Wo, y, Wp)
        if lp is not None and lp.shape == lei.shape:
            acq = lei + lp
            if np.any(np.isfinite(acq)):
                lei = np.where(np.isfinite(acq), acq, -np.inf)
    except Exception:
        pass
    return int(np.argmax(lei + tie))


def _fallback_1nn(Xo, y, Xp, rng):
    d = (Xp * Xp).sum(1)[:, None] + (Xo * Xo).sum(1)[None, :] - 2.0 * Xp @ Xo.T
    pred = y[np.argmin(d, axis=1)]
    pred = pred + 1e-12 * rng.random(len(pred))
    return int(np.argmax(pred))


def suggest(X_observed, y_observed, X_pending, seed):
    Xp = np.atleast_2d(np.asarray(X_pending, dtype=float))
    m = Xp.shape[0]
    if m <= 1:
        return 0
    Xo = np.atleast_2d(np.asarray(X_observed, dtype=float))
    Xp = np.nan_to_num(Xp, nan=0.5, posinf=1.0, neginf=0.0)
    Xo = np.nan_to_num(Xo, nan=0.5, posinf=1.0, neginf=0.0)
    y = np.asarray(y_observed, dtype=float).ravel()
    fin = np.isfinite(y)
    if np.any(fin):
        y = np.where(fin, y, y[fin].min())
    else:
        y = np.zeros_like(y)
    try:
        idx = _suggest_gp(Xo, y, Xp, np.random.default_rng(seed))
        if 0 <= idx < m:
            return int(idx)
    except Exception:
        pass
    try:
        idx = _fallback_1nn(Xo, y, Xp, np.random.default_rng(seed))
        if 0 <= idx < m:
            return int(idx)
    except Exception:
        pass
    return int(np.random.default_rng(seed).integers(m))
