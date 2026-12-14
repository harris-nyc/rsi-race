"""Generation 2 search policy: GP expected improvement, restricted to a trust region around the incumbent.

Failure addressed (G1): the global GP-EI policy spends most trials at the extremes of a column's range.
The Matern GP uses a dimension-scaled lengthscale prior. With 5 to 30 points its lengthscales stay long,
so the posterior mean extrapolates trends towards the boundary and the posterior variance is largest
there. EI therefore keeps selecting corners and faces, far from the incumbent. In the two weakest dev
traces, 23/25 and 22/25 picks sat at a column extreme, although the warm-start points were interior.
The incumbent's neighbourhood stayed almost unexplored. On a discrete or noisy table the policy also
re-sampled one score plateau many times, and early trials stalled for 5 to 10 steps on several tasks.

Change (one coherent mechanism, the published trust-region BO rule):
  * The GP surrogate and log-EI are unchanged and fitted on all observations.
  * The EI argmax is taken only over pending rows inside a box centred on the incumbent. When several
    rows tie for the best score, the centre is the one with the highest GP posterior mean.
  * Box half-width per feature is 0.5 * L * w_i. w_i are the GP lengthscales normalised to geometric
    mean 1, so irrelevant features (long lengthscale) stay free and relevant ones are held near the
    incumbent.
  * L follows the published trust-region defaults: L_init 0.8, L_max 1.6, L_min 0.5^7 (reset to L_init),
    doubling after 3 consecutive improvements and halving after max(4, d) consecutive non-improvements.
    Policies are stateless, so L is rebuilt from the order of the observed rows: first 5 rows are the
    warm start, later rows are trials in order. An improvement must exceed 1e-3 of the observed score
    range, the published relative tolerance made scale-free.
  * If the box contains no pending row, it is doubled until it does. If anything in the trust-region
    step fails, the policy uses plain global EI (G1 behaviour). All-equal scores still use maximin.
  * Any exception falls back to 1-NN greedy, then to a seeded random index.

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

# Trust-region defaults (published trust-region BO settings, batch size 1)
N_INIT = 5
TR_L_INIT = 0.8
TR_L_MAX = 1.6
TR_L_MIN = 0.5 ** 7
TR_SUCC_TOL = 3
TR_FAIL_MIN = 4
TR_IMPROVE_TOL = 1e-3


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


def _maximin(Xo, Xp, tie):
    a2 = (Xo * Xo).sum(axis=1)
    d2 = (Xp * Xp).sum(axis=1)[:, None] + a2[None, :] - 2.0 * (Xp @ Xo.T)
    dmin = np.maximum(d2, 0.0).min(axis=1)
    return int(np.argmax(dmin + tie))


def _tr_length(y, d):
    """Rebuild the trust-region side length from the chronological order of observations.

    Assumes rows are in evaluation order, first N_INIT being the warm start. If that assumption
    is wrong the result is still a length in [TR_L_MIN, TR_L_MAX], so the policy stays valid.
    """
    k = int(y.shape[0])
    n0 = min(N_INIT, k)
    if n0 < 1:
        return TR_L_INIT
    fail_tol = max(TR_FAIL_MIN, int(d))
    L = TR_L_INIT
    succ = 0
    fail = 0
    best = float(np.max(y[:n0]))
    for t in range(n0, k):
        yt = float(y[t])
        prev = y[:t]
        span = float(np.max(prev) - np.min(prev))
        if yt > best + TR_IMPROVE_TOL * span:
            succ += 1
            fail = 0
        else:
            fail += 1
            succ = 0
        if succ >= TR_SUCC_TOL:
            L = min(2.0 * L, TR_L_MAX)
            succ = 0
        elif fail >= fail_tol:
            L = 0.5 * L
            fail = 0
        if L < TR_L_MIN:
            L = TR_L_INIT
        if yt > best:
            best = yt
    return L


def _trust_region_mask(Xo, y, z, Xp, theta):
    d = Xo.shape[1]
    L = _tr_length(y, d)
    ell = np.exp(np.asarray(theta[:d], dtype=float))
    if not np.all(np.isfinite(ell)) or np.any(ell <= 0.0):
        return None
    w = ell / float(ell.mean())
    w = w / math.exp(float(np.mean(np.log(w))))
    if not np.all(np.isfinite(w)) or np.any(w <= 0.0):
        return None
    top = np.flatnonzero(y >= np.max(y))
    if top.size == 0:
        return None
    if top.size > 1:
        mu_t, _ = _posterior(Xo, z, Xo[top], theta)
        c = Xo[int(top[int(np.argmax(mu_t))])]
    else:
        c = Xo[int(top[0])]
    cheb = np.max(np.abs(Xp - c[None, :]) / w[None, :], axis=1)   # scaled Chebyshev distance
    if not np.any(np.isfinite(cheb)):
        return None
    cmin = float(np.min(cheb[np.isfinite(cheb)]))
    half = 0.5 * L
    it = 0
    while half + 1e-12 < cmin and it < 64:      # expand until the box holds a pending row
        half *= 2.0
        it += 1
    mask = cheb <= half + 1e-12
    if not np.any(mask):
        return None
    return mask


def _suggest_gp(Xo, y, Xp, rng):
    m = Xp.shape[0]
    tie = 1e-9 * rng.random(m)
    allX = np.vstack([Xo, Xp])
    span = allX.max(axis=0) - allX.min(axis=0)
    keep = span > 1e-12
    if not np.any(keep):
        return int(np.argmax(tie))
    Xo = Xo[:, keep]
    Xp = Xp[:, keep]
    z = _copula(y)
    if z is None:
        return _maximin(Xo, Xp, tie)
    theta = _fit(Xo, z)
    mu, sd = _posterior(Xo, z, Xp, theta)
    lei = _log_ei(mu, sd, float(z.max()))
    lei = np.where(np.isfinite(lei), lei, -np.inf)
    if not np.any(np.isfinite(lei)):
        raise ValueError("no finite acquisition value")
    score = lei + tie
    try:
        mask = _trust_region_mask(Xo, y, z, Xp, theta)
        if mask is not None:
            loc = np.where(mask, score, -np.inf)
            if np.any(np.isfinite(loc)):
                return int(np.argmax(loc))
    except Exception:
        pass
    return int(np.argmax(score))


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
