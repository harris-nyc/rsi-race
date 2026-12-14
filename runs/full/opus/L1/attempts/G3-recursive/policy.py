"""Generation 2 search policy: GP expected improvement on rank-transformed scores, with
empirical-CDF (rank) warping of the input features over the whole candidate table.

Failure addressed: features are min-max scaled to [0, 1] from the configurations. When a
hyperparameter is spread on a skewed or log-like scale but stored linearly, almost every
configuration lands in a tiny interval near one end, such as 0.00-0.01. The GP sees these
configurations as practically identical in that coordinate, and its Matern lengthscales
(prior median ~ 4*sqrt(d)) cannot resolve them. The search then treats a meaningful
hyperparameter as constant and keeps sampling one region whose scores repeat.
Dev trace D11 shows this: two columns are 0.00/0.01 for nearly all picks, 8 of 25 picks
return the identical score, and the incumbent never moves from the warm start.

Change (one coherent input transform; the surrogate and acquisition are unchanged):
  * Each feature is replaced by its average-rank (mid-rank) empirical CDF computed over ALL
    configurations in the table (observed + pending, i.e. the same set on every call), then
    rescaled to [0, 1]. This is the nonparametric analogue of input warping and the input-side
    twin of the output copula already in use. It is monotone, so the ordering of every feature
    is preserved. Binary and one-hot columns map back to {0, 1}, so they are unchanged. A
    column whose values are evenly spread is close to the identity, so tasks without skewed
    features should barely change. Bunched columns are spread by population.
  * Single-level columns are dropped, as before.
  * If warping raises, the raw-feature path is used. Any GP exception falls back to the 1-NN rule,
    then to a seeded random index.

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
    Consecutive levels are spaced by the mean of their counts, so the spacing follows the
    population rather than the raw scale. Two-level columns map to exactly {0, 1}.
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
