"""Generation 2 search policy: GP expected improvement on rank-transformed scores, with
per-dimension lengthscales (ARD) once the data can support them.

Failure addressed (seen in the G1 dev traces): the isotropic kernel treats every varying
column as equally relevant. Suppose a column has no effect on the score inside a plateau.
Moving along that column still looks like exploration: the predicted mean is near the
incumbent and the posterior variance is high. So expected improvement keeps proposing
configurations that differ only in irrelevant columns. In the weakest dev trace, 10 of 25
picks returned exactly the same score while sliding along two columns. No new information
was gained and the incumbent did not move.

Mechanism of this revision:
  * The G1 isotropic fit (copula-transformed scores, Matern-5/2, grid marginal likelihood)
    is kept unchanged and serves as the starting point and the fallback.
  * Per-dimension log-lengthscales and the noise level are fitted only when the observations
    outnumber the parameters (k >= varying columns + 2). They are fitted as a MAP estimate
    under a log-normal shrinkage prior centred on the isotropic lengthscale.
  * The optimizer is a projected, accept-only-if-better gradient ascent that starts from the
    isotropic solution. Its result can never be worse than isotropic under the ARD objective.
    A numerical or derivation error therefore degrades to G1 behaviour.
  * A column whose variation does not change the score gets a long lengthscale, so moving
    along it no longer creates uncertainty. Exploration then goes to directions that matter.
  * A column that is constant among observed rows has zero likelihood gradient. It keeps the
    isotropic lengthscale, so untried categories and regions still carry uncertainty.
  * No scipy.optimize import (import cost); only linalg and special, as in G1.
Every numerical path is guarded: isotropic fallback, then 1-NN greedy, then a seeded random
index.
"""
import numpy as np
from scipy.linalg import cholesky, solve_triangular
from scipy.special import ndtr, ndtri

# Fixed, generic constants (chosen a priori, not tuned to any task):
LS_GRID_REL = np.exp(np.linspace(np.log(0.03), np.log(2.0), 14))  # x sqrt(d_eff)
NOISE_GRID = (1e-4, 1e-2, 1e-1)   # noise variance relative to unit signal variance
LS_PRIOR_CENTER = 0.3             # prior median lengthscale, units of sqrt(d_eff)
LS_PRIOR_SD = 1.5                 # prior sd of log lengthscale (weak)
ARD_PRIOR_SD = 1.0                # shrinkage of per-dim log-lengthscale toward isotropic
ARD_LOG_RANGE = 3.0               # per-dim lengthscale within e^{+-3} of isotropic value
ARD_MAX_ITERS = 80
NOISE_LOG_LO = float(np.log(1e-5))
NOISE_LOG_HI = float(np.log(1.0))
JITTER = 1e-8
CHUNK = 4096
_INV_SQRT_2PI = 1.0 / np.sqrt(2.0 * np.pi)
_S5 = float(np.sqrt(5.0))


def _sqdist(A, B):
    d2 = (A * A).sum(1)[:, None] + (B * B).sum(1)[None, :] - 2.0 * (A @ B.T)
    return np.maximum(d2, 0.0)


def _matern52(d2, ls):
    r = np.sqrt(d2) / ls
    s5r = _S5 * r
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


def _ard_obj(p, Xa, X2, z, th0, eye):
    """Penalized log marginal likelihood and its gradient.
    Parameters p = [log lengthscale per active column..., log noise variance]."""
    na = Xa.shape[1]
    th = p[:na]
    nz = float(np.exp(p[na]))
    ell = np.exp(th)
    Xs = Xa / ell
    d2 = _sqdist(Xs, Xs)
    r = np.sqrt(d2)
    e = np.exp(-_S5 * r)
    K = (1.0 + _S5 * r + (5.0 / 3.0) * d2) * e + (nz + JITTER) * eye
    L = cholesky(K, lower=True)
    a = solve_triangular(L, z, lower=True)
    alpha = solve_triangular(L.T, a, lower=False)
    Linv = solve_triangular(L, eye, lower=True)
    Kinv = Linv.T @ Linv
    W = np.outer(alpha, alpha) - Kinv
    # dK/dlog(ell_j) = (5/3)(1 + sqrt5 r) exp(-sqrt5 r) * (dx_j / ell_j)^2
    M = W * ((5.0 / 3.0) * (1.0 + _S5 * r) * e)
    S = M.sum(1)
    term = 2.0 * (S @ X2) - 2.0 * ((M @ Xa) * Xa).sum(0)
    dev = (th - th0) / ARD_PRIOR_SD
    f = (-0.5 * float(a @ a) - float(np.log(np.diag(L)).sum())
         - 0.5 * float(dev @ dev))
    g = np.empty(na + 1)
    g[:na] = 0.5 * term / (ell * ell) - dev / ARD_PRIOR_SD
    g[na] = 0.5 * nz * float(np.trace(W))
    return f, g


def _ard(Xo, z, ls0, nz0):
    """Return per-column lengthscales (length d) and noise. Falls back to isotropic."""
    k, d = Xo.shape
    ell_full = np.full(d, float(ls0))
    active = np.where(np.ptp(Xo, axis=0) > 1e-12)[0]
    na = int(active.size)
    if na < 2 or k < na + 2:
        return ell_full, float(nz0)
    Xa = Xo[:, active]
    X2 = Xa * Xa
    eye = np.eye(k)
    th0 = np.full(na, float(np.log(ls0)))
    lo = np.concatenate([th0 - ARD_LOG_RANGE, [NOISE_LOG_LO]])
    hi = np.concatenate([th0 + ARD_LOG_RANGE, [NOISE_LOG_HI]])
    p = np.clip(np.concatenate([th0, [float(np.log(max(nz0, 1e-12)))]]), lo, hi)
    try:
        f, g = _ard_obj(p, Xa, X2, z, th0, eye)
    except Exception:
        return ell_full, float(nz0)
    if not (np.isfinite(f) and np.all(np.isfinite(g))):
        return ell_full, float(nz0)
    t = 0.5
    for _ in range(ARD_MAX_ITERS):
        ge = g.copy()
        ge[(p <= lo + 1e-9) & (ge < 0)] = 0.0
        ge[(p >= hi - 1e-9) & (ge > 0)] = 0.0
        gmax = float(np.abs(ge).max())
        if gmax <= 1e-10:
            break
        q = np.clip(p + (t / gmax) * ge, lo, hi)
        ok = False
        try:
            fq, gq = _ard_obj(q, Xa, X2, z, th0, eye)
            ok = bool(np.isfinite(fq) and np.all(np.isfinite(gq)) and fq > f)
        except Exception:
            ok = False
        if ok:
            p, f, g = q, fq, gq
            t = min(1.5 * t, 1.0)
        else:
            t *= 0.5
            if t < 1e-3:
                break
    ell_full[active] = np.exp(p[:na])
    return ell_full, float(np.exp(p[na]))


def _min_sqdist(Xp, Xo):
    m = Xp.shape[0]
    out = np.empty(m)
    for s in range(0, m, CHUNK):
        out[s:s + CHUNK] = _sqdist(Xp[s:s + CHUNK], Xo).min(1)
    return out


def _gp_ei(Xo, y, Xp, rng):
    m = Xp.shape[0]
    k = Xo.shape[0]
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
    _, ls, nz, L = fit
    ell = np.full(Xo.shape[1], float(ls))
    try:
        ell2, nz2 = _ard(Xo, z, ls, nz)
        if np.all(np.isfinite(ell2)) and np.all(ell2 > 0) and np.isfinite(nz2):
            Xs2 = Xo / ell2
            K2 = _matern52(_sqdist(Xs2, Xs2), 1.0) + (nz2 + JITTER) * np.eye(k)
            L2 = cholesky(K2, lower=True)
            if np.all(np.isfinite(L2)):
                ell, L = ell2, L2
    except Exception:
        pass
    Xos = Xo / ell
    alpha = solve_triangular(L.T, solve_triangular(L, z, lower=True), lower=False)
    fbest = float(z.max())
    ei = np.empty(m)
    ucb = np.empty(m)
    for s in range(0, m, CHUNK):
        Ks = _matern52(_sqdist(Xp[s:s + CHUNK] / ell, Xos), 1.0)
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
