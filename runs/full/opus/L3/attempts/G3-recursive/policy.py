"""Generation 3 policy: GP expected improvement, averaged over two input scalings and two
mean structures (stationary only, and stationary plus a Bayesian linear trend).

Failure addressed (G2): stalls on a plateau while a monotone trend points away from it.
In the D03 trace the warm start holds three floor values and two tied plateau values. The
floor points sit at the high end of one feature and the plateau points sit lower. Trials 1
to 11 all returned the plateau value. Every pick kept that feature between 0.54 and 0.75,
next to the plateau points. The first pick below that range, at trial 12, found a higher
level. Improvements kept coming at low values of that feature.

A zero-mean stationary GP cannot extrapolate a trend. Away from the data its mean falls
back to the prior mean, which is below the incumbent. So EI keeps re-sampling the plateau
neighbourhood and never follows the slope from "floor" to "plateau" past the plateau.

Change: each representation (density-warped and raw min-max) is fit twice. One fit uses the
G2 kernel. The other adds a linear kernel sl2 * (4/d) * (x-c).(x'-c), with c the cube
centre. This term is a Bayesian linear mean with its weights integrated out. The 4/d factor
gives a prior trend variance of sl2 at the farthest corner, whatever d is. sl2 has its own
log-normal prior and is fit by MAP, with an analytic gradient, alongside the other
hyperparameters.

All fitted models (up to four) are weighted by exp(-MAP objective), as in G2. A trend only
gets weight when the data pay for it. Otherwise behaviour reverts to G2.

Unchanged: rank-normal score transform with tied average ranks, ARD Matern-5/2, ECDF
warp, maximin space filling when all scores tie, and the fallback chain
(GP -> 1-NN -> seeded random).

Cost: four fits of O(k^3 + k^2 d) per evaluation, with k <= 30, and four predictions of
O(m k d). This is roughly twice the G2 cost, still well under 1 s.
"""
import numpy as np
from scipy.linalg import solve_triangular, cho_solve
from scipy.optimize import minimize
from scipy.special import ndtr, ndtri
from scipy.stats import rankdata

_LOG2PI = float(np.log(2.0 * np.pi))
_INV_SQRT2PI = float(1.0 / np.sqrt(2.0 * np.pi))
JITTER = 1e-8

LS_SD = 1.0
SF_SD = 1.0
SN_MU = float(np.log(1e-2))
SN_SD = 2.0
LIN_MU = float(np.log(0.25))
LIN_SD = 2.0
LS_BOUNDS = (float(np.log(0.02)), float(np.log(50.0)))
SF_BOUNDS = (float(np.log(0.05)), float(np.log(20.0)))
SN_BOUNDS = (float(np.log(1e-6)), float(np.log(1.0)))
LIN_BOUNDS = (float(np.log(1e-4)), float(np.log(20.0)))
CENTER = 0.5


def _as2d(a):
    a = np.asarray(a, dtype=float)
    if a.ndim == 1:
        a = a.reshape(-1, 1)
    return np.nan_to_num(a, nan=0.0, posinf=1.0, neginf=0.0)


def _clean_y(y):
    y = np.asarray(y, dtype=float).ravel()
    fin = np.isfinite(y)
    if not fin.any():
        return np.zeros_like(y)
    return np.where(fin, y, y[fin].min())


def _rank_normal(y):
    k = len(y)
    r = rankdata(y, method="average")
    z = ndtri((r - 0.5) / k)
    z = z - z.mean()
    s = z.std()
    if not np.isfinite(s) or s < 1e-12:
        return None
    return z / s


def _ecdf_warp(Xall):
    """Per-column average-rank transform over all rows, rescaled to [0, 1]."""
    n, d = Xall.shape
    out = np.empty((n, d), dtype=float)
    for j in range(d):
        out[:, j] = rankdata(Xall[:, j], method="average")
    lo = out.min(0)
    hi = out.max(0)
    span = hi - lo
    span = np.where(span > 0, span, 1.0)
    return (out - lo) / span


def _prep(Xo, Xp):
    lo = np.minimum(Xo.min(0), Xp.min(0))
    hi = np.maximum(Xo.max(0), Xp.max(0))
    span = hi - lo
    keep = span > 1e-12
    if not keep.any():
        return None, None
    sp = span[keep]
    l0 = lo[keep]
    return (Xo[:, keep] - l0) / sp, (Xp[:, keep] - l0) / sp


def _sqdist(A, B):
    d = (A * A).sum(1)[:, None] + (B * B).sum(1)[None, :] - 2.0 * (A @ B.T)
    return np.maximum(d, 0.0)


def _kc(S):
    s = np.sqrt(5.0 * np.maximum(S, 0.0))
    return (1.0 + s + s * s / 3.0) * np.exp(-s)


def _fit(Xo, z, lin):
    """MAP fit. Returns (theta, objective) or None.

    theta = [log lengthscales (d), log sf2, log sn2] (+ [log sl2] if lin).
    """
    k, d = Xo.shape
    D2 = (Xo[:, None, :] - Xo[None, :, :]) ** 2
    mu0 = float(np.log(0.5) + 0.5 * np.log(d))
    I = np.eye(k)
    npar = d + 3 if lin else d + 2
    zeros = np.zeros(npar)
    if lin:
        Ac = Xo - CENTER
        LIN = (Ac @ Ac.T) * (4.0 / d)
    else:
        LIN = None

    def f(theta):
        ll = theta[:d]
        lsf = theta[d]
        lsn = theta[d + 1]
        inv = np.exp(-2.0 * ll)
        S = np.maximum(D2 @ inv, 0.0)
        s = np.sqrt(5.0 * S)
        e = np.exp(-s)
        Kc = (1.0 + s + s * s / 3.0) * e
        sf2 = np.exp(lsf)
        sn2 = np.exp(lsn)
        K = sf2 * Kc + (sn2 + JITTER) * I
        Klin = None
        if lin:
            Klin = np.exp(theta[d + 2]) * LIN
            K = K + Klin
        try:
            L = np.linalg.cholesky(K)
        except np.linalg.LinAlgError:
            return 1e10, zeros.copy()
        alpha = cho_solve((L, True), z)
        Kinv = cho_solve((L, True), I)
        nll = 0.5 * float(z @ alpha) + float(np.log(np.diag(L)).sum()) + 0.5 * k * _LOG2PI
        W = np.outer(alpha, alpha) - Kinv
        G = (sf2 * 5.0 / 3.0) * (1.0 + s) * e
        g_ll = -0.5 * np.einsum("ab,abj->j", W * G, D2) * inv
        g_sf = -0.5 * float(np.sum(W * (sf2 * Kc)))
        g_sn = -0.5 * sn2 * float(np.trace(W))
        nll += 0.5 * float(np.sum(((ll - mu0) / LS_SD) ** 2))
        nll += 0.5 * (lsf / SF_SD) ** 2 + 0.5 * ((lsn - SN_MU) / SN_SD) ** 2
        g_ll = g_ll + (ll - mu0) / LS_SD ** 2
        g_sf += lsf / SF_SD ** 2
        g_sn += (lsn - SN_MU) / SN_SD ** 2
        if lin:
            lsl = theta[d + 2]
            g_lin = -0.5 * float(np.sum(W * Klin)) + (lsl - LIN_MU) / LIN_SD ** 2
            nll += 0.5 * ((lsl - LIN_MU) / LIN_SD) ** 2
            grad = np.concatenate([g_ll, [g_sf, g_sn, g_lin]])
        else:
            grad = np.concatenate([g_ll, [g_sf, g_sn]])
        if not np.isfinite(nll) or not np.all(np.isfinite(grad)):
            return 1e10, zeros.copy()
        return float(nll), grad

    bounds = [LS_BOUNDS] * d + [SF_BOUNDS, SN_BOUNDS]
    if lin:
        bounds = bounds + [LIN_BOUNDS]
    lo = np.array([b[0] for b in bounds])
    hi = np.array([b[1] for b in bounds])
    tail = [0.0, SN_MU, LIN_MU] if lin else [0.0, SN_MU]
    best_f, best_x = np.inf, None
    for off in (0.0, -1.0, 1.0):
        x0 = np.clip(np.concatenate([np.full(d, mu0 + off), np.array(tail, float)]), lo, hi)
        try:
            res = minimize(f, x0, jac=True, method="L-BFGS-B", bounds=bounds,
                           options={"maxiter": 80})
            xx = np.clip(np.asarray(res.x, float), lo, hi)
            fx = float(f(xx)[0])
        except Exception:
            fx, xx = f(x0)[0], x0
        if np.isfinite(fx) and fx < best_f:
            best_f, best_x = fx, xx
    if best_x is None or not np.isfinite(best_f) or best_f >= 1e10:
        return None
    return best_x, float(best_f)


def _posterior(Xo, z, Xp, theta, lin):
    d = Xo.shape[1]
    ls = np.exp(theta[:d])
    sf2 = float(np.exp(theta[d]))
    sn2 = float(np.exp(theta[d + 1]))
    A = Xo / ls
    B = Xp / ls
    K = sf2 * _kc(_sqdist(A, A)) + (sn2 + JITTER) * np.eye(len(A))
    Ks = sf2 * _kc(_sqdist(B, A))
    prior_var = np.full(Xp.shape[0], sf2)
    if lin:
        c = float(np.exp(theta[d + 2])) * (4.0 / d)
        Ac = Xo - CENTER
        Bc = Xp - CENTER
        K = K + c * (Ac @ Ac.T)
        Ks = Ks + c * (Bc @ Ac.T)
        prior_var = prior_var + c * (Bc * Bc).sum(1)
    L = np.linalg.cholesky(K)
    alpha = cho_solve((L, True), z)
    mu = Ks @ alpha
    V = solve_triangular(L, Ks.T, lower=True)
    var = np.maximum(prior_var - (V * V).sum(0), 1e-12)
    return mu, np.sqrt(var)


def _ei(mu, sd, best):
    sd = np.maximum(sd, 1e-9)
    u = (mu - best) / sd
    return np.maximum(sd * (u * ndtr(u) + _INV_SQRT2PI * np.exp(-0.5 * u * u)), 0.0)


def _tiebreak(score, rng):
    score = np.nan_to_num(np.asarray(score, float), nan=-np.inf, posinf=np.inf, neginf=-np.inf)
    fin = np.isfinite(score)
    if not fin.any():
        return int(rng.integers(len(score)))
    scale = max(float(np.abs(score[fin]).max()), 1e-300)
    score = np.where(fin, score, -np.inf) + 1e-12 * scale * rng.random(len(score))
    return int(np.argmax(score))


def _model(Xo2, z, Xp2, lin):
    fit = _fit(Xo2, z, lin)
    if fit is None:
        return None
    theta, obj = fit
    mu, sd = _posterior(Xo2, z, Xp2, theta, lin)
    ei = _ei(mu, sd, float(z.max()))
    if not (np.all(np.isfinite(mu)) and np.all(np.isfinite(sd)) and np.all(np.isfinite(ei))):
        return None
    return obj, ei, mu, sd


def _gp_ei(Xo, y, Xp, seed):
    rng = np.random.default_rng(seed)
    m = Xp.shape[0]
    k = Xo.shape[0]

    reps = []
    try:
        Wall = _ecdf_warp(np.vstack([Xo, Xp]))
        if np.all(np.isfinite(Wall)):
            reps.append((Wall[:k], Wall[k:]))
    except Exception:
        pass
    reps.append((Xo, Xp))

    prepped = []
    for A, B in reps:
        try:
            A2, B2 = _prep(A, B)
        except Exception:
            A2, B2 = None, None
        if A2 is not None:
            prepped.append((A2, B2))
    if not prepped:
        return int(rng.integers(m))

    z = _rank_normal(y)
    if z is None:
        # No signal yet: maximin space filling in the first (density-warped) space.
        A2, B2 = prepped[0]
        return _tiebreak(_sqdist(B2, A2).min(1), rng)

    results = []
    for A2, B2 in prepped:
        for lin in (False, True):
            try:
                r = _model(A2, z, B2, lin)
            except Exception:
                r = None
            if r is not None:
                results.append(r)
    if not results:
        raise RuntimeError("all fits failed")

    objs = np.array([r[0] for r in results], dtype=float)
    w = np.exp(-(objs - objs.min()))
    w = w / w.sum()
    acq = np.zeros(m)
    ucb = np.zeros(m)
    for wi, r in zip(w, results):
        acq += wi * r[1]
        ucb += wi * (r[2] + 2.0 * r[3])
    if not np.all(np.isfinite(acq)) or float(acq.max()) <= 1e-300:
        return _tiebreak(ucb, rng)
    return _tiebreak(acq, rng)


def _nn(Xo, y, Xp, seed):
    rng = np.random.default_rng(seed)
    pred = y[np.argmin(_sqdist(Xp, Xo), axis=1)]
    return _tiebreak(pred, rng)


def suggest(X_observed, y_observed, X_pending, seed):
    Xp = _as2d(X_pending)
    m = Xp.shape[0]
    if m <= 1:
        return 0
    try:
        Xo = _as2d(X_observed)
        y = _clean_y(y_observed)
        with np.errstate(all="ignore"):
            idx = _gp_ei(Xo, y, Xp, seed)
        if 0 <= idx < m:
            return int(idx)
    except Exception:
        pass
    try:
        Xo = _as2d(X_observed)
        y = _clean_y(y_observed)
        with np.errstate(all="ignore"):
            idx = _nn(Xo, y, Xp, seed)
        if 0 <= idx < m:
            return int(idx)
    except Exception:
        pass
    return int(np.random.default_rng(seed).integers(m))
