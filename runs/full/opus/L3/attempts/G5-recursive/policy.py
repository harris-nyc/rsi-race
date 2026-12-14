"""Generation 3 policy: GP expected improvement against a strict-improvement target.

Failure addressed (G2): stalls on tied incumbents. The episode score counts only strict
improvements of the best-so-far value; a tie with the incumbent is worth nothing. When the
best observed score is shared by two or more configurations, G2 still ran EI against the
tied value. Candidates the GP predicts at that plateau level then received
EI ~ 0.4 * sd, so a tie looked almost as good as a win. In the lowest-scoring dev trace,
trials 1-11 all returned exactly the tied incumbent value, and they explored only the
columns that did not matter.

Change (one rule, no tuned constant): when at least two observations share the top score,
EI is measured against the rank-normal level that a single, strictly best observation
would occupy, ndtri((k - 0.5) / k), standardized in the same way as the data. With a unique
incumbent, this level equals the best z exactly, so the policy is unchanged from G2.
The gap between the tied plateau and the target grows with evidence. Average ranks pull
the plateau down as ties accumulate, while the target stays at the top order statistic.

Numerics: a higher target makes EI tiny for many candidates. EI is therefore computed in
log space, using an asymptotic tail for u < -5. The two representations are mixed with log
weights, so the acquisition cannot underflow to all zeros and drop to the UCB fallback,
which would chase the plateau again.

Unchanged from G2: rank-normal score transform with tied average ranks; ARD Matern-5/2 GP
with MAP fit and analytic gradients; two input representations (min-max and per-column
ECDF warp) weighted by exp(-MAP objective); maximin space filling when all scores tie;
fallback chain GP -> 1-NN -> seeded random. Cost is the same as G2.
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
LS_BOUNDS = (float(np.log(0.02)), float(np.log(50.0)))
SF_BOUNDS = (float(np.log(0.05)), float(np.log(20.0)))
SN_BOUNDS = (float(np.log(1e-6)), float(np.log(1.0)))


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
    """Rank-normal scores (average ranks for ties), standardized.

    Returns (z, target). target is the EI threshold: the best z if the top score is
    unique, otherwise the standardized level of a single strictly best observation.
    """
    k = len(y)
    r = rankdata(y, method="average")
    z = ndtri((r - 0.5) / k)
    mu = float(z.mean())
    z = z - mu
    s = float(z.std())
    if not np.isfinite(s) or s < 1e-12:
        return None, None
    z = z / s
    target = float(z.max())
    n_top = int(np.sum(y >= y.max()))
    if n_top >= 2:
        top = float(ndtri((k - 0.5) / k))
        t2 = (top - mu) / s
        if np.isfinite(t2) and t2 > target:
            target = float(t2)
    return z, target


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


def _fit(Xo, z):
    """MAP fit. Returns (theta, objective) or None."""
    k, d = Xo.shape
    D2 = (Xo[:, None, :] - Xo[None, :, :]) ** 2
    mu0 = float(np.log(0.5) + 0.5 * np.log(d))
    I = np.eye(k)
    zeros = np.zeros(d + 2)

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
        grad = np.concatenate([g_ll, [g_sf, g_sn]])
        if not np.isfinite(nll) or not np.all(np.isfinite(grad)):
            return 1e10, zeros.copy()
        return float(nll), grad

    bounds = [LS_BOUNDS] * d + [SF_BOUNDS, SN_BOUNDS]
    lo = np.array([b[0] for b in bounds])
    hi = np.array([b[1] for b in bounds])
    best_f, best_x = np.inf, None
    for off in (0.0, -1.0, 1.0):
        x0 = np.clip(np.concatenate([np.full(d, mu0 + off), [0.0, SN_MU]]), lo, hi)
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


def _posterior(Xo, z, Xp, theta):
    d = Xo.shape[1]
    ls = np.exp(theta[:d])
    sf2 = float(np.exp(theta[d]))
    sn2 = float(np.exp(theta[d + 1]))
    A = Xo / ls
    B = Xp / ls
    K = sf2 * _kc(_sqdist(A, A)) + (sn2 + JITTER) * np.eye(len(A))
    L = np.linalg.cholesky(K)
    alpha = cho_solve((L, True), z)
    Ks = sf2 * _kc(_sqdist(B, A))
    mu = Ks @ alpha
    V = solve_triangular(L, Ks.T, lower=True)
    var = np.maximum(sf2 - (V * V).sum(0), 1e-12)
    return mu, np.sqrt(var)


def _log_ei(mu, sd, target):
    """log EI(target), stable far below the target."""
    sd = np.maximum(np.asarray(sd, float), 1e-9)
    u = (np.asarray(mu, float) - target) / sd
    out = np.empty_like(u)
    hi = u > -5.0
    if hi.any():
        a = u[hi]
        h = a * ndtr(a) + _INV_SQRT2PI * np.exp(-0.5 * a * a)
        out[hi] = np.log(np.maximum(h, 1e-300))
    lo = ~hi
    if lo.any():
        b = u[lo]
        b2 = b * b
        # h(u) ~ phi(u)/u^2 * (1 - 3/u^2 + 15/u^4 - 105/u^6) for u -> -inf
        corr = -3.0 / b2 + 15.0 / (b2 * b2) - 105.0 / (b2 * b2 * b2)
        out[lo] = -0.5 * b2 - 0.5 * _LOG2PI - np.log(b2) + np.log1p(corr)
    return out + np.log(sd)


def _tiebreak(score, rng):
    score = np.nan_to_num(np.asarray(score, float), nan=-np.inf, posinf=np.inf, neginf=-np.inf)
    fin = np.isfinite(score)
    if not fin.any():
        return int(rng.integers(len(score)))
    scale = max(float(np.abs(score[fin]).max()), 1e-300)
    score = np.where(fin, score, -np.inf) + 1e-12 * scale * rng.random(len(score))
    return int(np.argmax(score))


def _model(Xo2, z, Xp2, target):
    fit = _fit(Xo2, z)
    if fit is None:
        return None
    theta, obj = fit
    mu, sd = _posterior(Xo2, z, Xp2, theta)
    lei = _log_ei(mu, sd, target)
    if not (np.all(np.isfinite(mu)) and np.all(np.isfinite(sd)) and np.all(np.isfinite(lei))):
        return None
    return obj, lei, mu, sd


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

    z, target = _rank_normal(y)
    if z is None:
        # No signal yet: maximin space filling in the first (density-warped) space.
        A2, B2 = prepped[0]
        return _tiebreak(_sqdist(B2, A2).min(1), rng)

    results = []
    for A2, B2 in prepped:
        try:
            r = _model(A2, z, B2, target)
        except Exception:
            r = None
        if r is not None:
            results.append(r)
    if not results:
        raise RuntimeError("all fits failed")

    objs = np.array([r[0] for r in results], dtype=float)
    lw = -(objs - objs.min())
    w = np.exp(lw)
    w = w / w.sum()

    logs = [lw[i] + results[i][1] for i in range(len(results))]
    M = max(float(L.max()) for L in logs)
    acq = np.zeros(m)
    if np.isfinite(M):
        for L in logs:
            acq += np.exp(L - M)

    ucb = np.zeros(m)
    for wi, r in zip(w, results):
        ucb += wi * (r[2] + 2.0 * r[3])

    if not np.isfinite(M) or not np.all(np.isfinite(acq)) or float(acq.max()) <= 0.0:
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
