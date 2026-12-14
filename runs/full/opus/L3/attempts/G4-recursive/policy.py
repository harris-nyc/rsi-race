"""Generation 4 policy: GP expected improvement with a hybrid full + main-effects kernel.

Failure addressed (G2): wasted trials that vary unimportant columns to their extremes
while the important columns stay where they were already measured. In one dev trace,
trials 1-11 all kept the one influential column inside an interval that had already
been measured, and pushed the other columns to 0 or 1. Every one of those trials
returned the same plateau value. In another trace, five trials returned the floor value.
All five sat in the same bad range of one column, and the pick moved to the opposite
extreme of another column each time. A full ARD Matern kernel treats each new
combination of column values as a fresh region. Its posterior sd stays high at unseen
combinations and corners, so expected improvement (EI) keeps paying for them.

Change: the covariance is a fitted mixture
    k(x, x') = sf2 * [ (1 - rho) * k_full(x, x') + rho * sum_j w_j k_j(x_j, x'_j) ],
with w_j proportional to 1 / l_j^2, so relevant columns dominate the main-effects part.
The lengthscales are shared by both parts. rho = sigmoid(t) is fitted by MAP together
with the other hyperparameters, under a logit prior N(0, 1.5^2). One restart begins
near rho = 0.05. Under the main-effects part, a measured value of a column informs every
row that shares that value, whatever the other columns are. Uncertainty then collapses
along values that have been seen and stays in unseen ranges of the influential columns.
rho -> 0 recovers G2 exactly, so the data can fall back to known behaviour.

Unchanged from G2: rank-normal scores, two input representations (ECDF-warped and
min-max) averaged by exp(-MAP objective), maximin when all scores tie, and the fallback
chain (GP -> 1-NN -> seeded random).

Cost: the main-effects cross-covariance is O(m k d). A deterministic seeded row cap
keeps m * k * d <= 8e6 per representation. None of the dev task sizes reach the cap.
"""
import numpy as np
from scipy.linalg import solve_triangular, cho_solve
from scipy.optimize import minimize
from scipy.special import ndtr, ndtri
from scipy.stats import rankdata

_LOG2PI = float(np.log(2.0 * np.pi))
_INV_SQRT2PI = float(1.0 / np.sqrt(2.0 * np.pi))
_SQRT5 = float(np.sqrt(5.0))
JITTER = 1e-8

LS_SD = 1.0
SF_SD = 1.0
SN_MU = float(np.log(1e-2))
SN_SD = 2.0
MIX_MU = 0.0
MIX_SD = 1.5
LS_BOUNDS = (float(np.log(0.02)), float(np.log(50.0)))
SF_BOUNDS = (float(np.log(0.05)), float(np.log(20.0)))
SN_BOUNDS = (float(np.log(1e-6)), float(np.log(1.0)))
MIX_BOUNDS = (-5.0, 5.0)
W_MIN = 1e-5
ROW_BUDGET = 8e6
MIN_ROWS = 2000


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


def _sigmoid(t):
    return float(1.0 / (1.0 + np.exp(-float(t))))


def _relevance(ll):
    inv = np.exp(-2.0 * np.asarray(ll, float))
    return inv / inv.sum()


def _corr(B, A, ll, rho):
    """Hybrid correlation matrix (nB, nA); equals 1 at zero distance."""
    ls = np.exp(np.asarray(ll, float))
    C = (1.0 - rho) * _kc(_sqdist(B / ls, A / ls))
    if rho > 1e-9:
        w = _relevance(ll)
        act = np.flatnonzero(w > W_MIN)
        if act.size == 0:
            act = np.array([int(np.argmax(w))])
        wa = w[act] / w[act].sum()
        Ka = np.zeros((B.shape[0], A.shape[0]))
        for j, wj in zip(act, wa):
            r = np.abs(B[:, j][:, None] - A[None, :, j]) * (_SQRT5 / ls[j])
            Ka += wj * ((1.0 + r + r * r / 3.0) * np.exp(-r))
        C = C + rho * Ka
    return C


def _fit(Xo, z):
    """MAP fit of the hybrid kernel. Returns (theta, objective) or None.

    theta = [log l_1..log l_d, log sf2, log sn2, logit rho]
    """
    k, d = Xo.shape
    D2 = (Xo[:, None, :] - Xo[None, :, :]) ** 2
    mu0 = float(np.log(0.5) + 0.5 * np.log(d))
    I = np.eye(k)
    zeros = np.zeros(d + 3)

    def f(theta):
        ll = theta[:d]
        lsf = theta[d]
        lsn = theta[d + 1]
        t = theta[d + 2]
        inv = np.exp(-2.0 * ll)
        rho = _sigmoid(t)
        wq = inv / inv.sum()
        # full ARD Matern-5/2 part
        S = np.maximum(D2 @ inv, 0.0)
        s = np.sqrt(5.0 * S)
        e = np.exp(-s)
        Kf = (1.0 + s + s * s / 3.0) * e
        Gf = (5.0 / 3.0) * (1.0 + s) * e
        # main-effects part: per-column Matern-5/2, weights w_j ~ 1/l_j^2
        sj = np.sqrt(5.0 * (D2 * inv))
        ej = np.exp(-sj)
        Kj = (1.0 + sj + sj * sj / 3.0) * ej
        Gj = (5.0 / 3.0) * (1.0 + sj) * ej
        Ka = Kj @ wq
        C = (1.0 - rho) * Kf + rho * Ka
        sf2 = float(np.exp(lsf))
        sn2 = float(np.exp(lsn))
        K = sf2 * C + (sn2 + JITTER) * I
        try:
            L = np.linalg.cholesky(K)
        except np.linalg.LinAlgError:
            return 1e10, zeros.copy()
        alpha = cho_solve((L, True), z)
        Kinv = cho_solve((L, True), I)
        nll = 0.5 * float(z @ alpha) + float(np.log(np.diag(L)).sum()) + 0.5 * k * _LOG2PI
        W = np.outer(alpha, alpha) - Kinv
        # dK/dlog l_j = sf2[(1-rho) Gf D2_j inv_j + rho w_j (Gj D2_j inv_j + 2 (Ka - K_j))]
        g_full = np.einsum("ab,abj->j", W * Gf, D2) * inv
        g_dir = np.einsum("ab,abj->j", W, Gj * D2) * inv
        g_mix = 2.0 * (float(np.sum(W * Ka)) - np.einsum("ab,abj->j", W, Kj))
        g_ll = -0.5 * sf2 * ((1.0 - rho) * g_full + rho * wq * (g_dir + g_mix))
        g_sf = -0.5 * sf2 * float(np.sum(W * C))
        g_sn = -0.5 * sn2 * float(np.trace(W))
        g_t = -0.5 * sf2 * rho * (1.0 - rho) * float(np.sum(W * (Ka - Kf)))
        nll += 0.5 * float(np.sum(((ll - mu0) / LS_SD) ** 2))
        nll += 0.5 * (lsf / SF_SD) ** 2 + 0.5 * ((lsn - SN_MU) / SN_SD) ** 2
        nll += 0.5 * ((t - MIX_MU) / MIX_SD) ** 2
        g_ll = g_ll + (ll - mu0) / LS_SD ** 2
        g_sf += lsf / SF_SD ** 2
        g_sn += (lsn - SN_MU) / SN_SD ** 2
        g_t += (t - MIX_MU) / MIX_SD ** 2
        grad = np.concatenate([g_ll, [g_sf, g_sn, g_t]])
        if not np.isfinite(nll) or not np.all(np.isfinite(grad)):
            return 1e10, zeros.copy()
        return float(nll), grad

    bounds = [LS_BOUNDS] * d + [SF_BOUNDS, SN_BOUNDS, MIX_BOUNDS]
    lo = np.array([b[0] for b in bounds])
    hi = np.array([b[1] for b in bounds])
    best_f, best_x = np.inf, None
    for off, t0 in ((0.0, MIX_MU), (-1.0, MIX_MU), (1.0, MIX_MU), (0.0, -3.0)):
        x0 = np.clip(np.concatenate([np.full(d, mu0 + off), [0.0, SN_MU, t0]]), lo, hi)
        try:
            res = minimize(f, x0, jac=True, method="L-BFGS-B", bounds=bounds,
                           options={"maxiter": 80})
            xx = np.clip(np.asarray(res.x, float), lo, hi)
            fx = float(f(xx)[0])
        except Exception:
            fx, xx = float(f(x0)[0]), x0
        if np.isfinite(fx) and fx < best_f:
            best_f, best_x = fx, xx
    if best_x is None or not np.isfinite(best_f) or best_f >= 1e10:
        return None
    return best_x, float(best_f)


def _posterior(Xo, z, Xp, theta):
    d = Xo.shape[1]
    ll = np.asarray(theta[:d], float)
    sf2 = float(np.exp(theta[d]))
    sn2 = float(np.exp(theta[d + 1]))
    rho = _sigmoid(theta[d + 2])
    K = sf2 * _corr(Xo, Xo, ll, rho) + (sn2 + JITTER) * np.eye(len(Xo))
    L = np.linalg.cholesky(K)
    alpha = cho_solve((L, True), z)
    Ks = sf2 * _corr(Xp, Xo, ll, rho)
    mu = Ks @ alpha
    V = solve_triangular(L, Ks.T, lower=True)
    var = np.maximum(sf2 - (V * V).sum(0), 1e-12)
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


def _model(Xo2, z, Xp2):
    fit = _fit(Xo2, z)
    if fit is None:
        return None
    theta, obj = fit
    mu, sd = _posterior(Xo2, z, Xp2, theta)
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

    # Deterministic row cap so the O(m k d) main-effects covariance stays cheap.
    dmax = max(int(B2.shape[1]) for _, B2 in prepped)
    cap = max(MIN_ROWS, int(ROW_BUDGET / max(1, k * dmax)))
    sub = None
    if m > cap:
        sub = np.sort(rng.choice(m, size=cap, replace=False))
    mm = m if sub is None else len(sub)

    results = []
    for A2, B2 in prepped:
        Bs = B2 if sub is None else B2[sub]
        try:
            r = _model(A2, z, Bs)
        except Exception:
            r = None
        if r is not None:
            results.append(r)
    if not results:
        raise RuntimeError("all fits failed")

    objs = np.array([r[0] for r in results], dtype=float)
    w = np.exp(-(objs - objs.min()))
    w = w / w.sum()
    acq = np.zeros(mm)
    ucb = np.zeros(mm)
    for wi, r in zip(w, results):
        acq += wi * r[1]
        ucb += wi * (r[2] + 2.0 * r[3])
    if not np.all(np.isfinite(acq)) or float(acq.max()) <= 1e-300:
        idx = _tiebreak(ucb, rng)
    else:
        idx = _tiebreak(acq, rng)
    if sub is not None:
        return int(sub[idx])
    return int(idx)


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
