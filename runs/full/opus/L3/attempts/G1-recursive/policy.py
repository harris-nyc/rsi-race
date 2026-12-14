"""Generation 1 policy: Gaussian-process expected improvement on rank-normalised scores.

Why this replaces 1-nearest-neighbour greedy search:
  * 1-NN predictions carry no uncertainty. When scores sit on plateaus (many tied values),
    1-NN keeps proposing neighbours of points that share the incumbent value, and those
    neighbours return the same value. Expected improvement (EI) gives little value to points
    the model is already sure about, so it moves away from a plateau it has already mapped.
  * When the warm start is entirely tied, 1-NN predictions all tie and the pick is random.
    Here that case falls back to a space-filling (maximin) choice.
  * Raw scores are task-scaled and can be flat or heavy-tailed. Scores are therefore mapped to
    normal scores by rank, with ties sharing an average rank. This makes the surrogate
    invariant to monotone rescaling and robust to outliers and tiny score ranges.

Model: ARD Matern-5/2 GP with MAP hyperparameters. The log-lengthscale prior is centred at
log(0.5) + 0.5*log(d), because distances in the unit cube grow like sqrt(d). Weak priors on
signal and noise variance. L-BFGS-B with analytic gradients, 3 starts. Constant columns are
dropped. Every step is wrapped: on any error the policy falls back to deterministic 1-NN,
then to a seeded random index, so it always returns a valid index.

Cost: hyperparameter fitting is O(k^3 + k^2 d) per evaluation with k <= 30. Prediction is
O(m k d). Both are far below 1 s for m in the tens of thousands.
"""
import numpy as np
from scipy.linalg import solve_triangular, cho_solve
from scipy.optimize import minimize
from scipy.special import ndtr, ndtri
from scipy.stats import rankdata

_LOG2PI = float(np.log(2.0 * np.pi))
_INV_SQRT2PI = float(1.0 / np.sqrt(2.0 * np.pi))
JITTER = 1e-8

# Priors (fixed from generic reasoning about standardised targets in a unit cube).
LS_SD = 1.0                      # sd of log-lengthscale prior
SF_SD = 1.0                      # sd of log signal-variance prior (centred at log 1)
SN_MU = float(np.log(1e-2))      # centre of log noise-variance prior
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
    k = len(y)
    r = rankdata(y, method="average")
    z = ndtri((r - 0.5) / k)
    z = z - z.mean()
    s = z.std()
    if not np.isfinite(s) or s < 1e-12:
        return None
    return z / s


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
            fx, xx = float(res.fun), np.clip(np.asarray(res.x, float), lo, hi)
        except Exception:
            fx, xx = f(x0)[0], x0
        if np.isfinite(fx) and fx < best_f:
            best_f, best_x = fx, xx
    if best_x is None or best_f >= 1e10:
        return None
    return best_x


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


def _tiebreak(score, rng):
    score = np.nan_to_num(np.asarray(score, float), nan=-np.inf, posinf=np.inf, neginf=-np.inf)
    fin = np.isfinite(score)
    if not fin.any():
        return int(rng.integers(len(score)))
    scale = max(float(np.abs(score[fin]).max()), 1e-300)
    score = np.where(fin, score, -np.inf) + 1e-12 * scale * rng.random(len(score))
    return int(np.argmax(score))


def _gp_ei(Xo, y, Xp, seed):
    rng = np.random.default_rng(seed)
    m = Xp.shape[0]
    Xo2, Xp2 = _prep(Xo, Xp)
    if Xo2 is None:
        return int(rng.integers(m))
    z = _rank_normal(y)
    if z is None:
        # All observed scores tied: no signal yet, so fill space (maximin distance).
        return _tiebreak(_sqdist(Xp2, Xo2).min(1), rng)
    theta = _fit(Xo2, z)
    if theta is None:
        raise RuntimeError("fit failed")
    mu, sd = _posterior(Xo2, z, Xp2, theta)
    sd = np.maximum(sd, 1e-9)
    u = (mu - z.max()) / sd
    ei = np.maximum(sd * (u * ndtr(u) + _INV_SQRT2PI * np.exp(-0.5 * u * u)), 0.0)
    if not np.all(np.isfinite(ei)) or float(ei.max()) <= 1e-300:
        return _tiebreak(mu + 2.0 * sd, rng)
    return _tiebreak(ei, rng)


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
