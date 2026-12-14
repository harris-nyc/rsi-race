"""Generation 3 search policy: GP expected improvement in a rank-warped input space.

Base (G2, kept unchanged): Matern-5/2 GP with one lengthscale per feature, fitted by MAP on
normal-quantile rank-transformed scores, with log-space expected improvement. When all
observed scores are equal it picks the maximin point. Any exception falls back to a
nearest-neighbour rule.

Failure addressed (G3): skewed input columns.
  Feature columns arrive min-max scaled to [0, 1]. Min-max scaling keeps the raw spacing of
  each hyperparameter. If a hyperparameter was sampled on a log-like scale, or has a few
  extreme values, almost every configuration falls inside a tiny interval such as [0, 0.01].
  In the low-scoring dev traces, two columns of the chosen configurations only ever read
  0.00 or 0.01. A GP whose lengthscale prior is centred near 0.4*sqrt(d) cannot resolve
  differences that small. Its distance-based uncertainty is blind to them too. As a result
  those hyperparameters are neither modelled nor explored. That prior centre was also
  derived for roughly uniform marginals, which skewed columns violate.

Change (one coherent mechanism): warp each input column by its empirical CDF.
  * Use the union of observed and pending configurations, which is the whole candidate table,
    so the warp is the same at every call of an episode.
  * Tied values get their mid-rank, then each column is rescaled to [0, 1].
    - Binary columns stay {0, 1}.
    - Roughly uniform columns are nearly unchanged.
    - Log-like or heavy-tailed columns are spread evenly.
  * Values are rounded to 1e-9 before ranking, so float noise does not split a category.
  * The warp is monotone, so the order of every hyperparameter is preserved. After it, the
    unit cube is uniform under the design measure of the candidate set. That is exactly the
    assumption behind the dimension-aware lengthscale prior and the maximin rule.
  * No new tuned constants were added.
"""
import math

import numpy as np
from scipy.linalg import cho_solve, solve_triangular
from scipy.optimize import minimize
from scipy.special import ndtr, ndtri

SQ5 = math.sqrt(5.0)
LOG_SQRT_2PI = 0.5 * math.log(2.0 * math.pi)
LS_SCALE = 0.4            # prior lengthscale centre = LS_SCALE * sqrt(active dims)
LS_PRIOR_SD = 1.0         # log-space prior sd for each lengthscale
NOISE_PRIOR_MU = math.log(1e-3)   # lookups are near-deterministic
NOISE_PRIOR_SD = 1.5
LOG_LS_BOUNDS = (math.log(1e-2), math.log(1e2))
LOG_NOISE_BOUNDS = (math.log(1e-6), 0.0)
JITTER = 1e-8
MAXITER = 80
ROUND_DECIMALS = 9        # merge float noise before ranking (columns live in [0, 1])


def _clean_y(y):
    y = np.asarray(y, dtype=float).ravel().copy()
    fin = np.isfinite(y)
    if not fin.any():
        return np.zeros_like(y)
    y[~fin] = y[fin].min() - 1.0
    return y


def _sqdist(A, B):
    d2 = (A * A).sum(1)[:, None] + (B * B).sum(1)[None, :] - 2.0 * A @ B.T
    return np.maximum(d2, 0.0)


def _nn_fallback(Xo, y, Xp, tie):
    pred = y[np.argmin(_sqdist(Xp, Xo), axis=1)] + tie
    return int(np.argmax(pred))


def _warp_columns(X):
    """Empirical-CDF (mid-rank) warp of each column, rescaled to [0, 1].

    Constant columns map to all zeros (and are later dropped as inactive).
    """
    N, d = X.shape
    W = np.zeros((N, d), dtype=float)
    for j in range(d):
        col = np.round(X[:, j], ROUND_DECIMALS)
        u, inv, cnt = np.unique(col, return_inverse=True, return_counts=True)
        if u.shape[0] < 2:
            continue
        inv = np.asarray(inv).ravel()
        cnt = cnt.astype(float)
        mid = np.cumsum(cnt) - 0.5 * cnt
        span = mid[-1] - mid[0]
        if not span > 0.0:
            continue
        W[:, j] = ((mid - mid[0]) / span)[inv]
    return W


def _copula(y):
    k = y.shape[0]
    order = np.argsort(y, kind="mergesort")
    ranks = np.empty(k)
    ranks[order] = np.arange(1, k + 1, dtype=float)
    _, inv = np.unique(y, return_inverse=True)
    inv = np.asarray(inv).ravel()
    sums = np.bincount(inv, weights=ranks)
    cnts = np.bincount(inv)
    r = (sums / cnts)[inv]
    z = ndtri((r - 0.5) / k)
    s = z.std()
    if not np.isfinite(s) or s <= 0:
        raise ValueError("degenerate transform")
    return (z - z.mean()) / s


def _matern(R2):
    R = np.sqrt(np.maximum(R2, 0.0))
    E = np.exp(-SQ5 * R)
    return (1.0 + SQ5 * R + (5.0 / 3.0) * R * R) * E, R, E


def _nlp(p, D, z, mu_ls):
    d = D.shape[0]
    k = z.shape[0]
    th = p[:d]
    ph = p[d]
    inv_ls2 = np.exp(-2.0 * th)
    sn2 = math.exp(ph)
    R2 = np.tensordot(inv_ls2, D, axes=1)
    K, R, E = _matern(R2)
    K[np.diag_indices(k)] += sn2 + JITTER
    try:
        L = np.linalg.cholesky(K)
    except np.linalg.LinAlgError:
        return 1e10, np.zeros_like(p)
    alpha = cho_solve((L, True), z)
    Kinv = cho_solve((L, True), np.eye(k))
    nll = 0.5 * float(z @ alpha) + float(np.log(np.diag(L)).sum())
    W = Kinv - np.outer(alpha, alpha)
    G = (5.0 / 3.0) * (1.0 + SQ5 * R) * E
    g_th = 0.5 * np.tensordot(D, W * G, axes=([1, 2], [0, 1])) * inv_ls2
    g_ph = 0.5 * sn2 * float(np.trace(W))
    dt = (th - mu_ls) / LS_PRIOR_SD
    dn = (ph - NOISE_PRIOR_MU) / NOISE_PRIOR_SD
    f = nll + 0.5 * float(dt @ dt) + 0.5 * dn * dn
    g = np.empty_like(p)
    g[:d] = g_th + dt / LS_PRIOR_SD
    g[d] = g_ph + dn / NOISE_PRIOR_SD
    if not np.isfinite(f) or not np.all(np.isfinite(g)):
        return 1e10, np.zeros_like(p)
    return f, g


def _fit(D, z, d):
    mu_ls = math.log(LS_SCALE * math.sqrt(d))
    bounds = [LOG_LS_BOUNDS] * d + [LOG_NOISE_BOUNDS]
    lo = np.array([b[0] for b in bounds])
    hi = np.array([b[1] for b in bounds])
    best_p, best_f = None, np.inf
    for off in (-1.5, -0.75, 0.0, 0.75, 1.5):
        for ph in (math.log(1e-4), NOISE_PRIOR_MU, math.log(1e-2)):
            p = np.clip(np.r_[np.full(d, mu_ls + off), ph], lo, hi)
            f, _ = _nlp(p, D, z, mu_ls)
            if f < best_f:
                best_f, best_p = f, p
    if best_p is None:
        raise ValueError("no valid start")
    starts = [best_p.copy(), np.clip(np.r_[np.full(d, mu_ls), NOISE_PRIOR_MU], lo, hi)]
    for p0 in starts:
        try:
            res = minimize(_nlp, p0, args=(D, z, mu_ls), jac=True, method="L-BFGS-B",
                           bounds=bounds, options={"maxiter": MAXITER})
            x = np.clip(np.asarray(res.x, dtype=float), lo, hi)
            if np.all(np.isfinite(x)):
                f, _ = _nlp(x, D, z, mu_ls)
                if f < best_f:
                    best_f, best_p = f, x
        except Exception:
            pass
    return best_p


def _posterior(p, D, Xo, Xp, z):
    d = Xo.shape[1]
    k = z.shape[0]
    ls = np.exp(p[:d])
    sn2 = math.exp(p[d])
    K, _, _ = _matern(np.tensordot(np.exp(-2.0 * p[:d]), D, axes=1))
    K[np.diag_indices(k)] += sn2 + JITTER
    L = np.linalg.cholesky(K)
    alpha = cho_solve((L, True), z)
    A = Xo / ls
    B = Xp / ls
    Ks, _, _ = _matern(_sqdist(B, A))
    mu = Ks @ alpha
    V = solve_triangular(L, Ks.T, lower=True)
    var = 1.0 - (V * V).sum(0)
    sd = np.sqrt(np.maximum(var, 1e-10))
    return mu, sd


def _log_ei(mu, sd, best):
    u = (mu - best) / sd
    out = np.empty_like(u)
    hi = u > -5.0
    uh = u[hi]
    val = uh * ndtr(uh) + np.exp(-0.5 * uh * uh - LOG_SQRT_2PI)
    out[hi] = np.log(np.maximum(val, 1e-300))
    ul = u[~hi]
    out[~hi] = -0.5 * ul * ul - LOG_SQRT_2PI - 2.0 * np.log(-ul)
    return out + np.log(sd)


def _gp_choice(Xo, y, Xp, tie):
    span = np.maximum(Xo.max(0), Xp.max(0)) - np.minimum(Xo.min(0), Xp.min(0))
    act = span > 1e-12
    if not act.any():
        return int(np.argmax(tie))
    Xo = Xo[:, act]
    Xp = Xp[:, act]
    d = Xo.shape[1]
    if np.ptp(y) <= 0.0:
        # No ranking information yet: fill space (in warped coordinates).
        return int(np.argmax(_sqdist(Xp, Xo).min(1) + tie))
    z = _copula(y)
    D = np.ascontiguousarray(np.moveaxis((Xo[:, None, :] - Xo[None, :, :]) ** 2, 2, 0))
    p = _fit(D, z, d)
    mu, sd = _posterior(p, D, Xo, Xp, z)
    acq = _log_ei(mu, sd, float(z.max())) + tie
    idx = int(np.argmax(acq))
    if not np.isfinite(acq[idx]):
        raise ValueError("non-finite acquisition")
    return idx


def suggest(X_observed, y_observed, X_pending, seed):
    rng = np.random.default_rng(seed)
    Xp = np.asarray(X_pending, dtype=float)
    if Xp.ndim == 1:
        Xp = Xp[:, None]
    m = Xp.shape[0]
    if m <= 1:
        return 0
    tie = 1e-9 * rng.random(m)
    Xp = np.nan_to_num(Xp, nan=0.5, posinf=1.0, neginf=0.0)
    Xo = np.asarray(X_observed, dtype=float)
    if Xo.ndim == 1:
        Xo = Xo[:, None]
    Xo = np.nan_to_num(Xo, nan=0.5, posinf=1.0, neginf=0.0)
    y = _clean_y(y_observed)
    try:
        k = Xo.shape[0]
        Z = _warp_columns(np.vstack([Xo, Xp]))
        idx = _gp_choice(Z[:k], y, Z[k:], tie)
        if 0 <= idx < m:
            return idx
    except Exception:
        pass
    try:
        idx = _gp_choice(Xo, y, Xp, tie)
        if 0 <= idx < m:
            return idx
    except Exception:
        pass
    try:
        idx = _nn_fallback(Xo, y, Xp, tie)
        if 0 <= idx < m:
            return idx
    except Exception:
        pass
    return int(rng.integers(m))
