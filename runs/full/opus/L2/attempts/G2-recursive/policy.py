"""Generation 2 search policy: Gaussian-process expected improvement on rank-transformed scores.

Failure addressed: G0 predicts each untried configuration as the score of its nearest tried
neighbour. It has no uncertainty, so it cannot tell "unexplored" from "known to be mediocre".
When the best scores tie it resamples the tied neighbourhoods:
  * step-like tables (two score levels) stall at the first level;
  * an all-equal warm start leaves it effectively choosing at random.

Change (one coherent mechanism): a calibrated surrogate with uncertainty.
  1. Scores are mapped to normal quantiles of their ranks (ties get averaged ranks) and then
     standardized. This makes the model independent of the raw score scale, outliers and
     diverged runs.
  2. A Matern-5/2 GP with one lengthscale per feature. Lengthscales and noise are fitted by
     maximum a posteriori (analytic gradients, L-BFGS-B).
  3. The lengthscale prior is centred at 0.4*sqrt(d_active). With that centre, two random
     points in the unit cube have prior correlation of about 0.5 in any dimension.
  4. Expected improvement over the best observed transformed score is computed in log space
     so that it never underflows to all-zero.
  5. Degenerate cases:
       * all observed scores equal: choose the pending point farthest from all observed points
         (maximin);
       * columns constant across observed and pending points are dropped;
       * non-finite scores are treated as worst.
  6. Any exception falls back to the G0 nearest-neighbour rule, so an episode never crashes.

Constants were chosen from the argument above, not tuned to tasks.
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
        # No ranking information yet: fill space.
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
