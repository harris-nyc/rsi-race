"""Generation 2 search policy: GP expected improvement on rank-warped scores AND rank-warped inputs.

Failure addressed (dev task D11, n=200, d=9): the incumbent never improved in 25 trials, and 10 of
the 25 picks returned the same score. The traces show why the surrogate could not model that
plateau. Two of the first six columns sit at 0.00-0.01 in almost every row. One stray row at 1.00
fixes the min-max scale. Columns are scaled to [0, 1] by min-max only, so a heavy-tailed column
(e.g. an unlogged quantity spanning orders of magnitude) puts nearly all configurations inside a
sliver narrower than the smallest lengthscale. The GP cannot tell those rows apart, so it cannot
learn which values of that column produce the plateau, and it keeps paying to sample it.

Change (one coherent idea): make the surrogate's geometry scale-free in the inputs, as G1 did for
the scores.
  * Every column of the full candidate table (observed + pending rows) is mapped to the evenly
    spaced rank of its distinct values in [0, 1]. The map is monotone and fixed for the episode.
    It is close to the identity on well-spread columns. It spreads out crowded or heavy-tailed
    columns. It leaves binary and one-hot columns at {0, 1}, and grids become evenly spaced.
    Distinct-value ranks (not frequency-weighted ranks) keep rare values from collapsing together.
    Values are rounded to 1e-8 first so float noise does not split grid levels.
  * Everything else is unchanged from G1:
      - rank-to-normal score warp;
      - Matern-5/2 ARD GP, MAP fit with a lengthscale prior median of 0.5*sqrt(d);
      - stable log-EI;
      - 1-NN fallback.
    If the warp fails, raw inputs are used.
Cost: O(d * N log N) once per call for the warp (N = k + m), plus G1's O(k^3 + m*k*d).
"""
import numpy as np
from scipy.linalg import cho_solve, solve_triangular
from scipy.optimize import minimize
from scipy.special import ndtr, ndtri
from scipy.stats import rankdata

_SQ5 = np.sqrt(5.0)
_INV_SQRT_2PI = 1.0 / np.sqrt(2.0 * np.pi)
_LOG_SQRT_2PI = 0.5 * np.log(2.0 * np.pi)
_JITTER = 1e-8
_CHUNK = 20000
# Priors on log hyperparameters (chosen from first principles, not tuned to tasks).
_S_L = 1.0                    # log-lengthscale prior std (median set per task: 0.5*sqrt(d))
_MU_F, _S_F = 0.0, 1.0        # log signal variance (data are standardized)
_MU_N, _S_N = np.log(1e-2), 2.0  # log noise variance


def _as2d(a):
    a = np.nan_to_num(np.asarray(a, dtype=float), nan=0.0, posinf=1.0, neginf=0.0)
    if a.ndim == 1:
        a = a.reshape(-1, 1)
    return a


def _warp_inputs(Xo, Xp):
    """Per-column map to evenly spaced ranks of distinct values, over all known configurations."""
    k = Xo.shape[0]
    A = np.vstack([Xo, Xp])
    out = np.zeros_like(A)
    for j in range(A.shape[1]):
        col = np.round(A[:, j], 8)
        u, inv = np.unique(col, return_inverse=True)
        nu = len(u)
        if nu > 1:
            out[:, j] = np.asarray(inv, dtype=float).reshape(-1) / (nu - 1.0)
    if not np.all(np.isfinite(out)):
        raise ValueError("non-finite warped inputs")
    return out[:k], out[k:]


def _warp(y):
    y = np.asarray(y, dtype=float).reshape(-1).copy()
    k = len(y)
    fin = np.isfinite(y)
    if not fin.any():
        return np.zeros(k)
    y[~fin] = y[fin].min()
    if np.ptp(y) <= 0.0:
        return np.zeros(k)
    u = (rankdata(y, method="average") - 0.5) / k
    z = ndtri(u)
    sd = z.std()
    if not np.isfinite(sd) or sd <= 0.0:
        return np.zeros(k)
    return (z - z.mean()) / sd


def _matern(r):
    s = _SQ5 * r
    return (1.0 + s + s * s / 3.0) * np.exp(-s)


def _objective(theta, D, z, mu_l):
    d = D.shape[2]
    k = len(z)
    ll = theta[:d]
    lsf = theta[d]
    lsn = theta[d + 1]
    sf2 = np.exp(lsf)
    sn2 = np.exp(lsn)
    Dw = D * np.exp(-2.0 * ll)                       # D_j / l_j^2, shape (k, k, d)
    s = _SQ5 * np.sqrt(np.maximum(Dw.sum(axis=2), 0.0))
    e = np.exp(-s)
    Kf = sf2 * (1.0 + s + s * s / 3.0) * e
    K = Kf + (sn2 + _JITTER) * np.eye(k)
    try:
        L = np.linalg.cholesky(K)
    except np.linalg.LinAlgError:
        return 1e10, np.zeros_like(theta)
    alpha = cho_solve((L, True), z)
    A = cho_solve((L, True), np.eye(k))
    W = np.outer(alpha, alpha) - A
    G = sf2 * (5.0 / 3.0) * (1.0 + s) * e             # dK/dlog l_j = G * D_j / l_j^2
    grad = np.empty(d + 2)
    grad[:d] = -0.5 * np.einsum("ab,abj->j", W * G, Dw)
    grad[d] = -0.5 * np.sum(W * Kf)
    grad[d + 1] = -0.5 * sn2 * np.trace(W)
    nll = 0.5 * float(z @ alpha) + float(np.log(np.diag(L)).sum())
    rl = (ll - mu_l) / _S_L
    rf = (lsf - _MU_F) / _S_F
    rn = (lsn - _MU_N) / _S_N
    nll += 0.5 * (float(rl @ rl) + rf * rf + rn * rn)
    grad[:d] += rl / _S_L
    grad[d] += rf / _S_F
    grad[d + 1] += rn / _S_N
    if not np.isfinite(nll) or not np.all(np.isfinite(grad)):
        return 1e10, np.zeros_like(theta)
    return nll, grad


def _fit(Xo, z):
    k, d = Xo.shape
    diff = Xo[:, None, :] - Xo[None, :, :]
    D = diff * diff
    mu_l = np.log(0.5 * np.sqrt(d))
    lo = np.r_[np.full(d, np.log(0.01)), np.log(0.05), np.log(1e-6)]
    hi = np.r_[np.full(d, np.log(50.0)), np.log(20.0), np.log(1.0)]
    bounds = list(zip(lo, hi))
    default = np.clip(np.r_[np.full(d, mu_l), _MU_F, _MU_N], lo, hi)
    best_theta, best_f = None, np.inf
    for shift in (0.0, -1.0):
        x0 = np.clip(np.r_[np.full(d, mu_l + shift), _MU_F, _MU_N], lo, hi)
        try:
            res = minimize(_objective, x0, args=(D, z, mu_l), jac=True,
                           method="L-BFGS-B", bounds=bounds,
                           options={"maxiter": 50})
            th = np.clip(np.asarray(res.x, dtype=float), lo, hi)
            f = float(_objective(th, D, z, mu_l)[0])
        except Exception:
            th = x0
            f = float(_objective(x0, D, z, mu_l)[0])
        if np.isfinite(f) and f < best_f:
            best_theta, best_f = th, f
    if best_theta is None:
        best_theta = default
    return best_theta


def _log_ei(mu, sig, best):
    u = (mu - best) / sig
    out = np.empty_like(u)
    hi = u > -25.0
    uh = u[hi]
    h = _INV_SQRT_2PI * np.exp(-0.5 * uh * uh) + uh * ndtr(uh)
    out[hi] = np.log(np.maximum(h, 1e-300))
    ul = u[~hi]
    out[~hi] = (-0.5 * ul * ul - _LOG_SQRT_2PI - 2.0 * np.log(-ul)
                + np.log1p(-3.0 / (ul * ul)))
    return out + np.log(sig)


def _gp_ei(Xo, y, Xp, rng):
    k, d = Xo.shape
    m = Xp.shape[0]
    z = _warp(y)
    theta = _fit(Xo, z)
    ell = np.exp(theta[:d])
    sf2 = float(np.exp(theta[d]))
    sn2 = float(np.exp(theta[d + 1]))
    Xs = Xo / ell
    dif = Xs[:, None, :] - Xs[None, :, :]
    Kf = sf2 * _matern(np.sqrt(np.maximum((dif * dif).sum(axis=2), 0.0)))
    L = None
    for jit in (_JITTER, 1e-6, 1e-4, 1e-2):
        try:
            L = np.linalg.cholesky(Kf + (sn2 + jit) * np.eye(k))
            break
        except np.linalg.LinAlgError:
            L = None
    if L is None:
        raise np.linalg.LinAlgError("covariance not positive definite")
    alpha = cho_solve((L, True), z)
    fbest = float(z.max())
    sq_o = (Xs * Xs).sum(axis=1)
    scores = np.empty(m)
    for a in range(0, m, _CHUNK):
        P = Xp[a:a + _CHUNK] / ell
        r2 = (P * P).sum(axis=1)[:, None] + sq_o[None, :] - 2.0 * (P @ Xs.T)
        Kpo = sf2 * _matern(np.sqrt(np.maximum(r2, 0.0)))
        mu = Kpo @ alpha
        V = solve_triangular(L, Kpo.T, lower=True)
        var = sf2 - (V * V).sum(axis=0)
        sig = np.sqrt(np.maximum(var, 1e-12))
        scores[a:a + _CHUNK] = _log_ei(mu, sig, fbest)
    scores = np.where(np.isfinite(scores), scores, -np.inf)
    if not np.isfinite(scores).any():
        raise ValueError("no finite acquisition values")
    scores = scores + 1e-9 * rng.random(m)          # deterministic tie-break
    return int(np.argmax(scores))


def _nn_fallback(Xo, y, Xp, rng):
    y = np.asarray(y, dtype=float).reshape(-1)
    y = np.where(np.isfinite(y), y, -np.inf)
    d2 = (Xp * Xp).sum(1)[:, None] + (Xo * Xo).sum(1)[None, :] - 2.0 * Xp @ Xo.T
    pred = y[np.argmin(d2, axis=1)]
    pred = np.where(np.isfinite(pred), pred, -1e300)
    pred = pred + 1e-12 * rng.random(len(pred))
    return int(np.argmax(pred))


def suggest(X_observed, y_observed, X_pending, seed):
    Xp = _as2d(X_pending)
    m = Xp.shape[0]
    if m <= 1:
        return 0
    try:
        rng = np.random.default_rng(abs(int(seed)))
    except Exception:
        rng = np.random.default_rng(0)
    try:
        Xo = _as2d(X_observed)
        y = np.asarray(y_observed, dtype=float).reshape(-1)
        if Xo.shape[1] != Xp.shape[1] or Xo.shape[0] != len(y) or len(y) == 0:
            raise ValueError("shape mismatch")
        try:
            Xo_w, Xp_w = _warp_inputs(Xo, Xp)
        except Exception:
            Xo_w, Xp_w = Xo, Xp
        idx = _gp_ei(Xo_w, y, Xp_w, rng)
        if 0 <= idx < m:
            return int(idx)
    except Exception:
        pass
    try:
        idx = _nn_fallback(_as2d(X_observed), y_observed, Xp, rng)
        if 0 <= idx < m:
            return int(idx)
    except Exception:
        pass
    return int(rng.integers(m))
