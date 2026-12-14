"""Generation 3 search policy: GP expected improvement integrated over hyperparameter uncertainty.

Failure addressed: G1 commits to a single MAP hyperparameter setting fitted to only 5-30 points.
In the worst dev trace, 10 of 25 picks returned the same score, which was below the incumbent, and
the incumbent never moved past the initial best. A single confident fit can smooth over a
consistent plateau, treat an isolated best value as noise, or decide that some inputs are
irrelevant. Any of these gives the well-sampled plateau the highest posterior mean, so EI keeps
resampling it. The same overconfidence slows the early trials, where several tasks stay flat
from trial 1 to trial 5.

Change (one coherent idea): approximate the fully Bayesian acquisition.
  * Keep G1's MAP fit (rank-warped scores, Matern-5/2 ARD, dimension-scaled lengthscale prior).
  * Start a deterministic coordinate-wise slice sampler at the MAP and run it on the same
    log-posterior (stepping-out plus shrinkage, 2 burn-in and 6 kept sweeps). A hard counter caps
    the likelihood evaluations.
  * Acquisition = log of the mean EI over {MAP, samples}, computed with log-sum-exp. A point scores
    well if it is promising under any plausible hyperparameter setting, not only under the single
    most likely one.
  * Work is bounded by counters, not clocks: at most 1500 likelihood evaluations, and
    (pending rows x models) <= 150k.
  * If sampling fails, the policy uses the MAP alone, which is exactly G1. If the GP fails, it
    uses 1-NN greedy. If that fails, it picks a random valid index.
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
# Priors on log hyperparameters (first principles, unchanged from G1).
_S_L = 1.0                       # log-lengthscale prior std (median 0.5*sqrt(d) per task)
_MU_F, _S_F = 0.0, 1.0           # log signal variance (data standardized)
_MU_N, _S_N = np.log(1e-2), 2.0  # log noise variance
# Hyperparameter integration budgets (set by the CPU limit, not by tasks).
_N_BURN = 2            # chain starts at the MAP, so burn-in can be short
_N_KEEP = 6            # one kept sample per sweep
_MAX_EVALS = 1500      # hard cap on likelihood evaluations per decision
_PRED_BUDGET = 150000  # cap on (pending rows x models) per decision


def _as2d(a):
    a = np.nan_to_num(np.asarray(a, dtype=float), nan=0.0, posinf=1.0, neginf=0.0)
    if a.ndim == 1:
        a = a.reshape(-1, 1)
    return a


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
    Dw = D * np.exp(-2.0 * ll)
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
    G = sf2 * (5.0 / 3.0) * (1.0 + s) * e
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


def _neg_log_post(theta, D, z, mu_l, lo, hi):
    """Negative log posterior (same as _objective, no gradient). +inf outside bounds."""
    if (not np.all(np.isfinite(theta))) or np.any(theta < lo) or np.any(theta > hi):
        return np.inf
    d = D.shape[2]
    k = len(z)
    ll = theta[:d]
    lsf = float(theta[d])
    lsn = float(theta[d + 1])
    sf2 = np.exp(lsf)
    sn2 = np.exp(lsn)
    r2 = D @ np.exp(-2.0 * ll)                       # (k, k)
    s = _SQ5 * np.sqrt(np.maximum(r2, 0.0))
    K = sf2 * (1.0 + s + s * s / 3.0) * np.exp(-s)
    K[np.diag_indices(k)] += sn2 + _JITTER
    try:
        L = np.linalg.cholesky(K)
    except np.linalg.LinAlgError:
        return np.inf
    alpha = cho_solve((L, True), z, check_finite=False)
    nll = 0.5 * float(z @ alpha) + float(np.log(np.diag(L)).sum())
    rl = (ll - mu_l) / _S_L
    rf = (lsf - _MU_F) / _S_F
    rn = (lsn - _MU_N) / _S_N
    nll += 0.5 * (float(rl @ rl) + rf * rf + rn * rn)
    if not np.isfinite(nll):
        return np.inf
    return nll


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
    return best_theta, D, mu_l, lo, hi


def _slice(theta0, f, lo, hi, rng):
    """Coordinate-wise slice sampling of exp(-f), started at theta0. Returns kept samples."""
    x = np.array(theta0, dtype=float)
    fx = f(x)
    if not np.isfinite(fx):
        return []
    nd = x.size
    w = np.r_[np.full(nd - 2, _S_L), _S_F, _S_N]     # step widths = prior scales
    out = []
    ev = 0
    for sweep in range(_N_BURN + _N_KEEP):
        for j in rng.permutation(nd):
            if ev >= _MAX_EVALS:
                break
            level = fx + rng.exponential()           # slice: {x : f(x) <= level}
            xj = float(x[j])
            left = xj - w[j] * rng.random()
            right = left + w[j]
            left = max(left, float(lo[j]))
            right = min(right, float(hi[j]))
            xt = x.copy()
            for _ in range(3):                       # step out left
                if left <= lo[j]:
                    break
                xt[j] = left
                ev += 1
                if f(xt) > level:
                    break
                left = max(left - w[j], float(lo[j]))
            for _ in range(3):                       # step out right
                if right >= hi[j]:
                    break
                xt[j] = right
                ev += 1
                if f(xt) > level:
                    break
                right = min(right + w[j], float(hi[j]))
            for _ in range(12):                      # shrink toward current point
                cand = left + rng.random() * (right - left)
                xt[j] = cand
                ev += 1
                ft = f(xt)
                if ft <= level:
                    x = xt.copy()
                    fx = ft
                    break
                if cand < xj:
                    left = cand
                else:
                    right = cand
        if sweep >= _N_BURN:
            out.append(x.copy())
        if ev >= _MAX_EVALS:
            break
    return out


def _build(theta, Xo, z):
    k, d = Xo.shape
    ell = np.exp(np.asarray(theta[:d], dtype=float))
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
        return None
    alpha = cho_solve((L, True), z)
    if not np.all(np.isfinite(alpha)):
        return None
    return ell, sf2, L, alpha, Xs, (Xs * Xs).sum(axis=1)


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
    theta_map, D, mu_l, lo, hi = _fit(Xo, z)
    thetas = [theta_map]
    try:
        def f(th):
            return _neg_log_post(th, D, z, mu_l, lo, hi)
        thetas += _slice(theta_map, f, lo, hi, rng)
    except Exception:
        thetas = [theta_map]
    n_use = max(1, min(len(thetas), _PRED_BUDGET // max(m, 1)))
    if n_use < len(thetas):
        pick = np.unique(np.round(np.linspace(0, len(thetas) - 1, n_use)).astype(int))
        thetas = [thetas[i] for i in pick]
    models = []
    for th in thetas:
        try:
            mod = _build(th, Xo, z)
        except Exception:
            mod = None
        if mod is not None:
            models.append(mod)
    if not models:
        raise np.linalg.LinAlgError("no usable model")
    fbest = float(z.max())
    S = len(models)
    scores = np.empty(m)
    for a in range(0, m, _CHUNK):
        Pc = Xp[a:a + _CHUNK]
        acc = np.empty((S, Pc.shape[0]))
        for i, (ell, sf2, L, alpha, Xs, sq_o) in enumerate(models):
            P = Pc / ell
            r2 = (P * P).sum(axis=1)[:, None] + sq_o[None, :] - 2.0 * (P @ Xs.T)
            Kpo = sf2 * _matern(np.sqrt(np.maximum(r2, 0.0)))
            mu = Kpo @ alpha
            V = solve_triangular(L, Kpo.T, lower=True)
            var = sf2 - (V * V).sum(axis=0)
            sig = np.sqrt(np.maximum(var, 1e-12))
            acc[i] = _log_ei(mu, sig, fbest)
        acc = np.where(np.isfinite(acc), acc, -np.inf)
        mx = acc.max(axis=0)
        base = np.where(np.isfinite(mx), mx, 0.0)
        scores[a:a + _CHUNK] = base + np.log(np.mean(np.exp(acc - base[None, :]), axis=0))
    scores = np.where(np.isfinite(scores), scores, -np.inf)
    if not np.isfinite(scores).any():
        raise ValueError("no finite acquisition values")
    scores = scores + 1e-9 * rng.random(m)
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
        with np.errstate(all="ignore"):
            idx = _gp_ei(Xo, y, Xp, rng)
        if 0 <= idx < m:
            return int(idx)
    except Exception:
        pass
    try:
        with np.errstate(all="ignore"):
            idx = _nn_fallback(_as2d(X_observed), y_observed, Xp, rng)
        if 0 <= idx < m:
            return int(idx)
    except Exception:
        pass
    return int(rng.integers(m))
