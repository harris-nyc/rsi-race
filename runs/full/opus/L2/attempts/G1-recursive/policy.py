"""Generation 1 search policy: GP expected improvement on rank-transformed scores.

Change from G0 (1-nearest-neighbour greedy + 10% random steps):
  The 1-NN surrogate has no notion of uncertainty. When the best observed scores are tied
  (plateaus, step-shaped score tables, flat warm starts) its predictions tie as well. It then keeps
  sampling neighbours of the tied incumbents, and the 10% random steps are too rare and
  undirected to escape.
  This policy replaces it with one coherent model + acquisition:
    * Scores -> Gaussian-copula transform of average ranks (robust to raw scale, outliers, ties).
    * Matern-5/2 Gaussian process. ARD lengthscales come from penalised marginal likelihood
      (an isotropic grid, then coordinate sweeps) under a dimension-scaled log-normal prior.
      Signal amplitude is profiled out and noise is picked from a small grid.
    * Pick the pending configuration with the highest log expected improvement. Log-EI is
      computed in a numerically stable form, so far-from-incumbent candidates do not underflow
      into exact ties.
    * If every observed score is equal, there is no signal, so pick the pending point farthest
      from all observed points (space filling).
  Any internal error falls back to the G0 1-NN greedy rule, then to index 0.

Cost: about 120 + 8*d likelihood evaluations on a k x k matrix (k <= 30), plus O(m*k*d)
prediction. Candidates are subsampled deterministically only if m > 200000.
Constants are standard defaults or scale-free choices. None were tuned on the shown tasks.
"""
import math
import numpy as np

try:
    from scipy.special import ndtr as _ndtr, ndtri as _ndtri, erfcx as _erfcx
    _SCIPY = True
except Exception:  # pragma: no cover
    _SCIPY = False

LS_GRID = np.geomspace(0.02, 100.0, 20)        # per-dimension lengthscales, unit-cube inputs
NOISE_GRID = (1e-6, 1e-4, 1e-3, 1e-2, 5e-2, 2e-1)  # noise / signal variance ratio
ARD_FACTORS = (0.25, 0.5, 2.0, 4.0)
LS_MIN, LS_MAX = 0.01, 300.0
PRIOR_SD = math.sqrt(3.0)                      # log-normal lengthscale prior width
JITTER = 1e-8
MAX_CAND = 200000
_SQRT5 = math.sqrt(5.0)
_LOG_2PI = math.log(2.0 * math.pi)


def _clean_X(X):
    X = np.asarray(X, dtype=float)
    if X.ndim != 2:
        X = X.reshape(X.shape[0], -1)
    return np.nan_to_num(X, nan=0.5, posinf=1.0, neginf=0.0)


def _matern52(sq):
    sq = np.maximum(sq, 0.0)
    r5 = _SQRT5 * np.sqrt(sq)
    return (1.0 + r5 + (5.0 / 3.0) * sq) * np.exp(-r5)


def _avg_ranks(y):
    k = len(y)
    order = np.argsort(y, kind="mergesort")
    ys = y[order]
    r = np.empty(k)
    i = 0
    while i < k:
        j = i
        while j + 1 < k and ys[j + 1] == ys[i]:
            j += 1
        r[i:j + 1] = 0.5 * (i + j) + 1.0
        i = j + 1
    ranks = np.empty(k)
    ranks[order] = r
    return ranks


def _copula(y):
    k = len(y)
    u = (_avg_ranks(y) - 0.5) / k          # strictly inside (0, 1)
    z = _ndtri(u)
    return z - z.mean()


def _log_h(z):
    """log(phi(z) + z * Phi(z)), stable for very negative z."""
    out = np.empty_like(z)
    hi = z > -1.0
    zh = z[hi]
    phi = np.exp(-0.5 * zh * zh - 0.5 * _LOG_2PI)
    out[hi] = np.log(np.maximum(phi + zh * _ndtr(zh), 1e-300))
    lo = ~hi
    if lo.any():
        zl = z[lo]
        logphi = -0.5 * zl * zl - 0.5 * _LOG_2PI
        t = 1.0 + zl * math.sqrt(math.pi / 2.0) * _erfcx(-zl / math.sqrt(2.0))
        asym = logphi - 2.0 * np.log(-zl)
        out[lo] = np.where(t > 1e-10, logphi + np.log(np.maximum(t, 1e-300)), asym)
    return out


def _fit_gp(Xo, z):
    k, d = Xo.shape
    diff2 = (Xo[:, None, :] - Xo[None, :, :]) ** 2      # (k, k, d)
    eye = np.eye(k)
    mu0 = math.sqrt(2.0) + 0.5 * math.log(d)

    def objective(ls, g):
        sq = diff2 @ (1.0 / (ls * ls))
        C = _matern52(sq) + (g + JITTER) * eye
        try:
            L = np.linalg.cholesky(C)
        except np.linalg.LinAlgError:
            return -np.inf
        a = np.linalg.solve(L, z)
        s2 = max(float(a @ a) / k, 1e-12)
        val = -0.5 * k * math.log(s2) - float(np.log(np.diag(L)).sum())
        lp = (np.log(ls) - mu0) / PRIOR_SD
        val -= 0.5 * float(lp @ lp)
        return val if np.isfinite(val) else -np.inf

    best_val, best_ls, best_g = -np.inf, np.full(d, 1.0), 1e-3
    for v in LS_GRID:
        ls = np.full(d, float(v))
        for g in NOISE_GRID:
            val = objective(ls, g)
            if val > best_val:
                best_val, best_ls, best_g = val, ls, g

    if k >= 8 and d <= 100 and np.isfinite(best_val):
        sweeps = 2 if d <= 40 else 1
        ls = best_ls.copy()
        for _ in range(sweeps):
            improved = False
            for j in range(d):
                base = ls[j]
                keep = base
                for f in ARD_FACTORS:
                    t = min(max(base * f, LS_MIN), LS_MAX)
                    if t == base:
                        continue
                    ls[j] = t
                    val = objective(ls, best_g)
                    if val > best_val + 1e-9:
                        best_val, keep, improved = val, t, True
                ls[j] = keep
            if not improved:
                break
        for g in NOISE_GRID:
            val = objective(ls, g)
            if val > best_val + 1e-9:
                best_val, best_g = val, g
        best_ls = ls
    return best_ls, best_g


def _posterior(Xo, z, Xc, ls, g):
    k = len(z)
    A = Xo / ls
    B = Xc / ls
    sqo = ((A[:, None, :] - A[None, :, :]) ** 2).sum(-1)
    C = _matern52(sqo) + (g + JITTER) * np.eye(k)
    L = np.linalg.cholesky(C)
    a = np.linalg.solve(L, z)
    alpha = np.linalg.solve(L.T, a)
    s2 = max(float(a @ a) / k, 1e-12)
    sq = (B * B).sum(1)[:, None] + (A * A).sum(1)[None, :] - 2.0 * (B @ A.T)
    Ks = _matern52(sq)                                   # (m, k)
    mu = Ks @ alpha
    V = np.linalg.solve(L, Ks.T)                         # (k, m)
    var = s2 * np.maximum(1.0 - (V * V).sum(0), 1e-10)
    return mu, np.sqrt(var)


def _space_fill(Xo, Xp, rng):
    d2 = (Xp * Xp).sum(1)[:, None] + (Xo * Xo).sum(1)[None, :] - 2.0 * (Xp @ Xo.T)
    dmin = d2.min(1) + 1e-12 * rng.random(len(Xp))
    return int(np.argmax(dmin))


def _nn_greedy(Xo, y, Xp, rng):
    d = (Xp * Xp).sum(1)[:, None] + (Xo * Xo).sum(1)[None, :] - 2.0 * (Xp @ Xo.T)
    pred = y[np.argmin(d, axis=1)] + 1e-12 * rng.random(len(Xp))
    return int(np.argmax(pred))


def _suggest_gp(Xo, y, Xp, rng):
    finite = np.isfinite(y)
    if not finite.any():
        return _space_fill(Xo, Xp, rng)
    y = np.where(finite, y, y[finite].min())
    if (not _SCIPY) or float(np.ptp(y)) <= 0.0:
        return _space_fill(Xo, Xp, rng)
    m = len(Xp)
    if m > MAX_CAND:
        cand = np.sort(rng.choice(m, MAX_CAND, replace=False))
        Xc = Xp[cand]
    else:
        cand = None
        Xc = Xp
    z = _copula(y)
    ls, g = _fit_gp(Xo, z)
    mu, sd = _posterior(Xo, z, Xc, ls, g)
    zz = (mu - float(z.max())) / sd
    score = np.log(sd) + _log_h(zz)
    score = np.where(np.isfinite(score), score, -np.inf)
    if not np.isfinite(score).any():
        return _space_fill(Xo, Xp, rng)
    score = score + 1e-12 * rng.random(len(score))
    i = int(np.argmax(score))
    return int(cand[i]) if cand is not None else i


def suggest(X_observed, y_observed, X_pending, seed):
    Xp = _clean_X(X_pending)
    m = Xp.shape[0]
    if m <= 1:
        return 0
    try:
        Xo = _clean_X(X_observed)
        y = np.asarray(y_observed, dtype=float).ravel()
        with np.errstate(all="ignore"):
            idx = _suggest_gp(Xo, y, Xp, np.random.default_rng(seed))
        if 0 <= idx < m:
            return int(idx)
    except Exception:
        pass
    try:
        Xo = _clean_X(X_observed)
        y = np.nan_to_num(np.asarray(y_observed, dtype=float).ravel(), nan=-1e300)
        with np.errstate(all="ignore"):
            idx = _nn_greedy(Xo, y, Xp, np.random.default_rng(seed))
        if 0 <= idx < m:
            return int(idx)
    except Exception:
        pass
    return 0
