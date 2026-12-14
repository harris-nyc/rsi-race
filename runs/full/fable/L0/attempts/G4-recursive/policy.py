"""Generation 4 search policy: rank-warped inputs + Gaussian-process expected improvement.

One change relative to the promoted G1 policy: before the surrogate is built, every feature
column is replaced by its dense rank among the distinct values that the column takes over all
configurations of the task (observed and pending together), rescaled to [0, 1].

Why
  * The supplied columns are min-max scaled, which keeps whatever raw unit the hyperparameter
    was recorded in. A column recorded on a linear scale but spread over orders of magnitude
    has almost all rows crowded next to 0. A stationary kernel with a lengthscale floor cannot
    resolve those rows, so the surrogate is blind to that hyperparameter.
  * The dense rank is invariant to any monotone re-parameterization of a column, so the kernel
    geometry no longer depends on the recorded unit. Evenly spread columns, evenly spaced
    grids and 0/1 indicator columns are left (almost) unchanged, so the change is close to
    neutral where its premise is absent.
  * The union of observed and pending rows is the same set on every call of an episode, so
    the warp is identical on every call.

Model (unchanged)
  * Constant columns dropped. Outputs: low outliers clipped at median - 3 robust sigmas, then
    standardized.
  * Kernel: Matern-5/2 with one lengthscale per dimension (ARD), homoscedastic noise.
  * Hyperparameters: MAP estimate with a log-normal lengthscale prior whose median grows with
    sqrt(d); isotropic grid followed by coordinate sweeps (fixed evaluation count).
Acquisition (unchanged)
  * Expected improvement over the best posterior mean at the observed points, on every
    pending row. If all observed scores are equal, largest posterior variance.
Safety
  * If the warp raises, or the task is too large for its cost budget, raw columns are used.
  * Any other exception falls back to the 1-nearest-neighbour rule, then to index 0.
"""
import math

import numpy as np

try:
    from scipy.special import ndtr as _ndtr
except Exception:  # SciPy missing or broken: use math.erfc instead
    _ndtr = None

SQRT2 = math.sqrt(2.0)
SQRT5 = math.sqrt(5.0)
SQRT2PI = math.sqrt(2.0 * math.pi)

# Lengthscale prior: log ls ~ N(0.5*log(d) - 0.5, LS_PRIOR_SD^2). Random points in [0,1]^d have
# squared distance about d/6, so ls proportional to sqrt(d) keeps prior correlation near 0.75.
LS_PRIOR_SD = 1.0
LS_LOG_MIN = math.log(0.05)
LS_LOG_MAX = math.log(50.0)
ISO_OFFSETS = (-1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5)
SWEEP_STEPS = (0.7, 0.7, 0.35)

# Noise-to-signal ratio grid (table lookups are repeatable, but the response is not smooth).
LOG_ETA_GRID = tuple(math.log(v) for v in (1e-4, 1e-3, 1e-2, 1e-1))
LOG_ETA_MU = math.log(1e-3)
LOG_ETA_SD = 2.5

# Amplitude (signal variance, in standardized units): 1-D grid, weak prior centred on 1.
LOG_S2_GRID = np.linspace(-6.9, 6.9, 47)
LOG_S2_SD = 3.0

JITTER = 1e-8
CHUNK = 20000

# Rank warp. Values equal to 12 decimals are one level (inputs are in [0, 1], so this only
# merges floating-point noise). The warp sorts each column once per call; above this many
# matrix elements the sort cost could approach the CPU limit, so raw columns are used instead.
# The element count is the same on every call of an episode, so the choice never switches.
WARP_DECIMALS = 12
WARP_MAX_ELEMS = 3000000


def _norm_cdf(z):
    if _ndtr is not None:
        return _ndtr(z)
    flat = np.asarray(z, dtype=float).ravel()
    out = np.array([0.5 * math.erfc(-v / SQRT2) for v in flat.tolist()], dtype=float)
    return out.reshape(np.shape(z))


def _matern52(r2):
    r2 = np.maximum(r2, 0.0)
    r = np.sqrt(r2)
    return (1.0 + SQRT5 * r + (5.0 / 3.0) * r2) * np.exp(-SQRT5 * r)


def _ls_prior_mean(dd):
    return 0.5 * math.log(dd) - 0.5


def _rank_warp(Xo, Xp):
    """Dense-rank transform of every column over all configurations of the task.

    Returns (Wo, Wp, ok): warped observed rows, warped pending rows, and a boolean mask of the
    columns that have at least two distinct levels. A column with K levels maps its sorted
    levels to 0, 1/(K-1), ..., 1. Columns with one level are returned as zeros (ok False).
    """
    k = int(Xo.shape[0])
    allX = np.vstack([Xo, Xp])
    N = int(allX.shape[0])
    d = int(allX.shape[1])
    out = np.zeros((N, d), dtype=float)
    ok = np.zeros(d, dtype=bool)
    for j in range(d):
        col = np.round(allX[:, j], WARP_DECIMALS)
        uniq, inv = np.unique(col, return_inverse=True)
        K = int(uniq.shape[0])
        if K > 1:
            out[:, j] = np.asarray(inv, dtype=float).ravel() / float(K - 1)
            ok[j] = True
    return out[:k], out[k:], ok


def _standardize(y):
    """Clip low outliers, standardize. Returns (z, flat_flag)."""
    y = np.array(y, dtype=float).ravel()
    n = y.shape[0]
    med = float(np.median(y))
    s = 1.4826 * float(np.median(np.abs(y - med)))
    if not s > 0.0:
        s = float(y.std())
    if s > 0.0:
        y = np.maximum(y, med - 3.0 * s)
    mean = float(y.mean())
    sd = float(y.std())
    if not sd > 1e-12 * (1.0 + abs(mean)):
        return np.zeros(n), True
    return (y - mean) / sd, False


def _objective(log_ls, log_eta, D, z, mu_ls):
    """Negative log posterior (up to a constant) and the best amplitude on the grid."""
    n = z.shape[0]
    w = np.exp(-2.0 * log_ls)
    C = _matern52(np.tensordot(w, D, axes=1))
    A = C + (math.exp(log_eta) + JITTER) * np.eye(n)
    try:
        L = np.linalg.cholesky(A)
        u = np.linalg.solve(L, z)
    except np.linalg.LinAlgError:
        return np.inf, 1.0
    q = float(u @ u)
    logdet = 2.0 * float(np.log(np.diag(L)).sum())
    vals = 0.5 * (q * np.exp(-LOG_S2_GRID) + n * LOG_S2_GRID)
    vals = vals + LOG_S2_GRID ** 2 / (2.0 * LOG_S2_SD ** 2)
    i = int(np.argmin(vals))
    f = float(vals[i]) + 0.5 * logdet
    f += float(((log_ls - mu_ls) ** 2).sum()) / (2.0 * LS_PRIOR_SD ** 2)
    f += (log_eta - LOG_ETA_MU) ** 2 / (2.0 * LOG_ETA_SD ** 2)
    if not math.isfinite(f):
        return np.inf, 1.0
    return f, float(math.exp(float(LOG_S2_GRID[i])))


def _fit(D, z, dd):
    """Isotropic grid, then coordinate sweeps over per-dimension lengthscales and noise."""
    mu_ls = _ls_prior_mean(dd)
    best_f = np.inf
    best_ls = np.full(dd, min(max(mu_ls, LS_LOG_MIN), LS_LOG_MAX))
    best_eta = LOG_ETA_GRID[1]
    for t in ISO_OFFSETS:
        ls = np.full(dd, min(max(mu_ls + t, LS_LOG_MIN), LS_LOG_MAX))
        for le in LOG_ETA_GRID:
            f, _ = _objective(ls, le, D, z, mu_ls)
            if f < best_f:
                best_f, best_ls, best_eta = f, ls, le
    if not math.isfinite(best_f):
        return best_ls, best_eta
    if dd <= 60:
        steps = SWEEP_STEPS
    elif dd <= 200:
        steps = SWEEP_STEPS[:1]
    else:
        steps = ()
    for step in steps:
        for j in range(dd):
            base = float(best_ls[j])
            for sgn in (1.0, -1.0):
                v = min(max(base + sgn * step, LS_LOG_MIN), LS_LOG_MAX)
                if v == base:
                    continue
                cand = best_ls.copy()
                cand[j] = v
                f, _ = _objective(cand, best_eta, D, z, mu_ls)
                if f < best_f - 1e-9:
                    best_f, best_ls = f, cand
                    break
        for le in LOG_ETA_GRID:
            if le == best_eta:
                continue
            f, _ = _objective(best_ls, le, D, z, mu_ls)
            if f < best_f - 1e-9:
                best_f, best_eta = f, le
    return best_ls, best_eta


def _pick(score, rng):
    score = np.where(np.isfinite(score), score, -np.inf)
    mx = float(score.max())
    if not math.isfinite(mx):
        return int(rng.integers(len(score)))
    cand = np.flatnonzero(score >= mx - 1e-12 * abs(mx))
    if len(cand) <= 1:
        return int(np.argmax(score))
    return int(cand[int(rng.integers(len(cand)))])


def _gp_suggest(Xo, y, Xp, rng):
    m = Xp.shape[0]
    lo = np.minimum(Xo.min(axis=0), Xp.min(axis=0))
    hi = np.maximum(Xo.max(axis=0), Xp.max(axis=0))
    keep = (hi - lo) > 1e-12
    dd = int(keep.sum())
    if dd == 0:
        return int(rng.integers(m))
    Xo = np.ascontiguousarray(Xo[:, keep])
    Xp = np.ascontiguousarray(Xp[:, keep])

    # Rank warp (the one change in this revision). Falls back to raw columns on any problem.
    if (int(Xo.shape[0]) + int(m)) * dd <= WARP_MAX_ELEMS:
        try:
            Wo, Wp, ok = _rank_warp(Xo, Xp)
            n_ok = int(ok.sum())
            if n_ok > 0:
                new_o = np.ascontiguousarray(Wo[:, ok])
                new_p = np.ascontiguousarray(Wp[:, ok])
                if (new_o.shape[0] == Xo.shape[0] and new_p.shape[0] == m
                        and bool(np.isfinite(new_o).all()) and bool(np.isfinite(new_p).all())):
                    Xo, Xp, dd = new_o, new_p, n_ok
        except Exception:
            pass

    z, flat = _standardize(y)
    n = z.shape[0]
    mu_ls = _ls_prior_mean(dd)

    if flat:
        log_ls = np.full(dd, min(max(mu_ls, LS_LOG_MIN), LS_LOG_MAX))
        log_eta = LOG_ETA_GRID[1]
        s2 = 1.0
    else:
        diff = Xo[:, None, :] - Xo[None, :, :]
        D = np.ascontiguousarray(np.transpose(diff * diff, (2, 0, 1)))
        log_ls, log_eta = _fit(D, z, dd)
        _, s2 = _objective(log_ls, log_eta, D, z, mu_ls)

    inv_ls = np.exp(-log_ls)
    Ao = Xo * inv_ls
    so = (Ao * Ao).sum(axis=1)
    C = _matern52(so[:, None] + so[None, :] - 2.0 * (Ao @ Ao.T))
    A = C + (math.exp(log_eta) + JITTER) * np.eye(n)
    L = np.linalg.cholesky(A)
    Linv = np.linalg.solve(L, np.eye(n))
    alpha = Linv.T @ (Linv @ z)
    best = float((C @ alpha).max())

    mu_all = np.zeros(m)
    sd_all = np.zeros(m)
    for start in range(0, m, CHUNK):
        stop = min(start + CHUNK, m)
        B = Xp[start:stop] * inv_ls
        sb = (B * B).sum(axis=1)
        Ks = _matern52(sb[:, None] + so[None, :] - 2.0 * (B @ Ao.T))
        V = Ks @ Linv.T
        var = s2 * np.maximum(1.0 - (V * V).sum(axis=1), 1e-12)
        sd_all[start:stop] = np.sqrt(var)
        if not flat:
            mu_all[start:stop] = Ks @ alpha

    if flat:
        return _pick(sd_all, rng)

    zz = (mu_all - best) / sd_all
    ei = sd_all * (zz * _norm_cdf(zz) + np.exp(-0.5 * zz * zz) / SQRT2PI)
    ei = np.where(np.isfinite(ei), ei, -np.inf)
    if not float(ei.max()) > 1e-150:
        # EI has underflowed everywhere; its ordering is then governed by the z-score.
        return _pick(zz, rng)
    return _pick(ei, rng)


def _nn_fallback(Xo, y, Xp, rng):
    d = (Xp * Xp).sum(1)[:, None] + (Xo * Xo).sum(1)[None, :] - 2.0 * Xp @ Xo.T
    pred = y[np.argmin(d, axis=1)]
    pred = pred + 1e-12 * rng.random(len(pred))
    return int(np.argmax(pred))


def suggest(X_observed, y_observed, X_pending, seed):
    Xp = np.asarray(X_pending, dtype=float)
    if Xp.ndim != 2:
        Xp = Xp.reshape(len(Xp), -1)
    m = int(Xp.shape[0])
    if m <= 1:
        return 0
    try:
        rng = np.random.default_rng(seed)
    except Exception:
        rng = np.random.default_rng(abs(int(seed)))
    idx = None
    try:
        Xo = np.asarray(X_observed, dtype=float)
        if Xo.ndim != 2:
            Xo = Xo.reshape(len(Xo), -1)
        Xo = np.nan_to_num(Xo, nan=0.5, posinf=1.0, neginf=0.0)
        Xp = np.nan_to_num(Xp, nan=0.5, posinf=1.0, neginf=0.0)
        y = np.array(y_observed, dtype=float).ravel()
        fin = np.isfinite(y)
        if not fin.any():
            y = np.zeros(len(y))
        elif not fin.all():
            y[~fin] = y[fin].min()
        try:
            idx = _gp_suggest(Xo, y, Xp, rng)
        except Exception:
            idx = None
        if idx is None or not (0 <= int(idx) < m):
            idx = _nn_fallback(Xo, y, Xp, rng)
    except Exception:
        idx = 0
    idx = int(idx)
    if idx < 0 or idx >= m:
        idx = 0
    return idx
