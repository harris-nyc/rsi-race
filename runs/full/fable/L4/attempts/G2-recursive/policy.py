"""Generation 2 search policy: GP surrogate + log expected improvement on
pool-quantile-warped inputs.

Change from generation 1 (one mechanism): input geometry.
  Feature columns arrive min-max scaled. When a column is heavy-tailed (most
  configurations piled up at one end of [0, 1], a few far away), two things go wrong:
    * candidates that differ only inside the pile are closer than the smallest
      length-scale the model may use, so it cannot tell good from bad ones there;
    * "far from what was tried" points at the nearly empty part of the cube, so
      exploration is spent on a handful of atypical configurations.
  Fix: each column is replaced by its mid-rank empirical CDF computed over all
  configurations of the task (observed + pending), rescaled to span [0, 1].
  The map is monotone per column, is close to the identity for columns that are
  already evenly spread, undoes any monotone mis-scaling (e.g. a missing log), and
  makes distance mean "fraction of the candidate pool between two values". It uses
  configurations only, never scores. No constant is introduced.

Unchanged from generation 1
  * y transform: scores far below the median are log-compressed, then standardised.
  * Surrogate: ordinary-kriging GP, ARD Matern-5/2 kernel, small noise term.
  * Hyper-parameters: MAP with a log-normal prior on each length-scale centred at
    0.5*sqrt(d); fixed isotropic grid followed by a bounded coordinate search.
  * Acquisition: log expected improvement on every scored pending row.
  * All observed scores equal -> pick the largest posterior uncertainty.
  * Any numerical failure falls back to the nearest-neighbour rule; the returned
    index is always validated.

Work is bounded by construction: the number of rows scored is capped so that
rows * columns (the size of the per-column sorts) stays below a fixed budget.
"""
import math

import numpy as np
from scipy.linalg import solve_triangular
from scipy.special import ndtr

SQRT5 = math.sqrt(5.0)
LOG_SQRT_2PI = 0.5 * math.log(2.0 * math.pi)
INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)

JITTER = 1e-6                       # numerical floor on the diagonal (correlation units)
ELL_CENTER = 0.5                    # prior median length-scale, in units of sqrt(d)
ELL_PRIOR_SD = 1.0                  # prior sd of log length-scale
ELL_HALF_RANGE = 3.0                # hard bounds: prior median * exp(+-3)
ISO_OFFSETS = (-1.8, -1.2, -0.6, 0.0, 0.6, 1.2, 1.8)   # isotropic grid (log units)
COORD_STEPS = (1.0, 1.0, 0.5)       # coordinate-search step per sweep (log units)
LOG_ETA_GRID = tuple(math.log(v) for v in (1e-5, 1e-3, 1e-2, 1e-1))  # noise / signal
LOG_ETA_CENTER = math.log(1e-3)
LOG_ETA_SD = 2.5
MAX_COORD_EVALS = 480               # hard cap on likelihood evaluations in the search
MAX_PENDING = 60000                 # rows scored per decision (seeded subsample above)
MAX_CELLS = 1.0e6                   # rows * columns budget for the per-column sorts
MIN_PENDING = 1000                  # never subsample below this many rows
WINSOR = 2.0                        # compress scores below median - 2*(best - median)


def _transform_y(y):
    """Monotone, robust standardisation. Returns (ys, informative)."""
    y = np.array(y, dtype=float).ravel()
    ok = np.isfinite(y)
    if not ok.all():
        fill = float(y[ok].min()) if ok.any() else 0.0
        y = np.where(ok, y, fill)
    med = float(np.median(y))
    top = float(y.max())
    s = top - med
    if s > 1e-12 * max(1.0, abs(top)):
        lo = med - WINSOR * s
        below = y < lo
        if below.any():
            y = y.copy()
            y[below] = lo - s * np.log1p((lo - y[below]) / s)
    mean = float(y.mean())
    sd = float(y.std())
    if not (sd > 1e-12 * max(1.0, abs(mean))):
        return np.zeros_like(y), False
    ys = (y - mean) / sd
    if not np.all(np.isfinite(ys)):
        return np.zeros_like(y), False
    return ys, True


def _warp_columns(Xo, Xp):
    """Per-column mid-rank empirical CDF over the union of rows, rescaled to [0, 1].

    Xo: (k, d), Xp: (m, d). Returns arrays of the same shapes. Ties share one value;
    a constant column becomes all zeros (and is dropped later).
    """
    k = Xo.shape[0]
    Z = np.vstack([Xo, Xp])                                   # (k + m, d)
    n_rows, d = Z.shape
    U = np.zeros((n_rows, d), dtype=float)
    for j in range(d):
        vals, inv, counts = np.unique(Z[:, j], return_inverse=True,
                                      return_counts=True)
        if vals.shape[0] <= 1:
            continue
        inv = np.asarray(inv).ravel()
        counts = counts.astype(float)
        mid = (np.cumsum(counts) - 0.5 * counts) / float(n_rows)   # (n_unique,)
        span = float(mid[-1] - mid[0])
        if not (span > 0.0):
            continue
        U[:, j] = ((mid - mid[0]) / span)[inv]
    if not np.all(np.isfinite(U)):
        raise FloatingPointError("non-finite warp")
    return U[:k], U[k:]


def _matern52(r2):
    r2 = np.maximum(r2, 0.0)
    a = SQRT5 * np.sqrt(r2)
    return (1.0 + a + (5.0 / 3.0) * r2) * np.exp(-a)


def _neg_log_post(D2, rhs, log_ell, log_eta, center):
    """Negative concentrated log marginal likelihood plus log-normal priors."""
    n = rhs.shape[0]
    w = np.exp(-2.0 * log_ell)
    K = _matern52((D2 @ w).reshape(n, n))
    K.flat[:: n + 1] += math.exp(log_eta) + JITTER
    try:
        L = np.linalg.cholesky(K)
    except np.linalg.LinAlgError:
        return np.inf
    A = solve_triangular(L, rhs, lower=True, check_finite=False)
    a = A[:, 0]
    b = A[:, 1]
    bb = float(b @ b)
    if not (bb > 0.0):
        return np.inf
    mu = float(b @ a) / bb
    res = a - mu * b
    s2 = max(float(res @ res) / n, 1e-10)
    val = 0.5 * n * math.log(s2) + float(np.log(np.diag(L)).sum())
    val += 0.5 * float((((log_ell - center) / ELL_PRIOR_SD) ** 2).sum())
    val += 0.5 * ((log_eta - LOG_ETA_CENTER) / LOG_ETA_SD) ** 2
    if not np.isfinite(val):
        return np.inf
    return float(val)


def _fit(Xo, ys, rng):
    """MAP length-scales (log) and noise ratio (log); bounded number of evaluations."""
    n, d = Xo.shape
    diff = Xo[:, None, :] - Xo[None, :, :]
    D2 = np.ascontiguousarray((diff * diff).reshape(n * n, d))
    rhs = np.column_stack([ys, np.ones(n)])
    center = math.log(ELL_CENTER * math.sqrt(d))
    lo = center - ELL_HALF_RANGE
    hi = center + ELL_HALF_RANGE

    best_val = np.inf
    best_ell = np.full(d, center)
    best_eta = LOG_ETA_GRID[1]
    for off in ISO_OFFSETS:
        ell = np.full(d, center + off)
        for le in LOG_ETA_GRID:
            v = _neg_log_post(D2, rhs, ell, le, center)
            if v < best_val:
                best_val, best_ell, best_eta = v, ell, le

    if np.isfinite(best_val):
        order = rng.permutation(d)
        evals = 0
        for step in COORD_STEPS:
            for j in order:
                if evals >= MAX_COORD_EVALS:
                    break
                cur = float(best_ell[j])
                for delta in (-step, step):
                    new = min(max(cur + delta, lo), hi)
                    if abs(new - cur) < 1e-9:
                        continue
                    cand = best_ell.copy()
                    cand[j] = new
                    v = _neg_log_post(D2, rhs, cand, best_eta, center)
                    evals += 1
                    if v < best_val - 1e-9:
                        best_val, best_ell = v, cand
        for le in LOG_ETA_GRID:
            v = _neg_log_post(D2, rhs, best_ell, le, center)
            if v < best_val - 1e-9:
                best_val, best_eta = v, le
    return best_ell, best_eta


def _posterior(Xo, ys, Xp, log_ell, log_eta):
    """Ordinary-kriging posterior mean and latent standard deviation at Xp."""
    n = Xo.shape[0]
    sw = np.exp(-log_ell)
    Xos = Xo * sw
    Xps = Xp * sw
    diff = Xos[:, None, :] - Xos[None, :, :]
    K = _matern52((diff * diff).sum(axis=2))
    K.flat[:: n + 1] += math.exp(log_eta) + JITTER
    L = np.linalg.cholesky(K)
    rhs = np.column_stack([ys, np.ones(n)])
    A = solve_triangular(L, rhs, lower=True, check_finite=False)
    a = A[:, 0]
    b = A[:, 1]
    bb = float(b @ b)
    mu = float(b @ a) / bb
    res = a - mu * b
    s2 = max(float(res @ res) / n, 1e-10)

    r2 = (Xps * Xps).sum(axis=1)[:, None] + (Xos * Xos).sum(axis=1)[None, :] \
        - 2.0 * (Xps @ Xos.T)
    Kpo = _matern52(r2)                                        # (m, n)
    V = solve_triangular(L, np.ascontiguousarray(Kpo.T), lower=True,
                         check_finite=False)                   # (n, m)
    mean = mu + res @ V                                        # (m,)
    q = (V * V).sum(axis=0)
    u = 1.0 - b @ V
    var = s2 * np.maximum(1.0 - q + (u * u) / bb, 1e-12)
    sd = np.sqrt(var)
    if not (np.all(np.isfinite(mean)) and np.all(np.isfinite(sd))):
        raise FloatingPointError("non-finite posterior")
    return mean, sd


def _log_ei(mean, sd, best):
    """log of expected improvement, stable for very negative z."""
    z = (mean - best) / sd
    out = np.empty_like(z)
    hi = z > -6.0
    zh = z[hi]
    h = INV_SQRT_2PI * np.exp(-0.5 * zh * zh) + zh * ndtr(zh)
    out[hi] = np.log(np.maximum(h, 1e-300))
    lo = ~hi
    z2 = z[lo] * z[lo]
    out[lo] = -0.5 * z2 - LOG_SQRT_2PI - np.log(z2) \
        + np.log1p(-3.0 / z2 + 15.0 / (z2 * z2))
    return out + np.log(sd)


def _gp_suggest(Xo, y, Xp, rng):
    m = Xp.shape[0]
    Xo = np.nan_to_num(Xo, nan=0.5, posinf=1.0, neginf=0.0)
    Xp = np.nan_to_num(Xp, nan=0.5, posinf=1.0, neginf=0.0)
    if Xo.shape[1] != Xp.shape[1]:
        raise ValueError("column mismatch")

    d_raw = max(int(Xp.shape[1]), 1)
    cap = int(min(MAX_PENDING, max(MIN_PENDING, MAX_CELLS // d_raw)))
    cand = None
    if m > cap:
        cand = np.sort(rng.choice(m, size=cap, replace=False))
        Xp = Xp[cand]

    # Generation 2: pool-quantile geometry. If the warp itself fails, keep raw scale.
    try:
        Xo_w, Xp_w = _warp_columns(Xo, Xp)
        if Xo_w.shape == Xo.shape and Xp_w.shape == Xp.shape:
            Xo, Xp = Xo_w, Xp_w
    except Exception:
        pass

    lo = np.minimum(Xo.min(axis=0), Xp.min(axis=0))
    hi = np.maximum(Xo.max(axis=0), Xp.max(axis=0))
    keep = (hi - lo) > 1e-12
    if not keep.any():
        j = int(rng.integers(Xp.shape[0]))
        if cand is not None:
            j = int(cand[j])
        return j
    Xo = np.ascontiguousarray(Xo[:, keep])
    Xp = np.ascontiguousarray(Xp[:, keep])
    d = Xo.shape[1]

    ys, informative = _transform_y(y)
    if informative:
        log_ell, log_eta = _fit(Xo, ys, rng)
    else:
        log_ell = np.full(d, math.log(ELL_CENTER * math.sqrt(d)))
        log_eta = LOG_ETA_GRID[1]

    mean, sd = _posterior(Xo, ys, Xp, log_ell, log_eta)
    acq = _log_ei(mean, sd, float(ys.max()))
    acq = np.where(np.isfinite(acq), acq, -np.inf)
    acq = acq + 1e-9 * rng.random(acq.shape[0])               # deterministic tie-break
    j = int(np.argmax(acq))
    if cand is not None:
        j = int(cand[j])
    return j


def _nn_fallback(Xo, y, Xp, rng):
    """Generation 0 rule (without random exploration), on the raw scale."""
    Xo = np.nan_to_num(Xo, nan=0.5, posinf=1.0, neginf=0.0)
    Xp = np.nan_to_num(Xp, nan=0.5, posinf=1.0, neginf=0.0)
    y = np.nan_to_num(y, nan=-1e300, posinf=1e300, neginf=-1e300)
    d2 = (Xp * Xp).sum(axis=1)[:, None] + (Xo * Xo).sum(axis=1)[None, :] \
        - 2.0 * (Xp @ Xo.T)
    pred = y[np.argmin(d2, axis=1)]
    pred = pred + 1e-12 * rng.random(pred.shape[0])
    return int(np.argmax(pred))


def suggest(X_observed, y_observed, X_pending, seed):
    try:
        s = int(seed) % (2 ** 32)
    except Exception:
        s = 0
    Xp = np.asarray(X_pending, dtype=float)
    m = int(Xp.shape[0])
    if m <= 1:
        return 0
    Xp = Xp.reshape(m, -1)
    y = np.asarray(y_observed, dtype=float).ravel()
    Xo = np.asarray(X_observed, dtype=float).reshape(y.shape[0], -1)

    try:
        with np.errstate(all="ignore"):
            idx = _gp_suggest(Xo, y, Xp, np.random.default_rng(s))
        if 0 <= idx < m:
            return int(idx)
    except Exception:
        pass
    try:
        with np.errstate(all="ignore"):
            idx = _nn_fallback(Xo, y, Xp, np.random.default_rng(s))
        if 0 <= idx < m:
            return int(idx)
    except Exception:
        pass
    return 0
