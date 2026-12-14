"""Generation 3 search policy: GP expected improvement on the predictive score distribution.

Structure kept from generations 1 and 2 (both promoted): rank-warped features, robust score
transform, ARD Matern-5/2 GP with a fixed-budget MAP fit, expected improvement over the best
recorded score, space filling when all scores tie, safety fallback.

The one change in this generation is the variance used by the acquisition:

  * Every result is a lookup of one recorded score, and the incumbent is the best RECORDED
    score. Generation 2 compared that incumbent with the latent GP mean using the latent
    variance only, so whatever the GP explained with its nugget was treated as measurement
    error that a new pick could not benefit from. Once the best region had been sampled a few
    times its latent variance collapsed, the latent mean sat below the (scattered) incumbent,
    and expected improvement moved to unexplored corners of the box. But the scatter is real:
    a new configuration in a good, scattered region can record a score above the incumbent.
  * Now the acquisition uses the predictive variance of a recorded score: latent variance plus
    the fitted nugget.
  * The nugget is one number for the whole space, while scatter is often local: a region
    where every configuration records the same value (a plateau) has none, a region where
    similar configurations record very different values has a lot. The predictive variance is
    therefore multiplied by a local calibration factor. For each observation the squared
    leave-one-out residual divided by its leave-one-out predictive variance is computed in
    closed form from the Cholesky factor already available (alpha_i^2 / [K^-1]_ii up to the
    signal variance), normalized to mean 1 over the observations and capped. The factor at a
    candidate is the kernel-weighted average of these values, shrunk towards 1 by one
    pseudo-observation and bounded. Limiting cases: equal residuals give a factor of 1
    everywhere; very long lengthscales (all weights equal) give a factor close to 1; a
    candidate far from every observation gets 1. In those cases only the nugget term differs
    from generation 2.

Unchanged components:
  * Features: each column replaced by the rank of its value among the column's distinct
    values (min-max features above 1.5 million elements).
  * Scores: low outliers winsorized (median - 2 sd, three passes), then standardized.
  * Surrogate: zero-mean GP, Matern-5/2, one lengthscale per feature, nugget from a small
    grid, signal variance profiled out; MAP fit by an isotropic grid followed by
    coordinate-wise doubling/halving under a weak log-normal prior.
  * Incumbent: best recorded (transformed) score.
  * All scores tied: pick the pending configuration farthest from every observed one.
  * Any numerical failure falls back to a seeded random valid index.

Constants are generic defaults, not tuned on the shown tasks:
  lengthscale prior centre 0.5*sqrt(d), prior sd 1.5 in log space, nugget grid
  1e-4/1e-2/1e-1, clip at 2 sd, values equal to 12 decimals count as the same level,
  standardized squared residuals capped at 4 (a two-sd surprise), one pseudo-observation of
  shrinkage, local factor bounded to [1/4, 4] (standard deviation halved or doubled at most).
"""
import numpy as np
from scipy.linalg import solve_triangular
from scipy.special import ndtr

_SQRT5 = 5.0 ** 0.5
_INV_SQRT_2PI = 0.3989422804014327
_NOISES = (1e-4, 1e-2, 1e-1)
_JITTER = 1e-8
_LS_GRID = (0.1, 0.2, 0.4, 0.8, 1.6)      # multiples of sqrt(d)
_LS_CENTER = 0.5                           # prior centre, multiple of sqrt(d)
_LS_SPAN = 32.0                            # lengthscales stay within centre / 32 .. centre * 32
_PRIOR_SD = 1.5
_CLIP_SD = 2.0
_MAX_EVALS = 400
_MAX_PENDING = 100000
_MAX_RANK_ELEMS = 1500000                  # rows * columns above which the rank warp is skipped
_RANK_DECIMALS = 12                        # values equal to this many decimals are one level
_SPREAD_CAP = 4.0                          # cap on standardized squared residuals and on the factor
_SPREAD_PSEUDO = 1.0                       # pseudo-observations pulling the local factor to 1


def _rng(seed):
    try:
        s = abs(int(seed))
    except Exception:
        s = 0
    return np.random.default_rng(s)


def _clean(X):
    X = np.array(X, dtype=float)
    if X.ndim == 1:
        X = X.reshape(-1, 1)
    X = X.reshape(X.shape[0], -1)
    if not np.isfinite(X).all():
        X = np.nan_to_num(X, nan=0.5, posinf=1.0, neginf=0.0)
    return X


def _sqdist(B, A):
    D2 = (B * B).sum(1)[:, None] + (A * A).sum(1)[None, :] - 2.0 * (B @ A.T)
    return np.maximum(D2, 0.0)


def _matern52(D2):
    a = _SQRT5 * np.sqrt(np.maximum(D2, 0.0))
    return (1.0 + a + (a * a) / 3.0) * np.exp(-a)


def _minmax_features(Xo, Xp):
    """Generation-1 representation: drop constant columns, rescale the rest to [0, 1]."""
    lo = np.minimum(Xo.min(axis=0), Xp.min(axis=0))
    hi = np.maximum(Xo.max(axis=0), Xp.max(axis=0))
    span = hi - lo
    keep = span > 1e-12
    if not keep.any():
        return Xo[:, :0], Xp[:, :0]
    Fo = (Xo[:, keep] - lo[keep]) / span[keep]
    Fp = (Xp[:, keep] - lo[keep]) / span[keep]
    return Fo, Fp


def _rank_features(Xo, Xp):
    """Replace each column by the rank of its value among the column's distinct values.

    Ranks are scaled to [0, 1]; columns with a single distinct value are dropped.
    Returns (features of observed rows, features of pending rows).
    """
    k = Xo.shape[0]
    Z = np.vstack([Xo, Xp])                                  # (k + m, d)
    n, d = Z.shape
    out = np.empty((n, d), dtype=float)
    keep = np.zeros(d, dtype=bool)
    for j in range(d):
        col = np.round(Z[:, j], _RANK_DECIMALS)
        uniq, inv = np.unique(col, return_inverse=True)
        q = int(uniq.shape[0])
        if q < 2:
            continue
        out[:, j] = np.asarray(inv, dtype=float).reshape(-1) / float(q - 1)
        keep[j] = True
    out = out[:, keep]
    return out[:k], out[k:]


def _features(Xo, Xp):
    """Rank-warped features when affordable, min-max features otherwise."""
    rows = Xo.shape[0] + Xp.shape[0]
    cols = max(int(Xo.shape[1]), 1)
    if rows * cols <= _MAX_RANK_ELEMS:
        try:
            Fo, Fp = _rank_features(Xo, Xp)
            if np.isfinite(Fo).all() and np.isfinite(Fp).all():
                return Fo, Fp
        except Exception:
            pass
    return _minmax_features(Xo, Xp)


def _transform(y):
    """Winsorize the low tail, then standardize. Returns (z, has_signal)."""
    z = np.array(y, dtype=float).ravel()
    good = np.isfinite(z)
    if not good.all():
        if not good.any():
            return np.zeros(len(z)), False
        z[~good] = z[good].min()
    for _ in range(3):
        s = float(z.std())
        if not (s > 0.0):
            break
        z = np.maximum(z, float(np.median(z)) - _CLIP_SD * s)
    s = float(z.std())
    if not (s > 1e-13 * (float(np.abs(z).max()) + 1e-300)):
        return np.zeros(len(z)), False
    return (z - z.mean()) / s, True


def _fit(Xo, z):
    """MAP estimate of per-feature log lengthscales and the nugget (fixed evaluation budget)."""
    k, d = Xo.shape
    diff2 = (Xo[:, None, :] - Xo[None, :, :]) ** 2          # (k, k, d)
    eye = np.eye(k)
    center = float(np.log(_LS_CENTER * np.sqrt(d)))
    lo = center - float(np.log(_LS_SPAN))
    hi = center + float(np.log(_LS_SPAN))
    evals = [0]

    def objective(D2, log_ls, noise):
        evals[0] += 1
        K = _matern52(D2) + (noise + _JITTER) * eye
        try:
            L = np.linalg.cholesky(K)
        except np.linalg.LinAlgError:
            return np.inf
        w = solve_triangular(L, z, lower=True, check_finite=False)
        q = float(w @ w)
        if not np.isfinite(q) or not (q > 0.0):
            return np.inf
        dev = (log_ls - center) / _PRIOR_SD
        val = 0.5 * k * np.log(q / k) + float(np.log(np.diag(L)).sum()) + 0.5 * float(dev @ dev)
        return float(val) if np.isfinite(val) else np.inf

    # Stage 1: isotropic grid.
    base = diff2.sum(axis=2)
    best_f = np.inf
    best_l = center
    ni = len(_NOISES) - 1
    for mult in _LS_GRID:
        l = float(np.log(mult * np.sqrt(d)))
        D2 = base * np.exp(-2.0 * l)
        vec = np.full(d, l)
        for cand, noise in enumerate(_NOISES):
            f = objective(D2, vec, noise)
            if f < best_f:
                best_f, best_l, ni = f, l, cand
    log_ls = np.full(d, float(best_l))
    if not np.isfinite(best_f):
        return log_ls, _NOISES[ni]

    # Stage 2: coordinate-wise doubling / halving of each lengthscale.
    if d <= 40:
        sweeps = 2
    elif d <= 150:
        sweeps = 1
    else:
        sweeps = 0
    step = float(np.log(2.0))
    for _sweep in range(sweeps):
        inv2 = np.exp(-2.0 * log_ls)
        D2 = diff2 @ inv2
        moved_any = False
        for j in range(d):
            if evals[0] >= _MAX_EVALS:
                break
            for direction in (1.0, -1.0):
                moved = False
                for _step in range(3):
                    new = float(log_ls[j] + direction * step)
                    if new > hi or new < lo:
                        break
                    trial = log_ls.copy()
                    trial[j] = new
                    new_inv = float(np.exp(-2.0 * new))
                    D2_new = D2 + diff2[:, :, j] * (new_inv - inv2[j])
                    f = objective(D2_new, trial, _NOISES[ni])
                    if f < best_f - 1e-6:
                        best_f = f
                        log_ls = trial
                        inv2[j] = new_inv
                        D2 = D2_new
                        moved = True
                    else:
                        break
                if moved:
                    moved_any = True
                    break
        for cand in range(len(_NOISES)):
            if cand == ni:
                continue
            f = objective(D2, log_ls, _NOISES[cand])
            if f < best_f - 1e-6:
                best_f = f
                ni = cand
                moved_any = True
        if not moved_any or evals[0] >= _MAX_EVALS:
            break
    return log_ls, _NOISES[ni]


def _local_spread(Linv, alpha, Ks):
    """Local calibration factor for the predictive variance of every pending row.

    Linv:  (k, k) inverse of the lower Cholesky factor of the kernel matrix (with nugget).
    alpha: (k,)   K^-1 z.
    Ks:    (m, k) kernel correlations between pending and observed rows, in [0, 1].

    The leave-one-out residual of observation i is alpha_i / [K^-1]_ii and its leave-one-out
    predictive variance is sigma2 / [K^-1]_ii, so the standardized squared residual is
    alpha_i^2 / [K^-1]_ii up to the constant sigma2, which the normalization to mean 1 removes.
    Returns an (m,) array in [1 / _SPREAD_CAP, _SPREAD_CAP]; all ones if anything is degenerate.
    """
    m = Ks.shape[0]
    try:
        kdiag = np.einsum('ij,ij->j', Linv, Linv)            # diagonal of K^-1, shape (k,)
        e = (alpha * alpha) / np.maximum(kdiag, 1e-300)      # (k,)
        if not np.isfinite(e).all():
            return np.ones(m)
        mean = float(e.mean())
        if not np.isfinite(mean) or not (mean > 0.0):
            return np.ones(m)
        e = np.minimum(e / mean, _SPREAD_CAP)                # (k,), mean at most 1
        W = np.clip(Ks, 0.0, 1.0)                            # (m, k)
        rho = (_SPREAD_PSEUDO + W @ e) / (_SPREAD_PSEUDO + W.sum(axis=1))
        rho = np.where(np.isfinite(rho), rho, 1.0)
        return np.clip(rho, 1.0 / _SPREAD_CAP, _SPREAD_CAP)
    except Exception:
        return np.ones(m)


def _gp_ei(Xo, z, Xp):
    """Expected improvement of the recorded score of every pending row under the fitted GP."""
    k = Xo.shape[0]
    log_ls, noise = _fit(Xo, z)
    inv_ls = np.exp(-log_ls)
    A = Xo * inv_ls
    B = Xp * inv_ls
    K0 = _matern52(_sqdist(A, A))
    K0 = 0.5 * (K0 + K0.T)
    eye = np.eye(k)
    L = None
    nugget = float(noise + _JITTER)
    for extra in (0.0, 1e-6, 1e-4, 1e-2):
        try:
            cand = np.linalg.cholesky(K0 + (noise + _JITTER + extra) * eye)
        except np.linalg.LinAlgError:
            continue
        if np.isfinite(cand).all():
            L = cand
            nugget = float(noise + _JITTER + extra)
            break
    if L is None:
        raise FloatingPointError("kernel matrix not positive definite")
    Linv = solve_triangular(L, eye, lower=True, check_finite=False)
    w = Linv @ z
    sigma2 = max(float(w @ w) / k, 1e-12)
    alpha = Linv.T @ w                                       # (k,)
    Ks = _matern52(_sqdist(B, A))                            # (m, k)
    mu = Ks @ alpha                                          # (m,)
    V = Ks @ Linv.T                                          # (m, k)
    latent = np.maximum(1.0 - np.einsum('ij,ij->i', V, V), 1e-10)   # (m,)
    rho = _local_spread(Linv, alpha, Ks)                     # (m,)
    var = sigma2 * (latent + nugget) * rho                   # predictive variance of a recorded score
    s = np.sqrt(np.maximum(var, 1e-300))
    u = (mu - float(z.max())) / s
    ei = s * (u * ndtr(u) + _INV_SQRT_2PI * np.exp(-0.5 * u * u))
    ei = np.where(np.isfinite(ei), ei, 0.0)
    if not (float(ei.max()) > 0.0):
        return mu + s
    return ei


def _argmax_tiebreak(score, rng):
    score = np.asarray(score, dtype=float)
    good = np.isfinite(score)
    if not good.any():
        return int(rng.integers(len(score)))
    top = float(np.abs(score[good]).max())
    s = np.where(good, score, -np.inf)
    s = s + 1e-9 * max(top, 1e-300) * rng.random(len(s))
    return int(np.argmax(s))


def _suggest(X_observed, y_observed, X_pending, seed):
    rng = _rng(seed)
    Xo = _clean(X_observed)
    Xp = _clean(X_pending)
    m = Xp.shape[0]
    if m <= 1:
        return 0
    y = np.asarray(y_observed, dtype=float).ravel()
    k = min(len(y), Xo.shape[0])
    Xo = Xo[:k]
    y = y[:k]

    sub = None
    if m > _MAX_PENDING:
        sub = np.sort(rng.choice(m, size=_MAX_PENDING, replace=False))
        Xp = Xp[sub]

    Fo, Fp = _features(Xo, Xp)
    if Fo.shape[1] == 0 or Fp.shape[0] != Xp.shape[0]:
        pick = int(rng.integers(Xp.shape[0]))
    else:
        z, has_signal = _transform(y)
        if has_signal:
            score = _gp_ei(Fo, z, Fp)
        else:
            score = _sqdist(Fp, Fo).min(axis=1)             # space filling when all scores tie
        pick = _argmax_tiebreak(score, rng)
    if sub is not None:
        pick = int(sub[pick])
    return int(pick)


def suggest(X_observed, y_observed, X_pending, seed):
    m = int(np.shape(X_pending)[0])
    try:
        idx = int(_suggest(X_observed, y_observed, X_pending, seed))
        if 0 <= idx < m:
            return idx
    except Exception:
        pass
    try:
        return int(_rng(seed).integers(m))
    except Exception:
        return 0
