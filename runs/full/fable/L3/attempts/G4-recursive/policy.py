"""Generation 4 search policy: GP expected improvement with a joint + main-effects kernel.

Kept from generation 2 (promoted): rank-warped features, robust score transform, MAP fit
with a fixed evaluation budget, expected improvement, space filling when all scores tie,
safety fallback.

The one change in this generation is the surrogate kernel:

  * Generations 1-2 used a single joint ARD Matern-5/2 kernel. Under that kernel two
    configurations are similar only if they are close in every relevant coordinate at once,
    so an effect of one coordinate (for example "large values of this feature are bad" or
    "this range of the feature gives a flat score") has to be relearned at every combination
    of the other coordinates. With 5 to 30 observations in 6 to 18 dimensions that is not
    possible, and expected improvement keeps exploring configurations whose only novelty is
    a new combination of coordinate values that were each already seen to be poor.
  * Now the kernel is a mixture
        K = (1 - a) * K_joint + a * (1/d) * sum_j K_j
    where K_joint is the generation-2 kernel and K_j is a one-dimensional Matern-5/2 kernel
    on feature j alone (a main effect). The same per-feature lengthscales drive both parts:
    the one-dimensional lengthscale is the joint one divided by sqrt(d), so the prior centre
    0.5 * sqrt(d) of the joint part corresponds to 0.5 on the unit interval. Every kernel in
    the mixture has unit diagonal, so the prior variance is unchanged.
  * The weight a is chosen from a small grid together with the nugget by the same MAP
    objective. a = 0 is exactly the generation-2 model, so the data decide whether the
    main-effects structure is used.
  * Cost guard: the main-effects part needs one (pending x observed) array per feature. It
    is enabled only when (all rows) * (features) <= 200,000, a quantity that is constant
    within an episode; otherwise the generation-2 model is used unchanged. If the mixed
    model raises for any reason the generation-2 model is tried before the random fallback.

Unchanged components:
  * Features: per-column ranks among distinct values (min-max when the task is very large).
  * Scores: low outliers winsorized (median - 2 sd, three passes), then standardized.
  * Fit: isotropic grid, then coordinate-wise doubling / halving under a weak log-normal
    prior; signal variance profiled out.
  * Acquisition: expected improvement over the best observed score (mean + sd if EI
    underflows everywhere).
  * All scores tied: pick the pending configuration farthest from every observed one.
  * Any numerical failure falls back to a seeded random valid index.

Constants are generic defaults, not tuned on the shown tasks:
  lengthscale prior centre 0.5*sqrt(d), prior sd 1.5 in log space, nugget grid
  1e-4/1e-2/1e-1, clip at 2 sd, mixture weights 0 / 0.5 / 0.9 (none, half, mostly main
  effects with a joint remainder that keeps local uncertainty alive).
"""
import numpy as np
from scipy.linalg import solve_triangular
from scipy.special import ndtr

_SQRT5 = 5.0 ** 0.5
_INV_SQRT_2PI = 0.3989422804014327
_NOISES = (1e-4, 1e-2, 1e-1)
_MIXES = (0.0, 0.5, 0.9)                   # weight of the main-effects part; 0 = generation 2
_JITTER = 1e-8
_LS_GRID = (0.1, 0.2, 0.4, 0.8, 1.6)      # multiples of sqrt(d)
_LS_CENTER = 0.5                           # prior centre, multiple of sqrt(d)
_LS_SPAN = 32.0                            # lengthscales stay within centre / 32 .. centre * 32
_PRIOR_SD = 1.5
_CLIP_SD = 2.0
_MAX_EVALS = 400
_MAX_PENDING = 100000
_MAX_RANK_ELEMS = 1500000                  # rows * columns above which the rank warp is skipped
_MAX_ADD_ELEMS = 200000                    # rows * columns above which main effects are skipped
_RANK_DECIMALS = 12                        # values equal to this many decimals are one level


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


def _m52(a):
    """Matern-5/2 correlation as a function of a = sqrt(5) * distance / lengthscale (a >= 0)."""
    return (1.0 + a + (a * a) / 3.0) * np.exp(-a)


def _matern52(D2):
    return _m52(_SQRT5 * np.sqrt(np.maximum(D2, 0.0)))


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


def _fit(Xo, z, mixes):
    """MAP estimate of per-feature log lengthscales, the nugget and the mixture weight.

    mixes is the tuple of admissible main-effects weights; (0.0,) gives the generation-2 fit.
    Returns (log_ls of shape (d,), noise, mix).
    """
    k, d = Xo.shape
    adiff = np.abs(Xo[:, None, :] - Xo[None, :, :])         # (k, k, d)
    diff2 = adiff * adiff                                    # (k, k, d)
    eye = np.eye(k)
    root_d = float(np.sqrt(d))
    center = float(np.log(_LS_CENTER * root_d))
    lo = center - float(np.log(_LS_SPAN))
    hi = center + float(np.log(_LS_SPAN))
    use_add = any(float(a) > 0.0 for a in mixes)
    add_scale = _SQRT5 * root_d                              # 1-D lengthscale = joint / sqrt(d)
    evals = [0]

    def objective(Kj, Ka, log_ls, noise, mix):
        evals[0] += 1
        if mix > 0.0:
            K = (1.0 - mix) * Kj + mix * Ka
        else:
            K = Kj
        K = K + (noise + _JITTER) * eye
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

    # Stage 1: isotropic grid over lengthscale, mixture weight and nugget.
    base = diff2.sum(axis=2)                                 # (k, k)
    best_f = np.inf
    best_l = center
    ni = len(_NOISES) - 1
    ai = 0
    for mult in _LS_GRID:
        l = float(np.log(mult * root_d))
        vec = np.full(d, l)
        Kj = _matern52(base * np.exp(-2.0 * l))
        if use_add:
            Ka = _m52((add_scale * float(np.exp(-l))) * adiff).mean(axis=2)
        else:
            Ka = None
        for a_idx in range(len(mixes)):
            for n_idx in range(len(_NOISES)):
                f = objective(Kj, Ka, vec, _NOISES[n_idx], float(mixes[a_idx]))
                if f < best_f:
                    best_f, best_l, ni, ai = f, l, n_idx, a_idx
    log_ls = np.full(d, float(best_l))
    if not np.isfinite(best_f):
        return log_ls, _NOISES[ni], float(mixes[ai])

    # Stage 2: coordinate-wise doubling / halving of each lengthscale.
    if d <= 40:
        sweeps = 2
    elif d <= 150:
        sweeps = 1
    else:
        sweeps = 0
    step = float(np.log(2.0))
    for _sweep in range(sweeps):
        inv2 = np.exp(-2.0 * log_ls)                         # (d,)
        D2 = diff2 @ inv2                                    # (k, k)
        Kj = _matern52(D2)
        if use_add:
            S = _m52(adiff * (add_scale * np.exp(-log_ls)))  # (k, k, d) one-coordinate kernels
            Ka = S.mean(axis=2)
        else:
            S = None
            Ka = None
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
                    Kj_new = _matern52(D2_new)
                    if use_add:
                        Sj_new = _m52((add_scale * float(np.exp(-new))) * adiff[:, :, j])
                        Ka_new = Ka + (Sj_new - S[:, :, j]) / float(d)
                    else:
                        Sj_new = None
                        Ka_new = None
                    f = objective(Kj_new, Ka_new, trial, _NOISES[ni], float(mixes[ai]))
                    if f < best_f - 1e-6:
                        best_f = f
                        log_ls = trial
                        inv2[j] = new_inv
                        D2 = D2_new
                        Kj = Kj_new
                        if use_add:
                            S[:, :, j] = Sj_new
                            Ka = Ka_new
                        moved = True
                    else:
                        break
                if moved:
                    moved_any = True
                    break
        for cand in range(len(_NOISES)):
            if cand == ni:
                continue
            f = objective(Kj, Ka, log_ls, _NOISES[cand], float(mixes[ai]))
            if f < best_f - 1e-6:
                best_f = f
                ni = cand
                moved_any = True
        for cand in range(len(mixes)):
            if cand == ai:
                continue
            f = objective(Kj, Ka, log_ls, _NOISES[ni], float(mixes[cand]))
            if f < best_f - 1e-6:
                best_f = f
                ai = cand
                moved_any = True
        if not moved_any or evals[0] >= _MAX_EVALS:
            break
    return log_ls, _NOISES[ni], float(mixes[ai])


def _gp_ei(Xo, z, Xp, mixes):
    """Expected improvement of every pending row under the fitted GP."""
    k, d = Xo.shape
    m = Xp.shape[0]
    log_ls, noise, mix = _fit(Xo, z, mixes)
    inv_ls = np.exp(-log_ls)                                 # (d,)
    A = Xo * inv_ls
    B = Xp * inv_ls
    K0 = _matern52(_sqdist(A, A))                            # (k, k)
    Ks = _matern52(_sqdist(B, A))                            # (m, k)
    if mix > 0.0:
        c = (_SQRT5 * float(np.sqrt(d))) * inv_ls            # (d,) one-coordinate scales
        Ka = np.zeros((k, k))
        Ksa = np.zeros((m, k))
        for j in range(d):
            xo = Xo[:, j]
            xp = Xp[:, j]
            Ka += _m52(float(c[j]) * np.abs(xo[:, None] - xo[None, :]))
            Ksa += _m52(float(c[j]) * np.abs(xp[:, None] - xo[None, :]))
        K0 = (1.0 - mix) * K0 + (mix / float(d)) * Ka
        Ks = (1.0 - mix) * Ks + (mix / float(d)) * Ksa
    K0 = 0.5 * (K0 + K0.T)
    eye = np.eye(k)
    L = None
    for extra in (0.0, 1e-6, 1e-4, 1e-2):
        try:
            cand = np.linalg.cholesky(K0 + (noise + _JITTER + extra) * eye)
        except np.linalg.LinAlgError:
            continue
        if np.isfinite(cand).all():
            L = cand
            break
    if L is None:
        raise FloatingPointError("kernel matrix not positive definite")
    Linv = solve_triangular(L, eye, lower=True, check_finite=False)
    w = Linv @ z
    sigma2 = max(float(w @ w) / k, 1e-12)
    alpha = Linv.T @ w
    mu = Ks @ alpha                                          # (m,)
    V = Ks @ Linv.T                                          # (m, k)
    var = sigma2 * np.maximum(1.0 - np.einsum('ij,ij->i', V, V), 1e-10)
    s = np.sqrt(var)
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
            d_eff = int(Fo.shape[1])
            rows = int(Fo.shape[0]) + int(Fp.shape[0])       # constant within an episode
            if d_eff >= 2 and rows * d_eff <= _MAX_ADD_ELEMS:
                mixes = _MIXES
            else:
                mixes = (0.0,)
            score = None
            if len(mixes) > 1:
                try:
                    score = _gp_ei(Fo, z, Fp, mixes)
                    if not np.isfinite(np.asarray(score, dtype=float)).any():
                        score = None
                except Exception:
                    score = None
            if score is None:
                score = _gp_ei(Fo, z, Fp, (0.0,))            # generation-2 model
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
