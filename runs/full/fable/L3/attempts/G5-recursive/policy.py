"""Generation 5 search policy: GP expected improvement with a joint + main-effects kernel.

Kept from the promoted generations 1 and 2: rank-warped features, robust score transform,
Matern-5/2 GP with one lengthscale per feature and a fixed-budget MAP fit, expected
improvement, space filling when all scores tie, safety fallback.

The one change in this generation is the surrogate kernel:

  * Generations 1-2 used only a joint ARD kernel. A joint kernel must relearn the effect of
    one coordinate at every combination of the other coordinates. After a value of one
    feature has been seen to be bad (or to sit on a plateau of identical scores), a pending
    row with that value but different other coordinates is still "far away", so its
    prediction reverts to the prior mean with full prior variance and it attracts
    exploration again.
  * Now K = (1 - w) * joint Matern + w * (1/d) * sum_j one-dimensional Matern on feature j,
    with w = 0.5 fixed and ALWAYS active (not gated by a model comparison). The
    one-dimensional components carry main effects across all combinations of the other
    features; the joint part keeps the ability to model interactions.
  * Both parts share the fitted per-feature lengthscales. The joint lengthscales are
    expressed in units of sqrt(d), so component j uses lengthscale l_j / sqrt(d), which
    puts it on the natural scale of the unit interval.
  * A feature with a very long lengthscale turns its component into a constant kernel, so
    irrelevant features act as a learned constant mean.
  * Prior variance on the diagonal is still 1, so the predictive formulas are unchanged.
  * Cost guard: the additive part needs one (rows x observations) kernel per feature. If
    rows * observations * features exceeds 6 million elements the pending rows are
    subsampled to fit; if that would leave fewer than 3000 rows the additive part is
    dropped (w = 0, exactly the generation-2 kernel). Any error in the new path retries
    with w = 0.

Unchanged components:
  * Features: per-column ranks among distinct values (min-max when too large).
  * Scores: low outliers winsorized (median - 2 sd, three passes), then standardized.
  * Fit: nugget from a small grid, signal variance profiled out; isotropic grid followed by
    coordinate-wise doubling/halving under a weak log-normal prior.
  * Acquisition: expected improvement over the best observed score (mean + sd if EI
    underflows everywhere).
  * All scores tied: farthest pending configuration from every observed one.
  * Any numerical failure falls back to a seeded random valid index.

Constants are generic defaults, not tuned on the shown tasks: the additive weight 0.5 is
the uninformed equal split between main effects and interactions.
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
_ADD_WEIGHT = 0.5                          # share of prior variance given to main effects
_ADD_BUDGET = 6000000                      # rows * observations * features for the additive part
_ADD_MIN_ROWS = 3000                       # below this many affordable rows, drop the additive part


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


def _fit(Xo, z, w):
    """MAP estimate of per-feature log lengthscales and the nugget (fixed evaluation budget).

    Kernel: (1 - w) * joint Matern + (w / d) * sum of one-dimensional Matern components.
    Component j uses lengthscale l_j / sqrt(d). With w == 0 this is the generation-2 fit.
    """
    k, d = Xo.shape
    dd = float(d)
    use_add = bool(w > 0.0)
    diff2 = (Xo[:, None, :] - Xo[None, :, :]) ** 2          # (k, k, d)
    eye = np.eye(k)
    center = float(np.log(_LS_CENTER * np.sqrt(d)))
    lo = center - float(np.log(_LS_SPAN))
    hi = center + float(np.log(_LS_SPAN))
    evals = [0]

    def mix(D2, S):
        Kj = _matern52(D2)                                   # (k, k)
        if use_add:
            return (1.0 - w) * Kj + (w / dd) * S
        return Kj

    def objective(K, log_ls, noise):
        evals[0] += 1
        try:
            L = np.linalg.cholesky(K + (noise + _JITTER) * eye)
        except np.linalg.LinAlgError:
            return np.inf
        if not np.isfinite(L).all():
            return np.inf
        v = solve_triangular(L, z, lower=True, check_finite=False)
        q = float(v @ v)
        if not np.isfinite(q) or not (q > 0.0):
            return np.inf
        dev = (log_ls - center) / _PRIOR_SD
        val = 0.5 * k * np.log(q / k) + float(np.log(np.diag(L)).sum()) + 0.5 * float(dev @ dev)
        return float(val) if np.isfinite(val) else np.inf

    # Stage 1: isotropic grid.
    base = diff2.sum(axis=2)                                 # (k, k)
    best_f = np.inf
    best_l = center
    ni = len(_NOISES) - 1
    for mult in _LS_GRID:
        l = float(np.log(mult * np.sqrt(d)))
        e = float(np.exp(-2.0 * l))
        S = None
        if use_add:
            S = _matern52(diff2 * (dd * e)).sum(axis=2)      # (k, k)
        K = mix(base * e, S)
        vec = np.full(d, l)
        for cand, noise in enumerate(_NOISES):
            f = objective(K, vec, noise)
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
        inv2 = np.exp(-2.0 * log_ls)                         # (d,)
        D2 = diff2 @ inv2                                    # (k, k)
        C = None
        S = None
        if use_add:
            C = _matern52(diff2 * (dd * inv2))               # (k, k, d)
            S = C.sum(axis=2)                                # (k, k)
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
                    cj = None
                    S_new = None
                    if use_add:
                        cj = _matern52(diff2[:, :, j] * (dd * new_inv))   # (k, k)
                        S_new = S - C[:, :, j] + cj
                    f = objective(mix(D2_new, S_new), trial, _NOISES[ni])
                    if f < best_f - 1e-6:
                        best_f = f
                        log_ls = trial
                        inv2[j] = new_inv
                        D2 = D2_new
                        if use_add:
                            C[:, :, j] = cj
                            S = S_new
                        moved = True
                    else:
                        break
                if moved:
                    moved_any = True
                    break
        K_cur = mix(D2, S)
        for cand in range(len(_NOISES)):
            if cand == ni:
                continue
            f = objective(K_cur, log_ls, _NOISES[cand])
            if f < best_f - 1e-6:
                best_f = f
                ni = cand
                moved_any = True
        if not moved_any or evals[0] >= _MAX_EVALS:
            break
    return log_ls, _NOISES[ni]


def _cross(Bs, As, w):
    """Kernel between rows of Bs (m, d) and As (k, d); both already divided by lengthscales."""
    K = _matern52(_sqdist(Bs, As))                           # (m, k)
    if not (w > 0.0):
        return K
    d = int(As.shape[1])
    c = _SQRT5 * float(np.sqrt(d))                           # component lengthscale l_j / sqrt(d)
    acc = np.zeros(K.shape, dtype=float)
    third = 1.0 / 3.0
    for j in range(d):
        a = np.abs(Bs[:, j][:, None] - As[:, j][None, :])    # (m, k)
        a *= c
        p = a * a
        p *= third
        p += a
        p += 1.0
        np.negative(a, out=a)
        np.exp(a, out=a)
        p *= a
        acc += p
    K *= (1.0 - w)
    acc *= (w / float(d))
    K += acc
    return K


def _gp_ei(Xo, z, Xp, w):
    """Expected improvement of every pending row under the fitted GP."""
    k = Xo.shape[0]
    log_ls, noise = _fit(Xo, z, w)
    inv_ls = np.exp(-log_ls)
    A = Xo * inv_ls
    B = Xp * inv_ls
    K0 = _cross(A, A, w)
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
    v = Linv @ z
    sigma2 = max(float(v @ v) / k, 1e-12)
    alpha = Linv.T @ v
    Ks = _cross(B, A, w)                                     # (m, k)
    mu = Ks @ alpha
    V = Ks @ Linv.T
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
            kk = int(Fo.shape[0])
            d = int(Fo.shape[1])
            mm = int(Fp.shape[0])
            w = _ADD_WEIGHT
            sel = None
            allowed = int(_ADD_BUDGET // max(kk * d, 1))
            if mm > allowed:
                if allowed >= _ADD_MIN_ROWS:
                    sel = np.sort(rng.choice(mm, size=allowed, replace=False))
                else:
                    w = 0.0                                  # generation-2 kernel on all rows
            try:
                score = _gp_ei(Fo, z, Fp if sel is None else Fp[sel], w)
            except Exception:
                sel = None
                score = _gp_ei(Fo, z, Fp, 0.0)
            pick = _argmax_tiebreak(score, rng)
            if sel is not None:
                pick = int(sel[pick])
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
