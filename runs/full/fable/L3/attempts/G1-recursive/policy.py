"""Generation 1 search policy: Gaussian-process expected improvement with a robust fit.

Replaces the 1-nearest-neighbour greedy rule (which has no notion of uncertainty and keeps
re-sampling tied plateaus) with one calibrated surrogate:

  * Features: constant columns dropped, remaining columns rescaled to [0, 1].
  * Scores: low outliers winsorized (median - 2 sd, three passes), then standardized. The
    argmax is never altered; only very bad results are pulled towards the bulk so that they
    do not flatten the differences among good configurations.
  * Surrogate: zero-mean GP, Matern-5/2 kernel with one lengthscale per feature (ARD), a
    nugget chosen from a small grid, and the signal variance profiled out analytically.
    Hyperparameters are a MAP estimate found with a fixed-budget search: an isotropic grid
    followed by coordinate-wise doubling/halving of each lengthscale under a weak log-normal
    prior. No iterative optimizer, so the cost per decision is bounded and deterministic.
  * Acquisition: expected improvement over the best observed score. If EI underflows
    everywhere, mean + sd is used instead.
  * All scores tied (no signal at all): pick the pending configuration farthest from every
    observed one (space filling) instead of a random one.
  * Any numerical failure falls back to a seeded random valid index, so an episode never ends
    on an exception.

Constants are generic defaults chosen from first principles, not tuned on the shown tasks:
  lengthscale prior centre 0.5*sqrt(d) (corner-to-corner distance of the unit cube is about
  two lengthscales), prior sd 1.5 in log space, nugget grid 1e-4/1e-2/1e-1, clip at 2 sd.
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


def _gp_ei(Xo, z, Xp):
    """Expected improvement of every pending row under the fitted GP."""
    k = Xo.shape[0]
    log_ls, noise = _fit(Xo, z)
    inv_ls = np.exp(-log_ls)
    A = Xo * inv_ls
    B = Xp * inv_ls
    K0 = _matern52(_sqdist(A, A))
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
    Ks = _matern52(_sqdist(B, A))                           # (m, k)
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

    lo = np.minimum(Xo.min(axis=0), Xp.min(axis=0))
    hi = np.maximum(Xo.max(axis=0), Xp.max(axis=0))
    span = hi - lo
    keep = span > 1e-12
    if not keep.any():
        pick = int(rng.integers(Xp.shape[0]))
    else:
        Xo = (Xo[:, keep] - lo[keep]) / span[keep]
        Xp = (Xp[:, keep] - lo[keep]) / span[keep]
        z, has_signal = _transform(y)
        if has_signal:
            score = _gp_ei(Xo, z, Xp)
        else:
            score = _sqdist(Xp, Xo).min(axis=1)             # space filling when all scores tie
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
