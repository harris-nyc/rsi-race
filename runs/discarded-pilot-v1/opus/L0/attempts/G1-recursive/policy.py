"""Generation 1 search policy: Gaussian-process expected improvement on rank-transformed scores.

Failure addressed: the 1-nearest-neighbour greedy surrogate has no notion of uncertainty
and no way to break ties. On tasks whose recorded scores are quantized or form plateaus,
many pending configurations share the best prediction. The pick is then effectively
random inside already-explored basins. The same happens when every warm-start score is
equal, where all predictions are tied.

Mechanism of this revision:
  * Scores are replaced by normal scores of their average ranks (a copula transform). This
    makes the surrogate invariant to the raw scale and robust to outliers, tiny score
    differences and repeated values.
  * An isotropic Matern-5/2 GP is fitted by maximum marginal likelihood over a fixed grid.
    The lengthscale is expressed relative to sqrt(number of varying columns), so it carries
    no task-specific constant. A weak log-normal prior is placed on the lengthscale, and a
    small noise grid lets plateaus and ties be explained as noise.
  * Expected improvement trades off the predicted mean against posterior uncertainty.
    Unexplored regions, including columns or one-hot categories never seen in the observed
    set, get high variance and so get visited.
  * If all observed scores are equal, there is no ordering information. The policy then picks
    the pending configuration farthest from everything tried (space filling).
  * Every numerical path is guarded. On any exception it falls back to 1-NN greedy, then to
    a seeded random index, so the episode never ends on an error.
Cost is O(m*k*d + m*k^2) per decision, computed in chunks. k <= 30, so it stays linear in m.
"""
import numpy as np
from scipy.linalg import cholesky, solve_triangular
from scipy.special import ndtr, ndtri

# Fixed, generic constants (chosen a priori, not tuned to any task):
LS_GRID_REL = np.exp(np.linspace(np.log(0.03), np.log(2.0), 14))  # x sqrt(d_eff)
NOISE_GRID = (1e-4, 1e-2, 1e-1)   # noise variance relative to unit signal variance
LS_PRIOR_CENTER = 0.3             # prior median lengthscale, units of sqrt(d_eff)
LS_PRIOR_SD = 1.5                 # prior sd of log lengthscale (weak)
JITTER = 1e-8
CHUNK = 4096
_INV_SQRT_2PI = 1.0 / np.sqrt(2.0 * np.pi)


def _sqdist(A, B):
    d2 = (A * A).sum(1)[:, None] + (B * B).sum(1)[None, :] - 2.0 * (A @ B.T)
    return np.maximum(d2, 0.0)


def _matern52(d2, ls):
    r = np.sqrt(d2) / ls
    s5r = np.sqrt(5.0) * r
    return (1.0 + s5r + (5.0 / 3.0) * r * r) * np.exp(-s5r)


def _avg_rank(y):
    n = len(y)
    order = np.argsort(y, kind="mergesort")
    ys = y[order]
    ranks = np.empty(n, dtype=float)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and ys[j + 1] == ys[i]:
            j += 1
        ranks[order[i:j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    return ranks


def _copula(y):
    n = len(y)
    u = (_avg_rank(y) - 0.5) / n
    z = ndtri(u)
    sd = z.std()
    if not np.isfinite(sd) or sd <= 1e-12:
        return None
    return (z - z.mean()) / sd


def _fit(Xo, z, d_eff):
    k = Xo.shape[0]
    D2 = _sqdist(Xo, Xo)
    scale = np.sqrt(float(max(d_eff, 1)))
    eye = np.eye(k)
    best = None
    for rel in LS_GRID_REL:
        ls = rel * scale
        K0 = _matern52(D2, ls)
        prior = -0.5 * (np.log(rel / LS_PRIOR_CENTER) / LS_PRIOR_SD) ** 2
        for nz in NOISE_GRID:
            K = K0 + (nz + JITTER) * eye
            try:
                L = cholesky(K, lower=True)
            except Exception:
                continue
            a = solve_triangular(L, z, lower=True)
            ll = -0.5 * float(a @ a) - float(np.log(np.diag(L)).sum()) + prior
            if not np.isfinite(ll):
                continue
            if best is None or ll > best[0]:
                best = (ll, ls, nz, L)
    return best


def _min_sqdist(Xp, Xo):
    m = Xp.shape[0]
    out = np.empty(m)
    for s in range(0, m, CHUNK):
        out[s:s + CHUNK] = _sqdist(Xp[s:s + CHUNK], Xo).min(1)
    return out


def _gp_ei(Xo, y, Xp, rng):
    m = Xp.shape[0]
    tie = 1e-12 * rng.random(m)
    z = _copula(y) if np.ptp(y) > 0 else None
    if z is None:
        # No ordering information yet: go where nothing has been tried.
        return int(np.argmax(_min_sqdist(Xp, Xo) + tie))
    rng_cols = np.maximum(Xp.max(0), Xo.max(0)) - np.minimum(Xp.min(0), Xo.min(0))
    d_eff = int((rng_cols > 1e-12).sum())
    fit = _fit(Xo, z, d_eff)
    if fit is None:
        raise RuntimeError("GP fit failed")
    _, ls, _, L = fit
    alpha = solve_triangular(L.T, solve_triangular(L, z, lower=True), lower=False)
    fbest = float(z.max())
    ei = np.empty(m)
    ucb = np.empty(m)
    for s in range(0, m, CHUNK):
        Ks = _matern52(_sqdist(Xp[s:s + CHUNK], Xo), ls)
        mu = Ks @ alpha
        v = solve_triangular(L, Ks.T, lower=True)
        var = np.maximum(1.0 - (v * v).sum(0), 1e-12)
        sd = np.sqrt(var)
        imp = mu - fbest
        zz = imp / sd
        ei[s:s + CHUNK] = imp * ndtr(zz) + sd * _INV_SQRT_2PI * np.exp(-0.5 * zz * zz)
        ucb[s:s + CHUNK] = mu + 2.0 * sd
    if np.all(np.isfinite(ei)) and ei.max() > 0.0:
        return int(np.argmax(ei + tie * max(float(ei.max()), 1e-300)))
    ucb = np.where(np.isfinite(ucb), ucb, -np.inf)
    return int(np.argmax(ucb + tie))


def _nn(Xo, y, Xp, rng):
    m = Xp.shape[0]
    best = np.empty(m)
    for s in range(0, m, CHUNK):
        best[s:s + CHUNK] = y[np.argmin(_sqdist(Xp[s:s + CHUNK], Xo), axis=1)]
    return int(np.argmax(best + 1e-12 * rng.random(m)))


def _valid(i, m):
    return isinstance(i, int) and 0 <= i < m


def suggest(X_observed, y_observed, X_pending, seed):
    Xp = np.asarray(X_pending, dtype=float)
    m = int(Xp.shape[0])
    if m <= 1:
        return 0
    rng = np.random.default_rng(seed)
    try:
        Xp = Xp.reshape(m, -1)
        Xp = np.nan_to_num(Xp, nan=0.5, posinf=1.0, neginf=0.0)
        y = np.asarray(y_observed, dtype=float).ravel()
        Xo = np.asarray(X_observed, dtype=float).reshape(len(y), -1)
        Xo = np.nan_to_num(Xo, nan=0.5, posinf=1.0, neginf=0.0)
        fin = np.isfinite(y)
        if not fin.all():
            y = np.where(fin, y, y[fin].min() if fin.any() else 0.0)
    except Exception:
        return int(np.random.default_rng(seed).integers(m))
    try:
        i = _gp_ei(Xo, y, Xp, np.random.default_rng(seed))
        if _valid(i, m):
            return i
    except Exception:
        pass
    try:
        i = _nn(Xo, y, Xp, np.random.default_rng(seed))
        if _valid(i, m):
            return i
    except Exception:
        pass
    return int(rng.integers(m))
