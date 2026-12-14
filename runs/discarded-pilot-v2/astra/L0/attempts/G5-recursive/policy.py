"""Expected improvement with uncertainty about spacing and sparse main effects."""

import numpy as np
from scipy.special import ndtr, ndtri


AXIS_SHARE = 0.75
NOISE = 0.04
MAX_AXES = 32
MAX_COLUMNS = 512
WORK_LIMIT = 3000000
PREDICTION_LIMIT = 4500000
MIN_WARP = 1.0 / 12.0


def _targets(y):
    """Normal scores with identical midranks for tied observations."""
    lower = (y[:, None] > y[None, :]).sum(axis=1)
    equal = (y[:, None] == y[None, :]).sum(axis=1)
    q = (lower + 0.5 * equal) / len(y)
    return ndtri(q)


def _geometries(pool, active):
    """Offer equal spacing of distinct levels when spacing is irregular."""
    warped = None
    for j in active:
        levels, inverse = np.unique(pool[:, j], return_inverse=True)
        if len(levels) <= 2:
            continue
        grid = np.linspace(levels[0], levels[-1], len(levels))
        if np.max(np.abs(grid - levels)) < MIN_WARP:
            continue
        if warped is None:
            warped = pool.copy()
        warped[:, j] = grid[inverse.reshape(-1)]
    if warped is None:
        return (pool,)
    return (pool, warped)


def _effective_dim(pool):
    variance = np.var(pool, axis=0)
    return max(1.0, float(np.minimum(12.0 * variance, 1.0).sum()))


def _kernels(a, b, axes, effective_dim, pairs):
    """Joint, single-axis and additive two-axis covariance hypotheses."""
    aa = np.einsum("ij,ij->i", a, a)
    bb = np.einsum("ij,ij->i", b, b)
    dist2 = aa[:, None] + bb[None, :]
    dist2 -= 2.0 * np.einsum("ij,kj->ik", a, b)
    np.maximum(dist2, 0.0, out=dist2)

    base = len(axes) + 1
    r = np.empty((base, len(a), len(b)), dtype=float)
    r[0] = np.sqrt((45.0 / effective_dim) * dist2)
    if len(axes):
        r[1:] = a[:, axes].T[:, :, None] - b[:, axes].T[:, None, :]
        np.abs(r[1:], out=r[1:])
        r[1:] *= np.sqrt(45.0)

    cov = (1.0 + r + r * r / 3.0) * np.exp(-r)
    cov[1:] *= AXIS_SHARE
    cov[1:] += (1.0 - AXIS_SHARE) * cov[0]

    if pairs.shape[1]:
        # Average covariances before conditioning. Both main effects
        # are inferred together, with the same joint residual as before.
        combined = np.empty(
            (base + pairs.shape[1], len(a), len(b)), dtype=float
        )
        combined[:base] = cov
        combined[base:] = cov[pairs[0]]
        combined[base:] += cov[pairs[1]]
        combined[base:] *= 0.5
        cov = combined
    return cov, dist2


def _inverse_cholesky(chol):
    """Batched forward substitution for small triangular factors."""
    n = chol.shape[1]
    inv = np.broadcast_to(np.eye(n), chol.shape).copy()
    for i in range(n):
        if i:
            inv[:, i, :] -= np.einsum(
                "bi,bij->bj", chol[:, i, :i], inv[:, :i, :]
            )
        inv[:, i, :] /= chol[:, i, i, None]
    return inv


def _fit(x, z, axes, effective_dim, pairs):
    cov, _ = _kernels(x, x, axes, effective_dim, pairs)
    diag = np.arange(len(x))
    cov[:, diag, diag] = 1.0 + NOISE
    chol = np.linalg.cholesky(cov)
    white = _inverse_cholesky(chol)
    target = np.einsum("bij,j->bi", white, z)

    # Give each available family equal total prior mass, independent
    # of how many coordinates or unordered pairs it contains.
    base = len(axes) + 1
    logw = np.zeros(len(cov))
    if len(axes):
        logw[1:base] = -np.log(float(len(axes)))
    if pairs.shape[1]:
        logw[base:] = -np.log(float(pairs.shape[1]))
    if np.ptp(z) > 0.0:
        logw -= 0.5 * np.einsum("bi,bi->b", target, target)
        logw -= np.log(np.diagonal(chol, axis1=1, axis2=2)).sum(axis=1)
    return white, target, logw


def _prediction_subset(white, target, weight, pairs, base, capacity, rng):
    """Bound prediction work while retaining the fitted family masses."""
    if pairs.shape[1] <= capacity:
        return white, target, weight, pairs

    # Systematic sampling of the conditional posterior over pairs.
    # All joint and single-axis hypotheses remain exact. Repeated
    # selections of a high-evidence pair require only one prediction.
    cumulative = np.cumsum(weight[base:])
    mass = cumulative[-1]
    if mass <= 0.0:
        return white[:base], target[:base], weight[:base], pairs[:, :0]

    cumulative /= mass
    positions = (np.arange(capacity) + rng.random()) / capacity
    draws = np.searchsorted(cumulative, positions, side="right")
    draws = np.minimum(draws, pairs.shape[1] - 1)
    selected, counts = np.unique(draws, return_counts=True)
    keep = np.concatenate((np.arange(base), base + selected))
    new_weight = np.concatenate((weight[:base], counts * (mass / capacity)))
    return white[keep], target[keep], new_weight, pairs[:, selected]


def _acquisition(a, x, axes, effective_dim, pairs, white, target, weight, best):
    cross, dist2 = _kernels(a, x, axes, effective_dim, pairs)
    projected = np.einsum("bnk,bjk->bnj", cross, white)
    mean = np.einsum("bnj,bj->bn", projected, target)
    var = 1.0 - np.einsum("bnj,bnj->bn", projected, projected)
    sd = np.sqrt(np.maximum(var, 1e-14))
    delta = mean - best
    t = delta / sd
    ei = delta * ndtr(t) + sd * np.exp(-0.5 * t * t) / np.sqrt(2.0 * np.pi)
    np.maximum(ei, 0.0, out=ei)
    utility = np.einsum("b,bn->n", weight, ei)
    repeated = dist2.min(axis=1) <= 1e-13
    return utility, repeated


def suggest(X_observed, y_observed, X_pending, seed) -> int:
    m = len(X_pending)
    if m == 1:
        return 0

    rng = np.random.default_rng(int(seed) % (1 << 64))
    k, original_d = X_observed.shape
    y = np.asarray(y_observed, dtype=float).reshape(-1)

    columns = None
    d = min(original_d, MAX_COLUMNS)
    if original_d > d:
        columns = np.sort(rng.choice(original_d, size=d, replace=False))

    # Preserve the original candidate pool budget. Extra hypotheses
    # are compressed at prediction time on large pools.
    limit = max(1, min(50000, WORK_LIMIT // (k * (d + 1))))
    indices = None
    if m > limit:
        indices = rng.choice(m, size=limit, replace=False)

    if columns is None:
        x = np.asarray(X_observed, dtype=float)
        if indices is None:
            pending = np.asarray(X_pending, dtype=float)
        else:
            pending = np.asarray(X_pending[indices], dtype=float)
    else:
        x = np.asarray(X_observed[:, columns], dtype=float)
        if indices is None:
            pending = np.asarray(X_pending[:, columns], dtype=float)
        else:
            pending = np.asarray(X_pending[np.ix_(indices, columns)], dtype=float)

    pool = np.concatenate((x, pending), axis=0)
    active = np.flatnonzero(np.ptp(pool, axis=0) > 0.0)
    if not len(active):
        return int(rng.integers(m))

    if len(active) > MAX_AXES:
        axes = np.sort(rng.choice(active, size=MAX_AXES, replace=False))
    elif len(active) == 1:
        axes = np.empty(0, dtype=int)
    else:
        axes = active

    geometries = _geometries(pool, active)
    z = _targets(y)
    best = float(z.max())

    # Introduce intermediate sparsity only when at least one active
    # coordinate can be excluded from the two main effects.
    if len(axes) >= 3 and np.ptp(z) > 0.0:
        pairs = np.stack(np.triu_indices(len(axes), k=1)) + 1
    else:
        pairs = np.empty((2, 0), dtype=np.intp)

    fits = []
    log_weights = []
    for geometry in geometries:
        effective_dim = _effective_dim(geometry)
        white, target, logw = _fit(geometry[:k], z, axes, effective_dim, pairs)
        fits.append((effective_dim, white, target))
        log_weights.append(logw)

    log_weights = np.stack(log_weights)
    weights = np.exp(log_weights - log_weights.max())
    weights /= weights.sum()

    n = len(pending)
    base = len(axes) + 1
    capacity = max(1, PREDICTION_LIMIT // (n * k) - base)
    utility = np.zeros(n)
    repeated = np.ones(n, dtype=bool)

    for g, geometry in enumerate(geometries):
        effective_dim, white, target = fits[g]
        white, target, weight, selected_pairs = _prediction_subset(
            white, target, weights[g], pairs, base, capacity, rng
        )
        batch = max(1, 262144 // (len(weight) * k))
        for start in range(0, n, batch):
            stop = min(start + batch, n)
            value, duplicate = _acquisition(
                geometry[k + start:k + stop], geometry[:k],
                axes, effective_dim, selected_pairs, white, target, weight, best
            )
            utility[start:stop] += value
            repeated[start:stop] &= duplicate

    if not repeated.all():
        utility[repeated] = -np.inf

    ties = np.flatnonzero(utility == utility.max())
    chosen = int(ties[int(rng.integers(len(ties)))])
    return chosen if indices is None else int(indices[chosen])
