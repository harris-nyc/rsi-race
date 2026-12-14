"""Regularized Gaussian-process search with marginal input warping."""

import numpy as np
from scipy.linalg.lapack import dpotri
from scipy.optimize import minimize
from scipy.special import ndtr


PRIOR_MASS = 2.0
LENGTH = 1.0 / 3.0
NUGGET = 0.02
QUANTILE_WEIGHT = 0.75

# Bounds on fitting and candidate scoring work.
MAX_FEATURES = 256
MAX_CANDIDATES = 24576
MAX_PAIR_FEATURES = 8000000
BLOCK_PAIR_FEATURES = 400000


def _warp_inputs(x, a):
    """Blend raw coordinates with endpoint-normalized empirical midranks.

    Use the combined design so moving a row from pending to observed
    leaves the transformation unchanged when the entire pool is scored.
    Process one column at a time to bound temporary storage.
    """
    n = len(x)
    for j in range(x.shape[1]):
        values = np.concatenate((x[:, j], a[:, j]))
        levels, inverse, counts = np.unique(
            values, return_inverse=True, return_counts=True
        )
        if len(levels) <= 2:
            continue

        mid = np.cumsum(counts, dtype=float) - 0.5 * counts
        mid -= mid[0]
        mid /= mid[-1]

        # Keep the original endpoints and some of the original spacing.
        quantile = levels[0] + (levels[-1] - levels[0]) * mid
        warped = levels + QUANTILE_WEIGHT * (quantile - levels)
        mapped = warped[inverse.reshape(-1)]
        x[:, j] = mapped[:n]
        a[:, j] = mapped[n:]


def _targets(y):
    """Blend relative score differences with tie-preserving ranks."""
    if np.max(y) == np.min(y):
        return np.zeros(len(y), dtype=float)
    scaled = y / np.max(np.abs(y))
    span = np.ptp(scaled)
    raw = (scaled - np.min(scaled)) / span
    less = (y[:, None] > y[None, :]).sum(axis=1)
    equal = (y[:, None] == y[None, :]).sum(axis=1)
    rank = (less + 0.5 * (equal - 1)) / (len(y) - 1)
    return 0.5 * (raw + rank)


def _distances(a, b):
    """Per-coordinate dissimilarities from a Matern 3/2 covariance."""
    t = np.abs(a[:, None, :] - b[None, :, :])
    t *= np.sqrt(3.0) / LENGTH
    return np.maximum(0.0, 1.0 - (1.0 + t) * np.exp(-t))


def _kernel(distances, weights):
    return np.exp(-np.einsum("ijk,k->ij", distances, weights))


def _state(distances, weights):
    """Precision projected off an unknown constant mean."""
    K = _kernel(distances, weights)
    K.flat[::len(K) + 1] += NUGGET
    L = np.linalg.cholesky(K)
    logdet = 2.0 * np.log(np.diag(L)).sum()
    inv, info = dpotri(L, lower=1)
    if info != 0:
        raise np.linalg.LinAlgError("Covariance inversion failed")
    inv = np.tril(inv) + np.tril(inv, -1).T
    v = inv.sum(axis=1)
    s = v.sum()
    h = v / s
    P = inv - np.outer(v, h)
    return K, logdet, P, h, s


def _fit(x, y):
    """Shrink log feature weights toward an exchangeable prior."""
    n, d = x.shape
    distances = _distances(x, x)
    prior = PRIOR_MASS / d
    flat = np.ptp(y) == 0.0
    theta = np.zeros(d)

    if not flat:
        def objective(t):
            weights = prior * np.exp(t)
            K, logdet, P, h, s = _state(distances, weights)
            b = np.einsum("ij,j->i", P, y)
            scale = max(float(np.dot(y, b)) / (n - 1), 1e-14)
            loss = 0.5 * (
                logdet + np.log(s) + (n - 1) * np.log(scale)
                + np.dot(t, t)
            )
            sensitivity = P - np.outer(b, b) / scale
            grad = t - 0.5 * weights * np.einsum(
                "ij,ijk->k", sensitivity * K, distances
            )
            return float(loss), grad

        result = minimize(
            objective, theta, jac=True, method="L-BFGS-B",
            bounds=[(-3.0, 3.0)] * d,
            options={"maxiter": 12, "maxfun": 24, "maxls": 8,
                     "ftol": 1e-6, "gtol": 1e-4}
        )
        if np.all(np.isfinite(result.x)) and np.isfinite(result.fun):
            theta = result.x

    weights = prior * np.exp(theta)
    _, _, P, h, s = _state(distances, weights)
    b = np.einsum("ij,j->i", P, y)
    mean = float(np.dot(h, y))
    scale = max(float(np.dot(y, b)) / (n - 1), 1e-14)
    return weights, P, h, s, b, mean, scale, flat


def _acquisition(a, x, best, fit):
    weights, P, h, s, b, mean, scale, flat = fit
    cross = _kernel(_distances(a, x), weights)

    projected = np.einsum("ij,jk->ik", cross, P)
    var = (1.0 + 1.0 / s
           - 2.0 * np.einsum("ij,j->i", cross, h)
           - np.einsum("ij,ij->i", projected, cross))
    var = np.maximum(var, 1e-14)

    if flat:
        value = var
    else:
        improvement = mean + np.einsum("ij,j->i", cross, b) - best
        sd = np.sqrt(scale * var)
        z = improvement / sd
        value = (improvement * ndtr(z)
                 + sd * np.exp(-0.5 * z * z) / np.sqrt(2.0 * np.pi))
        value = np.maximum(value, 0.0)

    value[np.max(cross, axis=1) >= 1.0 - 1e-14] = -np.inf
    return value


def suggest(X_observed, y_observed, X_pending, seed) -> int:
    rng = np.random.default_rng(int(seed) % (1 << 64))
    observed = np.asarray(X_observed)
    pending = np.asarray(X_pending)
    m, d = pending.shape
    n = len(observed)
    if m == 1:
        return 0
    if d == 0:
        return int(rng.integers(m))

    if d > MAX_FEATURES:
        cols = np.sort(rng.choice(d, MAX_FEATURES, replace=False))
    else:
        cols = np.arange(d)

    limit = min(MAX_CANDIDATES,
                max(1, MAX_PAIR_FEATURES // (n * len(cols))))
    if m > limit:
        rows = rng.choice(m, limit, replace=False)
    else:
        rows = np.arange(m)

    x = np.asarray(observed[:, cols], dtype=float)
    a = np.asarray(pending[np.ix_(rows, cols)], dtype=float)
    active = (np.maximum(x.max(axis=0), a.max(axis=0))
              > np.minimum(x.min(axis=0), a.min(axis=0)))
    if not np.any(active):
        return int(rows[rng.integers(len(rows))])

    # Own the arrays before applying the coordinate transformation.
    x = np.array(x[:, active], dtype=float, order="C", copy=True)
    a = np.array(a[:, active], dtype=float, order="C", copy=True)
    _warp_inputs(x, a)

    y = _targets(np.asarray(y_observed, dtype=float).reshape(-1))
    best = float(np.max(y))

    try:
        fit = _fit(x, y)
        block = max(1, min(2048, BLOCK_PAIR_FEATURES // (n * x.shape[1])))
        values = np.empty(len(rows))
        for start in range(0, len(rows), block):
            end = min(start + block, len(rows))
            values[start:end] = _acquisition(a[start:end], x, best, fit)
    except np.linalg.LinAlgError:
        values = np.empty(len(rows))
        block = max(1, BLOCK_PAIR_FEATURES // (n * x.shape[1]))
        for start in range(0, len(rows), block):
            dist = _distances(a[start:start + block], x).sum(axis=2)
            values[start:start + block] = dist.min(axis=1)

    values[~np.isfinite(values)] = -np.inf
    winners = np.flatnonzero(values == np.max(values))
    return int(rows[winners[rng.integers(len(winners))]])
