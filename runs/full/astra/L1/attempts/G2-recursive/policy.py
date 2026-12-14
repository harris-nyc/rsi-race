"""Bayesian optimization with adaptive marginal spacing and mixed kernels."""

import math

import numpy as np
from scipy.special import ndtri, stdtr


# Bounds on the number of cross-covariance entries evaluated and stored.
_MAX_WORK = 6400000
_BLOCK_WORK = 1000000
_MAX_ROWS = 32768
_MAX_FEATURES = 64

# A small independent residual allows nearby configurations to disagree.
_NUGGET = 0.03


def _warp_coordinates(xo, xp):
    """Expand compressed regions of the configuration space.

    Estimate spacing from distinct coordinate levels in the whole working
    pool. Repeated levels, including inactive values, do not receive extra
    mass. Shrink towards the original spacing when deviations from uniform
    spacing are comparable to ordinary sampling fluctuations.
    """
    n = len(xo)
    pooled = np.vstack((xo, xp))

    for j in range(pooled.shape[1]):
        levels, inverse = np.unique(pooled[:, j], return_inverse=True)
        u = len(levels)
        if u <= 2:
            continue

        span = levels[-1] - levels[0]
        uniform = np.linspace(levels[0], levels[-1], u)
        shift = uniform - levels
        energy = np.sum(shift * shift)

        # For u uniform draws conditional on their endpoints, the interior
        # order statistics have means at the equally spaced levels.
        # Their variances sum to span**2 * (u-2) / (6*(u-1)).
        noise = span * span * (u - 2) / (6.0 * (u - 1))
        if energy > noise:
            fraction = 1.0 - noise / energy
            warped = levels + fraction * shift
            pooled[:, j] = warped[inverse.reshape(-1)]

    return pooled[:n], pooled[n:]


def _matern(r, length):
    t = (math.sqrt(5.0) / length) * r
    return (1.0 + t * (1.0 + t / 3.0)) * np.exp(-t)


def _kernels(a, b):
    """Return all covariance hypotheses and a mask for observed locations."""
    d = a.shape[1]
    out = np.empty((d + 3, len(a), len(b)), dtype=float)
    squared = np.zeros((len(a), len(b)), dtype=float)

    for j in range(d):
        diff = a[:, j, None] - b[None, :, j]
        squared += diff * diff
        out[j + 3] = _matern(np.abs(diff), 1.0 / 3.0)

    duplicate = np.any(squared == 0.0, axis=1)
    rms = np.sqrt(squared / d)

    # Joint hypotheses cover relatively local and broad variation.
    out[0] = _matern(rms, 1.0 / 6.0)
    out[1] = _matern(rms, 1.0 / 2.0)

    # Retain joint variation even under a strong main effect.
    out[2] = np.mean(out[3:], axis=0)
    out[2:] *= 0.75
    out[2:] += 0.125 * (out[0] + out[1])
    return out, duplicate


def _responses(y):
    """Normal scores with exact ties assigned their common midrank."""
    y = np.asarray(y, dtype=float).reshape(-1)
    y = np.where(np.isnan(y), -np.inf, y)
    _, inverse, counts = np.unique(
        y, return_inverse=True, return_counts=True
    )
    p = (np.cumsum(counts) - 0.5 * counts) / len(y)
    return ndtri(p[inverse.reshape(-1)]), len(counts) == 1


def _inverse_cholesky(cov):
    """Batched triangular inversion for the small observed matrices."""
    lower = np.linalg.cholesky(cov)
    inv = np.zeros_like(lower)
    for i in range(lower.shape[1]):
        inv[:, i, i] = 1.0
        if i:
            inv[:, i, :i] = -np.einsum(
                "bi,bij->bj", lower[:, i, :i], inv[:, :i, :i]
            )
        inv[:, i, :i + 1] /= lower[:, i, i, None]
    logdet_half = np.log(
        np.diagonal(lower, axis1=1, axis2=2)
    ).sum(axis=1)
    return inv, logdet_half


def _fit(x, y, flat):
    """Integrate a constant mean and a common unknown response scale."""
    n, d = x.shape
    cov, _ = _kernels(x, x)
    diag = np.arange(n)
    cov[:, diag, diag] += _NUGGET
    inv, logdet_half = _inverse_cholesky(cov)

    ones = inv.sum(axis=2)
    target = np.einsum("bij,j->bi", inv, y)
    precision = np.einsum("bi,bi->b", ones, ones)
    mean = np.einsum("bi,bi->b", ones, target) / precision
    residual = target - mean[:, None] * ones

    # Equal prior mass for joint, additive and single-coordinate families.
    prior = np.empty(d + 3, dtype=float)
    prior[:2] = 1.0 / 6.0
    prior[2] = 1.0 / 3.0
    prior[3:] = 1.0 / (3.0 * d)

    if flat:
        scale2 = np.ones_like(prior)
        weights = prior
    else:
        df = n - 1
        scale2 = np.einsum("bi,bi->b", residual, residual) / df
        scale2 = np.maximum(scale2, 1e-15)
        log_weight = (
            np.log(prior)
            - logdet_half
            - 0.5 * np.log(precision)
            - 0.5 * df * np.log(scale2)
        )
        weights = np.exp(log_weight - np.max(log_weight))
        weights /= weights.sum()

    return inv, ones, precision, mean, residual, scale2, weights


def _acquisition(cross, fit, best, df, density_constant, flat):
    """Posterior average of Student-t expected improvement."""
    inv, ones, precision, mean, residual, scale2, weights = fit
    value = np.zeros(cross.shape[1], dtype=float)

    for j, weight in enumerate(weights):
        if weight < 1e-9:
            continue

        # Whiten cross-covariances without a large threaded matrix solve.
        a = np.einsum("ij,kj->ik", cross[j], inv[j])
        offset = 1.0 - np.einsum("ij,j->i", a, ones[j])
        var = (
            1.0
            - np.einsum("ij,ij->i", a, a)
            + offset * offset / precision[j]
        )
        sigma = np.sqrt(scale2[j] * np.maximum(var, 1e-14))

        if flat:
            value += weight * sigma
            continue

        delta = (
            mean[j] + np.einsum("ij,j->i", a, residual[j]) - best
        )
        z = delta / sigma
        z2 = z * z
        density = density_constant * np.power(
            1.0 + z2 / df, -0.5 * (df + 1)
        )
        improvement = (
            delta * stdtr(df, z)
            + sigma * (df + z2) * density / (df - 1)
        )
        value += weight * np.maximum(improvement, 0.0)

    return value


def suggest(X_observed, y_observed, X_pending, seed) -> int:
    m = len(X_pending)
    if m <= 1:
        return 0

    rng = np.random.default_rng(int(seed) % (1 << 64))
    xo = np.asarray(X_observed)
    xp = np.asarray(X_pending)
    n, d = xo.shape
    if d == 0:
        return int(rng.integers(m))

    # Bound feature and candidate work before estimating marginal spacing.
    columns = None
    if d > _MAX_FEATURES:
        columns = np.sort(
            rng.choice(d, size=_MAX_FEATURES, replace=False)
        )
        d = _MAX_FEATURES

    cap = max(1, min(_MAX_ROWS, _MAX_WORK // (n * (d + 3))))
    rows = None
    if m > cap:
        rows = rng.choice(m, size=cap, replace=False)

    if columns is not None:
        xo = xo[:, columns]
        if rows is None:
            xp = xp[:, columns]
        else:
            xp = xp[np.ix_(rows, columns)]
    elif rows is not None:
        xp = xp[rows]

    xo = np.asarray(xo, dtype=float)
    xp = np.asarray(xp, dtype=float)

    # Preserve dimensions that vary only among unobserved configurations.
    active = np.any(xo != xo[0], axis=0) | np.any(xp != xo[0], axis=0)
    if not np.any(active):
        return int(rng.integers(m))
    if not np.all(active):
        xo = xo[:, active]
        xp = xp[:, active]

    # Use the same monotone coordinate map for fitting and prediction.
    xo, xp = _warp_coordinates(xo, xp)

    y, flat = _responses(y_observed)
    fit = _fit(xo, y, flat)
    best = float(np.max(y))
    df = n - 1
    density_constant = math.exp(
        math.lgamma(0.5 * (df + 1))
        - math.lgamma(0.5 * df)
        - 0.5 * math.log(df * math.pi)
    )

    block = max(1, _BLOCK_WORK // (n * (xo.shape[1] + 3)))
    values = np.empty(len(xp), dtype=float)
    duplicate = np.empty(len(xp), dtype=bool)
    for start in range(0, len(xp), block):
        stop = min(start + block, len(xp))
        cross, seen = _kernels(xp[start:stop], xo)
        duplicate[start:stop] = seen
        values[start:stop] = _acquisition(
            cross, fit, best, df, density_constant, flat
        )
        del cross

    if not np.all(duplicate):
        values[duplicate] = -np.inf

    maximum = np.max(values)
    ties = np.flatnonzero(values == maximum)
    choice = int(ties[int(rng.integers(len(ties)))])
    return choice if rows is None else int(rows[choice])
