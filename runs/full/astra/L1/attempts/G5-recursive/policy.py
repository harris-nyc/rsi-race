"""Bayesian optimization with adaptive spacing of compressed feature levels."""

import math

import numpy as np
from scipy.special import ndtri, stdtr


_MAX_WORK = 6400000
_BLOCK_WORK = 1000000
_MAX_ROWS = 32768
_MAX_FEATURES = 64

_NUGGET = 0.03
_EXTRA_VARIANCE = 0.5
_EXTRA_PRIOR = 0.25

# A quarter of the distinct levels should span at least one short
# length scale. Preserve at least one third of the original spacing.
_MIN_SPAN_RATIO = 2.0 / 3.0


def _spread_compressed_axes(xo, xp):
    """Regularize severely compressed intervals using distinct-level ranks.

    Infer the coordinate map from the available configurations without
    consulting responses. Repeated levels retain exactly equal coordinates.
    """
    n = len(xo)
    x = np.concatenate((xo, xp), axis=0)

    for j in range(x.shape[1]):
        levels, inverse = np.unique(x[:, j], return_inverse=True)
        intervals = len(levels) - 1
        if intervals < 2:
            continue

        span = levels[-1] - levels[0]
        if span <= 0.0:
            continue

        # Find the narrowest window covering at least a quarter of
        # the distinct-level intervals. Compare with uniform spacing.
        step = (intervals + 3) // 4
        nominal = span * (step / intervals)
        narrow = float(np.min(levels[step:] - levels[:-step]))
        target = _MIN_SPAN_RATIO * nominal
        if narrow >= target:
            continue

        # The uniform map gives every such window width nominal.
        # Choose the smallest blend satisfying the target for all of
        # them. The blend is at most _MIN_SPAN_RATIO.
        blend = (target - narrow) / (nominal - narrow)
        uniform = np.linspace(levels[0], levels[-1], len(levels))
        mapped = levels + blend * (uniform - levels)
        x[:, j] = mapped[inverse.reshape(-1)]

    return x[:n], x[n:]


def _matern(r, length):
    t = (math.sqrt(5.0) / length) * r
    return (1.0 + t * (1.0 + t / 3.0)) * np.exp(-t)


def _kernels(a, b):
    """Return the shared spatial kernels and an observed-location mask."""
    d = a.shape[1]
    out = np.empty((d + 3, len(a), len(b)), dtype=float)
    squared = np.zeros((len(a), len(b)), dtype=float)

    for j in range(d):
        diff = a[:, j, None] - b[None, :, j]
        squared += diff * diff
        out[j + 3] = _matern(np.abs(diff), 1.0 / 3.0)

    duplicate = np.any(squared == 0.0, axis=1)
    rms = np.sqrt(squared / d)

    out[0] = _matern(rms, 1.0 / 6.0)
    out[1] = _matern(rms, 1.0 / 2.0)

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
    """Integrate mean and scale, averaging spatial and residual hypotheses."""
    n, d = x.shape
    cov, _ = _kernels(x, x)
    h = d + 3

    prior = np.empty(h, dtype=float)
    prior[:2] = 1.0 / 6.0
    prior[2] = 1.0 / 3.0
    prior[3:] = 1.0 / (3.0 * d)

    if flat:
        extra = np.zeros(h, dtype=float)
    else:
        cov = np.concatenate((cov, cov), axis=0)
        extra = np.zeros(2 * h, dtype=float)
        extra[h:] = _EXTRA_VARIANCE
        prior = np.concatenate((
            (1.0 - _EXTRA_PRIOR) * prior,
            _EXTRA_PRIOR * prior,
        ))

    diag = np.arange(n)
    cov[:, diag, diag] += (_NUGGET + extra)[:, None]
    inv, logdet_half = _inverse_cholesky(cov)

    ones = inv.sum(axis=2)
    target = np.einsum("bij,j->bi", inv, y)
    precision = np.einsum("bi,bi->b", ones, ones)
    mean = np.einsum("bi,bi->b", ones, target) / precision
    residual = target - mean[:, None] * ones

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

    return inv, ones, precision, mean, residual, scale2, weights, extra


def _acquisition(cross, fit, best, df, density_constant, flat):
    """Posterior average of expected improvement in a recorded response."""
    inv, ones, precision, mean, residual, scale2, weights, extra = fit
    value = np.zeros(cross.shape[1], dtype=float)
    h = len(cross)

    for j, weight in enumerate(weights):
        if weight < 1e-9:
            continue

        a = np.einsum("ij,kj->ik", cross[j % h], inv[j])
        offset = 1.0 - np.einsum("ij,j->i", a, ones[j])

        var = (
            1.0
            + extra[j]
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

    y, flat = _responses(y_observed)
    regimes = 1 if flat else 2

    columns = None
    if d > _MAX_FEATURES:
        columns = np.sort(
            rng.choice(d, size=_MAX_FEATURES, replace=False)
        )
        d = _MAX_FEATURES

    work_per_row = n * (d + 3) * regimes
    cap = max(1, min(_MAX_ROWS, _MAX_WORK // work_per_row))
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

    active = np.any(xo != xo[0], axis=0) | np.any(xp != xo[0], axis=0)
    if not np.any(active):
        return int(rng.integers(m))
    if not np.all(active):
        xo = xo[:, active]
        xp = xp[:, active]

    xo, xp = _spread_compressed_axes(xo, xp)

    fit = _fit(xo, y, flat)
    best = float(np.max(y))
    df = n - 1
    density_constant = math.exp(
        math.lgamma(0.5 * (df + 1))
        - math.lgamma(0.5 * df)
        - 0.5 * math.log(df * math.pi)
    )

    work_per_row = n * (xo.shape[1] + 3) * regimes
    block = max(1, _BLOCK_WORK // work_per_row)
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
