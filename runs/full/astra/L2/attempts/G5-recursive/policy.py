"""Bayesian optimization with uncertainty about response geometry."""

import math

import numpy as np
from scipy.special import ndtri, stdtr


_NOISE = 0.04
_PRIOR_DF = 4.0

_MAX_COLUMNS = 128
_MAX_ROWS = 50000
_MAX_PREDICTIONS = 600000
_MAX_CROSS_ENTRIES = 6400000
_BLOCK_ENTRIES = 1000000


def _restore_spacing(x, p):
    """Undo strong, approximately exponential spacing of design levels.

    Estimate spacing from configurations alone. Work on distinct levels so
    repetitions of a setting do not count as evidence for a transformation.
    Both input arrays are private working copies.
    """
    for j in range(x.shape[1]):
        levels = np.unique(np.concatenate((x[:, j], p[:, j])))
        count = len(levels)
        if count < 5:
            continue

        lo = float(levels[0])
        hi = float(levels[-1])
        span = hi - lo
        if not (span > 0.0 and math.isfinite(span)):
            continue

        # For x(q) = expm1(s*q)/expm1(s), the ratio of the upper
        # and lower intervals of equal probability q is exp(s*(1-q)).
        # Use central order statistics to estimate s without relying
        # on individual adjacent gaps.
        i = (count - 1) // 2
        low_width = float(levels[i] - lo)
        high_width = float(hi - levels[-1 - i])
        if not (low_width > 0.0 and high_width > 0.0):
            continue

        q = i / (count - 1)
        s = abs(math.log(high_width) - math.log(low_width)) / (1.0 - q)

        # Require at least a fourfold change in the fitted spacing.
        if s < math.log(4.0):
            continue
        s = min(s, 32.0)
        amplitude = math.expm1(s)
        reverse = low_width > high_width

        if reverse:
            u = (hi - levels[-2:0:-1]) / span
        else:
            u = (levels[1:-1] - lo) / span

        target = np.arange(1, count - 1, dtype=float) / (count - 1)
        transformed = np.log1p(amplitude * u) / s
        raw_error = np.mean((u - target) ** 2)
        fitted_error = np.mean((transformed - target) ** 2)

        # The expected average squared order-statistic error of uniform
        # interior levels, conditional on the endpoints, is 1/(6*(k-1)).
        # Require large distortion and a substantial improvement in fit.
        null_error = 1.0 / (6.0 * (count - 1))
        if raw_error <= 4.0 * max(null_error, fitted_error):
            continue

        for a in (x, p):
            if reverse:
                distance = (hi - a[:, j]) / span
                a[:, j] = hi - span * np.log1p(amplitude * distance) / s
            else:
                distance = (a[:, j] - lo) / span
                a[:, j] = lo + span * np.log1p(amplitude * distance) / s


def _targets(y):
    """Normal scores using the midpoint of each tied probability interval."""
    y = np.where(np.isnan(y), -np.inf, y)
    below = np.sum(y[None, :] < y[:, None], axis=1)
    equal = np.sum(y[None, :] == y[:, None], axis=1)
    z = ndtri((below + 0.5 * equal) / len(y))
    z -= z.mean()
    scale = np.sqrt(np.mean(z * z))
    if scale > 1e-12:
        return z / scale, False
    return np.zeros_like(z), True


def _matern(r):
    t = (3.0 * math.sqrt(5.0)) * r
    return (1.0 + t + (t * t) / 3.0) * np.exp(-t)


def _kernels(a, b):
    """Return joint, additive and single-dominant-axis correlations."""
    delta = np.abs(a.T[:, :, None] - b.T[:, None, :])
    r2 = np.einsum("ijk,ijk->jk", delta, delta) / a.shape[1]
    r = np.sqrt(r2)

    local = _matern(2.0 * r)
    smooth = _matern(r)

    axes = _matern(delta)
    axes *= 0.75
    axes += 0.25 * local[None, :, :]
    additive = axes.mean(axis=0)
    return [local, smooth, additive, *axes], r2 == 0.0


def _inverse_factors(cov):
    """Batched inverse Cholesky factors of small positive definite matrices."""
    L = np.linalg.cholesky(cov)
    W = np.zeros_like(L)
    n = L.shape[1]
    for i in range(n):
        W[:, i, i] = 1.0
        if i:
            W[:, i, :i] = -np.einsum(
                "pi,pij->pj", L[:, i, :i], W[:, :i, :i]
            )
        W[:, i, :i + 1] /= L[:, i, i, None]
    logdet_half = np.log(np.diagonal(L, axis1=1, axis2=2)).sum(axis=1)
    return W, logdet_half


def _fit(x, z, flat):
    """Integrate a constant mean and an uncertain common signal scale."""
    n, d = x.shape
    kernels, _ = _kernels(x, x)
    cov = np.stack(kernels)
    diag = np.arange(n)
    cov[:, diag, diag] += _NOISE

    W, logdet_half = _inverse_factors(cov)
    one = W.sum(axis=2)
    response = np.einsum("pij,j->pi", W, z)
    q = np.einsum("pi,pi->p", one, one)
    intercept = np.einsum("pi,pi->p", one, response) / q
    residual = response - intercept[:, None] * one
    rss = np.einsum("pi,pi->p", residual, residual)

    df = _PRIOR_DF + n - 1.0
    scale2 = (_PRIOR_DF + rss) / df

    log_weight = np.zeros(d + 3)
    log_weight[3:] = -math.log(d)
    if not flat:
        log_weight -= logdet_half + 0.5 * np.log(q)
        log_weight -= 0.5 * df * np.log(scale2)

    weight = np.exp(log_weight - log_weight.max())
    weight /= weight.sum()
    return W, one, q, intercept, residual, scale2, df, weight


def _acquisition(points, x, best, flat, fit):
    W, one, q, intercept, residual, scale2, df, weight = fit
    kernels, duplicates = _kernels(points, x)
    value = np.zeros(len(points))

    log_density_zero = (
        math.lgamma((df + 1.0) / 2.0)
        - math.lgamma(df / 2.0)
        - 0.5 * math.log(df * math.pi)
    )
    moment = math.exp(log_density_zero) * df / (df - 1.0)

    for j, cross in enumerate(kernels):
        if weight[j] < 1e-10:
            continue
        t = np.einsum("ij,kj->ik", cross, W[j])
        mean_correction = 1.0 - np.einsum("ij,j->i", t, one[j])
        variance = 1.0 - np.einsum("ij,ij->i", t, t)
        variance += (mean_correction * mean_correction) / q[j]
        sd = np.sqrt(scale2[j] * np.maximum(variance, 1e-14))

        if flat:
            value += weight[j] * sd
        else:
            gap = intercept[j] - best + np.einsum(
                "ij,j->i", t, residual[j]
            )
            h = gap / sd
            tail = moment * np.power(
                1.0 + h * h / df, -0.5 * (df - 1.0)
            )
            improvement = gap * stdtr(df, h) + sd * tail
            value += weight[j] * np.maximum(improvement, 0.0)

    value[duplicates.any(axis=1)] = -np.inf
    return value


def suggest(X_observed, y_observed, X_pending, seed) -> int:
    rng = np.random.default_rng(int(seed) % (1 << 64))
    observed = np.asarray(X_observed)
    pending = np.asarray(X_pending)
    n, original_d = observed.shape
    m = len(pending)
    if m <= 1:
        return 0
    if original_d == 0:
        return int(rng.integers(m))

    d = min(original_d, _MAX_COLUMNS)
    families = d + 3
    limit = max(1, min(
        _MAX_ROWS,
        _MAX_PREDICTIONS // families,
        _MAX_CROSS_ENTRIES // (families * n),
    ))
    if m > limit:
        rows = rng.choice(m, size=limit, replace=False)
    else:
        rows = np.arange(m)

    if d < original_d:
        cols = np.sort(rng.choice(original_d, size=d, replace=False))
        x = np.asarray(observed[:, cols], dtype=float)
        p = np.asarray(pending[np.ix_(rows, cols)], dtype=float)
    else:
        x = np.asarray(observed, dtype=float)
        p = np.asarray(pending[rows], dtype=float)

    active = ((x.min(axis=0) != x.max(axis=0))
              | (p.min(axis=0) != p.max(axis=0))
              | (x[0] != p[0]))
    if not np.any(active):
        return int(rows[rng.integers(len(rows))])
    x = np.array(x[:, active], dtype=float, order="C", copy=True)
    p = np.array(p[:, active], dtype=float, order="C", copy=True)

    _restore_spacing(x, p)

    z, flat = _targets(np.asarray(y_observed, dtype=float))
    try:
        fit = _fit(x, z, flat)
    except np.linalg.LinAlgError:
        return int(rows[rng.integers(len(rows))])

    block = max(1, _BLOCK_ENTRIES // ((x.shape[1] + 3) * n))
    values = np.empty(len(rows))
    best = float(z.max())
    for start in range(0, len(rows), block):
        stop = min(start + block, len(rows))
        values[start:stop] = _acquisition(
            p[start:stop], x, best, flat, fit
        )

    finite = np.isfinite(values)
    if not finite.any():
        return int(rows[rng.integers(len(rows))])
    maximum = values[finite].max()
    ties = np.flatnonzero(finite & (values >= maximum - 1e-12))
    return int(rows[ties[rng.integers(len(ties))]])
