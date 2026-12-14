"""Bayesian optimization with joint raw and empirical-rank input geometry."""

import math

import numpy as np
from scipy.special import ndtri, stdtr


_NOISE = 0.04
_PRIOR_DF = 4.0

# Bound prediction work and temporary storage on unusually large pools.
_MAX_COLUMNS = 128
_MAX_ROWS = 50000
_MAX_PREDICTIONS = 600000
_MAX_CROSS_ENTRIES = 6400000
_BLOCK_ENTRIES = 1000000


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


def _rank_coordinates(x, p):
    """Compute common, endpoint-normalized marginal midranks.

    Use the available configuration pool independently of its scores.
    Equal feature values receive identical coordinates. Normalizing the
    endpoints preserves the original geometry of binary features.
    """
    n, d = x.shape
    ranked = np.empty((n + len(p), d), dtype=float)
    for j in range(d):
        column = np.concatenate((x[:, j], p[:, j]))
        _, inverse, counts = np.unique(
            column, return_inverse=True, return_counts=True
        )
        if len(counts) == 1:
            ranked[:, j] = 0.0
            continue
        mid = np.cumsum(counts, dtype=float) - 0.5 * counts
        mid -= mid[0]
        mid /= mid[-1]
        ranked[:, j] = mid[inverse.reshape(-1)]
    return ranked[:n], ranked[n:]


def _matern(r):
    # Matern 5/2 with length scale one third of the input range.
    t = (3.0 * math.sqrt(5.0)) * r
    return (1.0 + t + (t * t) / 3.0) * np.exp(-t)


def _kernels(a, b, ar, br):
    """Joint, additive and dominant-axis correlations in paired geometry.

    Each original coordinate is embedded as (raw, rank) / sqrt(2).
    This preserves the number and prior weights of axis hypotheses.
    Both the joint and per-axis distances are Euclidean.
    """
    delta = a.T[:, :, None] - b.T[:, None, :]
    np.square(delta, out=delta)
    ranked = ar.T[:, :, None] - br.T[:, None, :]
    np.square(ranked, out=ranked)
    delta += ranked
    del ranked
    delta *= 0.5

    r2 = delta.mean(axis=0)
    r = np.sqrt(r2)
    np.sqrt(delta, out=delta)

    local = _matern(2.0 * r)
    smooth = _matern(r)

    # Retain joint variation even under a dominant-axis hypothesis.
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


def _fit(x, xr, z, flat):
    """Integrate a constant mean and an uncertain common signal scale."""
    n, d = x.shape
    kernels, _ = _kernels(x, x, xr, xr)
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

    # A weak scale prior limits confidence from small or repeated samples.
    df = _PRIOR_DF + n - 1.0
    scale2 = (_PRIOR_DF + rss) / df

    # Equal total prior probability for the four geometry families.
    log_weight = np.zeros(d + 3)
    log_weight[3:] = -math.log(d)
    if not flat:
        log_weight -= logdet_half + 0.5 * np.log(q)
        log_weight -= 0.5 * df * np.log(scale2)

    weight = np.exp(log_weight - log_weight.max())
    weight /= weight.sum()
    return W, one, q, intercept, residual, scale2, df, weight


def _acquisition(points, point_ranks, x, xr, best, flat, fit):
    W, one, q, intercept, residual, scale2, df, weight = fit
    kernels, duplicates = _kernels(points, x, point_ranks, xr)
    value = np.zeros(len(points))

    # Constant in the first partial moment of a Student t distribution.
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

    # Sample before computing ranks to bound both sorting and prediction.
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
    x = np.ascontiguousarray(x[:, active])
    p = np.ascontiguousarray(p[:, active])

    xr, pr = _rank_coordinates(x, p)
    z, flat = _targets(np.asarray(y_observed, dtype=float))
    try:
        fit = _fit(x, xr, z, flat)
    except np.linalg.LinAlgError:
        return int(rows[rng.integers(len(rows))])

    block = max(1, _BLOCK_ENTRIES // ((x.shape[1] + 3) * n))
    values = np.empty(len(rows))
    best = float(z.max())
    for start in range(0, len(rows), block):
        stop = min(start + block, len(rows))
        values[start:stop] = _acquisition(
            p[start:stop], pr[start:stop], x, xr, best, flat, fit
        )

    finite = np.isfinite(values)
    if not finite.any():
        return int(rows[rng.integers(len(rows))])
    maximum = values[finite].max()
    ties = np.flatnonzero(finite & (values >= maximum - 1e-12))
    return int(rows[ties[rng.integers(len(ties))]])
