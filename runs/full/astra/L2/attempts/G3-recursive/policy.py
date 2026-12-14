"""Bayesian optimization with smooth and change-point response models."""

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

# Each retained cut interval requires at most two predictive evaluations
# per candidate. Its training fit is a rank-one update.
_MAX_CUT_PAIRS = 320000
_MAX_CUTS = 192
_STEP_VARIANCE = 1.5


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


def _cut_coordinates(x, p):
    """Empirical midranks specify a prior over possible cut locations.

    Equal feature values always stay on the same side. Only the cut
    model uses these coordinates. All smooth kernels retain raw units.
    """
    n, d = x.shape
    u = np.empty_like(x)
    v = np.empty_like(p)
    for j in range(d):
        values = np.concatenate((x[:, j], p[:, j]))
        _, inverse, counts = np.unique(
            values, return_inverse=True, return_counts=True
        )
        mid = np.cumsum(counts, dtype=float) - 0.5 * counts
        span = mid[-1] - mid[0]
        if span > 0.0:
            mid = (mid - mid[0]) / span
        else:
            mid = np.zeros_like(mid)
        u[:, j] = mid[inverse[:n]]
        v[:, j] = mid[inverse[n:]]
    return u, v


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


def _cut_intervals(u):
    """Group cuts with identical training indicators."""
    n, d = u.shape
    edges = np.empty((d, n + 2))
    edges[:, 0] = 0.0
    edges[:, -1] = 1.0
    edges[:, 1:-1] = np.sort(u.T, axis=1)
    axis, pos = np.nonzero(edges[:, 1:] > edges[:, :-1])
    low = edges[axis, pos]
    high = edges[axis, pos + 1]
    indicator = (u.T[axis] >= high[:, None]).astype(float)
    return axis, low, high, indicator


def _compress_cuts(weights, pool_size):
    """Bound prediction work with deterministic posterior quadrature."""
    limit = min(_MAX_CUTS, max(1, _MAX_CUT_PAIRS // pool_size))
    indices = np.flatnonzero(weights > 0.0)
    if len(indices) <= limit:
        return indices, weights[indices]

    cdf = np.cumsum(weights)
    mass = cdf[-1]
    targets = (np.arange(limit) + 0.5) * (mass / limit)
    selected = np.searchsorted(cdf, targets, side="right")
    selected = np.minimum(selected, len(weights) - 1)
    indices, counts = np.unique(selected, return_counts=True)
    return indices, counts * (mass / limit)


def _fit(x, z, flat, u, pool_size):
    """Integrate the intercept, signal scale and response geometry."""
    n, d = x.shape
    kernels, _ = _kernels(x, x)

    # The last factor is the shared residual process for every cut.
    # The other factors are the original smooth response models.
    cov = np.stack(kernels + [0.25 * kernels[0]])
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

    # Five families have equal total prior mass. Both axis-based
    # families divide their mass equally among the active coordinates.
    log_smooth = np.zeros(d + 3)
    log_smooth[3:] = -math.log(d)

    axis, low, high, indicator = _cut_intervals(u)
    log_cut = np.log(high - low) - math.log(d)

    # Two independent level effects of variance .75 have a difference
    # of variance 1.5. With an integrated intercept, a single random
    # coefficient on the right-side indicator gives the same model.
    white = np.einsum("ij,hj->hi", W[-1], indicator)
    offset = np.einsum("hi,i->h", white, one[-1]) / q[-1]
    direction = white - offset[:, None] * one[-1]
    norm2 = np.einsum("hi,hi->h", direction, direction)
    projection = np.einsum("hi,i->h", direction, residual[-1])
    coefficient_var = 1.0 / (1.0 / _STEP_VARIANCE + norm2)
    coefficient = coefficient_var * projection

    cut_rss = np.maximum(rss[-1] - projection * coefficient, 0.0)
    cut_scale2 = (_PRIOR_DF + cut_rss) / df

    if not flat:
        log_smooth -= logdet_half[:-1] + 0.5 * np.log(q[:-1])
        log_smooth -= 0.5 * df * np.log(scale2[:-1])

        log_cut -= logdet_half[-1] + 0.5 * math.log(q[-1])
        log_cut -= 0.5 * np.log1p(_STEP_VARIANCE * norm2)
        log_cut -= 0.5 * df * np.log(cut_scale2)

    log_weight = np.concatenate((log_smooth, log_cut))
    weight = np.exp(log_weight - log_weight.max())
    weight /= weight.sum()

    smooth_weight = weight[:d + 3]
    keep, cut_weight = _compress_cuts(weight[d + 3:], pool_size)
    cuts = (
        axis[keep], low[keep], high[keep],
        offset[keep], direction[keep], coefficient[keep],
        coefficient_var[keep], cut_scale2[keep], cut_weight
    )
    return W, one, q, intercept, residual, scale2, df, smooth_weight, cuts


def _predict_base(cross, W, one, q, prior_variance):
    """Whiten cross-covariances and account for the unknown intercept."""
    t = np.einsum("ij,kj->ik", cross, W)
    correction = 1.0 - np.einsum("ij,j->i", t, one)
    variance = prior_variance - np.einsum("ij,ij->i", t, t)
    variance += correction * correction / q
    return t, np.maximum(variance, 1e-14)


def _utility(gap, variance, scale2, flat, df, moment):
    sd = np.sqrt(scale2 * np.maximum(variance, 1e-14))
    if flat:
        return sd
    h = gap / sd
    tail = moment * np.power(
        1.0 + h * h / df, -0.5 * (df - 1.0)
    )
    improvement = gap * stdtr(df, h) + sd * tail
    return np.maximum(improvement, 0.0)


def _acquisition(points, cut_points, x, best, flat, fit):
    W, one, q, intercept, residual, scale2, df, weight, cuts = fit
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
        t, variance = _predict_base(cross, W[j], one[j], q[j], 1.0)
        gap = intercept[j] - best + np.einsum(
            "ij,j->i", t, residual[j]
        )
        value += weight[j] * _utility(
            gap, variance, scale2[j], flat, df, moment
        )

    if len(cuts[0]) and cuts[-1].sum() > 1e-10:
        t, variance = _predict_base(
            0.25 * kernels[0], W[-1], one[-1], q[-1], 0.25
        )
        gap = intercept[-1] - best + np.einsum(
            "ij,j->i", t, residual[-1]
        )

        for axis, low, high, offset, direction, beta, h2, s2, w in zip(*cuts):
            if w < 1e-12:
                continue

            # Given the observed partition, the cut location remains
            # uniform in its interval. Integrate both possible sides.
            coord = cut_points[:, axis]
            right = coord >= high
            delta = right.astype(float) - offset
            delta -= np.einsum("ij,j->i", t, direction)

            utility = _utility(
                gap + beta * delta,
                variance + h2 * delta * delta,
                s2, flat, df, moment
            )

            inside = (coord > low) & (coord < high)
            if inside.any():
                probability = (coord[inside] - low) / (high - low)
                alternate = delta[inside] + 1.0
                other = _utility(
                    gap[inside] + beta * alternate,
                    variance[inside] + h2 * alternate * alternate,
                    s2, flat, df, moment
                )
                utility[inside] += probability * (other - utility[inside])

            value += w * utility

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
    x = np.ascontiguousarray(x[:, active])
    p = np.ascontiguousarray(p[:, active])

    z, flat = _targets(np.asarray(y_observed, dtype=float))
    u, v = _cut_coordinates(x, p)

    try:
        fit = _fit(x, z, flat, u, len(rows))
    except np.linalg.LinAlgError:
        return int(rows[rng.integers(len(rows))])

    block = max(1, _BLOCK_ENTRIES // ((x.shape[1] + 3) * n))
    values = np.empty(len(rows))
    best = float(z.max())
    for start in range(0, len(rows), block):
        stop = min(start + block, len(rows))
        values[start:stop] = _acquisition(
            p[start:stop], v[start:stop], x, best, flat, fit
        )

    finite = np.isfinite(values)
    if not finite.any():
        return int(rows[rng.integers(len(rows))])
    maximum = values[finite].max()
    ties = np.flatnonzero(finite & (values >= maximum - 1e-12))
    return int(rows[ties[rng.integers(len(ties))]])
