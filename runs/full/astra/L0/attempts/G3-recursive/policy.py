"""Sequential search by expected improvement with plateau-aware extrapolation."""

import numpy as np
from scipy.linalg import cholesky
from scipy.linalg.lapack import dpotri
from scipy.optimize import minimize
from scipy.special import gammaln, ndtri, stdtr


_NUGGET = 0.025
_PRIOR_DF = 4.0
_RATE = 3.0 * np.sqrt(3.0)
_WARP_TOL = 1.0 / 9.0

_MAX_ROWS = 24576
_MAX_FEATURES = 256
_PAIR_BUDGET = 10000000
_BATCH = 2048


def _warp_inputs(xo, xp):
    """Expand crowded coordinate ranges while retaining raw distances."""
    n = len(xo)
    x = np.concatenate((xo, xp), axis=0)

    for j in range(x.shape[1]):
        levels, inverse, counts = np.unique(
            x[:, j], return_inverse=True, return_counts=True
        )
        if len(levels) <= 2:
            continue

        mid = np.cumsum(counts, dtype=float) - 0.5 * counts
        quantile = (mid - mid[0]) / (mid[-1] - mid[0])
        delta = quantile - levels
        discrepancy = float(np.max(np.abs(delta)))

        if discrepancy > _WARP_TOL:
            weight = 1.0 - _WARP_TOL / discrepancy
            warped = levels + weight * delta
            x[:, j] = warped[inverse.reshape(-1)]

    return x[:n], x[n:]


def _targets(y):
    """Blend relative score gaps with a tie-aware normal rank transform."""
    if np.all(y == y[0]):
        return np.zeros_like(y), True

    raw = y / np.max(np.abs(y))
    raw = raw - raw.min()
    raw = raw - raw.mean()
    raw = raw / max(np.sqrt(np.mean(raw * raw)), 1e-15)

    below = np.sum(y[None, :] < y[:, None], axis=1)
    equal = np.sum(y[None, :] == y[:, None], axis=1)
    ranks = ndtri((below + 0.5 * equal) / len(y))
    ranks -= ranks.mean()
    ranks /= max(np.sqrt(np.mean(ranks * ranks)), 1e-15)

    z = raw + ranks
    z /= max(np.sqrt(np.mean(z * z)), 1e-15)
    return z, False


def _axis_kernel(a, b):
    t = np.subtract.outer(a, b)
    np.abs(t, out=t)
    t *= _RATE
    return (1.0 + t) * np.exp(-t)


def _kernel(s):
    s2 = s * s
    return 0.5 * (s + s2 * s2)


def _weights(theta):
    w = np.exp(theta - np.max(theta))
    return w / w.sum()


def _trend_strength(y, flat):
    """Fraction of remaining observations that also attain the best score."""
    if flat:
        return 0.0
    repeats = np.count_nonzero(y == np.max(y)) - 1
    return float(repeats) / (len(y) - 1)


def _factor(s, trend=None):
    c = _kernel(s)
    if trend is not None:
        c += trend
    c.flat[::len(c) + 1] += _NUGGET
    lower = cholesky(c, lower=True, check_finite=False)
    half_logdet = np.sum(np.log(np.diag(lower)))
    inverse, info = dpotri(lower, lower=1)
    if info != 0:
        raise np.linalg.LinAlgError("Covariance inversion failed")
    inverse = np.tril(inverse) + np.tril(inverse, -1).T
    return inverse, half_logdet


def _fit(parts, z, flat, trend_parts):
    """Fit shared relevance weights for local and directional effects."""
    d, n, _ = parts.shape
    df = n + _PRIOR_DF

    def covariance(w):
        s = np.einsum("h,hij->ij", w, parts, optimize=False)
        trend = None
        if trend_parts is not None:
            trend = np.einsum("h,hij->ij", w, trend_parts,
                              optimize=False)
        inverse, half_logdet = _factor(s, trend)
        return s, inverse, half_logdet

    def objective(theta):
        w = _weights(theta)
        s, inverse, half_logdet = covariance(w)
        alpha = inverse @ z
        scale_sum = _PRIOR_DF + z @ alpha

        value = (half_logdet + 0.5 * df * np.log(scale_sum)
                 + 0.5 * np.dot(theta, theta))

        g = 0.5 * (inverse - (df / scale_sum) * np.outer(alpha, alpha))
        if trend_parts is not None:
            trend_dw = np.einsum("ij,hij->h", g, trend_parts,
                                 optimize=False)
        g *= 0.5 + 2.0 * s * s * s
        dw = np.einsum("ij,hij->h", g, parts, optimize=False)
        if trend_parts is not None:
            dw += trend_dw
        gradient = w * (dw - np.dot(w, dw)) + theta
        return float(value), gradient

    theta = np.zeros(d)
    if not flat and d > 1:
        result = minimize(
            objective, theta, method="L-BFGS-B", jac=True,
            bounds=[(-4.0, 4.0)] * d,
            options={"maxiter": 12, "maxfun": 20, "maxls": 6,
                     "ftol": 1e-6, "gtol": 1e-4}
        )
        if np.isfinite(result.fun) and np.all(np.isfinite(result.x)):
            theta = result.x

    w = _weights(theta)
    _, inverse, _ = covariance(w)
    alpha = inverse @ z
    scale2 = (_PRIOR_DF + z @ alpha) / df
    return w, inverse, alpha, scale2, df


def _acquisition(x, observed, w, inverse, alpha, scale2, df, best, flat,
                 trend_weights, trend_observed):
    s = np.zeros((len(x), len(observed)))
    for j in range(len(w)):
        s += w[j] * _axis_kernel(x[:, j], observed[:, j])

    cross = _kernel(s)
    diagonal = 1.0

    if trend_weights is not None:
        # The linear covariance has location-dependent marginal variance.
        # Use the same weights and coordinate origin as in the fitted matrix.
        u = 2.0 * x - 1.0
        weighted = u * trend_weights
        cross += np.einsum("ih,jh->ij", weighted, trend_observed,
                           optimize=False)
        diagonal = 1.0 + np.einsum("ih,ih->i", weighted, u,
                                   optimize=False)

    projected = np.einsum("ij,jk->ik", cross, inverse, optimize=False)
    variance = diagonal - np.einsum("ij,ij->i", projected, cross,
                                    optimize=False)
    variance = np.maximum(variance, 1e-12)

    if flat:
        return variance

    mean = np.einsum("ij,j->i", cross, alpha, optimize=False)
    sigma = np.sqrt(scale2 * variance)
    improvement = mean - best
    t = improvement / sigma

    log_norm = (gammaln(0.5 * (df + 1.0)) - gammaln(0.5 * df)
                - 0.5 * np.log(df * np.pi))
    density = np.exp(log_norm - 0.5 * (df + 1.0)
                     * np.log1p(t * t / df))
    ei = (improvement * stdtr(df, t)
          + sigma * ((df + t * t) / (df - 1.0)) * density)
    return np.maximum(ei, 0.0)


def suggest(X_observed, y_observed, X_pending, seed) -> int:
    rng = np.random.default_rng(int(seed) % (1 << 64))
    pending = np.asarray(X_pending)
    observed = np.asarray(X_observed)
    y = np.asarray(y_observed, dtype=float).reshape(-1)
    m, d = pending.shape
    n = len(y)

    if m == 1:
        return 0
    if d == 0 or not np.all(np.isfinite(y)):
        return int(rng.integers(m))

    if d > _MAX_FEATURES:
        columns = rng.choice(d, _MAX_FEATURES, replace=False)
    else:
        columns = np.arange(d)

    count = min(m, _MAX_ROWS,
                max(1, _PAIR_BUDGET // (n * len(columns))))
    if count < m:
        rows = rng.choice(m, count, replace=False)
    else:
        rows = np.arange(m)

    xo = np.asarray(observed[:, columns], dtype=float)
    xp = np.asarray(pending[np.ix_(rows, columns)], dtype=float)

    active = (np.maximum(xo.max(axis=0), xp.max(axis=0))
              > np.minimum(xo.min(axis=0), xp.min(axis=0)))
    if not np.any(active):
        return int(rows[rng.integers(count)])
    xo = xo[:, active]
    xp = xp[:, active]

    xo, xp = _warp_inputs(xo, xp)

    z, flat = _targets(y)
    parts = np.empty((xo.shape[1], n, n))
    for j in range(xo.shape[1]):
        parts[j] = _axis_kernel(xo[:, j], xo[:, j])

    # Repeated maxima can hide a direction of improvement beyond the
    # sampled plateau. Give that direction a bounded linear prior.
    # Retain the original covariance for unique maxima and flat histories.
    strength = _trend_strength(y, flat)
    trend_parts = None
    trend_observed = None
    trend_axes = None

    if strength > 0.0:
        varying = xo.max(axis=0) > xo.min(axis=0)
        if np.any(varying):
            trend_axes = strength * varying.astype(float)
            trend_observed = 2.0 * xo - 1.0
            trend_parts = np.einsum(
                "ih,jh->hij", trend_observed, trend_observed,
                optimize=False
            )
            trend_parts *= trend_axes[:, None, None]

    try:
        w, inverse, alpha, scale2, df = _fit(parts, z, flat, trend_parts)
    except np.linalg.LinAlgError:
        s = np.zeros((count, n))
        for j in range(xo.shape[1]):
            s += _axis_kernel(xp[:, j], xo[:, j])
        return int(rows[np.argmin(s.max(axis=1))])

    trend_weights = None if trend_axes is None else w * trend_axes
    scores = np.empty(count)
    best = float(z.max())
    for start in range(0, count, _BATCH):
        stop = min(start + _BATCH, count)
        scores[start:stop] = _acquisition(
            xp[start:stop], xo, w, inverse, alpha, scale2, df, best, flat,
            trend_weights, trend_observed
        )

    finite = np.isfinite(scores)
    if not np.any(finite):
        return int(rows[rng.integers(count)])
    scores[~finite] = -np.inf
    maximum = scores.max()
    tolerance = 1e-12 * max(1.0, abs(maximum))
    tied = np.flatnonzero(scores >= maximum - tolerance)
    return int(rows[tied[rng.integers(len(tied))]])
