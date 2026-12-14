"""Sequential search by expected improvement with density-aware input scaling."""

import numpy as np
from scipy.linalg import cholesky
from scipy.linalg.lapack import dpotri
from scipy.optimize import minimize
from scipy.special import gammaln, ndtri, stdtr


_NUGGET = 0.025
_PRIOR_DF = 4.0
_RATE = 3.0 * np.sqrt(3.0)

# Allow a discrepancy of one third of the kernel length scale between
# the original coordinate and its normalized empirical midrank.
_WARP_TOL = 1.0 / 9.0

_MAX_ROWS = 24576
_MAX_FEATURES = 256
_PAIR_BUDGET = 10000000
_BATCH = 2048


def _warp_inputs(xo, xp):
    """Expand crowded coordinate ranges while retaining raw distances.

    Pool evaluated and candidate rows so that a change in evaluation
    status alone cannot change the geometry of a fully scored table.
    """
    n = len(xo)
    x = np.concatenate((xo, xp), axis=0)

    for j in range(x.shape[1]):
        levels, inverse, counts = np.unique(
            x[:, j], return_inverse=True, return_counts=True
        )
        if len(levels) <= 2:
            continue

        # Equal coordinates share a midrank. Normalize the two extreme
        # midranks to the endpoints of the feature range.
        mid = np.cumsum(counts, dtype=float) - 0.5 * counts
        quantile = (mid - mid[0]) / (mid[-1] - mid[0])
        delta = quantile - levels
        discrepancy = float(np.max(np.abs(delta)))

        # Use the smallest convex adjustment that brings the maximum
        # discrepancy within tolerance. Near-uniform axes are unchanged.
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
    # Share evidence across individual features and allow interactions.
    s2 = s * s
    return 0.5 * (s + s2 * s2)


def _weights(theta):
    w = np.exp(theta - np.max(theta))
    return w / w.sum()


def _factor(s):
    c = _kernel(s)
    c.flat[::len(c) + 1] += _NUGGET
    lower = cholesky(c, lower=True, check_finite=False)
    half_logdet = np.sum(np.log(np.diag(lower)))
    inverse, info = dpotri(lower, lower=1)
    if info != 0:
        raise np.linalg.LinAlgError("Covariance inversion failed")
    inverse = np.tril(inverse) + np.tril(inverse, -1).T
    return inverse, half_logdet


def _fit(parts, z, flat):
    """Regularized feature relevance fit using only observed pairs."""
    d, n, _ = parts.shape
    df = n + _PRIOR_DF

    def objective(theta):
        w = _weights(theta)
        s = np.einsum("h,hij->ij", w, parts, optimize=False)
        inverse, half_logdet = _factor(s)
        alpha = inverse @ z
        scale_sum = _PRIOR_DF + z @ alpha

        # Integrate out response variance and shrink log relevance
        # toward equal weights.
        value = (half_logdet + 0.5 * df * np.log(scale_sum)
                 + 0.5 * np.dot(theta, theta))

        g = 0.5 * (inverse - (df / scale_sum) * np.outer(alpha, alpha))
        g *= 0.5 + 2.0 * s * s * s
        dw = np.einsum("ij,hij->h", g, parts, optimize=False)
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
    s = np.einsum("h,hij->ij", w, parts, optimize=False)
    inverse, _ = _factor(s)
    alpha = inverse @ z
    scale2 = (_PRIOR_DF + z @ alpha) / df
    return w, inverse, alpha, scale2, df


def _acquisition(x, observed, w, inverse, alpha, scale2, df, best, flat):
    s = np.zeros((len(x), len(observed)))
    for j in range(len(w)):
        s += w[j] * _axis_kernel(x[:, j], observed[:, j])

    cross = _kernel(s)
    projected = np.einsum("ij,jk->ik", cross, inverse, optimize=False)
    variance = 1.0 - np.einsum("ij,ij->i", projected, cross,
                               optimize=False)
    variance = np.maximum(variance, 1e-12)

    if flat:
        return variance

    mean = np.einsum("ij,j->i", cross, alpha, optimize=False)
    sigma = np.sqrt(scale2 * variance)
    improvement = mean - best
    t = improvement / sigma

    # Expected positive improvement under the Student-t predictive law.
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

    # Apply the same coordinate transformation to every kernel evaluation.
    xo, xp = _warp_inputs(xo, xp)

    z, flat = _targets(y)
    parts = np.empty((xo.shape[1], n, n))
    for j in range(xo.shape[1]):
        parts[j] = _axis_kernel(xo[:, j], xo[:, j])

    try:
        w, inverse, alpha, scale2, df = _fit(parts, z, flat)
    except np.linalg.LinAlgError:
        s = np.zeros((count, n))
        for j in range(xo.shape[1]):
            s += _axis_kernel(xp[:, j], xo[:, j])
        return int(rows[np.argmin(s.max(axis=1))])

    scores = np.empty(count)
    best = float(z.max())
    for start in range(0, count, _BATCH):
        stop = min(start + _BATCH, count)
        scores[start:stop] = _acquisition(
            xp[start:stop], xo, w, inverse, alpha, scale2, df, best, flat
        )

    finite = np.isfinite(scores)
    if not np.any(finite):
        return int(rows[rng.integers(count)])
    scores[~finite] = -np.inf
    maximum = scores.max()
    tolerance = 1e-12 * max(1.0, abs(maximum))
    tied = np.flatnonzero(scores >= maximum - tolerance)
    return int(rows[tied[rng.integers(len(tied))]])
