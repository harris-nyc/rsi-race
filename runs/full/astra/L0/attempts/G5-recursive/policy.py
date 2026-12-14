"""Sequential search by expected improvement with asymmetric score scaling."""

import numpy as np
from scipy.linalg import cholesky
from scipy.linalg.lapack import dpotri
from scipy.optimize import minimize
from scipy.special import gammaln, ndtri, stdtr


_NUGGET = 0.025
_PRIOR_DF = 4.0
_RATE = 3.0 * np.sqrt(3.0)

# Prior mass on length scales 2/3, 1/3 and 1/6 respectively.
_SCALE_PRIOR = np.array([0.25, 0.5, 0.25])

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
    """Balance upper score gaps against a potentially long lower tail."""
    if np.all(y == y[0]):
        return np.zeros_like(y), True

    raw = y / np.max(np.abs(y))
    raw = raw - raw.min()

    # Allow the raw component one upper-half range below the median.
    # Keep its original scale when the median is already the incumbent.
    # Compute ranks from unmodified scores so poor observations retain
    # their relative ordering even when their raw penalties saturate.
    middle = float(np.median(raw))
    upper = float(raw.max() - middle)
    if 0.0 < upper < middle:
        np.maximum(raw, middle - upper, out=raw)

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


def _axis_kernels(a, b, base_only):
    """Compute the three correlations with one exponential per distance."""
    t = np.subtract.outer(a, b)
    np.abs(t, out=t)
    t *= _RATE

    if base_only:
        return ((1.0 + t) * np.exp(-t),)

    t *= 0.5
    decay = np.exp(-t)
    wide = (1.0 + t) * decay

    t *= 2.0
    decay *= decay
    base = (1.0 + t) * decay

    t *= 2.0
    decay *= decay
    local = (1.0 + t) * decay

    return wide, base, local


def _kernel(s):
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
    """Fit shared relevance weights with length scale marginalized."""
    scales, d, n, _ = parts.shape
    df = n + _PRIOR_DF
    log_prior = np.zeros(1) if flat else np.log(_SCALE_PRIOR)

    def evaluate(theta, final=False):
        w = _weights(theta)
        log_joint = log_prior.copy()
        gradients = np.empty((scales, d))
        models = []

        for h in range(scales):
            s = np.einsum("j,jab->ab", w, parts[h], optimize=False)
            inverse, half_logdet = _factor(s)
            alpha = inverse @ z
            scale_sum = _PRIOR_DF + z @ alpha

            # Constants common to all length scales cancel.
            log_joint[h] -= half_logdet + 0.5 * df * np.log(scale_sum)

            if final:
                models.append((inverse, alpha, scale_sum / df))
            else:
                g = 0.5 * (
                    inverse - (df / scale_sum) * np.outer(alpha, alpha)
                )
                g *= 0.5 + 2.0 * s * s * s
                gradients[h] = np.einsum(
                    "ab,jab->j", g, parts[h], optimize=False
                )

        peak = float(np.max(log_joint))
        mass = np.exp(log_joint - peak)
        total = float(mass.sum())
        probabilities = mass / total

        if final:
            return w, probabilities, models, df

        # The gradient of the negative log mixture evidence is the
        # posterior average of the component gradients.
        value = -peak - np.log(total) + 0.5 * np.dot(theta, theta)
        dw = np.einsum("h,hj->j", probabilities, gradients, optimize=False)
        gradient = w * (dw - np.dot(w, dw)) + theta
        return float(value), gradient

    theta = np.zeros(d)
    if not flat and d > 1:
        result = minimize(
            evaluate, theta, method="L-BFGS-B", jac=True,
            bounds=[(-4.0, 4.0)] * d,
            options={"maxiter": 12, "maxfun": 20, "maxls": 6,
                     "ftol": 1e-6, "gtol": 1e-4}
        )
        if np.isfinite(result.fun) and np.all(np.isfinite(result.x)):
            theta = result.x

    return evaluate(theta, final=True)


def _acquisition(x, observed, w, probabilities, models, df, best, flat):
    scales = len(models)
    similarities = np.zeros((scales, len(x), len(observed)))

    for j in range(len(w)):
        axes = _axis_kernels(x[:, j], observed[:, j], flat)
        for h, axis in enumerate(axes):
            axis *= w[j]
            similarities[h] += axis

    scores = np.zeros(len(x))
    log_norm = (gammaln(0.5 * (df + 1.0)) - gammaln(0.5 * df)
                - 0.5 * np.log(df * np.pi))

    for h, (inverse, alpha, scale2) in enumerate(models):
        cross = _kernel(similarities[h])
        projected = np.einsum("ij,jk->ik", cross, inverse, optimize=False)
        variance = 1.0 - np.einsum(
            "ij,ij->i", projected, cross, optimize=False
        )
        variance = np.maximum(variance, 1e-12)

        if flat:
            return variance

        mean = np.einsum("ij,j->i", cross, alpha, optimize=False)
        sigma = np.sqrt(scale2 * variance)
        improvement = mean - best
        t = improvement / sigma

        density = np.exp(
            log_norm - 0.5 * (df + 1.0) * np.log1p(t * t / df)
        )
        ei = (improvement * stdtr(df, t)
              + sigma * ((df + t * t) / (df - 1.0)) * density)

        # Integrate improvement itself, retaining distinct predictive
        # means and uncertainties for each plausible length scale.
        scores += probabilities[h] * np.maximum(ei, 0.0)

    return scores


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
    scales = 1 if flat else len(_SCALE_PRIOR)
    parts = np.empty((scales, xo.shape[1], n, n))
    for j in range(xo.shape[1]):
        for h, axis in enumerate(_axis_kernels(xo[:, j], xo[:, j], flat)):
            parts[h, j] = axis

    try:
        w, probabilities, models, df = _fit(parts, z, flat)
    except np.linalg.LinAlgError:
        s = np.zeros((count, n))
        for j in range(xo.shape[1]):
            s += _axis_kernels(xp[:, j], xo[:, j], True)[0]
        return int(rows[np.argmin(s.max(axis=1))])

    scores = np.empty(count)
    best = float(z.max())
    for start in range(0, count, _BATCH):
        stop = min(start + _BATCH, count)
        scores[start:stop] = _acquisition(
            xp[start:stop], xo, w, probabilities, models, df, best, flat
        )

    finite = np.isfinite(scores)
    if not np.any(finite):
        return int(rows[rng.integers(count)])

    scores[~finite] = -np.inf
    maximum = scores.max()
    tolerance = 1e-12 * max(1.0, abs(maximum))
    tied = np.flatnonzero(scores >= maximum - tolerance)
    return int(rows[tied[rng.integers(len(tied))]])
