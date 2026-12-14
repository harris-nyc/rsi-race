"""Sequential search with a regularized Gaussian process and expected improvement."""

import math

import numpy as np
from scipy.linalg.lapack import dpotri
from scipy.optimize import minimize
from scipy.special import ndtri, stdtr


# Bound the expensive parts of prediction independently of the pool size.
_MAX_ROWS = 32768
_MAX_COLUMNS = 128
_PAIR_WORK = 6000000
_QUADRATIC_WORK = 25000000
_BLOCK = 2048


def _features(observed, pending):
    """Blend original geometry with empirical marginal ranks, preserving ties."""
    n = len(observed)
    x = np.concatenate((observed, pending), axis=0).astype(float, copy=False)
    np.nan_to_num(x, copy=False, nan=0.5, posinf=1.0, neginf=0.0)
    keep = np.ptp(x, axis=0) > 0.0
    x = x[:, keep]
    for j in range(x.shape[1]):
        v = x[:, j]
        _, inverse, counts = np.unique(
            v, return_inverse=True, return_counts=True
        )
        mid = (np.cumsum(counts) - 0.5 * counts) / len(v)
        x[:, j] = 0.5 * (v + mid[inverse.reshape(-1)])
    return np.ascontiguousarray(x[:n]), np.ascontiguousarray(x[n:])


def _targets(y):
    """Normal scores with a common midrank for equal observations."""
    _, inverse, counts = np.unique(
        y, return_inverse=True, return_counts=True
    )
    probabilities = (np.cumsum(counts) - 0.5 * counts) / len(y)
    return ndtri(probabilities)[inverse.reshape(-1)]


def _parameters(theta):
    # Independent standard-normal priors in these coordinates shrink the
    # metric toward equal weights and a moderate correlation length.
    length = 0.35 * math.exp(0.65 * theta[0])
    noise = 0.03 * math.exp(1.5 * theta[1])
    logits = 1.25 * theta[2:]
    weights = np.exp(logits - np.max(logits))
    weights /= weights.sum()
    return 5.0 / (length * length), noise, weights


def _matern(t):
    """Matern 5/2 correlation and its negative derivative in squared radius."""
    r = np.sqrt(t)
    e = np.exp(-r)
    return (1.0 + r + t / 3.0) * e, (1.0 + r) * e / 6.0


def _inverse_and_logdet(matrix):
    chol = np.linalg.cholesky(matrix)
    logdet = 2.0 * np.log(np.diag(chol)).sum()
    lower, info = dpotri(chol, lower=1)
    if info != 0:
        raise np.linalg.LinAlgError("Covariance inversion failed")
    inverse = np.tril(lower) + np.tril(lower, -1).T
    return inverse, logdet


def _fit(x, z):
    """Fit a shared metric for additive and joint correlations."""
    n, d = x.shape
    df = n - 1
    differences = x.T[:, :, None] - x.T[:, None, :]
    squared = differences * differences
    initial = np.zeros(d + 2)
    flat = np.ptp(z) == 0.0

    def evaluate(theta, posterior=False):
        multiplier, noise, weights = _parameters(theta)
        t = squared * multiplier
        joint_t = np.einsum("i,ijk->jk", weights, t)
        individual, derivative = _matern(t)
        joint, joint_derivative = _matern(joint_t)
        additive = np.einsum("i,ijk->jk", weights, individual)
        covariance = 0.5 * (additive + joint)
        covariance.flat[::n + 1] += noise

        inverse, logdet = _inverse_and_logdet(covariance)
        h = inverse.sum(axis=1)
        precision = h.sum()
        intercept = np.dot(h, z) / precision
        centered = z - intercept
        alpha = np.einsum("ij,j->i", inverse, centered)
        q = max(float(np.dot(centered, alpha)), 1e-14)

        if posterior:
            return (
                multiplier, weights, inverse, h, precision,
                intercept, alpha, q / df
            )

        # Restricted likelihood integrates out the unknown constant mean
        # and overall signal variance. The final term is the prior penalty.
        loss = 0.5 * (
            logdet + math.log(precision) + df * math.log(q / df)
            + np.dot(theta, theta)
        )
        projected = inverse - np.outer(h, h) / precision
        g = 0.5 * (projected - (df / q) * np.outer(alpha, alpha))

        gradient = theta.copy()
        length_term = np.einsum("i,ijk,ijk->jk", weights, derivative, t)
        length_term += joint_derivative * joint_t
        gradient[0] += 0.65 * np.sum(g * length_term)
        gradient[1] += 1.5 * noise * np.trace(g)

        dw = 0.5 * (
            np.einsum("ijk,jk->i", individual, g)
            - np.einsum("ijk,jk->i", t, g * joint_derivative)
        )
        gradient[2:] += 1.25 * weights * (dw - np.dot(weights, dw))
        return float(loss), gradient

    theta = initial
    if not flat:
        # Keep the best evaluated point even if the optimization budget
        # expires before the convergence test succeeds.
        best_loss = [float("inf")]
        best_theta = [initial]

        def objective(point):
            loss, grad = evaluate(point)
            if np.isfinite(loss) and loss < best_loss[0]:
                best_loss[0] = loss
                best_theta[0] = point.copy()
            return loss, grad

        try:
            minimize(
                objective, initial, jac=True, method="L-BFGS-B",
                bounds=[(-3.0, 3.0)] * len(initial),
                options={
                    "maxiter": 16, "maxfun": 24, "maxls": 6,
                    "ftol": 1e-6, "gtol": 1e-4
                }
            )
            theta = best_theta[0]
        except (np.linalg.LinAlgError, FloatingPointError, ValueError):
            theta = initial

    return evaluate(theta, posterior=True)


def _cross_covariance(x, candidates, multiplier, weights):
    shape = (len(candidates), len(x))
    additive = np.zeros(shape)
    joint_t = np.zeros(shape)
    for j, weight in enumerate(weights):
        delta = candidates[:, j, None] - x[None, :, j]
        t = (delta * delta) * multiplier
        joint_t += weight * t
        r = np.sqrt(t)
        additive += weight * ((1.0 + r + t / 3.0) * np.exp(-r))
    nearest = np.min(joint_t, axis=1)
    r = np.sqrt(joint_t)
    joint = (1.0 + r + joint_t / 3.0) * np.exp(-r)
    return 0.5 * (additive + joint), nearest


def _acquisition(x, pending, z, fit):
    multiplier, weights, inverse, h, precision, mean, alpha, scale = fit
    df = len(x) - 1
    flat = np.ptp(z) == 0.0
    incumbent = np.max(z)
    log_normalizer = (
        math.lgamma(0.5 * (df + 1)) - math.lgamma(0.5 * df)
        - 0.5 * math.log(df * math.pi)
    )
    result = np.empty(len(pending))

    for start in range(0, len(pending), _BLOCK):
        block = pending[start:start + _BLOCK]
        cross, nearest = _cross_covariance(x, block, multiplier, weights)
        solved = np.einsum("ij,jk->ik", cross, inverse)
        correction = 1.0 - np.einsum("ij,j->i", cross, h)
        variance = (
            1.0 - np.einsum("ij,ij->i", solved, cross)
            + correction * correction / precision
        )
        variance = np.maximum(variance, 1e-14)

        if flat:
            # With no observed score contrast, seek information about
            # unexplored regions using the prior metric.
            value = variance
        else:
            gain = mean + np.einsum("ij,j->i", cross, alpha) - incumbent
            sigma = np.sqrt(scale * variance)
            u = gain / sigma
            u2 = u * u
            density = np.exp(
                log_normalizer - 0.5 * (df + 1) * np.log1p(u2 / df)
            )
            # Student-t expected improvement, accounting for uncertainty
            # in the scale estimated from a small number of observations.
            value = gain * stdtr(df, u)
            value += sigma * ((df + u2) / (df - 1)) * density
            value = np.maximum(value, 0.0)

        value[nearest == 0.0] = -np.inf
        result[start:start + len(block)] = value

    return result


def suggest(X_observed, y_observed, X_pending, seed) -> int:
    rng = np.random.default_rng(seed)
    observed = np.asarray(X_observed)
    pending = np.asarray(X_pending)
    y = np.asarray(y_observed, dtype=float).reshape(-1)
    m, d = pending.shape
    n = len(y)

    if m == 1:
        return 0
    if d == 0:
        return int(rng.integers(m))

    # Typical pools are scored in full. On unusually large inputs, sample
    # before constructing temporary arrays to keep resource use bounded.
    width = min(d, _MAX_COLUMNS)
    limit = max(1, min(
        _MAX_ROWS,
        _PAIR_WORK // (n * width),
        _QUADRATIC_WORK // (n * n)
    ))
    rows = None
    if m > limit:
        rows = rng.choice(m, size=limit, replace=False)

    if d > width:
        columns = np.sort(rng.choice(d, size=width, replace=False))
        observed = observed[:, columns]
        if rows is None:
            pending = pending[:, columns]
        else:
            pending = pending[np.ix_(rows, columns)]
    elif rows is not None:
        pending = pending[rows]

    x, candidates = _features(observed, pending)

    def original_index(i):
        return int(i if rows is None else rows[i])

    if x.shape[1] == 0:
        return original_index(rng.integers(len(candidates)))

    y = np.where(np.isnan(y), -np.inf, y)
    z = _targets(y)
    try:
        fit = _fit(x, z)
        values = _acquisition(x, candidates, z, fit)
    except (np.linalg.LinAlgError, FloatingPointError, ValueError):
        # Numerical fallback uses coverage without fitting hyperparameters.
        values = np.empty(len(candidates))
        for start in range(0, len(candidates), _BLOCK):
            block = candidates[start:start + _BLOCK]
            distances = np.zeros((len(block), n))
            for j in range(x.shape[1]):
                delta = block[:, j, None] - x[None, :, j]
                distances += delta * delta
            values[start:start + len(block)] = distances.min(axis=1)

    values[~np.isfinite(values)] = -np.inf
    best = np.max(values)
    if best == -np.inf:
        return original_index(rng.integers(len(candidates)))
    ties = np.flatnonzero(values == best)
    return original_index(ties[rng.integers(len(ties))])
