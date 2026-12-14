"""Sequential search with score-aware ranks and learned correlations."""

import math

import numpy as np
from scipy.linalg.lapack import dpotri
from scipy.optimize import minimize
from scipy.special import ndtri, stdtr


_MAX_ROWS = 32768
_MAX_COLUMNS = 128
_PAIR_WORK = 6000000
_QUADRATIC_WORK = 25000000
_BLOCK = 2048

_ROOT5 = math.sqrt(5.0)
_ROUGH_RATE = 1.0 - math.log(1.0 + _ROOT5 + 5.0 / 3.0) / _ROOT5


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
    """Normal scores with partial credit for nearly tied comparisons.

    Estimate a local comparison bandwidth from typical pairwise score
    differences. Within that bandwidth, blend exact rank comparisons
    with linearly softened comparisons. Preserve exact ties and retain
    a quarter of the original comparison weight for robustness.
    """
    n = len(y)
    _, inverse, counts = np.unique(
        y, return_inverse=True, return_counts=True
    )
    mid = (np.cumsum(counts) - 0.5 * counts) / n
    probabilities = mid[inverse.reshape(-1)]

    if len(counts) > 1 and np.all(np.isfinite(y)):
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            differences = y[:, None] - y[None, :]
            gaps = np.abs(differences[np.triu_indices(n, k=1)])
            bandwidth = np.median(gaps) / math.sqrt(n)

            if np.isfinite(bandwidth) and bandwidth > 0.0:
                near = (np.abs(differences) < bandwidth) & (differences != 0)
                if np.any(near):
                    adjustment = np.zeros_like(differences)
                    delta = differences[near]
                    adjustment[near] = delta / bandwidth - np.sign(delta)
                    # A comparison contributes (1 + sign(delta)) / 2
                    # to its ordinary midrank. Soften 75% of that vote.
                    probabilities += (0.375 / n) * adjustment.sum(axis=1)

    return ndtri(probabilities)


def _parameters(theta):
    # Independent standard-normal priors regularize the metric, noise,
    # and log odds of the rough component.
    length = 0.35 * math.exp(0.65 * theta[0])
    noise = 0.03 * math.exp(1.5 * theta[1])
    roughness = 1.0 / (1.0 + math.exp(-theta[2]))
    logits = 1.25 * theta[3:]
    weights = np.exp(logits - np.max(logits))
    weights /= weights.sum()
    return 5.0 / (length * length), noise, roughness, weights


def _correlation(t, roughness, derivatives=False):
    """Convex mixture of Matern 5/2 and exponential correlations.

    t is five times squared distance in units of the fitted length.
    Return the negative derivative in t and the derivative in mixture
    fraction when requested.
    """
    r = np.sqrt(t)
    e = np.exp(-r)
    smooth = (1.0 + r + t / 3.0) * e

    if roughness == 0.0 and not derivatives:
        return smooth

    rough = np.exp(-_ROUGH_RATE * r)
    contrast = rough - smooth
    kernel = smooth + roughness * contrast

    if not derivatives:
        return kernel

    slope = (1.0 - roughness) * (1.0 + r) * e / 6.0

    # At zero distance the metric derivatives of the covariance are
    # zero. Avoid evaluating the singular radial factor there.
    radial = np.divide(
        rough, r, out=np.zeros_like(r), where=r > 0.0
    )
    slope += 0.5 * roughness * _ROUGH_RATE * radial
    return kernel, slope, contrast


def _inverse_and_logdet(matrix):
    chol = np.linalg.cholesky(matrix)
    logdet = 2.0 * np.log(np.diag(chol)).sum()
    lower, info = dpotri(chol, lower=1)
    if info != 0:
        raise np.linalg.LinAlgError("Covariance inversion failed")
    inverse = np.tril(lower) + np.tril(lower, -1).T
    return inverse, logdet


def _fit(x, z):
    """Fit shared geometry and roughness for additive and joint effects."""
    n, d = x.shape
    df = n - 1
    differences = x.T[:, :, None] - x.T[:, None, :]
    squared = differences * differences
    initial = np.zeros(d + 3)
    flat = np.ptp(z) == 0.0

    def evaluate(theta, posterior=False):
        multiplier, noise, roughness, weights = _parameters(theta)
        if flat:
            roughness = 0.0

        t = squared * multiplier
        joint_t = np.einsum("i,ijk->jk", weights, t)

        if posterior:
            individual = _correlation(t, roughness)
            joint = _correlation(joint_t, roughness)
        else:
            individual, derivative, contrast = _correlation(
                t, roughness, derivatives=True
            )
            joint, joint_derivative, joint_contrast = _correlation(
                joint_t, roughness, derivatives=True
            )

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
                multiplier, roughness, weights, inverse, h, precision,
                intercept, alpha, q / df
            )

        # Restricted likelihood integrates out constant mean and scale.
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

        mixture_term = np.einsum("i,ijk->jk", weights, contrast)
        mixture_term += joint_contrast
        gradient[2] += (
            0.5 * roughness * (1.0 - roughness)
            * np.sum(g * mixture_term)
        )

        dw = 0.5 * (
            np.einsum("ijk,jk->i", individual, g)
            - np.einsum("ijk,jk->i", t, g * joint_derivative)
        )
        gradient[3:] += 1.25 * weights * (dw - np.dot(weights, dw))
        return float(loss), gradient

    theta = initial
    if not flat:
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


def _cross_covariance(x, candidates, multiplier, roughness, weights):
    shape = (len(candidates), len(x))
    additive = np.zeros(shape)
    joint_t = np.zeros(shape)
    for j, weight in enumerate(weights):
        delta = candidates[:, j, None] - x[None, :, j]
        t = (delta * delta) * multiplier
        joint_t += weight * t
        additive += weight * _correlation(t, roughness)
    nearest = np.min(joint_t, axis=1)
    joint = _correlation(joint_t, roughness)
    return 0.5 * (additive + joint), nearest


def _acquisition(x, pending, z, fit):
    (
        multiplier, roughness, weights, inverse, h, precision,
        mean, alpha, scale
    ) = fit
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
        cross, nearest = _cross_covariance(
            x, block, multiplier, roughness, weights
        )
        solved = np.einsum("ij,jk->ik", cross, inverse)
        correction = 1.0 - np.einsum("ij,j->i", cross, h)
        variance = (
            1.0 - np.einsum("ij,ij->i", solved, cross)
            + correction * correction / precision
        )
        variance = np.maximum(variance, 1e-14)

        if flat:
            value = variance
        else:
            gain = mean + np.einsum("ij,j->i", cross, alpha) - incumbent
            sigma = np.sqrt(scale * variance)
            u = gain / sigma
            u2 = u * u
            density = np.exp(
                log_normalizer - 0.5 * (df + 1) * np.log1p(u2 / df)
            )
            # Student-t expected improvement integrates scale uncertainty.
            value = gain * stdtr(df, u)
            value += sigma * ((df + u2) / (df - 1)) * density
            value = np.maximum(value, 0.0)

        value[nearest == 0.0] = -np.inf
        result[start:start + len(block)] = value

    return result


def suggest(X_observed, y_observed, X_pending, seed) -> int:
    rng = np.random.default_rng(abs(int(seed)))
    observed = np.asarray(X_observed)
    pending = np.asarray(X_pending)
    y = np.asarray(y_observed, dtype=float).reshape(-1)
    m, d = pending.shape
    n = len(y)

    if m == 1:
        return 0
    if d == 0:
        return int(rng.integers(m))

    # Bound both coordinatewise covariance work and posterior solves.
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
