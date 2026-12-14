"""Bayesian search with gap-aware soft ranks and bounded improvement."""
import math

import numpy as np
from scipy.spatial.distance import cdist
from scipy.special import ndtri, stdtr


MAX_ROWS = 16384
MAX_FEATURES = 128
MAX_ENTRIES = 262144

N_PRIOR = 128
N_PREDICT = 8
PRIOR_DF = 4.0

MAIN_FRACTION = 2.0 / 3.0
MAIN_LENGTH = 0.25
BLOCK_SIZE = 4


def _midranks(x):
    _, inverse, counts = np.unique(x, return_inverse=True, return_counts=True)
    probabilities = (np.cumsum(counts) - 0.5 * counts) / len(x)
    return probabilities[inverse.reshape(-1)]


def _score_probabilities(y):
    """Smooth the empirical CDF over one central order-statistic spacing.

    Each observation contributes a linear CDF centered at its score.
    Comparisons farther apart than the bandwidth retain their full
    contribution. Equal scores always contribute half a win.
    """
    n = len(y)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        q1, q3 = np.quantile(y, [0.25, 0.75])
        # The interquartile interval spans (n - 1) / 2 rank steps.
        spacing = (q3 - q1) / (0.5 * (n - 1))
        if not (0.0 < spacing < np.inf):
            return _midranks(y)

        comparison = y[:, None] - y[None, :]
        np.clip(comparison, -spacing, spacing, out=comparison)
        comparison /= spacing
        probabilities = (n + comparison.sum(axis=1)) / (2.0 * n)

    if not np.all(np.isfinite(probabilities)):
        return _midranks(y)
    return probabilities


def _covariance(squared_distance):
    """Matern 5/2 correlation."""
    r = np.sqrt(5.0 * squared_distance)
    return (1.0 + r + r * r / 3.0) * np.exp(-r)


def _main_covariance(x, z, weights):
    """Weighted sum of independent one-dimensional correlations."""
    a = np.ascontiguousarray(x.T)
    b = np.ascontiguousarray(z.T)
    result = np.empty((len(weights), len(x), len(z)))
    factor = -0.5 / (MAIN_LENGTH * MAIN_LENGTH)
    for start in range(0, len(x), BLOCK_SIZE):
        stop = min(start + BLOCK_SIZE, len(x))
        kernel = a[:, start:stop, None] - b[:, None, :]
        np.square(kernel, out=kernel)
        kernel *= factor
        np.exp(kernel, out=kernel)
        np.einsum(
            "hd,dij->hij",
            weights,
            kernel,
            out=result[:, start:stop, :],
            optimize=False,
        )
        del kernel
    return result


def _whiten(lower, rhs):
    """In-place forward substitution for batches of small systems."""
    for i in range(lower.shape[-1]):
        if i:
            rhs[..., i, :] -= np.einsum(
                "...j,...jk->...k",
                lower[..., i, :i],
                rhs[..., :i, :],
                optimize=False,
            )
        rhs[..., i, :] /= lower[..., i, i, None]
    return rhs


def _posterior(x, pair_variance, target, rng):
    """Compare paired interaction and main-effect covariance priors."""
    n, d = x.shape
    h = N_PRIOR

    length = 0.25 * 8.0 ** ((np.arange(h) + 0.5) / h)

    log_weights = rng.standard_normal((h, d))
    log_weights *= rng.uniform(0.0, 3.0, size=(h, 1))
    log_weights -= log_weights.max(axis=1, keepdims=True)
    weights = np.exp(log_weights)

    main_weights = weights / weights.sum(axis=1, keepdims=True)
    normalizer = np.einsum("hd,d->h", weights, pair_variance)
    weights /= (normalizer * length ** 2)[:, None]

    noise = np.exp(rng.uniform(math.log(0.001), math.log(0.1), size=h))
    differences = (x[:, None, :] - x[None, :, :]) ** 2
    distances = np.einsum(
        "hd,ijd->hij", weights, differences, optimize=False
    )
    radial = _covariance(distances)
    hybrid = _main_covariance(x, x, main_weights)
    hybrid *= MAIN_FRACTION
    hybrid += (1.0 - MAIN_FRACTION) * radial

    covariance = np.stack((radial, hybrid), axis=0)
    diag = np.arange(n)
    covariance[..., diag, diag] += noise[None, :, None]
    lower = np.linalg.cholesky(covariance)

    rhs = np.broadcast_to(target[:, None], (2, h, n, 1)).copy()
    white = _whiten(lower, rhs)[..., 0]
    energy = np.einsum("fhi,fhi->fh", white, white, optimize=False)
    df = PRIOR_DF + n

    if np.ptp(target) == 0.0:
        mass = np.ones((2, h))
    else:
        log_mass = -np.log(
            np.diagonal(lower, axis1=-2, axis2=-1)
        ).sum(axis=-1)
        log_mass -= 0.5 * df * np.log1p(energy / PRIOR_DF)
        mass = np.exp(log_mass - log_mass.max())

    marginal = mass.sum(axis=0)
    cumulative = np.cumsum(marginal)
    points = cumulative[-1] * (np.arange(N_PREDICT) + 0.5) / N_PREDICT
    chosen = np.searchsorted(cumulative, points)
    chosen, multiplicity = np.unique(chosen, return_counts=True)
    mixture = mass[:, chosen] / marginal[None, chosen]
    mixture *= multiplicity[None, :]
    scales = (PRIOR_DF + energy) / df
    return (
        weights[chosen],
        main_weights[chosen],
        lower[:, chosen],
        white[:, chosen],
        scales[:, chosen],
        mixture,
    )


def _expected_improvement(delta, scale, df, log_constant):
    """Expected positive improvement under a Student-t prediction."""
    u = delta / scale
    density = np.exp(
        log_constant - 0.5 * (df + 1.0) * np.log1p(u * u / df)
    )
    improvement = (
        delta * stdtr(df, u)
        + scale * (df + u * u) * density / (df - 1.0)
    )
    return np.maximum(improvement, 0.0)


def _bounded_improvement(delta, scale, cap, df, log_constant):
    """Expectation of min(max(prediction - best, 0), cap)."""
    gain = _expected_improvement(delta, scale, df, log_constant)
    gain -= _expected_improvement(delta - cap, scale, df, log_constant)
    return np.clip(gain, 0.0, cap, out=gain)


def suggest(X_observed, y_observed, X_pending, seed) -> int:
    rng = np.random.default_rng(int(seed) % (1 << 64))
    observed = np.asarray(X_observed)
    pending = np.asarray(X_pending)
    y = np.asarray(y_observed, dtype=float).reshape(-1)
    m, d = pending.shape
    n = len(y)

    if m == 1:
        return 0
    if d == 0:
        return int(rng.integers(m))

    if d > MAX_FEATURES:
        columns = rng.choice(d, MAX_FEATURES, replace=False)
    else:
        columns = np.arange(d)
    count = min(m, MAX_ROWS, MAX_ENTRIES // len(columns))
    if count < m:
        rows = rng.choice(m, count, replace=False)
    else:
        rows = np.arange(m)

    x = np.concatenate(
        (observed[:, columns], pending[np.ix_(rows, columns)]), axis=0
    ).astype(float, copy=False)
    active = np.ptp(x, axis=0) > 0.0
    if not np.any(active):
        return int(rows[rng.integers(count)])
    x = np.ascontiguousarray(x[:, active])

    # Feature quantiles retain the original empirical midranks.
    for j in range(x.shape[1]):
        x[:, j] = 0.5 * (x[:, j] + _midranks(x[:, j]))
    pair_variance = 2.0 * np.var(x, axis=0)
    train = x[:n]
    candidates = x[n:]

    # Use the same soft empirical probabilities for the fitted targets
    # and the remaining upper-tail interval in the acquisition.
    ranks = _score_probabilities(y)
    target = ndtri(ranks)
    top_rank = float(ranks.max())
    cap = float(ndtri(0.5 * (1.0 + top_rank)) - target.max())

    target -= target.mean()
    best = float(target.max())

    weights, main_weights, lower, white, scales, mixture = _posterior(
        train, pair_variance, target, rng
    )
    df = PRIOR_DF + n
    log_constant = (
        math.lgamma(0.5 * (df + 1.0))
        - math.lgamma(0.5 * df)
        - 0.5 * math.log(df * math.pi)
    )

    main_cross = _main_covariance(train, candidates, main_weights)
    acquisition = np.zeros(count)
    duplicate = None

    for h in range(len(weights)):
        metric = np.sqrt(weights[h])
        distances = cdist(
            train * metric, candidates * metric, metric="sqeuclidean"
        )
        if duplicate is None:
            duplicate = np.min(distances, axis=0) == 0.0

        radial = _covariance(distances)
        del distances
        hybrid = main_cross[h]
        hybrid *= MAIN_FRACTION
        hybrid += (1.0 - MAIN_FRACTION) * radial

        for family, cross in enumerate((radial, hybrid)):
            coefficient = mixture[family, h]
            if coefficient == 0.0:
                continue
            projected = _whiten(lower[family, h], cross)
            mean = np.einsum(
                "i,ij->j", white[family, h], projected, optimize=False
            )
            variance = 1.0 - np.einsum(
                "ij,ij->j", projected, projected, optimize=False
            )
            scale = np.sqrt(
                scales[family, h] * np.maximum(variance, 1e-12)
            )
            acquisition += coefficient * _bounded_improvement(
                mean - best, scale, cap, df, log_constant
            )
            del projected
        del radial, hybrid

    if not np.all(duplicate):
        acquisition[duplicate] = -np.inf

    maximum = np.max(acquisition)
    ties = np.flatnonzero(acquisition >= maximum - 1e-12)
    return int(rows[ties[rng.integers(len(ties))]])
