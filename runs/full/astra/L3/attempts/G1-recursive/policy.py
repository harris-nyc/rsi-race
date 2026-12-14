"""Rank-based Bayesian search with uncertainty over feature relevance."""
import math

import numpy as np
from scipy.spatial.distance import cdist
from scipy.special import ndtri, stdtr


# Bound both the candidate set and the work spent on its features.
MAX_ROWS = 16384
MAX_FEATURES = 128
MAX_ENTRIES = 262144

# Prior samples are inexpensive on the observed data. Only a small
# posterior quadrature is evaluated against the pending configurations.
N_PRIOR = 128
N_PREDICT = 8
PRIOR_DF = 4.0


def _midranks(x):
    _, inverse, counts = np.unique(x, return_inverse=True, return_counts=True)
    probabilities = (np.cumsum(counts) - 0.5 * counts) / len(x)
    return probabilities[inverse.reshape(-1)]


def _covariance(squared_distance):
    """Matern 5/2 correlation."""
    r = np.sqrt(5.0 * squared_distance)
    return (1.0 + r + r * r / 3.0) * np.exp(-r)


def _whiten(lower, rhs):
    """In-place forward substitution, supporting batches of small systems."""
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
    """Fit a finite prior over correlation lengths and observation noise."""
    n, d = x.shape
    h = N_PRIOR

    # Length is expressed relative to the RMS distance between two
    # configurations. The prior covers local and broad correlations.
    length = 0.25 * 8.0 ** ((np.arange(h) + 0.5) / h)

    # Vary the degree of anisotropy without changing the overall distance
    # scale. Small spreads give nearly equal relevance to every feature.
    log_weights = rng.standard_normal((h, d))
    log_weights *= rng.uniform(0.0, 3.0, size=(h, 1))
    log_weights -= log_weights.max(axis=1, keepdims=True)
    weights = np.exp(log_weights)
    normalizer = np.einsum("hd,d->h", weights, pair_variance)
    weights /= (normalizer * length ** 2)[:, None]

    # A positive nugget permits rough scores and repeated configurations.
    noise = np.exp(rng.uniform(math.log(0.001), math.log(0.1), size=h))
    differences = (x[:, None, :] - x[None, :, :]) ** 2
    distances = np.einsum(
        "hd,ijd->hij", weights, differences, optimize=False
    )
    covariance = _covariance(distances)
    diag = np.arange(n)
    covariance[:, diag, diag] += noise[:, None]
    lower = np.linalg.cholesky(covariance)

    rhs = np.broadcast_to(target[None, :, None], (h, n, 1)).copy()
    white = _whiten(lower, rhs)[:, :, 0]
    energy = np.einsum("hi,hi->h", white, white)
    df = PRIOR_DF + n

    # Integrate out the common variance with an inverse-gamma prior.
    # All-equal outcomes carry no ordinal evidence about feature relevance.
    if np.ptp(target) == 0.0:
        mass = np.ones(h)
    else:
        log_mass = -np.log(np.diagonal(lower, axis1=1, axis2=2)).sum(axis=1)
        log_mass -= 0.5 * df * np.log1p(energy / PRIOR_DF)
        mass = np.exp(log_mass - log_mass.max())

    # Stratified posterior integration in increasing length-scale order.
    cumulative = np.cumsum(mass)
    points = cumulative[-1] * (np.arange(N_PREDICT) + 0.5) / N_PREDICT
    chosen = np.searchsorted(cumulative, points)
    chosen, multiplicity = np.unique(chosen, return_counts=True)
    scales = (PRIOR_DF + energy) / df
    return weights, lower, white, scales, chosen, multiplicity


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

    # Uniform subsampling bounds work for unusually large search spaces.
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

    # Preserve geometric spacing while reducing sensitivity to skewed
    # feature distributions. Equal feature values remain equal.
    for j in range(x.shape[1]):
        x[:, j] = 0.5 * (x[:, j] + _midranks(x[:, j]))
    pair_variance = 2.0 * np.var(x, axis=0)
    train = x[:n]
    candidates = x[n:]

    # Midranks make the search invariant to monotone score transformations.
    target = ndtri(_midranks(y))
    target -= target.mean()
    best = float(target.max())

    weights, lower, white, scales, chosen, multiplicity = _posterior(
        train, pair_variance, target, rng
    )
    df = PRIOR_DF + n
    log_constant = (
        math.lgamma(0.5 * (df + 1.0))
        - math.lgamma(0.5 * df)
        - 0.5 * math.log(df * math.pi)
    )

    acquisition = np.zeros(count)
    duplicate = None
    for h, copies in zip(chosen, multiplicity):
        metric = np.sqrt(weights[h])
        distances = cdist(
            train * metric, candidates * metric, metric="sqeuclidean"
        )
        if duplicate is None:
            duplicate = np.min(distances, axis=0) == 0.0

        cross = _covariance(distances)
        del distances
        projected = _whiten(lower[h], cross)
        mean = np.einsum("i,ij->j", white[h], projected, optimize=False)
        variance = 1.0 - np.einsum(
            "ij,ij->j", projected, projected, optimize=False
        )
        scale = np.sqrt(scales[h] * np.maximum(variance, 1e-12))
        acquisition += copies * _expected_improvement(
            mean - best, scale, df, log_constant
        )
        del projected, cross

    if not np.all(duplicate):
        acquisition[duplicate] = -np.inf

    # Randomize numerically indistinguishable choices reproducibly.
    maximum = np.max(acquisition)
    ties = np.flatnonzero(acquisition >= maximum - 1e-12)
    return int(rows[ties[rng.integers(len(ties))]])
