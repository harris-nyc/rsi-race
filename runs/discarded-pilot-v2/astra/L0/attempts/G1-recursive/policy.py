"""Bayesian optimization with uncertainty about feature relevance."""

import numpy as np
from scipy.special import ndtr, ndtri


# Prior probability is split equally between a joint response and
# responses dominated by one coordinate.
AXIS_SHARE = 0.75
NOISE = 0.04
MAX_AXES = 32
WORK_LIMIT = 6000000


def _targets(y):
    """Normal scores with identical midranks for tied observations."""
    lower = (y[:, None] > y[None, :]).sum(axis=1)
    equal = (y[:, None] == y[None, :]).sum(axis=1)
    q = (lower + 0.5 * equal) / len(y)
    return ndtri(q)


def _kernels(a, b, axes, effective_dim):
    """Joint Matern 5/2 covariance and axis-dominant alternatives."""
    aa = np.einsum("ij,ij->i", a, a)
    bb = np.einsum("ij,ij->i", b, b)
    dist2 = aa[:, None] + bb[None, :]
    dist2 -= 2.0 * np.einsum("ij,kj->ik", a, b)
    np.maximum(dist2, 0.0, out=dist2)

    # A length scale of one third of a coordinate's range.
    # For the joint kernel use the corresponding RMS displacement.
    r = np.empty((len(axes) + 1, len(a), len(b)), dtype=float)
    r[0] = np.sqrt((45.0 / effective_dim) * dist2)
    if len(axes):
        r[1:] = a[:, axes].T[:, :, None] - b[:, axes].T[:, None, :]
        np.abs(r[1:], out=r[1:])
        r[1:] *= np.sqrt(45.0)

    cov = (1.0 + r + r * r / 3.0) * np.exp(-r)
    # Retain joint variation even under a dominant-axis hypothesis.
    cov[1:] *= AXIS_SHARE
    cov[1:] += (1.0 - AXIS_SHARE) * cov[0]
    return cov, dist2


def _inverse_cholesky(chol):
    """Batched forward substitution for small triangular factors."""
    n = chol.shape[1]
    inv = np.broadcast_to(np.eye(n), chol.shape).copy()
    for i in range(n):
        if i:
            inv[:, i, :] -= np.einsum(
                "bi,bij->bj", chol[:, i, :i], inv[:, :i, :]
            )
        inv[:, i, :] /= chol[:, i, i, None]
    return inv


def _fit(x, z, axes, effective_dim):
    cov, _ = _kernels(x, x, axes, effective_dim)
    diag = np.arange(len(x))
    cov[:, diag, diag] = 1.0 + NOISE
    chol = np.linalg.cholesky(cov)
    white = _inverse_cholesky(chol)
    target = np.einsum("bij,j->bi", white, z)

    # Integrate over relevance hypotheses instead of fitting a separate
    # continuous length scale for every feature from very few scores.
    logw = np.zeros(len(cov))
    if len(axes):
        logw[1:] = -np.log(float(len(axes)))
    if np.ptp(z) > 0.0:
        logw -= 0.5 * np.einsum("bi,bi->b", target, target)
        logw -= np.log(np.diagonal(chol, axis1=1, axis2=2)).sum(axis=1)
    # With no response variation, retain the prior over hypotheses.
    weight = np.exp(logw - logw.max())
    weight /= weight.sum()
    return white, target, weight


def _acquisition(a, x, axes, effective_dim, white, target, weight, best):
    cross, dist2 = _kernels(a, x, axes, effective_dim)
    projected = np.einsum("bnk,bjk->bnj", cross, white)
    mean = np.einsum("bnj,bj->bn", projected, target)
    var = 1.0 - np.einsum("bnj,bnj->bn", projected, projected)
    sd = np.sqrt(np.maximum(var, 1e-14))
    delta = mean - best
    t = delta / sd
    ei = delta * ndtr(t) + sd * np.exp(-0.5 * t * t) / np.sqrt(2.0 * np.pi)
    np.maximum(ei, 0.0, out=ei)
    utility = np.einsum("b,bn->n", weight, ei)
    repeated = dist2.min(axis=1) <= 1e-13
    return utility, repeated


def suggest(X_observed, y_observed, X_pending, seed) -> int:
    m = len(X_pending)
    if m == 1:
        return 0

    rng = np.random.default_rng(int(seed) % (1 << 64))
    x = np.asarray(X_observed, dtype=float)
    y = np.asarray(y_observed, dtype=float).reshape(-1)
    k, d = x.shape

    # Bound candidate work for unusually large pools and feature counts.
    limit = max(1, min(50000, WORK_LIMIT // (k * (d + 1))))
    indices = None
    if m > limit:
        indices = rng.choice(m, size=limit, replace=False)
        pending = np.asarray(X_pending[indices], dtype=float)
    else:
        pending = np.asarray(X_pending, dtype=float)

    pool = np.concatenate((x, pending), axis=0)
    active = np.flatnonzero(np.ptp(pool, axis=0) > 0.0)
    if not len(active):
        return int(rng.integers(m))

    # A uniform coordinate contributes one effective dimension.
    # Sparse indicators and almost constant coordinates contribute less.
    variance = np.var(pool, axis=0)
    effective_dim = max(1.0, float(np.minimum(12.0 * variance, 1.0).sum()))
    del pool

    if len(active) > MAX_AXES:
        axes = np.sort(rng.choice(active, size=MAX_AXES, replace=False))
    elif len(active) == 1 and effective_dim == 1.0:
        # In one dimension the two covariance hypotheses coincide.
        axes = np.empty(0, dtype=int)
    else:
        axes = active

    z = _targets(y)
    white, target, weight = _fit(x, z, axes, effective_dim)
    best = float(z.max())

    n = len(pending)
    utility = np.empty(n)
    repeated = np.empty(n, dtype=bool)
    batch = max(1, 262144 // ((len(axes) + 1) * k))
    for start in range(0, n, batch):
        stop = min(start + batch, n)
        utility[start:stop], repeated[start:stop] = _acquisition(
            pending[start:stop], x, axes, effective_dim,
            white, target, weight, best
        )

    if not repeated.all():
        utility[repeated] = -np.inf

    ties = np.flatnonzero(utility == utility.max())
    chosen = int(ties[int(rng.integers(len(ties)))])
    return chosen if indices is None else int(indices[chosen])
