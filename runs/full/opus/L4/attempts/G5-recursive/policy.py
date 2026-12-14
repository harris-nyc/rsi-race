"""Generation 5 candidate search policy.

Gaussian-process expected improvement on rank-transformed scores, with ARD lengthscales,
fitted in quantile-warped (empirical-CDF) input coordinates (all unchanged from the promoted
G4 policy). The one change is in the candidate set the acquisition may choose from.

Failure addressed: plain EI keeps spending picks on candidates whose closest evaluated
configuration, in the GP's own metric, scored poorly. These are far corners where the posterior
variance is near the prior and the posterior mean is mediocre. In the lowest dev trace, 4 of
25 picks went to such corners, next to configurations already scored at the bottom of the
task. Another 6 went to box edges. The good region was refined only in the last 4 trials. Two
earlier revisions attacked this symptom through the GP hyperparameters, and neither was
promoted.

Mechanism (one change): EI is maximized only over the candidates whose nearest observed
configuration is one of the top q = ceil(sqrt(k)) observed configurations. Nearest is measured
in lengthscale-scaled warped coordinates, the GP's own metric. Ties at the q-th score are
included. This region is the union of the Voronoi cells of the best points. It is stateless
and scale-free, and it shrinks with evidence: the covered share is about q/k, roughly 60% at
k=5 and about 20% near k=29. When a new pick scores well it joins the top set and opens its
own cell, so the search can still travel. The rule is a no-op whenever the EI argmax already
lies in a good cell. If the region is empty or degenerate, the previous global EI is used.

Cost: one extra argmin over the (m, k) distance matrix that is already computed for the
cross-covariance. Deterministic given the seed.
"""
import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm, rankdata
from scipy.linalg import cho_solve, solve_triangular

SQ5 = 5.0 ** 0.5
ARD_MAX_DIM = 25          # above this, use one shared lengthscale (keeps the fit cheap)
MAXFUN = 800              # cap on objective evaluations in the hyperparameter fit
NOISE_MU = np.log(1e-2)   # weak prior: small noise on unit-variance rank targets
NOISE_SD = 2.0
SF_SD = 1.0               # signal variance prior centred on 1 (targets are standardized)
ROUND_DEC = 9             # merge float-noise duplicates before ranking (features lie in [0,1])


def _sqdist(A, B):
    d2 = (A * A).sum(1)[:, None] + (B * B).sum(1)[None, :] - 2.0 * (A @ B.T)
    return np.maximum(d2, 0.0)


def _matern(d2, sf2):
    d2 = np.maximum(d2, 0.0)
    r = np.sqrt(d2)
    return sf2 * (1.0 + SQ5 * r + (5.0 / 3.0) * d2) * np.exp(-SQ5 * r)


def _transform_y(y):
    n = len(y)
    r = rankdata(y, method="average")
    z = norm.ppf((r - 0.5) / n)
    s = float(np.std(z))
    if not np.isfinite(s) or s < 1e-12:
        return None
    return (z - z.mean()) / s


def _unpack(theta, p, ard):
    if ard:
        lls = np.asarray(theta[:p], dtype=float)
    else:
        lls = np.full(p, float(theta[0]))
    return lls, float(theta[-2]), float(theta[-1])


def _neg_log_post(theta, X, z, ard, ls_mu, ls_sd):
    p = X.shape[1]
    lls, lsf2, lnoise = _unpack(theta, p, ard)
    n = len(z)
    A = X / np.exp(lls)
    K = _matern(_sqdist(A, A), np.exp(lsf2))
    K[np.diag_indices(n)] += np.exp(lnoise) + 1e-8
    try:
        L = np.linalg.cholesky(K)
    except np.linalg.LinAlgError:
        return 1e10
    alpha = cho_solve((L, True), z)
    val = 0.5 * float(z @ alpha) + float(np.log(np.diag(L)).sum())
    pls = np.asarray(theta[:p] if ard else theta[:1], dtype=float)
    val += 0.5 * float((((pls - ls_mu) / ls_sd) ** 2).sum())
    val += 0.5 * (lsf2 / SF_SD) ** 2 + 0.5 * ((lnoise - NOISE_MU) / NOISE_SD) ** 2
    if not np.isfinite(val):
        return 1e10
    return val


def _fit(X, z):
    p = X.shape[1]
    ls_mu = 2.0 ** 0.5 + 0.5 * np.log(p)
    ls_sd = 3.0 ** 0.5
    best_v, best_th = None, None
    for l in np.log([0.05, 0.1, 0.2, 0.35, 0.6, 1.0, 1.7, 3.0, 5.0, 10.0]):
        for ln in np.log([1e-4, 1e-2, 1e-1]):
            th = np.array([l, 0.0, ln])
            v = _neg_log_post(th, X, z, False, ls_mu, ls_sd)
            if best_v is None or v < best_v:
                best_v, best_th = v, th
    ard = 1 < p <= ARD_MAX_DIM
    tail = [(np.log(0.05), np.log(20.0)), (np.log(1e-6), np.log(1.0))]
    lo_ls, hi_ls = np.log(0.01), np.log(100.0)
    if ard:
        x0 = np.concatenate([np.full(p, best_th[0]), best_th[1:]])
        bounds = [(lo_ls, hi_ls)] * p + tail
    else:
        x0 = best_th.copy()
        bounds = [(lo_ls, hi_ls)] + tail
    theta = x0
    try:
        f0 = _neg_log_post(x0, X, z, ard, ls_mu, ls_sd)
        res = minimize(_neg_log_post, x0, args=(X, z, ard, ls_mu, ls_sd),
                       method="L-BFGS-B", bounds=bounds,
                       options={"maxfun": MAXFUN, "maxiter": 60})
        if np.all(np.isfinite(res.x)) and np.isfinite(res.fun) and res.fun <= f0 + 1e-9:
            theta = res.x
    except Exception:
        theta = x0
    return _unpack(theta, p, ard)


def _pick(score, jitter):
    # Highest score; exact ties broken by seeded jitter.
    return int(np.lexsort((jitter, score))[-1])


def _linear_scale(Xo, Xp):
    lo = np.minimum(Xo.min(0), Xp.min(0))
    hi = np.maximum(Xo.max(0), Xp.max(0))
    rg = hi - lo
    keep = rg > 1e-12
    if not np.any(keep):
        return None
    return (Xo[:, keep] - lo[keep]) / rg[keep], (Xp[:, keep] - lo[keep]) / rg[keep]


def _quantile_warp(Xo, Xp):
    """Empirical-CDF warp of each column over the whole table, rescaled to [0, 1]."""
    k = Xo.shape[0]
    Z = np.round(np.vstack([Xo, Xp]), ROUND_DEC)
    N, d = Z.shape
    W = np.empty((N, d), dtype=float)
    for j in range(d):
        W[:, j] = rankdata(Z[:, j], method="average")
    lo = W.min(0)
    rg = W.max(0) - lo
    keep = rg > 1e-9          # distinct value groups differ in average rank by >= 1
    if not np.any(keep):
        return None
    W = (W[:, keep] - lo[keep]) / rg[keep]
    if not np.all(np.isfinite(W)):
        return None
    return W[:k], W[k:]


def _scaled_inputs(Xo, Xp):
    try:
        out = _quantile_warp(Xo, Xp)
        if out is not None:
            return out
    except Exception:
        pass
    return _linear_scale(Xo, Xp)


def _region_mask(D2, y):
    """Candidates whose nearest observed config (GP metric) is among the top ceil(sqrt(k)).

    Returns a boolean mask over pending rows, or None when the rule should not apply.
    """
    try:
        k = len(y)
        if k < 2 or D2.ndim != 2 or D2.shape[1] != k or D2.shape[0] < 1:
            return None
        if not np.all(np.isfinite(y)):
            return None
        q = int(np.ceil(np.sqrt(k)))
        q = min(max(q, 1), k)
        thr = float(np.sort(y)[::-1][q - 1])
        good = y >= thr                       # ties at the threshold are included
        if np.all(good):
            return None
        D = np.where(np.isfinite(D2), D2, np.inf)
        nn = np.argmin(D, axis=1)
        mask = good[nn]
        if not np.any(mask):
            return None
        return mask
    except Exception:
        return None


def _gp_ei(Xo, y, Xp, jitter):
    sc = _scaled_inputs(Xo, Xp)
    if sc is None:
        return None
    Xo_, Xp_ = sc
    z = _transform_y(y)
    if z is None:
        # All observed scores tied: fill space instead of guessing.
        dmin = _sqdist(Xp_, Xo_).min(1)
        return _pick(dmin, jitter)
    lls, lsf2, lnoise = _fit(Xo_, z)
    ls, sf2, noise = np.exp(lls), np.exp(lsf2), np.exp(lnoise)
    A = Xo_ / ls
    B = Xp_ / ls
    n = len(z)
    K = _matern(_sqdist(A, A), sf2)
    K[np.diag_indices(n)] += noise + 1e-8
    L = np.linalg.cholesky(K)
    alpha = cho_solve((L, True), z)
    D2 = _sqdist(B, A)
    Ks = _matern(D2, sf2)
    mu = Ks @ alpha
    v = solve_triangular(L, Ks.T, lower=True)
    var = np.maximum(sf2 - (v * v).sum(0), 1e-12)
    s = np.sqrt(var)
    g = (mu - z.max()) / s
    ei = s * (g * norm.cdf(g) + norm.pdf(g))

    mask = _region_mask(D2, y)
    if mask is not None and mask.shape[0] == len(ei):
        try:
            ei_m = ei[mask]
            if np.all(np.isfinite(ei_m)) and float(np.max(ei_m)) > 0.0:
                return _pick(np.where(mask, ei, -np.inf), jitter)
            ucb = mu + 2.0 * s
            ucb = np.where(np.isfinite(ucb), ucb, -1e300)
            return _pick(np.where(mask, ucb, -np.inf), jitter)
        except Exception:
            pass  # fall through to the promoted global rule

    if not np.all(np.isfinite(ei)) or float(np.max(ei)) <= 0.0:
        ucb = mu + 2.0 * s
        ucb = np.where(np.isfinite(ucb), ucb, -1e300)
        return _pick(ucb, jitter)
    return _pick(ei, jitter)


def _fallback(Xo, y, Xp, jitter):
    try:
        yy = np.where(np.isfinite(y), y, -1e300)
        pred = yy[np.argmin(_sqdist(Xp, Xo), axis=1)]
        return _pick(pred, jitter)
    except Exception:
        return int(np.argmax(jitter))


def suggest(X_observed, y_observed, X_pending, seed):
    rng = np.random.default_rng(seed)
    Xp = np.asarray(X_pending, dtype=float)
    m = len(Xp)
    jitter = rng.random(m)
    if m <= 1:
        return 0
    try:
        Xo = np.asarray(X_observed, dtype=float)
        y = np.asarray(y_observed, dtype=float).ravel()
        if Xp.ndim == 1:
            Xp = Xp.reshape(m, -1)
        if Xo.ndim == 1:
            Xo = Xo.reshape(len(y), -1)
        fin = np.isfinite(y)
        if not np.all(fin):
            y = np.where(fin, y, (y[fin].min() if np.any(fin) else 0.0))
        Xo = np.nan_to_num(Xo)
        Xp = np.nan_to_num(Xp)
    except Exception:
        return int(np.argmax(jitter))
    try:
        idx = _gp_ei(Xo, y, Xp, jitter)
        if idx is not None and 0 <= idx < m:
            return int(idx)
    except Exception:
        pass
    idx = _fallback(Xo, y, Xp, jitter)
    if 0 <= idx < m:
        return int(idx)
    return int(np.argmax(jitter))
