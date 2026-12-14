"""Generation 5 search policy: GP expected improvement plus probing of zero-information columns.

Kept from G2-G4:
  * Matern-5/2 ARD GP on normal-quantile rank-transformed scores, with log-space EI.
  * Empirical-CDF warp of every input column over the whole candidate table.
  * EI integrated over a Laplace approximation of the hyperparameter posterior.
  * Maximin choice when all observed scores are equal.
  * Nearest-neighbour and random fallbacks.

Failure addressed (G5): stalls when a column has never varied among the evaluated configurations.
  * In D03, the incumbent is flat for trials 1-15, averaged over starts.
  * In the trace, two binary columns are 0 in all 5 initial points and in trials 1-15.
  * The stall ends right after those columns are flipped (trials 16-18).
  * For such a column the likelihood carries no information. Its lengthscale is pure prior, so
    the GP shrinks predictions for the other level toward the mean.
  * Myopic EI keeps refining the explored slice, which here is a step-like plateau.

Change (one component: coverage of zero-information columns):
  * A column is "zero-information" if it is constant over the observed points but takes other
    values among the pending candidates.
  * Let q be the fraction of pending rows that differ in that column, and R the remaining trials.
  * When q * R >= 1, i.e. random search over the rest of the budget would expect at least one
    visit, the choice is restricted to rows that differ there.
  * If several columns qualify, the one with the largest q wins.
  * The pick inside the slice is still the integrated-EI maximiser, so the probe is the model's
    best guess in the unexplored slice.
  * One probe makes that column vary among the observed points, so it never triggers twice.
    Total probes are at most the number of such columns.
  * If no column qualifies, the decision is identical to G4: the same code path and the same
    random-number use.
"""
import math

import numpy as np
from scipy.linalg import cho_solve, solve_triangular
from scipy.optimize import minimize
from scipy.special import ndtr, ndtri

SQ5 = math.sqrt(5.0)
LOG_SQRT_2PI = 0.5 * math.log(2.0 * math.pi)
LS_SCALE = 0.4            # prior lengthscale centre = LS_SCALE * sqrt(active dims)
LS_PRIOR_SD = 1.0         # log-space prior sd for each lengthscale
NOISE_PRIOR_MU = math.log(1e-3)   # lookups are near-deterministic
NOISE_PRIOR_SD = 1.5
LOG_LS_BOUNDS = (math.log(1e-2), math.log(1e2))
LOG_NOISE_BOUNDS = (math.log(1e-6), 0.0)
JITTER = 1e-8
MAXITER = 80
ROUND_DECIMALS = 9        # merge float noise before ranking (columns live in [0, 1])
N_HP_SAMPLES = 10         # max Laplace draws in addition to the MAP
WORK_BUDGET = 2.0e8       # ~flops allowed for all posterior passes in one decision
FD_STEP = 1e-3            # log-space step for the finite-difference Hessian
TOTAL_EVALS = 30          # fixed episode: 5 initial configurations + 25 suggestions


def _clean_y(y):
    y = np.asarray(y, dtype=float).ravel().copy()
    fin = np.isfinite(y)
    if not fin.any():
        return np.zeros_like(y)
    y[~fin] = y[fin].min() - 1.0
    return y


def _sqdist(A, B):
    d2 = (A * A).sum(1)[:, None] + (B * B).sum(1)[None, :] - 2.0 * A @ B.T
    return np.maximum(d2, 0.0)


def _masked_argmax(v, allowed):
    v = np.asarray(v, dtype=float)
    if allowed is not None:
        v = np.where(allowed, v, -np.inf)
    return int(np.argmax(v))


def _nn_fallback(Xo, y, Xp, tie, allowed=None):
    pred = y[np.argmin(_sqdist(Xp, Xo), axis=1)] + tie
    return _masked_argmax(pred, allowed)


def _probe_mask(Xo, Xp):
    """Boolean mask of pending rows that differ in the best zero-information column, or None."""
    k = Xo.shape[0]
    if k < 1 or Xp.shape[0] < 1:
        return None
    remaining = max(TOTAL_EVALS - k, 1)
    Ro = np.round(Xo, ROUND_DECIMALS)
    Rp = np.round(Xp, ROUND_DECIMALS)
    const = np.all(Ro == Ro[0:1, :], axis=0)
    if not const.any():
        return None
    best_j, best_q = -1, 0.0
    for j in np.flatnonzero(const):
        diff = Rp[:, j] != Ro[0, j]
        q = float(diff.mean())
        if q * remaining >= 1.0 and q > best_q + 1e-12:
            best_q, best_j = q, int(j)
    if best_j < 0:
        return None
    mask = Rp[:, best_j] != Ro[0, best_j]
    if not mask.any() or mask.all():
        return None
    return mask


def _warp_columns(X):
    """Empirical-CDF (mid-rank) warp of each column, rescaled to [0, 1]."""
    N, d = X.shape
    W = np.zeros((N, d), dtype=float)
    for j in range(d):
        col = np.round(X[:, j], ROUND_DECIMALS)
        u, inv, cnt = np.unique(col, return_inverse=True, return_counts=True)
        if u.shape[0] < 2:
            continue
        inv = np.asarray(inv).ravel()
        cnt = cnt.astype(float)
        mid = np.cumsum(cnt) - 0.5 * cnt
        span = mid[-1] - mid[0]
        if not span > 0.0:
            continue
        W[:, j] = ((mid - mid[0]) / span)[inv]
    return W


def _copula(y):
    k = y.shape[0]
    order = np.argsort(y, kind="mergesort")
    ranks = np.empty(k)
    ranks[order] = np.arange(1, k + 1, dtype=float)
    _, inv = np.unique(y, return_inverse=True)
    inv = np.asarray(inv).ravel()
    sums = np.bincount(inv, weights=ranks)
    cnts = np.bincount(inv)
    r = (sums / cnts)[inv]
    z = ndtri((r - 0.5) / k)
    s = z.std()
    if not np.isfinite(s) or s <= 0:
        raise ValueError("degenerate transform")
    return (z - z.mean()) / s


def _matern(R2):
    R = np.sqrt(np.maximum(R2, 0.0))
    E = np.exp(-SQ5 * R)
    return (1.0 + SQ5 * R + (5.0 / 3.0) * R * R) * E, R, E


def _nlp(p, D, z, mu_ls):
    d = D.shape[0]
    k = z.shape[0]
    th = p[:d]
    ph = p[d]
    inv_ls2 = np.exp(-2.0 * th)
    sn2 = math.exp(ph)
    R2 = np.tensordot(inv_ls2, D, axes=1)
    K, R, E = _matern(R2)
    K[np.diag_indices(k)] += sn2 + JITTER
    try:
        L = np.linalg.cholesky(K)
    except np.linalg.LinAlgError:
        return 1e10, np.zeros_like(p)
    alpha = cho_solve((L, True), z)
    Kinv = cho_solve((L, True), np.eye(k))
    nll = 0.5 * float(z @ alpha) + float(np.log(np.diag(L)).sum())
    W = Kinv - np.outer(alpha, alpha)
    G = (5.0 / 3.0) * (1.0 + SQ5 * R) * E
    g_th = 0.5 * np.tensordot(D, W * G, axes=([1, 2], [0, 1])) * inv_ls2
    g_ph = 0.5 * sn2 * float(np.trace(W))
    dt = (th - mu_ls) / LS_PRIOR_SD
    dn = (ph - NOISE_PRIOR_MU) / NOISE_PRIOR_SD
    f = nll + 0.5 * float(dt @ dt) + 0.5 * dn * dn
    g = np.empty_like(p)
    g[:d] = g_th + dt / LS_PRIOR_SD
    g[d] = g_ph + dn / NOISE_PRIOR_SD
    if not np.isfinite(f) or not np.all(np.isfinite(g)):
        return 1e10, np.zeros_like(p)
    return f, g


def _bounds(d):
    bounds = [LOG_LS_BOUNDS] * d + [LOG_NOISE_BOUNDS]
    lo = np.array([b[0] for b in bounds])
    hi = np.array([b[1] for b in bounds])
    return bounds, lo, hi


def _fit(D, z, d):
    mu_ls = math.log(LS_SCALE * math.sqrt(d))
    bounds, lo, hi = _bounds(d)
    best_p, best_f = None, np.inf
    for off in (-1.5, -0.75, 0.0, 0.75, 1.5):
        for ph in (math.log(1e-4), NOISE_PRIOR_MU, math.log(1e-2)):
            p = np.clip(np.r_[np.full(d, mu_ls + off), ph], lo, hi)
            f, _ = _nlp(p, D, z, mu_ls)
            if f < best_f:
                best_f, best_p = f, p
    if best_p is None:
        raise ValueError("no valid start")
    starts = [best_p.copy(), np.clip(np.r_[np.full(d, mu_ls), NOISE_PRIOR_MU], lo, hi)]
    for p0 in starts:
        try:
            res = minimize(_nlp, p0, args=(D, z, mu_ls), jac=True, method="L-BFGS-B",
                           bounds=bounds, options={"maxiter": MAXITER})
            x = np.clip(np.asarray(res.x, dtype=float), lo, hi)
            if np.all(np.isfinite(x)):
                f, _ = _nlp(x, D, z, mu_ls)
                if f < best_f:
                    best_f, best_p = f, x
        except Exception:
            pass
    return best_p


def _laplace_samples(p, D, z, d, n, rng):
    """Draw n hyperparameter vectors from a prior-bounded Laplace approximation at p."""
    mu_ls = math.log(LS_SCALE * math.sqrt(d))
    _, lo, hi = _bounds(d)
    q = p.shape[0]
    H = np.empty((q, q))
    for i in range(q):
        e = np.zeros(q)
        e[i] = FD_STEP
        fp, gp = _nlp(p + e, D, z, mu_ls)
        fm, gm = _nlp(p - e, D, z, mu_ls)
        if not (fp < 1e10 and fm < 1e10):
            raise ValueError("hessian evaluation failed")
        H[:, i] = (gp - gm) / (2.0 * FD_STEP)
    H = 0.5 * (H + H.T)
    if not np.all(np.isfinite(H)):
        raise ValueError("non-finite hessian")
    prec = np.r_[np.full(d, LS_PRIOR_SD ** -2), NOISE_PRIOR_SD ** -2]
    w, V = np.linalg.eigh(H - np.diag(prec))
    if not np.all(np.isfinite(w)):
        raise ValueError("non-finite eigenvalues")
    w = np.maximum(w, 0.0)
    Hp = (V * w) @ V.T + np.diag(prec)
    Lh = np.linalg.cholesky(0.5 * (Hp + Hp.T))
    eps = rng.standard_normal((n, q))
    delta = solve_triangular(Lh, eps.T, lower=True, trans="T").T
    S = np.clip(p[None, :] + delta, lo, hi)
    return [S[i] for i in range(n) if np.all(np.isfinite(S[i]))]


def _posterior(p, D, Xo, Xp, z):
    d = Xo.shape[1]
    k = z.shape[0]
    ls = np.exp(p[:d])
    sn2 = math.exp(p[d])
    K, _, _ = _matern(np.tensordot(np.exp(-2.0 * p[:d]), D, axes=1))
    K[np.diag_indices(k)] += sn2 + JITTER
    L = np.linalg.cholesky(K)
    alpha = cho_solve((L, True), z)
    A = Xo / ls
    B = Xp / ls
    Ks, _, _ = _matern(_sqdist(B, A))
    mu = Ks @ alpha
    V = solve_triangular(L, Ks.T, lower=True)
    var = 1.0 - (V * V).sum(0)
    sd = np.sqrt(np.maximum(var, 1e-10))
    return mu, sd


def _log_ei(mu, sd, best):
    u = (mu - best) / sd
    out = np.empty_like(u)
    hi = u > -5.0
    uh = u[hi]
    val = uh * ndtr(uh) + np.exp(-0.5 * uh * uh - LOG_SQRT_2PI)
    out[hi] = np.log(np.maximum(val, 1e-300))
    ul = u[~hi]
    out[~hi] = -0.5 * ul * ul - LOG_SQRT_2PI - 2.0 * np.log(-ul)
    return out + np.log(sd)


def _gp_choice(Xo, y, Xp, tie, rng, allowed=None):
    span = np.maximum(Xo.max(0), Xp.max(0)) - np.minimum(Xo.min(0), Xp.min(0))
    act = span > 1e-12
    if not act.any():
        return _masked_argmax(tie, allowed)
    Xo = Xo[:, act]
    Xp = Xp[:, act]
    d = Xo.shape[1]
    if np.ptp(y) <= 0.0:
        # No ranking information yet: fill space (in warped coordinates).
        return _masked_argmax(_sqdist(Xp, Xo).min(1) + tie, allowed)
    z = _copula(y)
    D = np.ascontiguousarray(np.moveaxis((Xo[:, None, :] - Xo[None, :, :]) ** 2, 2, 0))
    p = _fit(D, z, d)
    mu, sd = _posterior(p, D, Xo, Xp, z)
    best = float(z.max())
    base = _log_ei(mu, sd, best)
    logs = [base]
    k = z.shape[0]
    m = Xp.shape[0]
    unit = float(m) * float(k) * float(k + d + 10)
    n_extra = min(N_HP_SAMPLES, int(WORK_BUDGET // max(unit, 1.0)) - 1)
    if n_extra >= 1:
        try:
            samples = _laplace_samples(p, D, z, d, n_extra, rng)
        except Exception:
            samples = []
        for ps in samples:
            try:
                mu_s, sd_s = _posterior(ps, D, Xo, Xp, z)
                la = _log_ei(mu_s, sd_s, best)
                if np.all(np.isfinite(la)):
                    logs.append(la)
            except Exception:
                pass
    if len(logs) == 1:
        acq = base
    else:
        Lm = np.vstack(logs)
        mx = Lm.max(0)
        acq = mx + np.log(np.exp(Lm - mx[None, :]).mean(0))
        if not np.all(np.isfinite(acq)):
            acq = base
    acq = acq + tie
    idx = _masked_argmax(acq, allowed)
    if not np.isfinite(acq[idx]):
        raise ValueError("non-finite acquisition")
    if allowed is not None and not allowed[idx]:
        raise ValueError("masked choice")
    return idx


def suggest(X_observed, y_observed, X_pending, seed):
    rng = np.random.default_rng(seed)
    Xp = np.asarray(X_pending, dtype=float)
    if Xp.ndim == 1:
        Xp = Xp[:, None]
    m = Xp.shape[0]
    if m <= 1:
        return 0
    tie = 1e-9 * rng.random(m)
    Xp = np.nan_to_num(Xp, nan=0.5, posinf=1.0, neginf=0.0)
    Xo = np.asarray(X_observed, dtype=float)
    if Xo.ndim == 1:
        Xo = Xo[:, None]
    Xo = np.nan_to_num(Xo, nan=0.5, posinf=1.0, neginf=0.0)
    y = _clean_y(y_observed)
    try:
        allowed = _probe_mask(Xo, Xp) if Xo.shape[1] == Xp.shape[1] else None
    except Exception:
        allowed = None
    try:
        k = Xo.shape[0]
        Z = _warp_columns(np.vstack([Xo, Xp]))
        idx = _gp_choice(Z[:k], y, Z[k:], tie, rng, allowed)
        if 0 <= idx < m:
            return idx
    except Exception:
        pass
    try:
        idx = _gp_choice(Xo, y, Xp, tie, rng, allowed)
        if 0 <= idx < m:
            return idx
    except Exception:
        pass
    try:
        idx = _nn_fallback(Xo, y, Xp, tie, allowed)
        if 0 <= idx < m:
            return idx
    except Exception:
        pass
    if allowed is not None:
        pool = np.flatnonzero(allowed)
        if pool.size > 0:
            return int(pool[int(rng.integers(pool.size))])
    return int(rng.integers(m))
