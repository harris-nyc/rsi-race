"""Generation 4 search policy: GP expected improvement on rank-transformed scores and
quantile-warped inputs, with a linear trend whose per-column weights are fitted
independently of the stationary kernel's lengthscales.

Change from G3. Kernel:

    k(x, x') = SE_ARD(x, x') + s * sum_j w_j (x_j - c_j)(x'_j - c_j),   w = softmax(beta)

  G3 used w = softmax(1 / l^2), which ties the trend weights to the SE lengthscales.
  That coupling has two defects:
  * The softmax over 1/l^2 is extremely sharp. Lengthscales of 0.36 and 1.0 give a weight
    ratio of about e^6.7. In practice the trend sits on a single column: whichever column
    the SE part finds wiggliest, which is often not the one with a monotone effect.
  * The only way the marginal likelihood can give a column trend weight is to shrink that
    column's SE lengthscale. A shorter lengthscale makes the stationary part wiggly on that
    column, which raises posterior variance between observations. EI then keeps probing
    interior plateau regions that the trend alone would already have ruled out.

  G4 gives the trend its own allocation logits beta_j. They have a N(0, 1.5^2) prior, so
  the weights start uniform (1/d each) and move only as far as the marginal likelihood
  pays for. Lengthscales now describe smoothness only.
  * Total trend amplitude s is unchanged, so the trend's prior variance stays bounded
    independently of d.
  * When all scores are tied, s is set to its lower bound and the policy reduces to G2.
  * One optimiser start initialises beta from each column's squared correlation with the
    scores, which is a scale-free, data-driven start.

Unchanged:
  * normal-score transform of y;
  * empirical-CDF input warp;
  * log-EI acquisition;
  * fallback chain (1-NN greedy, then seeded random).
"""
import math
import numpy as np

# Constants chosen from general GP practice, not tuned on any task.
LS_PRIOR_SD = 1.0                      # sd of log-lengthscale prior
LS_PRIOR_BASE = 0.4                    # prior median lengthscale for d=1 (times sqrt(d))
NOISE_PRIOR_MU = math.log(1e-2)        # prior median noise variance (standardised scale)
NOISE_PRIOR_SD = 1.5
LIN_PRIOR_MU = 0.0                     # prior median trend amplitude s = 1 (weak trend)
LIN_PRIOR_SD = 1.5
TREND_W_SD = 1.5                       # sd of trend-allocation logits (0 = uniform weights)
LOG_LS_LO, LOG_LS_HI = math.log(0.02), math.log(50.0)
LOG_NOISE_LO, LOG_NOISE_HI = math.log(1e-5), math.log(0.5)
LOG_LIN_LO, LOG_LIN_HI = math.log(1e-4), math.log(16.0)
TW_LO, TW_HI = -8.0, 8.0
ADAM_STEPS = 60
ADAM_LR = 0.1
JITTER = 1e-8

_SQRT2 = math.sqrt(2.0)
_LOG_SQRT_2PI = 0.5 * math.log(2.0 * math.pi)
_ERFC = np.frompyfunc(math.erfc, 1, 1)

# Acklam's rational approximation to the inverse normal CDF.
_PA = (-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
       1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00)
_PB = (-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
       6.680131188771972e+01, -1.328068155288572e+01)
_PC = (-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
       -2.549671010115584e+00, 4.374664141464968e+00, 2.938163982698783e+00)
_PD = (7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00,
       3.754408661907416e+00)


def _ppf(p):
    if p < 0.02425:
        q = math.sqrt(-2.0 * math.log(p))
        num = ((((_PC[0] * q + _PC[1]) * q + _PC[2]) * q + _PC[3]) * q + _PC[4]) * q + _PC[5]
        den = (((_PD[0] * q + _PD[1]) * q + _PD[2]) * q + _PD[3]) * q + 1.0
        return num / den
    if p > 1.0 - 0.02425:
        return -_ppf(1.0 - p)
    q = p - 0.5
    r = q * q
    num = (((((_PA[0] * r + _PA[1]) * r + _PA[2]) * r + _PA[3]) * r + _PA[4]) * r + _PA[5]) * q
    den = ((((_PB[0] * r + _PB[1]) * r + _PB[2]) * r + _PB[3]) * r + _PB[4]) * r + 1.0
    return num / den


def _normal_scores(y):
    """Tie-averaged ranks -> normal quantiles -> standardised. All tied -> zeros."""
    k = len(y)
    _, inv, counts = np.unique(y, return_inverse=True, return_counts=True)
    inv = np.asarray(inv).ravel()
    cum = np.cumsum(counts).astype(float)
    avg_rank = cum - (counts.astype(float) - 1.0) / 2.0      # 1-based average rank per group
    ranks = avg_rank[inv]
    u = (ranks - 0.5) / k
    z = np.array([_ppf(float(p)) for p in u], dtype=float)
    z = z - z.mean()
    s = float(z.std())
    if not np.isfinite(s) or s < 1e-12:
        return np.zeros(k)
    return z / s


def _warp_inputs(Xo, Xp):
    """Per-column empirical-CDF warp over the full pool (observed + pending).

    Tie groups map to their mid-rank position, then values are rescaled to [0, 1] so the
    lowest level maps to 0 and the highest to 1. Binary columns stay {0, 1}.
    """
    k = Xo.shape[0]
    A = np.vstack([Xo, Xp])
    out = np.zeros_like(A)
    for j in range(A.shape[1]):
        col = A[:, j]
        vals, inv, counts = np.unique(col, return_inverse=True, return_counts=True)
        inv = np.asarray(inv).ravel()
        if len(vals) <= 1:
            continue
        cnt = counts.astype(float)
        mid = np.cumsum(cnt) - cnt / 2.0
        span = float(mid[-1] - mid[0])
        if not np.isfinite(span) or span <= 0.0:
            continue
        g = (mid - mid[0]) / span
        out[:, j] = g[inv]
    return out[:k], out[k:]


def _softmax(b):
    """Trend allocation weights per column, summing to 1."""
    s = np.asarray(b, dtype=float)
    s = s - float(s.max())
    e = np.exp(s)
    return e / float(e.sum())


def _objective(theta, D, C, z, mu_l):
    """Negative log marginal likelihood + log-priors, and gradient.

    theta = [log lengthscales (nd), log noise, log trend amplitude, trend logits (nd)].
    """
    nd = D.shape[0]
    k = len(z)
    ll = theta[:nd]
    ln = float(theta[nd])
    lv = float(theta[nd + 1])
    beta = theta[nd + 2:]
    inv_l2 = np.exp(-2.0 * ll)
    S = np.tensordot(inv_l2, D, axes=1)
    Kr = np.exp(-0.5 * S)
    rho = _softmax(beta)
    sv = math.exp(lv)
    Q = (C * rho) @ C.T
    noise = math.exp(ln)
    K = Kr + sv * Q + (noise + JITTER) * np.eye(k)
    L = np.linalg.cholesky(K)
    Linv = np.linalg.inv(L)
    Kinv = Linv.T @ Linv
    alpha = Kinv @ z
    val = 0.5 * float(z @ alpha) + float(np.log(np.diag(L)).sum())
    W = Kinv - np.outer(alpha, alpha)        # d(val) = 0.5 tr(W dK)
    g = np.empty(2 * nd + 2)
    # dKr/dll_i = Kr * D_i * inv_l2_i
    g[:nd] = 0.5 * inv_l2 * np.tensordot(D, W * Kr, axes=([1, 2], [0, 1]))
    t = (C * (W @ C)).sum(0)                 # t_j = c_j^T W c_j
    tq = float(rho @ t)                      # tr(W Q)
    g[nd] = 0.5 * noise * float(np.trace(W))
    g[nd + 1] = 0.5 * sv * tq
    # dQ/dbeta_i = rho_i (c_i c_i^T - Q)
    g[nd + 2:] = 0.5 * sv * rho * (t - tq)
    dl = ll - mu_l
    val += 0.5 * float(dl @ dl) / LS_PRIOR_SD ** 2
    g[:nd] += dl / LS_PRIOR_SD ** 2
    dn = ln - NOISE_PRIOR_MU
    val += 0.5 * dn * dn / NOISE_PRIOR_SD ** 2
    g[nd] += dn / NOISE_PRIOR_SD ** 2
    dv = lv - LIN_PRIOR_MU
    val += 0.5 * dv * dv / LIN_PRIOR_SD ** 2
    g[nd + 1] += dv / LIN_PRIOR_SD ** 2
    val += 0.5 * float(beta @ beta) / TREND_W_SD ** 2
    g[nd + 2:] += beta / TREND_W_SD ** 2
    return val, g


def _beta_start(C, z):
    """Data-driven trend logits: log of each column's squared correlation with z."""
    nd = C.shape[1]
    cz = C.T @ z
    cc = (C * C).sum(0)
    zz = max(float(z @ z), 1e-12)
    corr2 = cz * cz / (np.maximum(cc, 1e-12) * zz)
    b = np.log(np.clip(corr2, 0.0, 1.0) + 0.01)
    b = b - float(b.mean())
    b = np.clip(b, -3.0, 3.0)
    if not np.all(np.isfinite(b)):
        return np.zeros(nd)
    return b


def _fit(Xo, C, z, mu_l):
    nd = Xo.shape[1]
    npar = 2 * nd + 2
    diff = Xo[:, None, :] - Xo[None, :, :]
    D = np.ascontiguousarray(np.transpose(diff * diff, (2, 0, 1)))   # (nd, k, k)
    lo = np.concatenate([np.full(nd, LOG_LS_LO), [LOG_NOISE_LO, LOG_LIN_LO],
                         np.full(nd, TW_LO)])
    hi = np.concatenate([np.full(nd, LOG_LS_HI), [LOG_NOISE_HI, LOG_LIN_HI],
                         np.full(nd, TW_HI)])
    default = np.clip(np.concatenate([np.full(nd, mu_l), [NOISE_PRIOR_MU, LIN_PRIOR_MU],
                                      np.zeros(nd)]), lo, hi)
    b0 = _beta_start(C, z)
    zeros = np.zeros(nd)
    starts = ((0.0, math.log(1e-2), LIN_PRIOR_MU, zeros),
              (-1.0, math.log(1e-3), LIN_PRIOR_MU, zeros),
              (0.0, math.log(1e-2), math.log(8.0), b0))
    best_theta, best_val = None, np.inf
    for shift, ln0, lv0, bstart in starts:
        theta = np.clip(np.concatenate([np.full(nd, mu_l + shift), [ln0, lv0], bstart]),
                        lo, hi)
        m1 = np.zeros(npar)
        m2 = np.zeros(npar)
        for t in range(1, ADAM_STEPS + 1):
            try:
                val, g = _objective(theta, D, C, z, mu_l)
            except np.linalg.LinAlgError:
                break
            if not np.isfinite(val) or not np.all(np.isfinite(g)):
                break
            if val < best_val:
                best_val, best_theta = val, theta.copy()
            m1 = 0.9 * m1 + 0.1 * g
            m2 = 0.999 * m2 + 0.001 * g * g
            mh = m1 / (1.0 - 0.9 ** t)
            vh = m2 / (1.0 - 0.999 ** t)
            theta = np.clip(theta - ADAM_LR * mh / (np.sqrt(vh) + 1e-8), lo, hi)
        try:
            val, _ = _objective(theta, D, C, z, mu_l)
            if np.isfinite(val) and val < best_val:
                best_val, best_theta = val, theta.copy()
        except np.linalg.LinAlgError:
            pass
    return default if best_theta is None else best_theta


def _chol(K):
    k = K.shape[0]
    for extra in (0.0, 1e-6, 1e-4, 1e-2):
        try:
            return np.linalg.cholesky(K + extra * np.eye(k))
        except np.linalg.LinAlgError:
            continue
    raise np.linalg.LinAlgError("kernel matrix not positive definite")


def _log_ei(Xo, Xp, Co, Cp, z, theta):
    nd = Xo.shape[1]
    k = Xo.shape[0]
    ls = np.exp(theta[:nd])
    noise = math.exp(float(theta[nd]))
    sv = math.exp(float(theta[nd + 1]))
    rho = _softmax(theta[nd + 2:])
    A = Xo / ls
    B = Xp / ls
    a2 = (A * A).sum(1)
    sqo = np.maximum(a2[:, None] + a2[None, :] - 2.0 * A @ A.T, 0.0)
    Cor = Co * rho
    K = np.exp(-0.5 * sqo) + sv * (Cor @ Co.T) + (noise + JITTER) * np.eye(k)
    L = _chol(K)
    Linv = np.linalg.inv(L)
    alpha = Linv.T @ (Linv @ z)
    sqp = np.maximum((B * B).sum(1)[:, None] + a2[None, :] - 2.0 * B @ A.T, 0.0)
    Ks = np.exp(-0.5 * sqp) + sv * (Cp @ Cor.T)
    mean = Ks @ alpha
    V = Ks @ Linv.T
    prior = 1.0 + sv * ((Cp * Cp) @ rho)
    var = np.maximum(prior - (V * V).sum(1), 1e-12)
    s = np.sqrt(var)
    best = float(z.max())
    u = (mean - best) / s
    out = np.empty(len(u))
    big = u >= -6.0
    if big.any():
        ub = u[big]
        Phi = 0.5 * _ERFC(-ub / _SQRT2).astype(float)
        phi = np.exp(-0.5 * ub * ub - _LOG_SQRT_2PI)
        val = np.maximum(ub * Phi + phi, 1e-300)
        out[big] = np.log(s[big]) + np.log(val)
    small = ~big
    if small.any():
        us = u[small]
        u2 = us * us
        out[small] = (np.log(s[small]) - 0.5 * u2 - _LOG_SQRT_2PI - 2.0 * np.log(-us)
                      + np.log1p(-3.0 / u2 + 15.0 / (u2 * u2)))
    return out


def _clean(X, rows):
    X = np.asarray(X, dtype=float)
    if X.ndim == 1:
        X = X.reshape(rows, -1)
    return np.nan_to_num(X, nan=0.5, posinf=1.0, neginf=0.0)


def _gp_ei(X_observed, y_observed, X_pending, rng):
    y = np.asarray(y_observed, dtype=float).ravel()
    finite = np.isfinite(y)
    if not finite.any():
        return None
    y = y.copy()
    y[~finite] = y[finite].min()
    Xo = _clean(X_observed, len(y))
    Xp = _clean(X_pending, np.asarray(X_pending).shape[0])
    m = Xp.shape[0]
    lo = np.minimum(Xo.min(0), Xp.min(0))
    hi = np.maximum(Xo.max(0), Xp.max(0))
    keep = (hi - lo) > 1e-12
    if not keep.any():
        return int(rng.integers(m))
    Xo = Xo[:, keep]
    Xp = Xp[:, keep]
    Xo, Xp = _warp_inputs(Xo, Xp)
    if not (np.all(np.isfinite(Xo)) and np.all(np.isfinite(Xp))):
        return None
    nd = Xo.shape[1]
    n_all = float(Xo.shape[0] + Xp.shape[0])
    cen = (Xo.sum(0) + Xp.sum(0)) / n_all
    Co = Xo - cen
    Cp = Xp - cen
    z = _normal_scores(y)
    mu_l = math.log(LS_PRIOR_BASE) + 0.5 * math.log(nd)
    if np.all(z == 0.0):
        # No signal: no evidence for a trend, so the trend is switched off (G2 behaviour).
        theta = np.concatenate([np.full(nd, mu_l), [NOISE_PRIOR_MU, LOG_LIN_LO],
                                np.zeros(nd)])
    else:
        theta = _fit(Xo, Co, z, mu_l)
    try:
        score = _log_ei(Xo, Xp, Co, Cp, z, theta)
    except np.linalg.LinAlgError:
        theta = np.array(theta, dtype=float).copy()
        theta[nd + 1] = LOG_LIN_LO
        score = _log_ei(Xo, Xp, Co, Cp, z, theta)
    score[~np.isfinite(score)] = -np.inf
    if not np.isfinite(score).any():
        return None
    score = score + 1e-9 * rng.random(m)          # deterministic tie-break
    return int(np.argmax(score))


def _nn_greedy(X_observed, y_observed, X_pending, rng):
    y = np.asarray(y_observed, dtype=float).ravel()
    y = np.where(np.isfinite(y), y, -np.inf)
    Xo = _clean(X_observed, len(y))
    Xp = _clean(X_pending, np.asarray(X_pending).shape[0])
    d = (Xp * Xp).sum(1)[:, None] + (Xo * Xo).sum(1)[None, :] - 2.0 * Xp @ Xo.T
    pred = y[np.argmin(d, axis=1)]
    pred = np.where(np.isfinite(pred), pred, -1e300)
    return int(np.argmax(pred + 1e-12 * rng.random(len(pred))))


def suggest(X_observed, y_observed, X_pending, seed):
    m = int(np.asarray(X_pending).shape[0])
    if m <= 1:
        return 0
    rng = np.random.default_rng(seed)
    idx = None
    try:
        idx = _gp_ei(X_observed, y_observed, X_pending, rng)
    except Exception:
        idx = None
    if idx is None or not (0 <= idx < m):
        try:
            idx = _nn_greedy(X_observed, y_observed, X_pending, np.random.default_rng(seed))
        except Exception:
            idx = None
    if idx is None or not (0 <= idx < m):
        idx = int(np.random.default_rng(seed).integers(m))
    return int(idx)
