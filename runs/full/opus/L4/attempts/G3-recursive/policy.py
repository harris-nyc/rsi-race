"""Generation 3 search policy.

GP expected improvement on rank-transformed scores, averaged over hyperparameter uncertainty.

Baseline: G1 (single MAP GP-EI, dev 0.9417). G2 (reshaped lengthscale prior, dev 0.9433) was
rejected, so that mechanism is not repeated here.

Failure addressed: G1 fits one MAP set of GP hyperparameters from 5-30 points and trusts it
fully. When the MAP model decides a coordinate is nearly irrelevant (long lengthscale), its
posterior variance peaks at that coordinate's box edges. EI then keeps picking edge points. Each
pick scores slightly below the incumbent, which confirms the same model. Good interior regions
near the incumbent are reached late.

Mechanism (one change):
  * The MAP fit is unchanged and serves as the centre.
  * The log posterior is evaluated on a fixed grid around it: 7 global lengthscale scalings
    (e^-1.5 .. e^1.5 in steps of e^0.5) times 3 noise levels (x0.1, x1, x10).
  * Each grid model is weighted by its posterior mass. This is a Riemann sum in
    log-hyperparameter space. Up to 8 models are kept.
  * The policy picks the argmax of the weighted mean EI. Shorter-lengthscale hypotheses that
    still fit the data keep weight, and their EI favours points near good observations.
  * Weights sharpen as data accumulate, so this extra exploration decays on its own.
  * Distances are computed once under the MAP lengthscales and rescaled per model. The number
    of models is capped so that pending_rows * observed * models stays within a fixed budget.
Unchanged: copula transform of the targets, dropping zero-range columns, the all-tied
space-filling rule, the 1-NN fallback and the seeded random fallback.
Deterministic given the seed. The code is untested (no tools were available).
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
LO_LS, HI_LS = np.log(0.01), np.log(100.0)
LO_SF, HI_SF = np.log(0.05), np.log(20.0)
LO_NZ, HI_NZ = np.log(1e-6), np.log(1.0)
# Quadrature grid around the MAP, in log space. A step of 0.5 is a factor of ~1.65 and the
# range covers about one prior standard deviation either side. Noise varies by decades.
LS_SHIFTS = (-1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5)
NOISE_SHIFTS = (-np.log(10.0), 0.0, np.log(10.0))
MAX_MODELS = 8
MIN_WEIGHT = 1e-3          # drop models with less than 0.1% of the best model's mass
PRED_BUDGET = 8.0e6        # cap on pending_rows * observed * models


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
    tail = [(LO_SF, HI_SF), (LO_NZ, HI_NZ)]
    if ard:
        x0 = np.concatenate([np.full(p, best_th[0]), best_th[1:]])
        bounds = [(LO_LS, HI_LS)] * p + tail
    else:
        x0 = best_th.copy()
        bounds = [(LO_LS, HI_LS)] + tail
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
    return np.asarray(theta, dtype=float), ard, ls_mu, ls_sd


def _hyper_set(theta, X, z, ard, ls_mu, ls_sd, m):
    """Posterior-weighted grid of hyperparameters around the MAP.

    Returns a list of (weight, ls_shift, theta). Lengthscales are shifted together and not
    clipped, so that distances computed under the MAP rescale exactly by exp(-2*shift).
    """
    p = X.shape[1]
    nls = p if ard else 1
    cands, seen = [], set()
    for t in LS_SHIFTS:
        for u in NOISE_SHIFTS:
            th = np.array(theta, dtype=float, copy=True)
            th[:nls] = th[:nls] + t
            th[-1] = min(max(float(th[-1]) + u, LO_NZ), HI_NZ)
            key = (round(float(t), 6), round(float(th[-1]), 6))
            if key in seen:
                continue
            seen.add(key)
            v = _neg_log_post(th, X, z, ard, ls_mu, ls_sd)
            if np.isfinite(v) and v < 1e9:
                cands.append((float(v), float(t), th))
    if not cands:
        return []
    vmin = min(c[0] for c in cands)
    ws = [(float(np.exp(-(v - vmin))), t, th) for v, t, th in cands]
    ws.sort(key=lambda r: -r[0])
    n = len(z)
    kmax = int(min(MAX_MODELS, max(1, PRED_BUDGET // max(m * n, 1))))
    return [r for r in ws if r[0] >= MIN_WEIGHT][:kmax]


def _pick(score, jitter):
    # Highest score; exact ties broken by seeded jitter.
    return int(np.lexsort((jitter, score))[-1])


def _gp_ei(Xo, y, Xp, jitter):
    lo = np.minimum(Xo.min(0), Xp.min(0))
    hi = np.maximum(Xo.max(0), Xp.max(0))
    rg = hi - lo
    keep = rg > 1e-12
    if not np.any(keep):
        return None
    Xo_ = (Xo[:, keep] - lo[keep]) / rg[keep]
    Xp_ = (Xp[:, keep] - lo[keep]) / rg[keep]
    z = _transform_y(y)
    if z is None:
        # All observed scores tied: fill space instead of guessing.
        dmin = _sqdist(Xp_, Xo_).min(1)
        return _pick(dmin, jitter)
    theta, ard, ls_mu, ls_sd = _fit(Xo_, z)
    p = Xo_.shape[1]
    m = len(Xp_)
    n = len(z)
    lls, _, _ = _unpack(theta, p, ard)
    ls = np.exp(lls)
    A = Xo_ / ls
    B = Xp_ / ls
    D2oo = _sqdist(A, A)
    np.fill_diagonal(D2oo, 0.0)
    D2po = _sqdist(B, A)
    models = _hyper_set(theta, Xo_, z, ard, ls_mu, ls_sd, m)
    if not models:
        return None
    zmax = float(z.max())
    acc = np.zeros(m)
    ucb = np.zeros(m)
    wsum = 0.0
    for w, t, th in models:
        sf2 = float(np.exp(th[-2]))
        noise = float(np.exp(th[-1]))
        sc = float(np.exp(-2.0 * t))
        K = _matern(D2oo * sc, sf2)
        K[np.diag_indices(n)] += noise + 1e-8
        try:
            L = np.linalg.cholesky(K)
        except np.linalg.LinAlgError:
            continue
        alpha = cho_solve((L, True), z)
        Ks = _matern(D2po * sc, sf2)
        mu = Ks @ alpha
        v = solve_triangular(L, Ks.T, lower=True)
        var = np.maximum(sf2 - (v * v).sum(0), 1e-12)
        s = np.sqrt(var)
        g = (mu - zmax) / s
        ei = np.maximum(s * (g * norm.cdf(g) + norm.pdf(g)), 0.0)
        u = mu + 2.0 * s
        if not (np.all(np.isfinite(ei)) and np.all(np.isfinite(u))):
            continue
        acc += w * ei
        ucb += w * u
        wsum += w
    if wsum <= 0.0:
        return None
    if np.all(np.isfinite(acc)) and float(np.max(acc)) > 0.0:
        return _pick(acc, jitter)
    ucb = np.where(np.isfinite(ucb), ucb / wsum, -1e300)
    return _pick(ucb, jitter)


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
