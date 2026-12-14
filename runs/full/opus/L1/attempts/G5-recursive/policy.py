"""Generation 5 search policy: GP expected improvement on rank-transformed scores, with
empirical-CDF (rank) warping of the input features (from G3), and EI integrated over GP
hyperparameter uncertainty (new in this revision).

Failure addressed: the GP used one point estimate (MAP) of its ARD lengthscales, signal and
noise, fitted on only 5-30 observations. With so few points, many lengthscale vectors explain
the data about equally well. The MAP picks one of them and the acquisition treats it as certain.
If MAP declares a feature relevant, configurations that differ only in that feature keep
looking novel, even when the data equally support the feature being irrelevant there.
Dev traces show the symptom. In D11, 12 of 25 picks return one identical below-incumbent
score. In D02, the same categorical setting is re-picked (trials 2, 3, 8 and 5, 9) below the
incumbent, and the incumbent stalls for 20 trials.

Change (one coherent surrogate change; inputs, targets and acquisition family are unchanged):
  * After the MAP fit, the hyperparameter posterior (the same log-normal priors times the GP
    marginal likelihood, truncated to the same bounds) is sampled by elliptical slice sampling.
    The chain starts at the MAP. Expected improvement is then averaged over the samples
    ("integrated acquisition"). A region keeps a high acquisition value only if many plausible
    hyperparameter settings agree that it may beat the incumbent.
  * The number of samples is bounded by an explicit flop budget in m*k*(d+k), and the sampler
    by an explicit evaluation cap. No wall-clock calls.
  * When the posterior is concentrated (more data, clear structure), the samples sit near the
    MAP and behaviour approaches G3's.
  * Any exception in the new path falls back to the G3 MAP-EI choice, then to 1-NN, then to a
    seeded random index.

Constants are published defaults, numerical safeguards or compute caps. None were tuned to any
task.
"""
import math
import numpy as np
from scipy.linalg import cholesky, cho_solve, solve_triangular
from scipy.optimize import minimize
from scipy.special import ndtr, ndtri, erfcx

SQ5 = math.sqrt(5.0)
LOG_2PI = math.log(2.0 * math.pi)
SQRT_2PI = math.sqrt(2.0 * math.pi)
SQRT_HALF_PI = math.sqrt(0.5 * math.pi)
INV_SQRT2 = 1.0 / math.sqrt(2.0)

LS_MU0 = math.sqrt(2.0)          # dimension-scaled lengthscale prior (log-space mean offset)
LS_SIG = math.sqrt(3.0)          # its log-space std (broad)
SF2_PRIOR_SIG = 1.0              # signal variance prior: log sf2 ~ N(0, 1) on standardized targets
SN2_PRIOR_MU = math.log(1e-2)    # noise prior: small noise relative to unit signal
SN2_PRIOR_SIG = 2.0
LOG_LS_BOUNDS = (math.log(1e-2), math.log(1e2))
LOG_SF2_BOUNDS = (math.log(0.05), math.log(20.0))
LOG_SN2_BOUNDS = (math.log(1e-6), math.log(1.0))
JITTER = 1e-8
MAXITER = 80
MAXFUN = 200
ROUND_DEC = 12                   # merge float-noise duplicates before ranking features

# Hyperparameter integration (compute caps, not tuned to tasks)
N_HYP_MAX = 16                   # max posterior samples averaged in the acquisition
ESS_BURN = 10                    # slice-sampling steps discarded after the MAP start
ESS_THIN = 2                     # keep every second state
ESS_MAX_EVALS = 800              # hard cap on marginal-likelihood evaluations per decision
ESS_MAX_SHRINK = 40              # hard cap on bracket shrinks per slice step
POST_FLOP_BUDGET = 2.0e8         # bound on samples * m * k * (d + k)


def _avg_rank(y):
    k = y.shape[0]
    order = np.argsort(y, kind="mergesort")
    ys = y[order]
    ranks = np.empty(k, dtype=float)
    i = 0
    while i < k:
        j = i
        while j + 1 < k and ys[j + 1] == ys[i]:
            j += 1
        ranks[order[i:j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    return ranks


def _copula(y):
    k = y.shape[0]
    if k < 2 or not (np.max(y) > np.min(y)):
        return None
    r = _avg_rank(y)
    z = ndtri((r - 0.5) / k)
    s = float(z.std())
    if not np.isfinite(s) or s < 1e-12:
        return None
    return (z - z.mean()) / s


def _warp_inputs(Xo, Xp):
    """Mid-rank empirical CDF of each column over observed + pending rows, rescaled to [0, 1].

    Returns (warped observed, warped pending, keep mask). Columns with a single level are dropped.
    """
    k = Xo.shape[0]
    allX = np.vstack([Xo, Xp])
    n, d = allX.shape
    W = np.zeros((n, d), dtype=float)
    keep = np.zeros(d, dtype=bool)
    for j in range(d):
        col = np.round(allX[:, j], ROUND_DEC)
        u, inv, cnt = np.unique(col, return_inverse=True, return_counts=True)
        if u.shape[0] < 2:
            continue
        cnt = cnt.astype(float)
        mid = np.cumsum(cnt) - 0.5 * (cnt - 1.0)      # average 1-based rank of each level
        span = float(mid[-1] - mid[0])
        if not (span > 0.0):
            continue
        v = (mid - mid[0]) / span
        W[:, j] = v[np.asarray(inv).ravel()]
        keep[j] = True
    return W[:k][:, keep], W[k:][:, keep], keep


def _nll_factory(Dsq, z, mu_ls):
    k = Dsq.shape[0]
    d = Dsq.shape[2]
    I = np.eye(k)
    bad = (1e10, np.zeros(d + 2))

    def f(theta):
        ll = theta[:d]
        lsf = float(theta[d])
        lsn = float(theta[d + 1])
        S = Dsq * np.exp(-2.0 * ll)                 # (k, k, d) scaled squared diffs
        r2 = S.sum(axis=2)
        s = SQ5 * np.sqrt(np.maximum(r2, 0.0))
        e = np.exp(-s)
        sf2 = math.exp(lsf)
        sn2 = math.exp(lsn)
        Kf = sf2 * (1.0 + s + (5.0 / 3.0) * r2) * e
        K = Kf + (sn2 + JITTER) * I
        try:
            L = cholesky(K, lower=True, check_finite=False)
        except Exception:
            return bad
        a = cho_solve((L, True), z, check_finite=False)
        Kinv = cho_solve((L, True), I, check_finite=False)
        W = np.outer(a, a) - Kinv
        nll = 0.5 * float(z @ a) + float(np.log(np.diag(L)).sum())
        G = (5.0 / 3.0) * sf2 * (1.0 + s) * e
        g = np.empty(d + 2)
        g[:d] = -0.5 * np.einsum("ab,abj->j", W * G, S)
        g[d] = -0.5 * float(np.sum(W * Kf))
        g[d + 1] = -0.5 * float(np.trace(W)) * sn2
        dl = (ll - mu_ls) / LS_SIG
        nll += 0.5 * float(dl @ dl)
        g[:d] += dl / LS_SIG
        nll += 0.5 * (lsf / SF2_PRIOR_SIG) ** 2
        g[d] += lsf / (SF2_PRIOR_SIG ** 2)
        dn = (lsn - SN2_PRIOR_MU) / SN2_PRIOR_SIG
        nll += 0.5 * dn * dn
        g[d + 1] += dn / SN2_PRIOR_SIG
        if not np.isfinite(nll) or not np.all(np.isfinite(g)):
            return bad
        return float(nll), g

    return f


def _fit(Xo, z):
    k, d = Xo.shape
    diff = Xo[:, None, :] - Xo[None, :, :]
    Dsq = diff * diff
    mu_ls = LS_MU0 + 0.5 * math.log(d)
    f = _nll_factory(Dsq, z, mu_ls)
    bounds = [LOG_LS_BOUNDS] * d + [LOG_SF2_BOUNDS, LOG_SN2_BOUNDS]
    lo = np.array([b[0] for b in bounds])
    hi = np.array([b[1] for b in bounds])
    starts = []
    for ls0 in (mu_ls, mu_ls - LS_SIG):
        x0 = np.concatenate([np.full(d, ls0), [0.0, SN2_PRIOR_MU]])
        starts.append(np.clip(x0, lo, hi))
    best_x = starts[0]
    best_v = f(best_x)[0]
    for x0 in starts:
        try:
            res = minimize(f, x0, jac=True, method="L-BFGS-B", bounds=bounds,
                           options={"maxiter": MAXITER, "maxfun": MAXFUN})
            x = np.clip(np.asarray(res.x, dtype=float), lo, hi)
            v = f(x)[0]
            if np.isfinite(v) and v < best_v:
                best_x, best_v = x, v
        except Exception:
            continue
    return best_x


def _posterior(Xo, z, Xp, theta):
    k, d = Xo.shape
    ell = np.exp(theta[:d])
    sf2 = math.exp(float(theta[d]))
    sn2 = math.exp(float(theta[d + 1]))
    A = Xo / ell
    B = Xp / ell
    diff = A[:, None, :] - A[None, :, :]
    r2o = (diff * diff).sum(axis=2)
    so = SQ5 * np.sqrt(r2o)
    K = sf2 * (1.0 + so + (5.0 / 3.0) * r2o) * np.exp(-so) + (sn2 + JITTER) * np.eye(k)
    L = cholesky(K, lower=True, check_finite=False)
    alpha = cho_solve((L, True), z, check_finite=False)
    a2 = (A * A).sum(axis=1)
    r2 = (B * B).sum(axis=1)[:, None] + a2[None, :] - 2.0 * (B @ A.T)
    r2 = np.maximum(r2, 0.0)
    s = SQ5 * np.sqrt(r2)
    Ks = sf2 * (1.0 + s + (5.0 / 3.0) * r2) * np.exp(-s)       # (m, k)
    mu = Ks @ alpha
    V = solve_triangular(L, Ks.T, lower=True, check_finite=False)  # (k, m)
    var = np.maximum(sf2 - (V * V).sum(axis=0), 1e-10 * sf2)
    return mu, np.sqrt(var)


def _log_ei(mu, sd, best):
    u = (mu - best) / sd
    out = np.empty_like(u)
    pos = u >= 0.0
    neg = ~pos
    with np.errstate(all="ignore"):
        up = u[pos]
        out[pos] = np.log(up * ndtr(up) + np.exp(-0.5 * up * up) / SQRT_2PI)
        un = u[neg]
        ratio = 1.0 + un * SQRT_HALF_PI * erfcx(-un * INV_SQRT2)
        ratio = np.maximum(ratio, 1e-300)
        out[neg] = -0.5 * un * un - 0.5 * LOG_2PI + np.log(ratio)
    return out + np.log(sd)


# ---------------------------------------------------------------- hyperparameter integration

def _prior_and_bounds(d):
    mu_ls = LS_MU0 + 0.5 * math.log(d)
    mu0 = np.concatenate([np.full(d, mu_ls), [0.0, SN2_PRIOR_MU]])
    sig = np.concatenate([np.full(d, LS_SIG), [SF2_PRIOR_SIG, SN2_PRIOR_SIG]])
    lo = np.concatenate([np.full(d, LOG_LS_BOUNDS[0]), [LOG_SF2_BOUNDS[0], LOG_SN2_BOUNDS[0]]])
    hi = np.concatenate([np.full(d, LOG_LS_BOUNDS[1]), [LOG_SF2_BOUNDS[1], LOG_SN2_BOUNDS[1]]])
    return mu0, sig, lo, hi


def _loglik_factory(Dsq, z, lo, hi):
    """GP log marginal likelihood (up to a constant); -inf outside the box bounds."""
    k = Dsq.shape[0]
    d = Dsq.shape[2]
    I = np.eye(k)

    def L(theta):
        if not np.all(np.isfinite(theta)):
            return -np.inf
        if np.any(theta < lo) or np.any(theta > hi):
            return -np.inf
        r2 = np.tensordot(Dsq, np.exp(-2.0 * theta[:d]), axes=([2], [0]))
        r2 = np.maximum(r2, 0.0)
        s = SQ5 * np.sqrt(r2)
        K = math.exp(float(theta[d])) * (1.0 + s + (5.0 / 3.0) * r2) * np.exp(-s)
        K = K + (math.exp(float(theta[d + 1])) + JITTER) * I
        try:
            Lc = cholesky(K, lower=True, check_finite=False)
        except Exception:
            return -np.inf
        a = cho_solve((Lc, True), z, check_finite=False)
        v = -0.5 * float(z @ a) - float(np.log(np.diag(Lc)).sum())
        return v if np.isfinite(v) else -np.inf

    return L


def _ess(theta0, loglik, mu0, sig, n_keep, rng):
    """Elliptical slice sampling with Gaussian prior N(mu0, diag(sig^2)), started at theta0."""
    D = theta0.shape[0]
    f = np.array(theta0, dtype=float)
    lf = loglik(f)
    if not np.isfinite(lf):
        return [np.array(theta0, dtype=float)]
    evals = 1
    out = []
    total = ESS_BURN + n_keep * ESS_THIN
    for it in range(total):
        if evals >= ESS_MAX_EVALS:
            break
        nu = sig * rng.standard_normal(D)
        logy = lf + math.log(max(float(rng.random()), 1e-300))
        a = float(rng.uniform(0.0, 2.0 * math.pi))
        a_lo, a_hi = a - 2.0 * math.pi, a
        for _ in range(ESS_MAX_SHRINK):
            fp = mu0 + (f - mu0) * math.cos(a) + nu * math.sin(a)
            lp = loglik(fp)
            evals += 1
            if lp > logy:
                f, lf = fp, lp
                break
            if a < 0.0:
                a_lo = a
            else:
                a_hi = a
            if evals >= ESS_MAX_EVALS or not (a_hi > a_lo):
                break
            a = float(rng.uniform(a_lo, a_hi))
        if it >= ESS_BURN and (it - ESS_BURN) % ESS_THIN == ESS_THIN - 1:
            out.append(f.copy())
    if not out:
        out = [np.array(theta0, dtype=float)]
    return out


def _integrated_log_ei(Wo, z, Wp, theta_map, zbest, rng):
    k, d = Wo.shape
    m = Wp.shape[0]
    n_keep = int(POST_FLOP_BUDGET // (float(m) * k * (d + k) + 1.0))
    n_keep = min(N_HYP_MAX, n_keep)
    if n_keep < 2:
        return None
    diff = Wo[:, None, :] - Wo[None, :, :]
    Dsq = diff * diff
    mu0, sig, lo, hi = _prior_and_bounds(d)
    loglik = _loglik_factory(Dsq, z, lo, hi)
    thetas = _ess(np.asarray(theta_map, dtype=float), loglik, mu0, sig, n_keep, rng)
    if len(thetas) < 2:
        return None
    rows = []
    for th in thetas[:n_keep]:
        try:
            mu, sd = _posterior(Wo, z, Wp, th)
            l = _log_ei(mu, sd, zbest)
            l = np.where(np.isfinite(l), l, -np.inf)
            if np.any(np.isfinite(l)):
                rows.append(l)
        except Exception:
            continue
    if len(rows) < 2:
        return None
    Lm = np.vstack(rows)                       # (S, m)
    mx = Lm.max(axis=0)
    fin = np.isfinite(mx)
    base = np.where(fin, mx, 0.0)
    with np.errstate(all="ignore"):
        acc = np.exp(Lm - base[None, :]).mean(axis=0)
        out = base + np.log(acc)
    out = np.where(fin & np.isfinite(out), out, -np.inf)
    if not np.any(np.isfinite(out)):
        return None
    return out


# ---------------------------------------------------------------- selection

def _maximin(Xo, Xp, tie):
    a2 = (Xo * Xo).sum(axis=1)
    d2 = (Xp * Xp).sum(axis=1)[:, None] + a2[None, :] - 2.0 * (Xp @ Xo.T)
    dmin = np.maximum(d2, 0.0).min(axis=1)
    return int(np.argmax(dmin + tie))


def _raw_keep(Xo, Xp):
    allX = np.vstack([Xo, Xp])
    span = allX.max(axis=0) - allX.min(axis=0)
    keep = span > 1e-12
    return Xo[:, keep], Xp[:, keep], keep


def _suggest_gp(Xo, y, Xp, rng):
    m = Xp.shape[0]
    tie = 1e-9 * rng.random(m)
    try:
        Wo, Wp, keep = _warp_inputs(Xo, Xp)
        if not (np.all(np.isfinite(Wo)) and np.all(np.isfinite(Wp))):
            raise ValueError("non-finite warped inputs")
    except Exception:
        Wo, Wp, keep = _raw_keep(Xo, Xp)
    if not np.any(keep):
        return int(np.argmax(tie))
    z = _copula(y)
    if z is None:
        return _maximin(Wo, Wp, tie)
    theta = _fit(Wo, z)
    zbest = float(z.max())
    mu, sd = _posterior(Wo, z, Wp, theta)
    lei = _log_ei(mu, sd, zbest)
    lei = np.where(np.isfinite(lei), lei, -np.inf)
    if not np.any(np.isfinite(lei)):
        raise ValueError("no finite acquisition value")
    try:
        lint = _integrated_log_ei(Wo, z, Wp, theta, zbest, rng)
        if lint is not None and lint.shape == lei.shape and np.any(np.isfinite(lint)):
            lei = lint
    except Exception:
        pass
    return int(np.argmax(lei + tie))


def _fallback_1nn(Xo, y, Xp, rng):
    d = (Xp * Xp).sum(1)[:, None] + (Xo * Xo).sum(1)[None, :] - 2.0 * Xp @ Xo.T
    pred = y[np.argmin(d, axis=1)]
    pred = pred + 1e-12 * rng.random(len(pred))
    return int(np.argmax(pred))


def suggest(X_observed, y_observed, X_pending, seed):
    Xp = np.atleast_2d(np.asarray(X_pending, dtype=float))
    m = Xp.shape[0]
    if m <= 1:
        return 0
    Xo = np.atleast_2d(np.asarray(X_observed, dtype=float))
    Xp = np.nan_to_num(Xp, nan=0.5, posinf=1.0, neginf=0.0)
    Xo = np.nan_to_num(Xo, nan=0.5, posinf=1.0, neginf=0.0)
    y = np.asarray(y_observed, dtype=float).ravel()
    fin = np.isfinite(y)
    if np.any(fin):
        y = np.where(fin, y, y[fin].min())
    else:
        y = np.zeros_like(y)
    try:
        idx = _suggest_gp(Xo, y, Xp, np.random.default_rng(seed))
        if 0 <= idx < m:
            return int(idx)
    except Exception:
        pass
    try:
        idx = _fallback_1nn(Xo, y, Xp, np.random.default_rng(seed))
        if 0 <= idx < m:
            return int(idx)
    except Exception:
        pass
    return int(np.random.default_rng(seed).integers(m))
