"""Generation 1 search policy: Warped Bayesian-Averaged ARD GP with LogEI.

Replaces 1-nearest-neighbour epsilon-greedy search with a calibrated Bayesian
optimization policy designed for short-horizon (25-trial) anytime HPO over
finite configuration pools:

  1. Unsupervised marginal feature warping (0.2 * raw + 0.8 * empirical CDF
     over all observed + pending configs, dropping constant columns). Recovers
     log-spaced/skewed hyperparameters while preserving uniform and binary
     one-hot columns.
  2. Asymmetric lower-compressed target warping: preserves linear spacing on
     the upper half [median, max] (keeping high breakthroughs prominent) while
     smoothly bounding extreme low outliers, and handles all-tied observations
     cleanly via pure space-filling uncertainty maximization.
  3. ARD Matern-5/2 GP with REML/Student-t marginalization of constant mean
     and signal variance, data-calibrated dimension-scaled log-lengthscale
     priors, exact analytic gradients, and Boltzmann model averaging over
     distinct multi-start MAP modes.
  4. Numerically exact Log Expected Improvement (erfcx + asymptotic tail) with
     gentle stagnation-triggered exploration that decays to pure 1-step LogEI
     at the end of the budget.
"""
import math
import numpy as np
from scipy.linalg import cho_solve, solve_triangular
from scipy.optimize import minimize
from scipy.special import erfcx, ndtr
from scipy.stats import rankdata

_INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)
_INV_SQRT_2 = 1.0 / math.sqrt(2.0)
_LOG_2PI = math.log(2.0 * math.pi)


def _transform_features(Xo, Xp):
    Xo = np.nan_to_num(np.asarray(Xo, dtype=np.float64), nan=0.0, posinf=1.0, neginf=0.0)
    Xp = np.nan_to_num(np.asarray(Xp, dtype=np.float64), nan=0.0, posinf=1.0, neginf=0.0)
    if Xo.ndim == 1:
        Xo = Xo[:, None]
    if Xp.ndim == 1:
        Xp = Xp[:, None]

    k = Xo.shape[0]
    X_all = np.vstack((Xo, Xp))
    col_min = X_all.min(axis=0)
    col_max = X_all.max(axis=0)
    span = col_max - col_min
    active = span > 1e-12
    if not np.any(active):
        return None, None, 1.0

    X_act = (X_all[:, active] - col_min[active]) / span[active]
    n, d_eff = X_act.shape
    X_warp = np.empty_like(X_act)
    use_exact = (n * d_eff) <= 400_000
    if not use_exact:
        knot_idx = np.linspace(0, n - 1, 4096, dtype=np.int64)

    for j in range(d_eff):
        col = X_act[:, j]
        if use_exact:
            r = rankdata(col, method="average")
        else:
            s = np.sort(col[knot_idx])
            r = 0.5 * (
                np.searchsorted(s, col, side="left")
                + np.searchsorted(s, col, side="right")
            )
        r_min = float(r.min())
        r_span = float(r.max()) - r_min
        if r_span > 1e-12:
            r_norm = (r - r_min) / r_span
        else:
            r_norm = col
        X_warp[:, j] = 0.2 * col + 0.8 * r_norm

    # Calibrate prior lengthscale to typical pairwise Euclidean distance in X_warp
    eff_dist2 = 2.0 * float(np.sum(np.var(X_warp, axis=0)))
    l0 = math.sqrt(max(eff_dist2, 1e-4))
    return X_warp[:k], X_warp[k:], l0


def _warp_targets(y):
    y = np.asarray(y, dtype=np.float64).ravel()
    finite = np.isfinite(y)
    if not np.any(finite):
        return np.zeros_like(y), True
    if not np.all(finite):
        y = y.copy()
        y_fin = y[finite]
        fill = float(np.min(y_fin)) - max(float(np.std(y_fin)), 1.0)
        y[~finite] = fill

    y_min = float(np.min(y))
    y_max = float(np.max(y))
    total_span = y_max - y_min
    if total_span <= 1e-12 * max(1.0, abs(y_max), abs(y_min)):
        return np.zeros_like(y), True

    q50 = float(np.median(y))
    upper_scale = y_max - q50
    scale = total_span if upper_scale <= 1e-9 * total_span else upper_scale

    u = (y - q50) / scale
    w = np.empty_like(u)
    pos = u >= 0.0
    w[pos] = u[pos]
    t = np.log1p(-u[~pos])
    w[~pos] = -t / (1.0 + 0.25 * t)

    w_std = float(np.std(w))
    if w_std <= 1e-12:
        return np.zeros_like(y), True
    y_norm = (w - float(np.mean(w))) / w_std
    return y_norm, False


def _cholesky_safe(A):
    n = A.shape[0]
    try:
        return np.linalg.cholesky(A), 0.0
    except np.linalg.LinAlgError:
        pass
    for jitter in (1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1):
        try:
            A_j = A.copy()
            A_j.flat[:: n + 1] += jitter
            return np.linalg.cholesky(A_j), jitter
        except np.linalg.LinAlgError:
            continue
    return np.eye(n, dtype=np.float64), 1.0


def _matern52_corr_and_u(X1, X2, inv_l, same=False):
    X1s = X1 * inv_l
    sq1 = np.einsum("ij,ij->i", X1s, X1s)
    if same:
        X2s = X1s
        sq2 = sq1
    else:
        X2s = X2 * inv_l
        sq2 = np.einsum("ij,ij->i", X2s, X2s)
    r2 = sq1[:, None] + sq2[None, :] - 2.0 * (X1s @ X2s.T)
    np.maximum(r2, 0.0, out=r2)
    if same:
        np.fill_diagonal(r2, 0.0)
    u = np.sqrt(5.0 * r2)
    exp_neg_u = np.exp(-u)
    R = (1.0 + u + (5.0 / 3.0) * r2) * exp_neg_u
    return R, u, exp_neg_u


def _gp_nll_and_grad(theta, Xo, y, log_l0, inv_var_l, log_eta0, inv_var_eta, isotropic=False):
    k, d = Xo.shape
    if isotropic:
        log_l = np.full(d, float(theta[0]), dtype=np.float64)
        log_eta = float(theta[1])
    else:
        log_l = theta[:d]
        log_eta = float(theta[d])

    inv_l = np.exp(-log_l)
    eta = math.exp(log_eta)

    R, u, exp_neg_u = _matern52_corr_and_u(Xo, Xo, inv_l, same=True)
    A = R.copy()
    A.flat[:: k + 1] += eta

    L, jitter = _cholesky_safe(A)
    if jitter >= 1.0:
        return 1e12, np.zeros_like(theta)

    ones = np.ones(k, dtype=np.float64)
    Y1 = np.column_stack((y, ones))
    Ainv_Y1 = cho_solve((L, True), Y1, check_finite=False)
    Ainv_y = Ainv_Y1[:, 0]
    v = Ainv_Y1[:, 1]
    s11 = float(np.sum(v))
    if s11 <= 1e-12:
        return 1e12, np.zeros_like(theta)

    m_hat = float(np.sum(Ainv_y)) / s11
    r = y - m_hat
    alpha = Ainv_y - m_hat * v
    quad = max(0.0, float(np.dot(r, alpha)))

    a_prior = 1.5
    b_prior = 1.5
    dof = 0.5 * (k - 1) + a_prior
    denom = 0.5 * quad + b_prior

    logdet_A = 2.0 * float(np.sum(np.log(np.diag(L))))
    nll = 0.5 * logdet_A + 0.5 * math.log(s11) + dof * math.log(denom)

    if isotropic:
        dl0 = float(theta[0]) - log_l0
        nll += 0.5 * inv_var_l * dl0 * dl0
    else:
        dl = log_l - log_l0
        nll += 0.5 * inv_var_l * float(np.dot(dl, dl))
    deta = log_eta - log_eta0
    nll += 0.5 * inv_var_eta * deta * deta

    Ainv = cho_solve((L, True), np.eye(k, dtype=np.float64), check_finite=False)
    W = (
        0.5 * Ainv
        - (0.5 / s11) * np.outer(v, v)
        - (0.5 * dof / denom) * np.outer(alpha, alpha)
    )

    M = (5.0 / 3.0) * (1.0 + u) * exp_neg_u * W
    np.fill_diagonal(M, 0.0)
    M_row_sum = M.sum(axis=1)
    term1 = M_row_sum @ (Xo * Xo)
    term2 = np.einsum("ij,ij->j", Xo, M @ Xo)
    grad_log_l = (2.0 * inv_l * inv_l) * (term1 - term2)
    grad_log_eta = eta * float(np.trace(W)) + inv_var_eta * deta

    if isotropic:
        grad = np.array(
            [float(np.sum(grad_log_l)) + inv_var_l * dl0, grad_log_eta],
            dtype=np.float64,
        )
    else:
        grad = np.empty(d + 1, dtype=np.float64)
        grad[:d] = grad_log_l + inv_var_l * dl
        grad[d] = grad_log_eta

    if not math.isfinite(nll) or not np.all(np.isfinite(grad)):
        return 1e12, np.zeros_like(theta)
    return float(nll), grad


def _build_gp_cache(theta, Xo, y):
    k, d = Xo.shape
    log_l = theta[:d]
    log_eta = float(theta[d])
    inv_l = np.exp(-log_l)
    eta = math.exp(log_eta)

    R, _, _ = _matern52_corr_and_u(Xo, Xo, inv_l, same=True)
    A = R.copy()
    A.flat[:: k + 1] += eta
    L, _ = _cholesky_safe(A)

    ones = np.ones(k, dtype=np.float64)
    Y1 = np.column_stack((y, ones))
    Ainv_Y1 = cho_solve((L, True), Y1, check_finite=False)
    Ainv_y = Ainv_Y1[:, 0]
    v = Ainv_Y1[:, 1]
    s11 = float(np.sum(v))
    if s11 <= 1e-12:
        s11 = 1.0
        m_hat = float(np.mean(y))
        alpha = np.zeros(k, dtype=np.float64)
        quad = float(np.sum((y - m_hat) ** 2))
    else:
        m_hat = float(np.sum(Ainv_y)) / s11
        r = y - m_hat
        alpha = Ainv_y - m_hat * v
        quad = max(0.0, float(np.dot(r, alpha)))

    sigma_f2 = (quad + 3.0) / (k - 1 + 3.0)
    u1 = solve_triangular(L, ones, lower=True, check_finite=False)
    return inv_l, L, alpha, u1, s11, m_hat, sigma_f2


def _gp_predict(cache, Xo, Xb):
    inv_l, L, alpha, u1, s11, m_hat, sigma_f2 = cache
    K_star, _, _ = _matern52_corr_and_u(Xb, Xo, inv_l, same=False)
    mu = m_hat + K_star @ alpha
    V = solve_triangular(L, K_star.T, lower=True, check_finite=False)
    var_corr = 1.0 - np.einsum("ij,ij->j", V, V)
    np.maximum(var_corr, 0.0, out=var_corr)
    mean_unc = (1.0 - (V.T @ u1)) ** 2 / s11
    var = sigma_f2 * (var_corr + mean_unc)
    sigma = np.sqrt(np.maximum(var, 1e-18))
    return mu, sigma


def _log_ei(mu, sigma, f_best):
    z = (mu - f_best) / sigma
    log_h = np.empty_like(z)

    m1 = z > -1.0
    if np.any(m1):
        z1 = z[m1]
        h1 = _INV_SQRT_2PI * np.exp(-0.5 * z1 * z1) + z1 * ndtr(z1)
        log_h[m1] = np.log(np.maximum(h1, 1e-300))

    m2 = (~m1) & (z >= -20.0)
    if np.any(m2):
        z2 = z[m2]
        c2 = _INV_SQRT_2PI + 0.5 * z2 * erfcx(-z2 * _INV_SQRT_2)
        log_h[m2] = -0.5 * z2 * z2 + np.log(np.maximum(c2, 1e-300))

    m3 = z < -20.0
    if np.any(m3):
        z3 = z[m3]
        inv_z2 = 1.0 / (z3 * z3)
        poly = 1.0 - 3.0 * inv_z2 + 15.0 * inv_z2 * inv_z2
        log_h[m3] = (
            -0.5 * _LOG_2PI
            - 0.5 * z3 * z3
            - 2.0 * np.log(-z3)
            + np.log(np.maximum(poly, 1e-300))
        )

    return np.log(sigma) + log_h


def _fit_gp_ensemble(Xo, y, l0, max_models=3):
    _, d = Xo.shape
    log_l0 = math.log(l0)
    log_eta0 = math.log(5e-3)
    inv_var_l = 1.0 / (1.25 * 1.25)
    inv_var_eta = 1.0 / (2.0 * 2.0)

    lo_l, hi_l = log_l0 - 4.0, log_l0 + 4.5
    lo_e, hi_e = math.log(1e-5), math.log(2.0)
    bounds_iso = [(lo_l, hi_l), (lo_e, hi_e)]
    bounds_ard = [(lo_l, hi_l)] * d + [(lo_e, hi_e)]
    lo_vec = np.array([b[0] for b in bounds_ard], dtype=np.float64)
    hi_vec = np.array([b[1] for b in bounds_ard], dtype=np.float64)

    res_iso = minimize(
        _gp_nll_and_grad,
        x0=np.array([log_l0, log_eta0], dtype=np.float64),
        args=(Xo, y, log_l0, inv_var_l, log_eta0, inv_var_eta, True),
        method="L-BFGS-B",
        jac=True,
        bounds=bounds_iso,
        options={"maxiter": 40, "ftol": 1e-7},
    )
    iso_l = float(np.clip(res_iso.x[0], lo_l + 0.5, hi_l - 0.5))
    iso_eta = float(np.clip(res_iso.x[1], math.log(2e-5), math.log(1.0)))

    starts = [
        np.concatenate((np.full(d, iso_l), [iso_eta])),
        np.concatenate((np.full(d, log_l0 - 0.9), [math.log(1e-3)])),
        np.concatenate((np.full(d, log_l0 + 0.7), [math.log(5e-2)])),
    ]

    candidates = []
    for x0 in starts:
        x0_c = np.clip(x0, lo_vec, hi_vec)
        res = minimize(
            _gp_nll_and_grad,
            x0=x0_c,
            args=(Xo, y, log_l0, inv_var_l, log_eta0, inv_var_eta, False),
            method="L-BFGS-B",
            jac=True,
            bounds=bounds_ard,
            options={"maxiter": 45, "ftol": 1e-7},
        )
        if math.isfinite(res.fun) and np.all(np.isfinite(res.x)):
            candidates.append((float(res.fun), res.x.copy()))

    if not candidates:
        candidates.append((0.0, np.concatenate((np.full(d, iso_l), [iso_eta]))))

    candidates.sort(key=lambda pair: pair[0])

    modes = []
    for nll_val, th in candidates:
        if all(float(np.max(np.abs(th - prev_th))) > 0.2 for _, prev_th in modes):
            modes.append((nll_val, th))
        if len(modes) >= max_models:
            break

    nlls = np.array([item[0] for item in modes], dtype=np.float64)
    log_w = -(nlls - float(np.min(nlls)))
    w = np.exp(np.maximum(log_w, -50.0))
    w /= float(np.sum(w))

    selected = [(float(w[i]), modes[i][1]) for i in range(len(modes)) if w[i] >= 0.05]
    if not selected:
        selected = [(1.0, modes[0][1])]
    else:
        w_sum = sum(p[0] for p in selected)
        selected = [(p[0] / w_sum, p[1]) for p in selected]
    return selected


def suggest(X_observed, y_observed, X_pending, seed):
    rng = np.random.default_rng(seed)
    m = len(X_pending)
    if m <= 1:
        return 0

    Xo_w, Xp_w, l0 = _transform_features(X_observed, X_pending)
    if Xo_w is None:
        return int(rng.integers(m))

    y_norm, is_constant = _warp_targets(y_observed)
    k, d_eff = Xo_w.shape
    batch_size = 4096

    if is_constant:
        theta_prior = np.concatenate((np.full(d_eff, math.log(l0)), [math.log(1e-4)]))
        cache = _build_gp_cache(theta_prior, Xo_w, y_norm)
        scores = np.empty(m, dtype=np.float64)
        for start in range(0, m, batch_size):
            end = min(start + batch_size, m)
            _, sigma = _gp_predict(cache, Xo_w, Xp_w[start:end])
            scores[start:end] = sigma
    else:
        max_models = 1 if m > 20_000 else 3
        ensemble = _fit_gp_ensemble(Xo_w, y_norm, l0, max_models=max_models)
        caches = [(math.log(w), _build_gp_cache(th, Xo_w, y_norm)) for w, th in ensemble]

        best_idx = int(np.argmax(y_norm))
        trials_done = max(0, k - 5)
        stale = trials_done if best_idx < 5 else (k - 1) - best_idx
        rem_frac = max(0.0, 1.0 - trials_done / 24.0)
        xi = 0.05 * min(max(0, stale - 2), 6) * rem_frac
        f_target = float(np.max(y_norm)) + xi

        scores = np.empty(m, dtype=np.float64)
        for start in range(0, m, batch_size):
            end = min(start + batch_size, m)
            Xb = Xp_w[start:end]
            if len(caches) == 1:
                _, cache = caches[0]
                mu, sigma = _gp_predict(cache, Xo_w, Xb)
                scores[start:end] = _log_ei(mu, sigma, f_target)
            else:
                acc = None
                for log_w, cache in caches:
                    mu, sigma = _gp_predict(cache, Xo_w, Xb)
                    term = log_w + _log_ei(mu, sigma, f_target)
                    acc = term if acc is None else np.logaddexp(acc, term)
                scores[start:end] = acc

    scores = np.where(np.isfinite(scores), scores, -np.inf)
    best_val = float(np.max(scores))
    if not math.isfinite(best_val):
        return int(rng.integers(m))
    tol = 1e-12 * max(1.0, abs(best_val))
    tied = np.flatnonzero(scores >= best_val - tol)
    if len(tied) == 1:
        return int(tied[0])
    return int(tied[int(rng.integers(len(tied)))])
