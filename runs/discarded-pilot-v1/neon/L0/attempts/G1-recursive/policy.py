"""Generation 1 search policy: Warped Bayesian Model-Averaged GP with Log-EI.

Replaces nearest-neighbour Voronoi sampling with a calibrated Gaussian Process
Bayesian optimization policy using NumPy and SciPy:

  * Target warping: blends an asymmetric lower-tail-compressed value score
    (preserving positive breakthroughs while bounding catastrophic negative
    outliers) with a tie-preserving normal-score rank transform.
  * Flat warm-start fallback: when all observed scores are identical, selects
    the pending configuration with maximum prior-conditioned GP variance
    (sequential space-filling exploration).
  * Surrogate ensemble: fits three REML-MAP Matérn GPs (Isotropic 5/2, ARD 5/2,
    ARD 3/2) with dimension-scaled LogNormal lengthscale priors centered at
    0.5 * sqrt(d_eff), so unobserved feature columns keep exploratory variance
    and high-dimensional ARD remains regularized. Models are weighted via exact
    Universal Kriging leave-one-out log predictive density.
  * Acquisition: underflow-free Log-Expected Improvement over the denoised
    incumbent max(mu_obs), combined across models via log-sum-exp in chunked
    passes linear in len(X_pending).
"""
import math
import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from scipy.optimize import minimize
from scipy.special import erfcx, ndtr, ndtri
from scipy.stats import rankdata

SQRT3 = math.sqrt(3.0)
SQRT5 = math.sqrt(5.0)
INV_SQRT2 = 1.0 / math.sqrt(2.0)
INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)
LOG_SQRT_2PI = 0.5 * math.log(2.0 * math.pi)
LOG_2PI = math.log(2.0 * math.pi)
CHUNK_SIZE = 8192


def _safe_cholesky(C):
    k = C.shape[0]
    try:
        return cho_factor(C, lower=True, check_finite=False)
    except np.linalg.LinAlgError:
        pass
    jitter = 1e-6
    eye = np.eye(k, dtype=np.float64)
    for _ in range(6):
        try:
            return cho_factor(C + jitter * eye, lower=True, check_finite=False)
        except np.linalg.LinAlgError:
            jitter *= 10.0
    diag = np.maximum(np.diag(C), 1.0)
    return cho_factor(np.diag(diag), lower=True, check_finite=False)


def _transform_y(y):
    y = np.asarray(y, dtype=np.float64).ravel()
    finite = np.isfinite(y)
    if not np.any(finite):
        return None
    if not np.all(finite):
        y = y.copy()
        y_fin = y[finite]
        lo = float(np.min(y_fin))
        hi = float(np.max(y_fin))
        span = max(hi - lo, 1.0)
        y[np.isnan(y) | np.isneginf(y)] = lo - span
        y[np.isposinf(y)] = hi + span

    y_min = float(np.min(y))
    y_max = float(np.max(y))
    if y_max - y_min <= 1e-12 * max(1.0, abs(y_max), abs(y_min)):
        return None

    med = float(np.median(y))
    q75 = float(np.percentile(y, 75))
    upper_scale = max(q75 - med, 0.5 * (y_max - med))
    if upper_scale <= 1e-12 * max(1.0, abs(y_max), abs(y_min)):
        q25 = float(np.percentile(y, 25))
        scale = max(med - q25, 0.25 * (y_max - y_min))
    else:
        scale = upper_scale

    diff = (y - med) / scale
    v = diff.copy()
    neg = diff < 0.0
    if np.any(neg):
        dn = -diff[neg]
        v[neg] = -dn / (1.0 + dn / 3.0)
    v_std = float(np.std(v))
    if v_std > 1e-12:
        z_val = (v - float(np.mean(v))) / v_std
    else:
        z_val = np.zeros_like(v)

    ranks = rankdata(y, method="average")
    u = np.clip((ranks - 0.5) / len(y), 1e-6, 1.0 - 1e-6)
    zr = ndtri(u)
    zr_std = float(np.std(zr))
    if zr_std > 1e-12:
        z_rank = (zr - float(np.mean(zr))) / zr_std
    else:
        z_rank = np.zeros_like(zr)

    z = 0.5 * z_val + 0.5 * z_rank
    z_std = float(np.std(z))
    if z_std <= 1e-12:
        return None
    return (z - float(np.mean(z))) / z_std


def _kernel_and_deriv(r_sq, kernel_type):
    r = np.sqrt(r_sq)
    if kernel_type == "m52":
        s5r = SQRT5 * r
        exp_s = np.exp(-s5r)
        R = (1.0 + s5r + (5.0 / 3.0) * r_sq) * exp_s
        dR = (5.0 / 3.0) * (1.0 + s5r) * exp_s
    else:
        s3r = SQRT3 * r
        exp_s = np.exp(-s3r)
        R = (1.0 + s3r) * exp_s
        dR = 3.0 * exp_s
    return R, dR


def _fit_gp(D_sq_flat, D_iso, z, d_eff, kernel_type, isotropic, starts):
    k = len(z)
    mu_l = math.log(0.5 * math.sqrt(d_eff))
    var_l = 1.44
    mu_eta = math.log(1e-3)
    var_eta = 4.0
    l_lo, l_hi = mu_l - 3.5, mu_l + 3.0
    eta_lo, eta_hi = math.log(1e-5), math.log(0.5)

    n_l = 1 if isotropic else d_eff
    bounds = [(l_lo, l_hi)] * n_l + [(eta_lo, eta_hi)]
    eye_k = np.eye(k, dtype=np.float64)
    diag_idx = np.diag_indices(k)
    maxiter = 25 if (not isotropic and d_eff > 50) else 35

    def nll_and_grad(theta):
        if not np.all(np.isfinite(theta)):
            return 1e10, np.zeros_like(theta)
        eta = math.exp(float(theta[-1]))
        if isotropic:
            inv_l2 = math.exp(-2.0 * float(theta[0]))
            r_sq = inv_l2 * D_iso
        else:
            inv_l2 = np.exp(-2.0 * theta[:-1])
            r_sq = (D_sq_flat @ inv_l2).reshape(k, k)
        np.maximum(r_sq, 0.0, out=r_sq)

        R, dR = _kernel_and_deriv(r_sq, kernel_type)
        C = R.copy()
        C[diag_idx] += eta
        try:
            L, _ = cho_factor(C, lower=True, check_finite=False)
        except np.linalg.LinAlgError:
            return 1e10, np.zeros_like(theta)

        diag_L = np.diag(L)
        if np.any(diag_L <= 0.0) or not np.all(np.isfinite(diag_L)):
            return 1e10, np.zeros_like(theta)
        logdet = 2.0 * float(np.sum(np.log(diag_L)))

        L_inv = solve_triangular(L, eye_k, lower=True, check_finite=False)
        C_inv = L_inv.T @ L_inv
        v = C_inv.sum(axis=1)
        s1 = float(np.sum(v))
        if s1 <= 1e-12 or not math.isfinite(s1):
            return 1e10, np.zeros_like(theta)

        hat_mu = float(np.dot(v, z)) / s1
        e = z - hat_mu
        alpha = C_inv @ e
        q = float(np.dot(e, alpha))
        if q <= 1e-12 or not math.isfinite(q):
            return 1e10, np.zeros_like(theta)

        nll = 0.5 * (logdet + math.log(s1) + (k - 1) * math.log(q))
        W = C_inv - np.outer(v, v) / s1 - ((k - 1) / q) * np.outer(alpha, alpha)
        wd = 0.5 * (W * dR)
        grad_eta = 0.5 * eta * float(np.trace(W))

        diff_l = theta[:-1] - mu_l
        diff_eta = float(theta[-1]) - mu_eta
        loss = (
            nll
            + 0.5 * float(np.dot(diff_l, diff_l)) / var_l
            + 0.5 * (diff_eta * diff_eta) / var_eta
        )
        grad = np.empty_like(theta)
        if isotropic:
            grad[0] = float(np.sum(wd * r_sq)) + float(diff_l[0]) / var_l
        else:
            grad[:-1] = inv_l2 * (wd.ravel() @ D_sq_flat) + diff_l / var_l
        grad[-1] = grad_eta + diff_eta / var_eta
        if not math.isfinite(loss) or not np.all(np.isfinite(grad)):
            return 1e10, np.zeros_like(theta)
        return loss, grad

    best_theta = np.concatenate([np.full(n_l, mu_l), [mu_eta]])
    best_loss, _ = nll_and_grad(best_theta)

    lo_vec = np.array([b[0] for b in bounds], dtype=np.float64)
    hi_vec = np.array([b[1] for b in bounds], dtype=np.float64)
    for x0 in starts:
        x0_c = np.clip(np.asarray(x0, dtype=np.float64), lo_vec, hi_vec)
        try:
            res = minimize(
                nll_and_grad,
                x0_c,
                method="L-BFGS-B",
                jac=True,
                bounds=bounds,
                options={"maxiter": maxiter, "ftol": 1e-7},
            )
            if (
                np.all(np.isfinite(res.x))
                and math.isfinite(float(res.fun))
                and float(res.fun) < best_loss
            ):
                best_loss = float(res.fun)
                best_theta = res.x.copy()
        except Exception:
            continue

    eta = math.exp(float(best_theta[-1]))
    if isotropic:
        ell_scalar = math.exp(float(best_theta[0]))
        ell = np.full(d_eff, ell_scalar, dtype=np.float64)
        r_sq = (1.0 / (ell_scalar * ell_scalar)) * D_iso
    else:
        ell = np.exp(best_theta[:-1])
        inv_l2 = 1.0 / (ell * ell)
        r_sq = (D_sq_flat @ inv_l2).reshape(k, k)
    np.maximum(r_sq, 0.0, out=r_sq)

    R, _ = _kernel_and_deriv(r_sq, kernel_type)
    C = R.copy()
    C[diag_idx] += eta
    cf = _safe_cholesky(C)
    L = cf[0]
    L_inv = solve_triangular(L, eye_k, lower=True, check_finite=False)
    C_inv = L_inv.T @ L_inv
    v = C_inv.sum(axis=1)
    s1 = max(float(np.sum(v)), 1e-12)
    hat_mu = float(np.dot(v, z)) / s1
    e = z - hat_mu
    alpha = C_inv @ e
    q = max(float(np.dot(e, alpha)), 1e-12)
    sigma_f2 = max(q / max(k - 1, 1), 1e-8)
    mu_obs = z - eta * alpha
    f_best = float(np.max(mu_obs))

    P_diag = np.maximum(np.diag(C_inv) - (v * v) / s1, 1e-12)
    loo_err = alpha / P_diag
    loo_var = np.maximum(sigma_f2 / P_diag, 1e-12)
    loo_lpd = -0.5 * float(
        np.sum(LOG_2PI + np.log(loo_var) + (loo_err * loo_err) / loo_var)
    )

    return {
        "L": L,
        "alpha": alpha,
        "v": v,
        "s1": s1,
        "hat_mu": hat_mu,
        "sigma_f2": sigma_f2,
        "f_best": f_best,
        "ell": ell,
        "kernel_type": kernel_type,
        "loo_lpd": loo_lpd,
        "theta": best_theta,
    }


def _log_ei(mu, sigma, f_best):
    sigma = np.maximum(sigma, 1e-12)
    z = (mu - f_best) / sigma
    log_h = np.empty_like(z)

    pos = z > 0.0
    mid = (~pos) & (z > -10.0)
    low = z <= -10.0

    if np.any(pos):
        zp = z[pos]
        h_p = zp * ndtr(zp) + INV_SQRT_2PI * np.exp(-0.5 * zp * zp)
        log_h[pos] = np.log(np.maximum(h_p, 1e-300))

    if np.any(mid):
        zm = z[mid]
        inner = INV_SQRT_2PI + 0.5 * zm * erfcx(-zm * INV_SQRT2)
        log_h[mid] = -0.5 * zm * zm + np.log(np.maximum(inner, 1e-300))

    if np.any(low):
        zl = z[low]
        inv_z2 = 1.0 / (zl * zl)
        series = 1.0 + inv_z2 * (-3.0 + inv_z2 * (15.0 - 105.0 * inv_z2))
        log_h[low] = (
            -0.5 * zl * zl
            - LOG_SQRT_2PI
            - 2.0 * np.log(-zl)
            + np.log(np.maximum(series, 1e-300))
        )

    return np.log(sigma) + log_h


def _predict_log_ei(model, Xo, Xp):
    m = Xp.shape[0]
    ell = model["ell"]
    Xo_s = Xo / ell
    xo_norm_sq = np.sum(Xo_s * Xo_s, axis=1)
    L = model["L"]
    alpha = model["alpha"]
    v = model["v"]
    s1 = model["s1"]
    hat_mu = model["hat_mu"]
    sigma_f2 = model["sigma_f2"]
    f_best = model["f_best"]
    is_m52 = model["kernel_type"] == "m52"

    out = np.empty(m, dtype=np.float64)
    for start in range(0, m, CHUNK_SIZE):
        end = min(start + CHUNK_SIZE, m)
        Xp_s = Xp[start:end] / ell
        xp_norm_sq = np.sum(Xp_s * Xp_s, axis=1)
        dist_sq = xp_norm_sq[:, None] + xo_norm_sq[None, :] - 2.0 * (Xp_s @ Xo_s.T)
        np.maximum(dist_sq, 0.0, out=dist_sq)
        r = np.sqrt(dist_sq)
        if is_m52:
            s5r = SQRT5 * r
            K_star = (1.0 + s5r + (5.0 / 3.0) * dist_sq) * np.exp(-s5r)
        else:
            s3r = SQRT3 * r
            K_star = (1.0 + s3r) * np.exp(-s3r)

        mu = hat_mu + K_star @ alpha
        V = solve_triangular(L, K_star.T, lower=True, check_finite=False)
        k_inv_k = np.sum(V * V, axis=0)
        u_term = 1.0 - K_star @ v
        var_ratio = np.maximum(1.0 - k_inv_k, 0.0) + (u_term * u_term) / s1
        sigma = np.sqrt(np.maximum(sigma_f2 * var_ratio, 1e-18))
        out[start:end] = _log_ei(mu, sigma, f_best)
    return out


def _space_filling_scores(Xo, Xp, d_eff):
    k = Xo.shape[0]
    m = Xp.shape[0]
    ell = 0.5 * math.sqrt(d_eff)
    Xo_s = Xo / ell
    xo_norm_sq = np.sum(Xo_s * Xo_s, axis=1)
    dist_sq_o = xo_norm_sq[:, None] + xo_norm_sq[None, :] - 2.0 * (Xo_s @ Xo_s.T)
    np.maximum(dist_sq_o, 0.0, out=dist_sq_o)
    r_o = np.sqrt(dist_sq_o)
    s5r_o = SQRT5 * r_o
    C = (1.0 + s5r_o + (5.0 / 3.0) * dist_sq_o) * np.exp(-s5r_o)
    C[np.diag_indices(k)] += 1e-4

    cf = _safe_cholesky(C)
    L = cf[0]
    v = cho_solve(cf, np.ones(k, dtype=np.float64), check_finite=False)
    s1 = max(float(np.sum(v)), 1e-12)

    out = np.empty(m, dtype=np.float64)
    for start in range(0, m, CHUNK_SIZE):
        end = min(start + CHUNK_SIZE, m)
        Xp_s = Xp[start:end] / ell
        xp_norm_sq = np.sum(Xp_s * Xp_s, axis=1)
        dist_sq = xp_norm_sq[:, None] + xo_norm_sq[None, :] - 2.0 * (Xp_s @ Xo_s.T)
        np.maximum(dist_sq, 0.0, out=dist_sq)
        r = np.sqrt(dist_sq)
        s5r = SQRT5 * r
        K_star = (1.0 + s5r + (5.0 / 3.0) * dist_sq) * np.exp(-s5r)
        V = solve_triangular(L, K_star.T, lower=True, check_finite=False)
        k_inv_k = np.sum(V * V, axis=0)
        u_term = 1.0 - K_star @ v
        out[start:end] = np.maximum(1.0 - k_inv_k, 0.0) + (u_term * u_term) / s1
    return out


def _select_argmax(acq, rng):
    acq = np.where(np.isfinite(acq), acq, -np.inf)
    max_val = float(np.max(acq))
    if not math.isfinite(max_val):
        return int(rng.integers(len(acq)))
    tol = 1e-12 * max(1.0, abs(max_val))
    ties = np.flatnonzero(acq >= max_val - tol)
    if len(ties) == 1:
        return int(ties[0])
    return int(ties[int(rng.integers(len(ties)))])


def suggest(X_observed, y_observed, X_pending, seed):
    rng = np.random.default_rng(seed)
    Xo = np.asarray(X_observed, dtype=np.float64)
    Xp = np.asarray(X_pending, dtype=np.float64)
    y = np.asarray(y_observed, dtype=np.float64).ravel()

    if Xo.ndim == 1:
        Xo = Xo[:, None]
    if Xp.ndim == 1:
        Xp = Xp[:, None]

    m = Xp.shape[0]
    if m <= 1:
        return 0
    k = Xo.shape[0]
    if k == 0:
        return int(rng.integers(m))

    Xo = np.nan_to_num(Xo, nan=0.0, posinf=1.0, neginf=0.0)
    Xp = np.nan_to_num(Xp, nan=0.0, posinf=1.0, neginf=0.0)

    col_min = np.minimum(Xo.min(axis=0), Xp.min(axis=0))
    col_max = np.maximum(Xo.max(axis=0), Xp.max(axis=0))
    active = (col_max - col_min) > 1e-12
    if not np.any(active):
        return int(rng.integers(m))

    Xo = Xo[:, active]
    Xp = Xp[:, active]
    d_eff = Xo.shape[1]

    z = _transform_y(y)
    if z is None or k < 2:
        acq = _space_filling_scores(Xo, Xp, d_eff)
        return _select_argmax(acq, rng)

    diffs = Xo[:, None, :] - Xo[None, :, :]
    D_sq = diffs * diffs
    D_sq_flat = np.ascontiguousarray(D_sq.reshape(k * k, d_eff))
    D_iso = np.sum(D_sq, axis=2)

    mu_l = math.log(0.5 * math.sqrt(d_eff))
    m_iso52 = _fit_gp(
        D_sq_flat,
        D_iso,
        z,
        d_eff,
        "m52",
        True,
        [
            np.array([mu_l, math.log(1e-3)], dtype=np.float64),
            np.array([mu_l - 1.0, math.log(1e-2)], dtype=np.float64),
        ],
    )
    models = [m_iso52]
    l_iso = float(m_iso52["theta"][0])
    eta_iso = float(m_iso52["theta"][1])

    if d_eff == 1:
        m_iso32 = _fit_gp(
            D_sq_flat,
            D_iso,
            z,
            d_eff,
            "m32",
            True,
            [
                np.array([l_iso, eta_iso], dtype=np.float64),
                np.array([mu_l - 0.7, math.log(1e-3)], dtype=np.float64),
            ],
        )
        models.append(m_iso32)
    else:
        ard52_starts = [np.concatenate([np.full(d_eff, l_iso), [eta_iso]])]
        if d_eff <= 80:
            ard52_starts.append(
                np.concatenate([np.full(d_eff, mu_l - 0.7), [math.log(1e-3)]])
            )
        m_ard52 = _fit_gp(D_sq_flat, D_iso, z, d_eff, "m52", False, ard52_starts)
        models.append(m_ard52)

        ard32_starts = [m_ard52["theta"].copy()]
        if d_eff <= 80:
            ard32_starts.append(
                np.concatenate([np.full(d_eff, mu_l - 0.5), [math.log(1e-3)]])
            )
        m_ard32 = _fit_gp(D_sq_flat, D_iso, z, d_eff, "m32", False, ard32_starts)
        models.append(m_ard32)

    loo_scores = np.array([mdl["loo_lpd"] for mdl in models], dtype=np.float64)
    loo_scores = np.where(np.isfinite(loo_scores), loo_scores, -1e9)
    scaled = (loo_scores - float(np.max(loo_scores))) / 2.0
    w = np.exp(np.maximum(scaled, -50.0))
    w_sum = float(np.sum(w))
    w = (w / w_sum) if w_sum > 0.0 else np.full(len(models), 1.0 / len(models))
    w = 0.85 * w + 0.15 / len(models)
    log_w = np.log(w)

    acq = log_w[0] + _predict_log_ei(models[0], Xo, Xp)
    for idx in range(1, len(models)):
        acq = np.logaddexp(acq, log_w[idx] + _predict_log_ei(models[idx], Xo, Xp))

    return _select_argmax(acq, rng)
