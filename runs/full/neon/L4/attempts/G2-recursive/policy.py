"""Generation 2 search policy: Dual-Geometry Copula-Warped Hierarchical ARD Student-t GP-EI.

Improves on G1 by addressing input-distribution compression (e.g., log-scaled or
heavily skewed hyperparameters linearly scaled to [0, 1]):
  * Computes the transductive marginal empirical CDF (mid-rank copula transform)
    of every active feature across the full configuration pool (X_observed union
    X_pending), automatically uncompressing skewed/log-scale axes and balancing
    continuous, discrete, and binary feature scales.
  * Uses the copula-warped geometry for flat-target space-filling so exploration
    covers the populated configuration density instead of sparse coordinate tails.
  * When any active feature is nonlinearly distributed (Pearson correlation
    between raw and CDF coordinates < 0.985), fits Ordinary Kriging Matérn-5/2
    REML-MAP ARD GPs in both copula-warped and linear geometries and combines
    their Student-t Log-Expected Improvements via exact Bayesian Model Averaging
    (log-sum-exp weighted by comparable REML-MAP marginal log-posteriors).
"""
import math
import numpy as np
from scipy.linalg import solve_triangular
from scipy.optimize import minimize
from scipy.special import betainc, gammaln, ndtri
from scipy.stats import rankdata

SQRT5 = math.sqrt(5.0)
FIVE_THIRDS = 5.0 / 3.0
SIGMA_THETA = 1.2
SIGMA_ARD = 0.8
MU_LOG_ETA = math.log(1e-3)
SIGMA_LOG_ETA = 2.5
LOG_ETA_BOUNDS = (math.log(1e-6), math.log(0.5))
PRED_BATCH = 8192
DUAL_GEOM_CORR_THRESH = 0.985
BMA_LOG_WEIGHT_CUTOFF = -14.0
CDF_SUBSAMPLE_N = 4096


def _matern52_corr(D2):
    D2_pos = np.maximum(D2, 0.0)
    r = np.sqrt(D2_pos)
    sr = SQRT5 * r
    return (1.0 + sr + FIVE_THIRDS * D2_pos) * np.exp(-sr)


def _cholesky_safe(R, eta):
    k = R.shape[0]
    diag_idx = np.diag_indices(k)
    for extra in (0.0, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2):
        C = R.copy()
        C[diag_idx] += eta + extra
        try:
            return np.linalg.cholesky(C), eta + extra
        except np.linalg.LinAlgError:
            continue
    return np.eye(k, dtype=float) * math.sqrt(1.0 + eta), eta


def _compute_cdf_features(Xo, Xp, rng):
    k, d = Xo.shape
    m = Xp.shape[0]
    n = k + m
    X_all = np.vstack((Xo, Xp))
    U_all = np.empty((n, d), dtype=float)
    min_corr = 1.0
    sum_var_cdf = 0.0

    use_subsample = (n > 16384) and (n * d > 2000000)
    if use_subsample:
        sub_idx = rng.choice(n, size=CDF_SUBSAMPLE_N, replace=False)

    inv_n = 1.0 / float(n)
    for j in range(d):
        col = X_all[:, j]
        if use_subsample:
            ref = np.sort(col[sub_idx])
            left = np.searchsorted(ref, col, side="left")
            right = np.searchsorted(ref, col, side="right")
            u = 0.5 * (left + right) / float(len(ref))
        else:
            ranks = rankdata(col, method="average")
            u = (ranks - 0.5) * inv_n
        U_all[:, j] = u

        dx = col - float(np.mean(col))
        du = u - float(np.mean(u))
        du_sq = float(np.dot(du, du))
        sum_var_cdf += du_sq * inv_n
        denom = math.sqrt(float(np.dot(dx, dx)) * du_sq)
        if denom > 1e-15:
            r = float(np.dot(dx, du)) / denom
            if r < min_corr:
                min_corr = r

    l0_cdf = math.sqrt(max(2.0 * sum_var_cdf, 1e-4))
    return U_all[:k], U_all[k:], l0_cdf, min_corr


def _transform_targets(y):
    y_std = float(np.std(y))
    y_ptp = float(np.ptp(y))
    if y_std <= 1e-15 or y_ptp <= 1e-15 * max(1.0, float(np.max(np.abs(y)))):
        return None, None

    q25, q50, q75 = np.percentile(y, [25.0, 50.0, 75.0])
    iqr = float(q75 - q25)
    upper = float(np.max(y) - q50)
    scale = max(iqr / 1.3489795, 0.5 * upper)
    if scale <= 1e-15:
        scale = y_std

    u = (y - q50) / scale
    u = np.where(u < -1.5, -1.5 - 1.5 * np.tanh((-1.5 - u) / 1.5), u)
    u_std = float(np.std(u))
    if u_std <= 1e-15:
        y_val = (y - float(np.mean(y))) / y_std
    else:
        y_val = (u - float(np.mean(u))) / u_std

    ranks = rankdata(y, method="average")
    p = (ranks - 0.375) / (len(y) + 0.25)
    z = ndtri(np.clip(p, 1e-9, 1.0 - 1e-9))
    z_std = float(np.std(z))
    if z_std <= 1e-15:
        y_rank = y_val
    else:
        y_rank = (z - float(np.mean(z))) / z_std

    return y_val, y_rank


def _fit_gp(Xo, y, log_l0):
    k, d = Xo.shape
    diff = Xo[:, None, :] - Xo[None, :, :]
    d_sq = diff * diff
    d_sq_sum = np.sum(d_sq, axis=2)
    ones = np.ones(k, dtype=float)
    diag_idx = np.diag_indices(k)
    eye_k = np.eye(k, dtype=float)
    nu = max(float(k - 1), 2.0)

    def iso_obj(params):
        theta0 = float(params[0])
        log_eta = float(params[1])
        inv_l2 = math.exp(-2.0 * theta0)
        D2 = np.maximum(d_sq_sum * inv_l2, 0.0)
        r = np.sqrt(D2)
        sr = SQRT5 * r
        exp_sr = np.exp(-sr)
        C = (1.0 + sr + FIVE_THIRDS * D2) * exp_sr
        eta = math.exp(log_eta)
        C[diag_idx] += eta
        try:
            L = np.linalg.cholesky(C)
        except np.linalg.LinAlgError:
            return 1e12, np.zeros(2, dtype=float)

        uy = solve_triangular(L, y, lower=True)
        u1 = solve_triangular(L, ones, lower=True)
        s11 = float(np.dot(u1, u1))
        m_hat = float(np.dot(u1, uy)) / s11
        ur = uy - m_hat * u1
        sf2 = max(float(np.dot(ur, ur)) / nu, 1e-12)

        nll = 0.5 * nu * math.log(sf2) + float(np.sum(np.log(np.diag(L)))) + 0.5 * math.log(s11)

        alpha = solve_triangular(L, ur, lower=True, trans="T")
        w = solve_triangular(L, u1, lower=True, trans="T")
        Linv = solve_triangular(L, eye_k, lower=True)
        P = Linv.T @ Linv - np.outer(w, w) / s11
        W = 0.5 * (P - np.outer(alpha, alpha) / sf2)

        G = W * (FIVE_THIRDS * (1.0 + sr) * exp_sr)
        g_theta0 = float(np.sum(G * D2))
        g_log_eta = eta * float(np.trace(W))

        dt = theta0 - log_l0
        de = log_eta - MU_LOG_ETA
        nll += 0.5 * (dt / SIGMA_THETA) ** 2 + 0.5 * (de / SIGMA_LOG_ETA) ** 2
        g_theta0 += dt / (SIGMA_THETA * SIGMA_THETA)
        g_log_eta += de / (SIGMA_LOG_ETA * SIGMA_LOG_ETA)
        return nll, np.array([g_theta0, g_log_eta], dtype=float)

    theta_bounds = (log_l0 - 3.5, log_l0 + 3.5)
    iso_bounds = [theta_bounds, LOG_ETA_BOUNDS]

    best_val = math.inf
    best_iso = np.array([log_l0, MU_LOG_ETA], dtype=float)
    for d_th in (-1.2, -0.4, 0.4, 1.2):
        th_init = min(max(log_l0 + d_th, theta_bounds[0]), theta_bounds[1])
        for eta_init in (math.log(1e-3), math.log(5e-2)):
            cand = np.array([th_init, eta_init], dtype=float)
            val, _ = iso_obj(cand)
            if val < best_val:
                best_val = val
                best_iso = cand

    try:
        res_iso = minimize(
            iso_obj,
            best_iso,
            method="L-BFGS-B",
            jac=True,
            bounds=iso_bounds,
            options={"maxiter": 25, "ftol": 1e-9},
        )
        val_iso, _ = iso_obj(res_iso.x)
        if np.isfinite(val_iso) and val_iso < best_val:
            best_val = val_iso
            best_iso = np.asarray(res_iso.x, dtype=float)
    except Exception:
        pass

    theta0 = float(best_iso[0])
    delta = np.zeros(d, dtype=float)
    log_eta = float(best_iso[1])

    if 1 < d <= 200:
        def ard_obj(params):
            th0 = float(params[0])
            dlt = params[1 : 1 + d]
            l_eta = float(params[1 + d])
            inv_l2 = np.exp(-2.0 * (th0 + dlt))
            D2 = np.maximum(d_sq @ inv_l2, 0.0)
            r = np.sqrt(D2)
            sr = SQRT5 * r
            exp_sr = np.exp(-sr)
            C = (1.0 + sr + FIVE_THIRDS * D2) * exp_sr
            eta_cur = math.exp(l_eta)
            C[diag_idx] += eta_cur
            try:
                L = np.linalg.cholesky(C)
            except np.linalg.LinAlgError:
                return 1e12, np.zeros(d + 2, dtype=float)

            uy = solve_triangular(L, y, lower=True)
            u1 = solve_triangular(L, ones, lower=True)
            s11 = float(np.dot(u1, u1))
            m_hat = float(np.dot(u1, uy)) / s11
            ur = uy - m_hat * u1
            sf2 = max(float(np.dot(ur, ur)) / nu, 1e-12)

            nll = 0.5 * nu * math.log(sf2) + float(np.sum(np.log(np.diag(L)))) + 0.5 * math.log(s11)

            alpha = solve_triangular(L, ur, lower=True, trans="T")
            w = solve_triangular(L, u1, lower=True, trans="T")
            Linv = solve_triangular(L, eye_k, lower=True)
            P = Linv.T @ Linv - np.outer(w, w) / s11
            W = 0.5 * (P - np.outer(alpha, alpha) / sf2)

            G = W * (FIVE_THIRDS * (1.0 + sr) * exp_sr)
            g_log_l = np.tensordot(G, d_sq, axes=([0, 1], [0, 1])) * inv_l2
            g_theta0 = float(np.sum(g_log_l))
            g_delta = g_log_l
            g_log_eta = eta_cur * float(np.trace(W))

            dt = th0 - log_l0
            de = l_eta - MU_LOG_ETA
            nll += (
                0.5 * (dt / SIGMA_THETA) ** 2
                + 0.5 * float(np.sum((dlt / SIGMA_ARD) ** 2))
                + 0.5 * (de / SIGMA_LOG_ETA) ** 2
            )
            g_theta0 += dt / (SIGMA_THETA * SIGMA_THETA)
            g_delta = g_delta + dlt / (SIGMA_ARD * SIGMA_ARD)
            g_log_eta += de / (SIGMA_LOG_ETA * SIGMA_LOG_ETA)

            grad = np.empty(d + 2, dtype=float)
            grad[0] = g_theta0
            grad[1 : 1 + d] = g_delta
            grad[1 + d] = g_log_eta
            return nll, grad

        x0_ard = np.zeros(d + 2, dtype=float)
        x0_ard[0] = theta0
        x0_ard[1 + d] = log_eta
        ard_bounds = [theta_bounds] + [(-3.5, 4.5)] * d + [LOG_ETA_BOUNDS]
        maxiter_ard = 35 if d <= 50 else 20
        try:
            res_ard = minimize(
                ard_obj,
                x0_ard,
                method="L-BFGS-B",
                jac=True,
                bounds=ard_bounds,
                options={"maxiter": maxiter_ard, "ftol": 1e-9},
            )
            val_ard, _ = ard_obj(res_ard.x)
            if np.isfinite(val_ard) and val_ard < best_val:
                best_ard = np.asarray(res_ard.x, dtype=float)
                theta0 = float(best_ard[0])
                delta = best_ard[1 : 1 + d].copy()
                log_eta = float(best_ard[1 + d])
        except Exception:
            pass

    log_l = theta0 + delta
    eta = math.exp(log_eta)
    inv_l = np.exp(-log_l)
    D2 = np.maximum(d_sq @ (inv_l * inv_l), 0.0)
    R = _matern52_corr(D2)
    L, eta_eff = _cholesky_safe(R, eta)

    uy = solve_triangular(L, y, lower=True)
    u1 = solve_triangular(L, ones, lower=True)
    s11 = float(np.dot(u1, u1))
    m_hat = float(np.dot(u1, uy)) / s11
    ur = uy - m_hat * u1
    sf2 = max(float(np.dot(ur, ur)) / nu, 1e-12)
    alpha = solve_triangular(L, ur, lower=True, trans="T")
    mu_obs = y - eta_eff * alpha
    f_best = float(np.max(mu_obs))

    dt = theta0 - log_l0
    de = math.log(max(eta_eff, 1e-12)) - MU_LOG_ETA
    nll = (
        0.5 * nu * math.log(sf2)
        + float(np.sum(np.log(np.maximum(np.diag(L), 1e-300))))
        + 0.5 * math.log(max(s11, 1e-300))
        + 0.5 * (dt / SIGMA_THETA) ** 2
        + 0.5 * float(np.sum((delta / SIGMA_ARD) ** 2))
        + 0.5 * (de / SIGMA_LOG_ETA) ** 2
    )
    if not np.isfinite(nll):
        nll = 1e12

    return {
        "Xo": Xo,
        "inv_l": inv_l,
        "L": L,
        "u1": u1,
        "ur": ur,
        "s11": s11,
        "m_hat": m_hat,
        "sf2": sf2,
        "f_best": f_best,
        "nu": nu,
        "nll": nll,
    }


def _predict_gp(gp, Xp):
    m = Xp.shape[0]
    inv_l = gp["inv_l"]
    Xos = gp["Xo"] * inv_l[None, :]
    xos_norm2 = np.sum(Xos * Xos, axis=1)
    L = gp["L"]
    u1 = gp["u1"]
    ur = gp["ur"]
    s11 = gp["s11"]
    m_hat = gp["m_hat"]
    sf2 = gp["sf2"]

    mu = np.empty(m, dtype=float)
    scale = np.empty(m, dtype=float)
    for start in range(0, m, PRED_BATCH):
        end = min(start + PRED_BATCH, m)
        Xps = Xp[start:end] * inv_l[None, :]
        xps_norm2 = np.sum(Xps * Xps, axis=1)
        D2 = xps_norm2[:, None] + xos_norm2[None, :] - 2.0 * (Xps @ Xos.T)
        K_star = _matern52_corr(D2)
        V = solve_triangular(L, K_star.T, lower=True)
        mu[start:end] = m_hat + ur @ V
        v2 = np.sum(V * V, axis=0)
        u1v = u1 @ V
        var = sf2 * np.maximum(1.0 - v2 + ((1.0 - u1v) ** 2) / s11, 0.0)
        scale[start:end] = np.sqrt(var)
    return mu, scale


def _student_t_log_ei(mu, scale, f_best, nu):
    m = len(mu)
    log_ei = np.full(m, -math.inf, dtype=float)
    pos_s = scale > 1e-12

    zero_s = ~pos_s
    if np.any(zero_s):
        diff0 = mu[zero_s] - f_best
        imp = diff0 > 0.0
        if np.any(imp):
            idx = np.flatnonzero(zero_s)[imp]
            log_ei[idx] = np.log(diff0[imp])

    if not np.any(pos_s):
        return log_ei

    s = scale[pos_s]
    diff = mu[pos_s] - f_best
    z = diff / s
    res = np.empty_like(z)

    hi = z > 1e6
    if np.any(hi):
        res[hi] = np.log(diff[hi])

    mid = ~hi
    if np.any(mid):
        zm = z[mid]
        sm = s[mid]
        log_c = float(gammaln(0.5 * (nu + 1.0)) - gammaln(0.5 * nu)) - 0.5 * math.log(nu * math.pi)
        tail_const = log_c + 0.5 * (nu + 1.0) * math.log(nu) - math.log(nu * (nu - 1.0))

        extreme_neg = zm < -500.0
        res_mid = np.empty_like(zm)
        if np.any(extreme_neg):
            a = -zm[extreme_neg]
            res_mid[extreme_neg] = np.log(sm[extreme_neg]) + tail_const - (nu - 1.0) * np.log(a)

        norm_mask = ~extreme_neg
        if np.any(norm_mask):
            zn = zm[norm_mask]
            sn = sm[norm_mask]
            z2 = zn * zn
            x_beta = nu / (nu + z2)
            half_ib = 0.5 * betainc(0.5 * nu, 0.5, x_beta)
            cdf = np.where(zn <= 0.0, half_ib, 1.0 - half_ib)
            pdf = np.exp(log_c - 0.5 * (nu + 1.0) * np.log1p(z2 / nu))
            unit = zn * cdf + ((nu + z2) / (nu - 1.0)) * pdf

            safe = unit > 1e-250
            out_n = np.empty_like(zn)
            if np.any(safe):
                out_n[safe] = np.log(sn[safe]) + np.log(unit[safe])
            if np.any(~safe):
                a = np.maximum(-zn[~safe], 1.0)
                out_n[~safe] = np.log(sn[~safe]) + tail_const - (nu - 1.0) * np.log(a)
            res_mid[norm_mask] = out_n
        res[mid] = res_mid

    log_ei[pos_s] = res
    return log_ei


def _eval_target_log_ei(geoms, y_target):
    fits = []
    for Xo_g, Xp_g, log_l0_g in geoms:
        gp = _fit_gp(Xo_g, y_target, log_l0_g)
        fits.append((gp, Xp_g))

    if len(fits) == 1:
        gp, Xp_g = fits[0]
        mu, sc = _predict_gp(gp, Xp_g)
        return _student_t_log_ei(mu, sc, gp["f_best"], gp["nu"])

    nlls = [gp["nll"] for gp, _ in fits]
    min_nll = min(nlls)
    log_w = [-(val - min_nll) for val in nlls]
    log_z = log_w[0]
    for lw in log_w[1:]:
        log_z = float(np.logaddexp(log_z, lw))
    log_w = [lw - log_z for lw in log_w]

    score = None
    for lw, (gp, Xp_g) in zip(log_w, fits):
        if lw < BMA_LOG_WEIGHT_CUTOFF:
            continue
        mu, sc = _predict_gp(gp, Xp_g)
        lei = _student_t_log_ei(mu, sc, gp["f_best"], gp["nu"])
        term = lw + lei
        if score is None:
            score = term
        else:
            score = np.logaddexp(score, term)
    return score


def _space_filling_pick(Xo, Xp, l0, rng):
    k = Xo.shape[0]
    m = Xp.shape[0]
    inv_l = 1.0 / max(l0, 1e-3)
    Xos = Xo * inv_l
    xos_norm2 = np.sum(Xos * Xos, axis=1)
    D2_oo = xos_norm2[:, None] + xos_norm2[None, :] - 2.0 * (Xos @ Xos.T)
    R = _matern52_corr(D2_oo)
    L, _ = _cholesky_safe(R, 1e-4)
    ones = np.ones(k, dtype=float)
    u1 = solve_triangular(L, ones, lower=True)
    s11 = float(np.dot(u1, u1))

    var = np.empty(m, dtype=float)
    for start in range(0, m, PRED_BATCH):
        end = min(start + PRED_BATCH, m)
        Xps = Xp[start:end] * inv_l
        xps_norm2 = np.sum(Xps * Xps, axis=1)
        D2 = xps_norm2[:, None] + xos_norm2[None, :] - 2.0 * (Xps @ Xos.T)
        K_star = _matern52_corr(D2)
        V = solve_triangular(L, K_star.T, lower=True)
        v2 = np.sum(V * V, axis=0)
        u1v = u1 @ V
        var[start:end] = np.maximum(1.0 - v2 + ((1.0 - u1v) ** 2) / s11, 0.0)

    best_var = float(np.max(var))
    if not np.isfinite(best_var):
        return int(rng.integers(m))
    tol = max(1e-12, 1e-12 * abs(best_var))
    candidates = np.flatnonzero(var >= best_var - tol)
    if len(candidates) == 1:
        return int(candidates[0])
    return int(candidates[int(rng.integers(len(candidates)))])


def _select_argmax(score, rng):
    best = float(np.max(score))
    if not np.isfinite(best):
        return None
    tol = max(1e-12, 1e-12 * abs(best))
    candidates = np.flatnonzero(score >= best - tol)
    if len(candidates) == 1:
        return int(candidates[0])
    return int(candidates[int(rng.integers(len(candidates)))])


def suggest(X_observed, y_observed, X_pending, seed):
    Xo = np.nan_to_num(np.asarray(X_observed, dtype=float), nan=0.0, posinf=1.0, neginf=0.0)
    Xp = np.nan_to_num(np.asarray(X_pending, dtype=float), nan=0.0, posinf=1.0, neginf=0.0)
    y = np.asarray(y_observed, dtype=float).ravel()

    if Xo.ndim == 1:
        Xo = Xo[:, None]
    if Xp.ndim == 1:
        Xp = Xp[:, None]

    k, d = Xo.shape
    m = Xp.shape[0]
    if m <= 1:
        return 0
    rng = np.random.default_rng(seed)
    if d == 0 or k < 2:
        return int(rng.integers(m))

    finite_y = np.isfinite(y)
    if not np.all(finite_y):
        fill = float(np.min(y[finite_y])) if np.any(finite_y) else 0.0
        y = np.where(finite_y, y, fill)

    n_tot = float(k + m)
    col_mean = (np.sum(Xo, axis=0) + np.sum(Xp, axis=0)) / n_tot
    col_var = (
        np.sum((Xo - col_mean) ** 2, axis=0) + np.sum((Xp - col_mean) ** 2, axis=0)
    ) / n_tot
    active = col_var > 1e-12
    if not np.any(active):
        return int(rng.integers(m))

    Xo_lin = Xo[:, active]
    Xp_lin = Xp[:, active]
    l0_lin = math.sqrt(max(2.0 * float(np.sum(col_var[active])), 1e-4))
    Xo_cdf, Xp_cdf, l0_cdf, min_corr = _compute_cdf_features(Xo_lin, Xp_lin, rng)

    y_val, y_rank = _transform_targets(y)
    if y_val is None:
        return _space_filling_pick(Xo_cdf, Xp_cdf, l0_cdf, rng)

    geoms = [(Xo_cdf, Xp_cdf, math.log(l0_cdf))]
    if min_corr < DUAL_GEOM_CORR_THRESH:
        geoms.append((Xo_lin, Xp_lin, math.log(l0_lin)))

    try:
        score = _eval_target_log_ei(geoms, y_val)

        corr = float(np.dot(y_val, y_rank)) / float(k)
        if corr < 0.995:
            score_r = _eval_target_log_ei(geoms, y_rank)
            score = 0.5 * (score + score_r)

        idx = _select_argmax(score, rng)
        if idx is not None:
            return idx
    except Exception:
        pass

    return _space_filling_pick(Xo_cdf, Xp_cdf, l0_cdf, rng)
