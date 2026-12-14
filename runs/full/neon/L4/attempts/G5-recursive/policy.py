"""Generation 5 search policy: Additive-Interaction BMA-GP with Stagnation-Adaptive Acquisition.

Extends G4's Stagnation-Adaptive Target-Thresholded BMA-GP by enriching each
input view's REML-MAP Bayesian Model Averaging ensemble with an Additive-
Interaction Matérn-3/2 GP kernel (add_mix) alongside the multiplicative
Matérn-5/2 and Matérn-1/2 ARD kernels:
  * K_add_mix(x, x') = (1 - rho) * sum_j w_j k_32(|x_j - x'_j| / l_1d)
                     + rho * k_32(sqrt(sum_j w_j (x_j - x'_j)^2 / l_1d^2))
    sharing softmax feature-relevance weights w = softmax(a) under the same
    heavy-tailed Student-t sparsity prior as ARD, a dimension-normalized 1D
    lengthscale l_1d centered at l0 / sqrt(d), and a learned interaction
    fraction rho = sigmoid(logit_rho) with a conservative Occam penalty.
  * Breaks the conjunctive-distance curse of purely multiplicative kernels in
    medium/high dimensions and conditional discrete-branch spaces, enabling
    early-trial recombination of strong coordinate main effects across separate
    configurations while preserving local interaction interpolation and letting
    REML-MAP BMA fall back cleanly to m52/m12 on pure-interaction landscapes.
  * Retains G4's scale-invariant stagnation detection, progressive observed-
    incumbent anchoring, exact shared-threshold mixture Log-EI (logsumexp),
    dual raw/rank input views, dual value/rank targets, and O(m*k) batched
    prediction with automatic (m*d, d) guards for CPU and memory safety.
"""
import math
import numpy as np
from scipy.linalg import solve_triangular
from scipy.optimize import minimize
from scipy.special import betainc, gammaln, ndtri
from scipy.stats import rankdata

SQRT3 = math.sqrt(3.0)
SQRT5 = math.sqrt(5.0)
FIVE_THIRDS = 5.0 / 3.0
SIGMA_THETA = 1.2
ARD_DF = 3.0
ARD_SCALE = 0.75
ARD_DENOM = ARD_DF * ARD_SCALE * ARD_SCALE
MU_LOG_ETA = math.log(1e-3)
SIGMA_LOG_ETA = 2.5
LOG_ETA_BOUNDS = (math.log(1e-6), math.log(0.5))
MU_LOGIT_RHO = -0.85
SIGMA_LOGIT_RHO = 2.0
LOGIT_RHO_BOUNDS = (-4.5, 2.5)
ADD_OCCAM_PENALTY = 0.5
ADD_MAX_D = 64
ADD_MAX_MD = 500_000
M12_LOG_L_SHIFT = math.log(1.045 / math.log(2.0))
PRED_BATCH = 8192
BMA_WEIGHT_FLOOR = 0.02
STD_FLOOR = 0.05
STALL_IMP_TOL = 0.01


def _kernel_corr(D2, kernel):
    D2_pos = np.maximum(D2, 0.0)
    r = np.sqrt(D2_pos)
    if kernel == "m52":
        sr = SQRT5 * r
        return (1.0 + sr + FIVE_THIRDS * D2_pos) * np.exp(-sr)
    return np.exp(-r)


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


def _count_stall(y_val):
    k = len(y_val)
    if k <= 5:
        return 0
    best_ref = float(np.max(y_val[:5]))
    stall = 0
    for i in range(5, k):
        v = float(y_val[i])
        if v > best_ref + STALL_IMP_TOL:
            best_ref = v
            stall = 0
        else:
            stall += 1
    return stall


def _exploration_kappa(stall):
    if stall < 3:
        return 0.0
    cycle = min((stall - 3) // 3, 3)
    phase = (stall - 3) % 3
    if phase == 0:
        return 0.5 + 0.15 * cycle
    if phase == 1:
        return 1.25 + 0.35 * cycle
    return 0.0


def _pairwise_sq(Xo):
    d = Xo.shape[1]
    if 1 < d <= 200:
        diff = Xo[:, None, :] - Xo[None, :, :]
        d_sq = diff * diff
        d_sq_sum = np.sum(d_sq, axis=2)
    else:
        d_sq = None
        n2 = np.sum(Xo * Xo, axis=1)
        d_sq_sum = np.maximum(n2[:, None] + n2[None, :] - 2.0 * (Xo @ Xo.T), 0.0)
    return d_sq, d_sq_sum


def _build_views(Xo_act, Xp_act):
    k, d_act = Xo_act.shape
    X_all = np.vstack((Xo_act, Xp_act))
    n_tot = X_all.shape[0]

    raw_mean = np.mean(X_all, axis=0)
    raw_std = np.std(X_all, axis=0)
    raw_scale = np.maximum(raw_std, STD_FLOOR)
    X_raw_all = (X_all - raw_mean) / raw_scale

    Xo_raw = X_raw_all[:k]
    Xp_raw = X_raw_all[k:]
    raw_var_sum = float(np.sum(np.var(X_raw_all, axis=0)))
    l0_raw = math.sqrt(max(2.0 * raw_var_sum, 1e-4))
    d_sq_raw, d_sq_sum_raw = _pairwise_sq(Xo_raw)
    views = [(Xo_raw, Xp_raw, d_sq_raw, d_sq_sum_raw, l0_raw, math.log(l0_raw))]

    if n_tot * d_act <= 2_000_000:
        X_rank_all = np.empty_like(X_raw_all)
        max_diff = 0.0
        inv_n = 1.0 / float(n_tot)
        for j in range(d_act):
            col = X_all[:, j]
            c_min = float(np.min(col))
            c_max = float(np.max(col))
            if np.all((col == c_min) | (col == c_max)):
                X_rank_all[:, j] = X_raw_all[:, j]
                continue
            r = rankdata(col, method="average")
            u = (r - 0.5) * inv_n
            u_mean = float(np.mean(u))
            u_std = float(np.std(u))
            u_scale = max(u_std, STD_FLOOR)
            X_rank_all[:, j] = (u - u_mean) / u_scale
            if raw_std[j] > 1e-12 and u_std > 1e-12:
                c_raw = (col - raw_mean[j]) / raw_std[j]
                c_rnk = (u - u_mean) / u_std
                corr_j = float(np.dot(c_raw, c_rnk)) * inv_n
                if 1.0 - corr_j > max_diff:
                    max_diff = 1.0 - corr_j

        if max_diff > 0.015:
            Xo_rank = X_rank_all[:k]
            Xp_rank = X_rank_all[k:]
            rank_var_sum = float(np.sum(np.var(X_rank_all, axis=0)))
            l0_rank = math.sqrt(max(2.0 * rank_var_sum, 1e-4))
            d_sq_rank, d_sq_sum_rank = _pairwise_sq(Xo_rank)
            views.append(
                (Xo_rank, Xp_rank, d_sq_rank, d_sq_sum_rank, l0_rank, math.log(l0_rank))
            )

    return views


def _fit_gp(Xo, d_sq, d_sq_sum, y, log_l0, kernel):
    k, d = Xo.shape
    ones = np.ones(k, dtype=float)
    diag_idx = np.diag_indices(k)
    eye_k = np.eye(k, dtype=float)
    nu = max(float(k - 1), 2.0)
    log_l0_k = log_l0 if kernel == "m52" else log_l0 + M12_LOG_L_SHIFT

    def iso_obj(params):
        theta0 = float(params[0])
        log_eta = float(params[1])
        inv_l2 = math.exp(-2.0 * theta0)
        D2 = np.maximum(d_sq_sum * inv_l2, 0.0)
        r = np.sqrt(D2)
        if kernel == "m52":
            sr = SQRT5 * r
            exp_sr = np.exp(-sr)
            C = (1.0 + sr + FIVE_THIRDS * D2) * exp_sr
        else:
            exp_r = np.exp(-r)
            C = exp_r.copy()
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

        if kernel == "m52":
            G = W * (FIVE_THIRDS * (1.0 + sr) * exp_sr)
            g_theta0 = float(np.sum(G * D2))
        else:
            g_theta0 = float(np.sum(W * (r * exp_r)))
        g_log_eta = eta * float(np.trace(W))

        dt = theta0 - log_l0_k
        de = log_eta - MU_LOG_ETA
        nll += 0.5 * (dt / SIGMA_THETA) ** 2 + 0.5 * (de / SIGMA_LOG_ETA) ** 2
        g_theta0 += dt / (SIGMA_THETA * SIGMA_THETA)
        g_log_eta += de / (SIGMA_LOG_ETA * SIGMA_LOG_ETA)
        return nll, np.array([g_theta0, g_log_eta], dtype=float)

    theta_bounds = (log_l0_k - 3.5, log_l0_k + 3.5)
    iso_bounds = [theta_bounds, LOG_ETA_BOUNDS]

    best_val = math.inf
    best_iso = np.array([log_l0_k, MU_LOG_ETA], dtype=float)
    for d_th in (-1.2, -0.4, 0.4, 1.2):
        th_init = min(max(log_l0_k + d_th, theta_bounds[0]), theta_bounds[1])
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

    theta0_best = float(best_iso[0])
    delta_best = np.zeros(d, dtype=float)
    log_l = np.full(d, theta0_best, dtype=float)
    eta = math.exp(float(best_iso[1]))

    if d_sq is not None:
        def ard_obj(params):
            theta0 = float(params[0])
            delta = params[1 : 1 + d]
            log_eta = float(params[1 + d])
            inv_l2 = np.exp(-2.0 * (theta0 + delta))
            D2 = np.maximum(d_sq @ inv_l2, 0.0)
            r = np.sqrt(D2)
            if kernel == "m52":
                sr = SQRT5 * r
                exp_sr = np.exp(-sr)
                C = (1.0 + sr + FIVE_THIRDS * D2) * exp_sr
            else:
                exp_r = np.exp(-r)
                C = exp_r.copy()
            eta_cur = math.exp(log_eta)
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

            if kernel == "m52":
                G = W * (FIVE_THIRDS * (1.0 + sr) * exp_sr)
            else:
                pos = D2 > 1e-24
                r_safe = np.where(pos, r, 1.0)
                G = W * np.where(pos, exp_r / r_safe, 0.0)
            g_log_l = np.tensordot(G, d_sq, axes=([0, 1], [0, 1])) * inv_l2
            g_theta0 = float(np.sum(g_log_l))
            g_delta = g_log_l
            g_log_eta = eta_cur * float(np.trace(W))

            dt = theta0 - log_l0_k
            de = log_eta - MU_LOG_ETA
            d2_ard = delta * delta
            nll += (
                0.5 * (dt / SIGMA_THETA) ** 2
                + 0.5 * (ARD_DF + 1.0) * float(np.sum(np.log1p(d2_ard / ARD_DENOM)))
                + 0.5 * (de / SIGMA_LOG_ETA) ** 2
            )
            g_theta0 += dt / (SIGMA_THETA * SIGMA_THETA)
            g_delta = g_delta + ((ARD_DF + 1.0) * delta) / (ARD_DENOM + d2_ard)
            g_log_eta += de / (SIGMA_LOG_ETA * SIGMA_LOG_ETA)

            grad = np.empty(d + 2, dtype=float)
            grad[0] = g_theta0
            grad[1 : 1 + d] = g_delta
            grad[1 + d] = g_log_eta
            return nll, grad

        ard_bounds = [theta_bounds] + [(-4.0, 5.0)] * d + [LOG_ETA_BOUNDS]
        maxiter_ard = 30 if d <= 50 else 18

        x0_iso = np.zeros(d + 2, dtype=float)
        x0_iso[0] = best_iso[0]
        x0_iso[1 + d] = best_iso[1]
        ard_starts = [x0_iso]
        if float(best_iso[1]) > math.log(0.015):
            x0_low = np.zeros(d + 2, dtype=float)
            x0_low[0] = min(max(log_l0_k - 0.5, theta_bounds[0]), theta_bounds[1])
            x0_low[1 + d] = MU_LOG_ETA
            ard_starts.append(x0_low)

        for x0_ard in ard_starts:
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
                    best_val = val_ard
                    best_ard = np.asarray(res_ard.x, dtype=float)
                    theta0_best = float(best_ard[0])
                    delta_best = best_ard[1 : 1 + d].copy()
                    log_l = theta0_best + delta_best
                    eta = math.exp(float(best_ard[1 + d]))
            except Exception:
                pass

    inv_l = np.exp(-log_l)
    if d_sq is not None:
        D2 = np.maximum(d_sq @ (inv_l * inv_l), 0.0)
    else:
        D2 = np.maximum(d_sq_sum * float(inv_l[0] * inv_l[0]), 0.0)
    R = _kernel_corr(D2, kernel)
    L, eta_eff = _cholesky_safe(R, eta)

    uy = solve_triangular(L, y, lower=True)
    u1 = solve_triangular(L, ones, lower=True)
    s11 = float(np.dot(u1, u1))
    m_hat = float(np.dot(u1, uy)) / s11
    ur = uy - m_hat * u1
    sf2 = max(float(np.dot(ur, ur)) / nu, 1e-12)
    alpha = solve_triangular(L, ur, lower=True, trans="T")
    mu_obs = y - eta_eff * alpha

    dt_f = theta0_best - log_l0_k
    de_f = math.log(max(eta_eff, 1e-12)) - MU_LOG_ETA
    nll_final = (
        0.5 * nu * math.log(sf2)
        + float(np.sum(np.log(np.diag(L))))
        + 0.5 * math.log(s11)
        + 0.5 * (dt_f / SIGMA_THETA) ** 2
        + 0.5 * (ARD_DF + 1.0) * float(np.sum(np.log1p((delta_best * delta_best) / ARD_DENOM)))
        + 0.5 * (de_f / SIGMA_LOG_ETA) ** 2
    )
    if not np.isfinite(nll_final):
        nll_final = 1e12

    return {
        "Xo": Xo,
        "inv_l": inv_l,
        "L": L,
        "u1": u1,
        "ur": ur,
        "s11": s11,
        "m_hat": m_hat,
        "sf2": sf2,
        "mu_obs": mu_obs,
        "nll": nll_final,
        "nu": nu,
        "kernel": kernel,
    }


def _fit_gp_add(Xo, d_sq, d_sq_sum, y, log_l0):
    k, d = Xo.shape
    ones = np.ones(k, dtype=float)
    diag_idx = np.diag_indices(k)
    eye_k = np.eye(k, dtype=float)
    nu = max(float(k - 1), 2.0)
    log_l0_add = log_l0 - 0.5 * math.log(float(d))
    d_abs = np.sqrt(np.maximum(d_sq, 0.0))
    d_sq_iso = d_sq_sum / float(d)

    def iso_add_obj(params):
        theta0 = float(params[0])
        logit_rho = float(params[1])
        log_eta = float(params[2])
        rho = 1.0 / (1.0 + math.exp(-logit_rho))
        one_m_rho = 1.0 - rho
        inv_l = math.exp(-theta0)
        inv_l2 = inv_l * inv_l
        eta_cur = math.exp(log_eta)

        sr_add = (SQRT3 * inv_l) * d_abs
        exp_sr_add = np.exp(-sr_add)
        K_add = np.mean((1.0 + sr_add) * exp_sr_add, axis=2)

        D2_int = np.maximum(d_sq_iso * inv_l2, 0.0)
        sr_int = SQRT3 * np.sqrt(D2_int)
        exp_sr_int = np.exp(-sr_int)
        K_int = (1.0 + sr_int) * exp_sr_int

        C = one_m_rho * K_add + rho * K_int
        C[diag_idx] += eta_cur
        try:
            L = np.linalg.cholesky(C)
        except np.linalg.LinAlgError:
            return 1e12, np.zeros(3, dtype=float)

        uy = solve_triangular(L, y, lower=True)
        u1 = solve_triangular(L, ones, lower=True)
        s11 = float(np.dot(u1, u1))
        m_hat = float(np.dot(u1, uy)) / s11
        ur = uy - m_hat * u1
        sf2 = max(float(np.dot(ur, ur)) / nu, 1e-12)

        nll = 0.5 * nu * math.log(sf2) + float(np.sum(np.log(np.diag(L)))) + 0.5 * math.log(s11)

        alpha = solve_triangular(L, ur, lower=True, trans="T")
        w_vec = solve_triangular(L, u1, lower=True, trans="T")
        Linv = solve_triangular(L, eye_k, lower=True)
        P = Linv.T @ Linv - np.outer(w_vec, w_vec) / s11
        W = 0.5 * (P - np.outer(alpha, alpha) / sf2)

        dK_add_dth = np.mean((sr_add * sr_add) * exp_sr_add, axis=2)
        dK_int_dth = (3.0 * D2_int) * exp_sr_int
        g_theta0 = float(np.sum(W * (one_m_rho * dK_add_dth + rho * dK_int_dth)))
        g_logit_rho = rho * one_m_rho * float(np.sum(W * (K_int - K_add)))
        g_log_eta = eta_cur * float(np.trace(W))

        dt = theta0 - log_l0_add
        dr = logit_rho - MU_LOGIT_RHO
        de = log_eta - MU_LOG_ETA
        nll += (
            0.5 * (dt / SIGMA_THETA) ** 2
            + 0.5 * (dr / SIGMA_LOGIT_RHO) ** 2
            + 0.5 * (de / SIGMA_LOG_ETA) ** 2
        )
        g_theta0 += dt / (SIGMA_THETA * SIGMA_THETA)
        g_logit_rho += dr / (SIGMA_LOGIT_RHO * SIGMA_LOGIT_RHO)
        g_log_eta += de / (SIGMA_LOG_ETA * SIGMA_LOG_ETA)
        return nll, np.array([g_theta0, g_logit_rho, g_log_eta], dtype=float)

    theta_bounds = (log_l0_add - 3.5, log_l0_add + 3.5)
    iso_bounds = [theta_bounds, LOGIT_RHO_BOUNDS, LOG_ETA_BOUNDS]

    best_val = math.inf
    best_iso = np.array([log_l0_add, MU_LOGIT_RHO, MU_LOG_ETA], dtype=float)
    for d_th in (-1.0, 0.0, 1.0):
        th_init = min(max(log_l0_add + d_th, theta_bounds[0]), theta_bounds[1])
        for lr_init in (-2.0, 0.0):
            for eta_init in (math.log(1e-3), math.log(5e-2)):
                cand = np.array([th_init, lr_init, eta_init], dtype=float)
                val, _ = iso_add_obj(cand)
                if val < best_val:
                    best_val = val
                    best_iso = cand

    try:
        res_iso = minimize(
            iso_add_obj,
            best_iso,
            method="L-BFGS-B",
            jac=True,
            bounds=iso_bounds,
            options={"maxiter": 20, "ftol": 1e-9},
        )
        val_iso, _ = iso_add_obj(res_iso.x)
        if np.isfinite(val_iso) and val_iso < best_val:
            best_val = val_iso
            best_iso = np.asarray(res_iso.x, dtype=float)
    except Exception:
        pass

    theta0_best = float(best_iso[0])
    a_best = np.zeros(d, dtype=float)
    logit_rho_best = float(best_iso[1])
    eta = math.exp(float(best_iso[2]))

    def add_obj(params):
        theta0 = float(params[0])
        a = params[1 : 1 + d]
        logit_rho = float(params[1 + d])
        log_eta = float(params[2 + d])

        a_shift = a - float(np.max(a))
        ew = np.exp(a_shift)
        w = ew / float(np.sum(ew))
        rho = 1.0 / (1.0 + math.exp(-logit_rho))
        one_m_rho = 1.0 - rho
        inv_l = math.exp(-theta0)
        inv_l2 = inv_l * inv_l
        eta_cur = math.exp(log_eta)

        sr_add = (SQRT3 * inv_l) * d_abs
        exp_sr_add = np.exp(-sr_add)
        K_1d = (1.0 + sr_add) * exp_sr_add
        K_add = K_1d @ w

        D2_int = np.maximum((d_sq @ w) * inv_l2, 0.0)
        sr_int = SQRT3 * np.sqrt(D2_int)
        exp_sr_int = np.exp(-sr_int)
        K_int = (1.0 + sr_int) * exp_sr_int

        C = one_m_rho * K_add + rho * K_int
        C[diag_idx] += eta_cur
        try:
            L = np.linalg.cholesky(C)
        except np.linalg.LinAlgError:
            return 1e12, np.zeros(d + 3, dtype=float)

        uy = solve_triangular(L, y, lower=True)
        u1 = solve_triangular(L, ones, lower=True)
        s11 = float(np.dot(u1, u1))
        m_hat = float(np.dot(u1, uy)) / s11
        ur = uy - m_hat * u1
        sf2 = max(float(np.dot(ur, ur)) / nu, 1e-12)

        nll = 0.5 * nu * math.log(sf2) + float(np.sum(np.log(np.diag(L)))) + 0.5 * math.log(s11)

        alpha = solve_triangular(L, ur, lower=True, trans="T")
        w_vec = solve_triangular(L, u1, lower=True, trans="T")
        Linv = solve_triangular(L, eye_k, lower=True)
        P = Linv.T @ Linv - np.outer(w_vec, w_vec) / s11
        W = 0.5 * (P - np.outer(alpha, alpha) / sf2)

        dK_add_dth = ((sr_add * sr_add) * exp_sr_add) @ w
        dK_int_dth = (3.0 * D2_int) * exp_sr_int
        g_theta0 = float(np.sum(W * (one_m_rho * dK_add_dth + rho * dK_int_dth)))

        g_w_add = one_m_rho * np.tensordot(W, K_1d, axes=([0, 1], [0, 1]))
        g_w_int = (-1.5 * rho * inv_l2) * np.tensordot(
            W * exp_sr_int, d_sq, axes=([0, 1], [0, 1])
        )
        g_w = g_w_add + g_w_int
        g_a = w * (g_w - float(np.dot(w, g_w)))

        g_logit_rho = rho * one_m_rho * float(np.sum(W * (K_int - K_add)))
        g_log_eta = eta_cur * float(np.trace(W))

        dt = theta0 - log_l0_add
        dr = logit_rho - MU_LOGIT_RHO
        de = log_eta - MU_LOG_ETA
        a2 = a * a
        nll += (
            0.5 * (dt / SIGMA_THETA) ** 2
            + 0.5 * (ARD_DF + 1.0) * float(np.sum(np.log1p(a2 / ARD_DENOM)))
            + 0.5 * (dr / SIGMA_LOGIT_RHO) ** 2
            + 0.5 * (de / SIGMA_LOG_ETA) ** 2
        )
        g_theta0 += dt / (SIGMA_THETA * SIGMA_THETA)
        g_a = g_a + ((ARD_DF + 1.0) * a) / (ARD_DENOM + a2)
        g_logit_rho += dr / (SIGMA_LOGIT_RHO * SIGMA_LOGIT_RHO)
        g_log_eta += de / (SIGMA_LOG_ETA * SIGMA_LOG_ETA)

        grad = np.empty(d + 3, dtype=float)
        grad[0] = g_theta0
        grad[1 : 1 + d] = g_a
        grad[1 + d] = g_logit_rho
        grad[2 + d] = g_log_eta
        return nll, grad

    add_bounds = [theta_bounds] + [(-5.0, 5.0)] * d + [LOGIT_RHO_BOUNDS, LOG_ETA_BOUNDS]
    maxiter_add = 30 if d <= 50 else 18

    x0_iso = np.zeros(d + 3, dtype=float)
    x0_iso[0] = best_iso[0]
    x0_iso[1 + d] = best_iso[1]
    x0_iso[2 + d] = best_iso[2]
    add_starts = [x0_iso]
    if float(best_iso[2]) > math.log(0.015):
        x0_low = np.zeros(d + 3, dtype=float)
        x0_low[0] = min(max(log_l0_add - 0.4, theta_bounds[0]), theta_bounds[1])
        x0_low[1 + d] = -1.5
        x0_low[2 + d] = MU_LOG_ETA
        add_starts.append(x0_low)

    for x0_add in add_starts:
        try:
            res_add = minimize(
                add_obj,
                x0_add,
                method="L-BFGS-B",
                jac=True,
                bounds=add_bounds,
                options={"maxiter": maxiter_add, "ftol": 1e-9},
            )
            val_add, _ = add_obj(res_add.x)
            if np.isfinite(val_add) and val_add < best_val:
                best_val = val_add
                best_add = np.asarray(res_add.x, dtype=float)
                theta0_best = float(best_add[0])
                a_best = best_add[1 : 1 + d].copy()
                logit_rho_best = float(best_add[1 + d])
                eta = math.exp(float(best_add[2 + d]))
        except Exception:
            pass

    a_shift = a_best - float(np.max(a_best))
    ew = np.exp(a_shift)
    w_best = ew / float(np.sum(ew))
    rho_best = 1.0 / (1.0 + math.exp(-logit_rho_best))
    inv_l = math.exp(-theta0_best)
    sr_add = (SQRT3 * inv_l) * d_abs
    K_add = ((1.0 + sr_add) * np.exp(-sr_add)) @ w_best
    D2_int = np.maximum((d_sq @ w_best) * (inv_l * inv_l), 0.0)
    sr_int = SQRT3 * np.sqrt(D2_int)
    K_int = (1.0 + sr_int) * np.exp(-sr_int)
    R = (1.0 - rho_best) * K_add + rho_best * K_int
    L, eta_eff = _cholesky_safe(R, eta)

    uy = solve_triangular(L, y, lower=True)
    u1 = solve_triangular(L, ones, lower=True)
    s11 = float(np.dot(u1, u1))
    m_hat = float(np.dot(u1, uy)) / s11
    ur = uy - m_hat * u1
    sf2 = max(float(np.dot(ur, ur)) / nu, 1e-12)
    alpha = solve_triangular(L, ur, lower=True, trans="T")
    mu_obs = y - eta_eff * alpha

    dt_f = theta0_best - log_l0_add
    dr_f = logit_rho_best - MU_LOGIT_RHO
    de_f = math.log(max(eta_eff, 1e-12)) - MU_LOG_ETA
    nll_final = (
        0.5 * nu * math.log(sf2)
        + float(np.sum(np.log(np.diag(L))))
        + 0.5 * math.log(s11)
        + 0.5 * (dt_f / SIGMA_THETA) ** 2
        + 0.5 * (ARD_DF + 1.0) * float(np.sum(np.log1p((a_best * a_best) / ARD_DENOM)))
        + 0.5 * (dr_f / SIGMA_LOGIT_RHO) ** 2
        + ADD_OCCAM_PENALTY
        + 0.5 * (de_f / SIGMA_LOG_ETA) ** 2
    )
    if not np.isfinite(nll_final):
        nll_final = 1e12

    return {
        "Xo": Xo,
        "inv_l": inv_l,
        "w": w_best,
        "rho": rho_best,
        "L": L,
        "u1": u1,
        "ur": ur,
        "s11": s11,
        "m_hat": m_hat,
        "sf2": sf2,
        "mu_obs": mu_obs,
        "nll": nll_final,
        "nu": nu,
        "kernel": "add_mix",
    }


def _predict_gp(gp, Xp):
    m = Xp.shape[0]
    L = gp["L"]
    u1 = gp["u1"]
    ur = gp["ur"]
    s11 = gp["s11"]
    m_hat = gp["m_hat"]
    sf2 = gp["sf2"]
    kernel = gp["kernel"]

    mu = np.empty(m, dtype=float)
    scale = np.empty(m, dtype=float)

    if kernel == "add_mix":
        inv_l = gp["inv_l"]
        w = gp["w"]
        rho = gp["rho"]
        one_m_rho = 1.0 - rho
        Xo = gp["Xo"]
        d = Xo.shape[1]
        scale_int = inv_l * np.sqrt(w)
        Xos_int = Xo * scale_int[None, :]
        xos_int_n2 = np.sum(Xos_int * Xos_int, axis=1)
        act_dims = np.flatnonzero(w > 1e-7)
        if len(act_dims) == 0:
            act_dims = np.arange(d)
        s3_inv_l = SQRT3 * inv_l

        for start in range(0, m, PRED_BATCH):
            end = min(start + PRED_BATCH, m)
            Xp_b = Xp[start:end]
            Xps_int = Xp_b * scale_int[None, :]
            xps_int_n2 = np.sum(Xps_int * Xps_int, axis=1)
            D2_int = np.maximum(
                xps_int_n2[:, None] + xos_int_n2[None, :] - 2.0 * (Xps_int @ Xos_int.T),
                0.0,
            )
            sr_int = SQRT3 * np.sqrt(D2_int)
            K_star = rho * ((1.0 + sr_int) * np.exp(-sr_int))
            for j in act_dims:
                sr_j = s3_inv_l * np.abs(Xp_b[:, j : j + 1] - Xo[:, j][None, :])
                K_star += (one_m_rho * float(w[j])) * ((1.0 + sr_j) * np.exp(-sr_j))
            V = solve_triangular(L, K_star.T, lower=True)
            mu[start:end] = m_hat + ur @ V
            v2 = np.sum(V * V, axis=0)
            u1v = u1 @ V
            var = sf2 * np.maximum(1.0 - v2 + ((1.0 - u1v) ** 2) / s11, 0.0)
            scale[start:end] = np.sqrt(var)
        return mu, scale

    inv_l = gp["inv_l"]
    Xos = gp["Xo"] * inv_l[None, :]
    xos_norm2 = np.sum(Xos * Xos, axis=1)
    for start in range(0, m, PRED_BATCH):
        end = min(start + PRED_BATCH, m)
        Xps = Xp[start:end] * inv_l[None, :]
        xps_norm2 = np.sum(Xps * Xps, axis=1)
        D2 = xps_norm2[:, None] + xos_norm2[None, :] - 2.0 * (Xps @ Xos.T)
        K_star = _kernel_corr(D2, kernel)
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


def _bma_log_ei(views, y, max_pred_models, stall, use_add):
    fitted = []
    for Xo_v, Xp_v, d_sq_v, d_sq_sum_v, _, log_l0_v in views:
        for kernel in ("m52", "m12"):
            gp = _fit_gp(Xo_v, d_sq_v, d_sq_sum_v, y, log_l0_v, kernel)
            fitted.append((gp, Xp_v))
        if use_add and d_sq_v is not None:
            gp_add = _fit_gp_add(Xo_v, d_sq_v, d_sq_sum_v, y, log_l0_v)
            fitted.append((gp_add, Xp_v))

    nlls = np.array([gp["nll"] for gp, _ in fitted], dtype=float)
    min_nll = float(np.min(nlls))
    log_w_unnorm = -(nlls - min_nll)
    lse = float(np.log(np.sum(np.exp(log_w_unnorm))))
    log_w = log_w_unnorm - lse
    weights = np.exp(log_w)

    k = len(y)
    mu_obs_bma = np.zeros(k, dtype=float)
    for (gp, _), w in zip(fitted, weights):
        mu_obs_bma += float(w) * gp["mu_obs"]
    f_best_mu = float(np.max(mu_obs_bma))
    f_best_obs = max(f_best_mu, float(np.max(y)))
    if stall <= 0:
        f_best = f_best_mu
    elif stall == 1:
        f_best = 0.5 * (f_best_mu + f_best_obs)
    else:
        f_best = f_best_obs

    order = np.argsort(-weights)
    kept_idx = [int(order[0])]
    for idx in order[1:]:
        if len(kept_idx) >= max_pred_models:
            break
        if weights[idx] >= BMA_WEIGHT_FLOOR:
            kept_idx.append(int(idx))

    kept_lw = log_w[kept_idx]
    max_klw = float(np.max(kept_lw))
    kept_lse = float(np.log(np.sum(np.exp(kept_lw - max_klw)))) + max_klw
    kept_lw = kept_lw - kept_lse

    kappa = _exploration_kappa(stall)
    if kappa <= 0.0:
        log_ei_bma = None
        for lw, idx in zip(kept_lw, kept_idx):
            gp, Xp_v = fitted[idx]
            mu, sc = _predict_gp(gp, Xp_v)
            lei = _student_t_log_ei(mu, sc, f_best, gp["nu"])
            term = float(lw) + lei
            if log_ei_bma is None:
                log_ei_bma = term
            else:
                log_ei_bma = np.logaddexp(log_ei_bma, term)
        return log_ei_bma

    preds = []
    for lw, idx in zip(kept_lw, kept_idx):
        gp, Xp_v = fitted[idx]
        mu, sc = _predict_gp(gp, Xp_v)
        preds.append((float(lw), mu, sc, gp["nu"]))

    m_pend = len(preds[0][1])
    mu_mix = np.zeros(m_pend, dtype=float)
    for lw, mu, _, _ in preds:
        mu_mix += math.exp(lw) * mu
    var_mix = np.zeros(m_pend, dtype=float)
    for lw, mu, sc, _ in preds:
        diff_m = mu - mu_mix
        var_mix += math.exp(lw) * (sc * sc + diff_m * diff_m)
    s_ref = math.sqrt(max(float(np.mean(var_mix)), 0.0))
    if not math.isfinite(s_ref):
        s_ref = 0.0
    tau = f_best + kappa * s_ref

    log_ei_bma = None
    for lw, mu, sc, nu in preds:
        lei = _student_t_log_ei(mu, sc, tau, nu)
        term = lw + lei
        if log_ei_bma is None:
            log_ei_bma = term
        else:
            log_ei_bma = np.logaddexp(log_ei_bma, term)
    return log_ei_bma


def _space_filling_pick(views, rng):
    m = views[0][1].shape[0]
    var_total = np.zeros(m, dtype=float)
    for Xo_v, Xp_v, _, d_sq_sum_v, l0_v, _ in views:
        k = Xo_v.shape[0]
        inv_l = 1.0 / max(l0_v, 1e-3)
        D2_oo = d_sq_sum_v * (inv_l * inv_l)
        R = _kernel_corr(D2_oo, "m52")
        L, _ = _cholesky_safe(R, 1e-4)
        ones = np.ones(k, dtype=float)
        u1 = solve_triangular(L, ones, lower=True)
        s11 = float(np.dot(u1, u1))

        Xos = Xo_v * inv_l
        xos_norm2 = np.sum(Xos * Xos, axis=1)
        var = np.empty(m, dtype=float)
        for start in range(0, m, PRED_BATCH):
            end = min(start + PRED_BATCH, m)
            Xps = Xp_v[start:end] * inv_l
            xps_norm2 = np.sum(Xps * Xps, axis=1)
            D2 = xps_norm2[:, None] + xos_norm2[None, :] - 2.0 * (Xps @ Xos.T)
            K_star = _kernel_corr(D2, "m52")
            V = solve_triangular(L, K_star.T, lower=True)
            v2 = np.sum(V * V, axis=0)
            u1v = u1 @ V
            var[start:end] = np.maximum(1.0 - v2 + ((1.0 - u1v) ** 2) / s11, 0.0)
        var_total += var

    idx = _select_argmax(var_total, rng)
    if idx is not None:
        return idx
    return int(rng.integers(m))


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

    Xo_act = Xo[:, active]
    Xp_act = Xp[:, active]
    d_act = Xo_act.shape[1]
    views = _build_views(Xo_act, Xp_act)

    y_val, y_rank = _transform_targets(y)
    if y_val is None:
        return _space_filling_pick(views, rng)

    stall = _count_stall(y_val)
    max_pred_models = 4 if m <= 20000 else 2
    use_add = (2 <= d_act <= ADD_MAX_D) and (m * d_act <= ADD_MAX_MD)

    try:
        score = _bma_log_ei(views, y_val, max_pred_models, stall, use_add)

        corr = float(np.dot(y_val, y_rank)) / float(k)
        if corr < 0.995:
            score_r = _bma_log_ei(views, y_rank, max_pred_models, stall, use_add)
            score = 0.5 * (score + score_r)

        idx = _select_argmax(score, rng)
        if idx is not None:
            return idx
    except Exception:
        pass

    return _space_filling_pick(views, rng)
