"""Generation 5 search policy: Fully Bayesian Stacked Multi-Kernel GP with Log-EI.

Improves on G1's MAP ARD Matérn-5/2 GP via hierarchical Bayesian marginalization:
  1. Dual-kernel, dual-geometry model space: smooth C^2 ARD Matérn-5/2 (L2) and rough
     axis-aligned C^0 ARD L1-Exponential (exact product/Hamming kernel on binary/categorical
     columns, zero overshoot across step plateaus) paired with rank-CDF and raw feature views.
  2. Fully Bayesian hyperparameter marginalization via exact Elliptical Slice Sampling (ESS)
     over the truncated Gaussian prior on (log_ell_1..d, log_sf2, log_sn2), warm-started from
     REML MAP, capturing ARD uncertainty at small k and breaking lengthscale-noise ridge lock-in.
  3. Exact closed-form Universal Kriging leave-one-out predictive densities marginalized over
     posterior draws, combined across models by concave Bayesian Stacking (EM on the simplex).
  4. Numerically stable Log-EI integrated over the full stacked posterior mixture, keeping G1's
     monotonic hybrid target warp, maximin tied-target fallback, and gentle stall offset.
"""
import math
import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from scipy.optimize import minimize
from scipy.special import erfcx, ndtr, ndtri

_SQRT_5 = math.sqrt(5.0)
_SQRT_2PI = math.sqrt(2.0 * math.pi)
_INV_SQRT_2PI = 1.0 / _SQRT_2PI
_LOG_2PI = math.log(2.0 * math.pi)
_LOG_SQRT_2PI = 0.5 * _LOG_2PI
_INV_SQRT_2 = 1.0 / math.sqrt(2.0)


def _standardize(v):
    s = float(np.std(v))
    if s > 1e-12:
        return (v - float(np.mean(v))) / s
    return np.zeros_like(v)


def _logsumexp_axis0(arr):
    m = np.max(arr, axis=0)
    return m + np.log(np.sum(np.exp(arr - m[None, :]), axis=0))


def _transform_targets(y):
    k = len(y)
    # Normal-score (Rank-Gaussian) transform with exact mid-ranks for ties.
    s = np.sort(y)
    mid_rank = 0.5 * (
        np.searchsorted(s, y, side="left") + np.searchsorted(s, y, side="right")
    )
    u = np.clip(mid_rank / float(k), 1e-6, 1.0 - 1e-6)
    y_rank = _standardize(ndtri(u))

    # Upper-preserving transform with smooth C1 compression of extreme low outliers.
    y_max = float(np.max(y))
    med = float(np.median(y))
    tol = 1e-12 * max(1.0, abs(y_max))
    if y_max - med > tol:
        scale = y_max - med
        t = (y - med) / scale
    else:
        below = np.sort(y[y < y_max - tol])
        if len(below) == 0:
            return y_rank
        idx = int(round(0.75 * (len(below) - 1)))
        scale = max(y_max - float(below[idx]), tol)
        t = (y - y_max) / scale

    t_comp = np.where(t < -1.0, -1.0 - np.tanh(-1.0 - t), t)
    y_soft = _standardize(t_comp)
    return _standardize(0.5 * y_soft + 0.5 * y_rank)


def _build_feature_views(Xo, Xp):
    col_min = np.minimum(np.min(Xo, axis=0), np.min(Xp, axis=0))
    col_max = np.maximum(np.max(Xo, axis=0), np.max(Xp, axis=0))
    span = col_max - col_min
    active = span > 1e-12
    if not np.any(active):
        return None, None, None, None

    Xo_raw = (Xo[:, active] - col_min[active]) / span[active]
    Xp_raw = (Xp[:, active] - col_min[active]) / span[active]
    m, d = Xp_raw.shape

    Xo_rank = np.empty_like(Xo_raw)
    Xp_rank = np.empty_like(Xp_raw)
    sub_idx = np.linspace(0, m - 1, 2048, dtype=np.intp) if m > 4096 else None
    endpoints = np.array([0.0, 1.0], dtype=np.float64)

    for j in range(d):
        co = Xo_raw[:, j]
        cp = Xp_raw[:, j]
        # Binary/one-hot columns are invariant under min-max rescaled rank transform.
        if np.all((co == 0.0) | (co == 1.0)) and np.all((cp == 0.0) | (cp == 1.0)):
            Xo_rank[:, j] = co
            Xp_rank[:, j] = cp
            continue

        if sub_idx is None:
            ref = np.sort(np.concatenate((co, cp)))
        else:
            ref = np.sort(np.concatenate((co, cp[sub_idx], endpoints)))

        ro = 0.5 * (
            np.searchsorted(ref, co, side="left")
            + np.searchsorted(ref, co, side="right")
        )
        rp = 0.5 * (
            np.searchsorted(ref, cp, side="left")
            + np.searchsorted(ref, cp, side="right")
        )
        r_min = min(float(np.min(ro)), float(np.min(rp)))
        r_max = max(float(np.max(ro)), float(np.max(rp)))
        r_span = r_max - r_min
        if r_span > 1e-12:
            Xo_rank[:, j] = (ro - r_min) / r_span
            Xp_rank[:, j] = (rp - r_min) / r_span
        else:
            Xo_rank[:, j] = co
            Xp_rank[:, j] = cp

    return Xo_rank, Xp_rank, Xo_raw, Xp_raw


def _maximin_pick(Xo, Xp, rng):
    m = Xp.shape[0]
    Xo_n2 = np.sum(Xo * Xo, axis=1)
    min_d2 = np.empty(m, dtype=np.float64)
    chunk = 16384
    for start in range(0, m, chunk):
        end = min(start + chunk, m)
        Xpc = Xp[start:end]
        d2 = np.sum(Xpc * Xpc, axis=1)[:, None] + Xo_n2[None, :] - 2.0 * (Xpc @ Xo.T)
        min_d2[start:end] = np.min(d2, axis=1)
    max_val = float(np.max(min_d2))
    ties = np.flatnonzero(min_d2 >= max_val - 1e-12 * max(1.0, abs(max_val)))
    if len(ties) == 1:
        return int(ties[0])
    if len(ties) == 0:
        return int(np.argmax(min_d2))
    return int(rng.choice(ties))


def _ess_step(theta_cur, ll_cur, mu_p, sig_p, lb_p, ub_p, log_lik_fn, rng):
    nu = rng.normal(0.0, 1.0, size=theta_cur.shape[0]) * sig_p
    u = float(rng.uniform(0.0, 1.0))
    log_y = ll_cur + math.log(max(u, 1e-300))
    phi = float(rng.uniform(0.0, 2.0 * math.pi))
    phi_min = phi - 2.0 * math.pi
    phi_max = phi
    diff = theta_cur - mu_p

    for _ in range(24):
        c = math.cos(phi)
        s = math.sin(phi)
        theta_prop = mu_p + diff * c + nu * s
        if np.all(theta_prop >= lb_p) and np.all(theta_prop <= ub_p):
            ll_prop = log_lik_fn(theta_prop)
            if ll_prop >= log_y:
                return theta_prop, ll_prop
        if phi < 0.0:
            phi_min = phi
        else:
            phi_max = phi
        if phi_max - phi_min < 1e-9:
            break
        phi = float(rng.uniform(phi_min, phi_max))

    return theta_cur, ll_cur


def _stacking_weights(lpd_mat):
    c = lpd_mat.shape[1]
    if c == 1:
        return np.array([1.0], dtype=np.float64)
    row_max = np.max(lpd_mat, axis=1, keepdims=True)
    L_mat = np.exp(np.clip(lpd_mat - row_max, -500.0, 0.0))
    w = np.full(c, 1.0 / float(c), dtype=np.float64)
    for _ in range(35):
        denom = np.maximum(L_mat @ w, 1e-300)
        resp = (L_mat * w[None, :]) / denom[:, None]
        w = np.mean(resp, axis=0)
    w = np.where(np.isfinite(w) & (w > 0.0), w, 0.0)
    w_sum = float(np.sum(w))
    if w_sum <= 0.0:
        return np.full(c, 1.0 / float(c), dtype=np.float64)
    return w / w_sum


def _fit_and_sample_gp(Xo, y, kernel, n_samples, burn, thin, rng):
    k, d = Xo.shape
    ones = np.ones(k, dtype=np.float64)
    eye = np.eye(k, dtype=np.float64)
    Y1 = np.column_stack((y, ones))

    P_mat = np.empty((d, k, k), dtype=np.float64)
    if kernel == "m52":
        for j in range(d):
            diff = Xo[:, j:j + 1] - Xo[:, j:j + 1].T
            P_mat[j] = diff * diff
        mu_ell = math.log(0.6 * math.sqrt(float(d)))
        lb_ell = math.log(0.02)
        ub_ell = math.log(50.0 * math.sqrt(float(d)))
    else:
        for j in range(d):
            P_mat[j] = np.abs(Xo[:, j:j + 1] - Xo[:, j:j + 1].T)
        # L1 distance sums linearly in d (E[|x-x'|] = 1/3), matching Matérn-5/2 correlation scale.
        mu_ell = math.log(0.75 * float(d))
        lb_ell = math.log(0.02)
        ub_ell = math.log(50.0 * float(d))

    P_flat = P_mat.reshape(d, k * k)
    P_sum = np.sum(P_mat, axis=0)

    sig_ell = 1.5
    inv_sig_ell2 = 1.0 / (sig_ell * sig_ell)
    mu_sf2 = 0.0
    sig_sf2 = 0.75
    inv_sig_sf2 = 1.0 / (sig_sf2 * sig_sf2)
    mu_sn2 = math.log(1e-3)
    sig_sn2 = 2.0
    inv_sig_sn2 = 1.0 / (sig_sn2 * sig_sn2)

    lb_sf2, ub_sf2 = math.log(0.05), math.log(4.0)
    lb_sn2, ub_sn2 = math.log(1e-5), math.log(1.0)

    mu_p = np.empty(d + 2, dtype=np.float64)
    mu_p[:d] = mu_ell
    mu_p[d] = mu_sf2
    mu_p[d + 1] = mu_sn2

    sig_p = np.empty(d + 2, dtype=np.float64)
    sig_p[:d] = sig_ell
    sig_p[d] = sig_sf2
    sig_p[d + 1] = sig_sn2

    lb_p = np.empty(d + 2, dtype=np.float64)
    lb_p[:d] = lb_ell
    lb_p[d] = lb_sf2
    lb_p[d + 1] = lb_sn2

    ub_p = np.empty(d + 2, dtype=np.float64)
    ub_p[:d] = ub_ell
    ub_p[d] = ub_sf2
    ub_p[d + 1] = ub_sn2

    def _eval_reml(dist_mat, sf2, sn2):
        if kernel == "m52":
            r = np.sqrt(np.maximum(dist_mat, 0.0))
            a = _SQRT_5 * r
            exp_a = np.exp(-a)
            K_sig = sf2 * (1.0 + a + (5.0 / 3.0) * dist_mat) * exp_a
        else:
            a = None
            exp_a = None
            K_sig = sf2 * np.exp(-np.maximum(dist_mat, 0.0))

        L = None
        cur_jitter = 1e-6
        for _ in range(5):
            try:
                L = cho_factor(
                    K_sig + (sn2 + cur_jitter) * eye,
                    lower=True,
                    check_finite=False,
                )
                break
            except np.linalg.LinAlgError:
                cur_jitter *= 10.0
        if L is None:
            return None
        diag_L = np.diag(L[0])
        if np.any(diag_L <= 0.0):
            return None
        Ki_Y1 = cho_solve(L, Y1, check_finite=False)
        Ki_y = Ki_Y1[:, 0]
        Ki_1 = Ki_Y1[:, 1]
        s11 = float(ones @ Ki_1)
        if not np.isfinite(s11) or s11 <= 1e-12:
            return None
        m_hat = float(ones @ Ki_y) / s11
        r_vec = y - m_hat
        alpha = Ki_y - m_hat * Ki_1
        log_det = 2.0 * float(np.sum(np.log(diag_L)))
        quad = float(r_vec @ alpha)
        nlml = 0.5 * (quad + log_det + math.log(s11))
        if not np.isfinite(nlml):
            return None
        return nlml, L, K_sig, a, exp_a, Ki_1, s11, m_hat, alpha, cur_jitter

    # Step 1: Fast isotropic REML MAP pre-fit.
    def iso_obj_grad(p):
        log_ell, log_sf2, log_sn2 = float(p[0]), float(p[1]), float(p[2])
        sf2 = math.exp(log_sf2)
        sn2 = math.exp(log_sn2)
        if kernel == "m52":
            scale_d = math.exp(-2.0 * log_ell)
        else:
            scale_d = math.exp(-log_ell)
        out = _eval_reml(P_sum * scale_d, sf2, sn2)
        if out is None:
            return 1e12, np.zeros(3, dtype=np.float64)
        nlml, L, K_sig, a, exp_a, Ki_1, s11, _, alpha, _ = out
        K_inv = cho_solve(L, eye, check_finite=False)
        W = K_inv - np.outer(alpha, alpha) - np.outer(Ki_1, Ki_1) / s11
        if kernel == "m52":
            M = (5.0 / 6.0) * sf2 * (1.0 + a) * exp_a * W
        else:
            M = 0.5 * K_sig * W

        g_ell = float(np.sum(M * P_sum)) * scale_d + (log_ell - mu_ell) * inv_sig_ell2
        g_sf2 = 0.5 * float(np.sum(W * K_sig)) + (log_sf2 - mu_sf2) * inv_sig_sf2
        g_sn2 = 0.5 * sn2 * float(np.trace(W)) + (log_sn2 - mu_sn2) * inv_sig_sn2

        nlp = (
            0.5 * (log_ell - mu_ell) ** 2 * inv_sig_ell2
            + 0.5 * (log_sf2 - mu_sf2) ** 2 * inv_sig_sf2
            + 0.5 * (log_sn2 - mu_sn2) ** 2 * inv_sig_sn2
        )
        return nlml + nlp, np.array([g_ell, g_sf2, g_sn2], dtype=np.float64)

    iso_bounds = [(lb_ell, ub_ell), (lb_sf2, ub_sf2), (lb_sn2, ub_sn2)]
    iso_init = np.array([mu_ell, mu_sf2, math.log(1e-2)], dtype=np.float64)
    iso_best = iso_init
    try:
        res_iso = minimize(
            iso_obj_grad,
            iso_init,
            method="L-BFGS-B",
            jac=True,
            bounds=iso_bounds,
            options={"maxiter": 20, "ftol": 1e-6},
        )
        if np.isfinite(res_iso.fun) and np.all(np.isfinite(res_iso.x)):
            iso_best = res_iso.x
    except Exception:
        pass

    # Step 2: ARD REML MAP warm-start for Elliptical Slice Sampling.
    def ard_obj_grad(theta):
        log_ell = theta[:d]
        log_sf2 = float(theta[d])
        log_sn2 = float(theta[d + 1])
        sf2 = math.exp(log_sf2)
        sn2 = math.exp(log_sn2)
        if kernel == "m52":
            scale_d = np.exp(-2.0 * log_ell)
        else:
            scale_d = np.exp(-log_ell)
        dist = (scale_d @ P_flat).reshape(k, k)
        out = _eval_reml(dist, sf2, sn2)
        if out is None:
            return 1e12, np.zeros(d + 2, dtype=np.float64)
        nlml, L, K_sig, a, exp_a, Ki_1, s11, _, alpha, _ = out
        K_inv = cho_solve(L, eye, check_finite=False)
        W = K_inv - np.outer(alpha, alpha) - np.outer(Ki_1, Ki_1) / s11
        if kernel == "m52":
            M = (5.0 / 6.0) * sf2 * (1.0 + a) * exp_a * W
        else:
            M = 0.5 * K_sig * W

        grad = np.empty(d + 2, dtype=np.float64)
        grad[:d] = (P_flat @ M.ravel()) * scale_d + (log_ell - mu_ell) * inv_sig_ell2
        grad[d] = 0.5 * float(np.sum(W * K_sig)) + (log_sf2 - mu_sf2) * inv_sig_sf2
        grad[d + 1] = 0.5 * sn2 * float(np.trace(W)) + (log_sn2 - mu_sn2) * inv_sig_sn2

        nlp = (
            0.5 * float(np.sum((log_ell - mu_ell) ** 2)) * inv_sig_ell2
            + 0.5 * (log_sf2 - mu_sf2) ** 2 * inv_sig_sf2
            + 0.5 * (log_sn2 - mu_sn2) ** 2 * inv_sig_sn2
        )
        return nlml + nlp, grad

    ard_bounds = [(lb_ell, ub_ell)] * d + [(lb_sf2, ub_sf2), (lb_sn2, ub_sn2)]
    short_ell = max(lb_ell, min(ub_ell, mu_ell - 1.0))
    starts = [
        np.concatenate((np.full(d, iso_best[0]), iso_best[1:])),
        np.concatenate((np.full(d, short_ell), [0.0, math.log(5e-4)])),
    ]

    best_theta = starts[0].copy()
    best_obj, _ = ard_obj_grad(best_theta)
    max_it = 30 if d <= 30 else 20
    for s0 in starts:
        try:
            res = minimize(
                ard_obj_grad,
                s0,
                method="L-BFGS-B",
                jac=True,
                bounds=ard_bounds,
                options={"maxiter": max_it, "ftol": 1e-6},
            )
            if np.isfinite(res.fun) and np.all(np.isfinite(res.x)) and res.fun < best_obj:
                best_obj = float(res.fun)
                best_theta = res.x.copy()
        except Exception:
            continue

    best_theta = np.clip(best_theta, lb_p, ub_p)

    # Step 3: Exact Elliptical Slice Sampling over REML posterior p(theta | y).
    def log_lik(theta):
        log_ell = theta[:d]
        sf2 = math.exp(float(theta[d]))
        sn2 = math.exp(float(theta[d + 1]))
        if kernel == "m52":
            dist = (np.exp(-2.0 * log_ell) @ P_flat).reshape(k, k)
        else:
            dist = (np.exp(-log_ell) @ P_flat).reshape(k, k)
        out = _eval_reml(dist, sf2, sn2)
        if out is None:
            return -np.inf
        return -out[0]

    theta_cur = best_theta.copy()
    ll_cur = log_lik(theta_cur)
    if not math.isfinite(ll_cur):
        return None

    for _ in range(burn):
        theta_cur, ll_cur = _ess_step(
            theta_cur, ll_cur, mu_p, sig_p, lb_p, ub_p, log_lik, rng
        )

    thetas = []
    for s_i in range(n_samples):
        if s_i > 0:
            for _ in range(thin):
                theta_cur, ll_cur = _ess_step(
                    theta_cur, ll_cur, mu_p, sig_p, lb_p, ub_p, log_lik, rng
                )
        thetas.append(theta_cur.copy())

    def _build_sample(th):
        log_ell = th[:d]
        ell = np.exp(log_ell)
        sf2 = math.exp(float(th[d]))
        sn2 = math.exp(float(th[d + 1]))
        if kernel == "m52":
            dist = (np.exp(-2.0 * log_ell) @ P_flat).reshape(k, k)
        else:
            dist = (np.exp(-log_ell) @ P_flat).reshape(k, k)
        out = _eval_reml(dist, sf2, sn2)
        if out is None:
            return None
        _, L, _, _, _, Ki_1, s11, m_hat, alpha, cur_jitter = out
        K_inv = cho_solve(L, eye, check_finite=False)
        P_diag = np.maximum(np.diag(K_inv) - (Ki_1 * Ki_1) / s11, 1e-12)
        lpd_s = -0.5 * (_LOG_2PI - np.log(P_diag) + (alpha * alpha) / P_diag)
        if not np.all(np.isfinite(lpd_s)):
            return None
        mu_obs = y - (sn2 + cur_jitter) * alpha
        f_best = float(np.max(mu_obs))
        samp = {
            "ell": ell,
            "sf2": sf2,
            "L0": L[0],
            "alpha": alpha,
            "Ki_1": Ki_1,
            "s11": s11,
            "m_hat": m_hat,
            "f_best": f_best,
        }
        return samp, lpd_s

    samples = []
    lpd_list = []
    for th in thetas:
        built = _build_sample(th)
        if built is not None:
            samples.append(built[0])
            lpd_list.append(built[1])

    if len(samples) == 0:
        built = _build_sample(best_theta)
        if built is None:
            return None
        samples.append(built[0])
        lpd_list.append(built[1])

    lpd_arr = np.vstack(lpd_list)
    lpd_obs = _logsumexp_axis0(lpd_arr) - math.log(float(len(samples)))

    return {
        "kernel": kernel,
        "Xo": Xo,
        "samples": samples,
        "lpd_obs": lpd_obs,
    }


def _log_ei(mu, sigma, f_best, xi=0.0):
    sigma = np.maximum(sigma, 1e-12)
    z = (mu - f_best - xi) / sigma
    log_h = np.empty_like(z)

    m1 = z > -1.0
    if np.any(m1):
        z1 = z[m1]
        h1 = z1 * ndtr(z1) + np.exp(-0.5 * z1 * z1) * _INV_SQRT_2PI
        log_h[m1] = np.log(np.maximum(h1, 1e-300))

    m2 = (~m1) & (z > -10.0)
    if np.any(m2):
        z2 = z[m2]
        c = -z2 * _INV_SQRT_2
        bracket = _INV_SQRT_2PI + 0.5 * z2 * erfcx(c)
        log_h[m2] = -0.5 * z2 * z2 + np.log(np.maximum(bracket, 1e-300))

    m3 = z <= -10.0
    if np.any(m3):
        z3 = z[m3]
        inv_z2 = 1.0 / (z3 * z3)
        series = inv_z2 * (1.0 - inv_z2 * (3.0 - inv_z2 * (15.0 - 105.0 * inv_z2)))
        log_h[m3] = -0.5 * z3 * z3 - _LOG_SQRT_2PI + np.log(np.maximum(series, 1e-300))

    return np.log(sigma) + log_h


def _predict_m52_ensemble(Xo, samples, Xp, xi):
    m = Xp.shape[0]
    x_mean = np.mean(Xo, axis=0)
    Xo_c = Xo - x_mean
    log_ei_acc = None
    chunk = 16384

    for samp in samples:
        ell = samp["ell"]
        sf2 = samp["sf2"]
        L0 = samp["L0"]
        alpha = samp["alpha"]
        Ki_1 = samp["Ki_1"]
        s11 = samp["s11"]
        m_hat = samp["m_hat"]
        f_best = samp["f_best"]

        Xo_s = Xo_c / ell
        Xo_n2 = np.sum(Xo_s * Xo_s, axis=1)
        mu = np.empty(m, dtype=np.float64)
        sigma = np.empty(m, dtype=np.float64)

        for start in range(0, m, chunk):
            end = min(start + chunk, m)
            Xp_s = (Xp[start:end] - x_mean) / ell
            Xp_n2 = np.sum(Xp_s * Xp_s, axis=1)
            r2 = Xp_n2[:, None] + Xo_n2[None, :] - 2.0 * (Xp_s @ Xo_s.T)
            np.maximum(r2, 0.0, out=r2)
            r = np.sqrt(r2)
            a = _SQRT_5 * r
            K_star = sf2 * (1.0 + a + (5.0 / 3.0) * r2) * np.exp(-a)

            mu[start:end] = m_hat + K_star @ alpha
            v = solve_triangular(L0, K_star.T, lower=True, check_finite=False)
            var = sf2 - np.sum(v * v, axis=0)
            u = 1.0 - (K_star @ Ki_1)
            var = var + (u * u) / s11
            sigma[start:end] = np.sqrt(np.maximum(var, 1e-12))

        lei = _log_ei(mu, sigma, f_best, xi=xi)
        log_ei_acc = lei if log_ei_acc is None else np.logaddexp(log_ei_acc, lei)

    return log_ei_acc - math.log(float(len(samples)))


def _predict_l1_ensemble(Xo, samples, Xp, xi):
    m, d = Xp.shape
    k = Xo.shape[0]
    n_s = len(samples)
    inv_ell_mat = np.column_stack([1.0 / samp["ell"] for samp in samples])
    chunk = max(64, min(1024, 500000 // max(1, k * d)))
    out = np.empty(m, dtype=np.float64)
    log_s = math.log(float(n_s))

    for start in range(0, m, chunk):
        end = min(start + chunk, m)
        c = end - start
        D_abs = np.abs(Xp[start:end, None, :] - Xo[None, :, :])
        U = (D_abs.reshape(c * k, d) @ inv_ell_mat).reshape(c, k, n_s)
        chunk_acc = None

        for s_idx, samp in enumerate(samples):
            sf2 = samp["sf2"]
            K_star = sf2 * np.exp(-U[:, :, s_idx])
            mu = samp["m_hat"] + K_star @ samp["alpha"]
            v = solve_triangular(samp["L0"], K_star.T, lower=True, check_finite=False)
            var = sf2 - np.sum(v * v, axis=0)
            u_vec = 1.0 - (K_star @ samp["Ki_1"])
            var = var + (u_vec * u_vec) / samp["s11"]
            sigma = np.sqrt(np.maximum(var, 1e-12))
            lei = _log_ei(mu, sigma, samp["f_best"], xi=xi)
            chunk_acc = lei if chunk_acc is None else np.logaddexp(chunk_acc, lei)

        out[start:end] = chunk_acc - log_s

    return out


def _predict_model_log_ei(model, Xp, xi):
    if model["kernel"] == "m52":
        return _predict_m52_ensemble(model["Xo"], model["samples"], Xp, xi)
    return _predict_l1_ensemble(model["Xo"], model["samples"], Xp, xi)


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

    Xo = np.nan_to_num(Xo, nan=0.5, posinf=1.0, neginf=0.0)
    Xp = np.nan_to_num(Xp, nan=0.5, posinf=1.0, neginf=0.0)
    finite_y = np.isfinite(y)
    if not np.all(finite_y):
        if np.any(finite_y):
            y_min_f = float(np.min(y[finite_y]))
            y_max_f = float(np.max(y[finite_y]))
            span_f = max(y_max_f - y_min_f, 1.0)
            y = np.where(np.isnan(y) | np.isneginf(y), y_min_f - span_f, y)
            y = np.where(np.isposinf(y), y_max_f + span_f, y)
        else:
            y = np.zeros_like(y)

    Xo_rank, Xp_rank, Xo_raw, Xp_raw = _build_feature_views(Xo, Xp)
    if Xo_rank is None:
        return int(rng.integers(m))

    # Pure space-filling exploration when all observed targets are identical.
    y_max = float(np.max(y))
    y_min = float(np.min(y))
    tol = 1e-12 * max(1.0, abs(y_max))
    if y_max - y_min <= tol:
        return _maximin_pick(Xo_rank, Xp_rank, rng)

    y_t = _transform_targets(y)

    # Gentle stagnation-triggered exploration offset in standardized target units.
    first_best = int(np.argmax(y >= y_max - tol))
    stall = (k - 1) - first_best
    if 9 <= k <= 25 and stall >= 4:
        xi = min(0.20, 0.05 * float(stall - 3))
    else:
        xi = 0.0

    # Fit raw view only when rank transform meaningfully alters feature geometry.
    probe_idx = np.linspace(0, m - 1, min(m, 2048), dtype=np.intp)
    diff_obs = float(np.max(np.abs(Xo_rank - Xo_raw)))
    diff_pend = float(np.max(np.abs(Xp_rank[probe_idx] - Xp_raw[probe_idx])))
    use_dual = max(diff_obs, diff_pend) > 0.05

    d_eff = Xo_rank.shape[1]
    work = m * k * d_eff
    if m > 25000 or work > 30000000:
        n_samples, burn, thin = 4, 12, 3
    elif m > 12000 or work > 15000000:
        n_samples, burn, thin = 6, 14, 3
    else:
        n_samples, burn, thin = 8, 16, 3

    specs = [
        ("m52", Xo_rank, Xp_rank),
        ("l1", Xo_rank, Xp_rank),
    ]
    if use_dual:
        specs.append(("m52", Xo_raw, Xp_raw))
        specs.append(("l1", Xo_raw, Xp_raw))

    models = []
    model_Xp = []
    for kern, Xo_v, Xp_v in specs:
        mod = _fit_and_sample_gp(Xo_v, y_t, kern, n_samples, burn, thin, rng)
        if mod is not None:
            models.append(mod)
            model_Xp.append(Xp_v)

    if len(models) == 0:
        return _maximin_pick(Xo_rank, Xp_rank, rng)

    lpd_mat = np.column_stack([mod["lpd_obs"] for mod in models])
    weights = _stacking_weights(lpd_mat)

    keep = [i for i, wi in enumerate(weights) if wi >= 0.01]
    if not keep:
        keep = [int(np.argmax(weights))]
    w_keep = weights[keep]
    w_keep = w_keep / float(np.sum(w_keep))

    score = None
    for idx_pos, mod_idx in enumerate(keep):
        log_w = math.log(float(w_keep[idx_pos]))
        lei = _predict_model_log_ei(models[mod_idx], model_Xp[mod_idx], xi)
        term = log_w + lei
        score = term if score is None else np.logaddexp(score, term)

    if not np.all(np.isfinite(score)):
        score = np.where(np.isfinite(score), score, -1e300)
    max_s = float(np.max(score))
    ties = np.flatnonzero(score >= max_s - 1e-12 * max(1.0, abs(max_s)))
    if len(ties) == 1:
        return int(ties[0])
    if len(ties) == 0:
        return int(np.argmax(score))
    return int(rng.choice(ties))
