"""Generation 2 search policy: Dual-geometry ARD Matérn-5/2 GP with Anti-Collapse
Target Scaling and Noise-Aware Augmented Log-EI.

Key improvements over Generation 1:
  1. Unbiased-baseline, soft-capped lower-log target scaling replaces rank-Gaussian and
     all-sample median clipping. Anchoring the vertical scale to the initial random design
     (with outlier-safe lower-quantile fallback) prevents adaptive-sampling collapse onto
     a local mode, stops top-end noise amplification, and preserves gradients outside the
     current local basin while cleanly bounding catastrophic low outliers.
  2. Noise-aware Augmented Log-EI (Huang et al. 2006) multiplies EI by the exact
     uncertainty-reduction factor 1 - sn / sqrt(var + sn^2) in cancellation-free log form,
     penalizing re-sampling of noise-saturated local peaks while reducing smoothly to
     standard Log-EI on noiseless tasks.
  3. Noise-calibrated policy-trial stagnation detection counts trials since the last
     meaningful improvement (above a noise-scaled margin) without blocking early plateau
     escape or resetting on noise-scale ticks.
"""
import math
import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from scipy.optimize import minimize
from scipy.special import erfcx, ndtr

_SQRT_5 = math.sqrt(5.0)
_SQRT_2PI = math.sqrt(2.0 * math.pi)
_INV_SQRT_2PI = 1.0 / _SQRT_2PI
_LOG_SQRT_2PI = 0.5 * math.log(2.0 * math.pi)
_INV_SQRT_2 = 1.0 / math.sqrt(2.0)


def _standardize(v):
    s = float(np.std(v))
    if s > 1e-12:
        return (v - float(np.mean(v))) / s
    return np.zeros_like(v)


def _transform_targets(y):
    k = len(y)
    y_max = float(np.max(y))
    tol = 1e-12 * max(1.0, abs(y_max))

    # Anchor scale to the unbiased initial random design so adaptive clustering near a
    # local peak does not collapse the vertical scale or inflate top-end noise.
    n_init = min(k, 5)
    y_init = y[:n_init]
    s_med_init = y_max - float(np.median(y_init))
    s_low_init = y_max - float(np.quantile(y_init, 0.25))
    if s_med_init > tol:
        s_init = min(s_low_init, 3.0 * s_med_init) if s_low_init > tol else s_med_init
    else:
        s_init = s_low_init

    s_q25 = y_max - float(np.quantile(y, 0.25))
    s_med_all = y_max - float(np.median(y))

    if s_init > tol:
        if k > 10 and s_q25 > tol and s_init > 10.0 * s_q25:
            scale = s_q25
        elif k >= 8 and s_med_all > tol and s_init > 100.0 * s_med_all:
            scale = s_med_all
        else:
            scale = s_init
    elif s_q25 > tol:
        scale = s_q25
    else:
        scale = max(y_max - float(np.min(y)), tol)

    t = (y - y_max) / scale
    u = np.minimum(np.maximum(-1.0 - t, 0.0), 1e12)
    # C1-smooth, strictly monotonic, softly capped lower-tail log compression:
    # exact linear identity for t >= -1; smoothly bounded near -1 - log(16) ~= -3.77
    # so catastrophic low outliers cannot squash the good region while moderate slopes
    # below the local mode remain well resolved.
    g = np.where(t < -1.0, -1.0 - np.log1p(u / (1.0 + u / 15.0)), t)
    return _standardize(g)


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


def _fit_gp(Xo, y, rng):
    k, d = Xo.shape
    ones = np.ones(k, dtype=np.float64)
    eye = np.eye(k, dtype=np.float64)

    D = np.empty((d, k, k), dtype=np.float64)
    for j in range(d):
        diff = Xo[:, j:j + 1] - Xo[:, j:j + 1].T
        D[j] = diff * diff
    D_flat = D.reshape(d, k * k)
    D_sum = np.sum(D, axis=0)

    # Dimension-scaled log-lengthscale prior so typical pairwise r is O(1) for any d.
    mu_ell = math.log(0.6 * math.sqrt(float(d)))
    sig_ell = 1.25
    inv_sig_ell2 = 1.0 / (sig_ell * sig_ell)
    mu_sf2 = 0.0
    inv_sig_sf2 = 1.0 / (1.5 * 1.5)
    mu_sn2 = math.log(1e-3)
    inv_sig_sn2 = 1.0 / (2.5 * 2.5)

    lb_ell = math.log(0.02)
    ub_ell = math.log(50.0 * math.sqrt(float(d)))
    lb_sf2, ub_sf2 = math.log(0.05), math.log(20.0)
    lb_sn2, ub_sn2 = math.log(1e-5), math.log(2.0)

    def _eval_reml(r2, sf2, sn2):
        r = np.sqrt(np.maximum(r2, 0.0))
        a = _SQRT_5 * r
        exp_a = np.exp(-a)
        K_sig = sf2 * (1.0 + a + (5.0 / 3.0) * r2) * exp_a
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
        Ki_y = cho_solve(L, y, check_finite=False)
        Ki_1 = cho_solve(L, ones, check_finite=False)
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

    # Step 1: Fast 3-parameter isotropic pre-fit to anchor ARD optimization.
    def iso_obj_grad(p):
        log_ell, log_sf2, log_sn2 = float(p[0]), float(p[1]), float(p[2])
        inv_ell2 = math.exp(-2.0 * log_ell)
        sf2 = math.exp(log_sf2)
        sn2 = math.exp(log_sn2)
        out = _eval_reml(D_sum * inv_ell2, sf2, sn2)
        if out is None:
            return 1e12, np.zeros(3, dtype=np.float64)
        nlml, L, K_sig, a, exp_a, Ki_1, s11, _, alpha, _ = out
        K_inv = cho_solve(L, eye, check_finite=False)
        W = K_inv - np.outer(alpha, alpha) - np.outer(Ki_1, Ki_1) / s11
        M = (5.0 / 6.0) * sf2 * (1.0 + a) * exp_a * W

        g_ell = float(np.sum(M * D_sum)) * inv_ell2 + (log_ell - mu_ell) * inv_sig_ell2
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
            options={"maxiter": 30, "ftol": 1e-6},
        )
        if np.isfinite(res_iso.fun) and np.all(np.isfinite(res_iso.x)):
            iso_best = res_iso.x
    except Exception:
        pass

    # Step 2: Multi-start ARD REML MAP optimization with exact analytical gradients.
    def ard_obj_grad(theta):
        log_ell = theta[:d]
        log_sf2 = float(theta[d])
        log_sn2 = float(theta[d + 1])
        inv_ell2 = np.exp(-2.0 * log_ell)
        sf2 = math.exp(log_sf2)
        sn2 = math.exp(log_sn2)
        r2 = (inv_ell2 @ D_flat).reshape(k, k)
        out = _eval_reml(r2, sf2, sn2)
        if out is None:
            return 1e12, np.zeros(d + 2, dtype=np.float64)
        nlml, L, K_sig, a, exp_a, Ki_1, s11, _, alpha, _ = out
        K_inv = cho_solve(L, eye, check_finite=False)
        W = K_inv - np.outer(alpha, alpha) - np.outer(Ki_1, Ki_1) / s11
        M = (5.0 / 6.0) * sf2 * (1.0 + a) * exp_a * W

        grad = np.empty(d + 2, dtype=np.float64)
        grad[:d] = (D_flat @ M.ravel()) * inv_ell2 + (log_ell - mu_ell) * inv_sig_ell2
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
    if d <= 40:
        rand_ell = np.clip(mu_ell + rng.normal(0.0, 0.6, size=d), lb_ell, ub_ell)
        starts.append(np.concatenate((rand_ell, [0.0, math.log(5e-2)])))

    best_theta = starts[0].copy()
    best_obj, _ = ard_obj_grad(best_theta)
    max_it = 45 if d <= 30 else 30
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

    ell = np.exp(best_theta[:d])
    inv_ell2 = np.exp(-2.0 * best_theta[:d])
    sf2 = math.exp(float(best_theta[d]))
    sn2 = math.exp(float(best_theta[d + 1]))
    r2 = (inv_ell2 @ D_flat).reshape(k, k)
    out = _eval_reml(r2, sf2, sn2)
    if out is None:
        return None
    _, L, _, _, _, Ki_1, s11, m_hat, alpha, cur_jitter = out

    sn2_eff = sn2 + cur_jitter
    # Plug-in denoised incumbent: mu(X_obs) = y - (sn2 + jitter) * alpha.
    mu_obs = y - sn2_eff * alpha
    f_best = float(np.max(mu_obs))

    return {
        "Xo": Xo,
        "ell": ell,
        "sf2": sf2,
        "sn2_eff": sn2_eff,
        "L": L,
        "alpha": alpha,
        "Ki_1": Ki_1,
        "s11": s11,
        "m_hat": m_hat,
        "f_best": f_best,
        "log_post": -best_obj,
    }


def _predict_gp(gp, Xp):
    Xo = gp["Xo"]
    ell = gp["ell"]
    sf2 = gp["sf2"]
    L0 = gp["L"][0]
    alpha = gp["alpha"]
    Ki_1 = gp["Ki_1"]
    s11 = gp["s11"]
    m_hat = gp["m_hat"]

    x_mean = np.mean(Xo, axis=0)
    Xo_s = (Xo - x_mean) / ell
    Xo_n2 = np.sum(Xo_s * Xo_s, axis=1)

    m = Xp.shape[0]
    mu = np.empty(m, dtype=np.float64)
    var = np.empty(m, dtype=np.float64)
    chunk = 16384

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
        v_pred = sf2 - np.sum(v * v, axis=0)
        u = 1.0 - (K_star @ Ki_1)
        v_pred = v_pred + (u * u) / s11
        var[start:end] = np.maximum(v_pred, 1e-12)

    return mu, var


def _log_aei(mu, var, f_best, sn2_eff, xi=0.0):
    var = np.maximum(var, 1e-12)
    sigma = np.sqrt(var)
    log_sigma = 0.5 * np.log(var)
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

    log_ei = log_sigma + log_h
    if sn2_eff > 0.0:
        sn = math.sqrt(sn2_eff)
        v_tot = var + sn2_eff
        s_tot = np.sqrt(v_tot)
        # Cancellation-free log(1 - sn / sqrt(var + sn^2))
        log_info = 2.0 * log_sigma - 0.5 * np.log(v_tot) - np.log(s_tot + sn)
        return log_ei + log_info
    return log_ei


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

    # Fit raw view only when rank transform meaningfully alters feature geometry.
    probe_idx = np.linspace(0, m - 1, min(m, 2048), dtype=np.intp)
    diff_obs = float(np.max(np.abs(Xo_rank - Xo_raw)))
    diff_pend = float(np.max(np.abs(Xp_rank[probe_idx] - Xp_raw[probe_idx])))
    use_dual = max(diff_obs, diff_pend) > 0.05

    gp_rank = _fit_gp(Xo_rank, y_t, rng)
    gp_raw = _fit_gp(Xo_raw, y_t, rng) if use_dual else None

    if gp_rank is None and gp_raw is None:
        return _maximin_pick(Xo_rank, Xp_rank, rng)

    # Determine BMA weights and noise estimate before computing stagnation offset.
    mode = "rank"
    log_w1 = 0.0
    log_w2 = 0.0
    if gp_rank is not None and gp_raw is not None:
        lp1 = gp_rank["log_post"]
        lp2 = gp_raw["log_post"]
        if lp1 - lp2 > 20.0:
            mode = "rank"
            sn_hat = math.sqrt(gp_rank["sn2_eff"])
        elif lp2 - lp1 > 20.0:
            mode = "raw"
            sn_hat = math.sqrt(gp_raw["sn2_eff"])
        else:
            mode = "both"
            lp_max = max(lp1, lp2)
            w1 = math.exp(lp1 - lp_max)
            w2 = math.exp(lp2 - lp_max)
            w_sum = w1 + w2
            log_w1 = math.log(w1 / w_sum)
            log_w2 = math.log(w2 / w_sum)
            sn_hat = (
                w1 * math.sqrt(gp_rank["sn2_eff"]) + w2 * math.sqrt(gp_raw["sn2_eff"])
            ) / w_sum
    elif gp_rank is not None:
        mode = "rank"
        sn_hat = math.sqrt(gp_rank["sn2_eff"])
    else:
        mode = "raw"
        sn_hat = math.sqrt(gp_raw["sn2_eff"])

    # Noise-calibrated stagnation offset measured in policy trials since the last
    # meaningful gain (above a noise-scaled margin in standardized target units).
    n_init = min(k, 5)
    y_t_best = float(np.max(y_t))
    delta = min(0.25, max(0.05, 0.5 * sn_hat))
    if float(np.max(y_t[:n_init])) >= y_t_best - delta:
        policy_stall = k - n_init
    else:
        first_good = n_init + int(np.argmax(y_t[n_init:] >= y_t_best - delta))
        policy_stall = (k - 1) - first_good

    if k <= 26 and policy_stall >= 2:
        xi = min(0.30, 0.075 * float(policy_stall - 1))
    else:
        xi = 0.0

    if mode == "both":
        mu1, var1 = _predict_gp(gp_rank, Xp_rank)
        mu2, var2 = _predict_gp(gp_raw, Xp_raw)
        laei1 = _log_aei(mu1, var1, gp_rank["f_best"], gp_rank["sn2_eff"], xi=xi)
        laei2 = _log_aei(mu2, var2, gp_raw["f_best"], gp_raw["sn2_eff"], xi=xi)
        score = np.logaddexp(log_w1 + laei1, log_w2 + laei2)
    elif mode == "rank":
        mu1, var1 = _predict_gp(gp_rank, Xp_rank)
        score = _log_aei(mu1, var1, gp_rank["f_best"], gp_rank["sn2_eff"], xi=xi)
    else:
        mu2, var2 = _predict_gp(gp_raw, Xp_raw)
        score = _log_aei(mu2, var2, gp_raw["f_best"], gp_raw["sn2_eff"], xi=xi)

    if not np.all(np.isfinite(score)):
        score = np.where(np.isfinite(score), score, -1e300)
    max_s = float(np.max(score))
    ties = np.flatnonzero(score >= max_s - 1e-12 * max(1.0, abs(max_s)))
    if len(ties) == 1:
        return int(ties[0])
    if len(ties) == 0:
        return int(np.argmax(score))
    return int(rng.choice(ties))
