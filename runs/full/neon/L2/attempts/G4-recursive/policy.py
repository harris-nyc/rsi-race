"""Generation 4 search policy: Dual-geometry ARD Matérn-5/2 GP with Adaptive Log-EI / Mixture GP-UCB.

Builds on the G1 dual-geometry ARD Matérn-5/2 GP surrogate while fixing 1-step EI myopia
on plateaus and multimodal/conditional local basins:
  1. Unsupervised empirical-CDF (mid-rank) feature view alongside the raw [0, 1] view,
     combined via exact Bayesian Model Averaging over their REML MAP log-posteriors.
  2. Monotonic hybrid target warp (50/50 normal-score and smooth lower-tail-compressed
     standardization) that suppresses catastrophic low outliers while preserving top-end
     resolution.
  3. Dimension-scaled ARD Matérn-5/2 GP fitted by REML with analytical gradients,
     Universal Kriging mean/variance, and multi-start L-BFGS-B anchored by an isotropic pre-fit.
  4. Adaptive Log-EI / Mixture GP-UCB portfolio:
     - Uses pure BMA Log-EI (xi=0) whenever search is making progress and on alternating
       exploitation steps immediately following an exploration probe, preserving rapid
       early anytime climbing on smooth and high-dimensional tasks.
     - Computes stagnation relative to actual BO trials (excluding the initial random
       design rows) and switches on even stagnation steps—or immediately on a confirmed
       flat incumbent plateau—to exact BMA Mixture GP-UCB using the law of total variance
       across feature views (including inter-geometry epistemic disagreement) with a
       dimension-scaled, smoothly escalating confidence bound.
"""
import math
import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from scipy.optimize import minimize
from scipy.special import erfcx, ndtr, ndtri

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

    # Plug-in denoised incumbent: mu(X_obs) = y - (sn2 + jitter) * alpha.
    mu_obs = y - (sn2 + cur_jitter) * alpha
    f_best = float(np.max(mu_obs))

    return {
        "Xo": Xo,
        "ell": ell,
        "sf2": sf2,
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
    sigma = np.empty(m, dtype=np.float64)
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
        var = sf2 - np.sum(v * v, axis=0)
        u = 1.0 - (K_star @ Ki_1)
        var = var + (u * u) / s11
        sigma[start:end] = np.sqrt(np.maximum(var, 1e-12))

    return mu, sigma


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


def _score_acquisition(gp1, Xp1, gp2, Xp2, use_ucb, beta):
    if gp1 is not None and gp2 is not None:
        lp1 = gp1["log_post"]
        lp2 = gp2["log_post"]
        if lp1 - lp2 > 20.0:
            gp2 = None
        elif lp2 - lp1 > 20.0:
            gp1 = None

    if gp1 is not None and gp2 is not None:
        lp_max = max(gp1["log_post"], gp2["log_post"])
        w1 = math.exp(gp1["log_post"] - lp_max)
        w2 = math.exp(gp2["log_post"] - lp_max)
        w_sum = w1 + w2
        p1 = w1 / w_sum
        p2 = w2 / w_sum
        mu1, sig1 = _predict_gp(gp1, Xp1)
        mu2, sig2 = _predict_gp(gp2, Xp2)
        if use_ucb:
            mu_mix = p1 * mu1 + p2 * mu2
            diff = mu1 - mu2
            var_mix = (
                p1 * (sig1 * sig1)
                + p2 * (sig2 * sig2)
                + (p1 * p2) * (diff * diff)
            )
            return mu_mix + beta * np.sqrt(np.maximum(var_mix, 1e-12))
        lei1 = _log_ei(mu1, sig1, gp1["f_best"], xi=0.0)
        lei2 = _log_ei(mu2, sig2, gp2["f_best"], xi=0.0)
        return np.logaddexp(math.log(p1) + lei1, math.log(p2) + lei2)

    gp, Xp = (gp1, Xp1) if gp1 is not None else (gp2, Xp2)
    mu, sig = _predict_gp(gp, Xp)
    if use_ucb:
        return mu + beta * sig
    return _log_ei(mu, sig, gp["f_best"], xi=0.0)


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

    # Measure stagnation in BO trials (excluding the 5-point random warm start).
    first_best = int(np.argmax(y >= y_max - tol))
    init_end = min(k - 1, 4)
    stall = (k - 1) - max(first_best, init_end)
    n_at_max = int(np.sum(y >= y_max - tol))
    plateau_hit = (stall == 1) and (y[-1] >= y_max - tol) and (n_at_max >= 3)
    use_ucb = (stall >= 2 and (stall % 2 == 0)) or plateau_hit
    if use_ucb:
        d_act = Xo_rank.shape[1]
        rep = max(1, stall // 2)
        beta = min(
            5.0,
            math.sqrt(2.0 * math.log(float(d_act) + 5.0)) + 0.75 * float(rep - 1),
        )
    else:
        beta = 0.0

    # Fit raw view only when rank transform meaningfully alters feature geometry.
    probe_idx = np.linspace(0, m - 1, min(m, 2048), dtype=np.intp)
    diff_obs = float(np.max(np.abs(Xo_rank - Xo_raw)))
    diff_pend = float(np.max(np.abs(Xp_rank[probe_idx] - Xp_raw[probe_idx])))
    use_dual = max(diff_obs, diff_pend) > 0.05

    gp_rank = _fit_gp(Xo_rank, y_t, rng)
    gp_raw = _fit_gp(Xo_raw, y_t, rng) if use_dual else None

    if gp_rank is None and gp_raw is None:
        return _maximin_pick(Xo_rank, Xp_rank, rng)

    score = _score_acquisition(gp_rank, Xp_rank, gp_raw, Xp_raw, use_ucb, beta)

    if not np.all(np.isfinite(score)):
        score = np.where(np.isfinite(score), score, -1e300)
    max_s = float(np.max(score))
    ties = np.flatnonzero(score >= max_s - 1e-12 * max(1.0, abs(max_s)))
    if len(ties) == 1:
        return int(ties[0])
    if len(ties) == 0:
        return int(np.argmax(score))
    return int(rng.choice(ties))
