"""Generation 3 search policy: Fully Bayesian Dual-Geometry ARD Matérn-5/2 GP with Log-NEI.

Upgrades G1's single-MAP plug-in Log-EI to a fully Bayesian acquisition over both GP
hyperparameter uncertainty and latent incumbent uncertainty:
  1. Dual feature geometry (empirical-CDF mid-rank view + raw [0, 1] view) combined via
     Bayesian Model Averaging weighted by REML MAP log-posteriors.
  2. Monotonic hybrid target warp (50/50 normal-score and lower-tail-compressed
     standardization) preserving upper-tail resolution while suppressing extreme outliers.
  3. Fully Bayesian ARD Matérn-5/2 GP: multi-start REML MAP initialization followed by
     tuning-free blocked/joint Elliptical Slice Sampling (ESS) from the exact REML
     posterior over (log_ell, log_sf2, log_sn2) under a dimension-scaled sqrt(d) prior
     and a calibrated signal-variance prior for unit-variance targets.
  4. Exact Rao-Blackwellized Log-NEI: for each posterior GP sample with non-negligible
     noise, draws antithetic joint posterior realizations f_obs ~ p(f(X_obs) | y, theta)
     and averages closed-form conditional noiseless Log-EI over f(x) | f_obs. Eliminates
     plug-in EI's spurious positive improvement near already-sampled noisy points while
     reducing automatically to exact noiseless Log-EI when sn2 / sf2 <= 1e-4.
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
_TWO_PI = 2.0 * math.pi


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


def _matern52_unit(r2):
    r2_pos = np.maximum(r2, 0.0)
    r = np.sqrt(r2_pos)
    a = _SQRT_5 * r
    exp_a = np.exp(-a)
    return (1.0 + a + (5.0 / 3.0) * r2_pos) * exp_a, a, exp_a


def _eval_reml_from_unit(K_unit, sf2, sn2, y, ones, eye):
    K_sig = sf2 * K_unit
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
    return nlml, L, K_sig, Ki_1, s11, m_hat, alpha, cur_jitter


def _fit_gp_map(Xo, y, rng):
    k, d = Xo.shape
    ones = np.ones(k, dtype=np.float64)
    eye = np.eye(k, dtype=np.float64)

    D = np.empty((d, k, k), dtype=np.float64)
    for j in range(d):
        diff = Xo[:, j:j + 1] - Xo[:, j:j + 1].T
        D[j] = diff * diff
    D_flat = D.reshape(d, k * k)
    D_sum = np.sum(D, axis=0)

    # Dimension-scaled lengthscale prior and unit-variance-calibrated signal prior
    # so posterior integration over hyperparameters stays well-behaved at small k.
    mu_ell = math.log(0.6 * math.sqrt(float(d)))
    sig_ell = 1.0
    inv_sig_ell2 = 1.0 / (sig_ell * sig_ell)
    mu_sf2 = 0.0
    sig_sf2 = 0.75
    inv_sig_sf2 = 1.0 / (sig_sf2 * sig_sf2)
    mu_sn2 = math.log(1e-3)
    sig_sn2 = 2.5
    inv_sig_sn2 = 1.0 / (sig_sn2 * sig_sn2)

    lb_ell = math.log(0.02)
    ub_ell = math.log(30.0 * math.sqrt(float(d)))
    lb_sf2, ub_sf2 = math.log(0.1), math.log(6.0)
    lb_sn2, ub_sn2 = math.log(1e-5), math.log(1.5)

    # Step 1: Fast 3-parameter isotropic pre-fit to anchor ARD optimization.
    def iso_obj_grad(p):
        log_ell, log_sf2, log_sn2 = float(p[0]), float(p[1]), float(p[2])
        inv_ell2 = math.exp(-2.0 * log_ell)
        sf2 = math.exp(log_sf2)
        sn2 = math.exp(log_sn2)
        K_unit, a, exp_a = _matern52_unit(D_sum * inv_ell2)
        out = _eval_reml_from_unit(K_unit, sf2, sn2, y, ones, eye)
        if out is None:
            return 1e12, np.zeros(3, dtype=np.float64)
        nlml, L, K_sig, Ki_1, s11, _, alpha, _ = out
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
        K_unit, a, exp_a = _matern52_unit(r2)
        out = _eval_reml_from_unit(K_unit, sf2, sn2, y, ones, eye)
        if out is None:
            return 1e12, np.zeros(d + 2, dtype=np.float64)
        nlml, L, K_sig, Ki_1, s11, _, alpha, _ = out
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
        rand_ell = np.clip(mu_ell + rng.normal(0.0, 0.5, size=d), lb_ell, ub_ell)
        starts.append(np.concatenate((rand_ell, [0.0, math.log(5e-2)])))

    best_theta = starts[0].copy()
    best_obj, _ = ard_obj_grad(best_theta)
    max_it = 40 if d <= 30 else 25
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

    inv_ell2 = np.exp(-2.0 * best_theta[:d])
    K_unit_map, _, _ = _matern52_unit((inv_ell2 @ D_flat).reshape(k, k))
    out = _eval_reml_from_unit(
        K_unit_map,
        math.exp(float(best_theta[d])),
        math.exp(float(best_theta[d + 1])),
        y,
        ones,
        eye,
    )
    if out is None:
        return None

    return {
        "Xo": Xo,
        "y": y,
        "D_flat": D_flat,
        "ones": ones,
        "eye": eye,
        "theta_map": best_theta,
        "K_unit_map": K_unit_map,
        "ll_map": -out[0],
        "log_post": -best_obj,
        "prior": (mu_ell, sig_ell, mu_sf2, sig_sf2, mu_sn2, sig_sn2),
        "bounds": (lb_ell, ub_ell, lb_sf2, ub_sf2, lb_sn2, ub_sn2),
    }


def _sample_gp_posterior(fit, n_samples, rng):
    """Draw hyperparameter samples from the exact REML posterior via Elliptical Slice Sampling.

    Alternates blocked ESS (log_ell conditional on variances, then variances reusing K_unit)
    with joint ESS over all d+2 hyperparameters so both correlated ridges and differing
    marginal scales mix cleanly without step-size tuning.
    """
    Xo = fit["Xo"]
    y = fit["y"]
    D_flat = fit["D_flat"]
    ones = fit["ones"]
    eye = fit["eye"]
    theta_map = fit["theta_map"]
    mu_ell, sig_ell, mu_sf2, sig_sf2, mu_sn2, sig_sn2 = fit["prior"]
    lb_ell, ub_ell, lb_sf2, ub_sf2, lb_sn2, ub_sn2 = fit["bounds"]

    k, d = Xo.shape
    f_ell = theta_map[:d] - mu_ell
    f_var = np.array([theta_map[d] - mu_sf2, theta_map[d + 1] - mu_sn2], dtype=np.float64)
    cur_K_unit = fit["K_unit_map"]
    cur_ll = float(fit["ll_map"])

    n_burn = 6
    thin = 3
    total_sweeps = n_burn + n_samples * thin
    samples = []

    for sweep in range(total_sweeps):
        if sweep % 2 == 0:
            # Block 1: update log_ell holding (sf2, sn2) fixed.
            sf2_cur = math.exp(mu_sf2 + float(f_var[0]))
            sn2_cur = math.exp(mu_sn2 + float(f_var[1]))
            nu_ell = rng.normal(0.0, sig_ell, size=d)
            log_y = cur_ll + math.log(max(float(rng.random()), 1e-300))
            phi = float(rng.uniform(0.0, _TWO_PI))
            phi_min, phi_max = phi - _TWO_PI, phi
            for _ in range(25):
                cand = f_ell * math.cos(phi) + nu_ell * math.sin(phi)
                log_ell_c = mu_ell + cand
                if np.all((log_ell_c >= lb_ell) & (log_ell_c <= ub_ell)):
                    inv_ell2_c = np.exp(-2.0 * log_ell_c)
                    K_u_c, _, _ = _matern52_unit((inv_ell2_c @ D_flat).reshape(k, k))
                    out_c = _eval_reml_from_unit(K_u_c, sf2_cur, sn2_cur, y, ones, eye)
                    if out_c is not None and -out_c[0] > log_y:
                        f_ell = cand
                        cur_K_unit = K_u_c
                        cur_ll = -out_c[0]
                        break
                if phi < 0.0:
                    phi_min = phi
                else:
                    phi_max = phi
                phi = float(rng.uniform(phi_min, phi_max))

            # Block 2: update (log_sf2, log_sn2) reusing cur_K_unit.
            nu_var = np.array(
                [rng.normal(0.0, sig_sf2), rng.normal(0.0, sig_sn2)],
                dtype=np.float64,
            )
            log_y = cur_ll + math.log(max(float(rng.random()), 1e-300))
            phi = float(rng.uniform(0.0, _TWO_PI))
            phi_min, phi_max = phi - _TWO_PI, phi
            for _ in range(25):
                cand = f_var * math.cos(phi) + nu_var * math.sin(phi)
                lsf_c = mu_sf2 + float(cand[0])
                lsn_c = mu_sn2 + float(cand[1])
                if lb_sf2 <= lsf_c <= ub_sf2 and lb_sn2 <= lsn_c <= ub_sn2:
                    out_c = _eval_reml_from_unit(
                        cur_K_unit, math.exp(lsf_c), math.exp(lsn_c), y, ones, eye
                    )
                    if out_c is not None and -out_c[0] > log_y:
                        f_var = cand
                        cur_ll = -out_c[0]
                        break
                if phi < 0.0:
                    phi_min = phi
                else:
                    phi_max = phi
                phi = float(rng.uniform(phi_min, phi_max))
        else:
            # Joint ESS update over all d+2 hyperparameters.
            nu_ell = rng.normal(0.0, sig_ell, size=d)
            nu_var = np.array(
                [rng.normal(0.0, sig_sf2), rng.normal(0.0, sig_sn2)],
                dtype=np.float64,
            )
            log_y = cur_ll + math.log(max(float(rng.random()), 1e-300))
            phi = float(rng.uniform(0.0, _TWO_PI))
            phi_min, phi_max = phi - _TWO_PI, phi
            for _ in range(25):
                c_phi = math.cos(phi)
                s_phi = math.sin(phi)
                cand_ell = f_ell * c_phi + nu_ell * s_phi
                cand_var = f_var * c_phi + nu_var * s_phi
                log_ell_c = mu_ell + cand_ell
                lsf_c = mu_sf2 + float(cand_var[0])
                lsn_c = mu_sn2 + float(cand_var[1])
                if (
                    lb_sf2 <= lsf_c <= ub_sf2
                    and lb_sn2 <= lsn_c <= ub_sn2
                    and np.all((log_ell_c >= lb_ell) & (log_ell_c <= ub_ell))
                ):
                    inv_ell2_c = np.exp(-2.0 * log_ell_c)
                    K_u_c, _, _ = _matern52_unit((inv_ell2_c @ D_flat).reshape(k, k))
                    out_c = _eval_reml_from_unit(
                        K_u_c, math.exp(lsf_c), math.exp(lsn_c), y, ones, eye
                    )
                    if out_c is not None and -out_c[0] > log_y:
                        f_ell = cand_ell
                        f_var = cand_var
                        cur_K_unit = K_u_c
                        cur_ll = -out_c[0]
                        break
                if phi < 0.0:
                    phi_min = phi
                else:
                    phi_max = phi
                phi = float(rng.uniform(phi_min, phi_max))

        if sweep >= n_burn and (sweep - n_burn) % thin == thin - 1:
            samples.append(
                (
                    mu_ell + f_ell.copy(),
                    math.exp(mu_sf2 + float(f_var[0])),
                    math.exp(mu_sn2 + float(f_var[1])),
                    cur_K_unit.copy(),
                )
            )

    return samples


def _build_nei_model(Xo, y, ones, eye, log_ell, sf2, sn2, K_unit, rng, n_f_samples=8):
    """Build Rao-Blackwellized conditional-EI representation for one GP sample.

    When sn2_eff > 1e-4 * sf2, draws antithetic joint posterior realizations
    f_obs ~ p(f(X_obs) | y, theta) under Universal Kriging and prepares the exact
    noiseless conditional distribution f(x) | f_obs, so NEI vanishes smoothly at
    already-evaluated points even under high observation noise.
    """
    out = _eval_reml_from_unit(K_unit, sf2, sn2, y, ones, eye)
    if out is None:
        return None
    _, L_y, K_sig, Ki_1, s11, m_hat, alpha, cur_jitter = out
    sn2_eff = sn2 + cur_jitter
    mu_obs = y - sn2_eff * alpha
    ell = np.exp(log_ell)

    L_pred = L_y[0]
    Alpha_pred = alpha[:, None]
    m_hat_pred = np.array([m_hat], dtype=np.float64)
    Ki_1_pred = Ki_1
    s11_pred = s11
    f_best_pred = np.array([float(np.max(mu_obs))], dtype=np.float64)

    if sn2_eff > 1e-4 * sf2 and n_f_samples > 1:
        V = solve_triangular(L_y[0], K_sig, lower=True, check_finite=False)
        u_obs = sn2_eff * Ki_1
        Sigma_obs = K_sig - V.T @ V + np.outer(u_obs, u_obs) / s11
        Sigma_obs = 0.5 * (Sigma_obs + Sigma_obs.T)
        try:
            eigvals, eigvecs = np.linalg.eigh(Sigma_obs)
        except np.linalg.LinAlgError:
            eigvals = None
        if eigvals is not None:
            tol_eig = 1e-12 * max(sf2, 1.0)
            eigvals = np.where(eigvals > tol_eig, eigvals, 0.0)
            if np.any(eigvals > 0.0):
                R = eigvecs * np.sqrt(eigvals)[None, :]
                half = max(1, n_f_samples // 2)
                Z_half = rng.standard_normal((len(y), half))
                Z = np.concatenate((Z_half, -Z_half), axis=1)
                F_obs = mu_obs[:, None] + R @ Z

                L_0 = None
                j0 = max(1e-6 * sf2, 1e-8)
                for _ in range(5):
                    try:
                        L_0 = cho_factor(
                            K_sig + j0 * eye, lower=True, check_finite=False
                        )
                        break
                    except np.linalg.LinAlgError:
                        j0 *= 10.0

                if L_0 is not None and np.all(np.diag(L_0[0]) > 0.0):
                    Ki0_1 = cho_solve(L_0, ones, check_finite=False)
                    s11_0 = float(ones @ Ki0_1)
                    if np.isfinite(s11_0) and s11_0 > 1e-12:
                        Ki0_F = cho_solve(L_0, F_obs, check_finite=False)
                        m_hat_0 = (ones @ Ki0_F) / s11_0
                        Alpha_0 = Ki0_F - np.outer(Ki0_1, m_hat_0)
                        f_best_0 = np.max(F_obs, axis=0)
                        if (
                            np.all(np.isfinite(Alpha_0))
                            and np.all(np.isfinite(m_hat_0))
                            and np.all(np.isfinite(f_best_0))
                        ):
                            L_pred = L_0[0]
                            Alpha_pred = Alpha_0
                            m_hat_pred = m_hat_0
                            Ki_1_pred = Ki0_1
                            s11_pred = s11_0
                            f_best_pred = f_best_0

    return {
        "Xo": Xo,
        "ell": ell,
        "sf2": sf2,
        "L_pred": L_pred,
        "Alpha_pred": Alpha_pred,
        "m_hat_pred": m_hat_pred,
        "Ki_1_pred": Ki_1_pred,
        "s11_pred": s11_pred,
        "f_best_pred": f_best_pred,
    }


def _log_ei(mu, sigma, f_best, xi=0.0):
    sigma = np.maximum(sigma, 1e-12)
    z = np.clip((mu - f_best - xi) / sigma, -1e6, 1e6)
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


def _score_nei_model(model, Xp, xi=0.0):
    Xo = model["Xo"]
    ell = model["ell"]
    sf2 = model["sf2"]
    L_pred = model["L_pred"]
    Alpha_pred = model["Alpha_pred"]
    m_hat_pred = model["m_hat_pred"]
    Ki_1_pred = model["Ki_1_pred"]
    s11_pred = model["s11_pred"]
    f_best_pred = model["f_best_pred"]
    n_f = Alpha_pred.shape[1]

    x_mean = np.mean(Xo, axis=0)
    Xo_s = (Xo - x_mean) / ell
    Xo_n2 = np.sum(Xo_s * Xo_s, axis=1)

    m = Xp.shape[0]
    out = np.empty(m, dtype=np.float64)
    chunk = 4096

    for start in range(0, m, chunk):
        end = min(start + chunk, m)
        Xp_s = (Xp[start:end] - x_mean) / ell
        Xp_n2 = np.sum(Xp_s * Xp_s, axis=1)
        r2 = Xp_n2[:, None] + Xo_n2[None, :] - 2.0 * (Xp_s @ Xo_s.T)
        np.maximum(r2, 0.0, out=r2)
        r = np.sqrt(r2)
        a = _SQRT_5 * r
        K_star = sf2 * (1.0 + a + (5.0 / 3.0) * r2) * np.exp(-a)

        mu_mat = m_hat_pred[None, :] + K_star @ Alpha_pred
        v = solve_triangular(L_pred, K_star.T, lower=True, check_finite=False)
        var = sf2 - np.sum(v * v, axis=0)
        u = 1.0 - (K_star @ Ki_1_pred)
        var = var + (u * u) / s11_pred
        sigma = np.sqrt(np.maximum(var, 1e-12))[:, None]

        lei_mat = _log_ei(mu_mat, sigma, f_best_pred[None, :], xi=xi)
        if n_f == 1:
            out[start:end] = lei_mat[:, 0]
        else:
            mx = np.max(lei_mat, axis=1)
            out[start:end] = mx + np.log(
                np.mean(np.exp(lei_mat - mx[:, None]), axis=1)
            )

    return out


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

    # Mild stagnation safeguard for noiseless discrete plateaus; zero whenever improving.
    first_best = int(np.argmax(y >= y_max - tol))
    stall = (k - 1) - first_best
    if 7 <= k <= 27 and stall >= 4:
        xi = min(0.15, 0.04 * float(stall - 3))
    else:
        xi = 0.0

    # Fit raw view only when rank transform meaningfully alters feature geometry.
    probe_idx = np.linspace(0, m - 1, min(m, 2048), dtype=np.intp)
    diff_obs = float(np.max(np.abs(Xo_rank - Xo_raw)))
    diff_pend = float(np.max(np.abs(Xp_rank[probe_idx] - Xp_raw[probe_idx])))
    use_dual = max(diff_obs, diff_pend) > 0.05

    fit_rank = _fit_gp_map(Xo_rank, y_t, rng)
    fit_raw = _fit_gp_map(Xo_raw, y_t, rng) if use_dual else None

    if fit_rank is None and fit_raw is None:
        return _maximin_pick(Xo_rank, Xp_rank, rng)

    # Scale total posterior GP samples with m to keep worst-case CPU well below 1.0 s.
    if m <= 15000:
        m_total = 10
    elif m <= 35000:
        m_total = 6
    else:
        m_total = 4

    view_specs = []
    if fit_rank is not None and fit_raw is not None:
        lp1 = fit_rank["log_post"]
        lp2 = fit_raw["log_post"]
        if lp1 - lp2 > 6.0:
            view_specs.append((fit_rank, Xp_rank, 1.0, m_total))
        elif lp2 - lp1 > 6.0:
            view_specs.append((fit_raw, Xp_raw, 1.0, m_total))
        else:
            lp_max = max(lp1, lp2)
            e1 = math.exp(lp1 - lp_max)
            e2 = math.exp(lp2 - lp_max)
            w1 = e1 / (e1 + e2)
            w2 = e2 / (e1 + e2)
            m1 = max(2, min(m_total - 2, int(round(m_total * w1))))
            m2 = m_total - m1
            view_specs.append((fit_rank, Xp_rank, w1, m1))
            view_specs.append((fit_raw, Xp_raw, w2, m2))
    elif fit_rank is not None:
        view_specs.append((fit_rank, Xp_rank, 1.0, m_total))
    else:
        view_specs.append((fit_raw, Xp_raw, 1.0, m_total))

    score = None
    for fit, Xp_view, w_view, n_samp in view_specs:
        theta_samples = _sample_gp_posterior(fit, n_samp, rng)
        models = []
        for log_ell, sf2, sn2, K_unit in theta_samples:
            mdl = _build_nei_model(
                fit["Xo"],
                fit["y"],
                fit["ones"],
                fit["eye"],
                log_ell,
                sf2,
                sn2,
                K_unit,
                rng,
                n_f_samples=8,
            )
            if mdl is not None:
                models.append(mdl)
        if not models:
            tm = fit["theta_map"]
            d_v = fit["Xo"].shape[1]
            mdl = _build_nei_model(
                fit["Xo"],
                fit["y"],
                fit["ones"],
                fit["eye"],
                tm[:d_v],
                math.exp(float(tm[d_v])),
                math.exp(float(tm[d_v + 1])),
                fit["K_unit_map"],
                rng,
                n_f_samples=8,
            )
            if mdl is not None:
                models.append(mdl)
        if not models:
            continue

        log_w = math.log(w_view / float(len(models)))
        for mdl in models:
            s_m = _score_nei_model(mdl, Xp_view, xi=xi)
            if score is None:
                score = log_w + s_m
            else:
                score = np.logaddexp(score, log_w + s_m)

    if score is None:
        return _maximin_pick(Xo_rank, Xp_rank, rng)

    if not np.all(np.isfinite(score)):
        score = np.where(np.isfinite(score), score, -1e300)
    max_s = float(np.max(score))
    ties = np.flatnonzero(score >= max_s - 1e-12 * max(1.0, abs(max_s)))
    if len(ties) == 1:
        return int(ties[0])
    if len(ties) == 0:
        return int(np.argmax(score))
    return int(rng.choice(ties))
