"""Generation 3 search policy: Relevance-Sparse REML BMA-GP (Matern-5/2, Matern-3/2,
and ARD L1-Exponential / Mondrian kernel) with Rao-Blackwellized Noisy LogEI and
anti-corner bounded stall exploration.

Builds on G2 to fix three coupled failure modes in high-dimensional, plateaued, and
branch-structured short-horizon (25-trial) search:

  1. Exact REML + SAAS-inspired convex sparsity lengthscale prior: replaces profile ML
     and G2's symmetric Gaussian log-lengthscale prior (which actively pulled irrelevant
     dimensions back toward medium lengthscales, creating phantom variance on flat
     plateaus, while quadratically over-penalizing sharp active features) with exact
     REML (consistent with Ordinary Kriging) and a heavy-tailed shrinkage prior
     c * log(1 + (ell_0 / ell_j)^2) on observed-varying dimensions. Columns constant in
     X_observed (but varying in X_pending) are held at ell_0 so unseen branches retain
     exploration uncertainty.
  2. Structural kernel diversity via ARD L1-Exponential (Mondrian Forest limit) kernel:
     added to the exact REML BMA with matched prior normalization alongside Matern-5/2
     and Matern-3/2, eliminating spline overshoot on flat plateaus and cleanly
     factorizing across binary/categorical branches (K_branch * K_cont).
  3. Anti-corner bounded stall exploration: caps the cyclic stall target margin xi
     below the corner-seeking threshold (0.20 -> 0.45..0.55 -> 0.0 instead of
     0.30 -> 0.80..1.40 -> 0.0), escaping local basins into plausible interior regions
     without wasting evaluations on known-bad boundary corners.
"""
import math
import numpy as np
from scipy.linalg import solve_triangular
from scipy.optimize import minimize
from scipy.special import ndtr
from scipy.stats import rankdata

_SQRT3 = math.sqrt(3.0)
_SQRT5 = math.sqrt(5.0)
_INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)
_LOG_SQRT_2PI = 0.5 * math.log(2.0 * math.pi)
_IQR_TO_STD = 1.3489795003921634

# Prior hyperparameters (general, dimension-scaled)
_IG_A0 = 1.5
_IG_B0 = 1.5
_SPARSITY_C = 0.35
_LOG_ELL_LO_OFFSET = 5.0
_LOG_ELL_HI_OFFSET = 4.0
_MU_ETA = math.log(1e-3)
_SIGMA_ETA2 = 2.0 * 2.0

# Rao-Blackwellized Noisy EI and chunking parameters
_NL_NUGGET = 1e-4
_NOISY_ETA_THRESH = 2e-3
_NEI_HALF_SAMPLES = 8
_MAX_BMA_MODELS = 4
_CHUNK_SIZE = 2048


def _safe_cholesky(A):
    """Cholesky factorization with progressive diagonal jitter fallback."""
    n = A.shape[0]
    try:
        return np.linalg.cholesky(A), 0.0
    except np.linalg.LinAlgError:
        jitter = 1e-6
        diag_idx = np.diag_indices(n)
        for _ in range(8):
            B = A.copy()
            B[diag_idx] += jitter
            try:
                return np.linalg.cholesky(B), jitter
            except np.linalg.LinAlgError:
                jitter *= 10.0
        B = A.copy()
        B[diag_idx] += jitter
        return np.linalg.cholesky(B), jitter


def _preprocess_inputs(Xo, Xp):
    """Drop globally constant columns and blend raw [0, 1] with empirical CDF ranks."""
    k = Xo.shape[0]
    X_all = np.vstack((Xo, Xp))
    X_all = np.nan_to_num(X_all, nan=0.5, posinf=1.0, neginf=0.0)
    c_min = np.min(X_all, axis=0)
    c_max = np.max(X_all, axis=0)
    span = c_max - c_min
    active = span > 1e-12
    if not np.any(active):
        return None, None
    X_act = (X_all[:, active] - c_min[active]) / span[active]
    n, d = X_act.shape
    X_out = np.empty_like(X_act)
    q_grid = np.linspace(0.0, 100.0, 201) if n > 10000 else None
    for j in range(d):
        col = X_act[:, j]
        # Binary / one-hot columns are invariant under rescaled rank normalization
        if np.all((col <= 1e-12) | (col >= 1.0 - 1e-12)):
            X_out[:, j] = col
            continue
        if n <= 10000:
            r = rankdata(col, method="average")
        else:
            qs = np.percentile(col, q_grid)
            lo = np.searchsorted(qs, col, side="left")
            hi = np.searchsorted(qs, col, side="right")
            r = 0.5 * (lo + hi)
        r_min = float(np.min(r))
        r_span = float(np.max(r)) - r_min
        if r_span > 0.0:
            r_norm = (r - r_min) / r_span
            X_out[:, j] = 0.5 * col + 0.5 * r_norm
        else:
            X_out[:, j] = col
    return X_out[:k], X_out[k:]


def _transform_y(y):
    """Concentration-resistant lower-tail C1 compression followed by standardization."""
    q25, med, q75 = np.percentile(y, [25.0, 50.0, 75.0])
    q25 = float(q25)
    med = float(med)
    q75 = float(q75)
    hi = y[y >= med] - med
    s_hi = float(np.sqrt(np.mean(hi * hi))) if hi.size > 0 else 0.0
    s_iqr = (q75 - q25) / _IQR_TO_STD
    s_all = float(np.std(y))
    thresh = 1e-12 * max(abs(med), abs(float(np.max(y))), 1e-30)
    scale = max(s_hi, s_iqr)
    if scale <= thresh:
        scale = s_all
    if scale <= 0.0:
        return None
    z = (y - med) / scale
    z_warp = np.where(z >= -1.0, z, -1.0 - np.log1p(np.maximum(-1.0 - z, 0.0)))
    std_w = float(np.std(z_warp))
    if std_w <= 1e-12:
        return None
    return (z_warp - float(np.mean(z_warp))) / std_w


def _exploration_margin(y_raw):
    """Bounded stall-responsive cyclic target margin xi (in prior GP signal std)."""
    k_total = y_raw.shape[0]
    if k_total <= 5:
        return 0.0
    y_clean = np.where(np.isfinite(y_raw), y_raw, -np.inf)
    i_best = int(np.argmax(y_clean))
    stall = (k_total - 1) - max(i_best, 4)
    if stall < 2:
        return 0.0
    phase = (stall - 2) % 3
    cycle = (stall - 2) // 3
    if phase == 0:
        return 0.20
    if phase == 1:
        return min(0.45 + 0.05 * cycle, 0.55)
    return 0.0


def _maximin_pick(Xo, Xp, rng):
    """Space-filling fallback when all observed targets or inputs are identical."""
    m = Xp.shape[0]
    Xo_sq = np.sum(Xo * Xo, axis=1)[None, :]
    best_idx = 0
    best_val = -1.0
    for start in range(0, m, _CHUNK_SIZE):
        end = min(start + _CHUNK_SIZE, m)
        Xc = Xp[start:end]
        sq_d = np.sum(Xc * Xc, axis=1, keepdims=True) + Xo_sq - 2.0 * (Xc @ Xo.T)
        min_d = np.min(np.maximum(sq_d, 0.0), axis=1)
        min_d = min_d + 1e-12 * rng.random(end - start)
        local_idx = int(np.argmax(min_d))
        local_val = float(min_d[local_idx])
        if local_val > best_val:
            best_val = local_val
            best_idx = start + local_idx
    return int(best_idx)


def _eval_gp_state(diff_sq, abs_diff, y, theta, nu, u0, obs_var):
    """Evaluate exact REML negative log posterior, gradient, and cached GP state."""
    k = y.shape[0]
    d = diff_sq.shape[2]
    if not np.all(np.isfinite(theta)):
        return 1e12, np.zeros(d + 1, dtype=np.float64), None

    log_ell = theta[:d]
    log_eta = float(theta[d])
    eta = math.exp(log_eta)

    if nu == 1:
        inv_ell = np.exp(-log_ell)
        D1 = np.tensordot(abs_diff, inv_ell, axes=([2], [0]))
        D1 = np.maximum(D1, 0.0)
        K = np.exp(-D1)
    else:
        inv_ell2 = np.exp(-2.0 * log_ell)
        S = np.tensordot(diff_sq, inv_ell2, axes=([2], [0]))
        S = np.maximum(S, 0.0)
        R = np.sqrt(S)
        if nu == 5:
            u = _SQRT5 * R
            exp_u = np.exp(-u)
            K = (1.0 + u + (5.0 / 3.0) * S) * exp_u
            C_mat = (5.0 / 3.0) * (1.0 + u) * exp_u
        else:
            u = _SQRT3 * R
            exp_u = np.exp(-u)
            K = (1.0 + u) * exp_u
            C_mat = 3.0 * exp_u

    K0 = K.copy()
    K0[np.diag_indices(k)] += eta
    L, jitter = _safe_cholesky(K0)

    ones = np.ones(k, dtype=np.float64)
    rhs = np.column_stack((ones, y))
    Z = solve_triangular(L, rhs, lower=True, check_finite=False)
    W_sol = solve_triangular(L, Z, lower=True, trans="T", check_finite=False)
    w1 = W_sol[:, 0]
    wy = W_sol[:, 1]

    denom = float(np.dot(ones, w1))
    if denom <= 1e-15 or not math.isfinite(denom):
        return 1e12, np.zeros(d + 1, dtype=np.float64), None

    mu0 = float(np.dot(ones, wy)) / denom
    alpha = wy - mu0 * w1
    resid = y - mu0
    q = max(float(np.dot(resid, alpha)), 0.0)

    df_half = _IG_A0 + 0.5 * (k - 1)
    logdet = 2.0 * float(np.sum(np.log(np.diag(L))))
    nll_data = (
        0.5 * logdet
        + 0.5 * math.log(denom)
        + df_half * math.log(_IG_B0 + 0.5 * q)
    )

    # Convex heavy-tailed sparsity shrinkage prior on observed-varying dimensions
    t = -2.0 * (log_ell - u0)
    t_pos = np.maximum(t, 0.0)
    t_neg = np.minimum(t, 0.0)
    sig_t = np.where(
        t >= 0.0,
        1.0 / (1.0 + np.exp(-t_pos)),
        np.exp(t_neg) / (1.0 + np.exp(t_neg)),
    )
    nll_ell = _SPARSITY_C * float(np.sum(np.where(obs_var, np.logaddexp(0.0, t), 0.0)))
    grad_prior_ell = np.where(obs_var, -2.0 * _SPARSITY_C * sig_t, 0.0)

    diff_eta = log_eta - _MU_ETA
    nll_prior = nll_ell + 0.5 * (diff_eta * diff_eta) / _SIGMA_ETA2
    nll = nll_data + nll_prior

    Linv = solve_triangular(L, np.eye(k, dtype=np.float64), lower=True, check_finite=False)
    K_inv = Linv.T @ Linv
    sf2 = (_IG_B0 + 0.5 * q) / df_half
    W = K_inv - np.outer(w1, w1) / denom - np.outer(alpha, alpha) / sf2

    grad = np.empty(d + 1, dtype=np.float64)
    if nu == 1:
        M_mat = 0.5 * W * K
        grad[:d] = (
            np.tensordot(M_mat, abs_diff, axes=([0, 1], [0, 1])) * inv_ell
            + grad_prior_ell
        )
    else:
        M_mat = 0.5 * W * C_mat
        grad[:d] = (
            np.tensordot(M_mat, diff_sq, axes=([0, 1], [0, 1])) * inv_ell2
            + grad_prior_ell
        )
    grad[d] = 0.5 * eta * float(np.trace(W)) + diff_eta / _SIGMA_ETA2

    eta_eff = eta + jitter
    mu_obs = y - eta_eff * alpha
    f_best = float(np.max(mu_obs))

    state = {
        "nu": nu,
        "ell": np.exp(log_ell),
        "K": K,
        "L": L,
        "K_inv": K_inv,
        "w1": w1,
        "denom": denom,
        "mu0": mu0,
        "alpha": alpha,
        "sf2": sf2,
        "eta_eff": eta_eff,
        "f_best": f_best,
        "nll": nll,
        "theta": theta.copy(),
    }
    return nll, grad, state


def _fit_bma_models(Xo, y):
    """Fit ARD Matern-5/2, Matern-3/2, and L1-Exponential GPs via REML MAP + BMA."""
    d = Xo.shape[1]
    obs_var = (np.max(Xo, axis=0) - np.min(Xo, axis=0)) > 1e-12
    if not np.any(obs_var):
        return [], np.empty(0, dtype=np.float64)

    diff = Xo[:, None, :] - Xo[None, :, :]
    diff_sq = diff * diff
    abs_diff = np.abs(diff)

    u0 = math.log(0.6 * math.sqrt(d))
    u_min = u0 - _LOG_ELL_LO_OFFSET
    u_max = u0 + _LOG_ELL_HI_OFFSET

    bounds = [(u_min, u_max) if obs_var[j] else (u0, u0) for j in range(d)] + [
        (math.log(1e-5), math.log(1.0))
    ]

    def _make_start(u_init, log_eta_init):
        th = np.empty(d + 1, dtype=np.float64)
        th[:d] = np.where(obs_var, u_init, u0)
        th[d] = log_eta_init
        return th

    starts_matern = [
        _make_start(u0, math.log(1e-3)),
        _make_start(u0 - 1.2, math.log(1e-4)),
        _make_start(u0 + 1.0, math.log(5e-2)),
    ]
    u_l1_smooth = min(u0 + 0.5 * math.log(d) + 0.5, u_max - 0.1)
    starts_l1 = [
        _make_start(u0, math.log(1e-3)),
        _make_start(u0 - 1.2, math.log(1e-4)),
        _make_start(u_l1_smooth, math.log(5e-2)),
    ]
    maxiter = 35 if d <= 40 else 25

    candidates = []
    for nu in (5, 3, 1):
        kernel_modes = []
        starts = starts_l1 if nu == 1 else starts_matern

        def obj_and_grad(th, _nu=nu):
            val, g, _ = _eval_gp_state(diff_sq, abs_diff, y, th, _nu, u0, obs_var)
            return val, g

        for x0 in starts:
            th_opt = x0
            try:
                res = minimize(
                    obj_and_grad,
                    x0,
                    method="L-BFGS-B",
                    jac=True,
                    bounds=bounds,
                    options={"maxiter": maxiter, "ftol": 1e-7},
                )
                if np.all(np.isfinite(res.x)):
                    th_opt = res.x
            except Exception:
                th_opt = x0

            nll, _, state = _eval_gp_state(diff_sq, abs_diff, y, th_opt, nu, u0, obs_var)
            if state is None or not math.isfinite(nll):
                nll, _, state = _eval_gp_state(diff_sq, abs_diff, y, x0, nu, u0, obs_var)
            if state is None:
                continue

            merged = False
            for idx, prev in enumerate(kernel_modes):
                if float(np.max(np.abs(prev["theta"] - state["theta"]))) < 0.15:
                    if state["nll"] < prev["nll"]:
                        kernel_modes[idx] = state
                    merged = True
                    break
            if not merged:
                kernel_modes.append(state)

        candidates.extend(kernel_modes)

    if not candidates:
        return [], np.empty(0, dtype=np.float64)

    nlls = np.array([m["nll"] for m in candidates], dtype=np.float64)
    min_nll = float(np.min(nlls))
    weights = np.exp(-(nlls - min_nll))
    weights /= float(np.sum(weights))

    order = np.argsort(-weights)
    keep = [int(i) for i in order if weights[i] >= 1e-3][:_MAX_BMA_MODELS]
    if not keep:
        keep = [int(order[0])]
    kept_models = [candidates[i] for i in keep]
    kept_w = weights[keep]
    kept_w /= float(np.sum(kept_w))
    return kept_models, kept_w


def _prepare_nei_states(models, y, rng):
    """Attach exact Rao-Blackwellized noisy-EI posterior samples to noisy GP models."""
    k = y.shape[0]
    z_half = rng.standard_normal((k, _NEI_HALF_SAMPLES))
    z_anti = np.hstack((z_half, -z_half))
    ones = np.ones(k, dtype=np.float64)
    diag_idx = np.diag_indices(k)

    for m in models:
        m["is_noisy"] = False
        eta_eff = m["eta_eff"]
        if eta_eff <= _NOISY_ETA_THRESH:
            continue

        K_nl = m["K"].copy()
        K_nl[diag_idx] += _NL_NUGGET
        L_nl, jitter_nl = _safe_cholesky(K_nl)
        delta_eff = _NL_NUGGET + jitter_nl
        eta_rem = eta_eff - delta_eff
        if eta_rem <= 1e-3:
            continue

        Z1 = solve_triangular(L_nl, ones, lower=True, check_finite=False)
        w1_nl = solve_triangular(L_nl, Z1, lower=True, trans="T", check_finite=False)
        denom_nl = float(np.dot(ones, w1_nl))
        if denom_nl <= 1e-15 or not math.isfinite(denom_nl):
            continue

        # Exact Ordinary Kriging posterior p(f_o | y) under K0 = K_nl_chol + eta_rem * I
        mu_o = y - eta_rem * m["alpha"]
        eta_rem2 = eta_rem * eta_rem
        sigma_o = -eta_rem2 * m["K_inv"] + (eta_rem2 / m["denom"]) * np.outer(
            m["w1"], m["w1"]
        )
        sigma_o[diag_idx] += eta_rem
        sigma_o = 0.5 * (sigma_o + sigma_o.T)

        try:
            eigvals, eigvecs = np.linalg.eigh(sigma_o)
        except np.linalg.LinAlgError:
            continue

        sqrt_ev = np.sqrt(np.maximum(eigvals, 0.0))
        B_o = eigvecs * sqrt_ev[None, :]
        F_o = mu_o[:, None] + math.sqrt(m["sf2"]) * (B_o @ z_anti)

        ZF = solve_triangular(L_nl, F_o, lower=True, check_finite=False)
        WF = solve_triangular(L_nl, ZF, lower=True, trans="T", check_finite=False)
        mu0_s = (ones @ WF) / denom_nl
        Alpha_nl = WF - np.outer(w1_nl, mu0_s)
        f_best_s = np.max(F_o, axis=0)

        m["is_noisy"] = True
        m["L_nl"] = L_nl
        m["w1_nl"] = w1_nl
        m["denom_nl"] = denom_nl
        m["mu0_s"] = mu0_s
        m["Alpha_nl"] = Alpha_nl
        m["f_best_s"] = f_best_s


def _log_ei(mu, sigma, f_best):
    """Exact underflow-free Log Expected Improvement."""
    z = (mu - f_best) / sigma
    log_h = np.empty_like(z)
    hi = z > -8.0
    if np.any(hi):
        zh = z[hi]
        h = zh * ndtr(zh) + _INV_SQRT_2PI * np.exp(-0.5 * zh * zh)
        log_h[hi] = np.log(np.maximum(h, 1e-300))
    lo = ~hi
    if np.any(lo):
        zl = z[lo]
        inv_z2 = 1.0 / (zl * zl)
        series = 1.0 - inv_z2 * (3.0 - inv_z2 * (15.0 - 105.0 * inv_z2))
        log_h[lo] = (
            -0.5 * zl * zl
            - _LOG_SQRT_2PI
            - 2.0 * np.log(-zl)
            + np.log(np.maximum(series, 1e-12))
        )
    return np.log(sigma) + log_h


def _score_chunk(Xo, Xc, models, log_weights, xi):
    """Compute BMA Log Noisy Expected Improvement for a chunk of pending configs."""
    n_models = len(models)
    c = Xc.shape[0]
    k, d = Xo.shape
    log_terms = np.empty((n_models, c), dtype=np.float64)

    for idx, m in enumerate(models):
        inv_ell = 1.0 / m["ell"]
        if m["nu"] == 1:
            l1 = np.zeros((c, k), dtype=np.float64)
            for j in range(d):
                w_j = float(inv_ell[j])
                if w_j > 1e-5:
                    l1 += np.abs(Xc[:, j : j + 1] - Xo[None, :, j]) * w_j
            Ks = np.exp(-l1)
        else:
            Xo_s = Xo * inv_ell
            Xc_s = Xc * inv_ell
            sq_d = (
                np.sum(Xc_s * Xc_s, axis=1, keepdims=True)
                + np.sum(Xo_s * Xo_s, axis=1)[None, :]
                - 2.0 * (Xc_s @ Xo_s.T)
            )
            sq_d = np.maximum(sq_d, 0.0)
            r = np.sqrt(sq_d)
            if m["nu"] == 5:
                u = _SQRT5 * r
                Ks = (1.0 + u + (5.0 / 3.0) * sq_d) * np.exp(-u)
            else:
                u = _SQRT3 * r
                Ks = (1.0 + u) * np.exp(-u)

        margin = xi * math.sqrt(m["sf2"])
        if m["is_noisy"]:
            Mu_mat = m["mu0_s"][None, :] + Ks @ m["Alpha_nl"]
            V_nl = solve_triangular(m["L_nl"], Ks.T, lower=True, check_finite=False)
            u_nl = 1.0 - (Ks @ m["w1_nl"])
            var_nl = 1.0 - np.sum(V_nl * V_nl, axis=0) + (u_nl * u_nl) / m["denom_nl"]
            sigma_nl = np.sqrt(m["sf2"] * np.maximum(var_nl, 1e-12))
            tau_s = m["f_best_s"] + margin
            log_ei_mat = _log_ei(Mu_mat, sigma_nl[:, None], tau_s[None, :])
            mx_s = np.max(log_ei_mat, axis=1)
            log_nei = mx_s + np.log(
                np.mean(np.exp(log_ei_mat - mx_s[:, None]), axis=1)
            )
            log_terms[idx] = log_weights[idx] + log_nei
        else:
            mu = m["mu0"] + Ks @ m["alpha"]
            V = solve_triangular(m["L"], Ks.T, lower=True, check_finite=False)
            u_ok = 1.0 - (Ks @ m["w1"])
            var_unit = 1.0 - np.sum(V * V, axis=0) + (u_ok * u_ok) / m["denom"]
            sigma = np.sqrt(m["sf2"] * np.maximum(var_unit, 1e-12))
            tau = m["f_best"] + margin
            log_terms[idx] = log_weights[idx] + _log_ei(mu, sigma, tau)

    mx = np.max(log_terms, axis=0)
    return mx + np.log(np.sum(np.exp(log_terms - mx[None, :]), axis=0))


def suggest(X_observed, y_observed, X_pending, seed):
    Xo = np.asarray(X_observed, dtype=np.float64)
    y = np.asarray(y_observed, dtype=np.float64).ravel()
    Xp = np.asarray(X_pending, dtype=np.float64)
    if Xo.ndim == 1:
        Xo = Xo[:, None]
    if Xp.ndim == 1:
        Xp = Xp[:, None]

    m = Xp.shape[0]
    if m <= 1:
        return 0

    seed_u = int(seed) & ((1 << 64) - 1)
    rng = np.random.default_rng(seed_u)

    finite = np.isfinite(y)
    if int(np.sum(finite)) < 2:
        Xo_p, Xp_p = _preprocess_inputs(Xo, Xp)
        if Xo_p is None:
            return int(rng.integers(m))
        return _maximin_pick(Xo_p, Xp_p, rng)

    Xo_f = Xo[finite]
    y_f = y[finite]

    Xo_p, Xp_p = _preprocess_inputs(Xo_f, Xp)
    if Xo_p is None:
        return int(rng.integers(m))

    y_std = _transform_y(y_f)
    if y_std is None:
        return _maximin_pick(Xo_p, Xp_p, rng)

    models, weights = _fit_bma_models(Xo_p, y_std)
    if not models:
        return _maximin_pick(Xo_p, Xp_p, rng)

    _prepare_nei_states(models, y_std, rng)
    xi = _exploration_margin(y)
    log_weights = np.log(weights)

    best_idx = 0
    best_val = -np.inf
    for start in range(0, m, _CHUNK_SIZE):
        end = min(start + _CHUNK_SIZE, m)
        scores = _score_chunk(Xo_p, Xp_p[start:end], models, log_weights, xi)
        scores = scores + 1e-12 * rng.random(end - start)
        local_idx = int(np.argmax(scores))
        local_val = float(scores[local_idx])
        if local_val > best_val:
            best_val = local_val
            best_idx = start + local_idx

    return int(best_idx)
