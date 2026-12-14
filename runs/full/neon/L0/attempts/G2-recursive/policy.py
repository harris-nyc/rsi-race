"""Generation 2 search policy: Dimension-scaled BMA-GP with robust target warping,
Rao-Blackwellized Noisy LogEI, and stall-responsive cyclic target margins.

Builds on G1 to fix local-optimum and noisy-plateau trapping across short-horizon
(25-trial) finite-pool search:

  1. Input representation: drops globally constant columns (preserving columns that
     vary in X_pending even if constant in X_observed) and blends linear [0, 1]
     coordinates with empirical CDF ranks for non-binary features while keeping
     binary/one-hot columns unchanged.
  2. Concentration-resistant target warping: scales by max(upper RMS, IQR/1.349)
     and keeps [-1, +inf) linear while smoothly C1-compressing only the lower tail
     below -1, preventing scale collapse when BO concentrates samples in a local
     basin while still protecting against extreme negative outliers.
  3. Surrogate: BMA over ARD Matern-5/2 and Matern-3/2 GPs with profiled GLS mean,
     integrated Inverse-Gamma output scale, dimension-scaled lengthscale priors,
     and 3-start MAP fitting spanning short/low-noise and smooth/noisy modes.
  4. Acquisition: exact underflow-free Rao-Blackwellized Log Noisy Expected
     Improvement (using antithetic posterior draws of latent observed values when
     inferred noise is nontrivial, reducing exactly to LogEI when noiseless), paired
     with a stall-responsive cyclic target margin xi to escape local basins and
     return to exploit newly discovered leads.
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
_SIGMA_ELL2 = 1.2 * 1.2
_MU_ETA = math.log(1e-3)
_SIGMA_ETA2 = 2.0 * 2.0

# Rao-Blackwellized Noisy EI and chunking parameters
_NL_NUGGET = 1e-4
_NOISY_ETA_THRESH = 2e-3
_NEI_HALF_SAMPLES = 8
_CHUNK_SIZE = 4096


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
    """Stall-responsive cyclic target margin xi (in units of prior GP signal std)."""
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
        return 0.30
    if phase == 1:
        return min(0.80 + 0.20 * cycle, 1.40)
    return 0.0


def _maximin_pick(Xo, Xp, rng):
    """Space-filling fallback when all observed targets are identical."""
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
    return best_idx


def _eval_gp_state(diff_sq, y, theta, nu, mu_ell):
    """Evaluate negative log marginal posterior, gradient, and cached GP state."""
    k = y.shape[0]
    d = diff_sq.shape[2]
    if not np.all(np.isfinite(theta)):
        return 1e12, np.zeros(d + 1, dtype=np.float64), None

    log_ell = theta[:d]
    log_eta = float(theta[d])
    inv_ell2 = np.exp(-2.0 * log_ell)
    eta = math.exp(log_eta)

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

    logdet = 2.0 * float(np.sum(np.log(np.diag(L))))
    nll_data = 0.5 * logdet + (_IG_A0 + 0.5 * k) * math.log(_IG_B0 + 0.5 * q)

    diff_ell = log_ell - mu_ell
    diff_eta = log_eta - _MU_ETA
    nll_prior = (
        0.5 * float(np.dot(diff_ell, diff_ell)) / _SIGMA_ELL2
        + 0.5 * (diff_eta * diff_eta) / _SIGMA_ETA2
    )
    nll = nll_data + nll_prior

    Linv = solve_triangular(L, np.eye(k, dtype=np.float64), lower=True, check_finite=False)
    K_inv = Linv.T @ Linv
    sf2 = (_IG_B0 + 0.5 * q) / (_IG_A0 + 0.5 * k)
    W = K_inv - np.outer(alpha, alpha) / sf2

    M_mat = 0.5 * W * C_mat
    grad = np.empty(d + 1, dtype=np.float64)
    grad[:d] = (
        np.tensordot(M_mat, diff_sq, axes=([0, 1], [0, 1])) * inv_ell2
        + diff_ell / _SIGMA_ELL2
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
    """Fit ARD Matern-5/2 and Matern-3/2 GPs via 3-start MAP and weight by BMA."""
    d = Xo.shape[1]
    diff_sq = (Xo[:, None, :] - Xo[None, :, :]) ** 2
    mu_ell = math.log(0.6 * math.sqrt(d))

    bounds = [(math.log(0.02), math.log(20.0 * math.sqrt(d)))] * d + [
        (math.log(1e-5), math.log(1.0))
    ]
    starts = [
        np.concatenate((np.full(d, mu_ell), [math.log(1e-3)])),
        np.concatenate((np.full(d, mu_ell - 1.0), [math.log(1e-4)])),
        np.concatenate((np.full(d, mu_ell + 0.5), [math.log(5e-2)])),
    ]
    maxiter = 35 if d <= 40 else 25

    candidates = []
    for nu in (5, 3):
        kernel_modes = []

        def obj_and_grad(th, _nu=nu):
            val, g, _ = _eval_gp_state(diff_sq, y, th, _nu, mu_ell)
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

            nll, _, state = _eval_gp_state(diff_sq, y, th_opt, nu, mu_ell)
            if state is None or not math.isfinite(nll):
                nll, _, state = _eval_gp_state(diff_sq, y, x0, nu, mu_ell)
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

    keep = [i for i, w in enumerate(weights) if w >= 1e-3]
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
    log_terms = np.empty((n_models, c), dtype=np.float64)

    for idx, m in enumerate(models):
        inv_ell = 1.0 / m["ell"]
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

    return best_idx
