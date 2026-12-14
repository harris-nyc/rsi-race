"""Generation 1 search policy: Warped Hierarchical ARD Matérn-5/2 GP with LogEI.

Replaces 1-nearest-neighbour greedy + 10% random exploration with a calibrated
Bayesian optimization policy tailored to small-budget tabular search spaces:

  1. Unsupervised input warping: blends min-max raw coordinates (25%) with
     empirical marginal quantiles across all task configurations (75%),
     unwarping log-spaced or boundary-packed hyperparameters while leaving
     uniform and binary/one-hot columns intact.
  2. Monotonic robust output warping: blends Gaussianized mid-ranks (50%) with
     upper-scale-preserving lower-tail soft-clipped scores (50%), neutralizing
     left skew, negative outliers, and scale differences while preserving sharp
     positive peaks and flat-plateau detection.
  3. Hierarchical MAP ARD Matérn-5/2 Gaussian Process with Ordinary Kriging
     mean/variance: fits a dimension-scaled isotropic lengthscale first, then
     shrinks per-dimension ARD lengthscales toward it with strength scaled by
     k / (k + 0.5 * d). Features constant in observed points retain the prior
     lengthscale so unvisited regions receive higher predictive uncertainty.
  4. Numerically exact Log Expected Improvement (LogEI) against the denoised
     incumbent posterior mean, reducing automatically to max-variance space-
     filling exploration when all observed scores are tied.
"""
import math
import numpy as np
from scipy.linalg import LinAlgError, cho_solve, cholesky, solve_triangular
from scipy.optimize import minimize
from scipy.special import erfcx, ndtr, ndtri
from scipy.stats import rankdata

SQRT2 = math.sqrt(2.0)
SQRT5 = math.sqrt(5.0)
SQRT2PI = math.sqrt(2.0 * math.pi)
SQRT_PI_OVER_2 = math.sqrt(0.5 * math.pi)
LOG2PI = math.log(2.0 * math.pi)


def _standardize(v):
    std = float(np.std(v))
    if std <= 1e-15:
        return np.zeros_like(v, dtype=float)
    return (v - float(np.mean(v))) / std


def _warp_inputs(Xo, Xp):
    """Map features to [0, 1] using an unsupervised blend of raw and empirical quantiles."""
    k = Xo.shape[0]
    X_all = np.vstack((Xo, Xp))
    d = X_all.shape[1]
    cols = []
    for j in range(d):
        c = X_all[:, j]
        c_min = float(np.min(c))
        c_max = float(np.max(c))
        span = c_max - c_min
        if span <= 1e-15:
            continue
        c_raw = (c - c_min) / span
        if np.all((c == c_min) | (c == c_max)):
            cols.append(c_raw)
        else:
            r = rankdata(c, method="average")
            r_min = float(np.min(r))
            r_max = float(np.max(r))
            if r_max > r_min:
                c_q = (r - r_min) / (r_max - r_min)
                cols.append(0.25 * c_raw + 0.75 * c_q)
            else:
                cols.append(c_raw)
    if not cols:
        return np.empty((k, 0), dtype=float), np.empty((Xp.shape[0], 0), dtype=float)
    X_w = np.column_stack(cols)
    return X_w[:k], X_w[k:]


def _warp_targets(y):
    """Monotonic, skew- and outlier-robust target standardization."""
    k = len(y)
    if float(np.ptp(y)) <= 1e-15:
        return np.zeros(k, dtype=float), True

    ranks = rankdata(y, method="average")
    u = np.clip((ranks - 0.5) / k, 1e-6, 1.0 - 1e-6)
    z_rank = _standardize(ndtri(u))

    q50 = float(np.median(y))
    q75 = float(np.percentile(y, 75))
    y_max = float(np.max(y))
    scale = max(q75 - q50, 0.5 * (y_max - q50))

    if scale > 1e-15:
        lo = q50 - 2.0 * scale
        y_c = y.copy()
        low_mask = y_c < lo
        if np.any(low_mask):
            delta = lo - y_c[low_mask]
            y_c[low_mask] = lo - (2.0 * scale) / (1.0 + (2.0 * scale) / delta)
        z_clip = _standardize(y_c)
        y_w = _standardize(0.5 * z_rank + 0.5 * z_clip)
    else:
        y_w = z_rank

    return y_w, False


def _safe_cholesky(K):
    k = K.shape[0]
    try:
        return cholesky(K, lower=True, check_finite=False)
    except LinAlgError:
        pass
    diag_idx = np.diag_indices(k)
    for jitter in (1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1):
        K_j = K.copy()
        K_j[diag_idx] += jitter
        try:
            return cholesky(K_j, lower=True, check_finite=False)
        except LinAlgError:
            continue
    return np.diag(np.sqrt(np.maximum(np.diag(K), 1e-3)))


def _fit_gp(Xo, y):
    """Fit hierarchical MAP ARD Matérn-5/2 GP hyperparameters."""
    k, d = Xo.shape
    ones = np.ones(k, dtype=float)
    eye_k = np.eye(k, dtype=float)
    diag_idx = np.diag_indices(k)

    diff = Xo[:, None, :] - Xo[None, :, :]
    D = np.transpose(diff * diff, (2, 0, 1)).copy()
    D_sum = np.sum(D, axis=0)

    sqrt_d = math.sqrt(d)
    mu_l_iso = math.log(0.5 * sqrt_d)
    sig_l_iso = 1.5
    mu_sf = 0.0
    sig_sf = 1.0
    mu_sn = math.log(0.01)
    sig_sn = 2.0

    lb_sf, ub_sf = math.log(0.05), math.log(10.0)
    lb_sn, ub_sn = math.log(1e-5), math.log(0.5)
    lb_l_iso, ub_l_iso = math.log(0.02 * sqrt_d), math.log(15.0 * sqrt_d)

    def _iso_obj(theta):
        log_l = float(theta[0])
        log_sf2 = float(theta[1])
        log_sn2 = float(theta[2])
        inv_l2 = math.exp(-2.0 * log_l)
        sf2_v = math.exp(log_sf2)
        sn2_v = math.exp(log_sn2)

        r2 = np.maximum(inv_l2 * D_sum, 0.0)
        r = np.sqrt(r2)
        s = SQRT5 * r
        exp_ms = np.exp(-s)
        K_sig = sf2_v * (1.0 + s + (5.0 / 3.0) * r2) * exp_ms
        K = K_sig.copy()
        K[diag_idx] += sn2_v + 1e-8

        try:
            L = cholesky(K, lower=True, check_finite=False)
        except LinAlgError:
            return 1e12, np.zeros(3, dtype=float)

        Kinv_1 = cho_solve((L, True), ones, check_finite=False)
        Kinv_y = cho_solve((L, True), y, check_finite=False)
        denom = float(ones @ Kinv_1)
        if denom <= 1e-15:
            return 1e12, np.zeros(3, dtype=float)
        m0 = float(ones @ Kinv_y) / denom
        resid = y - m0
        alpha = Kinv_y - m0 * Kinv_1

        nlml = 0.5 * float(resid @ alpha) + float(np.sum(np.log(np.diag(L))))
        prior = (
            0.5 * ((log_l - mu_l_iso) / sig_l_iso) ** 2
            + 0.5 * ((log_sf2 - mu_sf) / sig_sf) ** 2
            + 0.5 * ((log_sn2 - mu_sn) / sig_sn) ** 2
        )

        Kinv = cho_solve((L, True), eye_k, check_finite=False)
        W = Kinv - np.outer(alpha, alpha)
        G = (5.0 / 6.0) * sf2_v * (1.0 + s) * exp_ms * W

        g_l = inv_l2 * float(np.sum(D_sum * G)) + (log_l - mu_l_iso) / (sig_l_iso ** 2)
        g_sf = 0.5 * float(np.sum(W * K_sig)) + (log_sf2 - mu_sf) / (sig_sf ** 2)
        g_sn = 0.5 * sn2_v * float(np.trace(W)) + (log_sn2 - mu_sn) / (sig_sn ** 2)
        return nlml + prior, np.array([g_l, g_sf, g_sn], dtype=float)

    iso_bounds = [(lb_l_iso, ub_l_iso), (lb_sf, ub_sf), (lb_sn, ub_sn)]
    iso_starts = [
        np.array([mu_l_iso, 0.0, math.log(0.01)], dtype=float),
        np.array([math.log(0.15 * sqrt_d), 0.0, math.log(1e-3)], dtype=float),
    ]
    best_iso_val = float("inf")
    best_iso = iso_starts[0].copy()
    for x0 in iso_starts:
        x0_c = np.array(
            [
                np.clip(x0[0], lb_l_iso, ub_l_iso),
                np.clip(x0[1], lb_sf, ub_sf),
                np.clip(x0[2], lb_sn, ub_sn),
            ],
            dtype=float,
        )
        val0, _ = _iso_obj(x0_c)
        if val0 < best_iso_val:
            best_iso_val = val0
            best_iso = x0_c
        res = minimize(
            _iso_obj,
            x0_c,
            method="L-BFGS-B",
            jac=True,
            bounds=iso_bounds,
            options={"maxiter": 40},
        )
        if np.isfinite(res.fun) and float(res.fun) < best_iso_val:
            best_iso_val = float(res.fun)
            best_iso = np.asarray(res.x, dtype=float)

    if d == 1:
        return (
            np.array([math.exp(best_iso[0])], dtype=float),
            math.exp(best_iso[1]),
            math.exp(best_iso[2]),
        )

    mu_ard = float(np.clip(best_iso[0], math.log(0.2 * sqrt_d), math.log(5.0 * sqrt_d)))
    sig_ard = 1.2 * math.sqrt(k / (k + 0.5 * d))
    inv_sig_ard2 = 1.0 / (sig_ard ** 2)
    lb_l_ard = math.log(0.03)
    ub_l_ard = math.log(30.0 * sqrt_d)

    def _ard_obj(theta):
        log_l = theta[:d]
        log_sf2 = float(theta[d])
        log_sn2 = float(theta[d + 1])
        inv_l2 = np.exp(-2.0 * log_l)
        sf2_v = math.exp(log_sf2)
        sn2_v = math.exp(log_sn2)

        r2 = np.maximum(np.tensordot(inv_l2, D, axes=(0, 0)), 0.0)
        r = np.sqrt(r2)
        s = SQRT5 * r
        exp_ms = np.exp(-s)
        K_sig = sf2_v * (1.0 + s + (5.0 / 3.0) * r2) * exp_ms
        K = K_sig.copy()
        K[diag_idx] += sn2_v + 1e-8

        try:
            L = cholesky(K, lower=True, check_finite=False)
        except LinAlgError:
            return 1e12, np.zeros(d + 2, dtype=float)

        Kinv_1 = cho_solve((L, True), ones, check_finite=False)
        Kinv_y = cho_solve((L, True), y, check_finite=False)
        denom = float(ones @ Kinv_1)
        if denom <= 1e-15:
            return 1e12, np.zeros(d + 2, dtype=float)
        m0 = float(ones @ Kinv_y) / denom
        resid = y - m0
        alpha = Kinv_y - m0 * Kinv_1

        nlml = 0.5 * float(resid @ alpha) + float(np.sum(np.log(np.diag(L))))
        diff_l = log_l - mu_ard
        prior = (
            0.5 * inv_sig_ard2 * float(np.dot(diff_l, diff_l))
            + 0.5 * ((log_sf2 - mu_sf) / sig_sf) ** 2
            + 0.5 * ((log_sn2 - mu_sn) / sig_sn) ** 2
        )

        Kinv = cho_solve((L, True), eye_k, check_finite=False)
        W = Kinv - np.outer(alpha, alpha)
        G = (5.0 / 6.0) * sf2_v * (1.0 + s) * exp_ms * W

        g_l = inv_l2 * np.tensordot(D, G, axes=([1, 2], [0, 1])) + inv_sig_ard2 * diff_l
        g_sf = 0.5 * float(np.sum(W * K_sig)) + (log_sf2 - mu_sf) / (sig_sf ** 2)
        g_sn = 0.5 * sn2_v * float(np.trace(W)) + (log_sn2 - mu_sn) / (sig_sn ** 2)

        grad = np.empty(d + 2, dtype=float)
        grad[:d] = g_l
        grad[d] = g_sf
        grad[d + 1] = g_sn
        return nlml + prior, grad

    ard_bounds = [(lb_l_ard, ub_l_ard)] * d + [(lb_sf, ub_sf), (lb_sn, ub_sn)]

    s0 = np.empty(d + 2, dtype=float)
    s0[:d] = np.clip(best_iso[0], lb_l_ard, ub_l_ard)
    s0[d] = best_iso[1]
    s0[d + 1] = best_iso[2]

    y_c = y - float(np.mean(y))
    y_norm = float(np.linalg.norm(y_c))
    corrs = np.zeros(d, dtype=float)
    if y_norm > 1e-15:
        Xo_c = Xo - np.mean(Xo, axis=0)
        x_norms = np.linalg.norm(Xo_c, axis=0)
        valid = x_norms > 1e-15
        if np.any(valid):
            corrs[valid] = np.abs((Xo_c[:, valid].T @ y_c) / (x_norms[valid] * y_norm))
    scale_c = np.clip(0.5 + 1.5 * corrs, 0.5, 2.0)
    s1 = np.empty(d + 2, dtype=float)
    s1[:d] = np.clip(mu_ard - np.log(scale_c), lb_l_ard, ub_l_ard)
    s1[d] = best_iso[1]
    s1[d + 1] = max(best_iso[2] - 1.0, lb_sn)

    ard_starts = [s0, s1]
    if d <= 40:
        s2 = np.empty(d + 2, dtype=float)
        s2[:d] = np.clip(mu_ard - 0.7, lb_l_ard, ub_l_ard)
        s2[d] = 0.0
        s2[d + 1] = math.log(1e-3)
        ard_starts.append(s2)

    maxiter = 45 if d <= 40 else 25
    best_ard_val = float("inf")
    best_ard = s0.copy()
    for x0 in ard_starts:
        val0, _ = _ard_obj(x0)
        if val0 < best_ard_val:
            best_ard_val = val0
            best_ard = x0.copy()
        res = minimize(
            _ard_obj,
            x0,
            method="L-BFGS-B",
            jac=True,
            bounds=ard_bounds,
            options={"maxiter": maxiter},
        )
        if np.isfinite(res.fun) and float(res.fun) < best_ard_val:
            best_ard_val = float(res.fun)
            best_ard = np.asarray(res.x, dtype=float)

    return np.exp(best_ard[:d]), math.exp(best_ard[d]), math.exp(best_ard[d + 1])


def _build_posterior(Xo, y, l_vec, sf2, sn2):
    k = Xo.shape[0]
    ones = np.ones(k, dtype=float)
    Xo_s = Xo / l_vec
    xo_sq = np.sum(Xo_s * Xo_s, axis=1)
    r2 = np.maximum(xo_sq[:, None] + xo_sq[None, :] - 2.0 * (Xo_s @ Xo_s.T), 0.0)
    r = np.sqrt(r2)
    s = SQRT5 * r
    K_sig = sf2 * (1.0 + s + (5.0 / 3.0) * r2) * np.exp(-s)
    K = K_sig.copy()
    K[np.diag_indices(k)] += sn2 + 1e-8

    L = _safe_cholesky(K)
    Kinv_1 = cho_solve((L, True), ones, check_finite=False)
    Kinv_y = cho_solve((L, True), y, check_finite=False)
    denom = max(float(ones @ Kinv_1), 1e-12)
    m0 = float(ones @ Kinv_y) / denom
    alpha = Kinv_y - m0 * Kinv_1
    mu_obs = m0 + K_sig @ alpha
    f_best = float(np.max(mu_obs))
    return Xo_s, xo_sq, L, Kinv_1, denom, m0, alpha, f_best


def _log_ei(mu, std, f_best):
    """Numerically exact log Expected Improvement avoiding tail underflow."""
    out = np.full(len(mu), -np.inf, dtype=float)
    zero_std = std <= 1e-12
    if np.any(zero_std):
        improv = mu[zero_std] - f_best
        pos = improv > 0.0
        if np.any(pos):
            idx = np.flatnonzero(zero_std)[pos]
            out[idx] = np.log(improv[pos])

    pos_std = ~zero_std
    if not np.any(pos_std):
        return out

    s_pos = std[pos_std]
    z = np.maximum((mu[pos_std] - f_best) / s_pos, -1e100)
    log_h = np.empty_like(z)

    m1 = z > -1.0
    if np.any(m1):
        z1 = z[m1]
        h1 = z1 * ndtr(z1) + np.exp(-0.5 * z1 * z1) / SQRT2PI
        log_h[m1] = np.log(np.maximum(h1, 1e-300))

    m2 = (~m1) & (z > -25.0)
    if np.any(m2):
        z2 = z[m2]
        bracket = 1.0 + z2 * SQRT_PI_OVER_2 * erfcx(-z2 / SQRT2)
        log_h[m2] = -0.5 * LOG2PI - 0.5 * z2 * z2 + np.log(np.maximum(bracket, 1e-300))

    m3 = z <= -25.0
    if np.any(m3):
        z3 = z[m3]
        inv_z2 = 1.0 / (z3 * z3)
        series = 1.0 - 3.0 * inv_z2 + 15.0 * inv_z2 * inv_z2
        log_h[m3] = -0.5 * LOG2PI - 0.5 * z3 * z3 - 2.0 * np.log(-z3) + np.log(series)

    out[pos_std] = np.log(s_pos) + log_h
    return out


def suggest(X_observed, y_observed, X_pending, seed):
    rng = np.random.default_rng(seed)
    Xp = np.asarray(X_pending, dtype=float)
    if Xp.ndim == 1:
        Xp = Xp[:, None]
    m = Xp.shape[0]
    if m <= 1:
        return 0

    Xo = np.asarray(X_observed, dtype=float)
    if Xo.ndim == 1:
        Xo = Xo[:, None]
    y = np.asarray(y_observed, dtype=float).ravel()

    Xo_w, Xp_w = _warp_inputs(Xo, Xp)
    d_eff = Xo_w.shape[1]
    if d_eff == 0:
        return int(rng.integers(m))

    y_w, is_constant = _warp_targets(y)
    if is_constant:
        l_vec = np.full(d_eff, 0.5 * math.sqrt(d_eff), dtype=float)
        sf2 = 1.0
        sn2 = 1e-4
    else:
        l_vec, sf2, sn2 = _fit_gp(Xo_w, y_w)

    Xo_s, xo_sq, L, Kinv_1, denom, m0, alpha, f_best = _build_posterior(
        Xo_w, y_w, l_vec, sf2, sn2
    )

    scores = np.empty(m, dtype=float)
    mu_all = np.empty(m, dtype=float)
    chunk_size = 8192
    for start in range(0, m, chunk_size):
        end = min(start + chunk_size, m)
        Xp_s = Xp_w[start:end] / l_vec
        r2_p = np.maximum(
            np.sum(Xp_s * Xp_s, axis=1)[:, None] + xo_sq[None, :] - 2.0 * (Xp_s @ Xo_s.T),
            0.0,
        )
        r_p = np.sqrt(r2_p)
        s_p = SQRT5 * r_p
        K_star = sf2 * (1.0 + s_p + (5.0 / 3.0) * r2_p) * np.exp(-s_p)

        mu = m0 + K_star @ alpha
        V = solve_triangular(L, K_star.T, lower=True, check_finite=False)
        u = 1.0 - K_star @ Kinv_1
        var = sf2 - np.sum(V * V, axis=0) + (u * u) / denom
        std = np.sqrt(np.maximum(var, 0.0))

        mu_all[start:end] = mu
        scores[start:end] = _log_ei(mu, std, f_best)

    best_val = float(np.max(scores))
    if not math.isfinite(best_val):
        scores = mu_all
        best_val = float(np.max(scores))
    tol = 1e-12 * max(1.0, abs(best_val))
    candidates = np.flatnonzero(scores >= best_val - tol)
    if len(candidates) == 0:
        return int(np.argmax(scores))
    if len(candidates) == 1:
        return int(candidates[0])
    return int(candidates[int(rng.integers(len(candidates)))])
