"""Generation 3 search policy: LOO-Stacked Multi-Metric GP Ensemble
with Moment-Matched BMA LogEI and Bounded-UCB Stagnation Escape.

Addresses two coupled failure modes diagnosed in G2:

  1. Acquisition tail-hijacking & extreme xi corner-seeking:
     G2 aggregated model-level LogEI via logsumexp with per-model f_best_h
     and pulsed xi up to 1.25 after just 2 trials without a 0.08 jump.
     In the Gaussian tail (z << 0), EI's effective UCB slope phi(z)/Phi(z)
     explodes to O(|z|) and logsumexp behaves like a max, allowing a single
     high-variance or underfitting model to hijack selection toward bad
     boundary/cliff corners while falsely interrupting steady climbs.
     G3 replaces this with exact moment-matched BMA posterior predictive
     moments (consensus mean plus epistemic model-disagreement variance),
     a single shared denoised incumbent, sensitive stagnation detection,
     and bounded-beta GP-UCB probes interleaved 1:1 with sharp LogEI.
  2. Smooth-only surrogate bias & over-regularized ARD / softmax weights:
     G3 adds a non-differentiable, axis-aligned L1-ARD Laplacian GP
     (exact Hamming/Manhattan geometry with zero ringing across cliffs and
     conditional switches; L2 Matérn-1/2 fallback at extreme m*d), adopts
     a dimensionality-scaled sparse-default ARD prior so active dimensions
     sharpen without excessive shrinkage, and learns model weights via
     strictly-concave exact LOO Bayesian Stacking rather than tempered
     softmax with a uniform floor.
"""
import math
import numpy as np
from scipy.linalg import LinAlgError, cho_solve, cholesky, solve_triangular
from scipy.optimize import minimize
from scipy.special import erfcx, ndtr, ndtri
from scipy.stats import rankdata

SQRT2 = math.sqrt(2.0)
SQRT3 = math.sqrt(3.0)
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
    """Scale-preserving, lower-tail outlier-robust target standardization."""
    k = len(y)
    y_max = float(np.max(y))
    y_min = float(np.min(y))
    if y_max - y_min <= 1e-15:
        return np.zeros(k, dtype=float), True

    ranks = rankdata(y, method="average")
    u = np.clip((ranks - 0.5) / k, 1e-6, 1.0 - 1e-6)
    z_rank = _standardize(ndtri(u))

    q25 = float(np.percentile(y, 25))
    q50 = float(np.median(y))
    s_upper = y_max - q25
    s_med = y_max - q50

    if s_med > 1e-15 and s_upper > 1e-15:
        scale = min(s_upper, 5.0 * s_med)
    elif s_upper > 1e-15:
        scale = s_upper
    else:
        scale = y_max - y_min

    lo = y_max - 3.0 * scale
    y_c = y.copy()
    low_mask = y_c < lo
    if np.any(low_mask):
        delta = lo - y_c[low_mask]
        y_c[low_mask] = lo - scale * np.log1p(delta / scale)

    z_lin = _standardize(y_c)
    y_w = _standardize(0.85 * z_lin + 0.15 * z_rank)
    return y_w, False


def _exploration_beta(y_w, k):
    """Return bounded UCB beta during genuine stagnation, or None for sharp LogEI."""
    if k >= 28:
        return None
    n_init = min(5, k)
    anchor = float(np.max(y_w[:n_init]))
    last_gain_idx = n_init - 1
    for i in range(n_init, k):
        if float(y_w[i]) >= anchor + 0.02:
            anchor = float(y_w[i])
            last_gain_idx = i
    stag = (k - 1) - last_gain_idx
    if stag < 3:
        return None

    offset = stag - 3
    cycle = offset // 4
    phase = offset % 4
    if phase == 0:
        return min(1.50 + 0.30 * cycle, 2.25)
    if phase == 2:
        return min(2.15 + 0.30 * cycle, 2.75)
    return None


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


def _fit_iso_matern(D_sum, y, d, kernel, ones, eye_k, diag_idx):
    """Fit REML MAP isotropic Matérn-5/2, Matérn-3/2, or Matérn-1/2 hyperparameters."""
    sqrt_d = math.sqrt(d)
    mu_l_iso = math.log(0.5 * sqrt_d)
    sig_l_iso = 1.5
    mu_sf = 0.0
    sig_sf = 1.0
    mu_sn = math.log(0.01)
    sig_sn = 2.0

    lb_l_iso, ub_l_iso = math.log(0.02 * sqrt_d), math.log(15.0 * sqrt_d)
    lb_sf, ub_sf = math.log(0.05), math.log(10.0)
    lb_sn, ub_sn = math.log(1e-5), math.log(0.5)

    def _obj(theta):
        log_l = float(theta[0])
        log_sf2 = float(theta[1])
        log_sn2 = float(theta[2])
        inv_l2 = math.exp(-2.0 * log_l)
        sf2_v = math.exp(log_sf2)
        sn2_v = math.exp(log_sn2)

        r2 = np.maximum(inv_l2 * D_sum, 0.0)
        r = np.sqrt(r2)
        if kernel == "m52":
            s = SQRT5 * r
            exp_ms = np.exp(-s)
            K_sig = sf2_v * (1.0 + s + (5.0 / 3.0) * r2) * exp_ms
        elif kernel == "m32":
            s = SQRT3 * r
            exp_ms = np.exp(-s)
            K_sig = sf2_v * (1.0 + s) * exp_ms
        else:
            exp_ms = np.exp(-r)
            K_sig = sf2_v * exp_ms

        K = K_sig.copy()
        K[diag_idx] += sn2_v + 1e-8
        try:
            L = cholesky(K, lower=True, check_finite=False)
        except LinAlgError:
            return 1e12, np.zeros(3, dtype=float)
        diag_L = np.diag(L)
        if np.any(diag_L <= 0.0):
            return 1e12, np.zeros(3, dtype=float)

        Kinv_1 = cho_solve((L, True), ones, check_finite=False)
        Kinv_y = cho_solve((L, True), y, check_finite=False)
        denom = float(ones @ Kinv_1)
        if denom <= 1e-15:
            return 1e12, np.zeros(3, dtype=float)

        m0 = float(ones @ Kinv_y) / denom
        resid = y - m0
        alpha = Kinv_y - m0 * Kinv_1

        nlml = (
            0.5 * float(resid @ alpha)
            + float(np.sum(np.log(diag_L)))
            + 0.5 * math.log(denom)
        )
        prior = (
            0.5 * ((log_l - mu_l_iso) / sig_l_iso) ** 2
            + 0.5 * ((log_sf2 - mu_sf) / sig_sf) ** 2
            + 0.5 * ((log_sn2 - mu_sn) / sig_sn) ** 2
        )

        Kinv = cho_solve((L, True), eye_k, check_finite=False)
        P = Kinv - np.outer(Kinv_1, Kinv_1) / denom
        W = P - np.outer(alpha, alpha)
        if kernel == "m52":
            G = (5.0 / 6.0) * sf2_v * (1.0 + s) * exp_ms * W
        elif kernel == "m32":
            G = 1.5 * sf2_v * exp_ms * W
        else:
            G = 0.5 * sf2_v * exp_ms * W / np.maximum(r, 1e-12)

        g_l = inv_l2 * float(np.sum(D_sum * G)) + (log_l - mu_l_iso) / (sig_l_iso ** 2)
        g_sf = 0.5 * float(np.sum(W * K_sig)) + (log_sf2 - mu_sf) / (sig_sf ** 2)
        g_sn = 0.5 * sn2_v * float(np.trace(W)) + (log_sn2 - mu_sn) / (sig_sn ** 2)
        return nlml + prior, np.array([g_l, g_sf, g_sn], dtype=float)

    bounds = [(lb_l_iso, ub_l_iso), (lb_sf, ub_sf), (lb_sn, ub_sn)]
    starts = [
        np.array([mu_l_iso, 0.0, math.log(0.01)], dtype=float),
        np.array([math.log(0.15 * sqrt_d), 0.0, math.log(1e-3)], dtype=float),
    ]
    best_val = float("inf")
    best_x = starts[0].copy()
    for x0 in starts:
        x0_c = np.array(
            [
                np.clip(x0[0], lb_l_iso, ub_l_iso),
                np.clip(x0[1], lb_sf, ub_sf),
                np.clip(x0[2], lb_sn, ub_sn),
            ],
            dtype=float,
        )
        val0, _ = _obj(x0_c)
        if val0 < best_val:
            best_val = val0
            best_x = x0_c
        res = minimize(
            _obj,
            x0_c,
            method="L-BFGS-B",
            jac=True,
            bounds=bounds,
            options={"maxiter": 35},
        )
        if np.isfinite(res.fun) and float(res.fun) < best_val:
            best_val = float(res.fun)
            best_x = np.asarray(res.x, dtype=float)
    return best_x


def _fit_iso_matern_lin(D_sum, C_lin, y, d, iso_best, ones, eye_k, diag_idx):
    """Fit REML MAP isotropic Matérn-3/2 + bounded linear trend kernel."""
    sqrt_d = math.sqrt(d)
    mu_l_iso = math.log(0.5 * sqrt_d)
    sig_l_iso = 1.5
    mu_sf = 0.0
    sig_sf = 1.0
    mu_sn = math.log(0.01)
    sig_sn = 2.0
    mu_lin = math.log(0.15)
    sig_lin = 1.5

    lb_l_iso, ub_l_iso = math.log(0.02 * sqrt_d), math.log(15.0 * sqrt_d)
    lb_sf, ub_sf = math.log(0.05), math.log(10.0)
    lb_sn, ub_sn = math.log(1e-5), math.log(0.5)
    lb_lin, ub_lin = math.log(1e-4), math.log(3.0)

    def _obj(theta):
        log_l = float(theta[0])
        log_sf2 = float(theta[1])
        log_sn2 = float(theta[2])
        log_lin = float(theta[3])
        inv_l2 = math.exp(-2.0 * log_l)
        sf2_v = math.exp(log_sf2)
        sn2_v = math.exp(log_sn2)
        lin_v = math.exp(log_lin)

        r2 = np.maximum(inv_l2 * D_sum, 0.0)
        r = np.sqrt(r2)
        s = SQRT3 * r
        exp_ms = np.exp(-s)
        K_mat = sf2_v * (1.0 + s) * exp_ms
        K_lin = lin_v * C_lin
        K = K_mat + K_lin
        K[diag_idx] += sn2_v + 1e-8

        try:
            L = cholesky(K, lower=True, check_finite=False)
        except LinAlgError:
            return 1e12, np.zeros(4, dtype=float)
        diag_L = np.diag(L)
        if np.any(diag_L <= 0.0):
            return 1e12, np.zeros(4, dtype=float)

        Kinv_1 = cho_solve((L, True), ones, check_finite=False)
        Kinv_y = cho_solve((L, True), y, check_finite=False)
        denom = float(ones @ Kinv_1)
        if denom <= 1e-15:
            return 1e12, np.zeros(4, dtype=float)

        m0 = float(ones @ Kinv_y) / denom
        resid = y - m0
        alpha = Kinv_y - m0 * Kinv_1

        nlml = (
            0.5 * float(resid @ alpha)
            + float(np.sum(np.log(diag_L)))
            + 0.5 * math.log(denom)
        )
        prior = (
            0.5 * ((log_l - mu_l_iso) / sig_l_iso) ** 2
            + 0.5 * ((log_sf2 - mu_sf) / sig_sf) ** 2
            + 0.5 * ((log_sn2 - mu_sn) / sig_sn) ** 2
            + 0.5 * ((log_lin - mu_lin) / sig_lin) ** 2
        )

        Kinv = cho_solve((L, True), eye_k, check_finite=False)
        P = Kinv - np.outer(Kinv_1, Kinv_1) / denom
        W = P - np.outer(alpha, alpha)
        G = 1.5 * sf2_v * exp_ms * W

        g_l = inv_l2 * float(np.sum(D_sum * G)) + (log_l - mu_l_iso) / (sig_l_iso ** 2)
        g_sf = 0.5 * float(np.sum(W * K_mat)) + (log_sf2 - mu_sf) / (sig_sf ** 2)
        g_sn = 0.5 * sn2_v * float(np.trace(W)) + (log_sn2 - mu_sn) / (sig_sn ** 2)
        g_lin = 0.5 * float(np.sum(W * K_lin)) + (log_lin - mu_lin) / (sig_lin ** 2)
        return nlml + prior, np.array([g_l, g_sf, g_sn, g_lin], dtype=float)

    bounds = [(lb_l_iso, ub_l_iso), (lb_sf, ub_sf), (lb_sn, ub_sn), (lb_lin, ub_lin)]
    starts = [
        np.array([iso_best[0], iso_best[1], iso_best[2], math.log(0.15)], dtype=float),
        np.array(
            [math.log(0.8 * sqrt_d), math.log(0.5), math.log(0.01), math.log(0.5)],
            dtype=float,
        ),
    ]
    best_val = float("inf")
    best_x = starts[0].copy()
    for x0 in starts:
        x0_c = np.array(
            [
                np.clip(x0[0], lb_l_iso, ub_l_iso),
                np.clip(x0[1], lb_sf, ub_sf),
                np.clip(x0[2], lb_sn, ub_sn),
                np.clip(x0[3], lb_lin, ub_lin),
            ],
            dtype=float,
        )
        val0, _ = _obj(x0_c)
        if val0 < best_val:
            best_val = val0
            best_x = x0_c
        res = minimize(
            _obj,
            x0_c,
            method="L-BFGS-B",
            jac=True,
            bounds=bounds,
            options={"maxiter": 35},
        )
        if np.isfinite(res.fun) and float(res.fun) < best_val:
            best_val = float(res.fun)
            best_x = np.asarray(res.x, dtype=float)
    return best_x


def _fit_ard_matern(D, y, d, k, kernel, iso_best, extra_starts, ones, eye_k, diag_idx):
    """Fit sparse-default dimensionality-scaled REML MAP ARD Matérn hyperparameters."""
    sqrt_d = math.sqrt(d)
    mu_sf = 0.0
    sig_sf = 1.0
    mu_sn = math.log(0.01)
    sig_sn = 2.0
    lb_sf, ub_sf = math.log(0.05), math.log(10.0)
    lb_sn, ub_sn = math.log(1e-5), math.log(0.5)

    mu_ard = float(
        np.clip(
            max(float(iso_best[0]), math.log(1.0 * sqrt_d)),
            math.log(0.4 * sqrt_d),
            math.log(6.0 * sqrt_d),
        )
    )
    sig_ard = 1.65 * math.sqrt(k / (k + 0.25 * d))
    inv_sig_ard2 = 1.0 / (sig_ard ** 2)
    lb_l_ard = math.log(0.03)
    ub_l_ard = math.log(30.0 * sqrt_d)

    def _obj(theta):
        log_l = theta[:d]
        log_sf2 = float(theta[d])
        log_sn2 = float(theta[d + 1])
        inv_l2 = np.exp(-2.0 * log_l)
        sf2_v = math.exp(log_sf2)
        sn2_v = math.exp(log_sn2)

        r2 = np.maximum(np.tensordot(inv_l2, D, axes=(0, 0)), 0.0)
        r = np.sqrt(r2)
        if kernel == "m52":
            s = SQRT5 * r
            exp_ms = np.exp(-s)
            K_sig = sf2_v * (1.0 + s + (5.0 / 3.0) * r2) * exp_ms
        elif kernel == "m32":
            s = SQRT3 * r
            exp_ms = np.exp(-s)
            K_sig = sf2_v * (1.0 + s) * exp_ms
        else:
            exp_ms = np.exp(-r)
            K_sig = sf2_v * exp_ms

        K = K_sig.copy()
        K[diag_idx] += sn2_v + 1e-8
        try:
            L = cholesky(K, lower=True, check_finite=False)
        except LinAlgError:
            return 1e12, np.zeros(d + 2, dtype=float)
        diag_L = np.diag(L)
        if np.any(diag_L <= 0.0):
            return 1e12, np.zeros(d + 2, dtype=float)

        Kinv_1 = cho_solve((L, True), ones, check_finite=False)
        Kinv_y = cho_solve((L, True), y, check_finite=False)
        denom = float(ones @ Kinv_1)
        if denom <= 1e-15:
            return 1e12, np.zeros(d + 2, dtype=float)

        m0 = float(ones @ Kinv_y) / denom
        resid = y - m0
        alpha = Kinv_y - m0 * Kinv_1

        nlml = (
            0.5 * float(resid @ alpha)
            + float(np.sum(np.log(diag_L)))
            + 0.5 * math.log(denom)
        )
        diff_l = log_l - mu_ard
        prior = (
            0.5 * inv_sig_ard2 * float(np.dot(diff_l, diff_l))
            + 0.5 * ((log_sf2 - mu_sf) / sig_sf) ** 2
            + 0.5 * ((log_sn2 - mu_sn) / sig_sn) ** 2
        )

        Kinv = cho_solve((L, True), eye_k, check_finite=False)
        P = Kinv - np.outer(Kinv_1, Kinv_1) / denom
        W = P - np.outer(alpha, alpha)
        if kernel == "m52":
            G = (5.0 / 6.0) * sf2_v * (1.0 + s) * exp_ms * W
        elif kernel == "m32":
            G = 1.5 * sf2_v * exp_ms * W
        else:
            G = 0.5 * sf2_v * exp_ms * W / np.maximum(r, 1e-12)

        g_l = inv_l2 * np.tensordot(D, G, axes=([1, 2], [0, 1])) + inv_sig_ard2 * diff_l
        g_sf = 0.5 * float(np.sum(W * K_sig)) + (log_sf2 - mu_sf) / (sig_sf ** 2)
        g_sn = 0.5 * sn2_v * float(np.trace(W)) + (log_sn2 - mu_sn) / (sig_sn ** 2)

        grad = np.empty(d + 2, dtype=float)
        grad[:d] = g_l
        grad[d] = g_sf
        grad[d + 1] = g_sn
        return nlml + prior, grad

    bounds = [(lb_l_ard, ub_l_ard)] * d + [(lb_sf, ub_sf), (lb_sn, ub_sn)]
    s0 = np.empty(d + 2, dtype=float)
    s0[:d] = np.clip(mu_ard, lb_l_ard, ub_l_ard)
    s0[d] = np.clip(iso_best[1], lb_sf, ub_sf)
    s0[d + 1] = np.clip(iso_best[2], lb_sn, ub_sn)

    starts = [s0]
    for st in extra_starts:
        sc = np.empty(d + 2, dtype=float)
        sc[:d] = np.clip(st[:d], lb_l_ard, ub_l_ard)
        sc[d] = np.clip(st[d], lb_sf, ub_sf)
        sc[d + 1] = np.clip(st[d + 1], lb_sn, ub_sn)
        starts.append(sc)

    maxiter = 35 if d <= 30 else (25 if d <= 60 else 18)
    best_val = float("inf")
    best_x = s0.copy()
    for x0 in starts:
        val0, _ = _obj(x0)
        if val0 < best_val:
            best_val = val0
            best_x = x0.copy()
        res = minimize(
            _obj,
            x0,
            method="L-BFGS-B",
            jac=True,
            bounds=bounds,
            options={"maxiter": maxiter},
        )
        if np.isfinite(res.fun) and float(res.fun) < best_val:
            best_val = float(res.fun)
            best_x = np.asarray(res.x, dtype=float)
    return best_x


def _fit_ard_l1(A, y, d, k, iso_best, extra_starts, ones, eye_k, diag_idx):
    """Fit sparse-default REML MAP L1-ARD Laplacian (product OU) hyperparameters."""
    mu_sf = 0.0
    sig_sf = 1.0
    mu_sn = math.log(0.01)
    sig_sn = 2.0
    lb_sf, ub_sf = math.log(0.05), math.log(10.0)
    lb_sn, ub_sn = math.log(1e-5), math.log(0.5)

    mu_l1 = math.log(0.8 * d)
    sig_l1 = 1.65 * math.sqrt(k / (k + 0.25 * d))
    inv_sig_l1_2 = 1.0 / (sig_l1 ** 2)
    lb_l1 = math.log(0.03)
    ub_l1 = math.log(30.0 * d)

    def _obj(theta):
        log_l = theta[:d]
        log_sf2 = float(theta[d])
        log_sn2 = float(theta[d + 1])
        inv_l = np.exp(-log_l)
        sf2_v = math.exp(log_sf2)
        sn2_v = math.exp(log_sn2)

        r = np.maximum(np.tensordot(inv_l, A, axes=(0, 0)), 0.0)
        K_sig = sf2_v * np.exp(-r)

        K = K_sig.copy()
        K[diag_idx] += sn2_v + 1e-8
        try:
            L = cholesky(K, lower=True, check_finite=False)
        except LinAlgError:
            return 1e12, np.zeros(d + 2, dtype=float)
        diag_L = np.diag(L)
        if np.any(diag_L <= 0.0):
            return 1e12, np.zeros(d + 2, dtype=float)

        Kinv_1 = cho_solve((L, True), ones, check_finite=False)
        Kinv_y = cho_solve((L, True), y, check_finite=False)
        denom = float(ones @ Kinv_1)
        if denom <= 1e-15:
            return 1e12, np.zeros(d + 2, dtype=float)

        m0 = float(ones @ Kinv_y) / denom
        resid = y - m0
        alpha = Kinv_y - m0 * Kinv_1

        nlml = (
            0.5 * float(resid @ alpha)
            + float(np.sum(np.log(diag_L)))
            + 0.5 * math.log(denom)
        )
        diff_l = log_l - mu_l1
        prior = (
            0.5 * inv_sig_l1_2 * float(np.dot(diff_l, diff_l))
            + 0.5 * ((log_sf2 - mu_sf) / sig_sf) ** 2
            + 0.5 * ((log_sn2 - mu_sn) / sig_sn) ** 2
        )

        Kinv = cho_solve((L, True), eye_k, check_finite=False)
        P = Kinv - np.outer(Kinv_1, Kinv_1) / denom
        W = P - np.outer(alpha, alpha)
        G = 0.5 * K_sig * W

        g_l = inv_l * np.tensordot(A, G, axes=([1, 2], [0, 1])) + inv_sig_l1_2 * diff_l
        g_sf = 0.5 * float(np.sum(W * K_sig)) + (log_sf2 - mu_sf) / (sig_sf ** 2)
        g_sn = 0.5 * sn2_v * float(np.trace(W)) + (log_sn2 - mu_sn) / (sig_sn ** 2)

        grad = np.empty(d + 2, dtype=float)
        grad[:d] = g_l
        grad[d] = g_sf
        grad[d + 1] = g_sn
        return nlml + prior, grad

    bounds = [(lb_l1, ub_l1)] * d + [(lb_sf, ub_sf), (lb_sn, ub_sn)]
    s0 = np.empty(d + 2, dtype=float)
    s0[:d] = np.clip(mu_l1, lb_l1, ub_l1)
    s0[d] = np.clip(iso_best[1], lb_sf, ub_sf)
    s0[d + 1] = np.clip(iso_best[2], lb_sn, ub_sn)

    starts = [s0]
    for st in extra_starts:
        sc = np.empty(d + 2, dtype=float)
        sc[:d] = np.clip(st[:d], lb_l1, ub_l1)
        sc[d] = np.clip(st[d], lb_sf, ub_sf)
        sc[d + 1] = np.clip(st[d + 1], lb_sn, ub_sn)
        starts.append(sc)

    maxiter = 35 if d <= 30 else (25 if d <= 60 else 18)
    best_val = float("inf")
    best_x = s0.copy()
    for x0 in starts:
        val0, _ = _obj(x0)
        if val0 < best_val:
            best_val = val0
            best_x = x0.copy()
        res = minimize(
            _obj,
            x0,
            method="L-BFGS-B",
            jac=True,
            bounds=bounds,
            options={"maxiter": maxiter},
        )
        if np.isfinite(res.fun) and float(res.fun) < best_val:
            best_val = float(res.fun)
            best_x = np.asarray(res.x, dtype=float)
    return best_x


def _build_posterior(Xo, y, l_vec, sf2, sn2, kernel, sf_lin2=0.0):
    k, d = Xo.shape
    ones = np.ones(k, dtype=float)
    eye_k = np.eye(k, dtype=float)
    Xo_s = Xo / l_vec

    if kernel == "l1":
        xo_sq = None
        r = np.sum(np.abs(Xo_s[:, None, :] - Xo_s[None, :, :]), axis=2)
        K_sig = sf2 * np.exp(-r)
    else:
        xo_sq = np.sum(Xo_s * Xo_s, axis=1)
        r2 = np.maximum(xo_sq[:, None] + xo_sq[None, :] - 2.0 * (Xo_s @ Xo_s.T), 0.0)
        r = np.sqrt(r2)
        if kernel == "m52":
            s = SQRT5 * r
            K_sig = sf2 * (1.0 + s + (5.0 / 3.0) * r2) * np.exp(-s)
        elif kernel == "m32":
            s = SQRT3 * r
            K_sig = sf2 * (1.0 + s) * np.exp(-s)
        else:
            K_sig = sf2 * np.exp(-r)

    Xo_cent = None
    if sf_lin2 > 0.0:
        Xo_cent = Xo - 0.5
        K_sig = K_sig + (sf_lin2 * (4.0 / d)) * (Xo_cent @ Xo_cent.T)

    K = K_sig.copy()
    K[np.diag_indices(k)] += sn2 + 1e-8

    L = _safe_cholesky(K)
    Kinv_1 = cho_solve((L, True), ones, check_finite=False)
    Kinv_y = cho_solve((L, True), y, check_finite=False)
    denom = max(float(ones @ Kinv_1), 1e-12)
    m0 = float(ones @ Kinv_y) / denom
    alpha = Kinv_y - m0 * Kinv_1
    mu_obs = m0 + K_sig @ alpha

    # Exact Ordinary-Kriging Leave-One-Out predictive log-densities
    Kinv = cho_solve((L, True), eye_k, check_finite=False)
    P_diag = np.maximum(np.diag(Kinv) - (Kinv_1 * Kinv_1) / denom, 1e-12)
    loo_var = 1.0 / P_diag
    loo_err = alpha / P_diag
    loo_lp = -0.5 * (LOG2PI + np.log(loo_var) + (loo_err * loo_err) / loo_var)
    loo_lp = np.clip(loo_lp, -12.0, 6.0)

    return {
        "l_vec": l_vec,
        "sf2": sf2,
        "sf_lin2": sf_lin2,
        "kernel": kernel,
        "Xo_s": Xo_s,
        "xo_sq": xo_sq,
        "Xo_cent": Xo_cent,
        "L": L,
        "Kinv_1": Kinv_1,
        "denom": denom,
        "m0": m0,
        "alpha": alpha,
        "mu_obs": mu_obs,
        "loo_lp": loo_lp,
    }


def _stack_weights(loo_lp_mat, gamma=0.05, n_iter=60):
    """Exact EM solver for strictly-concave LOO Bayesian Stacking weights."""
    n_mod, k = loo_lp_mat.shape
    if n_mod <= 1:
        return np.ones(n_mod, dtype=float)
    max_lp = np.max(loo_lp_mat, axis=0, keepdims=True)
    P = np.exp(np.maximum(loo_lp_mat - max_lp, -50.0))
    w = np.full(n_mod, 1.0 / n_mod, dtype=float)
    denom_total = float(k) + n_mod * gamma
    for _ in range(n_iter):
        wp = w[:, None] * P
        col_sum = np.maximum(np.sum(wp, axis=0, keepdims=True), 1e-300)
        r = wp / col_sum
        w_new = (np.sum(r, axis=1) + gamma) / denom_total
        if float(np.max(np.abs(w_new - w))) < 1e-7:
            w = w_new
            break
        w = w_new
    w = np.maximum(w, 0.0)
    w_sum = float(np.sum(w))
    if w_sum <= 0.0 or not math.isfinite(w_sum):
        return np.full(n_mod, 1.0 / n_mod, dtype=float)
    return w / w_sum


def _fit_ensemble(Xo, y, m):
    """Fit a structurally diverse multi-metric REML GP ensemble."""
    k, d = Xo.shape
    ones = np.ones(k, dtype=float)
    eye_k = np.eye(k, dtype=float)
    diag_idx = np.diag_indices(k)

    diff = Xo[:, None, :] - Xo[None, :, :]
    D = np.transpose(diff * diff, (2, 0, 1)).copy()
    D_sum = np.sum(D, axis=0)
    Xo_cent = Xo - 0.5
    C_lin = (4.0 / d) * (Xo_cent @ Xo_cent.T)

    iso52 = _fit_iso_matern(D_sum, y, d, "m52", ones, eye_k, diag_idx)
    iso32 = _fit_iso_matern(D_sum, y, d, "m32", ones, eye_k, diag_idx)
    iso32_lin = _fit_iso_matern_lin(D_sum, C_lin, y, d, iso32, ones, eye_k, diag_idx)

    specs = [
        (np.full(d, math.exp(iso52[0]), dtype=float), math.exp(iso52[1]), math.exp(iso52[2]), "m52", 0.0),
        (np.full(d, math.exp(iso32[0]), dtype=float), math.exp(iso32[1]), math.exp(iso32[2]), "m32", 0.0),
        (
            np.full(d, math.exp(iso32_lin[0]), dtype=float),
            math.exp(iso32_lin[1]),
            math.exp(iso32_lin[2]),
            "m32",
            math.exp(iso32_lin[3]),
        ),
    ]

    if d == 1:
        iso12 = _fit_iso_matern(D_sum, y, d, "m12", ones, eye_k, diag_idx)
        specs.append(
            (np.full(d, math.exp(iso12[0]), dtype=float), math.exp(iso12[1]), math.exp(iso12[2]), "m12", 0.0)
        )
    else:
        sqrt_d = math.sqrt(d)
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

        mu_ard52 = float(
            np.clip(
                max(float(iso52[0]), math.log(1.0 * sqrt_d)),
                math.log(0.4 * sqrt_d),
                math.log(6.0 * sqrt_d),
            )
        )
        s_corr52 = np.empty(d + 2, dtype=float)
        s_corr52[:d] = mu_ard52 - np.log(scale_c)
        s_corr52[d] = iso52[1]
        s_corr52[d + 1] = iso52[2] - 1.0
        extra52 = [s_corr52]
        if d <= 25:
            s_short52 = np.empty(d + 2, dtype=float)
            s_short52[:d] = float(iso52[0]) - 0.7
            s_short52[d] = 0.0
            s_short52[d + 1] = math.log(1e-3)
            extra52.append(s_short52)

        ard52 = _fit_ard_matern(D, y, d, k, "m52", iso52, extra52, ones, eye_k, diag_idx)
        specs.append(
            (np.exp(ard52[:d]), math.exp(ard52[d]), math.exp(ard52[d + 1]), "m52", 0.0)
        )

        s_warm32 = np.empty(d + 2, dtype=float)
        s_warm32[:d] = ard52[:d]
        s_warm32[d] = iso32[1]
        s_warm32[d + 1] = iso32[2]
        extra32 = [s_warm32]
        if d <= 25:
            mu_ard32 = float(
                np.clip(
                    max(float(iso32[0]), math.log(1.0 * sqrt_d)),
                    math.log(0.4 * sqrt_d),
                    math.log(6.0 * sqrt_d),
                )
            )
            s_corr32 = np.empty(d + 2, dtype=float)
            s_corr32[:d] = mu_ard32 - np.log(scale_c)
            s_corr32[d] = iso32[1]
            s_corr32[d + 1] = iso32[2] - 1.0
            extra32.append(s_corr32)

        ard32 = _fit_ard_matern(D, y, d, k, "m32", iso32, extra32, ones, eye_k, diag_idx)
        specs.append(
            (np.exp(ard32[:d]), math.exp(ard32[d]), math.exp(ard32[d + 1]), "m32", 0.0)
        )

        if m * d <= 1000000:
            A = np.transpose(np.abs(diff), (2, 0, 1)).copy()
            s_warm_l1 = np.empty(d + 2, dtype=float)
            s_warm_l1[:d] = ard32[:d] + 0.5 * math.log(d)
            s_warm_l1[d] = ard32[d]
            s_warm_l1[d + 1] = ard32[d + 1]
            extra_l1 = [s_warm_l1]
            if d <= 25:
                s_corr_l1 = np.empty(d + 2, dtype=float)
                s_corr_l1[:d] = math.log(0.8 * d) - np.log(scale_c)
                s_corr_l1[d] = iso32[1]
                s_corr_l1[d + 1] = iso32[2] - 1.0
                extra_l1.append(s_corr_l1)
            ard_l1 = _fit_ard_l1(A, y, d, k, iso32, extra_l1, ones, eye_k, diag_idx)
            specs.append(
                (np.exp(ard_l1[:d]), math.exp(ard_l1[d]), math.exp(ard_l1[d + 1]), "l1", 0.0)
            )
        else:
            s_warm12 = np.empty(d + 2, dtype=float)
            s_warm12[:d] = ard32[:d]
            s_warm12[d] = ard32[d]
            s_warm12[d + 1] = ard32[d + 1]
            ard12 = _fit_ard_matern(D, y, d, k, "m12", iso32, [s_warm12], ones, eye_k, diag_idx)
            specs.append(
                (np.exp(ard12[:d]), math.exp(ard12[d]), math.exp(ard12[d + 1]), "m12", 0.0)
            )

    return [
        _build_posterior(Xo, y, l_vec, sf2, sn2, kernel, sf_lin2)
        for (l_vec, sf2, sn2, kernel, sf_lin2) in specs
    ]


def _log_ei(mu, std, target):
    """Numerically exact log Expected Improvement avoiding tail underflow."""
    out = np.full(len(mu), -np.inf, dtype=float)
    zero_std = std <= 1e-12
    if np.any(zero_std):
        improv = mu[zero_std] - target
        pos = improv > 0.0
        if np.any(pos):
            idx = np.flatnonzero(zero_std)[pos]
            out[idx] = np.log(improv[pos])

    pos_std = ~zero_std
    if not np.any(pos_std):
        return out

    s_pos = std[pos_std]
    z = np.maximum((mu[pos_std] - target) / s_pos, -1e100)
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
    k, d_eff = Xo_w.shape
    if d_eff == 0:
        return int(rng.integers(m))

    y_w, is_constant = _warp_targets(y)
    if is_constant or k < 2:
        l_vec = np.full(d_eff, 0.5 * math.sqrt(d_eff), dtype=float)
        models = [_build_posterior(Xo_w, y_w, l_vec, 1.0, 1e-4, "m32", 0.0)]
        weights = np.array([1.0], dtype=float)
        beta = None
    else:
        models = _fit_ensemble(Xo_w, y_w, m)
        loo_lp_mat = np.vstack([mod["loo_lp"] for mod in models])
        weights = _stack_weights(loo_lp_mat)
        beta = _exploration_beta(y_w, k)

    n_mod = len(models)
    mu_obs_bma = np.zeros(k, dtype=float)
    for h, mod in enumerate(models):
        mu_obs_bma += weights[h] * mod["mu_obs"]
    f_best = float(np.max(mu_obs_bma))

    has_l1 = any(mod["kernel"] == "l1" for mod in models)
    chunk_size = 1024 if has_l1 else (4096 if m <= 25000 else 8192)

    scores = np.empty(m, dtype=float)
    mu_all = np.empty(m, dtype=float)
    for start in range(0, m, chunk_size):
        end = min(start + chunk_size, m)
        n_c = end - start
        Xp_c = Xp_w[start:end]
        Xp_cent_c = Xp_c - 0.5

        mu_mat = np.empty((n_mod, n_c), dtype=float)
        var_mat = np.empty((n_mod, n_c), dtype=float)

        for h, mod in enumerate(models):
            Xp_s = Xp_c / mod["l_vec"]
            if mod["kernel"] == "l1":
                r_p = np.empty((n_c, k), dtype=float)
                Xo_s = mod["Xo_s"]
                for i in range(k):
                    r_p[:, i] = np.sum(np.abs(Xp_s - Xo_s[i]), axis=1)
                K_star = mod["sf2"] * np.exp(-r_p)
            else:
                r2_p = np.maximum(
                    np.sum(Xp_s * Xp_s, axis=1)[:, None]
                    + mod["xo_sq"][None, :]
                    - 2.0 * (Xp_s @ mod["Xo_s"].T),
                    0.0,
                )
                r_p = np.sqrt(r2_p)
                if mod["kernel"] == "m52":
                    s_p = SQRT5 * r_p
                    K_star = mod["sf2"] * (1.0 + s_p + (5.0 / 3.0) * r2_p) * np.exp(-s_p)
                elif mod["kernel"] == "m32":
                    s_p = SQRT3 * r_p
                    K_star = mod["sf2"] * (1.0 + s_p) * np.exp(-s_p)
                else:
                    K_star = mod["sf2"] * np.exp(-r_p)

            k_diag = mod["sf2"]
            if mod["sf_lin2"] > 0.0:
                lin_scale = mod["sf_lin2"] * (4.0 / d_eff)
                K_star = K_star + lin_scale * (Xp_cent_c @ mod["Xo_cent"].T)
                k_diag = mod["sf2"] + lin_scale * np.sum(Xp_cent_c * Xp_cent_c, axis=1)

            mu = mod["m0"] + K_star @ mod["alpha"]
            V = solve_triangular(mod["L"], K_star.T, lower=True, check_finite=False)
            u = 1.0 - K_star @ mod["Kinv_1"]
            var = np.maximum(k_diag - np.sum(V * V, axis=0) + (u * u) / mod["denom"], 0.0)

            mu_mat[h] = mu
            var_mat[h] = var

        mu_bma = weights @ mu_mat
        diff_mu = mu_mat - mu_bma[None, :]
        var_bma = weights @ (var_mat + diff_mu * diff_mu)
        std_bma = np.sqrt(np.maximum(var_bma, 0.0))

        mu_all[start:end] = mu_bma
        if beta is not None:
            scores[start:end] = mu_bma + beta * std_bma
        else:
            scores[start:end] = _log_ei(mu_bma, std_bma, f_best)

    best_val = float(np.max(scores))
    if not math.isfinite(best_val):
        scores = mu_all
        best_val = float(np.max(scores))
    if not math.isfinite(best_val):
        return int(rng.integers(m))

    tol = 1e-12 * max(1.0, abs(best_val))
    candidates = np.flatnonzero(scores >= best_val - tol)
    if len(candidates) == 0:
        return int(np.argmax(scores))
    if len(candidates) == 1:
        return int(candidates[0])
    return int(candidates[int(rng.integers(len(candidates)))])
