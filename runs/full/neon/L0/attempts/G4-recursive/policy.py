"""Generation 4 search policy: LOO-Stacked BMA-GP + Gap-Randomized Regression Forest
with robust target warping, Rao-Blackwellized Noisy LogEI, and stall-responsive
cyclic target margins.

Builds on G2 to fix stationary-GP failure on non-stationary, conditional/hierarchical,
and flat-plateau search spaces without sacrificing GP accuracy on smooth tasks:

  1. Input representation: drops globally constant columns (preserving columns that
     vary in X_pending even if constant in X_observed) and blends linear [0, 1]
     coordinates with empirical CDF ranks for non-binary features while keeping
     binary/one-hot columns unchanged.
  2. Concentration-resistant target warping: scales by max(upper RMS, IQR/1.349)
     and keeps [-1, +inf) linear while smoothly C1-compressing only the lower tail
     below -1.
  3. Dual-family surrogate with Bayesian Stacking (Yao et al., 2018):
     - Smooth family (G2): BMA over ARD Matern-5/2 and Matern-3/2 GPs with profiled
       GLS mean, integrated Inverse-Gamma output scale, dimension-scaled lengthscale
       priors, 3-start MAP fitting, and closed-form Ordinary Kriging LOO log
       predictive density.
     - Non-stationary axis-aligned family (for k >= 6): Gap-randomized regression
       tree ensemble trained with balanced out-of-bag CV folds (selecting optimal
       variance-reducing gaps among non-constant candidate features and sampling
       thresholds uniformly inside each winning gap for smooth uncertainty across
       unvisited gaps and zero phantom variance on pure plateaus), with OOB-calibrated
       epistemic vs aleatoric variance separation.
     - Self-calibrating stacking weight w_tree in [0, 0.95] maximizing out-of-sample
       mixture log predictive density with a conservative GP-favoring Beta prior,
       defaulting cleanly to pure BMA-GP on smooth tasks and shifting weight to
       the forest on plateaued, conditional, or piecewise-structured landscapes.
  4. Acquisition: exact underflow-free mixture Log Expected Improvement combining
     BMA-GP Rao-Blackwellized LogNEI (exact LogEI when noiseless) and forest
     epistemic LogEI, paired with stall-responsive cyclic target margins xi.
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

# GP prior hyperparameters (general, dimension-scaled)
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

# Tree ensemble and Bayesian stacking parameters
_TREE_MIN_OBS = 6
_TREE_MAX_DEPTH = 6
_TREE_MAX_MTRY = 24
_STACK_PRIOR_BETA = 1.5
_STACK_MAX_W = 0.95
_STACK_SKIP_W = 0.02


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
    """Stall-responsive cyclic target margin xi (in units of prior signal std)."""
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


def _gp_loo_loglik(models, weights, y):
    """Exact Ordinary Kriging LOO log predictive density of the BMA-GP mixture."""
    k = y.shape[0]
    n_models = len(models)
    log_p_mat = np.empty((n_models, k), dtype=np.float64)
    log_w = np.log(weights)
    for idx, m in enumerate(models):
        p_diag = np.diag(m["K_inv"]) - (m["w1"] * m["w1"]) / m["denom"]
        p_diag = np.maximum(p_diag, 1e-12)
        mu_loo = y - m["alpha"] / p_diag
        var_loo = np.maximum(m["sf2"] / p_diag, 1e-6)
        err = y - mu_loo
        log_p_mat[idx] = log_w[idx] - 0.5 * (
            np.log(2.0 * math.pi * var_loo) + (err * err) / var_loo
        )
    mx = np.max(log_p_mat, axis=0)
    return mx + np.log(np.sum(np.exp(log_p_mat - mx[None, :]), axis=0))


def _build_tree(X_sub, y_sub, m_try, max_depth, rng):
    """Fit one gap-randomized regression tree on (X_sub, y_sub)."""
    n_sub = X_sub.shape[0]
    feat = []
    thresh = []
    left = []
    right = []
    val = []
    lvar = []

    def build_node(idx, depth):
        nid = len(feat)
        feat.append(-1)
        thresh.append(0.0)
        left.append(-1)
        right.append(-1)

        y_node = y_sub[idx]
        mean_v = float(np.mean(y_node))
        var_v = float(np.var(y_node))
        val.append(mean_v)
        lvar.append(var_v)

        n_node = idx.size
        if n_node <= 1 or depth >= max_depth or var_v <= 1e-12:
            return nid

        X_node = X_sub[idx]
        non_const = np.flatnonzero(
            (np.max(X_node, axis=0) - np.min(X_node, axis=0)) > 1e-12
        )
        if non_const.size == 0:
            return nid

        if non_const.size <= m_try:
            cand_feats = non_const[rng.permutation(non_const.size)]
        else:
            cand_feats = rng.choice(non_const, size=m_try, replace=False)

        total_sum = float(np.sum(y_node))
        n_L = np.arange(1, n_node, dtype=np.float64)
        n_R = n_node - n_L

        best_score = -np.inf
        best_f = -1
        best_lo = 0.0
        best_hi = 0.0

        for f in cand_feats:
            col = X_node[:, f]
            order = np.argsort(col, kind="mergesort")
            col_s = col[order]
            valid = (col_s[1:] - col_s[:-1]) > 1e-12
            if not np.any(valid):
                continue
            csum = np.cumsum(y_node[order])
            sum_L = csum[:-1]
            sum_R = total_sum - sum_L
            scores = (sum_L * sum_L) / n_L + (sum_R * sum_R) / n_R
            scores = np.where(valid, scores, -np.inf)
            p = int(np.argmax(scores))
            sc = float(scores[p])
            if sc > best_score + 1e-12:
                best_score = sc
                best_f = int(f)
                best_lo = float(col_s[p])
                best_hi = float(col_s[p + 1])

        if best_f < 0:
            return nid

        # Sample threshold uniformly inside the winning gap for smooth gap uncertainty
        u = 0.02 + 0.96 * float(rng.random())
        t = best_lo + u * (best_hi - best_lo)
        col_best = X_node[:, best_f]
        go_left = col_best <= t
        n_left = int(np.sum(go_left))
        if n_left == 0 or n_left == n_node:
            t = 0.5 * (best_lo + best_hi)
            go_left = col_best <= t
            n_left = int(np.sum(go_left))
            if n_left == 0 or n_left == n_node:
                return nid

        feat[nid] = best_f
        thresh[nid] = t
        left[nid] = build_node(idx[go_left], depth + 1)
        right[nid] = build_node(idx[~go_left], depth + 1)
        return nid

    build_node(np.arange(n_sub, dtype=np.int32), 0)
    return (feat, thresh, left, right, val, lvar)


def _predict_tree_rows(X_rows, tree):
    """Predict leaf means and within-leaf variances for a small batch of rows."""
    feat, thresh, left, right, val, lvar = tree
    n = X_rows.shape[0]
    pm = np.empty(n, dtype=np.float64)
    pv = np.empty(n, dtype=np.float64)
    for i in range(n):
        nid = 0
        row = X_rows[i]
        while True:
            f = feat[nid]
            if f < 0:
                pm[i] = val[nid]
                pv[i] = lvar[nid]
                break
            nid = left[nid] if row[f] <= thresh[nid] else right[nid]
    return pm, pv


def _fit_tree_ensemble(Xo, y, m_pending, rng):
    """Fit gap-randomized forest with balanced OOB CV and calibrated uncertainty."""
    k, d = Xo.shape
    if k < _TREE_MIN_OBS:
        return None

    m_try = min(max(1, int(math.ceil(0.75 * d))), _TREE_MAX_MTRY)
    target_trees = 50 if (d > 40 or m_pending > 15000) else 80

    if k < 10:
        n_folds = k
        n_repeats = max(2, target_trees // k)
    else:
        n_folds = 5
        n_repeats = max(2, target_trees // n_folds)

    trees = []
    oob_preds = np.empty((k, n_repeats), dtype=np.float64)
    oob_lvars = np.empty((k, n_repeats), dtype=np.float64)

    for rep in range(n_repeats):
        perm = rng.permutation(k)
        folds = np.array_split(perm, n_folds)
        for oob_idx in folds:
            if oob_idx.size == 0:
                continue
            in_mask = np.ones(k, dtype=bool)
            in_mask[oob_idx] = False
            in_idx = np.flatnonzero(in_mask)
            tree = _build_tree(Xo[in_idx], y[in_idx], m_try, _TREE_MAX_DEPTH, rng)
            trees.append(tree)
            pm, pv = _predict_tree_rows(Xo[oob_idx], tree)
            oob_preds[oob_idx, rep] = pm
            oob_lvars[oob_idx, rep] = pv

    mu_oob = np.mean(oob_preds, axis=1)
    var_oob = np.var(oob_preds, axis=1, ddof=1)
    lvar_oob = np.mean(oob_lvars, axis=1)
    err2 = (y - mu_oob) ** 2

    # Calibrate OOB predictive variance: v_i = c_scale * var_oob_i + lvar_oob_i + c_noise
    mu_log_n = math.log(0.05)
    inv_sig_n2 = 1.0 / (1.5 * 1.5)

    def cal_obj(params):
        ls = float(params[0])
        ln = float(params[1])
        cs = math.exp(ls)
        cn = math.exp(ln)
        v = cs * var_oob + lvar_oob + cn
        val_nll = (
            0.5 * float(np.sum(np.log(2.0 * math.pi * v) + err2 / v))
            + 0.5 * ls * ls
            + 0.5 * (ln - mu_log_n) * (ln - mu_log_n) * inv_sig_n2
        )
        gv = 0.5 * (1.0 / v - err2 / (v * v))
        g_ls = cs * float(np.dot(gv, var_oob)) + ls
        g_ln = cn * float(np.sum(gv)) + (ln - mu_log_n) * inv_sig_n2
        return val_nll, np.array([g_ls, g_ln], dtype=np.float64)

    x0 = np.array([0.0, mu_log_n], dtype=np.float64)
    bounds = [(math.log(0.25), math.log(16.0)), (math.log(5e-3), math.log(2.0))]
    c_scale = 1.0
    c_noise = 0.05
    try:
        res = minimize(
            cal_obj,
            x0,
            method="L-BFGS-B",
            jac=True,
            bounds=bounds,
            options={"maxiter": 25, "ftol": 1e-7},
        )
        if np.all(np.isfinite(res.x)):
            c_scale = math.exp(float(res.x[0]))
            c_noise = math.exp(float(res.x[1]))
    except Exception:
        pass

    v_oob_cal = c_scale * var_oob + lvar_oob + c_noise
    log_p_oob = -0.5 * (np.log(2.0 * math.pi * v_oob_cal) + err2 / v_oob_cal)

    # Noise-consistent denoised incumbent (protects isolated boundary peaks)
    v_ep = c_scale * var_oob
    v_sig = np.maximum(v_ep, max(1.0 - c_noise, 0.05))
    v_al = lvar_oob + c_noise
    f_hat = (v_sig * y + v_al * mu_oob) / (v_sig + v_al)
    f_best = float(np.max(f_hat))

    return {
        "trees": trees,
        "c_scale": c_scale,
        "log_p_oob": log_p_oob,
        "f_best": f_best,
    }


def _predict_forest(Xc, trees):
    """Vectorized chunked prediction of forest mean and between-tree variance."""
    c = Xc.shape[0]
    Xc_T = np.ascontiguousarray(Xc.T)
    all_idx = np.arange(c, dtype=np.int32)
    pred_m = np.empty(c, dtype=np.float64)
    mean_m = np.zeros(c, dtype=np.float64)
    m2 = np.zeros(c, dtype=np.float64)

    for t_idx, (feat, thresh, left, right, val, _lvar) in enumerate(trees, 1):
        stack = [(0, all_idx)]
        while stack:
            nid, idx = stack.pop()
            f = feat[nid]
            if f < 0:
                pred_m[idx] = val[nid]
            else:
                go_left = Xc_T[f][idx] <= thresh[nid]
                idx_l = idx[go_left]
                if idx_l.size > 0:
                    stack.append((left[nid], idx_l))
                idx_r = idx[~go_left]
                if idx_r.size > 0:
                    stack.append((right[nid], idx_r))
        delta = pred_m - mean_m
        mean_m += delta / t_idx
        m2 += delta * (pred_m - mean_m)

    var_between = np.maximum(m2 / max(len(trees) - 1, 1), 0.0)
    return mean_m, var_between


def _stacking_weight(log_p_gp, log_p_tree):
    """Solve 1D concave Bayesian stacking for forest weight w_tree in [0, 0.95]."""
    m = np.maximum(log_p_gp, log_p_tree)
    a = np.exp(np.maximum(log_p_gp - m, -50.0))
    b = np.exp(np.maximum(log_p_tree - m, -50.0))
    diff = b - a

    def grad(w):
        denom = np.maximum((1.0 - w) * a + w * b, 1e-300)
        return float(np.sum(diff / denom)) - _STACK_PRIOR_BETA / (1.0 - w)

    if grad(0.0) <= 0.0:
        return 0.0
    if grad(_STACK_MAX_W) >= 0.0:
        return _STACK_MAX_W

    lo = 0.0
    hi = _STACK_MAX_W
    for _ in range(28):
        mid = 0.5 * (lo + hi)
        if grad(mid) > 0.0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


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


def _score_chunk(Xo, Xc, models, log_weights, xi, tree_state, w_tree):
    """Compute LOO-stacked BMA-GP + Forest Log Expected Improvement for a chunk."""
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
    log_ei_gp = mx + np.log(np.sum(np.exp(log_terms - mx[None, :]), axis=0))

    if tree_state is None or w_tree < _STACK_SKIP_W:
        return log_ei_gp

    mu_t, var_b = _predict_forest(Xc, tree_state["trees"])
    sigma_t = np.sqrt(np.maximum(tree_state["c_scale"] * var_b, 1e-12))
    tau_t = tree_state["f_best"] + xi
    log_ei_t = _log_ei(mu_t, sigma_t, tau_t)

    a = math.log(1.0 - w_tree) + log_ei_gp
    b = math.log(w_tree) + log_ei_t
    m_ab = np.maximum(a, b)
    return m_ab + np.log(np.exp(a - m_ab) + np.exp(b - m_ab))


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

    tree_state = _fit_tree_ensemble(Xo_p, y_std, m, rng)
    w_tree = 0.0
    if tree_state is not None:
        log_p_gp = _gp_loo_loglik(models, weights, y_std)
        log_p_tree = tree_state["log_p_oob"]
        if np.all(np.isfinite(log_p_gp)) and np.all(np.isfinite(log_p_tree)):
            w_tree = _stacking_weight(log_p_gp, log_p_tree)

    xi = _exploration_margin(y)
    log_weights = np.log(weights)

    best_idx = 0
    best_val = -np.inf
    for start in range(0, m, _CHUNK_SIZE):
        end = min(start + _CHUNK_SIZE, m)
        scores = _score_chunk(
            Xo_p, Xp_p[start:end], models, log_weights, xi, tree_state, w_tree
        )
        scores = np.where(np.isfinite(scores), scores, -1e300)
        scores = scores + 1e-12 * rng.random(end - start)
        local_idx = int(np.argmax(scores))
        local_val = float(scores[local_idx])
        if local_val > best_val:
            best_val = local_val
            best_idx = start + local_idx

    return int(best_idx)
