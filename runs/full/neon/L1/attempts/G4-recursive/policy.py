"""Generation 4 search policy: Pool-Unwarped Relevance-Weighted Additive+Interaction ARD Matern-5/2 GP.

Builds on G3's pool-invariant shifted-log input unwarping, regularized REML ARD Matern-5/2
GP + Ordinary Kriging posterior, and stall-adaptive observed-incumbent LogEI by resolving
the pure product kernel's inability to generalize 1D marginal structure across distant
values of other dimensions:
  - Relevance-weighted Additive + Interaction Matern-5/2 kernel:
        K(x, x') = (1 - lam) * K_prod(x, x'; l) + lam * sum_j w_j(l) * k_1D(|x_j - x'_j| / l_j)
    where w_j(l) = g(l_j) / sum_m g(l_m) and g(l_j) = 1 - k_1D(1 / l_j) smoothly zeros
    out irrelevant dimensions (large l_j) without diluting additive signal variance in
    higher dimensions or letting noisy sharp dimensions drown out smooth main effects.
  - Shares the ARD lengthscales l with only one extra scalar mixing parameter logit(lam)
    fit jointly by regularized REML with exact analytical gradients across interaction-
    focused, balanced, and additive-focused starts. Pure product G3 is recovered cleanly
    as lam -> 0 on tightly coupled landscapes, while main effects (plateaus, bad slices,
    monotonic trends) generalize immediately across unobserved coordinate combinations.
"""
import math
import numpy as np
from scipy.linalg import LinAlgError, cho_factor, cho_solve, solve_triangular
from scipy.optimize import minimize
from scipy.special import erfcx, ndtr

_SQRT5 = math.sqrt(5.0)
_INV_SQRT2 = 1.0 / math.sqrt(2.0)
_INV_SQRT2PI = 1.0 / math.sqrt(2.0 * math.pi)
_LOG_2PI = math.log(2.0 * math.pi)
_CHUNK_SIZE = 4096
_BASE_LOG10_EPS = np.linspace(-15.0, 0.5, 32)


def _argmax_tiebreak(scores, rng):
    finite = np.isfinite(scores)
    if not np.any(finite):
        return int(rng.integers(len(scores)))
    max_val = float(np.max(scores[finite]))
    tol = 1e-12 * max(1.0, abs(max_val))
    best = np.flatnonzero(finite & (scores >= max_val - tol))
    if len(best) == 1:
        return int(best[0])
    return int(rng.choice(best))


def _maximin_index(Xo, Xp, rng):
    m = Xp.shape[0]
    Xo_sq = np.sum(Xo * Xo, axis=1)
    min_d2 = np.empty(m, dtype=np.float64)
    for start in range(0, m, _CHUNK_SIZE):
        end = min(start + _CHUNK_SIZE, m)
        Xc = Xp[start:end]
        d2 = np.sum(Xc * Xc, axis=1)[:, None] + Xo_sq[None, :] - 2.0 * (Xc @ Xo.T)
        min_d2[start:end] = np.min(np.maximum(d2, 0.0), axis=1)
    return _argmax_tiebreak(min_d2, rng)


def _warp_features(Xo, Xp):
    """Filter constant columns and unwarp boundary-compressed columns from the pool.

    Uses only the permutation-invariant multiset X_all = Xo U Xp so transformed
    coordinates are identical across all trials of an episode. Returns (None, None)
    if all columns are constant.
    """
    k = Xo.shape[0]
    lo = np.minimum(Xo.min(axis=0), Xp.min(axis=0))
    hi = np.maximum(Xo.max(axis=0), Xp.max(axis=0))
    span = hi - lo
    active = span > 1e-12
    if not np.any(active):
        return None, None

    Xo_a = (Xo[:, active] - lo[active]) / span[active]
    Xp_a = (Xp[:, active] - lo[active]) / span[active]
    np.clip(Xo_a, 0.0, 1.0, out=Xo_a)
    np.clip(Xp_a, 0.0, 1.0, out=Xp_a)

    d_act = Xo_a.shape[1]
    n_tot = float(k + Xp_a.shape[0])

    for j in range(d_act):
        xo_j = Xo_a[:, j]
        xp_j = Xp_a[:, j]
        all_j = np.concatenate((xo_j, xp_j))

        # Fast-skip binary {0, 1} columns.
        if not np.any((all_j > 1e-12) & (all_j < 1.0 - 1e-12)):
            continue

        u = np.unique(all_j)
        m_u = u.size
        if m_u < 3:
            continue

        if m_u > 256:
            idx = np.round(np.linspace(0, m_u - 1, 256)).astype(np.int64)
            u_eval = u[idx]
        else:
            u_eval = u

        p = np.linspace(0.0, 1.0, u_eval.size)
        diff = u_eval - p
        raw_err = float(np.sqrt(np.mean(diff * diff)))
        min_raw_err = max(0.12, 0.35 / math.sqrt(float(m_u)))
        if raw_err < min_raw_err:
            continue

        mean_diff = float(np.mean(diff))
        if abs(mean_diff) < 1e-12:
            continue

        right_skew = mean_diff < 0.0
        if right_skew:
            # Guard against a large inactive sentinel mass at 1.0.
            if m_u >= 10 and (np.count_nonzero(all_j >= 1.0 - 1e-12) / n_tot) >= 0.20:
                continue
            z = u_eval
        else:
            # Guard against a large inactive sentinel mass at 0.0 (conditional feature).
            if m_u >= 10 and (np.count_nonzero(all_j <= 1e-12) / n_tot) >= 0.20:
                continue
            z = 1.0 - u_eval[::-1]

        log10_grid = _BASE_LOG10_EPS
        med = float(np.median(z))
        if 0.0 < med < 0.49:
            eps_med = (med * med) / (1.0 - 2.0 * med)
            if 1e-15 <= eps_med <= 10.0:
                log10_grid = np.append(_BASE_LOG10_EPS, math.log10(eps_med))

        eps_grid = np.power(10.0, log10_grid)
        warped = np.log1p(z[None, :] / eps_grid[:, None]) / np.log1p(1.0 / eps_grid[:, None])
        errs = np.sqrt(np.mean((warped - p[None, :]) ** 2, axis=1))
        best_log10 = float(log10_grid[int(np.argmin(errs))])

        fine_log10 = np.linspace(max(-15.5, best_log10 - 0.5), min(1.0, best_log10 + 0.5), 21)
        fine_eps = np.power(10.0, fine_log10)
        warped_f = np.log1p(z[None, :] / fine_eps[:, None]) / np.log1p(1.0 / fine_eps[:, None])
        errs_f = np.sqrt(np.mean((warped_f - p[None, :]) ** 2, axis=1))
        fine_idx = int(np.argmin(errs_f))
        best_err = float(errs_f[fine_idx])
        best_eps = float(fine_eps[fine_idx])

        if not np.isfinite(best_err) or best_err > 0.60 * raw_err:
            continue

        denom = math.log1p(1.0 / best_eps)
        if denom <= 1e-12:
            continue

        if right_skew:
            Xo_a[:, j] = np.clip(np.log1p(xo_j / best_eps) / denom, 0.0, 1.0)
            Xp_a[:, j] = np.clip(np.log1p(xp_j / best_eps) / denom, 0.0, 1.0)
        else:
            Xo_a[:, j] = np.clip(1.0 - np.log1p((1.0 - xo_j) / best_eps) / denom, 0.0, 1.0)
            Xp_a[:, j] = np.clip(1.0 - np.log1p((1.0 - xp_j) / best_eps) / denom, 0.0, 1.0)

    return Xo_a, Xp_a


def _transform_targets(y):
    """C1-smooth lower-tail log-compression followed by standardization.

    Returns None when all observed targets are effectively tied.
    """
    y_max = float(np.max(y))
    y_min = float(np.min(y))
    y_range = y_max - y_min
    if y_range <= 1e-12 * max(1.0, abs(y_max), abs(y_min)):
        return None

    y_med = float(np.median(y))
    if y_max - y_med > 1e-9 * y_range:
        anchor = y_med
        scale = y_max - y_med
    else:
        y_q25 = float(np.quantile(y, 0.25))
        if y_max - y_q25 > 1e-9 * y_range:
            anchor = y_q25
            scale = y_max - y_q25
        else:
            anchor = y_min
            scale = y_range

    thresh = anchor - scale
    excess = np.maximum(0.0, (thresh - y) / scale)
    y_t = np.where(y >= thresh, y, thresh - scale * np.log1p(excess))

    std = float(np.std(y_t))
    if std <= 1e-12:
        return None
    return (y_t - float(np.mean(y_t))) / std


def _stall_count(y_norm, n_init=5):
    """Count consecutive post-init trials without a strict incumbent improvement."""
    k = y_norm.shape[0]
    start = min(n_init, k)
    if start <= 0:
        return 0
    best = float(np.max(y_norm[:start]))
    stall = 0
    for i in range(start, k):
        val = float(y_norm[i])
        if val > best + 1e-9:
            best = val
            stall = 0
        else:
            stall += 1
    return stall


def _exploration_alpha(stall):
    """Cyclic stall-adaptive exploration margin in units of predictive std scale.

    Stays greedy (0.0) during active progress (stall < 2) and on every third stalled
    trial to preserve local refinement, while pulsing medium and broad global jumps
    to escape plateaus and exhausted local basins.
    """
    if stall < 2:
        return 0.0
    step = stall - 2
    phase = step % 3
    cycle = step // 3
    if phase == 0:
        return min(0.35 + 0.15 * cycle, 1.0)
    if phase == 1:
        return min(1.0 + 0.5 * cycle, 2.5)
    return 0.0


def _additive_weights(inv_l):
    """Smooth ARD relevance weights w_j proportional to 1 - k_1D(1 / l_j)."""
    b = _SQRT5 * inv_l
    exp_b = np.exp(-b)
    b2 = b * b
    g = np.where(
        b < 1e-3,
        (b2 / 6.0) * (1.0 - 0.25 * b2),
        1.0 - (1.0 + b + b2 / 3.0) * exp_b,
    )
    g = np.maximum(g, 0.0)
    S = float(np.sum(g))
    if S <= 1e-15:
        d = inv_l.shape[0]
        w = np.full(d, 1.0 / float(d), dtype=np.float64)
        dg_dlogl = np.zeros(d, dtype=np.float64)
        return b, g, w, 1.0, dg_dlogl
    w = g / S
    dg_dlogl = -(1.0 / 3.0) * b2 * (1.0 + b) * exp_b
    return b, g, w, S, dg_dlogl


def _fit_gp(Xo, y, use_add=True):
    """Fit Additive+Interaction ARD Matern-5/2 GP via regularized REML."""
    k, d = Xo.shape
    use_add = bool(use_add and d >= 2)
    diff = np.abs(Xo[:, None, :] - Xo[None, :, :])
    diff2 = diff * diff
    eye_k = np.eye(k, dtype=np.float64)

    sqrt_d = math.sqrt(float(d))
    log_l0 = math.log(0.5 * sqrt_d)
    log_l_lo = math.log(0.01)
    log_l_hi = math.log(25.0 * sqrt_d)
    sigma_l2 = 1.25 * 1.25

    log_eta0 = math.log(1e-3)
    log_eta_lo = math.log(1e-6)
    log_eta_hi = math.log(2.0)
    sigma_eta2 = 2.0 * 2.0

    z_lam0 = -0.5
    z_lam_lo = -5.0
    z_lam_hi = 5.0
    sigma_lam2 = 2.0 * 2.0

    bounds = [(log_l_lo, log_l_hi)] * d + [(log_eta_lo, log_eta_hi)]
    if use_add:
        bounds.append((z_lam_lo, z_lam_hi))
    n_params = d + 2 if use_add else d + 1
    dof = float(k - 1)

    def nll_and_grad(theta):
        log_l = theta[:d]
        log_eta = float(theta[d])
        inv_l = np.exp(-log_l)
        inv_l2 = inv_l * inv_l
        eta = math.exp(log_eta)

        r2 = np.tensordot(diff2, inv_l2, axes=([2], [0]))
        np.maximum(r2, 0.0, out=r2)
        a = _SQRT5 * np.sqrt(r2)
        exp_a = np.exp(-a)
        K_prod = (1.0 + a + (a * a) / 3.0) * exp_a

        if use_add:
            z_lam = float(theta[d + 1])
            lam = 1.0 / (1.0 + math.exp(-z_lam))
            b, _, w, S, dg_dlogl = _additive_weights(inv_l)
            a_1d = diff * b[None, None, :]
            exp_a_1d = np.exp(-a_1d)
            K_1d = (1.0 + a_1d + (a_1d * a_1d) / 3.0) * exp_a_1d
            K_add = np.tensordot(K_1d, w, axes=([2], [0]))
            C = (1.0 - lam) * K_prod + lam * K_add
        else:
            C = K_prod.copy()

        C.flat[:: k + 1] += eta

        try:
            L, lower = cho_factor(C, lower=True, check_finite=False)
        except LinAlgError:
            return 1e12, np.zeros(n_params, dtype=np.float64)

        diag_L = np.diag(L)
        if np.any(diag_L <= 0.0):
            return 1e12, np.zeros(n_params, dtype=np.float64)

        C_inv = cho_solve((L, lower), eye_k, check_finite=False)
        v1 = C_inv.sum(axis=1)
        s1 = float(v1.sum())
        if s1 <= 1e-12:
            return 1e12, np.zeros(n_params, dtype=np.float64)

        vy = C_inv @ y
        mu_hat = float(vy.sum()) / s1
        resid = y - mu_hat
        alpha = vy - mu_hat * v1
        q = float(resid @ alpha)
        if q <= 1e-12:
            return 1e12, np.zeros(n_params, dtype=np.float64)

        sigma_f2 = q / dof
        logdet = 2.0 * float(np.sum(np.log(diag_L)))

        dl = log_l - log_l0
        deta = log_eta - log_eta0
        nll = (
            0.5 * logdet
            + 0.5 * math.log(s1)
            + 0.5 * dof * math.log(sigma_f2)
            + 0.5 * float(np.sum(dl * dl)) / sigma_l2
            + 0.5 * (deta * deta) / sigma_eta2
        )
        if use_add:
            dz = z_lam - z_lam0
            nll += 0.5 * (dz * dz) / sigma_lam2

        W = 0.5 * (C_inv - np.outer(v1, v1) / s1 - np.outer(alpha, alpha) / sigma_f2)
        G_prod = W * ((5.0 / 3.0) * (1.0 + a) * exp_a)
        grad_prod_l = np.tensordot(G_prod, diff2, axes=([0, 1], [0, 1])) * inv_l2

        grad = np.empty(n_params, dtype=np.float64)
        if use_add:
            t_vec = np.tensordot(W, K_1d, axes=([0, 1], [0, 1]))
            t_add = float(w @ t_vec)
            t_prod = float(np.sum(W * K_prod))
            dK_1d = ((5.0 / 3.0) * (1.0 + a_1d) * exp_a_1d) * diff2
            grad_add_k = np.tensordot(W, dK_1d, axes=([0, 1], [0, 1])) * inv_l2
            grad_add_l = w * grad_add_k + (dg_dlogl / S) * (t_vec - t_add)
            grad[:d] = (1.0 - lam) * grad_prod_l + lam * grad_add_l + dl / sigma_l2
            grad[d] = eta * float(np.trace(W)) + deta / sigma_eta2
            grad[d + 1] = lam * (1.0 - lam) * (t_add - t_prod) + dz / sigma_lam2
        else:
            grad[:d] = grad_prod_l + dl / sigma_l2
            grad[d] = eta * float(np.trace(W)) + deta / sigma_eta2

        return float(nll), grad

    start1 = np.empty(n_params, dtype=np.float64)
    start1[:d] = np.clip(math.log(0.35 * sqrt_d), log_l_lo, log_l_hi)
    start1[d] = math.log(1e-4)
    if use_add:
        start1[d + 1] = -2.0

    start2 = np.empty(n_params, dtype=np.float64)
    start2[:d] = np.clip(log_l0, log_l_lo, log_l_hi)
    start2[d] = math.log(1e-2)
    if use_add:
        start2[d + 1] = 0.0

    col_mean = Xo.mean(axis=0)
    col_std = Xo.std(axis=0)
    corr = np.zeros(d, dtype=np.float64)
    nz = col_std > 1e-12
    if np.any(nz):
        corr[nz] = np.abs(((Xo[:, nz] - col_mean[nz]) / col_std[nz]).T @ y) / float(k)
    start3 = np.empty(n_params, dtype=np.float64)
    start3[:d] = log_l0
    if np.any(nz):
        start3[:d][nz] = np.clip(log_l0 + 0.75 * (0.35 - corr[nz]), log_l_lo, log_l_hi)
    start3[d] = math.log(1e-3)
    if use_add:
        start3[d + 1] = 1.0

    if d <= 40:
        starts = (start1, start2, start3)
        maxiter = 50
    elif d <= 100:
        starts = (start1, start3)
        maxiter = 35
    else:
        starts = (start2,)
        maxiter = 25

    best_theta = start2.copy()
    best_val, _ = nll_and_grad(best_theta)

    for x0 in starts:
        try:
            res = minimize(
                nll_and_grad,
                x0,
                method="L-BFGS-B",
                jac=True,
                bounds=bounds,
                options={"maxiter": maxiter, "ftol": 1e-7},
            )
            if np.isfinite(res.fun) and res.fun < best_val and np.all(np.isfinite(res.x)):
                best_val = float(res.fun)
                best_theta = res.x.copy()
        except Exception:
            continue

    lengthscales = np.exp(best_theta[:d])
    eta = math.exp(float(best_theta[d]))
    inv_l = 1.0 / lengthscales
    inv_l2 = inv_l * inv_l

    r2 = np.tensordot(diff2, inv_l2, axes=([2], [0]))
    np.maximum(r2, 0.0, out=r2)
    a = _SQRT5 * np.sqrt(r2)
    K_prod = (1.0 + a + (a * a) / 3.0) * np.exp(-a)

    if use_add:
        z_lam = float(best_theta[d + 1])
        lam = 1.0 / (1.0 + math.exp(-z_lam))
        b, g_add, w_add, _, _ = _additive_weights(inv_l)
        a_1d = diff * b[None, None, :]
        K_1d = (1.0 + a_1d + (a_1d * a_1d) / 3.0) * np.exp(-a_1d)
        K_add = np.tensordot(K_1d, w_add, axes=([2], [0]))
        R = (1.0 - lam) * K_prod + lam * K_add
    else:
        lam = 0.0
        g_add = None
        w_add = None
        R = K_prod

    L = None
    lower = True
    for jitter in (0.0, 1e-6, 1e-4, 1e-2):
        C = R.copy()
        C.flat[:: k + 1] += eta + jitter
        try:
            L, lower = cho_factor(C, lower=True, check_finite=False)
            break
        except LinAlgError:
            continue

    if L is None:
        return None

    ones = np.ones(k, dtype=np.float64)
    v1 = cho_solve((L, lower), ones, check_finite=False)
    s1 = float(v1.sum())
    if s1 <= 1e-12:
        return None

    vy = cho_solve((L, lower), y, check_finite=False)
    mu_hat = float(vy.sum()) / s1
    resid = y - mu_hat
    alpha = vy - mu_hat * v1
    sigma_f2 = max(float(resid @ alpha) / dof, 1e-8)

    return lengthscales, lam, g_add, w_add, L, v1, s1, mu_hat, alpha, sigma_f2


def _log_ei(mu, std, target):
    """Numerically exact log Expected Improvement without underflow."""
    out = np.full(mu.shape, -np.inf, dtype=np.float64)
    pos = std > 1e-12
    if np.any(~pos):
        diff = mu[~pos] - target
        imp = diff > 0.0
        if np.any(imp):
            out[np.flatnonzero(~pos)[imp]] = np.log(diff[imp])
    if not np.any(pos):
        return out

    s = std[pos]
    z = (mu[pos] - target) / s
    log_h = np.empty_like(z)

    m1 = z > -1.0
    if np.any(m1):
        z1 = z[m1]
        h1 = z1 * ndtr(z1) + _INV_SQRT2PI * np.exp(-0.5 * z1 * z1)
        log_h[m1] = np.log(np.maximum(h1, 1e-300))

    m2 = (~m1) & (z >= -25.0)
    if np.any(m2):
        z2 = z[m2]
        u = -z2 * _INV_SQRT2
        bracket = _INV_SQRT2PI - u * _INV_SQRT2 * erfcx(u)
        log_h[m2] = -0.5 * z2 * z2 + np.log(np.maximum(bracket, 1e-300))

    m3 = z < -25.0
    if np.any(m3):
        z3 = z[m3]
        inv_z2 = 1.0 / (z3 * z3)
        log_h[m3] = (
            -0.5 * z3 * z3
            - 0.5 * _LOG_2PI
            - 2.0 * np.log(-z3)
            + np.log(1.0 - 3.0 * inv_z2 + 15.0 * inv_z2 * inv_z2)
        )

    out[pos] = np.log(s) + log_h
    return out


def suggest(X_observed, y_observed, X_pending, seed):
    rng = np.random.default_rng(seed)

    Xp = np.asarray(X_pending, dtype=np.float64)
    if Xp.ndim == 1:
        Xp = Xp[:, None]
    m = Xp.shape[0]
    if m <= 1:
        return 0

    Xo = np.asarray(X_observed, dtype=np.float64)
    if Xo.ndim == 1:
        Xo = Xo[:, None]
    y = np.asarray(y_observed, dtype=np.float64).ravel()
    k = Xo.shape[0]
    if k < 2:
        return int(rng.integers(m))

    if not np.all(np.isfinite(Xo)):
        Xo = np.nan_to_num(Xo, nan=0.5, posinf=1.0, neginf=0.0)
    if not np.all(np.isfinite(Xp)):
        Xp = np.nan_to_num(Xp, nan=0.5, posinf=1.0, neginf=0.0)

    Xo, Xp = _warp_features(Xo, Xp)
    if Xo is None:
        return int(rng.integers(m))

    if not np.all(np.isfinite(y)):
        fin = np.isfinite(y)
        if not np.any(fin):
            return _maximin_index(Xo, Xp, rng)
        y_fin = y[fin]
        fill = float(np.min(y_fin)) - max(1.0, float(np.ptp(y_fin)))
        y = np.where(fin, y, fill)

    y_norm = _transform_targets(y)
    if y_norm is None:
        return _maximin_index(Xo, Xp, rng)

    d_act = Xo.shape[1]
    use_add = (2 <= d_act <= 64) and (d_act * (k + m) <= 1_500_000)

    gp = _fit_gp(Xo, y_norm, use_add=use_add)
    if gp is None:
        return _maximin_index(Xo, Xp, rng)

    lengthscales, lam, g_add, w_add, L, v1, s1, mu_hat, alpha, sigma_f2 = gp

    add_dims = []
    const_add = 0.0
    if lam > 0.0 and w_add is not None:
        for j in range(d_act):
            wj = float(w_add[j])
            if wj <= 0.0:
                continue
            if float(g_add[j]) < 1e-5:
                const_add += wj
            else:
                add_dims.append((j, wj))

    Uo = Xo / lengthscales
    Uo_sq = np.sum(Uo * Uo, axis=1)

    means = np.empty(m, dtype=np.float64)
    stds = np.empty(m, dtype=np.float64)

    for start in range(0, m, _CHUNK_SIZE):
        end = min(start + _CHUNK_SIZE, m)
        Up = Xp[start:end] / lengthscales
        d2 = np.sum(Up * Up, axis=1)[:, None] + Uo_sq[None, :] - 2.0 * (Up @ Uo.T)
        np.maximum(d2, 0.0, out=d2)
        a = _SQRT5 * np.sqrt(d2)
        K_po = (1.0 + a + (a * a) / 3.0) * np.exp(-a)

        if lam > 0.0 and w_add is not None:
            K_add_po = np.full(K_po.shape, const_add, dtype=np.float64)
            for j, wj in add_dims:
                aj = _SQRT5 * np.abs(Up[:, j : j + 1] - Uo[None, :, j])
                K_add_po += wj * ((1.0 + aj + (aj * aj) / 3.0) * np.exp(-aj))
            K_po = (1.0 - lam) * K_po + lam * K_add_po

        mu_p = mu_hat + K_po @ alpha
        V = solve_triangular(L, K_po.T, lower=True, check_finite=False)
        c_inv_c = np.sum(V * V, axis=0)
        u = 1.0 - (K_po @ v1)
        var_p = sigma_f2 * np.maximum(1.0 - c_inv_c + (u * u) / s1, 0.0)

        means[start:end] = mu_p
        stds[start:end] = np.sqrt(var_p)

    y_best = float(np.max(y_norm))
    stall = _stall_count(y_norm)
    alpha_exp = _exploration_alpha(stall)

    xi = 0.0
    if alpha_exp > 0.0:
        finite_stds = stds[np.isfinite(stds)]
        if finite_stds.size > 0:
            s_scale = float(np.quantile(finite_stds, 0.75))
            if s_scale > 1e-12:
                xi = alpha_exp * s_scale

    target = y_best + xi
    scores = np.empty(m, dtype=np.float64)
    for start in range(0, m, _CHUNK_SIZE):
        end = min(start + _CHUNK_SIZE, m)
        scores[start:end] = _log_ei(means[start:end], stds[start:end], target)

    if np.any(np.isfinite(scores)):
        return _argmax_tiebreak(scores, rng)
    if np.any(np.isfinite(means)):
        return _argmax_tiebreak(means, rng)
    return _maximin_index(Xo, Xp, rng)
