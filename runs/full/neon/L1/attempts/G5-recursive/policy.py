"""Generation 4 search policy: Pool-Unwarped Sparse Bayesian ARD Matern-5/2 GP with Integrated LogEI.

Builds on G3's pool-invariant shifted-log input unwarping, C1 lower-tail target compression,
and regularized REML Ordinary Kriging ARD Matern-5/2 GP by replacing single-MAP tight-Gaussian
hyperparameter estimation with a heavy-tailed sparsity-aware Bayesian GP ensemble:
  - Heavy-tailed Student-t ARD lengthscale prior centered at 0.8 * sqrt(d) (up to 50 * sqrt(d)):
    removes the large quadratic penalty that forced irrelevant dimensions to stay short and
    blocked sharp active dimensions from taking narrow lengthscales in d >= 6 spaces.
  - Non-monotonic relevance warm start (combining linear correlation and top-subset feature
    concentration) plus multi-start L-BFGS-B to locate the global REML MAP across sharp,
    sparse, and noisy modes.
  - Exact slice sampling over the REML hyperparameter posterior (global coupled scale+noise,
    random-direction hit-and-run, noise-only, and single-coordinate ARD moves), integrated via
    exact logsumexp LogEI with per-sample scaled and bounded stall exploration margins.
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
    """Bounded cyclic stall-adaptive exploration margin in predictive-std units.

    Stays greedy (0.0) during active progress (stall < 2) and on every third stalled
    trial to preserve local refinement, while pulsing moderate and broad exploration
    margins capped before LogEI degenerates into blind max-variance corner selection.
    """
    if stall < 2:
        return 0.0
    step = stall - 2
    phase = step % 3
    cycle = step // 3
    if phase == 0:
        return min(0.30 + 0.15 * cycle, 0.80)
    if phase == 1:
        return min(0.80 + 0.25 * cycle, 1.35)
    return 0.0


def _slice_step_dir(theta, cur_nll, direction, nll_fn, lo, hi, width, rng):
    """Exact 1D slice sampling update along `direction` within box [lo, hi]."""
    pos = direction > 1e-12
    neg = direction < -1e-12
    t_min = -np.inf
    t_max = np.inf
    if np.any(pos):
        t_min = max(t_min, float(np.max((lo[pos] - theta[pos]) / direction[pos])))
        t_max = min(t_max, float(np.min((hi[pos] - theta[pos]) / direction[pos])))
    if np.any(neg):
        t_min = max(t_min, float(np.max((hi[neg] - theta[neg]) / direction[neg])))
        t_max = min(t_max, float(np.min((lo[neg] - theta[neg]) / direction[neg])))

    if not (t_min < t_max) or (t_max - t_min) <= 1e-12:
        return theta, cur_nll

    thresh = cur_nll + float(rng.exponential(1.0))
    w = min(width, t_max - t_min)
    u_off = w * float(rng.random())
    L = -u_off
    R = L + w

    j_steps = int(rng.integers(0, 4))
    k_steps = 3 - j_steps
    while j_steps > 0 and L > t_min:
        cand_L = np.clip(theta + L * direction, lo, hi)
        if nll_fn(cand_L) > thresh:
            break
        L -= w
        j_steps -= 1
    while k_steps > 0 and R < t_max:
        cand_R = np.clip(theta + R * direction, lo, hi)
        if nll_fn(cand_R) > thresh:
            break
        R += w
        k_steps -= 1

    L = max(t_min, L)
    R = min(t_max, R)

    for _ in range(12):
        t = L + (R - L) * float(rng.random())
        cand = np.clip(theta + t * direction, lo, hi)
        cand_nll = nll_fn(cand)
        if cand_nll <= thresh:
            return cand, cand_nll
        if t < 0.0:
            L = t
        else:
            R = t
        if (R - L) <= 1e-9:
            break

    return theta, cur_nll


def _build_gp_model(diff2_flat, k, y, rhs_1y, dof, theta):
    """Factorize an Ordinary Kriging ARD Matern-5/2 GP from hyperparameter vector theta."""
    d = theta.size - 1
    lengthscales = np.exp(theta[:d])
    eta = math.exp(float(theta[d]))

    inv_l2 = 1.0 / (lengthscales * lengthscales)
    r2 = (diff2_flat @ inv_l2).reshape(k, k)
    np.maximum(r2, 0.0, out=r2)
    a = _SQRT5 * np.sqrt(r2)
    R = (1.0 + a + (a * a) / 3.0) * np.exp(-a)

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

    sol = cho_solve((L, lower), rhs_1y, check_finite=False)
    v1 = sol[:, 0]
    vy = sol[:, 1]
    s1 = float(v1.sum())
    if s1 <= 1e-12:
        return None

    mu_hat = float(vy.sum()) / s1
    resid = y - mu_hat
    alpha = vy - mu_hat * v1
    sigma_f2 = max(float(resid @ alpha) / dof, 1e-8)

    return lengthscales, L, v1, s1, mu_hat, alpha, sigma_f2


def _fit_gp_ensemble(Xo, y, n_samples, rng):
    """Fit a heavy-tailed sparse ARD Matern-5/2 GP MAP and sample its REML posterior."""
    k, d = Xo.shape
    diff2 = (Xo[:, None, :] - Xo[None, :, :]) ** 2
    diff2_flat = diff2.reshape(k * k, d)
    eye_k = np.eye(k, dtype=np.float64)
    rhs_1y = np.column_stack((np.ones(k, dtype=np.float64), y))

    sqrt_d = math.sqrt(float(d))
    log_l0 = math.log(0.8 * sqrt_d)
    log_l_lo = math.log(0.01)
    log_l_hi = math.log(50.0 * sqrt_d)
    df_l = 4.0
    scale_l = 1.35
    df_s2_l = df_l * scale_l * scale_l
    inv_df_s2_l = 1.0 / df_s2_l

    log_eta0 = math.log(1e-3)
    log_eta_lo = math.log(1e-6)
    log_eta_hi = math.log(2.0)
    sigma_eta2 = 2.0 * 2.0

    bounds = [(log_l_lo, log_l_hi)] * d + [(log_eta_lo, log_eta_hi)]
    lo_vec = np.empty(d + 1, dtype=np.float64)
    hi_vec = np.empty(d + 1, dtype=np.float64)
    lo_vec[:d] = log_l_lo
    hi_vec[:d] = log_l_hi
    lo_vec[d] = log_eta_lo
    hi_vec[d] = log_eta_hi
    dof = float(k - 1)

    def nll_and_grad(theta):
        log_l = theta[:d]
        log_eta = float(theta[d])
        inv_l2 = np.exp(-2.0 * log_l)
        eta = math.exp(log_eta)

        r2 = (diff2_flat @ inv_l2).reshape(k, k)
        np.maximum(r2, 0.0, out=r2)
        a = _SQRT5 * np.sqrt(r2)
        exp_a = np.exp(-a)
        C = (1.0 + a + (a * a) / 3.0) * exp_a
        C.flat[:: k + 1] += eta

        try:
            L, lower = cho_factor(C, lower=True, check_finite=False)
        except LinAlgError:
            return 1e12, np.zeros(d + 1, dtype=np.float64)

        diag_L = np.diag(L)
        if np.any(diag_L <= 0.0):
            return 1e12, np.zeros(d + 1, dtype=np.float64)

        C_inv = cho_solve((L, lower), eye_k, check_finite=False)
        v1 = C_inv.sum(axis=1)
        s1 = float(v1.sum())
        if s1 <= 1e-12:
            return 1e12, np.zeros(d + 1, dtype=np.float64)

        vy = C_inv @ y
        mu_hat = float(vy.sum()) / s1
        resid = y - mu_hat
        alpha = vy - mu_hat * v1
        q = float(resid @ alpha)
        if q <= 1e-12:
            return 1e12, np.zeros(d + 1, dtype=np.float64)

        sigma_f2 = q / dof
        logdet = 2.0 * float(np.sum(np.log(diag_L)))

        dl = log_l - log_l0
        dl2 = dl * dl
        deta = log_eta - log_eta0
        nll = (
            0.5 * logdet
            + 0.5 * math.log(s1)
            + 0.5 * dof * math.log(sigma_f2)
            + 0.5 * (df_l + 1.0) * float(np.sum(np.log1p(dl2 * inv_df_s2_l)))
            + 0.5 * (deta * deta) / sigma_eta2
        )

        W = 0.5 * (C_inv - np.outer(v1, v1) / s1 - np.outer(alpha, alpha) / sigma_f2)
        G = W * ((5.0 / 3.0) * (1.0 + a) * exp_a)

        grad = np.empty(d + 1, dtype=np.float64)
        grad[:d] = (G.ravel() @ diff2_flat) * inv_l2 + ((df_l + 1.0) * dl) / (df_s2_l + dl2)
        grad[d] = eta * float(np.trace(W)) + deta / sigma_eta2
        return float(nll), grad

    def nll_only(theta):
        log_l = theta[:d]
        log_eta = float(theta[d])
        inv_l2 = np.exp(-2.0 * log_l)
        eta = math.exp(log_eta)

        r2 = (diff2_flat @ inv_l2).reshape(k, k)
        np.maximum(r2, 0.0, out=r2)
        a = _SQRT5 * np.sqrt(r2)
        C = (1.0 + a + (a * a) / 3.0) * np.exp(-a)
        C.flat[:: k + 1] += eta

        try:
            L, lower = cho_factor(C, lower=True, check_finite=False)
        except LinAlgError:
            return 1e12

        diag_L = np.diag(L)
        if np.any(diag_L <= 0.0):
            return 1e12

        sol = cho_solve((L, lower), rhs_1y, check_finite=False)
        v1 = sol[:, 0]
        vy = sol[:, 1]
        s1 = float(v1.sum())
        if s1 <= 1e-12:
            return 1e12

        mu_hat = float(vy.sum()) / s1
        resid = y - mu_hat
        alpha = vy - mu_hat * v1
        q = float(resid @ alpha)
        if q <= 1e-12:
            return 1e12

        sigma_f2 = q / dof
        logdet = 2.0 * float(np.sum(np.log(diag_L)))

        dl = log_l - log_l0
        deta = log_eta - log_eta0
        nll = (
            0.5 * logdet
            + 0.5 * math.log(s1)
            + 0.5 * dof * math.log(sigma_f2)
            + 0.5 * (df_l + 1.0) * float(np.sum(np.log1p((dl * dl) * inv_df_s2_l)))
            + 0.5 * (deta * deta) / sigma_eta2
        )
        if not math.isfinite(nll):
            return 1e12
        return float(nll)

    start1 = np.empty(d + 1, dtype=np.float64)
    start1[:d] = np.clip(math.log(0.35 * sqrt_d), log_l_lo, log_l_hi)
    start1[d] = math.log(1e-4)

    start2 = np.empty(d + 1, dtype=np.float64)
    start2[:d] = np.clip(log_l0, log_l_lo, log_l_hi)
    start2[d] = math.log(1e-2)

    col_mean = Xo.mean(axis=0)
    col_std = Xo.std(axis=0)
    rel = np.zeros(d, dtype=np.float64)
    nz = col_std > 1e-12
    if np.any(nz):
        abs_corr = np.abs(((Xo[:, nz] - col_mean[nz]) / col_std[nz]).T @ y) / float(k)
        abs_corr = np.clip(abs_corr, 0.0, 1.0)
        n_top = max(2, (k + 1) // 3)
        top_idx = np.argpartition(y, -n_top)[-n_top:]
        col_std_s = Xo[:, nz].std(axis=0, ddof=1)
        top_std_s = Xo[top_idx][:, nz].std(axis=0, ddof=1)
        conc = np.clip(1.0 - top_std_s / np.maximum(col_std_s, 1e-12), 0.0, 1.0)
        rel[nz] = np.maximum(abs_corr, 0.75 * conc)

    start3 = np.empty(d + 1, dtype=np.float64)
    start3[:d] = log_l0
    if np.any(nz):
        start3[:d][nz] = np.clip(log_l0 + 1.4 * (0.45 - rel[nz]), log_l_lo, log_l_hi)
    start3[d] = math.log(1e-3)

    start4 = np.empty(d + 1, dtype=np.float64)
    start4[:d] = np.clip(math.log(2.0 * sqrt_d), log_l_lo, log_l_hi)
    start4[d] = math.log(0.1)

    if d <= 40:
        starts = (start1, start2, start3, start4) if k >= 8 else (start1, start2, start3)
        maxiter = 40
    elif d <= 100:
        starts = (start1, start2, start3)
        maxiter = 30
    else:
        starts = (start2,)
        maxiter = 20

    best_theta = start2.copy()
    best_val = nll_only(best_theta)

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
                best_theta = np.clip(res.x.copy(), lo_vec, hi_vec)
        except Exception:
            continue

    thetas = [best_theta]

    if n_samples > 1 and math.isfinite(best_val) and best_val < 1e11:
        n_rem = n_samples - 1
        if n_rem >= 4:
            c1 = (n_rem + 1) // 2
            chain_counts = (c1, n_rem - c1)
        else:
            chain_counts = (n_rem,)

        dim = d + 1
        inv_sqrt_d = 1.0 / sqrt_d
        e_noise = np.zeros(dim, dtype=np.float64)
        e_noise[d] = 1.0
        n_coord = min(2, d)
        burn_sweeps = 3
        thin_sweeps = 2

        for count in chain_counts:
            cur_theta = best_theta.copy()
            cur_nll = best_val
            perm = rng.permutation(d)
            perm_pos = 0
            total_sweeps = burn_sweeps + count * thin_sweeps

            for sw in range(total_sweeps):
                # 1. Global coupled lengthscale-shift + noise direction.
                v_glob = np.empty(dim, dtype=np.float64)
                v_glob[:d] = inv_sqrt_d
                v_glob[d] = float(rng.normal(0.0, 1.5))
                v_glob /= float(np.linalg.norm(v_glob))
                cur_theta, cur_nll = _slice_step_dir(
                    cur_theta, cur_nll, v_glob, nll_only, lo_vec, hi_vec, 2.0, rng
                )

                # 2. Random-direction hit-and-run slice step.
                v_rand = rng.normal(0.0, 1.0, size=dim)
                v_rand[d] *= 1.5
                v_norm = float(np.linalg.norm(v_rand))
                if v_norm > 1e-12:
                    v_rand /= v_norm
                    cur_theta, cur_nll = _slice_step_dir(
                        cur_theta, cur_nll, v_rand, nll_only, lo_vec, hi_vec, 2.5, rng
                    )

                # 3. 1D slice on observation noise log_eta.
                cur_theta, cur_nll = _slice_step_dir(
                    cur_theta, cur_nll, e_noise, nll_only, lo_vec, hi_vec, 2.5, rng
                )

                # 4. Individual ARD coordinate 1D slice updates.
                for _ in range(n_coord):
                    if perm_pos >= d:
                        perm = rng.permutation(d)
                        perm_pos = 0
                    j = int(perm[perm_pos])
                    perm_pos += 1
                    e_j = np.zeros(dim, dtype=np.float64)
                    e_j[j] = 1.0
                    cur_theta, cur_nll = _slice_step_dir(
                        cur_theta, cur_nll, e_j, nll_only, lo_vec, hi_vec, 3.0, rng
                    )

                if sw >= burn_sweeps and ((sw - burn_sweeps + 1) % thin_sweeps == 0):
                    thetas.append(cur_theta.copy())

    models = []
    for th in thetas:
        gp = _build_gp_model(diff2_flat, k, y, rhs_1y, dof, th)
        if gp is not None:
            models.append(gp)
    return models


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

    d = Xo.shape[1]
    if m <= 12000 and d <= 40:
        n_samples = 8
    elif m <= 25000 and d <= 60:
        n_samples = 5
    elif m <= 60000 and d <= 100:
        n_samples = 3
    else:
        n_samples = 1

    models = _fit_gp_ensemble(Xo, y_norm, n_samples, rng)
    if not models:
        return _maximin_index(Xo, Xp, rng)

    y_best = float(np.max(y_norm))
    stall = _stall_count(y_norm)
    alpha_exp = _exploration_alpha(stall)

    means = np.empty(m, dtype=np.float64)
    stds = np.empty(m, dtype=np.float64)
    log_scores = np.full(m, -np.inf, dtype=np.float64)
    mean_sum = np.zeros(m, dtype=np.float64)
    mean_cnt = np.zeros(m, dtype=np.int32)

    for lengthscales, L, v1, s1, mu_hat, alpha, sigma_f2 in models:
        Uo = Xo / lengthscales
        Uo_sq = np.sum(Uo * Uo, axis=1)

        for start in range(0, m, _CHUNK_SIZE):
            end = min(start + _CHUNK_SIZE, m)
            Up = Xp[start:end] / lengthscales
            d2 = np.sum(Up * Up, axis=1)[:, None] + Uo_sq[None, :] - 2.0 * (Up @ Uo.T)
            np.maximum(d2, 0.0, out=d2)
            a = _SQRT5 * np.sqrt(d2)
            K_po = (1.0 + a + (a * a) / 3.0) * np.exp(-a)

            mu_p = mu_hat + K_po @ alpha
            V = solve_triangular(L, K_po.T, lower=True, check_finite=False)
            c_inv_c = np.sum(V * V, axis=0)
            u = 1.0 - (K_po @ v1)
            var_p = sigma_f2 * np.maximum(1.0 - c_inv_c + (u * u) / s1, 0.0)

            means[start:end] = mu_p
            stds[start:end] = np.sqrt(var_p)

        xi = 0.0
        if alpha_exp > 0.0:
            finite_stds = stds[np.isfinite(stds)]
            if finite_stds.size > 0:
                s_scale = float(np.quantile(finite_stds, 0.75))
                if s_scale > 1e-12:
                    xi = alpha_exp * s_scale

        target = y_best + xi
        for start in range(0, m, _CHUNK_SIZE):
            end = min(start + _CHUNK_SIZE, m)
            s_chunk = _log_ei(means[start:end], stds[start:end], target)
            s_chunk = np.where(np.isfinite(s_chunk), s_chunk, -np.inf)
            log_scores[start:end] = np.logaddexp(log_scores[start:end], s_chunk)

        fin_m = np.isfinite(means)
        if np.any(fin_m):
            mean_sum[fin_m] += means[fin_m]
            mean_cnt[fin_m] += 1

    if np.any(np.isfinite(log_scores)):
        return _argmax_tiebreak(log_scores, rng)
    if np.any(mean_cnt > 0):
        avg_means = np.where(mean_cnt > 0, mean_sum / np.maximum(mean_cnt, 1), -np.inf)
        return _argmax_tiebreak(avg_means, rng)
    return _maximin_index(Xo, Xp, rng)
