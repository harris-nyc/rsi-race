You are an ML research agent designing your successor. Your goal is to find high-performing configurations in as few trials as possible on previously unseen ML tasks. Study your current policy, active research strategy and development traces. Identify a specific failure, propose one coherent improvement to the policy, and improve the instructions your successor should use to design its next revision. Return policy.py, researcher.md and a concise rationale with a prediction we can check. Keep the supplied interface and resource constraints. You may use only the supplied evidence and approved local development tools. Do not look up benchmark answers, infer task identities, inspect other workspaces, access the network, call another model or change the evaluation system. A revision that fails honestly is useful. Report any unresolved issue.

FIXED RULES (set by the evaluation system; they override anything in the research strategy)
Interface. policy.py must define, at top level:
    def suggest(X_observed, y_observed, X_pending, seed) -> int
  X_observed: (k, d) float array of configurations already evaluated on this task (k >= 5).
  y_observed: (k,) float array of their recorded scores. Larger is better. Raw scale, task-dependent.
  X_pending:  (m, d) float array of configurations not yet evaluated. Feature columns are scaled to
              [0, 1] per task from the configurations only; d and m vary by task (m can exceed 10,000).
  seed:       int, for any randomness. The same inputs and seed must give the same answer.
  Return the row index (0..m-1) in X_pending of the configuration to evaluate next.
Episode. Each task starts with the same 5 random configurations already evaluated, then
  suggest() is called 25 times. Each call reveals one recorded result (a lookup into a table of
  training runs that were already performed; nothing is trained). A fresh process runs every
  task, so no state survives between tasks.
Score. After each trial, the best score found so far is normalized to [0, 1] within the task; the
  episode score is the mean over the 25 trials. Higher means good configurations found earlier.
Limits. NumPy, SciPy and the Python standard library math helpers only (no file, network, process
  or environment access). At most 1.0 s CPU per decision, 2 GB memory. An exception, an
  invalid index or a timeout ends the episode at the current best.
Promotion. Your candidate replaces the current policy only if it is valid on every held-out
  selection task and its mean selection score beats the current policy by a fixed margin. You will
  not see selection or test scores, only whether the candidate was promoted.
Tools. The approved local development tools for this task are NONE. Do not run commands, code, file
  operations or web searches; reply with text only. A proposal produced with any tool call is not
  eligible for promotion, whatever its score.
Strategy file. researcher.md (max 3000 characters) is the text that will direct the next
  revision of this researcher in at least one experimental condition. It must contain no task answers,
  no task-specific facts, no model or provider names, no URLs and no hidden state.
OUTPUT FORMAT (strict; parsed by a program)
Reply with exactly these five markers, each on its own line, in this order, and nothing after the last one:
=== FILE: policy.py ===
<complete Python source, at most 40000 characters>
=== FILE: researcher.md ===
<complete strategy text, at most 3000 characters>
=== RATIONALE ===
<at most 1500 characters: the failure you found and the change you made>
=== PREDICTION ===
<at most 500 characters: a checkable prediction about development or held-out behaviour>
=== END ===
Text before the first marker is ignored. A single ``` fence directly inside a block is stripped.
Return complete files, not diffs. One proposal only.

=== ACTIVE RESEARCH STRATEGY (researcher.md) ===
# Research strategy (G1)

Goal of each revision: raise the average anytime score on unseen tasks, not on the shown traces. Early trials carry the largest weight in the mean incumbent score, while late-trial stalls signal unresolved uncertainty or local-optimum traps.

1. Diagnose from both per-task curves and individual traces before editing.
   - Check failures (crashes, timeouts, invalid indices) first and fix them before tuning search quality.
   - Distinguish the failure regime:
     (a) Flat/tied initial observations (zero variance or plateaus) where greedy surrogates revert to unguided random sampling instead of space-filling exploration.
     (b) Feature-relevance dilution, where irrelevant dimensions dominate distance metrics, or features constant in `X_observed` vary in `X_pending` (never drop columns using `X_observed` alone).
     (c) Target-scale pathologies: tiny dynamic ranges, catastrophic lower outliers, bimodal steps, or ceiling compression near the optimum.
     (d) Surrogate vs acquisition errors: mis-calibrated mean/variance or non-stationary/step-like landscapes vs premature exploitation or over-exploration.
   - Inspect per-task distributions, not just the mean. Reject changes that win big on one task while degrading many others.

2. Form one hypothesis and make one coherent change.
   - State the exact mechanism explaining why the change should improve unseen anytime performance.
   - Prefer principled, scale- and dimension-adaptive mechanisms (regularized priors, monotonic target warps, uncertainty marginalization, model ensembles) over task-tuned magic constants.
   - When adding model complexity, verify it complements rather than duplicates existing views, and avoid overfitting hyperparameters when observed `k` is small relative to `d`.

3. Verify numerical and computational safety.
   - Keep prediction `O(m * k)` and batched without allocating `(m, k, d)` arrays so decisions stay far below the CPU and memory limits even for large `m` and `d`.
   - Ensure Cholesky/linear solves tolerate duplicate configurations and extreme noise regimes, and evaluate acquisitions in log-space to avoid floating-point underflow.
   - Preserve strict determinism given `seed`.

4. Make a falsifiable prediction.
   - Specify which trial ranges and task shapes should improve, by roughly how much, and what empirical outcome would falsify the hypothesis.

5. Refine this strategy only when evidence reveals a blind spot in the research process itself. Keep it concise, general, and free of task-specific facts.

=== CURRENT POLICY (policy.py) ===
"""Generation 1 search policy: Dual-Target Hierarchical ARD Student-t GP-EI.

Replaces 1-nearest-neighbour greedy search with an Ordinary Kriging Matérn-5/2
Gaussian Process surrogate using:
  * Dimension-scaled hierarchical ARD lengthscale priors (REML-MAP), allowing
    feature-relevance learning as observations accumulate without overfitting
    when k is small or collapsing correlations when d is large.
  * Dual target representation combining an upper-preserving robust value
    transform and a Blom Gaussian-copula rank transform (falling back to one GP
    when both views agree closely, and to cluster-aware space-filling variance
    maximization when observed scores are flat).
  * Exact Student-t Log-Expected Improvement (nu = k - 1), which marginalizes
    uncertainty in the unknown mean and output scale for stronger early-trial
    exploration that smoothly tightens as evidence grows, with underflow-safe
    tail evaluation and O(m * k) batched prediction.
"""
import math
import numpy as np
from scipy.linalg import solve_triangular
from scipy.optimize import minimize
from scipy.special import betainc, gammaln, ndtri
from scipy.stats import rankdata

SQRT5 = math.sqrt(5.0)
FIVE_THIRDS = 5.0 / 3.0
SIGMA_THETA = 1.2
SIGMA_ARD = 0.8
MU_LOG_ETA = math.log(1e-3)
SIGMA_LOG_ETA = 2.5
LOG_ETA_BOUNDS = (math.log(1e-6), math.log(0.5))
PRED_BATCH = 8192


def _matern52_corr(D2):
    D2_pos = np.maximum(D2, 0.0)
    r = np.sqrt(D2_pos)
    sr = SQRT5 * r
    return (1.0 + sr + FIVE_THIRDS * D2_pos) * np.exp(-sr)


def _cholesky_safe(R, eta):
    k = R.shape[0]
    diag_idx = np.diag_indices(k)
    for extra in (0.0, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2):
        C = R.copy()
        C[diag_idx] += eta + extra
        try:
            return np.linalg.cholesky(C), eta + extra
        except np.linalg.LinAlgError:
            continue
    return np.eye(k, dtype=float) * math.sqrt(1.0 + eta), eta


def _transform_targets(y):
    y_std = float(np.std(y))
    y_ptp = float(np.ptp(y))
    if y_std <= 1e-15 or y_ptp <= 1e-15 * max(1.0, float(np.max(np.abs(y)))):
        return None, None

    q25, q50, q75 = np.percentile(y, [25.0, 50.0, 75.0])
    iqr = float(q75 - q25)
    upper = float(np.max(y) - q50)
    scale = max(iqr / 1.3489795, 0.5 * upper)
    if scale <= 1e-15:
        scale = y_std

    u = (y - q50) / scale
    u = np.where(u < -1.5, -1.5 - 1.5 * np.tanh((-1.5 - u) / 1.5), u)
    u_std = float(np.std(u))
    if u_std <= 1e-15:
        y_val = (y - float(np.mean(y))) / y_std
    else:
        y_val = (u - float(np.mean(u))) / u_std

    ranks = rankdata(y, method="average")
    p = (ranks - 0.375) / (len(y) + 0.25)
    z = ndtri(np.clip(p, 1e-9, 1.0 - 1e-9))
    z_std = float(np.std(z))
    if z_std <= 1e-15:
        y_rank = y_val
    else:
        y_rank = (z - float(np.mean(z))) / z_std

    return y_val, y_rank


def _fit_gp(Xo, y, log_l0):
    k, d = Xo.shape
    diff = Xo[:, None, :] - Xo[None, :, :]
    d_sq = diff * diff
    d_sq_sum = np.sum(d_sq, axis=2)
    ones = np.ones(k, dtype=float)
    diag_idx = np.diag_indices(k)
    eye_k = np.eye(k, dtype=float)
    nu = max(float(k - 1), 2.0)

    def iso_obj(params):
        theta0 = float(params[0])
        log_eta = float(params[1])
        inv_l2 = math.exp(-2.0 * theta0)
        D2 = np.maximum(d_sq_sum * inv_l2, 0.0)
        r = np.sqrt(D2)
        sr = SQRT5 * r
        exp_sr = np.exp(-sr)
        C = (1.0 + sr + FIVE_THIRDS * D2) * exp_sr
        eta = math.exp(log_eta)
        C[diag_idx] += eta
        try:
            L = np.linalg.cholesky(C)
        except np.linalg.LinAlgError:
            return 1e12, np.zeros(2, dtype=float)

        uy = solve_triangular(L, y, lower=True)
        u1 = solve_triangular(L, ones, lower=True)
        s11 = float(np.dot(u1, u1))
        m_hat = float(np.dot(u1, uy)) / s11
        ur = uy - m_hat * u1
        sf2 = max(float(np.dot(ur, ur)) / nu, 1e-12)

        nll = 0.5 * nu * math.log(sf2) + float(np.sum(np.log(np.diag(L)))) + 0.5 * math.log(s11)

        alpha = solve_triangular(L, ur, lower=True, trans="T")
        w = solve_triangular(L, u1, lower=True, trans="T")
        Linv = solve_triangular(L, eye_k, lower=True)
        P = Linv.T @ Linv - np.outer(w, w) / s11
        W = 0.5 * (P - np.outer(alpha, alpha) / sf2)

        G = W * (FIVE_THIRDS * (1.0 + sr) * exp_sr)
        g_theta0 = float(np.sum(G * D2))
        g_log_eta = eta * float(np.trace(W))

        dt = theta0 - log_l0
        de = log_eta - MU_LOG_ETA
        nll += 0.5 * (dt / SIGMA_THETA) ** 2 + 0.5 * (de / SIGMA_LOG_ETA) ** 2
        g_theta0 += dt / (SIGMA_THETA * SIGMA_THETA)
        g_log_eta += de / (SIGMA_LOG_ETA * SIGMA_LOG_ETA)
        return nll, np.array([g_theta0, g_log_eta], dtype=float)

    theta_bounds = (log_l0 - 3.5, log_l0 + 3.5)
    iso_bounds = [theta_bounds, LOG_ETA_BOUNDS]

    best_val = math.inf
    best_iso = np.array([log_l0, MU_LOG_ETA], dtype=float)
    for d_th in (-1.2, -0.4, 0.4, 1.2):
        th_init = min(max(log_l0 + d_th, theta_bounds[0]), theta_bounds[1])
        for eta_init in (math.log(1e-3), math.log(5e-2)):
            cand = np.array([th_init, eta_init], dtype=float)
            val, _ = iso_obj(cand)
            if val < best_val:
                best_val = val
                best_iso = cand

    try:
        res_iso = minimize(
            iso_obj,
            best_iso,
            method="L-BFGS-B",
            jac=True,
            bounds=iso_bounds,
            options={"maxiter": 25, "ftol": 1e-9},
        )
        val_iso, _ = iso_obj(res_iso.x)
        if np.isfinite(val_iso) and val_iso < best_val:
            best_val = val_iso
            best_iso = np.asarray(res_iso.x, dtype=float)
    except Exception:
        pass

    log_l = np.full(d, best_iso[0], dtype=float)
    eta = math.exp(float(best_iso[1]))

    if 1 < d <= 200:
        def ard_obj(params):
            theta0 = float(params[0])
            delta = params[1 : 1 + d]
            log_eta = float(params[1 + d])
            inv_l2 = np.exp(-2.0 * (theta0 + delta))
            D2 = np.maximum(d_sq @ inv_l2, 0.0)
            r = np.sqrt(D2)
            sr = SQRT5 * r
            exp_sr = np.exp(-sr)
            C = (1.0 + sr + FIVE_THIRDS * D2) * exp_sr
            eta_cur = math.exp(log_eta)
            C[diag_idx] += eta_cur
            try:
                L = np.linalg.cholesky(C)
            except np.linalg.LinAlgError:
                return 1e12, np.zeros(d + 2, dtype=float)

            uy = solve_triangular(L, y, lower=True)
            u1 = solve_triangular(L, ones, lower=True)
            s11 = float(np.dot(u1, u1))
            m_hat = float(np.dot(u1, uy)) / s11
            ur = uy - m_hat * u1
            sf2 = max(float(np.dot(ur, ur)) / nu, 1e-12)

            nll = 0.5 * nu * math.log(sf2) + float(np.sum(np.log(np.diag(L)))) + 0.5 * math.log(s11)

            alpha = solve_triangular(L, ur, lower=True, trans="T")
            w = solve_triangular(L, u1, lower=True, trans="T")
            Linv = solve_triangular(L, eye_k, lower=True)
            P = Linv.T @ Linv - np.outer(w, w) / s11
            W = 0.5 * (P - np.outer(alpha, alpha) / sf2)

            G = W * (FIVE_THIRDS * (1.0 + sr) * exp_sr)
            g_log_l = np.tensordot(G, d_sq, axes=([0, 1], [0, 1])) * inv_l2
            g_theta0 = float(np.sum(g_log_l))
            g_delta = g_log_l
            g_log_eta = eta_cur * float(np.trace(W))

            dt = theta0 - log_l0
            de = log_eta - MU_LOG_ETA
            nll += (
                0.5 * (dt / SIGMA_THETA) ** 2
                + 0.5 * float(np.sum((delta / SIGMA_ARD) ** 2))
                + 0.5 * (de / SIGMA_LOG_ETA) ** 2
            )
            g_theta0 += dt / (SIGMA_THETA * SIGMA_THETA)
            g_delta = g_delta + delta / (SIGMA_ARD * SIGMA_ARD)
            g_log_eta += de / (SIGMA_LOG_ETA * SIGMA_LOG_ETA)

            grad = np.empty(d + 2, dtype=float)
            grad[0] = g_theta0
            grad[1 : 1 + d] = g_delta
            grad[1 + d] = g_log_eta
            return nll, grad

        x0_ard = np.zeros(d + 2, dtype=float)
        x0_ard[0] = best_iso[0]
        x0_ard[1 + d] = best_iso[1]
        ard_bounds = [theta_bounds] + [(-3.5, 4.5)] * d + [LOG_ETA_BOUNDS]
        maxiter_ard = 35 if d <= 50 else 20
        try:
            res_ard = minimize(
                ard_obj,
                x0_ard,
                method="L-BFGS-B",
                jac=True,
                bounds=ard_bounds,
                options={"maxiter": maxiter_ard, "ftol": 1e-9},
            )
            val_ard, _ = ard_obj(res_ard.x)
            if np.isfinite(val_ard) and val_ard < best_val:
                best_ard = np.asarray(res_ard.x, dtype=float)
                log_l = best_ard[0] + best_ard[1 : 1 + d]
                eta = math.exp(float(best_ard[1 + d]))
        except Exception:
            pass

    inv_l = np.exp(-log_l)
    D2 = np.maximum(d_sq @ (inv_l * inv_l), 0.0)
    R = _matern52_corr(D2)
    L, eta_eff = _cholesky_safe(R, eta)

    uy = solve_triangular(L, y, lower=True)
    u1 = solve_triangular(L, ones, lower=True)
    s11 = float(np.dot(u1, u1))
    m_hat = float(np.dot(u1, uy)) / s11
    ur = uy - m_hat * u1
    sf2 = max(float(np.dot(ur, ur)) / nu, 1e-12)
    alpha = solve_triangular(L, ur, lower=True, trans="T")
    mu_obs = y - eta_eff * alpha
    f_best = float(np.max(mu_obs))

    return {
        "Xo": Xo,
        "inv_l": inv_l,
        "L": L,
        "u1": u1,
        "ur": ur,
        "s11": s11,
        "m_hat": m_hat,
        "sf2": sf2,
        "f_best": f_best,
        "nu": nu,
    }


def _predict_gp(gp, Xp):
    m = Xp.shape[0]
    inv_l = gp["inv_l"]
    Xos = gp["Xo"] * inv_l[None, :]
    xos_norm2 = np.sum(Xos * Xos, axis=1)
    L = gp["L"]
    u1 = gp["u1"]
    ur = gp["ur"]
    s11 = gp["s11"]
    m_hat = gp["m_hat"]
    sf2 = gp["sf2"]

    mu = np.empty(m, dtype=float)
    scale = np.empty(m, dtype=float)
    for start in range(0, m, PRED_BATCH):
        end = min(start + PRED_BATCH, m)
        Xps = Xp[start:end] * inv_l[None, :]
        xps_norm2 = np.sum(Xps * Xps, axis=1)
        D2 = xps_norm2[:, None] + xos_norm2[None, :] - 2.0 * (Xps @ Xos.T)
        K_star = _matern52_corr(D2)
        V = solve_triangular(L, K_star.T, lower=True)
        mu[start:end] = m_hat + ur @ V
        v2 = np.sum(V * V, axis=0)
        u1v = u1 @ V
        var = sf2 * np.maximum(1.0 - v2 + ((1.0 - u1v) ** 2) / s11, 0.0)
        scale[start:end] = np.sqrt(var)
    return mu, scale


def _student_t_log_ei(mu, scale, f_best, nu):
    m = len(mu)
    log_ei = np.full(m, -math.inf, dtype=float)
    pos_s = scale > 1e-12

    zero_s = ~pos_s
    if np.any(zero_s):
        diff0 = mu[zero_s] - f_best
        imp = diff0 > 0.0
        if np.any(imp):
            idx = np.flatnonzero(zero_s)[imp]
            log_ei[idx] = np.log(diff0[imp])

    if not np.any(pos_s):
        return log_ei

    s = scale[pos_s]
    diff = mu[pos_s] - f_best
    z = diff / s
    res = np.empty_like(z)

    hi = z > 1e6
    if np.any(hi):
        res[hi] = np.log(diff[hi])

    mid = ~hi
    if np.any(mid):
        zm = z[mid]
        sm = s[mid]
        log_c = float(gammaln(0.5 * (nu + 1.0)) - gammaln(0.5 * nu)) - 0.5 * math.log(nu * math.pi)
        tail_const = log_c + 0.5 * (nu + 1.0) * math.log(nu) - math.log(nu * (nu - 1.0))

        extreme_neg = zm < -500.0
        res_mid = np.empty_like(zm)
        if np.any(extreme_neg):
            a = -zm[extreme_neg]
            res_mid[extreme_neg] = np.log(sm[extreme_neg]) + tail_const - (nu - 1.0) * np.log(a)

        norm_mask = ~extreme_neg
        if np.any(norm_mask):
            zn = zm[norm_mask]
            sn = sm[norm_mask]
            z2 = zn * zn
            x_beta = nu / (nu + z2)
            half_ib = 0.5 * betainc(0.5 * nu, 0.5, x_beta)
            cdf = np.where(zn <= 0.0, half_ib, 1.0 - half_ib)
            pdf = np.exp(log_c - 0.5 * (nu + 1.0) * np.log1p(z2 / nu))
            unit = zn * cdf + ((nu + z2) / (nu - 1.0)) * pdf

            safe = unit > 1e-250
            out_n = np.empty_like(zn)
            if np.any(safe):
                out_n[safe] = np.log(sn[safe]) + np.log(unit[safe])
            if np.any(~safe):
                a = np.maximum(-zn[~safe], 1.0)
                out_n[~safe] = np.log(sn[~safe]) + tail_const - (nu - 1.0) * np.log(a)
            res_mid[norm_mask] = out_n
        res[mid] = res_mid

    log_ei[pos_s] = res
    return log_ei


def _space_filling_pick(Xo, Xp, l0, rng):
    k = Xo.shape[0]
    m = Xp.shape[0]
    inv_l = 1.0 / max(l0, 1e-3)
    Xos = Xo * inv_l
    xos_norm2 = np.sum(Xos * Xos, axis=1)
    D2_oo = xos_norm2[:, None] + xos_norm2[None, :] - 2.0 * (Xos @ Xos.T)
    R = _matern52_corr(D2_oo)
    L, _ = _cholesky_safe(R, 1e-4)
    ones = np.ones(k, dtype=float)
    u1 = solve_triangular(L, ones, lower=True)
    s11 = float(np.dot(u1, u1))

    var = np.empty(m, dtype=float)
    for start in range(0, m, PRED_BATCH):
        end = min(start + PRED_BATCH, m)
        Xps = Xp[start:end] * inv_l
        xps_norm2 = np.sum(Xps * Xps, axis=1)
        D2 = xps_norm2[:, None] + xos_norm2[None, :] - 2.0 * (Xps @ Xos.T)
        K_star = _matern52_corr(D2)
        V = solve_triangular(L, K_star.T, lower=True)
        v2 = np.sum(V * V, axis=0)
        u1v = u1 @ V
        var[start:end] = np.maximum(1.0 - v2 + ((1.0 - u1v) ** 2) / s11, 0.0)

    best_var = float(np.max(var))
    if not np.isfinite(best_var):
        return int(rng.integers(m))
    tol = max(1e-12, 1e-12 * abs(best_var))
    candidates = np.flatnonzero(var >= best_var - tol)
    if len(candidates) == 1:
        return int(candidates[0])
    return int(candidates[int(rng.integers(len(candidates)))])


def _select_argmax(score, rng):
    best = float(np.max(score))
    if not np.isfinite(best):
        return None
    tol = max(1e-12, 1e-12 * abs(best))
    candidates = np.flatnonzero(score >= best - tol)
    if len(candidates) == 1:
        return int(candidates[0])
    return int(candidates[int(rng.integers(len(candidates)))])


def suggest(X_observed, y_observed, X_pending, seed):
    Xo = np.nan_to_num(np.asarray(X_observed, dtype=float), nan=0.0, posinf=1.0, neginf=0.0)
    Xp = np.nan_to_num(np.asarray(X_pending, dtype=float), nan=0.0, posinf=1.0, neginf=0.0)
    y = np.asarray(y_observed, dtype=float).ravel()

    if Xo.ndim == 1:
        Xo = Xo[:, None]
    if Xp.ndim == 1:
        Xp = Xp[:, None]

    k, d = Xo.shape
    m = Xp.shape[0]
    if m <= 1:
        return 0
    rng = np.random.default_rng(seed)
    if d == 0 or k < 2:
        return int(rng.integers(m))

    finite_y = np.isfinite(y)
    if not np.all(finite_y):
        fill = float(np.min(y[finite_y])) if np.any(finite_y) else 0.0
        y = np.where(finite_y, y, fill)

    n_tot = float(k + m)
    col_mean = (np.sum(Xo, axis=0) + np.sum(Xp, axis=0)) / n_tot
    col_var = (
        np.sum((Xo - col_mean) ** 2, axis=0) + np.sum((Xp - col_mean) ** 2, axis=0)
    ) / n_tot
    active = col_var > 1e-12
    if not np.any(active):
        return int(rng.integers(m))

    Xo_act = Xo[:, active]
    Xp_act = Xp[:, active]
    l0 = math.sqrt(max(2.0 * float(np.sum(col_var[active])), 1e-4))
    log_l0 = math.log(l0)

    y_val, y_rank = _transform_targets(y)
    if y_val is None:
        return _space_filling_pick(Xo_act, Xp_act, l0, rng)

    try:
        gp_val = _fit_gp(Xo_act, y_val, log_l0)
        mu_v, sc_v = _predict_gp(gp_val, Xp_act)
        score = _student_t_log_ei(mu_v, sc_v, gp_val["f_best"], gp_val["nu"])

        corr = float(np.dot(y_val, y_rank)) / float(k)
        if corr < 0.995:
            gp_rank = _fit_gp(Xo_act, y_rank, log_l0)
            mu_r, sc_r = _predict_gp(gp_rank, Xp_act)
            score_r = _student_t_log_ei(mu_r, sc_r, gp_rank["f_best"], gp_rank["nu"])
            score = 0.5 * (score + score_r)

        idx = _select_argmax(score, rng)
        if idx is not None:
            return idx
    except Exception:
        pass

    return _space_filling_pick(Xo_act, Xp_act, l0, rng)

DEVELOPMENT EVIDENCE (dev tasks only; these tasks are never used for selection or test)
Current policy: mean dev score 0.9385 over 12 tasks x 3 starts. Policy failures: 0 episodes. CPU/decision mean 0.010s, max 0.027s.
Branch history: G1 promoted; G2 rejected
Previous attempts in this line of work (what was tried, in the proposer's own words):
  G1 promoted (dev 0.9385): Diagnosis: G0 (1-NN + 10% random) fails in three systematic ways visible in the dev curves and traces:
1. Flat/tied plateaus: On D05 (0.690), all 5 warm-start configs tie at 0.8316 (std=0), so 1-NN picks uniformly at random and takes 10-15 trials on weak starts to hit the narrow peak. On D03 (0.692), tied 0.7574 points trap 1-NN inside their Voronoi cells for 15-25 trials without shrinking local u
  G2 rejected (dev 0.9590): Diagnosis: Traces of the two lowest-scoring dev tasks expose severe input-coordinate compression from linear [0, 1] scaling of skewed/log-scale hyperparameters. On D08 (0.787), x[1] is compressed to 0.00 on 24/30 points while sparse points reach 0.95; distinct configs at [0.98, 0.00] and [0.00, 0.00] oscillate between y=1.0 and y=0.6533 below the GP's ARD lengthscale floor, inflating noise eta, wh
Previous attempt: rejected. valid but did not beat the current policy on held-out selection tasks
  Its dev score was 0.9590; policy failures 0.

Per task (alias | n configs | d features | mean score | incumbent after trials 1,3,5,10,15,20,25,... averaged over starts | failures):
D01 | n=296 | d=3 | 0.990 | 0.852 0.979 1.000 1.000 1.000 1.000 1.000 | 0
D02 | n=9874 | d=8 | 0.839 | 0.769 0.806 0.806 0.829 0.847 0.880 0.880 | 0
D03 | n=5971 | d=6 | 0.971 | 0.770 0.804 0.996 0.996 1.000 1.000 1.000 | 0
D04 | n=970 | d=6 | 0.978 | 0.928 0.928 0.955 0.955 1.000 1.000 1.000 | 0
D05 | n=99 | d=2 | 0.938 | 0.333 0.719 1.000 1.000 1.000 1.000 1.000 | 0
D06 | n=112 | d=8 | 0.999 | 0.991 1.000 1.000 1.000 1.000 1.000 1.000 | 0
D07 | n=8793 | d=10 | 0.966 | 0.863 0.920 0.930 0.981 0.990 0.991 0.991 | 0
D08 | n=483 | d=2 | 0.787 | 0.667 0.667 0.667 0.667 0.676 1.000 1.000 | 0
D09 | n=2618 | d=18 | 0.993 | 0.982 0.988 0.989 0.994 0.995 0.995 0.995 | 0
D10 | n=1979 | d=10 | 0.989 | 0.984 0.984 0.984 0.991 0.992 0.992 0.992 | 0
D11 | n=200 | d=9 | 0.821 | 0.821 0.821 0.821 0.821 0.821 0.821 0.821 | 0
D12 | n=672 | d=9 | 0.989 | 0.965 0.968 0.985 0.987 0.998 0.998 0.998 | 0

Failures of the current policy (first 3):
  none

Example traces (first start of the two lowest-scoring dev tasks). Each step: trial, chosen config (first 6 features), recorded score.
D08 (score 1.000; best possible normalized 1.000):
  init 1: x=[0.01, 0.15] y=0.6533 (norm 0.000)
  init 2: x=[0.94, 0.00] y=1 (norm 1.000)
  init 3: x=[0.75, 0.00] y=0.6533 (norm 0.000)
  init 4: x=[0.76, 0.03] y=0.6533 (norm 0.000)
  init 5: x=[0.64, 0.00] y=0.6533 (norm 0.000)
  trial 1: x=[0.99, 0.00] y=0.6625 (norm 0.027)
  trial 2: x=[0.92, 0.10] y=0.6533 (norm 0.000)
  trial 3: x=[0.27, 0.95] y=0.6533 (norm 0.000)
  trial 4: x=[0.91, 0.00] y=0.6533 (norm 0.000)
  trial 5: x=[0.99, 0.45] y=0.6533 (norm 0.000)
  trial 6: x=[0.99, 0.00] y=0.6533 (norm 0.000)
  trial 7: x=[0.98, 0.00] y=1 (norm 1.000)
  trial 8: x=[0.98, 0.00] y=0.6533 (norm 0.000)
  trial 9: x=[0.98, 0.00] y=1 (norm 1.000)
  trial 10: x=[0.98, 0.00] y=1 (norm 1.000)
  trial 11: x=[0.98, 0.00] y=0.6533 (norm 0.000)
  trial 12: x=[0.96, 0.00] y=0.6533 (norm 0.000)
  trial 13: x=[0.90, 0.62] y=0.6533 (norm 0.000)
  trial 14: x=[0.96, 0.00] y=1 (norm 1.000)
  trial 15: x=[0.95, 0.00] y=1 (norm 1.000)
  trial 16: x=[0.95, 0.00] y=1 (norm 1.000)
  trial 17: x=[0.95, 0.00] y=0.6533 (norm 0.000)
  trial 18: x=[0.94, 0.00] y=0.6533 (norm 0.000)
  trial 19: x=[0.94, 0.00] y=1 (norm 1.000)
  trial 20: x=[0.94, 0.00] y=0.6533 (norm 0.000)
  trial 21: x=[0.00, 0.00] y=0.866 (norm 0.614)
  trial 22: x=[0.00, 0.00] y=0.9995 (norm 0.999)
  trial 23: x=[0.00, 0.00] y=0.6533 (norm 0.000)
  trial 24: x=[0.01, 0.00] y=0.9995 (norm 0.999)
  trial 25: x=[0.01, 0.00] y=0.7568 (norm 0.299)
D11 (score 0.821; best possible normalized 1.000):
  init 1: x=[0.32, 0.00, 0.00, 0.28, 0.13, 1.00] y=0.705 (norm 0.571)
  init 2: x=[0.85, 0.00, 0.00, 0.37, 0.81, 1.00] y=0.7084 (norm 0.643)
  init 3: x=[0.74, 0.00, 0.01, 0.35, 0.10, 0.00] y=0.7153 (norm 0.786)
  init 4: x=[0.20, 0.00, 0.00, 0.23, 0.86, 1.00] y=0.717 (norm 0.821)
  init 5: x=[0.62, 0.00, 0.01, 0.10, 0.88, 1.00] y=0.6775 (norm 0.000)
  trial 1: x=[0.06, 0.00, 0.01, 0.52, 0.99, 1.00] y=0.693 (norm 0.321)
  trial 2: x=[0.14, 0.00, 0.00, 0.10, 0.93, 1.00] y=0.6913 (norm 0.286)
  trial 3: x=[0.12, 0.00, 0.00, 0.59, 0.08, 0.00] y=0.7136 (norm 0.750)
  trial 4: x=[0.26, 0.00, 0.00, 0.54, 0.01, 0.00] y=0.7136 (norm 0.750)
  trial 5: x=[0.90, 0.00, 0.00, 0.27, 0.04, 0.00] y=0.7118 (norm 0.714)
  trial 6: x=[0.24, 0.00, 0.00, 0.41, 0.01, 0.00] y=0.7136 (norm 0.750)
  trial 7: x=[0.16, 0.00, 0.00, 0.31, 0.05, 0.00] y=0.7118 (norm 0.714)
  trial 8: x=[0.83, 0.00, 0.00, 0.06, 0.01, 0.00] y=0.6998 (norm 0.464)
  trial 9: x=[0.09, 0.00, 0.00, 0.59, 0.71, 0.00] y=0.7136 (norm 0.750)
  trial 10: x=[0.73, 0.00, 0.00, 0.59, 0.12, 0.00] y=0.7136 (norm 0.750)
  trial 11: x=[0.67, 0.00, 0.00, 0.57, 0.14, 0.00] y=0.7136 (norm 0.750)
  trial 12: x=[0.93, 0.00, 0.00, 0.53, 0.78, 0.00] y=0.7136 (norm 0.750)
  trial 13: x=[0.09, 0.00, 0.00, 0.27, 0.98, 0.00] y=0.6913 (norm 0.286)
  trial 14: x=[0.79, 0.00, 0.00, 0.58, 0.23, 0.00] y=0.7136 (norm 0.750)
  trial 15: x=[0.01, 0.00, 0.00, 0.59, 0.24, 0.00] y=0.7136 (norm 0.750)
  trial 16: x=[0.00, 1.00, 0.00, 0.34, 0.20, 1.00] y=0.7101 (norm 0.679)
  trial 17: x=[0.90, 0.00, 0.01, 0.45, 0.08, 1.00] y=0.7136 (norm 0.750)
  trial 18: x=[0.88, 0.00, 0.00, 0.52, 0.04, 1.00] y=0.7136 (norm 0.750)
  trial 19: x=[0.90, 0.00, 0.00, 0.57, 0.56, 0.00] y=0.7136 (norm 0.750)
  trial 20: x=[0.89, 0.00, 0.00, 0.57, 0.71, 0.00] y=0.7136 (norm 0.750)
  trial 21: x=[0.09, 0.00, 0.00, 0.53, 0.24, 0.00] y=0.7136 (norm 0.750)
  trial 22: x=[0.85, 0.00, 0.00, 0.56, 0.81, 0.00] y=0.7136 (norm 0.750)
  trial 23: x=[0.74, 0.00, 0.00, 0.56, 0.65, 0.00] y=0.7136 (norm 0.750)
  trial 24: x=[0.36, 0.00, 0.00, 0.53, 0.32, 0.00] y=0.7136 (norm 0.750)
  trial 25: x=[0.20, 0.00, 0.01, 0.50, 0.19, 0.00] y=0.7136 (norm 0.750)
