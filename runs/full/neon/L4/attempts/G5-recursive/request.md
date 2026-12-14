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
# Research strategy (G4)

Goal of each revision: raise the average anytime score on unseen tasks, not on the shown traces. Early trials carry the largest weight in the mean incumbent score, while mid/late-trial stalls signal unresolved uncertainty, model misspecification, or local-optimum traps.

1. Diagnose from both per-task curves and individual traces before editing.
   - Fix crashes, timeouts, and invalid indices before tuning search quality.
   - Separate four failure regimes:
     (a) Flat/tied warm starts requiring space-filling exploration across raw and density-adjusted coordinates.
     (b) Input-geometry & discrete/conditional pathologies: skewed/compressed columns, unequal variances, low effective dimensionality, or mixed binary-continuous branches where feature relevance and local variance differ across regimes.
     (c) Target-scale pathologies: tiny dynamic ranges, catastrophic lower outliers, quantized plateaus, or ceiling compression near the optimum.
     (d) Surrogate vs acquisition errors: smooth-kernel ringing on cliffs, homoscedastic variance inflation over flat plateaus, plug-in incumbent shrinkage below achieved scores under high effective noise, or myopic EI trapping inside saturated local basins.
   - Inspect per-task distributions, not just the dev mean. A dev gain driven by 1-2 tasks can mask regressions on unseen selection tasks.

2. Form one hypothesis and make one coherent change.
   - State the exact mechanism explaining why the change improves unseen anytime performance across diverse landscapes.
   - Avoid unconditionally replacing proven inductive biases (linear geometry, smooth kernels, or early exploitation on progressing runs). Prefer REML-MAP BMA, LOO-CV evidence, or progress-gated adaptation so each task uses the structure its data supports.
   - Maintain model-combination invariants: share one threshold across all BMA components on the same target and evaluate exact log-space mixture EI (`logsumexp`) so misspecified high-noise models cannot inflate their own acquisition.
   - When adding exploration for stalled runs, scale thresholds to posterior predictive uncertainty and cycle back to exploitation to refine newly discovered modes; avoid monotonic pure exploration.

3. Verify numerical and computational safety.
   - Keep prediction `O(m * k)` and batched without `(m, k, d)` allocations, capping active ensemble models and non-BLAS kernels for large `m` or `d` to stay well under CPU and memory limits.
   - Ensure Cholesky solves, kernel gradients, mixture variances, and asymptotic log-EI tails stay finite under duplicates and extreme noise, and preserve strict determinism given `seed`.

4. Make a falsifiable prediction.
   - Specify which trial ranges and task shapes should improve, by roughly how much, and what empirical outcome would falsify the hypothesis.

=== CURRENT POLICY (policy.py) ===
"""Generation 4 search policy: Stagnation-Adaptive Target-Thresholded BMA-GP.

Extends G3's Evidence-Weighted Multi-Geometry & Multi-Smoothness BMA-GP with
principled acquisition control that fixes plug-in incumbent collapse and myopic
EI stagnation while preserving fast early exploitation on smooth landscapes:
  * Scale-invariant stagnation detection (_count_stall) on robustly standardized
    targets y_val tracks consecutive trials without meaningful improvement.
  * Progressive observed-incumbent anchoring: on progressing trials (stall=0),
    retains the denoised BMA plug-in incumbent max(mu_obs_bma); once stalled
    (stall>=2), anchors f_best at max(max(mu_obs_bma), max(y)) so non-stationary
    or rough-region noise inflation cannot shrink the true record below a dense
    inferior plateau.
  * Cyclic uncertainty-scaled target-thresholded BMA Log-EI on stalled runs
    (stall>=3): pulses exact BMA mixture Expected Improvement at threshold
    tau = f_best + kappa * s_ref (where s_ref is the exact BMA predictive RMS
    standard deviation over pending candidates) through a 3-step rhythm
    (bold -> broad explore -> refine/exploit), escaping local optima and
    unexplored discrete branches while immediately refining newly uncovered modes.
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
ARD_DF = 3.0
ARD_SCALE = 0.75
ARD_DENOM = ARD_DF * ARD_SCALE * ARD_SCALE
MU_LOG_ETA = math.log(1e-3)
SIGMA_LOG_ETA = 2.5
LOG_ETA_BOUNDS = (math.log(1e-6), math.log(0.5))
M12_LOG_L_SHIFT = math.log(1.045 / math.log(2.0))
PRED_BATCH = 8192
BMA_WEIGHT_FLOOR = 0.02
STD_FLOOR = 0.05
STALL_IMP_TOL = 0.01


def _kernel_corr(D2, kernel):
    D2_pos = np.maximum(D2, 0.0)
    r = np.sqrt(D2_pos)
    if kernel == "m52":
        sr = SQRT5 * r
        return (1.0 + sr + FIVE_THIRDS * D2_pos) * np.exp(-sr)
    return np.exp(-r)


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


def _count_stall(y_val):
    k = len(y_val)
    if k <= 5:
        return 0
    best_ref = float(np.max(y_val[:5]))
    stall = 0
    for i in range(5, k):
        v = float(y_val[i])
        if v > best_ref + STALL_IMP_TOL:
            best_ref = v
            stall = 0
        else:
            stall += 1
    return stall


def _exploration_kappa(stall):
    if stall < 3:
        return 0.0
    cycle = min((stall - 3) // 3, 3)
    phase = (stall - 3) % 3
    if phase == 0:
        return 0.5 + 0.15 * cycle
    if phase == 1:
        return 1.25 + 0.35 * cycle
    return 0.0


def _pairwise_sq(Xo):
    d = Xo.shape[1]
    if 1 < d <= 200:
        diff = Xo[:, None, :] - Xo[None, :, :]
        d_sq = diff * diff
        d_sq_sum = np.sum(d_sq, axis=2)
    else:
        d_sq = None
        n2 = np.sum(Xo * Xo, axis=1)
        d_sq_sum = np.maximum(n2[:, None] + n2[None, :] - 2.0 * (Xo @ Xo.T), 0.0)
    return d_sq, d_sq_sum


def _build_views(Xo_act, Xp_act):
    k, d_act = Xo_act.shape
    X_all = np.vstack((Xo_act, Xp_act))
    n_tot = X_all.shape[0]

    raw_mean = np.mean(X_all, axis=0)
    raw_std = np.std(X_all, axis=0)
    raw_scale = np.maximum(raw_std, STD_FLOOR)
    X_raw_all = (X_all - raw_mean) / raw_scale

    Xo_raw = X_raw_all[:k]
    Xp_raw = X_raw_all[k:]
    raw_var_sum = float(np.sum(np.var(X_raw_all, axis=0)))
    l0_raw = math.sqrt(max(2.0 * raw_var_sum, 1e-4))
    d_sq_raw, d_sq_sum_raw = _pairwise_sq(Xo_raw)
    views = [(Xo_raw, Xp_raw, d_sq_raw, d_sq_sum_raw, l0_raw, math.log(l0_raw))]

    if n_tot * d_act <= 2_000_000:
        X_rank_all = np.empty_like(X_raw_all)
        max_diff = 0.0
        inv_n = 1.0 / float(n_tot)
        for j in range(d_act):
            col = X_all[:, j]
            c_min = float(np.min(col))
            c_max = float(np.max(col))
            if np.all((col == c_min) | (col == c_max)):
                X_rank_all[:, j] = X_raw_all[:, j]
                continue
            r = rankdata(col, method="average")
            u = (r - 0.5) * inv_n
            u_mean = float(np.mean(u))
            u_std = float(np.std(u))
            u_scale = max(u_std, STD_FLOOR)
            X_rank_all[:, j] = (u - u_mean) / u_scale
            if raw_std[j] > 1e-12 and u_std > 1e-12:
                c_raw = (col - raw_mean[j]) / raw_std[j]
                c_rnk = (u - u_mean) / u_std
                corr_j = float(np.dot(c_raw, c_rnk)) * inv_n
                if 1.0 - corr_j > max_diff:
                    max_diff = 1.0 - corr_j

        if max_diff > 0.015:
            Xo_rank = X_rank_all[:k]
            Xp_rank = X_rank_all[k:]
            rank_var_sum = float(np.sum(np.var(X_rank_all, axis=0)))
            l0_rank = math.sqrt(max(2.0 * rank_var_sum, 1e-4))
            d_sq_rank, d_sq_sum_rank = _pairwise_sq(Xo_rank)
            views.append(
                (Xo_rank, Xp_rank, d_sq_rank, d_sq_sum_rank, l0_rank, math.log(l0_rank))
            )

    return views


def _fit_gp(Xo, d_sq, d_sq_sum, y, log_l0, kernel):
    k, d = Xo.shape
    ones = np.ones(k, dtype=float)
    diag_idx = np.diag_indices(k)
    eye_k = np.eye(k, dtype=float)
    nu = max(float(k - 1), 2.0)
    log_l0_k = log_l0 if kernel == "m52" else log_l0 + M12_LOG_L_SHIFT

    def iso_obj(params):
        theta0 = float(params[0])
        log_eta = float(params[1])
        inv_l2 = math.exp(-2.0 * theta0)
        D2 = np.maximum(d_sq_sum * inv_l2, 0.0)
        r = np.sqrt(D2)
        if kernel == "m52":
            sr = SQRT5 * r
            exp_sr = np.exp(-sr)
            C = (1.0 + sr + FIVE_THIRDS * D2) * exp_sr
        else:
            exp_r = np.exp(-r)
            C = exp_r.copy()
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

        if kernel == "m52":
            G = W * (FIVE_THIRDS * (1.0 + sr) * exp_sr)
            g_theta0 = float(np.sum(G * D2))
        else:
            g_theta0 = float(np.sum(W * (r * exp_r)))
        g_log_eta = eta * float(np.trace(W))

        dt = theta0 - log_l0_k
        de = log_eta - MU_LOG_ETA
        nll += 0.5 * (dt / SIGMA_THETA) ** 2 + 0.5 * (de / SIGMA_LOG_ETA) ** 2
        g_theta0 += dt / (SIGMA_THETA * SIGMA_THETA)
        g_log_eta += de / (SIGMA_LOG_ETA * SIGMA_LOG_ETA)
        return nll, np.array([g_theta0, g_log_eta], dtype=float)

    theta_bounds = (log_l0_k - 3.5, log_l0_k + 3.5)
    iso_bounds = [theta_bounds, LOG_ETA_BOUNDS]

    best_val = math.inf
    best_iso = np.array([log_l0_k, MU_LOG_ETA], dtype=float)
    for d_th in (-1.2, -0.4, 0.4, 1.2):
        th_init = min(max(log_l0_k + d_th, theta_bounds[0]), theta_bounds[1])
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

    theta0_best = float(best_iso[0])
    delta_best = np.zeros(d, dtype=float)
    log_l = np.full(d, theta0_best, dtype=float)
    eta = math.exp(float(best_iso[1]))

    if d_sq is not None:
        def ard_obj(params):
            theta0 = float(params[0])
            delta = params[1 : 1 + d]
            log_eta = float(params[1 + d])
            inv_l2 = np.exp(-2.0 * (theta0 + delta))
            D2 = np.maximum(d_sq @ inv_l2, 0.0)
            r = np.sqrt(D2)
            if kernel == "m52":
                sr = SQRT5 * r
                exp_sr = np.exp(-sr)
                C = (1.0 + sr + FIVE_THIRDS * D2) * exp_sr
            else:
                exp_r = np.exp(-r)
                C = exp_r.copy()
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

            if kernel == "m52":
                G = W * (FIVE_THIRDS * (1.0 + sr) * exp_sr)
            else:
                pos = D2 > 1e-24
                r_safe = np.where(pos, r, 1.0)
                G = W * np.where(pos, exp_r / r_safe, 0.0)
            g_log_l = np.tensordot(G, d_sq, axes=([0, 1], [0, 1])) * inv_l2
            g_theta0 = float(np.sum(g_log_l))
            g_delta = g_log_l
            g_log_eta = eta_cur * float(np.trace(W))

            dt = theta0 - log_l0_k
            de = log_eta - MU_LOG_ETA
            d2_ard = delta * delta
            nll += (
                0.5 * (dt / SIGMA_THETA) ** 2
                + 0.5 * (ARD_DF + 1.0) * float(np.sum(np.log1p(d2_ard / ARD_DENOM)))
                + 0.5 * (de / SIGMA_LOG_ETA) ** 2
            )
            g_theta0 += dt / (SIGMA_THETA * SIGMA_THETA)
            g_delta = g_delta + ((ARD_DF + 1.0) * delta) / (ARD_DENOM + d2_ard)
            g_log_eta += de / (SIGMA_LOG_ETA * SIGMA_LOG_ETA)

            grad = np.empty(d + 2, dtype=float)
            grad[0] = g_theta0
            grad[1 : 1 + d] = g_delta
            grad[1 + d] = g_log_eta
            return nll, grad

        ard_bounds = [theta_bounds] + [(-4.0, 5.0)] * d + [LOG_ETA_BOUNDS]
        maxiter_ard = 30 if d <= 50 else 18

        x0_iso = np.zeros(d + 2, dtype=float)
        x0_iso[0] = best_iso[0]
        x0_iso[1 + d] = best_iso[1]
        ard_starts = [x0_iso]
        if float(best_iso[1]) > math.log(0.015):
            x0_low = np.zeros(d + 2, dtype=float)
            x0_low[0] = min(max(log_l0_k - 0.5, theta_bounds[0]), theta_bounds[1])
            x0_low[1 + d] = MU_LOG_ETA
            ard_starts.append(x0_low)

        for x0_ard in ard_starts:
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
                    best_val = val_ard
                    best_ard = np.asarray(res_ard.x, dtype=float)
                    theta0_best = float(best_ard[0])
                    delta_best = best_ard[1 : 1 + d].copy()
                    log_l = theta0_best + delta_best
                    eta = math.exp(float(best_ard[1 + d]))
            except Exception:
                pass

    inv_l = np.exp(-log_l)
    if d_sq is not None:
        D2 = np.maximum(d_sq @ (inv_l * inv_l), 0.0)
    else:
        D2 = np.maximum(d_sq_sum * float(inv_l[0] * inv_l[0]), 0.0)
    R = _kernel_corr(D2, kernel)
    L, eta_eff = _cholesky_safe(R, eta)

    uy = solve_triangular(L, y, lower=True)
    u1 = solve_triangular(L, ones, lower=True)
    s11 = float(np.dot(u1, u1))
    m_hat = float(np.dot(u1, uy)) / s11
    ur = uy - m_hat * u1
    sf2 = max(float(np.dot(ur, ur)) / nu, 1e-12)
    alpha = solve_triangular(L, ur, lower=True, trans="T")
    mu_obs = y - eta_eff * alpha

    dt_f = theta0_best - log_l0_k
    de_f = math.log(max(eta_eff, 1e-12)) - MU_LOG_ETA
    nll_final = (
        0.5 * nu * math.log(sf2)
        + float(np.sum(np.log(np.diag(L))))
        + 0.5 * math.log(s11)
        + 0.5 * (dt_f / SIGMA_THETA) ** 2
        + 0.5 * (ARD_DF + 1.0) * float(np.sum(np.log1p((delta_best * delta_best) / ARD_DENOM)))
        + 0.5 * (de_f / SIGMA_LOG_ETA) ** 2
    )
    if not np.isfinite(nll_final):
        nll_final = 1e12

    return {
        "Xo": Xo,
        "inv_l": inv_l,
        "L": L,
        "u1": u1,
        "ur": ur,
        "s11": s11,
        "m_hat": m_hat,
        "sf2": sf2,
        "mu_obs": mu_obs,
        "nll": nll_final,
        "nu": nu,
        "kernel": kernel,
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
    kernel = gp["kernel"]

    mu = np.empty(m, dtype=float)
    scale = np.empty(m, dtype=float)
    for start in range(0, m, PRED_BATCH):
        end = min(start + PRED_BATCH, m)
        Xps = Xp[start:end] * inv_l[None, :]
        xps_norm2 = np.sum(Xps * Xps, axis=1)
        D2 = xps_norm2[:, None] + xos_norm2[None, :] - 2.0 * (Xps @ Xos.T)
        K_star = _kernel_corr(D2, kernel)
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


def _bma_log_ei(views, y, max_pred_models, stall):
    fitted = []
    for Xo_v, Xp_v, d_sq_v, d_sq_sum_v, _, log_l0_v in views:
        for kernel in ("m52", "m12"):
            gp = _fit_gp(Xo_v, d_sq_v, d_sq_sum_v, y, log_l0_v, kernel)
            fitted.append((gp, Xp_v))

    nlls = np.array([gp["nll"] for gp, _ in fitted], dtype=float)
    min_nll = float(np.min(nlls))
    log_w_unnorm = -(nlls - min_nll)
    lse = float(np.log(np.sum(np.exp(log_w_unnorm))))
    log_w = log_w_unnorm - lse
    weights = np.exp(log_w)

    k = len(y)
    mu_obs_bma = np.zeros(k, dtype=float)
    for (gp, _), w in zip(fitted, weights):
        mu_obs_bma += float(w) * gp["mu_obs"]
    f_best_mu = float(np.max(mu_obs_bma))
    f_best_obs = max(f_best_mu, float(np.max(y)))
    if stall <= 0:
        f_best = f_best_mu
    elif stall == 1:
        f_best = 0.5 * (f_best_mu + f_best_obs)
    else:
        f_best = f_best_obs

    order = np.argsort(-weights)
    kept_idx = [int(order[0])]
    for idx in order[1:]:
        if len(kept_idx) >= max_pred_models:
            break
        if weights[idx] >= BMA_WEIGHT_FLOOR:
            kept_idx.append(int(idx))

    kept_lw = log_w[kept_idx]
    max_klw = float(np.max(kept_lw))
    kept_lse = float(np.log(np.sum(np.exp(kept_lw - max_klw)))) + max_klw
    kept_lw = kept_lw - kept_lse

    kappa = _exploration_kappa(stall)
    if kappa <= 0.0:
        log_ei_bma = None
        for lw, idx in zip(kept_lw, kept_idx):
            gp, Xp_v = fitted[idx]
            mu, sc = _predict_gp(gp, Xp_v)
            lei = _student_t_log_ei(mu, sc, f_best, gp["nu"])
            term = float(lw) + lei
            if log_ei_bma is None:
                log_ei_bma = term
            else:
                log_ei_bma = np.logaddexp(log_ei_bma, term)
        return log_ei_bma

    preds = []
    for lw, idx in zip(kept_lw, kept_idx):
        gp, Xp_v = fitted[idx]
        mu, sc = _predict_gp(gp, Xp_v)
        preds.append((float(lw), mu, sc, gp["nu"]))

    m_pend = len(preds[0][1])
    mu_mix = np.zeros(m_pend, dtype=float)
    for lw, mu, _, _ in preds:
        mu_mix += math.exp(lw) * mu
    var_mix = np.zeros(m_pend, dtype=float)
    for lw, mu, sc, _ in preds:
        diff_m = mu - mu_mix
        var_mix += math.exp(lw) * (sc * sc + diff_m * diff_m)
    s_ref = math.sqrt(max(float(np.mean(var_mix)), 0.0))
    if not math.isfinite(s_ref):
        s_ref = 0.0
    tau = f_best + kappa * s_ref

    log_ei_bma = None
    for lw, mu, sc, nu in preds:
        lei = _student_t_log_ei(mu, sc, tau, nu)
        term = lw + lei
        if log_ei_bma is None:
            log_ei_bma = term
        else:
            log_ei_bma = np.logaddexp(log_ei_bma, term)
    return log_ei_bma


def _space_filling_pick(views, rng):
    m = views[0][1].shape[0]
    var_total = np.zeros(m, dtype=float)
    for Xo_v, Xp_v, _, d_sq_sum_v, l0_v, _ in views:
        k = Xo_v.shape[0]
        inv_l = 1.0 / max(l0_v, 1e-3)
        D2_oo = d_sq_sum_v * (inv_l * inv_l)
        R = _kernel_corr(D2_oo, "m52")
        L, _ = _cholesky_safe(R, 1e-4)
        ones = np.ones(k, dtype=float)
        u1 = solve_triangular(L, ones, lower=True)
        s11 = float(np.dot(u1, u1))

        Xos = Xo_v * inv_l
        xos_norm2 = np.sum(Xos * Xos, axis=1)
        var = np.empty(m, dtype=float)
        for start in range(0, m, PRED_BATCH):
            end = min(start + PRED_BATCH, m)
            Xps = Xp_v[start:end] * inv_l
            xps_norm2 = np.sum(Xps * Xps, axis=1)
            D2 = xps_norm2[:, None] + xos_norm2[None, :] - 2.0 * (Xps @ Xos.T)
            K_star = _kernel_corr(D2, "m52")
            V = solve_triangular(L, K_star.T, lower=True)
            v2 = np.sum(V * V, axis=0)
            u1v = u1 @ V
            var[start:end] = np.maximum(1.0 - v2 + ((1.0 - u1v) ** 2) / s11, 0.0)
        var_total += var

    idx = _select_argmax(var_total, rng)
    if idx is not None:
        return idx
    return int(rng.integers(m))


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
    views = _build_views(Xo_act, Xp_act)

    y_val, y_rank = _transform_targets(y)
    if y_val is None:
        return _space_filling_pick(views, rng)

    stall = _count_stall(y_val)
    max_pred_models = 4 if m <= 20000 else 2

    try:
        score = _bma_log_ei(views, y_val, max_pred_models, stall)

        corr = float(np.dot(y_val, y_rank)) / float(k)
        if corr < 0.995:
            score_r = _bma_log_ei(views, y_rank, max_pred_models, stall)
            score = 0.5 * (score + score_r)

        idx = _select_argmax(score, rng)
        if idx is not None:
            return idx
    except Exception:
        pass

    return _space_filling_pick(views, rng)

DEVELOPMENT EVIDENCE (dev tasks only; these tasks are never used for selection or test)
Current policy: mean dev score 0.9487 over 12 tasks x 3 starts. Policy failures: 0 episodes. CPU/decision mean 0.036s, max 0.101s.
Branch history: G1 promoted; G2 rejected; G3 promoted; G4 promoted
Previous attempts in this line of work (what was tried, in the proposer's own words):
  G2 rejected (dev 0.9590): Diagnosis: Traces of the two lowest-scoring dev tasks expose severe input-coordinate compression from linear [0, 1] scaling of skewed/log-scale hyperparameters. On D08 (0.787), x[1] is compressed to 0.00 on 24/30 points while sparse points reach 0.95; distinct configs at [0.98, 0.00] and [0.00, 0.00] oscillate between y=1.0 and y=0.6533 below the GP's ARD lengthscale floor, inflating noise eta, wh
  G3 promoted (dev 0.9489): Diagnosis: G1 commits to one rigid structural inductive bias—a smooth C^2 Matérn-5/2 GP on unstandardized raw [0,1] inputs with quadratic ARD shrinkage from a single isotropic start. This causes three linked failures visible in dev: (1) on compressed/skewed features (D08 x[1], D11 x[1..2]), raw linear distance aliases distinct configs near 0, inflating eta and stalling search for 15-25 trials; (2)
  G4 promoted (dev 0.9487): Diagnosis: G3 excels on smooth and skewed tasks (0.973-0.999) but suffers a coupled acquisition failure on plateaued and multimodal discrete-branch tasks (D11 0.827, D02 0.847, D03 0.913, D07 0.940):
1. Plug-in incumbent collapse: G3 sets f_best = max(mu_obs_bma). Under high effective noise from non-stationarity or sharp peaks, mu_obs shrinks isolated records (D11 init 4: 0.717) below the mean of 
Previous attempt: promoted. beat the current policy on held-out selection tasks
  Its dev score was 0.9487; policy failures 0.

Per task (alias | n configs | d features | mean score | incumbent after trials 1,3,5,10,15,20,25,... averaged over starts | failures):
D01 | n=296 | d=3 | 0.994 | 0.882 0.997 1.000 1.000 1.000 1.000 1.000 | 0
D02 | n=9874 | d=8 | 0.856 | 0.769 0.782 0.829 0.843 0.884 0.889 0.912 | 0
D03 | n=5971 | d=6 | 0.898 | 0.707 0.770 0.770 0.875 0.988 1.000 1.000 | 0
D04 | n=970 | d=6 | 0.981 | 0.928 0.928 0.955 0.989 1.000 1.000 1.000 | 0
D05 | n=99 | d=2 | 0.924 | 0.053 0.667 1.000 1.000 1.000 1.000 1.000 | 0
D06 | n=112 | d=8 | 0.999 | 0.972 1.000 1.000 1.000 1.000 1.000 1.000 | 0
D07 | n=8793 | d=10 | 0.945 | 0.806 0.822 0.846 0.963 0.994 0.994 0.994 | 0
D08 | n=483 | d=2 | 0.973 | 0.667 1.000 1.000 1.000 1.000 1.000 1.000 | 0
D09 | n=2618 | d=18 | 0.994 | 0.987 0.987 0.991 0.994 0.995 0.996 0.997 | 0
D10 | n=1979 | d=10 | 0.995 | 0.982 0.990 0.994 0.996 0.996 0.998 0.998 | 0
D11 | n=200 | d=9 | 0.833 | 0.821 0.821 0.821 0.821 0.845 0.845 0.845 | 0
D12 | n=672 | d=9 | 0.994 | 0.964 0.973 0.987 0.999 0.999 0.999 0.999 | 0

Failures of the current policy (first 3):
  none

Example traces (first start of the two lowest-scoring dev tasks). Each step: trial, chosen config (first 6 features), recorded score.
D11 (score 0.821; best possible normalized 1.000):
  init 1: x=[0.32, 0.00, 0.00, 0.28, 0.13, 1.00] y=0.705 (norm 0.571)
  init 2: x=[0.85, 0.00, 0.00, 0.37, 0.81, 1.00] y=0.7084 (norm 0.643)
  init 3: x=[0.74, 0.00, 0.01, 0.35, 0.10, 0.00] y=0.7153 (norm 0.786)
  init 4: x=[0.20, 0.00, 0.00, 0.23, 0.86, 1.00] y=0.717 (norm 0.821)
  init 5: x=[0.62, 0.00, 0.01, 0.10, 0.88, 1.00] y=0.6775 (norm 0.000)
  trial 1: x=[0.00, 1.00, 0.00, 0.34, 0.20, 1.00] y=0.7101 (norm 0.679)
  trial 2: x=[0.06, 0.00, 0.01, 0.52, 0.99, 1.00] y=0.693 (norm 0.321)
  trial 3: x=[0.14, 0.00, 0.00, 0.10, 0.93, 1.00] y=0.6913 (norm 0.286)
  trial 4: x=[0.39, 0.00, 0.01, 0.30, 0.87, 1.00] y=0.6827 (norm 0.107)
  trial 5: x=[0.73, 0.00, 0.00, 0.59, 0.12, 0.00] y=0.7136 (norm 0.750)
  trial 6: x=[0.89, 0.00, 0.00, 0.28, 0.17, 0.00] y=0.7067 (norm 0.607)
  trial 7: x=[0.58, 0.00, 0.00, 0.46, 0.20, 0.00] y=0.7136 (norm 0.750)
  trial 8: x=[0.12, 0.00, 0.00, 0.59, 0.08, 0.00] y=0.7136 (norm 0.750)
  trial 9: x=[0.56, 0.00, 0.00, 0.26, 0.02, 0.00] y=0.705 (norm 0.571)
  trial 10: x=[0.79, 0.00, 0.00, 0.58, 0.23, 0.00] y=0.7136 (norm 0.750)
  trial 11: x=[0.05, 0.00, 0.00, 0.21, 0.75, 0.00] y=0.7015 (norm 0.500)
  trial 12: x=[0.26, 0.00, 0.00, 0.54, 0.01, 0.00] y=0.7136 (norm 0.750)
  trial 13: x=[0.42, 0.00, 0.00, 0.38, 0.17, 0.00] y=0.717 (norm 0.821)
  trial 14: x=[0.33, 0.00, 0.01, 0.40, 0.93, 0.00] y=0.693 (norm 0.321)
  trial 15: x=[0.24, 0.00, 0.00, 0.41, 0.01, 0.00] y=0.7136 (norm 0.750)
  trial 16: x=[0.68, 0.00, 0.00, 0.32, 0.10, 0.00] y=0.705 (norm 0.571)
  trial 17: x=[0.57, 0.00, 0.00, 0.37, 0.02, 1.00] y=0.7136 (norm 0.750)
  trial 18: x=[0.12, 0.00, 0.00, 0.36, 0.16, 0.00] y=0.7136 (norm 0.750)
  trial 19: x=[0.87, 0.00, 0.00, 0.21, 0.70, 1.00] y=0.6827 (norm 0.107)
  trial 20: x=[0.01, 0.00, 0.00, 0.59, 0.24, 0.00] y=0.7136 (norm 0.750)
  trial 21: x=[0.27, 0.00, 0.00, 0.45, 0.35, 0.00] y=0.7101 (norm 0.679)
  trial 22: x=[0.90, 0.00, 0.01, 0.45, 0.08, 1.00] y=0.7136 (norm 0.750)
  trial 23: x=[0.88, 0.00, 0.00, 0.52, 0.04, 1.00] y=0.7136 (norm 0.750)
  trial 24: x=[0.39, 0.00, 0.01, 0.50, 0.04, 1.00] y=0.7136 (norm 0.750)
  trial 25: x=[0.49, 0.00, 0.00, 0.59, 0.30, 1.00] y=0.7136 (norm 0.750)
D02 (score 0.881; best possible normalized 1.000):
  init 1: x=[0.05, 0.25, 0.00, 0.00, 1.00, 1.00] y=0.731 (norm 0.486)
  init 2: x=[0.23, 0.39, 0.00, 0.00, 1.00, 1.00] y=0.753 (norm 0.792)
  init 3: x=[0.46, 0.00, 1.00, 0.80, 0.00, 0.00] y=0.71 (norm 0.194)
  init 4: x=[0.38, 0.00, 1.00, 0.40, 0.00, 0.00] y=0.734 (norm 0.528)
  init 5: x=[0.57, 0.00, 1.00, 1.00, 0.00, 0.00] y=0.709 (norm 0.181)
  trial 1: x=[0.66, 0.85, 0.00, 0.00, 1.00, 1.00] y=0.698 (norm 0.028)
  trial 2: x=[0.00, 0.00, 1.00, 0.00, 1.00, 0.00] y=0.746 (norm 0.694)
  trial 3: x=[0.00, 0.00, 1.00, 0.00, 1.00, 0.00] y=0.712 (norm 0.222)
  trial 4: x=[0.53, 0.00, 1.00, 0.00, 1.00, 0.00] y=0.75 (norm 0.750)
  trial 5: x=[1.00, 0.00, 1.00, 0.00, 1.00, 0.00] y=0.744 (norm 0.667)
  trial 6: x=[0.30, 0.48, 0.00, 0.00, 1.00, 1.00] y=0.732 (norm 0.500)
  trial 7: x=[1.00, 0.36, 0.00, 0.00, 1.00, 1.00] y=0.75 (norm 0.750)
  trial 8: x=[0.91, 0.15, 0.00, 0.00, 1.00, 1.00] y=0.754 (norm 0.806)
  trial 9: x=[1.00, 0.18, 0.00, 0.00, 1.00, 1.00] y=0.756 (norm 0.833)
  trial 10: x=[0.96, 0.23, 0.00, 0.00, 1.00, 1.00] y=0.752 (norm 0.778)
  trial 11: x=[0.99, 0.16, 0.00, 0.00, 1.00, 1.00] y=0.751 (norm 0.764)
  trial 12: x=[0.69, 0.15, 0.00, 0.00, 1.00, 1.00] y=0.75 (norm 0.750)
  trial 13: x=[1.00, 0.00, 1.00, 0.00, 1.00, 0.00] y=0.733 (norm 0.514)
  trial 14: x=[0.67, 0.30, 0.00, 0.00, 1.00, 1.00] y=0.765 (norm 0.958)
  trial 15: x=[0.63, 0.30, 0.00, 0.00, 1.00, 1.00] y=0.762 (norm 0.917)
  trial 16: x=[0.70, 0.29, 0.00, 0.00, 1.00, 1.00] y=0.757 (norm 0.847)
  trial 17: x=[0.64, 0.33, 0.00, 0.00, 1.00, 1.00] y=0.756 (norm 0.833)
  trial 18: x=[0.56, 0.26, 0.00, 0.00, 1.00, 1.00] y=0.752 (norm 0.778)
  trial 19: x=[0.05, 1.00, 0.00, 0.00, 1.00, 1.00] y=0.7 (norm 0.056)
  trial 20: x=[0.69, 0.31, 0.00, 0.00, 1.00, 1.00] y=0.751 (norm 0.764)
  trial 21: x=[1.00, 0.00, 1.00, 0.40, 0.00, 0.00] y=0.714 (norm 0.250)
  trial 22: x=[1.00, 0.50, 0.00, 0.00, 1.00, 1.00] y=0.724 (norm 0.389)
  trial 23: x=[0.47, 0.32, 0.00, 0.00, 1.00, 1.00] y=0.745 (norm 0.681)
  trial 24: x=[0.75, 0.24, 0.00, 0.00, 1.00, 1.00] y=0.763 (norm 0.931)
  trial 25: x=[0.33, 0.15, 0.00, 0.00, 1.00, 1.00] y=0.744 (norm 0.667)
