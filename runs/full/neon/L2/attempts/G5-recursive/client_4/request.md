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

Goal of each revision: raise the average anytime score on unseen tasks, not on the traces you were shown.

1. Diagnose before editing.
   - Separate crashes, timeouts and invalid indices from weak search decisions. Fix failures first.
   - Inspect per-task incumbent curves and traces to locate where ground is lost:
     * Early trials: slow climb after warm start, flat/tied initial targets, or over-exploration.
     * Mid/late trials: stalling on discrete plateaus or local modes, or under-exploring unobserved feature slices.
     * Geometry and scale: skewed features compressed near 0 or 1, columns constant in observed rows but active in pending rows, mixed binary/ordinal/continuous spaces, high dimension, tiny target ranges, heavy skew, or extreme low outliers.
   - Separate surrogate misspecification (wrong input warping, kernel smoothness, noise floor, hyperparameter overfitting at small k, missing interactions) from acquisition failure (myopia, underflow, poorly calibrated uncertainty or exploration schedule).
   - Check per-task breadth, not just the mean. A change that helps a few tasks while hurting many is likely overfit.

2. Form one hypothesis and make one coherent change.
   - State the exact mechanism linking the observed failure to the proposed change.
   - Prefer scale-invariant, dimension-aware, principled improvements (e.g., marginal-likelihood model averaging, proper priors, better uncertainty quantification, non-myopic or portfolio acquisitions) over ad-hoc heuristics or tuned thresholds.
   - Keep every constant justified by geometry or statistical principles independent of the shown tasks.

3. Respect resource and correctness limits without execution tools.
   - Keep cost linear in pending rows m and small in observed rows k; chunk large m so memory and CPU stay well below 1.0 s even at m > 20,000 and large d.
   - Mentally verify every array shape, analytical gradient sign, Cholesky fallback, tie-break, determinism from seed, and edge case (m=1, d=1, all-constant features or targets, exact duplicates, extreme floats).

4. Make a falsifiable prediction.
   - Specify which trial ranges or task regimes should improve, roughly by how much, and what outcome would falsify the hypothesis.

5. Refine these instructions only when a recurring methodological blind spot appears. Keep them concise, general, and free of task-specific facts.

=== CURRENT POLICY (policy.py) ===
"""Generation 1 search policy: Dual-geometry ARD Matérn-5/2 GP with Log-EI.

Replaces 1-NN epsilon-greedy with a calibrated Bayesian optimization policy designed for
anytime performance across heterogeneous tabular ML search spaces:
  1. Unsupervised empirical-CDF (mid-rank) feature view alongside the raw [0, 1] view,
     combined via exact Bayesian Model Averaging over their REML MAP log-posteriors.
     Recovers log-spacing on skewed features while preserving binary/one-hot columns.
  2. Monotonic hybrid target warp (50/50 normal-score and smooth lower-tail-compressed
     standardization) that suppresses catastrophic low outliers and flat floors while
     preserving strong positive breakthroughs.
  3. Dimension-scaled ARD Matérn-5/2 GP (Hvarfner-style sqrt(d) lengthscale prior) fitted
     by REML with analytical gradients, Universal Kriging mean/variance, and multi-start
     L-BFGS-B anchored by a fast isotropic pre-fit.
  4. Numerically stable Log-EI with plug-in denoised incumbent, maximin fallback when all
     observed targets are tied, and a gentle stagnation-triggered exploration offset.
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


def _fit_gp(Xo, y, rng):
    k, d = Xo.shape
    ones = np.ones(k, dtype=np.float64)
    eye = np.eye(k, dtype=np.float64)

    D = np.empty((d, k, k), dtype=np.float64)
    for j in range(d):
        diff = Xo[:, j:j + 1] - Xo[:, j:j + 1].T
        D[j] = diff * diff
    D_flat = D.reshape(d, k * k)
    D_sum = np.sum(D, axis=0)

    # Dimension-scaled log-lengthscale prior so typical pairwise r is O(1) for any d.
    mu_ell = math.log(0.6 * math.sqrt(float(d)))
    sig_ell = 1.25
    inv_sig_ell2 = 1.0 / (sig_ell * sig_ell)
    mu_sf2 = 0.0
    inv_sig_sf2 = 1.0 / (1.5 * 1.5)
    mu_sn2 = math.log(1e-3)
    inv_sig_sn2 = 1.0 / (2.5 * 2.5)

    lb_ell = math.log(0.02)
    ub_ell = math.log(50.0 * math.sqrt(float(d)))
    lb_sf2, ub_sf2 = math.log(0.05), math.log(20.0)
    lb_sn2, ub_sn2 = math.log(1e-5), math.log(2.0)

    def _eval_reml(r2, sf2, sn2):
        r = np.sqrt(np.maximum(r2, 0.0))
        a = _SQRT_5 * r
        exp_a = np.exp(-a)
        K_sig = sf2 * (1.0 + a + (5.0 / 3.0) * r2) * exp_a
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
        return nlml, L, K_sig, a, exp_a, Ki_1, s11, m_hat, alpha, cur_jitter

    # Step 1: Fast 3-parameter isotropic pre-fit to anchor ARD optimization.
    def iso_obj_grad(p):
        log_ell, log_sf2, log_sn2 = float(p[0]), float(p[1]), float(p[2])
        inv_ell2 = math.exp(-2.0 * log_ell)
        sf2 = math.exp(log_sf2)
        sn2 = math.exp(log_sn2)
        out = _eval_reml(D_sum * inv_ell2, sf2, sn2)
        if out is None:
            return 1e12, np.zeros(3, dtype=np.float64)
        nlml, L, K_sig, a, exp_a, Ki_1, s11, _, alpha, _ = out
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
        out = _eval_reml(r2, sf2, sn2)
        if out is None:
            return 1e12, np.zeros(d + 2, dtype=np.float64)
        nlml, L, K_sig, a, exp_a, Ki_1, s11, _, alpha, _ = out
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
        rand_ell = np.clip(mu_ell + rng.normal(0.0, 0.6, size=d), lb_ell, ub_ell)
        starts.append(np.concatenate((rand_ell, [0.0, math.log(5e-2)])))

    best_theta = starts[0].copy()
    best_obj, _ = ard_obj_grad(best_theta)
    max_it = 45 if d <= 30 else 30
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

    ell = np.exp(best_theta[:d])
    inv_ell2 = np.exp(-2.0 * best_theta[:d])
    sf2 = math.exp(float(best_theta[d]))
    sn2 = math.exp(float(best_theta[d + 1]))
    r2 = (inv_ell2 @ D_flat).reshape(k, k)
    out = _eval_reml(r2, sf2, sn2)
    if out is None:
        return None
    _, L, _, _, _, Ki_1, s11, m_hat, alpha, cur_jitter = out

    # Plug-in denoised incumbent: mu(X_obs) = y - (sn2 + jitter) * alpha.
    mu_obs = y - (sn2 + cur_jitter) * alpha
    f_best = float(np.max(mu_obs))

    return {
        "Xo": Xo,
        "ell": ell,
        "sf2": sf2,
        "L": L,
        "alpha": alpha,
        "Ki_1": Ki_1,
        "s11": s11,
        "m_hat": m_hat,
        "f_best": f_best,
        "log_post": -best_obj,
    }


def _predict_gp(gp, Xp):
    Xo = gp["Xo"]
    ell = gp["ell"]
    sf2 = gp["sf2"]
    L0 = gp["L"][0]
    alpha = gp["alpha"]
    Ki_1 = gp["Ki_1"]
    s11 = gp["s11"]
    m_hat = gp["m_hat"]

    x_mean = np.mean(Xo, axis=0)
    Xo_s = (Xo - x_mean) / ell
    Xo_n2 = np.sum(Xo_s * Xo_s, axis=1)

    m = Xp.shape[0]
    mu = np.empty(m, dtype=np.float64)
    sigma = np.empty(m, dtype=np.float64)
    chunk = 16384

    for start in range(0, m, chunk):
        end = min(start + chunk, m)
        Xp_s = (Xp[start:end] - x_mean) / ell
        Xp_n2 = np.sum(Xp_s * Xp_s, axis=1)
        r2 = Xp_n2[:, None] + Xo_n2[None, :] - 2.0 * (Xp_s @ Xo_s.T)
        np.maximum(r2, 0.0, out=r2)
        r = np.sqrt(r2)
        a = _SQRT_5 * r
        K_star = sf2 * (1.0 + a + (5.0 / 3.0) * r2) * np.exp(-a)

        mu[start:end] = m_hat + K_star @ alpha
        v = solve_triangular(L0, K_star.T, lower=True, check_finite=False)
        var = sf2 - np.sum(v * v, axis=0)
        u = 1.0 - (K_star @ Ki_1)
        var = var + (u * u) / s11
        sigma[start:end] = np.sqrt(np.maximum(var, 1e-12))

    return mu, sigma


def _log_ei(mu, sigma, f_best, xi=0.0):
    sigma = np.maximum(sigma, 1e-12)
    z = (mu - f_best - xi) / sigma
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

    # Gentle stagnation-triggered exploration offset in standardized target units.
    first_best = int(np.argmax(y >= y_max - tol))
    stall = (k - 1) - first_best
    if 9 <= k <= 25 and stall >= 4:
        xi = min(0.20, 0.05 * float(stall - 3))
    else:
        xi = 0.0

    # Fit raw view only when rank transform meaningfully alters feature geometry.
    probe_idx = np.linspace(0, m - 1, min(m, 2048), dtype=np.intp)
    diff_obs = float(np.max(np.abs(Xo_rank - Xo_raw)))
    diff_pend = float(np.max(np.abs(Xp_rank[probe_idx] - Xp_raw[probe_idx])))
    use_dual = max(diff_obs, diff_pend) > 0.05

    gp_rank = _fit_gp(Xo_rank, y_t, rng)
    gp_raw = _fit_gp(Xo_raw, y_t, rng) if use_dual else None

    if gp_rank is None and gp_raw is None:
        return _maximin_pick(Xo_rank, Xp_rank, rng)

    if gp_rank is not None and gp_raw is not None:
        lp1 = gp_rank["log_post"]
        lp2 = gp_raw["log_post"]
        if lp1 - lp2 > 20.0:
            mu1, sig1 = _predict_gp(gp_rank, Xp_rank)
            score = _log_ei(mu1, sig1, gp_rank["f_best"], xi=xi)
        elif lp2 - lp1 > 20.0:
            mu2, sig2 = _predict_gp(gp_raw, Xp_raw)
            score = _log_ei(mu2, sig2, gp_raw["f_best"], xi=xi)
        else:
            lp_max = max(lp1, lp2)
            w1 = math.exp(lp1 - lp_max)
            w2 = math.exp(lp2 - lp_max)
            w_sum = w1 + w2
            log_w1 = math.log(w1 / w_sum)
            log_w2 = math.log(w2 / w_sum)
            mu1, sig1 = _predict_gp(gp_rank, Xp_rank)
            mu2, sig2 = _predict_gp(gp_raw, Xp_raw)
            lei1 = _log_ei(mu1, sig1, gp_rank["f_best"], xi=xi)
            lei2 = _log_ei(mu2, sig2, gp_raw["f_best"], xi=xi)
            score = np.logaddexp(log_w1 + lei1, log_w2 + lei2)
    elif gp_rank is not None:
        mu1, sig1 = _predict_gp(gp_rank, Xp_rank)
        score = _log_ei(mu1, sig1, gp_rank["f_best"], xi=xi)
    else:
        mu2, sig2 = _predict_gp(gp_raw, Xp_raw)
        score = _log_ei(mu2, sig2, gp_raw["f_best"], xi=xi)

    if not np.all(np.isfinite(score)):
        score = np.where(np.isfinite(score), score, -1e300)
    max_s = float(np.max(score))
    ties = np.flatnonzero(score >= max_s - 1e-12 * max(1.0, abs(max_s)))
    if len(ties) == 1:
        return int(ties[0])
    if len(ties) == 0:
        return int(np.argmax(score))
    return int(rng.choice(ties))

DEVELOPMENT EVIDENCE (dev tasks only; these tasks are never used for selection or test)
Current policy: mean dev score 0.9585 over 12 tasks x 3 starts. Policy failures: 0 episodes. CPU/decision mean 0.020s, max 0.046s.
Branch history: G1 promoted; G2 rejected; G3 rejected; G4 rejected
Previous attempts in this line of work (what was tried, in the proposer's own words):
  G2 rejected (dev 0.9570): Failure diagnosed: G1 suffers from premature local-mode and plateau lock-in driven by three coupled flaws visible in the lowest-scoring dev traces (D02: 0.839, D03: 0.910, D11: 0.922, D04: 0.963):
1. Adaptive-sampling target collapse: Once BO clusters >50% of samples near a local peak (D02 trials 7-25), G1's 50% rank-Gaussian and median-scaled tanh transform collapse scale=y_max-median(y) to local
  G3 rejected (dev 0.9589): Failure diagnosed: G1 collapses posterior uncertainty in two coupled places that cause lock-in on noisy/conditional spaces (D02: 0.839, stuck 19 trials in one slice before target-median collapse even occurred), early plateau stalls (D03: 0.910, D04: 0.963), and slow high-d discovery (D11: 0.922, D07: 0.953):
1. Plug-in noisy incumbent bug: G1 sets f_best = max(mu_obs) and uses marginal sigma(x) in
  G4 rejected (dev 0.9601): Failure diagnosed: G1 suffers from 1-step Expected Improvement myopia that traps search in local modes and flat plateaus (accounting for most remaining regret on D02, D03, D04, and D11):
1. Quantitative EI lock-in: Near an already-explored local basin or plateau where mu ≈ f_best and sigma ≈ 0.35, EI(xi=0) ≈ 0.14 dominates an unexplored region where mu reverts toward m_hat (z ≈ -1.2, sigma ≈ 0.90,
Previous attempt: rejected. valid but did not beat the current policy on held-out selection tasks
  Its dev score was 0.9601; policy failures 0.

Per task (alias | n configs | d features | mean score | incumbent after trials 1,3,5,10,15,20,25,... averaged over starts | failures):
D01 | n=296 | d=3 | 0.984 | 0.832 0.930 0.979 1.000 1.000 1.000 1.000 | 0
D02 | n=9874 | d=8 | 0.839 | 0.769 0.787 0.829 0.833 0.856 0.856 0.870 | 0
D03 | n=5971 | d=6 | 0.910 | 0.660 0.660 0.741 0.983 1.000 1.000 1.000 | 0
D04 | n=970 | d=6 | 0.963 | 0.910 0.910 0.910 0.951 1.000 1.000 1.000 | 0
D05 | n=99 | d=2 | 0.949 | 0.123 0.947 1.000 1.000 1.000 1.000 1.000 | 0
D06 | n=112 | d=8 | 0.998 | 0.963 1.000 1.000 1.000 1.000 1.000 1.000 | 0
D07 | n=8793 | d=10 | 0.953 | 0.800 0.839 0.948 0.968 0.977 0.990 0.995 | 0
D08 | n=483 | d=2 | 1.000 | 1.000 1.000 1.000 1.000 1.000 1.000 1.000 | 0
D09 | n=2618 | d=18 | 0.995 | 0.987 0.992 0.994 0.994 0.996 0.997 0.997 | 0
D10 | n=1979 | d=10 | 0.995 | 0.982 0.990 0.993 0.993 0.998 0.999 0.999 | 0
D11 | n=200 | d=9 | 0.922 | 0.821 0.881 0.893 0.905 0.929 0.976 0.988 | 0
D12 | n=672 | d=9 | 0.994 | 0.964 0.984 0.993 0.997 0.998 0.998 0.999 | 0

Failures of the current policy (first 3):
  none

Example traces (first start of the two lowest-scoring dev tasks). Each step: trial, chosen config (first 6 features), recorded score.
D02 (score 0.821; best possible normalized 1.000):
  init 1: x=[0.05, 0.25, 0.00, 0.00, 1.00, 1.00] y=0.731 (norm 0.486)
  init 2: x=[0.23, 0.39, 0.00, 0.00, 1.00, 1.00] y=0.753 (norm 0.792)
  init 3: x=[0.46, 0.00, 1.00, 0.80, 0.00, 0.00] y=0.71 (norm 0.194)
  init 4: x=[0.38, 0.00, 1.00, 0.40, 0.00, 0.00] y=0.734 (norm 0.528)
  init 5: x=[0.57, 0.00, 1.00, 1.00, 0.00, 0.00] y=0.709 (norm 0.181)
  trial 1: x=[0.34, 0.66, 0.00, 0.00, 1.00, 1.00] y=0.7 (norm 0.056)
  trial 2: x=[1.00, 0.39, 0.00, 0.00, 1.00, 1.00] y=0.747 (norm 0.708)
  trial 3: x=[0.01, 0.42, 0.00, 0.00, 1.00, 1.00] y=0.753 (norm 0.792)
  trial 4: x=[0.00, 0.00, 1.00, 0.00, 1.00, 0.00] y=0.746 (norm 0.694)
  trial 5: x=[0.98, 1.00, 0.00, 0.00, 1.00, 1.00] y=0.7 (norm 0.056)
  trial 6: x=[1.00, 0.00, 1.00, 0.00, 1.00, 0.00] y=0.733 (norm 0.514)
  trial 7: x=[0.01, 0.38, 0.00, 0.00, 1.00, 1.00] y=0.747 (norm 0.708)
  trial 8: x=[0.36, 0.44, 0.00, 0.00, 1.00, 1.00] y=0.751 (norm 0.764)
  trial 9: x=[0.02, 0.46, 0.00, 0.00, 1.00, 1.00] y=0.745 (norm 0.681)
  trial 10: x=[0.02, 0.40, 0.00, 0.00, 1.00, 1.00] y=0.752 (norm 0.778)
  trial 11: x=[0.33, 0.41, 0.00, 0.00, 1.00, 1.00] y=0.754 (norm 0.806)
  trial 12: x=[0.51, 0.41, 0.00, 0.00, 1.00, 1.00] y=0.752 (norm 0.778)
  trial 13: x=[0.27, 0.41, 0.00, 0.00, 1.00, 1.00] y=0.756 (norm 0.833)
  trial 14: x=[0.24, 0.41, 0.00, 0.00, 1.00, 1.00] y=0.752 (norm 0.778)
  trial 15: x=[0.19, 0.41, 0.00, 0.00, 1.00, 1.00] y=0.757 (norm 0.847)
  trial 16: x=[0.13, 0.41, 0.00, 0.00, 1.00, 1.00] y=0.754 (norm 0.806)
  trial 17: x=[0.10, 0.41, 0.00, 0.00, 1.00, 1.00] y=0.754 (norm 0.806)
  trial 18: x=[0.09, 0.41, 0.00, 0.00, 1.00, 1.00] y=0.752 (norm 0.778)
  trial 19: x=[0.21, 0.40, 0.00, 0.00, 1.00, 1.00] y=0.754 (norm 0.806)
  trial 20: x=[0.28, 0.40, 0.00, 0.00, 1.00, 1.00] y=0.754 (norm 0.806)
  trial 21: x=[0.39, 0.40, 0.00, 0.00, 1.00, 1.00] y=0.756 (norm 0.833)
  trial 22: x=[0.36, 0.40, 0.00, 0.00, 1.00, 1.00] y=0.753 (norm 0.792)
  trial 23: x=[0.32, 0.41, 0.00, 0.00, 1.00, 1.00] y=0.752 (norm 0.778)
  trial 24: x=[0.34, 0.40, 0.00, 0.00, 1.00, 1.00] y=0.756 (norm 0.833)
  trial 25: x=[0.42, 0.40, 0.00, 0.00, 1.00, 1.00] y=0.756 (norm 0.833)
D03 (score 0.942; best possible normalized 1.000):
  init 1: x=[0.08, 0.00, 0.15, 0.96, 0.76, 0.00] y=0.5755 (norm 0.000)
  init 2: x=[0.08, 0.00, 0.61, 0.70, 0.52, 0.00] y=0.7574 (norm 0.660)
  init 3: x=[1.00, 0.00, 0.83, 0.75, 0.07, 0.00] y=0.7574 (norm 0.660)
  init 4: x=[0.17, 0.00, 0.98, 0.94, 0.17, 0.00] y=0.5755 (norm 0.000)
  init 5: x=[0.13, 0.00, 0.90, 0.95, 0.28, 0.00] y=0.5755 (norm 0.000)
  trial 1: x=[1.00, 0.00, 1.00, 0.58, 0.55, 0.00] y=0.7574 (norm 0.660)
  trial 2: x=[0.90, 0.00, 0.07, 0.65, 0.00, 1.00] y=0.7574 (norm 0.660)
  trial 3: x=[0.00, 1.00, 0.07, 0.67, 0.17, 0.00] y=0.7574 (norm 0.660)
  trial 4: x=[0.75, 0.00, 0.19, 0.66, 0.03, 0.00] y=0.7574 (norm 0.660)
  trial 5: x=[0.90, 0.00, 0.31, 0.31, 0.97, 0.00] y=0.8243 (norm 0.903)
  trial 6: x=[0.28, 0.00, 0.44, 0.20, 0.97, 0.00] y=0.8511 (norm 1.000)
  trial 7: x=[0.55, 0.00, 0.22, 0.21, 0.00, 1.00] y=0.8481 (norm 0.989)
  trial 8: x=[0.45, 0.00, 0.88, 0.17, 1.00, 0.00] y=0.8442 (norm 0.975)
  trial 9: x=[0.20, 0.00, 0.17, 0.26, 0.86, 0.00] y=0.8357 (norm 0.944)
  trial 10: x=[0.70, 0.00, 0.95, 0.30, 0.31, 0.00] y=0.8076 (norm 0.842)
  trial 11: x=[0.35, 0.00, 0.47, 0.60, 0.00, 1.00] y=0.7574 (norm 0.660)
  trial 12: x=[0.93, 0.00, 0.31, 1.00, 1.00, 0.00] y=0.5755 (norm 0.000)
  trial 13: x=[0.00, 1.00, 0.10, 0.46, 0.41, 0.00] y=0.7941 (norm 0.793)
  trial 14: x=[0.37, 0.00, 0.00, 0.75, 0.90, 0.00] y=0.7574 (norm 0.660)
  trial 15: x=[0.92, 0.00, 1.00, 0.22, 0.17, 0.00] y=0.7781 (norm 0.735)
  trial 16: x=[0.05, 0.00, 0.76, 0.41, 0.79, 0.00] y=0.8008 (norm 0.818)
  trial 17: x=[0.27, 0.00, 0.42, 0.36, 0.07, 0.00] y=0.7574 (norm 0.660)
  trial 18: x=[0.65, 0.00, 0.14, 0.27, 0.93, 0.00] y=0.833 (norm 0.934)
  trial 19: x=[0.00, 1.00, 0.68, 0.53, 0.90, 0.00] y=0.7574 (norm 0.660)
  trial 20: x=[0.28, 0.00, 0.07, 0.53, 1.00, 0.00] y=0.7574 (norm 0.660)
  trial 21: x=[0.00, 1.00, 0.39, 0.97, 0.00, 1.00] y=0.5755 (norm 0.000)
  trial 22: x=[0.77, 0.00, 0.80, 0.21, 0.72, 0.00] y=0.8409 (norm 0.963)
  trial 23: x=[0.67, 0.00, 0.15, 0.27, 0.93, 0.00] y=0.833 (norm 0.934)
  trial 24: x=[0.00, 1.00, 0.81, 0.80, 0.83, 0.00] y=0.7574 (norm 0.660)
  trial 25: x=[0.78, 0.00, 0.02, 0.83, 0.00, 1.00] y=0.7574 (norm 0.660)
