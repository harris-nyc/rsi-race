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
   - Separate crashes, timeouts, and invalid indices from weak search choices; fix failures first.
   - Weight diagnosis by anytime impact: early trials (1-10) shape most of the episode mean incumbent, whereas late trials (15-25) matter mainly when the policy stalls below the optimum.
   - Inspect per-task trajectories and example traces for structural failure modes:
     * Flat or tied-score plateaus: does the policy use predictive uncertainty to leave visited plateaus, or wander randomly inside them?
     * Input geometry: are features densely packed near a boundary (e.g., linearly scaled log hyperparameters), binary/one-hot, or constant across initial samples while varying in pending candidates?
     * Output scale and shape: are scores heavily left-skewed, tiny-ranged, or corrupted by bad outliers?
     * Surrogate mismatch: does a single hyperparameter point estimate overfit when k is small relative to d, or does a stationary smooth kernel miss non-stationary, discontinuous, or interaction-heavy landscapes?
   - Check per-task gains vs regressions; an improvement concentrated on one or two tasks while hurting many is likely overfit.

2. Form one falsifiable hypothesis and make one coherent change.
   - State the exact mechanism linking the observed failure to earlier discovery of strong configurations.
   - Prefer principled, domain-general mechanisms (e.g., better surrogate calibration, hyperparameter marginalization, kernel or ensemble diversity, acquisition exploration-exploitation balance, robust input/output transforms) over ad-hoc rules or task-tuned constants.
   - Every constant or prior should have a task-independent justification (e.g., scaling with dimension d or sample ratio k/d).

3. Verify numerical and computational safety mentally before emitting.
   - Keep per-decision work linear in pending rows m and avoid allocating O(m*k*d) arrays; chunk large pending predictions to bound memory and stay far under the CPU limit.
   - Guard Cholesky solves with jitter fallback, prevent acquisition tail underflow, handle constant features/targets and duplicate configs, and verify analytical gradients and edge cases (m=1, d=1, all-tied y).
   - Keep decisions strictly deterministic given the seed.

4. State a sharp, checkable prediction.
   - Specify which task regimes and trial ranges should gain, roughly by how much, and what observation would falsify the hypothesis.

5. Refine this strategy only when evidence reveals a missing diagnostic or recurring blind spot. Keep it concise, general, and free of task-specific facts.

=== CURRENT POLICY (policy.py) ===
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

DEVELOPMENT EVIDENCE (dev tasks only; these tasks are never used for selection or test)
Current policy: mean dev score 0.9475 over 12 tasks x 3 starts. Policy failures: 0 episodes. CPU/decision mean 0.012s, max 0.033s.
Branch history: G1 promoted
Previous attempts in this line of work (what was tried, in the proposer's own words):
  G1 promoted (dev 0.9475): Diagnosis: G0 (1-NN greedy + 10% random) fails in three coupled ways visible in the dev results and traces:
1. No uncertainty or smoothness on plateaus: On D05 (score 0.690), when all 5 warm-start scores tie, 1-NN reduces to blind random search for ~10 trials; on D03 (score 0.692, trace stuck at 0.660 for all 25 trials), it repeatedly samples inside the same tied Voronoi cells (never probing cols 
Previous attempt: promoted. beat the current policy on held-out selection tasks
  Its dev score was 0.9475; policy failures 0.

Per task (alias | n configs | d features | mean score | incumbent after trials 1,3,5,10,15,20,25,... averaged over starts | failures):
D01 | n=296 | d=3 | 0.987 | 0.835 0.946 0.997 1.000 1.000 1.000 1.000 | 0
D02 | n=9874 | d=8 | 0.806 | 0.769 0.778 0.778 0.792 0.810 0.829 0.829 | 0
D03 | n=5971 | d=6 | 0.891 | 0.660 0.660 0.660 0.923 0.996 0.996 1.000 | 0
D04 | n=970 | d=6 | 0.960 | 0.910 0.944 0.944 0.955 0.955 0.996 1.000 | 0
D05 | n=99 | d=2 | 0.949 | 0.105 0.947 1.000 1.000 1.000 1.000 1.000 | 0
D06 | n=112 | d=8 | 0.998 | 0.963 1.000 1.000 1.000 1.000 1.000 1.000 | 0
D07 | n=8793 | d=10 | 0.902 | 0.800 0.874 0.883 0.899 0.907 0.909 0.985 | 0
D08 | n=483 | d=2 | 1.000 | 1.000 1.000 1.000 1.000 1.000 1.000 1.000 | 0
D09 | n=2618 | d=18 | 0.995 | 0.988 0.993 0.994 0.995 0.995 0.996 0.996 | 0
D10 | n=1979 | d=10 | 0.997 | 0.992 0.992 0.994 0.996 0.998 0.998 0.999 | 0
D11 | n=200 | d=9 | 0.894 | 0.821 0.869 0.881 0.881 0.881 0.929 0.929 | 0
D12 | n=672 | d=9 | 0.993 | 0.970 0.974 0.984 0.999 0.999 0.999 0.999 | 0

Failures of the current policy (first 3):
  none

Example traces (first start of the two lowest-scoring dev tasks). Each step: trial, chosen config (first 6 features), recorded score.
D02 (score 0.844; best possible normalized 1.000):
  init 1: x=[0.05, 0.25, 0.00, 0.00, 1.00, 1.00] y=0.731 (norm 0.486)
  init 2: x=[0.23, 0.39, 0.00, 0.00, 1.00, 1.00] y=0.753 (norm 0.792)
  init 3: x=[0.46, 0.00, 1.00, 0.80, 0.00, 0.00] y=0.71 (norm 0.194)
  init 4: x=[0.38, 0.00, 1.00, 0.40, 0.00, 0.00] y=0.734 (norm 0.528)
  init 5: x=[0.57, 0.00, 1.00, 1.00, 0.00, 0.00] y=0.709 (norm 0.181)
  trial 1: x=[0.40, 0.52, 0.00, 0.00, 1.00, 1.00] y=0.716 (norm 0.278)
  trial 2: x=[0.19, 0.73, 0.00, 0.00, 1.00, 1.00] y=0.699 (norm 0.042)
  trial 3: x=[0.43, 0.34, 0.00, 0.00, 1.00, 1.00] y=0.748 (norm 0.722)
  trial 4: x=[0.01, 0.38, 0.00, 0.00, 1.00, 1.00] y=0.747 (norm 0.708)
  trial 5: x=[0.26, 0.37, 0.00, 0.00, 1.00, 1.00] y=0.752 (norm 0.778)
  trial 6: x=[0.33, 0.41, 0.00, 0.00, 1.00, 1.00] y=0.754 (norm 0.806)
  trial 7: x=[0.57, 0.41, 0.00, 0.00, 1.00, 1.00] y=0.755 (norm 0.819)
  trial 8: x=[0.95, 0.41, 0.00, 0.00, 1.00, 1.00] y=0.743 (norm 0.653)
  trial 9: x=[0.53, 0.40, 0.00, 0.00, 1.00, 1.00] y=0.754 (norm 0.806)
  trial 10: x=[0.52, 0.41, 0.00, 0.00, 1.00, 1.00] y=0.753 (norm 0.792)
  trial 11: x=[0.47, 0.40, 0.00, 0.00, 1.00, 1.00] y=0.756 (norm 0.833)
  trial 12: x=[0.48, 0.39, 0.00, 0.00, 1.00, 1.00] y=0.758 (norm 0.861)
  trial 13: x=[0.54, 0.38, 0.00, 0.00, 1.00, 1.00] y=0.755 (norm 0.819)
  trial 14: x=[0.48, 0.39, 0.00, 0.00, 1.00, 1.00] y=0.759 (norm 0.875)
  trial 15: x=[0.48, 0.39, 0.00, 0.00, 1.00, 1.00] y=0.758 (norm 0.861)
  trial 16: x=[0.40, 0.39, 0.00, 0.00, 1.00, 1.00] y=0.75 (norm 0.750)
  trial 17: x=[0.55, 0.39, 0.00, 0.00, 1.00, 1.00] y=0.754 (norm 0.806)
  trial 18: x=[0.46, 0.39, 0.00, 0.00, 1.00, 1.00] y=0.755 (norm 0.819)
  trial 19: x=[0.55, 0.39, 0.00, 0.00, 1.00, 1.00] y=0.752 (norm 0.778)
  trial 20: x=[0.42, 0.40, 0.00, 0.00, 1.00, 1.00] y=0.756 (norm 0.833)
  trial 21: x=[0.42, 0.40, 0.00, 0.00, 1.00, 1.00] y=0.755 (norm 0.819)
  trial 22: x=[0.42, 0.39, 0.00, 0.00, 1.00, 1.00] y=0.753 (norm 0.792)
  trial 23: x=[0.51, 0.41, 0.00, 0.00, 1.00, 1.00] y=0.754 (norm 0.806)
  trial 24: x=[0.51, 0.38, 0.00, 0.00, 1.00, 1.00] y=0.757 (norm 0.847)
  trial 25: x=[0.53, 0.38, 0.00, 0.00, 1.00, 1.00] y=0.757 (norm 0.847)
D03 (score 0.873; best possible normalized 1.000):
  init 1: x=[0.08, 0.00, 0.15, 0.96, 0.76, 0.00] y=0.5755 (norm 0.000)
  init 2: x=[0.08, 0.00, 0.61, 0.70, 0.52, 0.00] y=0.7574 (norm 0.660)
  init 3: x=[1.00, 0.00, 0.83, 0.75, 0.07, 0.00] y=0.7574 (norm 0.660)
  init 4: x=[0.17, 0.00, 0.98, 0.94, 0.17, 0.00] y=0.5755 (norm 0.000)
  init 5: x=[0.13, 0.00, 0.90, 0.95, 0.28, 0.00] y=0.5755 (norm 0.000)
  trial 1: x=[0.57, 0.00, 0.83, 0.53, 0.38, 0.00] y=0.7574 (norm 0.660)
  trial 2: x=[0.62, 0.00, 0.20, 0.63, 0.21, 0.00] y=0.7574 (norm 0.660)
  trial 3: x=[0.98, 0.00, 0.98, 0.69, 0.86, 0.00] y=0.7574 (norm 0.660)
  trial 4: x=[0.65, 0.00, 0.95, 0.67, 0.21, 0.00] y=0.7574 (norm 0.660)
  trial 5: x=[0.82, 0.00, 0.34, 0.58, 0.00, 1.00] y=0.7574 (norm 0.660)
  trial 6: x=[0.00, 1.00, 0.10, 0.46, 0.41, 0.00] y=0.7941 (norm 0.793)
  trial 7: x=[0.00, 1.00, 0.53, 0.72, 0.00, 1.00] y=0.7574 (norm 0.660)
  trial 8: x=[0.00, 1.00, 0.78, 0.60, 1.00, 0.00] y=0.7574 (norm 0.660)
  trial 9: x=[0.00, 1.00, 0.00, 0.61, 0.90, 0.00] y=0.7574 (norm 0.660)
  trial 10: x=[0.00, 1.00, 0.07, 0.67, 0.17, 0.00] y=0.7574 (norm 0.660)
  trial 11: x=[0.00, 1.00, 0.44, 1.00, 0.55, 0.00] y=0.5755 (norm 0.000)
  trial 12: x=[0.00, 1.00, 0.75, 0.68, 0.52, 0.00] y=0.7574 (norm 0.660)
  trial 13: x=[0.45, 0.00, 0.88, 0.17, 1.00, 0.00] y=0.8442 (norm 0.975)
  trial 14: x=[0.28, 0.00, 0.44, 0.20, 0.97, 0.00] y=0.8511 (norm 1.000)
  trial 15: x=[0.55, 0.00, 0.22, 0.21, 0.00, 1.00] y=0.8481 (norm 0.989)
  trial 16: x=[0.20, 0.00, 0.17, 0.26, 0.86, 0.00] y=0.8357 (norm 0.944)
  trial 17: x=[0.82, 0.00, 0.51, 0.26, 0.55, 0.00] y=0.8314 (norm 0.929)
  trial 18: x=[0.92, 0.00, 1.00, 0.22, 0.17, 0.00] y=0.7781 (norm 0.735)
  trial 19: x=[1.00, 0.00, 0.00, 0.87, 0.45, 0.00] y=0.7574 (norm 0.660)
  trial 20: x=[0.00, 1.00, 0.97, 0.86, 0.48, 0.00] y=0.7574 (norm 0.660)
  trial 21: x=[0.08, 0.00, 0.73, 0.34, 0.48, 0.00] y=0.8166 (norm 0.875)
  trial 22: x=[0.65, 0.00, 0.14, 0.27, 0.93, 0.00] y=0.833 (norm 0.934)
  trial 23: x=[0.10, 0.00, 0.00, 0.82, 0.83, 0.00] y=0.7574 (norm 0.660)
  trial 24: x=[0.07, 0.00, 0.05, 0.89, 0.00, 1.00] y=0.7574 (norm 0.660)
  trial 25: x=[0.97, 0.00, 0.98, 0.85, 0.97, 0.00] y=0.7574 (norm 0.660)
