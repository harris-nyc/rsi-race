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
# Research strategy (G2)

Goal of each revision: raise the average anytime score on unseen tasks, not on the traces you were shown.

1. Diagnose before editing.
   - Separate crashes, timeouts, and invalid indices from weak search choices; fix failures first.
   - Weight diagnosis by anytime impact: early trials (1-10) shape most of the episode mean incumbent, while mid-to-late stalls (trials 5-20) reveal premature basin lock-in.
   - Inspect per-task trajectories and example traces for structural failure modes:
     * Flat plateaus and monotone trends: does the surrogate extrapolate clear directional trends into unexplored regions, or revert toward the global mean and stall on visited plateaus?
     * Local-basin lock-in and branch abandonment: does the policy spend 10+ trials nibbling inside one narrow neighborhood or categorical/conditional branch while ignoring other modes?
     * Adaptive target-transform distortion: BO concentrates evaluations near the top; check whether empirical rank or median-anchored output warps mistake sampling skew for objective skew, amplifying local noise while flattening gradients in other basins.
     * Input geometry and conditional structure: check boundary-packed continuous features, binary/one-hot switches, and conditionally inactive features.
     * Surrogate calibration: check whether point-estimated hyperparameters overfit small k/d, collapse predictive variance on unexplored dimensions, or miss non-smooth cliffs and feature interactions.
   - Compare gains vs regressions across all tasks; improvements concentrated on one task while hurting many are likely overfit.

2. Form one falsifiable hypothesis and make one coherent change.
   - State the exact mechanism linking the observed failure to earlier discovery of strong configurations.
   - Prefer principled, domain-general mechanisms (e.g., out-of-sample model weighting via exact LOO-CV, kernel/surrogate diversity, calibrated exploration-exploitation schedules, conditional/categorical distance handling, non-collapsing robust transforms) over ad-hoc rules or task-tuned constants.
   - Justify every prior, weight, or schedule in task-independent terms (e.g., scaling with d, k, or standardized uncertainty).

3. Verify numerical and computational safety mentally before emitting.
   - Keep per-decision work linear in pending rows m with chunked prediction (no O(m*k*d) allocations), staying far under the 1.0 s CPU and 2 GB limits even at large m and d.
   - Guard Cholesky solves, LOO precisions, and log-sum-exp operations against underflow/NaN; verify analytical gradients and edge cases (m=1, d=1, all-tied y, duplicate configs).
   - Keep decisions strictly deterministic given the seed.

4. State a sharp, checkable prediction.
   - Specify which task regimes and trial ranges should gain, roughly by how much, and what observation would falsify the hypothesis.

=== CURRENT POLICY (policy.py) ===
"""Generation 2 search policy: LOO-Weighted Bayesian Multi-Kernel GP Ensemble
with Scale-Preserving Target Warping and Stagnation-Pulsed LogEI.

Addresses local-basin lock-in, single-MAP surrogate overconfidence, and
adaptive target-warping collapse identified in G1:

  1. Unsupervised input warping: blends min-max raw coordinates (25%) with
     empirical marginal quantiles across all task configurations (75%),
     unwarping boundary-packed continuous features while keeping binary/one-hot
     indicators intact.
  2. Scale-preserving outlier-robust target warping: replaces G1's median-
     anchored clipping and 50% Gaussian rank warp (which magnified tiny local
     noise once BO concentrated samples in one basin while flattening gradients
     in other basins) with a non-collapsing quartile-anchored logarithmic lower
     tail (85%) lightly blended with Gaussianized mid-ranks (15%).
  3. REML-fitted Multi-Kernel Bayesian GP Ensemble weighted by exact Ordinary-
     Kriging Leave-One-Out (LOO) log predictive probability: combines smooth
     and rough ARD models (Matérn-5/2, Matérn-3/2), isotropic variance-
     preserving models (Matérn-5/2, Matérn-3/2), and a semi-parametric
     Matérn-3/2 + bounded linear kernel model to extrapolate monotone trends
     into unexplored regions without reverting prematurely to the global mean.
  4. Exact Bayesian Model-Averaged LogEI with stagnation-pulsed exploration:
     uses sharp LogEI (xi = 0) while meaningful improvements occur, and pulses
     exploration margins xi when progress stalls so search escapes exhausted
     local basins while immediately exploiting new discoveries.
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


def _compute_xi(y_w, k):
    """Adaptive exploration margin: zero while improving, pulsed when stagnating."""
    if k >= 29:
        return 0.0
    n_init = min(5, k)
    anchor = float(np.max(y_w[:n_init]))
    last_gain_idx = n_init - 1
    for i in range(n_init, k):
        if float(y_w[i]) >= anchor + 0.08:
            anchor = float(y_w[i])
            last_gain_idx = i
    stag = (k - 1) - last_gain_idx
    if stag < 2:
        return 0.0

    offset = stag - 2
    cycle = offset // 3
    phase = offset % 3
    if phase == 0:
        xi = min(0.35 + 0.10 * cycle, 0.65)
    elif phase == 1:
        xi = min(0.80 + 0.15 * cycle, 1.25)
    else:
        xi = 0.0

    if k >= 27:
        xi *= 0.5
    return xi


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
    """Fit REML MAP isotropic Matérn-5/2 or Matérn-3/2 hyperparameters."""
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
    is_m52 = kernel == "m52"

    def _obj(theta):
        log_l = float(theta[0])
        log_sf2 = float(theta[1])
        log_sn2 = float(theta[2])
        inv_l2 = math.exp(-2.0 * log_l)
        sf2_v = math.exp(log_sf2)
        sn2_v = math.exp(log_sn2)

        r2 = np.maximum(inv_l2 * D_sum, 0.0)
        r = np.sqrt(r2)
        if is_m52:
            s = SQRT5 * r
            exp_ms = np.exp(-s)
            K_sig = sf2_v * (1.0 + s + (5.0 / 3.0) * r2) * exp_ms
        else:
            s = SQRT3 * r
            exp_ms = np.exp(-s)
            K_sig = sf2_v * (1.0 + s) * exp_ms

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
        if is_m52:
            G = (5.0 / 6.0) * sf2_v * (1.0 + s) * exp_ms * W
        else:
            G = 1.5 * sf2_v * exp_ms * W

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
    """Fit hierarchical REML MAP ARD Matérn-5/2 or Matérn-3/2 hyperparameters."""
    sqrt_d = math.sqrt(d)
    mu_sf = 0.0
    sig_sf = 1.0
    mu_sn = math.log(0.01)
    sig_sn = 2.0
    lb_sf, ub_sf = math.log(0.05), math.log(10.0)
    lb_sn, ub_sn = math.log(1e-5), math.log(0.5)

    mu_ard = float(np.clip(iso_best[0], math.log(0.2 * sqrt_d), math.log(5.0 * sqrt_d)))
    sig_ard = 1.2 * math.sqrt(k / (k + 0.5 * d))
    inv_sig_ard2 = 1.0 / (sig_ard ** 2)
    lb_l_ard = math.log(0.03)
    ub_l_ard = math.log(30.0 * sqrt_d)
    is_m52 = kernel == "m52"

    def _obj(theta):
        log_l = theta[:d]
        log_sf2 = float(theta[d])
        log_sn2 = float(theta[d + 1])
        inv_l2 = np.exp(-2.0 * log_l)
        sf2_v = math.exp(log_sf2)
        sn2_v = math.exp(log_sn2)

        r2 = np.maximum(np.tensordot(inv_l2, D, axes=(0, 0)), 0.0)
        r = np.sqrt(r2)
        if is_m52:
            s = SQRT5 * r
            exp_ms = np.exp(-s)
            K_sig = sf2_v * (1.0 + s + (5.0 / 3.0) * r2) * exp_ms
        else:
            s = SQRT3 * r
            exp_ms = np.exp(-s)
            K_sig = sf2_v * (1.0 + s) * exp_ms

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
        if is_m52:
            G = (5.0 / 6.0) * sf2_v * (1.0 + s) * exp_ms * W
        else:
            G = 1.5 * sf2_v * exp_ms * W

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
    s0[:d] = np.clip(iso_best[0], lb_l_ard, ub_l_ard)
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


def _build_posterior(Xo, y, l_vec, sf2, sn2, kernel, sf_lin2=0.0):
    k, d = Xo.shape
    ones = np.ones(k, dtype=float)
    eye_k = np.eye(k, dtype=float)
    Xo_s = Xo / l_vec
    xo_sq = np.sum(Xo_s * Xo_s, axis=1)
    r2 = np.maximum(xo_sq[:, None] + xo_sq[None, :] - 2.0 * (Xo_s @ Xo_s.T), 0.0)
    r = np.sqrt(r2)
    if kernel == "m52":
        s = SQRT5 * r
        K_sig = sf2 * (1.0 + s + (5.0 / 3.0) * r2) * np.exp(-s)
    else:
        s = SQRT3 * r
        K_sig = sf2 * (1.0 + s) * np.exp(-s)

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
    f_best = float(np.max(mu_obs))

    # Exact Ordinary-Kriging Leave-One-Out log predictive probability
    Kinv = cho_solve((L, True), eye_k, check_finite=False)
    P_diag = np.maximum(np.diag(Kinv) - (Kinv_1 * Kinv_1) / denom, 1e-12)
    loo_var = 1.0 / P_diag
    loo_err = alpha / P_diag
    loo_lp = -0.5 * (LOG2PI + np.log(loo_var) + (loo_err * loo_err) / loo_var)
    loo_score = float(np.sum(np.maximum(loo_lp, -10.0)))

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
        "f_best": f_best,
        "loo_score": loo_score,
    }


def _fit_ensemble(Xo, y):
    """Fit a diverse ensemble of REML GP models and build their posteriors."""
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

    if d > 1:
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

        mu_ard52 = float(np.clip(iso52[0], math.log(0.2 * sqrt_d), math.log(5.0 * sqrt_d)))
        s_corr52 = np.empty(d + 2, dtype=float)
        s_corr52[:d] = mu_ard52 - np.log(scale_c)
        s_corr52[d] = iso52[1]
        s_corr52[d + 1] = iso52[2] - 1.0
        extra52 = [s_corr52]
        if d <= 25:
            s_short52 = np.empty(d + 2, dtype=float)
            s_short52[:d] = mu_ard52 - 0.7
            s_short52[d] = 0.0
            s_short52[d + 1] = math.log(1e-3)
            extra52.append(s_short52)

        ard52 = _fit_ard_matern(D, y, d, k, "m52", iso52, extra52, ones, eye_k, diag_idx)
        specs.append(
            (np.exp(ard52[:d]), math.exp(ard52[d]), math.exp(ard52[d + 1]), "m52", 0.0)
        )

        # Warm-start ARD Matérn-3/2 from ARD Matérn-5/2 lengthscales
        s_warm32 = np.empty(d + 2, dtype=float)
        s_warm32[:d] = ard52[:d]
        s_warm32[d] = iso32[1]
        s_warm32[d + 1] = iso32[2]
        extra32 = [s_warm32]
        if d <= 25:
            mu_ard32 = float(np.clip(iso32[0], math.log(0.2 * sqrt_d), math.log(5.0 * sqrt_d)))
            s_corr32 = np.empty(d + 2, dtype=float)
            s_corr32[:d] = mu_ard32 - np.log(scale_c)
            s_corr32[d] = iso32[1]
            s_corr32[d + 1] = iso32[2] - 1.0
            extra32.append(s_corr32)

        ard32 = _fit_ard_matern(D, y, d, k, "m32", iso32, extra32, ones, eye_k, diag_idx)
        specs.append(
            (np.exp(ard32[:d]), math.exp(ard32[d]), math.exp(ard32[d + 1]), "m32", 0.0)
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
        xi = 0.0
    else:
        models = _fit_ensemble(Xo_w, y_w)
        loo_scores = np.array([mod["loo_score"] for mod in models], dtype=float)
        tau = max(1.0, math.sqrt(k / 8.0))
        scaled = (loo_scores - float(np.max(loo_scores))) / tau
        w_raw = np.exp(np.maximum(scaled, -50.0))
        w_sum = float(np.sum(w_raw))
        n_mod = len(models)
        if w_sum > 0.0 and math.isfinite(w_sum):
            weights = 0.90 * (w_raw / w_sum) + (0.10 / n_mod)
        else:
            weights = np.full(n_mod, 1.0 / n_mod, dtype=float)
        xi = _compute_xi(y_w, k)

    log_weights = np.log(weights)
    n_mod = len(models)

    scores = np.empty(m, dtype=float)
    mu_all = np.empty(m, dtype=float)
    chunk_size = 4096 if m <= 25000 else 8192
    for start in range(0, m, chunk_size):
        end = min(start + chunk_size, m)
        n_c = end - start
        Xp_c = Xp_w[start:end]
        Xp_cent_c = Xp_c - 0.5

        log_ei_mat = np.empty((n_mod, n_c), dtype=float)
        mu_bma_c = np.zeros(n_c, dtype=float)

        for h, mod in enumerate(models):
            Xp_s = Xp_c / mod["l_vec"]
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
            else:
                s_p = SQRT3 * r_p
                K_star = mod["sf2"] * (1.0 + s_p) * np.exp(-s_p)

            k_diag = mod["sf2"]
            if mod["sf_lin2"] > 0.0:
                lin_scale = mod["sf_lin2"] * (4.0 / d_eff)
                K_star = K_star + lin_scale * (Xp_cent_c @ mod["Xo_cent"].T)
                k_diag = mod["sf2"] + lin_scale * np.sum(Xp_cent_c * Xp_cent_c, axis=1)

            mu = mod["m0"] + K_star @ mod["alpha"]
            V = solve_triangular(mod["L"], K_star.T, lower=True, check_finite=False)
            u = 1.0 - K_star @ mod["Kinv_1"]
            var = k_diag - np.sum(V * V, axis=0) + (u * u) / mod["denom"]
            std = np.sqrt(np.maximum(var, 0.0))

            mu_bma_c += weights[h] * mu
            log_ei_mat[h] = log_weights[h] + _log_ei(mu, std, mod["f_best"] + xi)

        max_log = np.max(log_ei_mat, axis=0)
        finite_mask = np.isfinite(max_log)
        chunk_scores = np.full(n_c, -np.inf, dtype=float)
        if np.any(finite_mask):
            ml = max_log[finite_mask]
            chunk_scores[finite_mask] = ml + np.log(
                np.sum(np.exp(log_ei_mat[:, finite_mask] - ml[None, :]), axis=0)
            )
        scores[start:end] = chunk_scores
        mu_all[start:end] = mu_bma_c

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

DEVELOPMENT EVIDENCE (dev tasks only; these tasks are never used for selection or test)
Current policy: mean dev score 0.9645 over 12 tasks x 3 starts. Policy failures: 0 episodes. CPU/decision mean 0.024s, max 0.048s.
Branch history: G1 promoted; G2 promoted; G3 rejected
Previous attempts in this line of work (what was tried, in the proposer's own words):
  G1 promoted (dev 0.9475): Diagnosis: G0 (1-NN greedy + 10% random) fails in three coupled ways visible in the dev results and traces:
1. No uncertainty or smoothness on plateaus: On D05 (score 0.690), when all 5 warm-start scores tie, 1-NN reduces to blind random search for ~10 trials; on D03 (score 0.692, trace stuck at 0.660 for all 25 trials), it repeatedly samples inside the same tied Voronoi cells (never probing cols 
  G2 promoted (dev 0.9645): Failure diagnosed: Across all five weak dev tasks (D02, D03, D04, D07, D11), G1 suffers from premature local-basin lock-in and miscalibrated surrogate uncertainty, stalling 5-20 trials inside one region or branch before escaping. Traces expose three coupled causes:
1. Target-warp collapse: G1's 50% Gaussian rank warp + median-anchored soft clipping collapses as BO concentrates samples near a local
  G3 rejected (dev 0.9634): Failure diagnosed: 74% of G2's dev regret sits on D02 (0.831), D11 (0.896), and D07 (0.958), driven by two coupled defects visible in the traces and code:
1. Acquisition tail-hijacking & extreme xi corner-seeking: G2's stagnation rule triggers after 2 trials without a >=0.08 y_w jump (interrupting steady climbs on D07 and D11 after trial 6) and pulses xi=0.35..1.25 on 2/3 of stalled trials. In Log
Previous attempt: rejected. valid but did not beat the current policy on held-out selection tasks
  Its dev score was 0.9634; policy failures 0.

Per task (alias | n configs | d features | mean score | incumbent after trials 1,3,5,10,15,20,25,... averaged over starts | failures):
D01 | n=296 | d=3 | 0.988 | 0.855 0.947 1.000 1.000 1.000 1.000 1.000 | 0
D02 | n=9874 | d=8 | 0.831 | 0.815 0.815 0.815 0.815 0.829 0.829 0.889 | 0
D03 | n=5971 | d=6 | 0.983 | 0.831 0.964 0.989 0.989 1.000 1.000 1.000 | 0
D04 | n=970 | d=6 | 0.992 | 0.940 0.988 0.989 0.989 1.000 1.000 1.000 | 0
D05 | n=99 | d=2 | 0.947 | 0.105 0.947 1.000 1.000 1.000 1.000 1.000 | 0
D06 | n=112 | d=8 | 0.999 | 0.981 1.000 1.000 1.000 1.000 1.000 1.000 | 0
D07 | n=8793 | d=10 | 0.958 | 0.800 0.902 0.967 0.971 0.976 0.979 0.981 | 0
D08 | n=483 | d=2 | 1.000 | 1.000 1.000 1.000 1.000 1.000 1.000 1.000 | 0
D09 | n=2618 | d=18 | 0.994 | 0.988 0.992 0.993 0.994 0.995 0.996 0.996 | 0
D10 | n=1979 | d=10 | 0.994 | 0.986 0.986 0.987 0.995 0.998 0.999 0.999 | 0
D11 | n=200 | d=9 | 0.896 | 0.821 0.833 0.833 0.881 0.905 0.940 0.988 | 0
D12 | n=672 | d=9 | 0.992 | 0.965 0.986 0.987 0.993 0.996 0.997 0.998 | 0

Failures of the current policy (first 3):
  none

Example traces (first start of the two lowest-scoring dev tasks). Each step: trial, chosen config (first 6 features), recorded score.
D02 (score 0.813; best possible normalized 1.000):
  init 1: x=[0.05, 0.25, 0.00, 0.00, 1.00, 1.00] y=0.731 (norm 0.486)
  init 2: x=[0.23, 0.39, 0.00, 0.00, 1.00, 1.00] y=0.753 (norm 0.792)
  init 3: x=[0.46, 0.00, 1.00, 0.80, 0.00, 0.00] y=0.71 (norm 0.194)
  init 4: x=[0.38, 0.00, 1.00, 0.40, 0.00, 0.00] y=0.734 (norm 0.528)
  init 5: x=[0.57, 0.00, 1.00, 1.00, 0.00, 0.00] y=0.709 (norm 0.181)
  trial 1: x=[0.41, 0.53, 0.00, 0.00, 1.00, 1.00] y=0.701 (norm 0.069)
  trial 2: x=[0.18, 0.38, 0.00, 0.00, 1.00, 1.00] y=0.75 (norm 0.750)
  trial 3: x=[0.23, 0.17, 0.00, 0.00, 1.00, 1.00] y=0.745 (norm 0.681)
  trial 4: x=[0.17, 0.99, 0.00, 0.00, 1.00, 1.00] y=0.7 (norm 0.056)
  trial 5: x=[0.23, 0.33, 0.00, 0.00, 1.00, 1.00] y=0.746 (norm 0.694)
  trial 6: x=[0.08, 0.00, 1.00, 0.40, 0.00, 0.00] y=0.728 (norm 0.444)
  trial 7: x=[0.30, 0.00, 1.00, 0.00, 1.00, 0.00] y=0.721 (norm 0.347)
  trial 8: x=[0.20, 0.44, 0.00, 0.00, 1.00, 1.00] y=0.746 (norm 0.694)
  trial 9: x=[0.85, 0.34, 0.00, 0.00, 1.00, 1.00] y=0.746 (norm 0.694)
  trial 10: x=[1.00, 0.00, 1.00, 0.00, 1.00, 0.00] y=0.744 (norm 0.667)
  trial 11: x=[0.56, 0.39, 0.00, 0.00, 1.00, 1.00] y=0.75 (norm 0.750)
  trial 12: x=[0.00, 0.00, 1.00, 0.00, 1.00, 0.00] y=0.746 (norm 0.694)
  trial 13: x=[0.97, 0.78, 0.00, 0.00, 1.00, 1.00] y=0.698 (norm 0.028)
  trial 14: x=[0.06, 0.39, 0.00, 0.00, 1.00, 1.00] y=0.753 (norm 0.792)
  trial 15: x=[0.67, 0.32, 0.00, 0.00, 1.00, 1.00] y=0.749 (norm 0.736)
  trial 16: x=[0.55, 0.16, 0.00, 0.00, 1.00, 1.00] y=0.738 (norm 0.583)
  trial 17: x=[0.02, 0.40, 0.00, 0.00, 1.00, 1.00] y=0.752 (norm 0.778)
  trial 18: x=[0.03, 0.53, 0.00, 0.00, 1.00, 1.00] y=0.707 (norm 0.153)
  trial 19: x=[0.66, 0.47, 0.00, 0.00, 1.00, 1.00] y=0.737 (norm 0.569)
  trial 20: x=[0.04, 0.39, 0.00, 0.00, 1.00, 1.00] y=0.747 (norm 0.708)
  trial 21: x=[0.76, 0.21, 0.00, 0.00, 1.00, 1.00] y=0.759 (norm 0.875)
  trial 22: x=[1.00, 0.20, 0.00, 0.00, 1.00, 1.00] y=0.757 (norm 0.847)
  trial 23: x=[0.97, 0.21, 0.00, 0.00, 1.00, 1.00] y=0.762 (norm 0.917)
  trial 24: x=[0.95, 0.21, 0.00, 0.00, 1.00, 1.00] y=0.752 (norm 0.778)
  trial 25: x=[0.97, 0.20, 0.00, 0.00, 1.00, 1.00] y=0.752 (norm 0.778)
D11 (score 0.953; best possible normalized 1.000):
  init 1: x=[0.32, 0.00, 0.00, 0.28, 0.13, 1.00] y=0.705 (norm 0.571)
  init 2: x=[0.85, 0.00, 0.00, 0.37, 0.81, 1.00] y=0.7084 (norm 0.643)
  init 3: x=[0.74, 0.00, 0.01, 0.35, 0.10, 0.00] y=0.7153 (norm 0.786)
  init 4: x=[0.20, 0.00, 0.00, 0.23, 0.86, 1.00] y=0.717 (norm 0.821)
  init 5: x=[0.62, 0.00, 0.01, 0.10, 0.88, 1.00] y=0.6775 (norm 0.000)
  trial 1: x=[0.09, 0.00, 0.00, 0.53, 0.24, 0.00] y=0.7136 (norm 0.750)
  trial 2: x=[1.00, 0.00, 0.00, 0.32, 0.30, 0.00] y=0.6964 (norm 0.393)
  trial 3: x=[0.20, 0.00, 0.01, 0.50, 0.19, 0.00] y=0.7136 (norm 0.750)
  trial 4: x=[0.26, 0.00, 0.00, 0.54, 0.01, 0.00] y=0.7136 (norm 0.750)
  trial 5: x=[0.71, 0.00, 0.00, 0.24, 0.95, 1.00] y=0.7153 (norm 0.786)
  trial 6: x=[0.36, 0.00, 0.00, 0.06, 0.32, 1.00] y=0.7238 (norm 0.964)
  trial 7: x=[0.57, 0.00, 0.00, 0.10, 0.27, 1.00] y=0.7067 (norm 0.607)
  trial 8: x=[0.98, 0.00, 0.00, 0.06, 0.51, 1.00] y=0.7187 (norm 0.857)
  trial 9: x=[0.45, 0.00, 0.01, 0.21, 0.29, 0.00] y=0.7084 (norm 0.643)
  trial 10: x=[0.93, 0.00, 0.00, 0.13, 0.88, 0.00] y=0.6878 (norm 0.214)
  trial 11: x=[0.26, 0.00, 0.00, 0.00, 0.93, 0.00] y=0.7015 (norm 0.500)
  trial 12: x=[0.00, 1.00, 0.00, 0.34, 0.20, 1.00] y=0.7101 (norm 0.679)
  trial 13: x=[0.47, 0.00, 0.00, 0.38, 0.10, 1.00] y=0.7101 (norm 0.679)
  trial 14: x=[0.14, 0.00, 0.00, 0.06, 0.63, 0.00] y=0.7256 (norm 1.000)
  trial 15: x=[0.59, 0.00, 0.00, 0.21, 0.35, 0.00] y=0.7221 (norm 0.929)
  trial 16: x=[0.34, 0.00, 0.00, 0.06, 0.67, 0.00] y=0.7015 (norm 0.500)
  trial 17: x=[0.41, 0.00, 0.00, 0.17, 0.48, 0.00] y=0.7136 (norm 0.750)
  trial 18: x=[0.12, 0.00, 0.00, 0.59, 0.08, 0.00] y=0.7136 (norm 0.750)
  trial 19: x=[0.28, 0.00, 0.00, 0.21, 0.88, 1.00] y=0.6947 (norm 0.357)
  trial 20: x=[0.01, 0.00, 0.00, 0.59, 0.24, 0.00] y=0.7136 (norm 0.750)
  trial 21: x=[0.06, 0.00, 0.00, 0.51, 0.68, 1.00] y=0.7136 (norm 0.750)
  trial 22: x=[0.21, 0.00, 0.00, 0.25, 0.99, 1.00] y=0.6878 (norm 0.214)
  trial 23: x=[0.24, 0.00, 0.00, 0.41, 0.01, 0.00] y=0.7136 (norm 0.750)
  trial 24: x=[0.46, 0.00, 0.00, 0.06, 0.82, 0.00] y=0.6964 (norm 0.393)
  trial 25: x=[0.88, 0.00, 0.00, 0.52, 0.04, 1.00] y=0.7136 (norm 0.750)
