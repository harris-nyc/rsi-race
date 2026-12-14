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

Goal of each revision: raise the average 25-trial anytime score on unseen tasks, not on the shown traces.

1. Diagnose before editing.
   - Separate validity failures (crashes, timeouts, NaNs, invalid indices) from weak decisions; fix validity first.
   - Locate where anytime score is lost: early trials (weak initial picks or slow discovery of active subspaces), mid/late stalls (trapped in a local optimum, noisy pocket, or plateau), or specific geometries (high vs low dimension, large pools, conditional/hierarchical or categorical branches, skewed grids, heavy-tailed or tied targets).
   - Inspect per-task trajectories across starts, not only the mean. Reject changes that trade broad small losses for a large win on one trace.

2. Check subtle structural blind spots.
   - Unvisited feature regions and conditional structure: never drop columns that vary in pending points even if constant in observed points; check whether stationary isotropic/ARD kernels under-explore discrete branches or conditional subspaces.
   - Sampling-induced target distortion: as optimization concentrates samples near the incumbent, adaptive target transforms based on medians or upper spreads can collapse to local noise and bury distant basins. Verify transforms under both extreme lower outliers and concentrated top clusters.
   - Noise-consistent and stagnation-aware acquisition: under nonzero inferred noise, naive plug-in EI retains phantom variance at visited locations and loops locally; verify that acquisition accounts for incumbent uncertainty/correlation and can break multi-trial stalls without abandoning exploitation once a new lead appears.
   - Surrogate multimodality: GP marginal likelihoods often have both short-lengthscale/low-noise and smooth/noisy modes; ensure multi-start inference spans both regimes.

3. Make one coherent, principled change.
   - Form one clear hypothesis explaining the mechanism by which good configurations will be found earlier across unseen search spaces.
   - Prefer self-calibrating mechanisms (priors, exact probabilistic identities, model averaging, adaptive cycles) over hand-tuned constants; justify every constant task-independently.
   - Simplify or replace weak components rather than stacking heuristics.

4. Verify rigorously and respect resource budgets.
   - Keep prediction cost linear in pending rows with chunked matrix ops so worst-case CPU stays far below 1.0 s even for large pools and high dimension.
   - Hand-check all array shapes, signs, derivatives, branch guards (e.g., np.where domain safety), edge cases (all-tied or non-finite targets, duplicate points, constant columns, negative seeds, single-candidate pools), Cholesky fallbacks, and strict determinism.

5. Make a falsifiable prediction.
   - State which trial ranges and task regimes should improve, roughly by how much, and what outcome would falsify the hypothesis.

=== CURRENT POLICY (policy.py) ===
"""Generation 2 search policy: Dimension-scaled BMA-GP with robust target warping,
Rao-Blackwellized Noisy LogEI, and stall-responsive cyclic target margins.

Builds on G1 to fix local-optimum and noisy-plateau trapping across short-horizon
(25-trial) finite-pool search:

  1. Input representation: drops globally constant columns (preserving columns that
     vary in X_pending even if constant in X_observed) and blends linear [0, 1]
     coordinates with empirical CDF ranks for non-binary features while keeping
     binary/one-hot columns unchanged.
  2. Concentration-resistant target warping: scales by max(upper RMS, IQR/1.349)
     and keeps [-1, +inf) linear while smoothly C1-compressing only the lower tail
     below -1, preventing scale collapse when BO concentrates samples in a local
     basin while still protecting against extreme negative outliers.
  3. Surrogate: BMA over ARD Matern-5/2 and Matern-3/2 GPs with profiled GLS mean,
     integrated Inverse-Gamma output scale, dimension-scaled lengthscale priors,
     and 3-start MAP fitting spanning short/low-noise and smooth/noisy modes.
  4. Acquisition: exact underflow-free Rao-Blackwellized Log Noisy Expected
     Improvement (using antithetic posterior draws of latent observed values when
     inferred noise is nontrivial, reducing exactly to LogEI when noiseless), paired
     with a stall-responsive cyclic target margin xi to escape local basins and
     return to exploit newly discovered leads.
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

# Prior hyperparameters (general, dimension-scaled)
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
    """Stall-responsive cyclic target margin xi (in units of prior GP signal std)."""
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


def _score_chunk(Xo, Xc, models, log_weights, xi):
    """Compute BMA Log Noisy Expected Improvement for a chunk of pending configs."""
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
    return mx + np.log(np.sum(np.exp(log_terms - mx[None, :]), axis=0))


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
    xi = _exploration_margin(y)
    log_weights = np.log(weights)

    best_idx = 0
    best_val = -np.inf
    for start in range(0, m, _CHUNK_SIZE):
        end = min(start + _CHUNK_SIZE, m)
        scores = _score_chunk(Xo_p, Xp_p[start:end], models, log_weights, xi)
        scores = scores + 1e-12 * rng.random(end - start)
        local_idx = int(np.argmax(scores))
        local_val = float(scores[local_idx])
        if local_val > best_val:
            best_val = local_val
            best_idx = start + local_idx

    return best_idx

DEVELOPMENT EVIDENCE (dev tasks only; these tasks are never used for selection or test)
Current policy: mean dev score 0.9585 over 12 tasks x 3 starts. Policy failures: 0 episodes. CPU/decision mean 0.014s, max 0.041s.
Branch history: G1 promoted; G2 promoted; G3 rejected; G4 rejected
Previous attempts in this line of work (what was tried, in the proposer's own words):
  G2 promoted (dev 0.9585): Failure diagnosed: G1 loses most of its remaining anytime score to local-optimum and noisy-plateau trapping in moderate/high-dimensional spaces with large pools or multiple branches (D02 stuck in one narrow pocket for 20 straight trials at 0.842; D11 stalled at 0.917 for 15 trials; D04 stalled through trials 1-5; D07 stuck around 0.90 on 2 of 3 starts). Three tightly coupled flaws in G1 cause this
  G3 rejected (dev 0.9551): Failure diagnosed: Over 60% of G2's remaining dev regret comes from moderate/high-d spaces with plateaus or conditional branches (D02 0.856, D11 0.915, D07 0.924), driven by three coupled flaws visible in the traces and code:
1. Phantom variance from unpruned irrelevant dimensions & ML bias: G2's symmetric Gaussian prior on log(ell) centered at log(0.6*sqrt(d)) penalizes large lengthscales, pullin
  G4 rejected (dev 0.9570): Failure diagnosed: Most of G2's remaining regret comes from non-stationary, conditional/hierarchical, and flat-plateau landscapes (D02 0.856, D11 0.915, D07 0.924) where G2's surrogate family—two stationary Euclidean ARD Matern GPs—fails structurally:
1. On flat plateaus (D11: 7 of the first 9 trials repeat y=0.7136 at x[3]>=0.50), a global lengthscale and output scale fitted to the active region 
Previous attempt: rejected. valid but did not beat the current policy on held-out selection tasks
  Its dev score was 0.9570; policy failures 0.

Per task (alias | n configs | d features | mean score | incumbent after trials 1,3,5,10,15,20,25,... averaged over starts | failures):
D01 | n=296 | d=3 | 0.982 | 0.864 0.915 0.939 1.000 1.000 1.000 1.000 | 0
D02 | n=9874 | d=8 | 0.856 | 0.769 0.778 0.806 0.861 0.875 0.875 0.898 | 0
D03 | n=5971 | d=6 | 0.966 | 0.674 0.919 0.978 0.996 1.000 1.000 1.000 | 0
D04 | n=970 | d=6 | 0.985 | 0.910 0.910 0.983 0.997 1.000 1.000 1.000 | 0
D05 | n=99 | d=2 | 0.922 | 0.053 0.667 1.000 1.000 1.000 1.000 1.000 | 0
D06 | n=112 | d=8 | 0.998 | 0.975 0.996 1.000 1.000 1.000 1.000 1.000 | 0
D07 | n=8793 | d=10 | 0.924 | 0.800 0.880 0.912 0.916 0.929 0.939 0.994 | 0
D08 | n=483 | d=2 | 0.973 | 0.667 1.000 1.000 1.000 1.000 1.000 1.000 | 0
D09 | n=2618 | d=18 | 0.995 | 0.987 0.987 0.991 0.996 0.996 0.997 0.997 | 0
D10 | n=1979 | d=10 | 0.995 | 0.986 0.992 0.992 0.993 0.996 0.998 0.999 | 0
D11 | n=200 | d=9 | 0.915 | 0.821 0.845 0.857 0.857 0.940 0.988 1.000 | 0
D12 | n=672 | d=9 | 0.992 | 0.965 0.979 0.984 0.996 0.998 0.998 0.998 | 0

Failures of the current policy (first 3):
  none

Example traces (first start of the two lowest-scoring dev tasks). Each step: trial, chosen config (first 6 features), recorded score.
D02 (score 0.881; best possible normalized 1.000):
  init 1: x=[0.05, 0.25, 0.00, 0.00, 1.00, 1.00] y=0.731 (norm 0.486)
  init 2: x=[0.23, 0.39, 0.00, 0.00, 1.00, 1.00] y=0.753 (norm 0.792)
  init 3: x=[0.46, 0.00, 1.00, 0.80, 0.00, 0.00] y=0.71 (norm 0.194)
  init 4: x=[0.38, 0.00, 1.00, 0.40, 0.00, 0.00] y=0.734 (norm 0.528)
  init 5: x=[0.57, 0.00, 1.00, 1.00, 0.00, 0.00] y=0.709 (norm 0.181)
  trial 1: x=[0.40, 0.42, 0.00, 0.00, 1.00, 1.00] y=0.753 (norm 0.792)
  trial 2: x=[0.31, 0.98, 0.00, 0.00, 1.00, 1.00] y=0.7 (norm 0.056)
  trial 3: x=[0.58, 0.00, 1.00, 0.00, 1.00, 0.00] y=0.726 (norm 0.417)
  trial 4: x=[0.01, 0.58, 0.00, 0.00, 1.00, 1.00] y=0.7 (norm 0.056)
  trial 5: x=[0.32, 0.24, 0.00, 0.00, 1.00, 1.00] y=0.747 (norm 0.708)
  trial 6: x=[0.59, 0.33, 0.00, 0.00, 1.00, 1.00] y=0.761 (norm 0.903)
  trial 7: x=[0.97, 0.25, 0.00, 0.00, 1.00, 1.00] y=0.734 (norm 0.528)
  trial 8: x=[0.47, 0.34, 0.00, 0.00, 1.00, 1.00] y=0.752 (norm 0.778)
  trial 9: x=[0.69, 0.51, 0.00, 0.00, 1.00, 1.00] y=0.717 (norm 0.292)
  trial 10: x=[0.00, 0.00, 1.00, 0.00, 1.00, 0.00] y=0.746 (norm 0.694)
  trial 11: x=[0.70, 0.34, 0.00, 0.00, 1.00, 1.00] y=0.752 (norm 0.778)
  trial 12: x=[0.63, 0.22, 0.00, 0.00, 1.00, 1.00] y=0.754 (norm 0.806)
  trial 13: x=[0.00, 0.00, 1.00, 0.00, 1.00, 0.00] y=0.712 (norm 0.222)
  trial 14: x=[0.62, 0.29, 0.00, 0.00, 1.00, 1.00] y=0.76 (norm 0.889)
  trial 15: x=[0.43, 0.00, 1.00, 0.00, 1.00, 0.00] y=0.745 (norm 0.681)
  trial 16: x=[1.00, 0.00, 1.00, 0.00, 1.00, 0.00] y=0.744 (norm 0.667)
  trial 17: x=[0.59, 0.31, 0.00, 0.00, 1.00, 1.00] y=0.76 (norm 0.889)
  trial 18: x=[1.00, 0.00, 1.00, 0.40, 0.00, 0.00] y=0.714 (norm 0.250)
  trial 19: x=[1.00, 0.99, 0.00, 0.00, 1.00, 1.00] y=0.7 (norm 0.056)
  trial 20: x=[0.72, 0.00, 1.00, 0.00, 1.00, 0.00] y=0.751 (norm 0.764)
  trial 21: x=[0.00, 0.00, 1.00, 0.40, 0.00, 0.00] y=0.724 (norm 0.389)
  trial 22: x=[1.00, 0.00, 1.00, 0.00, 1.00, 0.00] y=0.733 (norm 0.514)
  trial 23: x=[0.61, 0.32, 0.00, 0.00, 1.00, 1.00] y=0.761 (norm 0.903)
  trial 24: x=[0.78, 0.15, 0.00, 0.00, 1.00, 1.00] y=0.756 (norm 0.833)
  trial 25: x=[0.00, 0.00, 1.00, 1.00, 0.00, 0.00] y=0.702 (norm 0.083)
D11 (score 0.904; best possible normalized 1.000):
  init 1: x=[0.32, 0.00, 0.00, 0.28, 0.13, 1.00] y=0.705 (norm 0.571)
  init 2: x=[0.85, 0.00, 0.00, 0.37, 0.81, 1.00] y=0.7084 (norm 0.643)
  init 3: x=[0.74, 0.00, 0.01, 0.35, 0.10, 0.00] y=0.7153 (norm 0.786)
  init 4: x=[0.20, 0.00, 0.00, 0.23, 0.86, 1.00] y=0.717 (norm 0.821)
  init 5: x=[0.62, 0.00, 0.01, 0.10, 0.88, 1.00] y=0.6775 (norm 0.000)
  trial 1: x=[0.09, 0.00, 0.00, 0.53, 0.24, 0.00] y=0.7136 (norm 0.750)
  trial 2: x=[0.12, 0.00, 0.00, 0.59, 0.08, 0.00] y=0.7136 (norm 0.750)
  trial 3: x=[0.90, 0.00, 0.00, 0.00, 0.31, 0.00] y=0.6998 (norm 0.464)
  trial 4: x=[0.85, 0.00, 0.00, 0.56, 0.81, 0.00] y=0.7136 (norm 0.750)
  trial 5: x=[0.20, 0.00, 0.01, 0.50, 0.19, 0.00] y=0.7136 (norm 0.750)
  trial 6: x=[0.33, 0.00, 0.01, 0.40, 0.93, 0.00] y=0.693 (norm 0.321)
  trial 7: x=[0.26, 0.00, 0.00, 0.54, 0.01, 0.00] y=0.7136 (norm 0.750)
  trial 8: x=[0.79, 0.00, 0.00, 0.58, 0.23, 0.00] y=0.7136 (norm 0.750)
  trial 9: x=[0.83, 0.00, 0.00, 0.51, 0.35, 1.00] y=0.7136 (norm 0.750)
  trial 10: x=[0.26, 0.00, 0.00, 0.00, 0.93, 0.00] y=0.7015 (norm 0.500)
  trial 11: x=[0.71, 0.00, 0.00, 0.24, 0.95, 1.00] y=0.7153 (norm 0.786)
  trial 12: x=[0.36, 0.00, 0.00, 0.06, 0.32, 1.00] y=0.7238 (norm 0.964)
  trial 13: x=[0.98, 0.00, 0.00, 0.06, 0.51, 1.00] y=0.7187 (norm 0.857)
  trial 14: x=[0.26, 0.00, 0.00, 0.00, 0.18, 1.00] y=0.7187 (norm 0.857)
  trial 15: x=[0.22, 0.00, 0.00, 0.35, 0.11, 1.00] y=0.7118 (norm 0.714)
  trial 16: x=[0.00, 1.00, 0.00, 0.34, 0.20, 1.00] y=0.7101 (norm 0.679)
  trial 17: x=[0.57, 0.00, 0.00, 0.10, 0.27, 1.00] y=0.7067 (norm 0.607)
  trial 18: x=[0.27, 0.00, 0.00, 0.17, 0.09, 1.00] y=0.705 (norm 0.571)
  trial 19: x=[0.86, 0.00, 0.00, 0.39, 0.56, 1.00] y=0.6964 (norm 0.393)
  trial 20: x=[0.62, 0.00, 0.00, 0.06, 0.74, 1.00] y=0.7221 (norm 0.929)
  trial 21: x=[0.90, 0.00, 0.00, 0.57, 0.56, 0.00] y=0.7136 (norm 0.750)
  trial 22: x=[0.02, 0.00, 0.00, 0.13, 0.43, 0.00] y=0.705 (norm 0.571)
  trial 23: x=[0.12, 0.00, 0.00, 0.50, 0.95, 0.00] y=0.6981 (norm 0.429)
  trial 24: x=[0.14, 0.00, 0.00, 0.06, 0.63, 0.00] y=0.7256 (norm 1.000)
  trial 25: x=[0.59, 0.00, 0.00, 0.21, 0.35, 0.00] y=0.7221 (norm 0.929)
