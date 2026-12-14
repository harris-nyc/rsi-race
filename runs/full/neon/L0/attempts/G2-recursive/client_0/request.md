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

Goal of each revision: raise the average 25-trial anytime score on unseen tasks, not on the shown traces.

1. Diagnose before editing.
   - Separate validity failures (crashes, timeouts, NaNs, invalid indices) from weak decisions; fix validity first.
   - Locate where the current policy loses anytime score: early trials (weak picks or stalls right after warm start), mid/late trials (trapped in a local optimum or plateau), or specific geometries (high vs low dimension, huge pending pools, skewed/log-spaced features, categorical/one-hot columns, heavy-tailed or tied targets).
   - Inspect per-task trajectories across starts, not only the mean. Reject changes that trade broad small losses for a large win on one trace.

2. Check subtle structural blind spots.
   - Unvisited feature regions: never drop columns that are constant in observed points if they vary in pending points; ensure the surrogate assigns honest uncertainty to unseen feature values or categorical levels.
   - Target and input non-stationarity: check whether extreme bad outliers, tiny raw score ranges, flat plateaus, duplicate configurations, or skewed/log-spaced columns distort distances or surrogate variance.
   - Acquisition behavior across the 25-trial horizon: guard against acquisition underflow/ties, over-exploitation on noisy or plateaued landscapes, and over-exploration when few trials remain.

3. Make one coherent, principled change.
   - Form one clear hypothesis explaining the mechanism by which good configurations will be found earlier across unseen search spaces.
   - Prefer self-calibrating mechanisms (priors, transforms, model averaging, adaptive schedules) over hand-tuned constants. Any new constant must have a task-independent justification.
   - Avoid piling heuristics onto an already capable surrogate; simplify or replace weak components rather than stacking patches.

4. Verify rigorously and respect resource budgets.
   - Keep prediction cost linear in pending rows using vectorized matrix ops and chunking so worst-case CPU stays well under 1.0 s even for tens of thousands of candidates and high dimension.
   - Hand-check all array shapes, analytical derivatives, edge cases (all-tied targets, constant columns, duplicate points, negative seeds, single-candidate pools), Cholesky fallbacks, and strict determinism given the seed.

5. Make a falsifiable prediction.
   - State which trial ranges and task regimes should improve, roughly by how much, and what outcome would falsify the hypothesis.

6. Refine this strategy only when evidence reveals a recurring gap in how revisions are diagnosed, designed, or verified. Keep instructions concise, general, and free of task-specific facts.

=== CURRENT POLICY (policy.py) ===
"""Generation 1 search policy: Dimension-scaled BMA-GP with robust warping and LogEI.

Replaces 1-nearest-neighbour epsilon-greedy with Bayesian optimization tailored to
short-horizon (25-trial) finite-pool hyperparameter search:

  1. Input representation: drops globally constant columns (preserving columns that
     vary in X_pending even if constant in X_observed) and blends linear [0, 1]
     coordinates with empirical CDF ranks for non-binary features so log-spaced or
     skewed grids become stationary while binary/one-hot columns remain unchanged.
  2. Target warping: compresses extreme negative outliers smoothly via an asymmetric
     C1 log transform anchored at the median and scaled by the upper spread, keeping
     sharp positive peaks and flat plateaus intact. All-tied targets fall back to
     maximin space-filling exploration.
  3. Surrogate: Bayesian model average over ARD Matern-5/2 and ARD Matern-3/2
     Gaussian processes with profiled GLS constant mean, analytically integrated
     Inverse-Gamma output scale, dimension-scaled LogNormal lengthscale priors
     (l0 = 0.6 * sqrt(d)), and multi-start L-BFGS-B MAP fitting.
  4. Acquisition: exact underflow-free Log Expected Improvement using Ordinary
     Kriging predictive variance and denoised incumbents, marginalized across the
     posterior-weighted GP ensemble in log-space.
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

# Prior hyperparameters (general, dimension-scaled, not tuned to dev tasks)
_IG_A0 = 1.5
_IG_B0 = 1.5
_SIGMA_ELL2 = 1.2 * 1.2
_MU_ETA = math.log(1e-3)
_SIGMA_ETA2 = 2.0 * 2.0
_CHUNK_SIZE = 8192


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
    """Asymmetric C1 lower-tail compression followed by standardization."""
    med = float(np.median(y))
    hi = y[y >= med] - med
    s_hi = float(np.sqrt(np.mean(hi * hi))) if hi.size > 0 else 0.0
    s_all = float(np.std(y))
    thresh = 1e-12 * max(abs(med), abs(float(np.max(y))), 1e-30)
    scale = s_hi if s_hi > thresh else s_all
    if scale <= 0.0:
        return None
    z = (y - med) / scale
    z_warp = np.where(z >= 0.0, z, -np.log1p(-z))
    std_w = float(np.std(z_warp))
    if std_w <= 1e-12:
        return None
    return (z_warp - float(np.mean(z_warp))) / std_w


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
        "L": L,
        "w1": w1,
        "denom": denom,
        "mu0": mu0,
        "alpha": alpha,
        "sf2": sf2,
        "f_best": f_best,
        "nll": nll,
        "theta": theta.copy(),
    }
    return nll, grad, state


def _fit_bma_models(Xo, y):
    """Fit ARD Matern-5/2 and Matern-3/2 GPs via multi-start MAP and weight by BMA."""
    d = Xo.shape[1]
    diff_sq = (Xo[:, None, :] - Xo[None, :, :]) ** 2
    mu_ell = math.log(0.6 * math.sqrt(d))

    bounds = [(math.log(0.02), math.log(20.0 * math.sqrt(d)))] * d + [
        (math.log(1e-5), math.log(0.5))
    ]
    starts = [
        np.concatenate((np.full(d, mu_ell), [math.log(1e-3)])),
        np.concatenate((np.full(d, mu_ell - 1.0), [math.log(1e-4)])),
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

            # Deduplicate modes converging to the same optimum within this kernel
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


def _score_chunk(Xo, Xc, models, log_weights):
    """Compute BMA log Expected Improvement for a chunk of pending configs."""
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

        mu = m["mu0"] + Ks @ m["alpha"]
        V = solve_triangular(m["L"], Ks.T, lower=True, check_finite=False)
        u_ok = 1.0 - (Ks @ m["w1"])
        var_unit = 1.0 - np.sum(V * V, axis=0) + (u_ok * u_ok) / m["denom"]
        sigma = np.sqrt(m["sf2"] * np.maximum(var_unit, 1e-12))
        log_terms[idx] = log_weights[idx] + _log_ei(mu, sigma, m["f_best"])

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

    log_weights = np.log(weights)
    best_idx = 0
    best_val = -np.inf
    for start in range(0, m, _CHUNK_SIZE):
        end = min(start + _CHUNK_SIZE, m)
        scores = _score_chunk(Xo_p, Xp_p[start:end], models, log_weights)
        scores = scores + 1e-12 * rng.random(end - start)
        local_idx = int(np.argmax(scores))
        local_val = float(scores[local_idx])
        if local_val > best_val:
            best_val = local_val
            best_idx = start + local_idx

    return best_idx

DEVELOPMENT EVIDENCE (dev tasks only; these tasks are never used for selection or test)
Current policy: mean dev score 0.9528 over 12 tasks x 3 starts. Policy failures: 0 episodes. CPU/decision mean 0.010s, max 0.024s.
Branch history: G1 promoted
Previous attempts in this line of work (what was tried, in the proposer's own words):
  G1 promoted (dev 0.9528): Diagnosis: G0 (1-NN + 0.1 random) loses heavily on three general regimes visible in dev traces: (1) flat/tied or plateaued landscapes (D05 early trials, D03 for 15+ trials) where 1-NN breaks ties randomly in Voronoi cells and fails to explore unseen feature levels (columns constant in observed data yet varying in X_pending); (2) multi-dimensional spaces with irrelevant features (D02, D07, D11) whe
Previous attempt: promoted. beat the current policy on held-out selection tasks
  Its dev score was 0.9528; policy failures 0.

Per task (alias | n configs | d features | mean score | incumbent after trials 1,3,5,10,15,20,25,... averaged over starts | failures):
D01 | n=296 | d=3 | 0.972 | 0.833 0.893 0.926 1.000 1.000 1.000 1.000 | 0
D02 | n=9874 | d=8 | 0.842 | 0.769 0.769 0.815 0.843 0.870 0.870 0.870 | 0
D03 | n=5971 | d=6 | 0.960 | 0.674 0.795 0.988 1.000 1.000 1.000 1.000 | 0
D04 | n=970 | d=6 | 0.969 | 0.910 0.910 0.910 0.955 1.000 1.000 1.000 | 0
D05 | n=99 | d=2 | 0.922 | 0.053 0.667 1.000 1.000 1.000 1.000 1.000 | 0
D06 | n=112 | d=8 | 0.998 | 0.975 1.000 1.000 1.000 1.000 1.000 1.000 | 0
D07 | n=8793 | d=10 | 0.906 | 0.795 0.869 0.900 0.911 0.920 0.923 0.931 | 0
D08 | n=483 | d=2 | 0.973 | 0.667 1.000 1.000 1.000 1.000 1.000 1.000 | 0
D09 | n=2618 | d=18 | 0.994 | 0.987 0.990 0.992 0.993 0.996 0.996 0.996 | 0
D10 | n=1979 | d=10 | 0.996 | 0.989 0.989 0.992 0.996 0.998 0.998 0.998 | 0
D11 | n=200 | d=9 | 0.911 | 0.821 0.845 0.917 0.917 0.917 0.917 0.952 | 0
D12 | n=672 | d=9 | 0.990 | 0.964 0.972 0.987 0.990 0.996 0.996 0.998 | 0

Failures of the current policy (first 3):
  none

Example traces (first start of the two lowest-scoring dev tasks). Each step: trial, chosen config (first 6 features), recorded score.
D02 (score 0.823; best possible normalized 1.000):
  init 1: x=[0.05, 0.25, 0.00, 0.00, 1.00, 1.00] y=0.731 (norm 0.486)
  init 2: x=[0.23, 0.39, 0.00, 0.00, 1.00, 1.00] y=0.753 (norm 0.792)
  init 3: x=[0.46, 0.00, 1.00, 0.80, 0.00, 0.00] y=0.71 (norm 0.194)
  init 4: x=[0.38, 0.00, 1.00, 0.40, 0.00, 0.00] y=0.734 (norm 0.528)
  init 5: x=[0.57, 0.00, 1.00, 1.00, 0.00, 0.00] y=0.709 (norm 0.181)
  trial 1: x=[0.31, 0.76, 0.00, 0.00, 1.00, 1.00] y=0.698 (norm 0.028)
  trial 2: x=[0.99, 0.42, 0.00, 0.00, 1.00, 1.00] y=0.742 (norm 0.639)
  trial 3: x=[0.01, 0.43, 0.00, 0.00, 1.00, 1.00] y=0.751 (norm 0.764)
  trial 4: x=[0.01, 0.38, 0.00, 0.00, 1.00, 1.00] y=0.747 (norm 0.708)
  trial 5: x=[0.31, 0.43, 0.00, 0.00, 1.00, 1.00] y=0.752 (norm 0.778)
  trial 6: x=[0.36, 0.40, 0.00, 0.00, 1.00, 1.00] y=0.753 (norm 0.792)
  trial 7: x=[0.27, 0.41, 0.00, 0.00, 1.00, 1.00] y=0.756 (norm 0.833)
  trial 8: x=[0.24, 0.41, 0.00, 0.00, 1.00, 1.00] y=0.752 (norm 0.778)
  trial 9: x=[0.35, 0.43, 0.00, 0.00, 1.00, 1.00] y=0.748 (norm 0.722)
  trial 10: x=[0.31, 0.39, 0.00, 0.00, 1.00, 1.00] y=0.752 (norm 0.778)
  trial 11: x=[0.28, 0.40, 0.00, 0.00, 1.00, 1.00] y=0.754 (norm 0.806)
  trial 12: x=[0.30, 0.39, 0.00, 0.00, 1.00, 1.00] y=0.75 (norm 0.750)
  trial 13: x=[0.22, 0.44, 0.00, 0.00, 1.00, 1.00] y=0.747 (norm 0.708)
  trial 14: x=[0.10, 0.41, 0.00, 0.00, 1.00, 1.00] y=0.754 (norm 0.806)
  trial 15: x=[0.03, 0.41, 0.00, 0.00, 1.00, 1.00] y=0.747 (norm 0.708)
  trial 16: x=[0.37, 0.39, 0.00, 0.00, 1.00, 1.00] y=0.75 (norm 0.750)
  trial 17: x=[0.34, 0.40, 0.00, 0.00, 1.00, 1.00] y=0.756 (norm 0.833)
  trial 18: x=[0.38, 0.39, 0.00, 0.00, 1.00, 1.00] y=0.75 (norm 0.750)
  trial 19: x=[0.33, 0.41, 0.00, 0.00, 1.00, 1.00] y=0.754 (norm 0.806)
  trial 20: x=[0.39, 0.40, 0.00, 0.00, 1.00, 1.00] y=0.756 (norm 0.833)
  trial 21: x=[0.51, 0.41, 0.00, 0.00, 1.00, 1.00] y=0.754 (norm 0.806)
  trial 22: x=[0.51, 0.41, 0.00, 0.00, 1.00, 1.00] y=0.754 (norm 0.806)
  trial 23: x=[0.42, 0.40, 0.00, 0.00, 1.00, 1.00] y=0.756 (norm 0.833)
  trial 24: x=[0.53, 0.40, 0.00, 0.00, 1.00, 1.00] y=0.754 (norm 0.806)
  trial 25: x=[0.51, 0.41, 0.00, 0.00, 1.00, 1.00] y=0.752 (norm 0.778)
D07 (score 0.954; best possible normalized 1.000):
  init 1: x=[1.00, 0.00, 0.15, 0.03, 0.74, 0.00] y=0.9388 (norm 0.642)
  init 2: x=[0.97, 0.00, 0.28, 0.63, 0.78, 0.00] y=0.9355 (norm 0.556)
  init 3: x=[0.99, 0.00, 0.09, 0.97, 0.93, 0.00] y=0.942 (norm 0.725)
  init 4: x=[0.94, 0.00, 0.15, 0.23, 0.63, 0.00] y=0.9425 (norm 0.739)
  init 5: x=[0.93, 0.00, 0.22, 0.87, 0.73, 0.00] y=0.9366 (norm 0.582)
  trial 1: x=[0.97, 0.00, 0.00, 0.98, 0.90, 0.00] y=0.9421 (norm 0.728)
  trial 2: x=[0.71, 0.00, 0.15, 0.71, 0.00, 1.00] y=0.9501 (norm 0.938)
  trial 3: x=[0.00, 1.00, 0.15, 0.10, 0.00, 1.00] y=0.9432 (norm 0.757)
  trial 4: x=[0.98, 0.00, 0.00, 0.03, 0.00, 1.00] y=0.9421 (norm 0.728)
  trial 5: x=[0.70, 0.00, 0.09, 0.99, 0.00, 1.00] y=0.9481 (norm 0.886)
  trial 6: x=[0.88, 0.00, 0.28, 0.64, 0.00, 1.00] y=0.9499 (norm 0.932)
  trial 7: x=[0.82, 0.00, 0.26, 0.71, 0.00, 1.00] y=0.9413 (norm 0.706)
  trial 8: x=[0.93, 0.00, 0.00, 0.64, 0.00, 1.00] y=0.9445 (norm 0.789)
  trial 9: x=[0.75, 0.00, 0.22, 0.53, 0.00, 1.00] y=0.9487 (norm 0.901)
  trial 10: x=[0.79, 0.00, 0.28, 0.89, 0.00, 1.00] y=0.9509 (norm 0.958)
  trial 11: x=[0.84, 0.00, 0.24, 0.88, 0.00, 1.00] y=0.9514 (norm 0.973)
  trial 12: x=[0.83, 0.00, 0.22, 0.88, 0.00, 1.00] y=0.9512 (norm 0.966)
  trial 13: x=[0.78, 0.00, 0.28, 0.94, 0.00, 1.00] y=0.9497 (norm 0.927)
  trial 14: x=[0.00, 1.00, 0.29, 0.87, 0.69, 0.00] y=0.9436 (norm 0.767)
  trial 15: x=[0.88, 0.00, 0.26, 0.85, 0.00, 1.00] y=0.9509 (norm 0.958)
  trial 16: x=[0.85, 0.00, 0.26, 0.99, 0.00, 1.00] y=0.9511 (norm 0.965)
  trial 17: x=[0.82, 0.00, 0.22, 0.96, 0.00, 1.00] y=0.9513 (norm 0.968)
  trial 18: x=[0.72, 0.00, 0.24, 0.89, 0.58, 0.00] y=0.9509 (norm 0.958)
  trial 19: x=[0.90, 0.00, 0.29, 0.96, 0.93, 0.00] y=0.9421 (norm 0.728)
  trial 20: x=[0.85, 0.00, 0.22, 0.95, 0.46, 0.00] y=0.9511 (norm 0.965)
  trial 21: x=[0.77, 0.00, 0.19, 0.87, 0.50, 0.00] y=0.9509 (norm 0.959)
  trial 22: x=[0.86, 0.00, 0.19, 0.82, 0.00, 1.00] y=0.952 (norm 0.986)
  trial 23: x=[0.82, 0.00, 0.19, 0.76, 0.00, 1.00] y=0.9516 (norm 0.976)
  trial 24: x=[0.90, 0.00, 0.15, 0.95, 0.00, 1.00] y=0.9523 (norm 0.994)
  trial 25: x=[0.87, 0.00, 0.15, 0.83, 0.00, 1.00] y=0.9518 (norm 0.981)
