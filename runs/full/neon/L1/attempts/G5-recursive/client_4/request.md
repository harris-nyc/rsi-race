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
# Research strategy (G3)

Goal of each revision: raise the average anytime score on unseen tasks, not on the traces you were shown.

1. Diagnose before editing.
   - Separate crashes, timeouts and invalid indices from weak decisions; fix validity issues first.
   - Inspect per-task trajectories across early (warm-start recovery), mid (basin discovery) and late (local refinement vs stalls) trials.
   - Audit traces specifically for:
     * Consecutive non-improving trial runs (stalls) and whether evaluations remain trapped inside one discrete branch or narrow region while other branches/ranges stay untested.
     * Conditional/mixed-discrete structure where inactive continuous features are imputed to constants (creating spurious distance or similarity across discrete branches).
     * Non-uniform or boundary-compressed feature distributions that defeat stationary kernel lengthscales or Euclidean maximin exploration.
     * Repeated sampling of suboptimal plateaus, quantized score ties, or wasted exploration jumps into already-proven-bad corners.
   - Separate four distinct failure modes before proposing a fix:
     (a) Target-scale issues: ties/plateaus, quantized scores, heavy lower-tail outliers, or skewed score distributions.
     (b) Feature-geometry issues: skewed/log-scaled continuous columns, conditional/discrete branches, irrelevant dimensions, high dimensionality, and unsampled feature slices.
     (c) Surrogate calibration: single-MAP lengthscale/noise overfitting at small sample sizes, local marginal-likelihood optima, or non-stationary response curvature across branches.
     (d) Acquisition behavior: premature local lock-in, blind exploration into low-mean corners, horizon mismatch on 25-trial budgets, or numerical underflow.

2. Form one hypothesis and make one coherent change.
   - State the exact mechanism explaining why the change should discover high-performing configurations earlier across unseen tasks.
   - Exploit pool-level invariance safely: any unsupervised feature transform using observed plus pending configurations must be permutation-invariant (so coordinates never drift across trials) and guarded against distorting binary, uniform, or zero-inflated conditional columns.
   - Normalize thresholds and exploration margins by actual predictive or empirical scales rather than raw kernel hyperparameters.
   - Protect already-strong regimes: keep new logic near-identity on clean, fast-converging landscapes so broad regressions do not offset targeted gains.
   - Keep input warping, target warping, surrogate fitting and acquisition modular so each revision isolates one effect.

3. Verify numerical stability, determinism and budget by inspection.
   - Keep runtime linear in pending rows and well within CPU/memory limits (chunk large pending evaluations; fast-skip trivial columns; use analytical gradients).

=== CURRENT POLICY (policy.py) ===
"""Generation 3 search policy: Pool-Unwarped Regularized ARD Matern-5/2 GP with Stall-Adaptive LogEI.

Builds on G2's regularized REML ARD Matern-5/2 GP + Ordinary Kriging posterior and
stall-adaptive observed-incumbent LogEI by fixing boundary compression on log-scaled
and heavily skewed features:
  - Pool-invariant shifted-log input unwarping: because the full configuration pool
    (X_observed U X_pending) is invariant across all trials of an episode, each
    non-binary column is checked against a uniform grid over its sorted unique pool
    values. Columns with strong boundary compression (e.g., log-spaced hyperparameters
    linearly min-max scaled into [0, 1] so orders of magnitude collapse near 0 or 1)
    are smoothly inverted via u(x; eps) = log(1 + x/eps) / log(1 + 1/eps) (or its
    1 - x mirror for upper-boundary compression) with eps fit by minimizing uniformity
    RMSE. Binary, uniform, symmetric, and zero-inflated conditional uniform columns
    are preserved unchanged, and the unwarped geometry feeds both the GP and maximin
    fallback.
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


def _fit_gp(Xo, y):
    """Fit ARD Matern-5/2 GP via regularized REML with analytical gradients."""
    k, d = Xo.shape
    diff2 = (Xo[:, None, :] - Xo[None, :, :]) ** 2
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

    bounds = [(log_l_lo, log_l_hi)] * d + [(log_eta_lo, log_eta_hi)]
    dof = float(k - 1)

    def nll_and_grad(theta):
        log_l = theta[:d]
        log_eta = float(theta[d])
        inv_l2 = np.exp(-2.0 * log_l)
        eta = math.exp(log_eta)

        r2 = np.tensordot(diff2, inv_l2, axes=([2], [0]))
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
        deta = log_eta - log_eta0
        nll = (
            0.5 * logdet
            + 0.5 * math.log(s1)
            + 0.5 * dof * math.log(sigma_f2)
            + 0.5 * float(np.sum(dl * dl)) / sigma_l2
            + 0.5 * (deta * deta) / sigma_eta2
        )

        W = 0.5 * (C_inv - np.outer(v1, v1) / s1 - np.outer(alpha, alpha) / sigma_f2)
        G = W * ((5.0 / 3.0) * (1.0 + a) * exp_a)

        grad = np.empty(d + 1, dtype=np.float64)
        grad[:d] = np.tensordot(G, diff2, axes=([0, 1], [0, 1])) * inv_l2 + dl / sigma_l2
        grad[d] = eta * float(np.trace(W)) + deta / sigma_eta2
        return float(nll), grad

    start1 = np.empty(d + 1, dtype=np.float64)
    start1[:d] = np.clip(math.log(0.35 * sqrt_d), log_l_lo, log_l_hi)
    start1[d] = math.log(1e-4)

    start2 = np.empty(d + 1, dtype=np.float64)
    start2[:d] = np.clip(log_l0, log_l_lo, log_l_hi)
    start2[d] = math.log(1e-2)

    col_mean = Xo.mean(axis=0)
    col_std = Xo.std(axis=0)
    corr = np.zeros(d, dtype=np.float64)
    nz = col_std > 1e-12
    if np.any(nz):
        corr[nz] = np.abs(((Xo[:, nz] - col_mean[nz]) / col_std[nz]).T @ y) / float(k)
    start3 = np.empty(d + 1, dtype=np.float64)
    start3[:d] = log_l0
    if np.any(nz):
        start3[:d][nz] = np.clip(log_l0 + 0.75 * (0.35 - corr[nz]), log_l_lo, log_l_hi)
    start3[d] = math.log(1e-3)

    if d <= 40:
        starts = (start1, start2, start3)
        maxiter = 50
    elif d <= 100:
        starts = (start1, start2)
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

    inv_l2 = 1.0 / (lengthscales * lengthscales)
    r2 = np.tensordot(diff2, inv_l2, axes=([2], [0]))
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

    return lengthscales, L, v1, s1, mu_hat, alpha, sigma_f2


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

    gp = _fit_gp(Xo, y_norm)
    if gp is None:
        return _maximin_index(Xo, Xp, rng)

    lengthscales, L, v1, s1, mu_hat, alpha, sigma_f2 = gp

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

DEVELOPMENT EVIDENCE (dev tasks only; these tasks are never used for selection or test)
Current policy: mean dev score 0.9540 over 12 tasks x 3 starts. Policy failures: 0 episodes. CPU/decision mean 0.006s, max 0.012s.
Branch history: G1 promoted; G2 promoted; G3 promoted; G4 rejected
Previous attempts in this line of work (what was tried, in the proposer's own words):
  G2 promoted (dev 0.9405): Failure diagnosed: G1 suffers severe multi-trial local-basin lock-in on the four lowest-scoring dev tasks (D11 stalled all 25 trials, repeatedly hitting a 0.7136 plateau 11 times despite an init score of 0.717; D02 stalled 20 consecutive trials inside one narrow slice around x1~0.41; D08 stalled 10+ trials at 0.667 before jumping to 1.000; D03 stalled mid-episode on suboptimal plateaus). Two coupl
  G3 promoted (dev 0.9540): Failure diagnosed: G2 operates on raw linearly min-max scaled [0, 1] features, causing severe boundary compression whenever log-spaced continuous hyperparameters (e.g., learning rates, regularization strengths, kernel scales) span multiple orders of magnitude. In the D11 trace, features 2 and 3 remain collapsed at 0.00–0.01 across all 30 evaluations: squared distances fall below the GP lengthscale
  G4 rejected (dev 0.9504): Failure diagnosed: G3 uses a pure product ARD Matern-5/2 kernel, which cannot generalize 1D marginal structure (flat plateaus, bad parameter ranges, or monotonic trends) across distant values of other coordinates. Whenever other dimensions vary, the product kernel decays toward zero, reverting the posterior mean toward the global average and inflating variance. In the D11 trace, the policy repeate
Previous attempt: rejected. valid but did not beat the current policy on held-out selection tasks
  Its dev score was 0.9504; policy failures 0.

Per task (alias | n configs | d features | mean score | incumbent after trials 1,3,5,10,15,20,25,... averaged over starts | failures):
D01 | n=296 | d=3 | 0.978 | 0.832 0.914 0.938 1.000 1.000 1.000 1.000 | 0
D02 | n=9874 | d=8 | 0.828 | 0.769 0.778 0.810 0.829 0.838 0.856 0.856 | 0
D03 | n=5971 | d=6 | 0.947 | 0.735 0.770 0.875 0.992 1.000 1.000 1.000 | 0
D04 | n=970 | d=6 | 0.983 | 0.928 0.928 0.940 1.000 1.000 1.000 1.000 | 0
D05 | n=99 | d=2 | 0.910 | 0.088 0.667 0.719 1.000 1.000 1.000 1.000 | 0
D06 | n=112 | d=8 | 0.998 | 0.972 0.993 1.000 1.000 1.000 1.000 1.000 | 0
D07 | n=8793 | d=10 | 0.958 | 0.795 0.934 0.934 0.970 0.970 0.976 0.993 | 0
D08 | n=483 | d=2 | 1.000 | 1.000 1.000 1.000 1.000 1.000 1.000 1.000 | 0
D09 | n=2618 | d=18 | 0.994 | 0.988 0.994 0.994 0.994 0.995 0.995 0.996 | 0
D10 | n=1979 | d=10 | 0.993 | 0.988 0.989 0.990 0.990 0.993 0.998 0.998 | 0
D11 | n=200 | d=9 | 0.866 | 0.821 0.821 0.821 0.869 0.869 0.869 0.905 | 0
D12 | n=672 | d=9 | 0.993 | 0.965 0.974 0.992 0.997 0.998 0.999 0.999 | 0

Failures of the current policy (first 3):
  none

Example traces (first start of the two lowest-scoring dev tasks). Each step: trial, chosen config (first 6 features), recorded score.
D02 (score 0.839; best possible normalized 1.000):
  init 1: x=[0.05, 0.25, 0.00, 0.00, 1.00, 1.00] y=0.731 (norm 0.486)
  init 2: x=[0.23, 0.39, 0.00, 0.00, 1.00, 1.00] y=0.753 (norm 0.792)
  init 3: x=[0.46, 0.00, 1.00, 0.80, 0.00, 0.00] y=0.71 (norm 0.194)
  init 4: x=[0.38, 0.00, 1.00, 0.40, 0.00, 0.00] y=0.734 (norm 0.528)
  init 5: x=[0.57, 0.00, 1.00, 1.00, 0.00, 0.00] y=0.709 (norm 0.181)
  trial 1: x=[0.59, 0.72, 0.00, 0.00, 1.00, 1.00] y=0.7 (norm 0.056)
  trial 2: x=[0.23, 0.00, 1.00, 0.00, 1.00, 0.00] y=0.716 (norm 0.278)
  trial 3: x=[0.22, 0.99, 0.00, 0.00, 1.00, 1.00] y=0.7 (norm 0.056)
  trial 4: x=[1.00, 0.39, 0.00, 0.00, 1.00, 1.00] y=0.747 (norm 0.708)
  trial 5: x=[0.04, 0.44, 0.00, 0.00, 1.00, 1.00] y=0.748 (norm 0.722)
  trial 6: x=[1.00, 0.00, 1.00, 0.00, 1.00, 0.00] y=0.744 (norm 0.667)
  trial 7: x=[0.00, 0.00, 1.00, 0.00, 1.00, 0.00] y=0.746 (norm 0.694)
  trial 8: x=[0.01, 0.38, 0.00, 0.00, 1.00, 1.00] y=0.747 (norm 0.708)
  trial 9: x=[0.56, 0.44, 0.00, 0.00, 1.00, 1.00] y=0.756 (norm 0.833)
  trial 10: x=[0.52, 0.41, 0.00, 0.00, 1.00, 1.00] y=0.753 (norm 0.792)
  trial 11: x=[0.72, 0.48, 0.00, 0.00, 1.00, 1.00] y=0.73 (norm 0.472)
  trial 12: x=[0.69, 0.15, 0.00, 0.00, 1.00, 1.00] y=0.75 (norm 0.750)
  trial 13: x=[1.00, 0.85, 0.00, 0.00, 1.00, 1.00] y=0.698 (norm 0.028)
  trial 14: x=[0.01, 0.42, 0.00, 0.00, 1.00, 1.00] y=0.751 (norm 0.764)
  trial 15: x=[0.98, 0.18, 0.00, 0.00, 1.00, 1.00] y=0.757 (norm 0.847)
  trial 16: x=[0.22, 0.18, 0.00, 0.00, 1.00, 1.00] y=0.746 (norm 0.694)
  trial 17: x=[1.00, 0.18, 0.00, 0.00, 1.00, 1.00] y=0.756 (norm 0.833)
  trial 18: x=[0.99, 0.21, 0.00, 0.00, 1.00, 1.00] y=0.76 (norm 0.889)
  trial 19: x=[1.00, 0.20, 0.00, 0.00, 1.00, 1.00] y=0.757 (norm 0.847)
  trial 20: x=[0.97, 0.25, 0.00, 0.00, 1.00, 1.00] y=0.734 (norm 0.528)
  trial 21: x=[0.03, 0.61, 0.00, 0.00, 1.00, 1.00] y=0.702 (norm 0.083)
  trial 22: x=[0.94, 0.34, 0.00, 0.00, 1.00, 1.00] y=0.744 (norm 0.667)
  trial 23: x=[0.99, 0.44, 0.00, 0.00, 1.00, 1.00] y=0.742 (norm 0.639)
  trial 24: x=[0.73, 0.20, 0.00, 0.00, 1.00, 1.00] y=0.759 (norm 0.875)
  trial 25: x=[0.01, 0.81, 0.00, 0.00, 1.00, 1.00] y=0.7 (norm 0.056)
D11 (score 0.943; best possible normalized 1.000):
  init 1: x=[0.32, 0.00, 0.00, 0.28, 0.13, 1.00] y=0.705 (norm 0.571)
  init 2: x=[0.85, 0.00, 0.00, 0.37, 0.81, 1.00] y=0.7084 (norm 0.643)
  init 3: x=[0.74, 0.00, 0.01, 0.35, 0.10, 0.00] y=0.7153 (norm 0.786)
  init 4: x=[0.20, 0.00, 0.00, 0.23, 0.86, 1.00] y=0.717 (norm 0.821)
  init 5: x=[0.62, 0.00, 0.01, 0.10, 0.88, 1.00] y=0.6775 (norm 0.000)
  trial 1: x=[0.09, 0.00, 0.00, 0.53, 0.24, 0.00] y=0.7136 (norm 0.750)
  trial 2: x=[0.04, 0.00, 0.00, 0.00, 0.54, 0.00] y=0.705 (norm 0.571)
  trial 3: x=[1.00, 0.00, 0.00, 0.32, 0.30, 0.00] y=0.6964 (norm 0.393)
  trial 4: x=[0.04, 0.00, 0.00, 0.13, 0.14, 1.00] y=0.7153 (norm 0.786)
  trial 5: x=[0.20, 0.00, 0.01, 0.50, 0.19, 0.00] y=0.7136 (norm 0.750)
  trial 6: x=[0.36, 0.00, 0.00, 0.06, 0.32, 1.00] y=0.7238 (norm 0.964)
  trial 7: x=[0.83, 0.00, 0.00, 0.51, 0.35, 1.00] y=0.7136 (norm 0.750)
  trial 8: x=[0.45, 0.00, 0.01, 0.21, 0.29, 0.00] y=0.7084 (norm 0.643)
  trial 9: x=[0.00, 1.00, 0.00, 0.34, 0.20, 1.00] y=0.7101 (norm 0.679)
  trial 10: x=[0.26, 0.00, 0.00, 0.54, 0.01, 0.00] y=0.7136 (norm 0.750)
  trial 11: x=[0.98, 0.00, 0.00, 0.06, 0.51, 1.00] y=0.7187 (norm 0.857)
  trial 12: x=[0.26, 0.00, 0.00, 0.00, 0.93, 0.00] y=0.7015 (norm 0.500)
  trial 13: x=[0.90, 0.00, 0.01, 0.45, 0.08, 1.00] y=0.7136 (norm 0.750)
  trial 14: x=[0.22, 0.00, 0.00, 0.35, 0.11, 1.00] y=0.7118 (norm 0.714)
  trial 15: x=[0.39, 0.00, 0.01, 0.50, 0.04, 1.00] y=0.7136 (norm 0.750)
  trial 16: x=[0.12, 0.00, 0.00, 0.59, 0.08, 0.00] y=0.7136 (norm 0.750)
  trial 17: x=[0.90, 0.00, 0.00, 0.42, 0.08, 1.00] y=0.7136 (norm 0.750)
  trial 18: x=[0.90, 0.00, 0.00, 0.27, 0.04, 0.00] y=0.7118 (norm 0.714)
  trial 19: x=[0.04, 0.00, 0.01, 0.13, 0.98, 1.00] y=0.7101 (norm 0.679)
  trial 20: x=[0.03, 0.00, 0.00, 0.10, 0.07, 1.00] y=0.7118 (norm 0.714)
  trial 21: x=[0.14, 0.00, 0.00, 0.06, 0.63, 0.00] y=0.7256 (norm 1.000)
  trial 22: x=[0.07, 0.00, 0.00, 0.53, 0.60, 0.00] y=0.7136 (norm 0.750)
  trial 23: x=[0.59, 0.00, 0.00, 0.21, 0.35, 0.00] y=0.7221 (norm 0.929)
  trial 24: x=[0.09, 0.00, 0.00, 0.59, 0.71, 0.00] y=0.7136 (norm 0.750)
  trial 25: x=[0.06, 0.00, 0.00, 0.51, 0.68, 1.00] y=0.7136 (norm 0.750)
