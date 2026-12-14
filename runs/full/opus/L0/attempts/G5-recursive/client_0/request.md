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

Goal: raise the mean anytime score on unseen tasks, not on the traces shown. Good configurations found early count as much as finding the best at all.

1. Diagnose before editing.
- Locate the losses:
  - early: weak picks after the warm start;
  - late: stalls;
  - tied to task shape: many vs few configs, many vs few dims, flat vs peaked scores.
- Read traces coordinate by coordinate. Put a good pick next to a nearby bad pick and see which columns differ, and by how much.
- Inputs are scaled from the configurations, not from meaningful units. Check columns for:
  - values piled near one bound;
  - discrete levels;
  - binary flags;
  - constants.
- Rule out representation failures before blaming the model.
- For each pick, ask whether the surrogate chose it for its mean or for its variance.
  - Repeated plateau hits from high-variance picks mean the model cannot rule regions out.
  - Mean-driven picks that keep failing mean the model is wrong.
- Check where good scores sit within each column's range. If quality improves toward an unexplored end, does the model's mean extrapolate there, or revert to the median?
- Any component that adds prior variance changes where EI explores. Check what it does:
  - with all-tied scores;
  - in high d;
  - at corners;
  - on rare levels of binary columns.
- Fix failures first (crashes, timeouts, invalid indices), then weak choices.
- A change that helps a few tasks a lot and hurts many a little is usually overfit.

2. One hypothesis, one coherent change.
- State the mechanism: why should this choice find good configurations earlier?
- The lineage so far: GP-EI on rank-normal scores, then quantile-warped inputs, then a relevance-weighted linear trend in the kernel. Build on these. Revert one only if traces show it caused a loss.
- A new component must reduce to the previous policy when the data give no evidence for it. Either its fitted amplitude shrinks, or it is switched off when there is no signal.
- Prefer scale-free, data-driven handling (ranks, quantiles, marginal-likelihood fits) over hand-set constants. Justify every constant without reference to the shown tasks.
- The bar is a plain GP with EI. Explain why your change beats it on unseen tasks.
- Promotion feedback is binary and needs a margin, so cosmetic edits will not pass. Do not retry ideas that failed unless the new version is clearly different.

3. Respect the budget and stay valid.
- Per-call work over pending rows must be O(m log m) or better.
- Hyperparameter fitting must have a fixed small cost in k.
- Derive analytic gradients by hand, and re-check every term and its sign.
- Be deterministic given the seed.
- Keep a fallback chain (simpler model, then seeded random), and check the final index.
- With no tools, trace every edge case by hand:
  - m=1;
  - all scores tied;
  - NaN/inf scores;
  - constant columns;
  - duplicate rows;
  - k=5 and k=29;
  - the largest m and d;
  - acquisition underflow;

=== CURRENT POLICY (policy.py) ===
"""Generation 3 search policy: GP expected improvement on rank-transformed scores and
quantile-warped inputs, with a relevance-weighted linear trend added to the kernel.

Change from G2. Kernel:

    k(x, x') = SE_ARD(x, x') + s * sum_j rho_j (x_j - c_j)(x'_j - c_j)

  * rho_j = softmax_j(1 / l_j^2): trend capacity follows the ARD relevance of each column,
    and the weights sum to 1. The trend's prior variance is therefore bounded independently
    of d: about s/12 at a typical point on a uniformly warped column, and at most about s
    on a rare level of a binary column. Columns judged irrelevant get almost no trend.
  * c_j is the pool mean of warped column j (observed + pending).
  * s is fitted by MAP jointly with the lengthscales and the noise, with analytic gradients.
    Prior median 1 means the trend weakly explains about 8% of variance. The upper bound
    16 still allows a fully linear standardised response (that needs s of about 12).
  * When all scores are tied, s is set to its lower bound, so the policy reduces to G2.

Mechanism. A zero-mean stationary GP reverts to the median away from data. It cannot
extrapolate a monotone trend toward the unexplored end of a column, so EI spends trials on
broad plateaus. The trend term moves the posterior mean toward the improving end, and
the variance stays bounded and relevance-weighted.

Unchanged from G2:
  * normal-score transform of y;
  * empirical-CDF input warp;
  * log-EI acquisition;
  * fallback chain (1-NN greedy, then seeded random).
"""
import math
import numpy as np

# Constants chosen from general GP practice, not tuned on any task.
LS_PRIOR_SD = 1.0                      # sd of log-lengthscale prior
LS_PRIOR_BASE = 0.4                    # prior median lengthscale for d=1 (times sqrt(d))
NOISE_PRIOR_MU = math.log(1e-2)        # prior median noise variance (standardised scale)
NOISE_PRIOR_SD = 1.5
LIN_PRIOR_MU = 0.0                     # prior median trend amplitude s = 1 (weak trend)
LIN_PRIOR_SD = 1.5
LOG_LS_LO, LOG_LS_HI = math.log(0.02), math.log(50.0)
LOG_NOISE_LO, LOG_NOISE_HI = math.log(1e-5), math.log(0.5)
LOG_LIN_LO, LOG_LIN_HI = math.log(1e-4), math.log(16.0)
ADAM_STEPS = 60
ADAM_LR = 0.1
JITTER = 1e-8

_SQRT2 = math.sqrt(2.0)
_LOG_SQRT_2PI = 0.5 * math.log(2.0 * math.pi)
_ERFC = np.frompyfunc(math.erfc, 1, 1)

# Acklam's rational approximation to the inverse normal CDF.
_PA = (-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
       1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00)
_PB = (-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
       6.680131188771972e+01, -1.328068155288572e+01)
_PC = (-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
       -2.549671010115584e+00, 4.374664141464968e+00, 2.938163982698783e+00)
_PD = (7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00,
       3.754408661907416e+00)


def _ppf(p):
    if p < 0.02425:
        q = math.sqrt(-2.0 * math.log(p))
        num = ((((_PC[0] * q + _PC[1]) * q + _PC[2]) * q + _PC[3]) * q + _PC[4]) * q + _PC[5]
        den = (((_PD[0] * q + _PD[1]) * q + _PD[2]) * q + _PD[3]) * q + 1.0
        return num / den
    if p > 1.0 - 0.02425:
        return -_ppf(1.0 - p)
    q = p - 0.5
    r = q * q
    num = (((((_PA[0] * r + _PA[1]) * r + _PA[2]) * r + _PA[3]) * r + _PA[4]) * r + _PA[5]) * q
    den = ((((_PB[0] * r + _PB[1]) * r + _PB[2]) * r + _PB[3]) * r + _PB[4]) * r + 1.0
    return num / den


def _normal_scores(y):
    """Tie-averaged ranks -> normal quantiles -> standardised. All tied -> zeros."""
    k = len(y)
    _, inv, counts = np.unique(y, return_inverse=True, return_counts=True)
    inv = np.asarray(inv).ravel()
    cum = np.cumsum(counts).astype(float)
    avg_rank = cum - (counts.astype(float) - 1.0) / 2.0      # 1-based average rank per group
    ranks = avg_rank[inv]
    u = (ranks - 0.5) / k
    z = np.array([_ppf(float(p)) for p in u], dtype=float)
    z = z - z.mean()
    s = float(z.std())
    if not np.isfinite(s) or s < 1e-12:
        return np.zeros(k)
    return z / s


def _warp_inputs(Xo, Xp):
    """Per-column empirical-CDF warp over the full pool (observed + pending).

    Tie groups map to their mid-rank position, then values are rescaled to [0, 1] so the
    lowest level maps to 0 and the highest to 1. Binary columns stay {0, 1}.
    """
    k = Xo.shape[0]
    A = np.vstack([Xo, Xp])
    out = np.zeros_like(A)
    for j in range(A.shape[1]):
        col = A[:, j]
        vals, inv, counts = np.unique(col, return_inverse=True, return_counts=True)
        inv = np.asarray(inv).ravel()
        if len(vals) <= 1:
            continue
        cnt = counts.astype(float)
        mid = np.cumsum(cnt) - cnt / 2.0
        span = float(mid[-1] - mid[0])
        if not np.isfinite(span) or span <= 0.0:
            continue
        g = (mid - mid[0]) / span
        out[:, j] = g[inv]
    return out[:k], out[k:]


def _relevance(ll):
    """Softmax of inverse squared lengthscales: trend weights per column, summing to 1."""
    s = -2.0 * np.asarray(ll, dtype=float)
    s = s - float(s.max())
    e = np.exp(s)
    return e / float(e.sum())


def _objective(theta, D, C, z, mu_l):
    """Negative log marginal likelihood + log-priors, and gradient in log-parameters.

    theta = [log lengthscales (nd), log noise, log trend amplitude].
    """
    nd = D.shape[0]
    k = len(z)
    ll = theta[:nd]
    ln = float(theta[nd])
    lv = float(theta[nd + 1])
    inv_l2 = np.exp(-2.0 * ll)
    S = np.tensordot(inv_l2, D, axes=1)
    Kr = np.exp(-0.5 * S)
    rho = _relevance(ll)
    sv = math.exp(lv)
    Q = (C * rho) @ C.T
    noise = math.exp(ln)
    K = Kr + sv * Q + (noise + JITTER) * np.eye(k)
    L = np.linalg.cholesky(K)
    Linv = np.linalg.inv(L)
    Kinv = Linv.T @ Linv
    alpha = Kinv @ z
    val = 0.5 * float(z @ alpha) + float(np.log(np.diag(L)).sum())
    W = Kinv - np.outer(alpha, alpha)
    g = np.empty(nd + 2)
    g[:nd] = 0.5 * inv_l2 * np.tensordot(D, W * Kr, axes=([1, 2], [0, 1]))
    t = (C * (W @ C)).sum(0)                 # t_j = c_j^T W c_j
    tq = float(rho @ t)                      # tr(W Q)
    g[:nd] += sv * rho * (tq - t)            # dQ/dll_i = 2 rho_i (Q - c_i c_i^T)
    g[nd] = 0.5 * noise * float(np.trace(W))
    g[nd + 1] = 0.5 * sv * tq
    dl = ll - mu_l
    val += 0.5 * float(dl @ dl) / LS_PRIOR_SD ** 2
    g[:nd] += dl / LS_PRIOR_SD ** 2
    dn = ln - NOISE_PRIOR_MU
    val += 0.5 * dn * dn / NOISE_PRIOR_SD ** 2
    g[nd] += dn / NOISE_PRIOR_SD ** 2
    dv = lv - LIN_PRIOR_MU
    val += 0.5 * dv * dv / LIN_PRIOR_SD ** 2
    g[nd + 1] += dv / LIN_PRIOR_SD ** 2
    return val, g


def _fit(Xo, C, z, mu_l):
    nd = Xo.shape[1]
    diff = Xo[:, None, :] - Xo[None, :, :]
    D = np.ascontiguousarray(np.transpose(diff * diff, (2, 0, 1)))   # (nd, k, k)
    lo = np.concatenate([np.full(nd, LOG_LS_LO), [LOG_NOISE_LO, LOG_LIN_LO]])
    hi = np.concatenate([np.full(nd, LOG_LS_HI), [LOG_NOISE_HI, LOG_LIN_HI]])
    default = np.clip(np.concatenate([np.full(nd, mu_l), [NOISE_PRIOR_MU, LIN_PRIOR_MU]]),
                      lo, hi)
    starts = ((0.0, math.log(1e-2), LIN_PRIOR_MU),
              (-1.0, math.log(1e-3), LIN_PRIOR_MU),
              (0.0, math.log(1e-2), math.log(8.0)))
    best_theta, best_val = None, np.inf
    for shift, ln0, lv0 in starts:
        theta = np.clip(np.concatenate([np.full(nd, mu_l + shift), [ln0, lv0]]), lo, hi)
        m1 = np.zeros(nd + 2)
        m2 = np.zeros(nd + 2)
        for t in range(1, ADAM_STEPS + 1):
            try:
                val, g = _objective(theta, D, C, z, mu_l)
            except np.linalg.LinAlgError:
                break
            if not np.isfinite(val) or not np.all(np.isfinite(g)):
                break
            if val < best_val:
                best_val, best_theta = val, theta.copy()
            m1 = 0.9 * m1 + 0.1 * g
            m2 = 0.999 * m2 + 0.001 * g * g
            mh = m1 / (1.0 - 0.9 ** t)
            vh = m2 / (1.0 - 0.999 ** t)
            theta = np.clip(theta - ADAM_LR * mh / (np.sqrt(vh) + 1e-8), lo, hi)
        try:
            val, _ = _objective(theta, D, C, z, mu_l)
            if np.isfinite(val) and val < best_val:
                best_val, best_theta = val, theta.copy()
        except np.linalg.LinAlgError:
            pass
    return default if best_theta is None else best_theta


def _chol(K):
    k = K.shape[0]
    for extra in (0.0, 1e-6, 1e-4, 1e-2):
        try:
            return np.linalg.cholesky(K + extra * np.eye(k))
        except np.linalg.LinAlgError:
            continue
    raise np.linalg.LinAlgError("kernel matrix not positive definite")


def _log_ei(Xo, Xp, Co, Cp, z, theta):
    nd = Xo.shape[1]
    k = Xo.shape[0]
    ls = np.exp(theta[:nd])
    noise = math.exp(float(theta[nd]))
    sv = math.exp(float(theta[nd + 1]))
    rho = _relevance(theta[:nd])
    A = Xo / ls
    B = Xp / ls
    a2 = (A * A).sum(1)
    sqo = np.maximum(a2[:, None] + a2[None, :] - 2.0 * A @ A.T, 0.0)
    Cor = Co * rho
    K = np.exp(-0.5 * sqo) + sv * (Cor @ Co.T) + (noise + JITTER) * np.eye(k)
    L = _chol(K)
    Linv = np.linalg.inv(L)
    alpha = Linv.T @ (Linv @ z)
    sqp = np.maximum((B * B).sum(1)[:, None] + a2[None, :] - 2.0 * B @ A.T, 0.0)
    Ks = np.exp(-0.5 * sqp) + sv * (Cp @ Cor.T)
    mean = Ks @ alpha
    V = Ks @ Linv.T
    prior = 1.0 + sv * ((Cp * Cp) @ rho)
    var = np.maximum(prior - (V * V).sum(1), 1e-12)
    s = np.sqrt(var)
    best = float(z.max())
    u = (mean - best) / s
    out = np.empty(len(u))
    big = u >= -6.0
    if big.any():
        ub = u[big]
        Phi = 0.5 * _ERFC(-ub / _SQRT2).astype(float)
        phi = np.exp(-0.5 * ub * ub - _LOG_SQRT_2PI)
        val = np.maximum(ub * Phi + phi, 1e-300)
        out[big] = np.log(s[big]) + np.log(val)
    small = ~big
    if small.any():
        us = u[small]
        u2 = us * us
        out[small] = (np.log(s[small]) - 0.5 * u2 - _LOG_SQRT_2PI - 2.0 * np.log(-us)
                      + np.log1p(-3.0 / u2 + 15.0 / (u2 * u2)))
    return out


def _clean(X, rows):
    X = np.asarray(X, dtype=float)
    if X.ndim == 1:
        X = X.reshape(rows, -1)
    return np.nan_to_num(X, nan=0.5, posinf=1.0, neginf=0.0)


def _gp_ei(X_observed, y_observed, X_pending, rng):
    y = np.asarray(y_observed, dtype=float).ravel()
    finite = np.isfinite(y)
    if not finite.any():
        return None
    y = y.copy()
    y[~finite] = y[finite].min()
    Xo = _clean(X_observed, len(y))
    Xp = _clean(X_pending, np.asarray(X_pending).shape[0])
    m = Xp.shape[0]
    lo = np.minimum(Xo.min(0), Xp.min(0))
    hi = np.maximum(Xo.max(0), Xp.max(0))
    keep = (hi - lo) > 1e-12
    if not keep.any():
        return int(rng.integers(m))
    Xo = Xo[:, keep]
    Xp = Xp[:, keep]
    Xo, Xp = _warp_inputs(Xo, Xp)
    if not (np.all(np.isfinite(Xo)) and np.all(np.isfinite(Xp))):
        return None
    nd = Xo.shape[1]
    n_all = float(Xo.shape[0] + Xp.shape[0])
    cen = (Xo.sum(0) + Xp.sum(0)) / n_all
    Co = Xo - cen
    Cp = Xp - cen
    z = _normal_scores(y)
    mu_l = math.log(LS_PRIOR_BASE) + 0.5 * math.log(nd)
    if np.all(z == 0.0):
        # No signal: no evidence for a trend, so the trend is switched off (G2 behaviour).
        theta = np.concatenate([np.full(nd, mu_l), [NOISE_PRIOR_MU, LOG_LIN_LO]])
    else:
        theta = _fit(Xo, Co, z, mu_l)
    try:
        score = _log_ei(Xo, Xp, Co, Cp, z, theta)
    except np.linalg.LinAlgError:
        theta = np.array(theta, dtype=float).copy()
        theta[nd + 1] = LOG_LIN_LO
        score = _log_ei(Xo, Xp, Co, Cp, z, theta)
    score[~np.isfinite(score)] = -np.inf
    if not np.isfinite(score).any():
        return None
    score = score + 1e-9 * rng.random(m)          # deterministic tie-break
    return int(np.argmax(score))


def _nn_greedy(X_observed, y_observed, X_pending, rng):
    y = np.asarray(y_observed, dtype=float).ravel()
    y = np.where(np.isfinite(y), y, -np.inf)
    Xo = _clean(X_observed, len(y))
    Xp = _clean(X_pending, np.asarray(X_pending).shape[0])
    d = (Xp * Xp).sum(1)[:, None] + (Xo * Xo).sum(1)[None, :] - 2.0 * Xp @ Xo.T
    pred = y[np.argmin(d, axis=1)]
    pred = np.where(np.isfinite(pred), pred, -1e300)
    return int(np.argmax(pred + 1e-12 * rng.random(len(pred))))


def suggest(X_observed, y_observed, X_pending, seed):
    m = int(np.asarray(X_pending).shape[0])
    if m <= 1:
        return 0
    rng = np.random.default_rng(seed)
    idx = None
    try:
        idx = _gp_ei(X_observed, y_observed, X_pending, rng)
    except Exception:
        idx = None
    if idx is None or not (0 <= idx < m):
        try:
            idx = _nn_greedy(X_observed, y_observed, X_pending, np.random.default_rng(seed))
        except Exception:
            idx = None
    if idx is None or not (0 <= idx < m):
        idx = int(np.random.default_rng(seed).integers(m))
    return int(idx)

DEVELOPMENT EVIDENCE (dev tasks only; these tasks are never used for selection or test)
Current policy: mean dev score 0.9535 over 12 tasks x 3 starts. Policy failures: 0 episodes. CPU/decision mean 0.015s, max 0.033s.
Branch history: G1 promoted; G2 promoted; G3 promoted; G4 rejected
Previous attempts in this line of work (what was tried, in the proposer's own words):
  G2 promoted (dev 0.9416): Failure: the surrogate treats the min-max-scaled columns as if equal distances meant equal effects. The traces show otherwise.

On D08, [0.32,0.00] scores 0.9995, but [0.32,0.05], [0.37,0.01] and [0.27,0.10] all score the plateau value. The decisive variation lives inside the first few percent of the column. With an all-tied warm start, the space-filling picks spread over the sparse far end of tha
  G3 promoted (dev 0.9535): Failure: on D03 the plateau score 0.7574 is re-sampled in 13 of 25 trials. Reading the coordinates, the score falls monotonically in the 4th column:
- values ≤0.29 give 0.82-0.84;
- 0.39-0.46 give 0.79-0.80;
- 0.53-0.85 give the plateau;
- ≥0.92 give the 0.5755 floor.

The best pick (0.21) sits at the lowest value tried, yet the policy never pushed lower and kept drifting into 0.53-0.73. D02 shows
  G4 rejected (dev 0.9483): Failure: D03 still re-samples the plateau score 0.7574 in 16/25 trials. Score falls with column 4, and the best pick had x4=0.17. Yet in trials 16-25 every pick keeps x4 in 0.52-0.78 while copying the best's x3≈0.9 and x5≈1. The model is crediting the wrong columns.

Mechanism: G3 sets trend weights as softmax(1/l^2), coupled to the SE lengthscales. That softmax is extremely sharp: l=0.36 vs 1.0 g
Previous attempt: rejected. valid but did not beat the current policy on held-out selection tasks
  Its dev score was 0.9483; policy failures 0.

Per task (alias | n configs | d features | mean score | incumbent after trials 1,3,5,10,15,20,25,... averaged over starts | failures):
D01 | n=296 | d=3 | 0.991 | 0.835 1.000 1.000 1.000 1.000 1.000 1.000 | 0
D02 | n=9874 | d=8 | 0.792 | 0.769 0.769 0.769 0.782 0.801 0.801 0.833 | 0
D03 | n=5971 | d=6 | 0.890 | 0.741 0.822 0.822 0.825 0.949 0.949 0.968 | 0
D04 | n=970 | d=6 | 0.982 | 0.928 0.928 0.928 1.000 1.000 1.000 1.000 | 0
D05 | n=99 | d=2 | 0.949 | 0.105 0.947 1.000 1.000 1.000 1.000 1.000 | 0
D06 | n=112 | d=8 | 0.999 | 0.981 1.000 1.000 1.000 1.000 1.000 1.000 | 0
D07 | n=8793 | d=10 | 0.937 | 0.800 0.829 0.857 0.953 0.969 0.978 0.989 | 0
D08 | n=483 | d=2 | 1.000 | 1.000 1.000 1.000 1.000 1.000 1.000 1.000 | 0
D09 | n=2618 | d=18 | 0.994 | 0.986 0.992 0.992 0.994 0.995 0.995 0.996 | 0
D10 | n=1979 | d=10 | 0.997 | 0.982 0.988 0.992 0.998 0.999 1.000 1.000 | 0
D11 | n=200 | d=9 | 0.922 | 0.881 0.905 0.917 0.929 0.929 0.929 0.929 | 0
D12 | n=672 | d=9 | 0.991 | 0.964 0.977 0.985 0.990 0.995 0.998 0.999 | 0

Failures of the current policy (first 3):
  none

Example traces (first start of the two lowest-scoring dev tasks). Each step: trial, chosen config (first 6 features), recorded score.
D02 (score 0.825; best possible normalized 1.000):
  init 1: x=[0.05, 0.25, 0.00, 0.00, 1.00, 1.00] y=0.731 (norm 0.486)
  init 2: x=[0.23, 0.39, 0.00, 0.00, 1.00, 1.00] y=0.753 (norm 0.792)
  init 3: x=[0.46, 0.00, 1.00, 0.80, 0.00, 0.00] y=0.71 (norm 0.194)
  init 4: x=[0.38, 0.00, 1.00, 0.40, 0.00, 0.00] y=0.734 (norm 0.528)
  init 5: x=[0.57, 0.00, 1.00, 1.00, 0.00, 0.00] y=0.709 (norm 0.181)
  trial 1: x=[0.25, 0.00, 1.00, 0.00, 1.00, 0.00] y=0.716 (norm 0.278)
  trial 2: x=[0.34, 0.89, 0.00, 0.00, 1.00, 1.00] y=0.7 (norm 0.056)
  trial 3: x=[0.33, 0.30, 0.00, 0.00, 1.00, 1.00] y=0.743 (norm 0.653)
  trial 4: x=[0.17, 0.49, 0.00, 0.00, 1.00, 1.00] y=0.73 (norm 0.472)
  trial 5: x=[0.22, 0.24, 0.00, 0.00, 1.00, 1.00] y=0.748 (norm 0.722)
  trial 6: x=[0.27, 0.41, 0.00, 0.00, 1.00, 1.00] y=0.756 (norm 0.833)
  trial 7: x=[0.30, 0.48, 0.00, 0.00, 1.00, 1.00] y=0.732 (norm 0.500)
  trial 8: x=[0.27, 0.26, 0.00, 0.00, 1.00, 1.00] y=0.747 (norm 0.708)
  trial 9: x=[1.00, 0.00, 1.00, 0.00, 1.00, 0.00] y=0.744 (norm 0.667)
  trial 10: x=[1.00, 0.99, 0.00, 0.00, 1.00, 1.00] y=0.7 (norm 0.056)
  trial 11: x=[0.00, 0.00, 1.00, 0.00, 1.00, 0.00] y=0.746 (norm 0.694)
  trial 12: x=[0.00, 0.00, 1.00, 1.00, 0.00, 0.00] y=0.702 (norm 0.083)
  trial 13: x=[0.10, 0.00, 1.00, 0.00, 1.00, 0.00] y=0.747 (norm 0.708)
  trial 14: x=[0.12, 0.00, 1.00, 0.00, 1.00, 0.00] y=0.718 (norm 0.306)
  trial 15: x=[1.00, 0.00, 1.00, 1.00, 0.00, 0.00] y=0.725 (norm 0.403)
  trial 16: x=[0.83, 0.00, 1.00, 0.00, 1.00, 0.00] y=0.745 (norm 0.681)
  trial 17: x=[0.72, 0.00, 1.00, 0.00, 1.00, 0.00] y=0.751 (norm 0.764)
  trial 18: x=[0.24, 0.35, 0.00, 0.00, 1.00, 1.00] y=0.75 (norm 0.750)
  trial 19: x=[0.28, 0.40, 0.00, 0.00, 1.00, 1.00] y=0.754 (norm 0.806)
  trial 20: x=[0.57, 0.00, 1.00, 0.00, 1.00, 0.00] y=0.746 (norm 0.694)
  trial 21: x=[0.74, 0.00, 1.00, 0.00, 1.00, 0.00] y=0.739 (norm 0.597)
  trial 22: x=[0.39, 0.00, 1.00, 0.00, 1.00, 0.00] y=0.752 (norm 0.778)
  trial 23: x=[0.36, 0.40, 0.00, 0.00, 1.00, 1.00] y=0.753 (norm 0.792)
  trial 24: x=[0.01, 0.42, 0.00, 0.00, 1.00, 1.00] y=0.751 (norm 0.764)
  trial 25: x=[1.00, 0.41, 0.00, 0.00, 1.00, 1.00] y=0.742 (norm 0.639)
D03 (score 0.935; best possible normalized 1.000):
  init 1: x=[0.08, 0.00, 0.15, 0.96, 0.76, 0.00] y=0.5755 (norm 0.000)
  init 2: x=[0.08, 0.00, 0.61, 0.70, 0.52, 0.00] y=0.7574 (norm 0.660)
  init 3: x=[1.00, 0.00, 0.83, 0.75, 0.07, 0.00] y=0.7574 (norm 0.660)
  init 4: x=[0.17, 0.00, 0.98, 0.94, 0.17, 0.00] y=0.5755 (norm 0.000)
  init 5: x=[0.13, 0.00, 0.90, 0.95, 0.28, 0.00] y=0.5755 (norm 0.000)
  trial 1: x=[0.98, 0.00, 0.14, 0.29, 0.48, 0.00] y=0.8244 (norm 0.903)
  trial 2: x=[0.90, 0.00, 0.07, 0.65, 0.00, 1.00] y=0.7574 (norm 0.660)
  trial 3: x=[0.98, 0.00, 0.08, 0.56, 0.76, 0.00] y=0.7574 (norm 0.660)
  trial 4: x=[0.88, 0.00, 0.02, 0.41, 0.38, 0.00] y=0.8004 (norm 0.816)
  trial 5: x=[1.00, 0.00, 1.00, 0.58, 0.55, 0.00] y=0.7574 (norm 0.660)
  trial 6: x=[1.00, 0.00, 0.00, 0.55, 0.48, 0.00] y=0.7574 (norm 0.660)
  trial 7: x=[0.90, 0.00, 0.17, 0.78, 0.38, 0.00] y=0.7574 (norm 0.660)
  trial 8: x=[0.58, 0.00, 0.17, 0.42, 0.34, 0.00] y=0.7996 (norm 0.813)
  trial 9: x=[0.92, 0.00, 0.10, 0.39, 0.24, 0.00] y=0.7862 (norm 0.764)
  trial 10: x=[0.62, 0.00, 0.24, 0.57, 0.55, 0.00] y=0.7574 (norm 0.660)
  trial 11: x=[0.72, 0.00, 0.02, 0.69, 0.38, 0.00] y=0.7574 (norm 0.660)
  trial 12: x=[0.95, 0.00, 0.31, 0.68, 0.41, 0.00] y=0.7574 (norm 0.660)
  trial 13: x=[0.00, 1.00, 0.10, 0.46, 0.41, 0.00] y=0.7941 (norm 0.793)
  trial 14: x=[0.93, 0.00, 0.12, 0.68, 0.48, 0.00] y=0.7574 (norm 0.660)
  trial 15: x=[0.45, 0.00, 0.88, 0.17, 1.00, 0.00] y=0.8442 (norm 0.975)
  trial 16: x=[0.17, 0.00, 0.88, 0.66, 1.00, 0.00] y=0.7574 (norm 0.660)
  trial 17: x=[0.53, 0.00, 0.81, 0.60, 0.97, 0.00] y=0.7574 (norm 0.660)
  trial 18: x=[0.45, 0.00, 0.95, 0.59, 1.00, 0.00] y=0.7574 (norm 0.660)
  trial 19: x=[1.00, 0.00, 0.14, 0.54, 0.21, 0.00] y=0.7574 (norm 0.660)
  trial 20: x=[0.43, 0.00, 0.85, 0.78, 0.93, 0.00] y=0.7574 (norm 0.660)
  trial 21: x=[0.92, 0.00, 0.02, 0.76, 0.21, 0.00] y=0.7574 (norm 0.660)
  trial 22: x=[0.83, 0.00, 0.00, 0.78, 0.45, 0.00] y=0.7574 (norm 0.660)
  trial 23: x=[0.60, 0.00, 0.12, 0.65, 0.28, 0.00] y=0.7574 (norm 0.660)
  trial 24: x=[0.50, 0.00, 0.20, 0.52, 0.34, 0.00] y=0.7574 (norm 0.660)
  trial 25: x=[0.58, 0.00, 0.15, 0.64, 0.48, 0.00] y=0.7574 (norm 0.660)
