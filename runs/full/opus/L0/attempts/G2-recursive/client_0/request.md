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

Goal: raise the mean anytime score on unseen tasks, not on the traces you were shown. Good configurations found early count as much as finding the best at all.

1. Diagnose before editing.
   - Locate the losses. They may be early (weak picks after the warm start), late (stalls), or tied to task shape: many vs few configs, many vs few dims, flat vs peaked scores.
   - Read traces for repeated patterns. Two to watch for are re-sampling configurations whose scores tie with the incumbent (a plateau trap) and a warm start whose scores are all equal or nearly equal (no signal).
   - Fix failures first: crashes, timeouts, invalid indices. Then fix weak choices.
   - Look at per-task scores. A change that helps a few tasks a lot and hurts many a little is usually overfit.

2. One hypothesis, one coherent change.
   - State the mechanism: why should this choice find good configurations earlier?
   - Prefer changes that generalize: scale-free score handling (ranks or quantiles), calibrated uncertainty, exploration driven by uncertainty rather than fixed random draws, and robust handling of ties, outliers, constant or one-hot columns, duplicate configurations and non-finite scores.
   - Do not tune constants to the shown tasks. Justify each constant without reference to them.
   - The bar is standard Bayesian optimization, not random search. Explain why your change should beat a plain GP with expected improvement.

3. Respect the budget and stay valid.
   - Keep cost linear in pending rows, and keep hyperparameter fitting at a fixed small cost in the number of observed rows.
   - Avoid heavy imports if their cost could land inside a decision.
   - Deterministic given the seed. Use the seed only for tie-breaks or explicit randomness.
   - Wrap the main method in a fallback chain (simpler model, then seeded random) and check the final index.
   - With no tools, trace every edge case by hand before submitting: m=1, all scores tied, NaN/inf scores, constant columns, duplicate rows, k=5 vs k=29, the largest m and d, and numerical underflow in the acquisition (use log or asymptotic forms).

4. Make a checkable prediction.
   - Name the tasks or trial ranges that should change, by roughly how much, and what result would falsify the idea.

5. Edit these instructions only where the evidence shows the process failed. Keep them general, short and free of task-specific facts.

=== CURRENT POLICY (policy.py) ===
"""Generation 1 search policy: Gaussian-process expected improvement on rank-transformed scores.

Change from G0 (1-nearest-neighbour greedy + 10% random exploration):
  * Scores are replaced by tie-averaged normal scores (rank -> inverse normal CDF), then
    standardised. This makes the surrogate invariant to the raw, task-dependent scale. It is
    robust to outliers such as diverged runs, and it represents plateaus of identical scores
    as flat regions rather than as spikes.
  * The surrogate is a GP with an ARD squared-exponential kernel and learned noise. Its
    hyperparameters are fitted by MAP: the marginal likelihood plus a weak log-normal prior on
    lengthscales, centred on a value that grows with sqrt(d) because typical distances in the
    unit cube grow that way.
  * The next configuration maximises log expected improvement over the best observed
    (transformed) score. Exploration therefore comes from posterior uncertainty instead of
    from random draws. G0 kept re-sampling neighbours of a tied plateau, because 1-NN
    predicts the plateau value with no upside. EI gives those neighbours little value and
    moves to uncertain regions.
  * If the scores are all tied there is no signal, and EI reduces to maximising posterior
    variance, which is space filling.
  * Constant feature columns are dropped. Non-finite scores are treated as the worst score.
    Any numerical failure falls back to 1-NN greedy, and then to a seeded random index.

NumPy + math only (no SciPy import, so the import cost is negligible). Cost per decision is
O(m*k*d) for prediction plus a fixed number of O(k^3 + d*k^2) hyperparameter steps
(k <= 30), so it stays linear in the number of pending rows.
"""
import math
import numpy as np

# Constants chosen from general GP practice, not tuned on any task.
LS_PRIOR_SD = 1.0                      # sd of log-lengthscale prior
LS_PRIOR_BASE = 0.4                    # prior median lengthscale for d=1 (times sqrt(d))
NOISE_PRIOR_MU = math.log(1e-2)        # prior median noise variance (standardised scale)
NOISE_PRIOR_SD = 1.5
LOG_LS_LO, LOG_LS_HI = math.log(0.02), math.log(50.0)
LOG_NOISE_LO, LOG_NOISE_HI = math.log(1e-5), math.log(0.5)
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


def _objective(theta, D, z, mu_l):
    """Negative log marginal likelihood + log-priors, and its gradient (log-parameters)."""
    nd = D.shape[0]
    k = len(z)
    ll = theta[:nd]
    ln = float(theta[nd])
    inv_l2 = np.exp(-2.0 * ll)
    S = np.tensordot(inv_l2, D, axes=1)
    Kr = np.exp(-0.5 * S)
    noise = math.exp(ln)
    K = Kr + (noise + JITTER) * np.eye(k)
    L = np.linalg.cholesky(K)
    Linv = np.linalg.inv(L)
    Kinv = Linv.T @ Linv
    alpha = Kinv @ z
    val = 0.5 * float(z @ alpha) + float(np.log(np.diag(L)).sum())
    W = Kinv - np.outer(alpha, alpha)
    g = np.empty(nd + 1)
    g[:nd] = 0.5 * inv_l2 * np.tensordot(D, W * Kr, axes=([1, 2], [0, 1]))
    g[nd] = 0.5 * noise * float(np.trace(W))
    dl = ll - mu_l
    val += 0.5 * float(dl @ dl) / LS_PRIOR_SD ** 2
    g[:nd] += dl / LS_PRIOR_SD ** 2
    dn = ln - NOISE_PRIOR_MU
    val += 0.5 * dn * dn / NOISE_PRIOR_SD ** 2
    g[nd] += dn / NOISE_PRIOR_SD ** 2
    return val, g


def _fit(Xo, z, mu_l):
    nd = Xo.shape[1]
    diff = Xo[:, None, :] - Xo[None, :, :]
    D = np.ascontiguousarray(np.transpose(diff * diff, (2, 0, 1)))   # (nd, k, k)
    lo = np.concatenate([np.full(nd, LOG_LS_LO), [LOG_NOISE_LO]])
    hi = np.concatenate([np.full(nd, LOG_LS_HI), [LOG_NOISE_HI]])
    default = np.clip(np.concatenate([np.full(nd, mu_l), [NOISE_PRIOR_MU]]), lo, hi)
    best_theta, best_val = None, np.inf
    for shift, ln0 in ((0.0, math.log(1e-2)), (-1.0, math.log(1e-3))):
        theta = np.clip(np.concatenate([np.full(nd, mu_l + shift), [ln0]]), lo, hi)
        m1 = np.zeros(nd + 1)
        m2 = np.zeros(nd + 1)
        for t in range(1, ADAM_STEPS + 1):
            try:
                val, g = _objective(theta, D, z, mu_l)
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
            val, _ = _objective(theta, D, z, mu_l)
            if np.isfinite(val) and val < best_val:
                best_val, best_theta = val, theta.copy()
        except np.linalg.LinAlgError:
            pass
    return default if best_theta is None else best_theta


def _log_ei(Xo, Xp, z, theta):
    nd = Xo.shape[1]
    k = Xo.shape[0]
    ls = np.exp(theta[:nd])
    noise = math.exp(float(theta[nd]))
    A = Xo / ls
    B = Xp / ls
    a2 = (A * A).sum(1)
    sqo = np.maximum(a2[:, None] + a2[None, :] - 2.0 * A @ A.T, 0.0)
    K = np.exp(-0.5 * sqo) + (noise + JITTER) * np.eye(k)
    L = np.linalg.cholesky(K)
    Linv = np.linalg.inv(L)
    alpha = Linv.T @ (Linv @ z)
    sqp = np.maximum((B * B).sum(1)[:, None] + a2[None, :] - 2.0 * B @ A.T, 0.0)
    Ks = np.exp(-0.5 * sqp)
    mean = Ks @ alpha
    V = Ks @ Linv.T
    var = np.maximum(1.0 - (V * V).sum(1), 1e-12)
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
    nd = Xo.shape[1]
    z = _normal_scores(y)
    mu_l = math.log(LS_PRIOR_BASE) + 0.5 * math.log(nd)
    if np.all(z == 0.0):
        theta = np.concatenate([np.full(nd, mu_l), [NOISE_PRIOR_MU]])
    else:
        theta = _fit(Xo, z, mu_l)
    score = _log_ei(Xo, Xp, z, theta)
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
Current policy: mean dev score 0.9284 over 12 tasks x 3 starts. Policy failures: 0 episodes. CPU/decision mean 0.009s, max 0.025s.
Branch history: G1 promoted
Previous attempts in this line of work (what was tried, in the proposer's own words):
  G1 promoted (dev 0.9284): Failure: G0 is greedy on a 1-NN surrogate with no notion of uncertainty. On D03 half the observed configs tie at the top score. 1-NN predicts that tied value for their neighbours, so the argmax keeps sampling plateau neighbours, with no expected upside, and stays at 0.660 for 20 trials. On D05 the warm-start scores are nearly identical, so early picks are weak (0.28 after trial 1), and D11 stalls 
Previous attempt: promoted. beat the current policy on held-out selection tasks
  Its dev score was 0.9284; policy failures 0.

Per task (alias | n configs | d features | mean score | incumbent after trials 1,3,5,10,15,20,25,... averaged over starts | failures):
D01 | n=296 | d=3 | 0.966 | 0.882 0.949 0.952 0.952 0.965 1.000 1.000 | 0
D02 | n=9874 | d=8 | 0.856 | 0.782 0.829 0.829 0.833 0.875 0.898 0.898 | 0
D03 | n=5971 | d=6 | 0.878 | 0.741 0.864 0.864 0.879 0.879 0.883 0.971 | 0
D04 | n=970 | d=6 | 0.958 | 0.910 0.910 0.910 0.943 0.989 0.989 0.989 | 0
D05 | n=99 | d=2 | 0.922 | 0.333 0.667 0.947 1.000 1.000 1.000 1.000 | 0
D06 | n=112 | d=8 | 0.999 | 0.981 1.000 1.000 1.000 1.000 1.000 1.000 | 0
D07 | n=8793 | d=10 | 0.968 | 0.823 0.912 0.974 0.977 0.986 0.986 0.986 | 0
D08 | n=483 | d=2 | 0.790 | 0.667 0.667 0.667 0.676 0.676 1.000 1.000 | 0
D09 | n=2618 | d=18 | 0.994 | 0.988 0.988 0.994 0.995 0.995 0.995 0.997 | 0
D10 | n=1979 | d=10 | 0.994 | 0.982 0.989 0.989 0.995 0.996 0.996 0.997 | 0
D11 | n=200 | d=9 | 0.821 | 0.821 0.821 0.821 0.821 0.821 0.821 0.821 | 0
D12 | n=672 | d=9 | 0.994 | 0.964 0.979 0.987 0.999 0.999 0.999 0.999 | 0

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
  trial 2: x=[0.92, 0.36] y=0.6533 (norm 0.000)
  trial 3: x=[0.91, 0.00] y=0.6533 (norm 0.000)
  trial 4: x=[0.95, 0.00] y=1 (norm 1.000)
  trial 5: x=[0.94, 0.00] y=0.6533 (norm 0.000)
  trial 6: x=[0.33, 0.53] y=0.6533 (norm 0.000)
  trial 7: x=[0.18, 0.00] y=0.6533 (norm 0.000)
  trial 8: x=[0.47, 0.00] y=0.6533 (norm 0.000)
  trial 9: x=[0.61, 0.85] y=0.6533 (norm 0.000)
  trial 10: x=[0.09, 0.80] y=0.6533 (norm 0.000)
  trial 11: x=[0.99, 0.34] y=0.6533 (norm 0.000)
  trial 12: x=[0.72, 0.59] y=0.6533 (norm 0.000)
  trial 13: x=[0.27, 0.95] y=0.6533 (norm 0.000)
  trial 14: x=[0.51, 0.57] y=0.6533 (norm 0.000)
  trial 15: x=[0.32, 0.00] y=0.9995 (norm 0.999)
  trial 16: x=[0.27, 0.10] y=0.6533 (norm 0.000)
  trial 17: x=[0.37, 0.01] y=0.6533 (norm 0.000)
  trial 18: x=[0.99, 0.12] y=0.6533 (norm 0.000)
  trial 19: x=[0.29, 0.00] y=0.9995 (norm 0.999)
  trial 20: x=[0.13, 0.40] y=0.6533 (norm 0.000)
  trial 21: x=[0.42, 0.84] y=0.6533 (norm 0.000)
  trial 22: x=[0.32, 0.05] y=0.6533 (norm 0.000)
  trial 23: x=[0.96, 0.04] y=0.6533 (norm 0.000)
  trial 24: x=[0.25, 0.00] y=0.9995 (norm 0.999)
  trial 25: x=[0.57, 0.30] y=0.6533 (norm 0.000)
D11 (score 0.821; best possible normalized 1.000):
  init 1: x=[0.32, 0.00, 0.00, 0.28, 0.13, 1.00] y=0.705 (norm 0.571)
  init 2: x=[0.85, 0.00, 0.00, 0.37, 0.81, 1.00] y=0.7084 (norm 0.643)
  init 3: x=[0.74, 0.00, 0.01, 0.35, 0.10, 0.00] y=0.7153 (norm 0.786)
  init 4: x=[0.20, 0.00, 0.00, 0.23, 0.86, 1.00] y=0.717 (norm 0.821)
  init 5: x=[0.62, 0.00, 0.01, 0.10, 0.88, 1.00] y=0.6775 (norm 0.000)
  trial 1: x=[0.06, 0.00, 0.01, 0.52, 0.99, 1.00] y=0.693 (norm 0.321)
  trial 2: x=[0.14, 0.00, 0.00, 0.10, 0.93, 1.00] y=0.6913 (norm 0.286)
  trial 3: x=[0.39, 0.00, 0.01, 0.30, 0.87, 1.00] y=0.6827 (norm 0.107)
  trial 4: x=[0.21, 0.00, 0.00, 0.25, 0.99, 1.00] y=0.6878 (norm 0.214)
  trial 5: x=[0.10, 0.00, 0.00, 0.38, 0.68, 1.00] y=0.6998 (norm 0.464)
  trial 6: x=[0.71, 0.00, 0.00, 0.36, 0.16, 1.00] y=0.717 (norm 0.821)
  trial 7: x=[0.68, 0.00, 0.00, 0.36, 0.23, 1.00] y=0.7067 (norm 0.607)
  trial 8: x=[0.75, 0.00, 0.00, 0.37, 0.07, 1.00] y=0.7118 (norm 0.714)
  trial 9: x=[0.14, 0.00, 0.00, 0.17, 0.79, 0.00] y=0.681 (norm 0.071)
  trial 10: x=[0.68, 0.00, 0.00, 0.32, 0.10, 0.00] y=0.705 (norm 0.571)
  trial 11: x=[0.80, 0.00, 0.00, 0.21, 0.24, 1.00] y=0.7033 (norm 0.536)
  trial 12: x=[0.92, 0.00, 0.00, 0.32, 0.05, 1.00] y=0.7153 (norm 0.786)
  trial 13: x=[0.88, 0.00, 0.00, 0.52, 0.04, 1.00] y=0.7136 (norm 0.750)
  trial 14: x=[0.90, 0.00, 0.00, 0.42, 0.08, 1.00] y=0.7136 (norm 0.750)
  trial 15: x=[0.89, 0.00, 0.00, 0.28, 0.17, 0.00] y=0.7067 (norm 0.607)
  trial 16: x=[0.57, 0.00, 0.00, 0.19, 0.03, 1.00] y=0.6947 (norm 0.357)
  trial 17: x=[0.90, 0.00, 0.00, 0.27, 0.04, 0.00] y=0.7118 (norm 0.714)
  trial 18: x=[0.79, 0.00, 0.00, 0.58, 0.23, 0.00] y=0.7136 (norm 0.750)
  trial 19: x=[0.73, 0.00, 0.00, 0.59, 0.12, 0.00] y=0.7136 (norm 0.750)
  trial 20: x=[0.87, 0.00, 0.00, 0.55, 0.36, 1.00] y=0.7136 (norm 0.750)
  trial 21: x=[0.85, 0.00, 0.00, 0.53, 0.43, 0.00] y=0.7136 (norm 0.750)
  trial 22: x=[0.90, 0.00, 0.00, 0.57, 0.56, 0.00] y=0.7136 (norm 0.750)
  trial 23: x=[0.76, 0.00, 0.00, 0.46, 0.61, 0.00] y=0.7153 (norm 0.786)
  trial 24: x=[0.61, 0.00, 0.00, 0.52, 0.64, 0.00] y=0.7136 (norm 0.750)
  trial 25: x=[0.81, 0.00, 0.00, 0.37, 0.55, 1.00] y=0.6964 (norm 0.393)
