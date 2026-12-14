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
<complete Python source, at most 20000 characters>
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

Goal: raise the average anytime score on unseen tasks, not on the traces shown.

1. Diagnose before editing.
   - Locate losses: early trials (weak first picks), late stalls, or task shapes (many/few configs, many/few dimensions, flat, tied or peaked scores).
   - Read the traces, not just the means. Look for repeated identical scores: a policy that keeps returning the incumbent value is exploiting a plateau and learning nothing. Check whether the acquisition can tell "predicted good" from "likely to improve".
   - Separate failures (crashes, timeouts, invalid indices) from weak choices. Fix failures first.
   - Prefer per-task evidence to the mean. A change that helps a few tasks a lot and hurts many a little is usually overfit.

2. Form one hypothesis and make one coherent change.
   - State the mechanism: why will this choice find better configurations earlier?
   - Prefer general mechanisms:
     - uncertainty-aware surrogates;
     - improvement-based acquisitions;
     - scale-free handling of scores (ranks or quantiles), so tiny ranges, outliers and ties behave alike;
     - priors that scale with dimension;
     - robust handling of duplicates and one-hot columns.
   - Set constants from first principles (units, dimension, budget), never from the shown tasks. Say why.

3. Write code that cannot fail the episode.
   - You may have no tools to run code. Derive gradients and numerics on paper and check signs and shapes twice.
   - Wrap the main path in a guarded fallback to a simple valid rule. Always return an in-range integer.
   - Guard non-finite scores, singular matrices, 1-D inputs and tiny pending sets.
   - Keep cost near linear in pending rows, process large pending sets in chunks, and bound optimizer iterations. Stay well under the CPU limit.
   - Stay deterministic given the seed.

4. Make a checkable prediction.
   - Name the tasks or trial ranges that should improve, by roughly how much, and what result would falsify the idea.
   - On the next revision, compare that prediction with the new evidence before proposing anything else. If it failed, say why before changing direction.

5. Edit these instructions only where evidence shows the process failed. Keep them general, short and free of task-specific facts.

=== CURRENT POLICY (policy.py) ===
"""Generation 1 search policy: Gaussian-process expected improvement on rank-warped scores.

Failure addressed: the 1-nearest-neighbour greedy rule has no notion of uncertainty. When several
tried configurations share the best score (a plateau), every untried neighbour of them is predicted
to equal the incumbent. The policy keeps sampling that plateau and learns nothing new. Random
exploration (10%) was the only way out, and it was too rare and undirected.

Change (one coherent idea): an uncertainty-aware surrogate with an acquisition that values
*improvement*, not predicted level.
  * Scores are rank-warped to normal quantiles, then standardized. This makes the policy invariant
    to the raw scale (tiny score ranges, outliers, two-valued plateaus).
  * Matern-5/2 ARD Gaussian process. Hyperparameters are a MAP fit with analytic gradients.
    Lengthscale prior median is 0.5*sqrt(d): distances in the unit cube grow like sqrt(d), so a
    fixed prior would make high-d tasks look uncorrelated.
  * Log expected improvement, computed stably for very negative z. Tried plateau regions get
    near-zero improvement value, so the search moves to uncertain regions automatically.
  * No epsilon-random moves. Exploration comes from posterior variance and decays as evidence
    grows.
  * Any numerical failure falls back to the previous 1-NN greedy rule (never raises).
Cost: O(k^3 + m*k*d) per decision with k <= 30; prediction is chunked to bound memory.
"""
import numpy as np
from scipy.linalg import cho_solve, solve_triangular
from scipy.optimize import minimize
from scipy.special import ndtr, ndtri
from scipy.stats import rankdata

_SQ5 = np.sqrt(5.0)
_INV_SQRT_2PI = 1.0 / np.sqrt(2.0 * np.pi)
_LOG_SQRT_2PI = 0.5 * np.log(2.0 * np.pi)
_JITTER = 1e-8
_CHUNK = 20000
# Priors on log hyperparameters (chosen from first principles, not tuned to tasks).
_S_L = 1.0                    # log-lengthscale prior std (median set per task: 0.5*sqrt(d))
_MU_F, _S_F = 0.0, 1.0        # log signal variance (data are standardized)
_MU_N, _S_N = np.log(1e-2), 2.0  # log noise variance


def _as2d(a):
    a = np.nan_to_num(np.asarray(a, dtype=float), nan=0.0, posinf=1.0, neginf=0.0)
    if a.ndim == 1:
        a = a.reshape(-1, 1)
    return a


def _warp(y):
    y = np.asarray(y, dtype=float).reshape(-1).copy()
    k = len(y)
    fin = np.isfinite(y)
    if not fin.any():
        return np.zeros(k)
    y[~fin] = y[fin].min()
    if np.ptp(y) <= 0.0:
        return np.zeros(k)
    u = (rankdata(y, method="average") - 0.5) / k
    z = ndtri(u)
    sd = z.std()
    if not np.isfinite(sd) or sd <= 0.0:
        return np.zeros(k)
    return (z - z.mean()) / sd


def _matern(r):
    s = _SQ5 * r
    return (1.0 + s + s * s / 3.0) * np.exp(-s)


def _objective(theta, D, z, mu_l):
    d = D.shape[2]
    k = len(z)
    ll = theta[:d]
    lsf = theta[d]
    lsn = theta[d + 1]
    sf2 = np.exp(lsf)
    sn2 = np.exp(lsn)
    Dw = D * np.exp(-2.0 * ll)                       # D_j / l_j^2, shape (k, k, d)
    s = _SQ5 * np.sqrt(np.maximum(Dw.sum(axis=2), 0.0))
    e = np.exp(-s)
    Kf = sf2 * (1.0 + s + s * s / 3.0) * e
    K = Kf + (sn2 + _JITTER) * np.eye(k)
    try:
        L = np.linalg.cholesky(K)
    except np.linalg.LinAlgError:
        return 1e10, np.zeros_like(theta)
    alpha = cho_solve((L, True), z)
    A = cho_solve((L, True), np.eye(k))
    W = np.outer(alpha, alpha) - A
    G = sf2 * (5.0 / 3.0) * (1.0 + s) * e             # dK/dlog l_j = G * D_j / l_j^2
    grad = np.empty(d + 2)
    grad[:d] = -0.5 * np.einsum("ab,abj->j", W * G, Dw)
    grad[d] = -0.5 * np.sum(W * Kf)
    grad[d + 1] = -0.5 * sn2 * np.trace(W)
    nll = 0.5 * float(z @ alpha) + float(np.log(np.diag(L)).sum())
    rl = (ll - mu_l) / _S_L
    rf = (lsf - _MU_F) / _S_F
    rn = (lsn - _MU_N) / _S_N
    nll += 0.5 * (float(rl @ rl) + rf * rf + rn * rn)
    grad[:d] += rl / _S_L
    grad[d] += rf / _S_F
    grad[d + 1] += rn / _S_N
    if not np.isfinite(nll) or not np.all(np.isfinite(grad)):
        return 1e10, np.zeros_like(theta)
    return nll, grad


def _fit(Xo, z):
    k, d = Xo.shape
    diff = Xo[:, None, :] - Xo[None, :, :]
    D = diff * diff
    mu_l = np.log(0.5 * np.sqrt(d))
    lo = np.r_[np.full(d, np.log(0.01)), np.log(0.05), np.log(1e-6)]
    hi = np.r_[np.full(d, np.log(50.0)), np.log(20.0), np.log(1.0)]
    bounds = list(zip(lo, hi))
    default = np.clip(np.r_[np.full(d, mu_l), _MU_F, _MU_N], lo, hi)
    best_theta, best_f = None, np.inf
    for shift in (0.0, -1.0):
        x0 = np.clip(np.r_[np.full(d, mu_l + shift), _MU_F, _MU_N], lo, hi)
        try:
            res = minimize(_objective, x0, args=(D, z, mu_l), jac=True,
                           method="L-BFGS-B", bounds=bounds,
                           options={"maxiter": 50})
            th = np.clip(np.asarray(res.x, dtype=float), lo, hi)
            f = float(_objective(th, D, z, mu_l)[0])
        except Exception:
            th = x0
            f = float(_objective(x0, D, z, mu_l)[0])
        if np.isfinite(f) and f < best_f:
            best_theta, best_f = th, f
    if best_theta is None:
        best_theta = default
    return best_theta


def _log_ei(mu, sig, best):
    u = (mu - best) / sig
    out = np.empty_like(u)
    hi = u > -25.0
    uh = u[hi]
    h = _INV_SQRT_2PI * np.exp(-0.5 * uh * uh) + uh * ndtr(uh)
    out[hi] = np.log(np.maximum(h, 1e-300))
    ul = u[~hi]
    out[~hi] = (-0.5 * ul * ul - _LOG_SQRT_2PI - 2.0 * np.log(-ul)
                + np.log1p(-3.0 / (ul * ul)))
    return out + np.log(sig)


def _gp_ei(Xo, y, Xp, rng):
    k, d = Xo.shape
    m = Xp.shape[0]
    z = _warp(y)
    theta = _fit(Xo, z)
    ell = np.exp(theta[:d])
    sf2 = float(np.exp(theta[d]))
    sn2 = float(np.exp(theta[d + 1]))
    Xs = Xo / ell
    dif = Xs[:, None, :] - Xs[None, :, :]
    Kf = sf2 * _matern(np.sqrt(np.maximum((dif * dif).sum(axis=2), 0.0)))
    L = None
    for jit in (_JITTER, 1e-6, 1e-4, 1e-2):
        try:
            L = np.linalg.cholesky(Kf + (sn2 + jit) * np.eye(k))
            break
        except np.linalg.LinAlgError:
            L = None
    if L is None:
        raise np.linalg.LinAlgError("covariance not positive definite")
    alpha = cho_solve((L, True), z)
    fbest = float(z.max())
    sq_o = (Xs * Xs).sum(axis=1)
    scores = np.empty(m)
    for a in range(0, m, _CHUNK):
        P = Xp[a:a + _CHUNK] / ell
        r2 = (P * P).sum(axis=1)[:, None] + sq_o[None, :] - 2.0 * (P @ Xs.T)
        Kpo = sf2 * _matern(np.sqrt(np.maximum(r2, 0.0)))
        mu = Kpo @ alpha
        V = solve_triangular(L, Kpo.T, lower=True)
        var = sf2 - (V * V).sum(axis=0)
        sig = np.sqrt(np.maximum(var, 1e-12))
        scores[a:a + _CHUNK] = _log_ei(mu, sig, fbest)
    scores = np.where(np.isfinite(scores), scores, -np.inf)
    if not np.isfinite(scores).any():
        raise ValueError("no finite acquisition values")
    scores = scores + 1e-9 * rng.random(m)          # deterministic tie-break
    return int(np.argmax(scores))


def _nn_fallback(Xo, y, Xp, rng):
    y = np.asarray(y, dtype=float).reshape(-1)
    y = np.where(np.isfinite(y), y, -np.inf)
    d2 = (Xp * Xp).sum(1)[:, None] + (Xo * Xo).sum(1)[None, :] - 2.0 * Xp @ Xo.T
    pred = y[np.argmin(d2, axis=1)]
    pred = np.where(np.isfinite(pred), pred, -1e300)
    pred = pred + 1e-12 * rng.random(len(pred))
    return int(np.argmax(pred))


def suggest(X_observed, y_observed, X_pending, seed):
    Xp = _as2d(X_pending)
    m = Xp.shape[0]
    if m <= 1:
        return 0
    try:
        rng = np.random.default_rng(abs(int(seed)))
    except Exception:
        rng = np.random.default_rng(0)
    try:
        Xo = _as2d(X_observed)
        y = np.asarray(y_observed, dtype=float).reshape(-1)
        if Xo.shape[1] != Xp.shape[1] or Xo.shape[0] != len(y) or len(y) == 0:
            raise ValueError("shape mismatch")
        idx = _gp_ei(Xo, y, Xp, rng)
        if 0 <= idx < m:
            return int(idx)
    except Exception:
        pass
    try:
        idx = _nn_fallback(_as2d(X_observed), y_observed, Xp, rng)
        if 0 <= idx < m:
            return int(idx)
    except Exception:
        pass
    return int(rng.integers(m))

DEVELOPMENT EVIDENCE (dev tasks only; these tasks are never used for selection or test)
Current policy: mean dev score 0.9401 over 12 tasks x 3 starts. Policy failures: 0 episodes. CPU/decision mean 0.006s, max 0.013s.
Branch history: G1 promoted; G2 rejected; G3 rejected; G4 rejected
Previous attempts in this line of work (what was tried, in the proposer's own words):
  G2 rejected (dev 0.9458): Failure: G1 claimed to stop plateau re-sampling, but D11 still shows it. The incumbent never moves past the initial best (0.821 at every checkpoint). In the shown trace, 10 of 25 picks return the identical score 0.7136.

Diagnosis: the inputs, not the scores, are the problem. In D11, two of the six shown columns sit at 0.00-0.01 for nearly every row, and a single outlier fixes the min-max scale. I
  G3 rejected (dev 0.9520): Failure: G1 bets everything on one MAP hyperparameter setting fitted to only 5-30 points. In the lowest dev task, 10 of 25 picks return the same score, which is below the incumbent. The incumbent never moves past the initial best on any start.

A single confident fit can smooth the isolated best value away as noise, or prune inputs as irrelevant. Either way, the well-sampled plateau gets the highe
  G4 rejected (dev 0.9498): Failure: on D11 the incumbent never moves past the initial best (0.821 on every start). Ten picks land on the tied score 0.7136. The trace shows the likely cause: two columns sit at 0.00-0.01 for almost every configuration because one outlier (1.00) sets the min-max scale. Their real variation is invisible to the GP at any sensible lengthscale. The model can only exploit the broad tied region it d
Previous attempt: rejected. valid but did not beat the current policy on held-out selection tasks
  Its dev score was 0.9498; policy failures 0.

Per task (alias | n configs | d features | mean score | incumbent after trials 1,3,5,10,15,20,25,... averaged over starts | failures):
D01 | n=296 | d=3 | 0.977 | 0.836 0.931 0.934 1.000 1.000 1.000 1.000 | 0
D02 | n=9874 | d=8 | 0.834 | 0.769 0.806 0.806 0.829 0.847 0.847 0.870 | 0
D03 | n=5971 | d=6 | 0.907 | 0.741 0.770 0.770 0.895 0.984 1.000 1.000 | 0
D04 | n=970 | d=6 | 0.977 | 0.910 0.910 0.940 0.982 1.000 1.000 1.000 | 0
D05 | n=99 | d=2 | 0.947 | 0.333 0.719 1.000 1.000 1.000 1.000 1.000 | 0
D06 | n=112 | d=8 | 0.999 | 0.981 1.000 1.000 1.000 1.000 1.000 1.000 | 0
D07 | n=8793 | d=10 | 0.962 | 0.828 0.879 0.965 0.975 0.977 0.977 0.995 | 0
D08 | n=483 | d=2 | 0.882 | 0.667 0.667 0.676 1.000 1.000 1.000 1.000 | 0
D09 | n=2618 | d=18 | 0.992 | 0.981 0.988 0.988 0.989 0.991 0.997 0.999 | 0
D10 | n=1979 | d=10 | 0.994 | 0.982 0.984 0.989 0.995 0.997 0.998 0.998 | 0
D11 | n=200 | d=9 | 0.821 | 0.821 0.821 0.821 0.821 0.821 0.821 0.821 | 0
D12 | n=672 | d=9 | 0.988 | 0.965 0.982 0.982 0.984 0.991 0.998 0.998 | 0

Failures of the current policy (first 3):
  none

Example traces (first start of the two lowest-scoring dev tasks). Each step: trial, chosen config (first 6 features), recorded score.
D11 (score 0.821; best possible normalized 1.000):
  init 1: x=[0.32, 0.00, 0.00, 0.28, 0.13, 1.00] y=0.705 (norm 0.571)
  init 2: x=[0.85, 0.00, 0.00, 0.37, 0.81, 1.00] y=0.7084 (norm 0.643)
  init 3: x=[0.74, 0.00, 0.01, 0.35, 0.10, 0.00] y=0.7153 (norm 0.786)
  init 4: x=[0.20, 0.00, 0.00, 0.23, 0.86, 1.00] y=0.717 (norm 0.821)
  init 5: x=[0.62, 0.00, 0.01, 0.10, 0.88, 1.00] y=0.6775 (norm 0.000)
  trial 1: x=[0.06, 0.00, 0.01, 0.52, 0.99, 1.00] y=0.693 (norm 0.321)
  trial 2: x=[0.21, 0.00, 0.00, 0.25, 0.99, 1.00] y=0.6878 (norm 0.214)
  trial 3: x=[0.20, 0.00, 0.00, 0.39, 0.99, 0.00] y=0.6964 (norm 0.393)
  trial 4: x=[0.89, 0.00, 0.00, 0.28, 0.17, 0.00] y=0.7067 (norm 0.607)
  trial 5: x=[0.14, 0.00, 0.00, 0.10, 0.93, 1.00] y=0.6913 (norm 0.286)
  trial 6: x=[0.90, 0.00, 0.00, 0.27, 0.04, 0.00] y=0.7118 (norm 0.714)
  trial 7: x=[0.12, 0.00, 0.00, 0.59, 0.08, 0.00] y=0.7136 (norm 0.750)
  trial 8: x=[0.26, 0.00, 0.00, 0.54, 0.01, 0.00] y=0.7136 (norm 0.750)
  trial 9: x=[0.00, 1.00, 0.00, 0.34, 0.20, 1.00] y=0.7101 (norm 0.679)
  trial 10: x=[0.96, 0.00, 0.00, 0.36, 0.89, 0.00] y=0.6964 (norm 0.393)
  trial 11: x=[0.57, 0.00, 0.00, 0.37, 0.02, 1.00] y=0.7136 (norm 0.750)
  trial 12: x=[0.03, 0.00, 0.00, 0.10, 0.07, 1.00] y=0.7118 (norm 0.714)
  trial 13: x=[0.01, 0.00, 0.00, 0.59, 0.24, 0.00] y=0.7136 (norm 0.750)
  trial 14: x=[0.83, 0.00, 0.00, 0.06, 0.01, 0.00] y=0.6998 (norm 0.464)
  trial 15: x=[0.90, 0.00, 0.01, 0.45, 0.08, 1.00] y=0.7136 (norm 0.750)
  trial 16: x=[0.88, 0.00, 0.00, 0.52, 0.04, 1.00] y=0.7136 (norm 0.750)
  trial 17: x=[0.24, 0.00, 0.00, 0.41, 0.01, 0.00] y=0.7136 (norm 0.750)
  trial 18: x=[0.04, 0.00, 0.00, 0.00, 0.54, 0.00] y=0.705 (norm 0.571)
  trial 19: x=[0.90, 0.00, 0.00, 0.42, 0.08, 1.00] y=0.7136 (norm 0.750)
  trial 20: x=[0.71, 0.00, 0.00, 0.24, 0.95, 1.00] y=0.7153 (norm 0.786)
  trial 21: x=[0.58, 0.00, 0.00, 0.46, 0.20, 0.00] y=0.7136 (norm 0.750)
  trial 22: x=[0.39, 0.00, 0.01, 0.30, 0.87, 1.00] y=0.6827 (norm 0.107)
  trial 23: x=[0.92, 0.00, 0.00, 0.32, 0.05, 1.00] y=0.7153 (norm 0.786)
  trial 24: x=[0.39, 0.00, 0.01, 0.50, 0.04, 1.00] y=0.7136 (norm 0.750)
  trial 25: x=[0.85, 0.00, 0.00, 0.23, 0.03, 0.00] y=0.7101 (norm 0.679)
D02 (score 0.834; best possible normalized 1.000):
  init 1: x=[0.05, 0.25, 0.00, 0.00, 1.00, 1.00] y=0.731 (norm 0.486)
  init 2: x=[0.23, 0.39, 0.00, 0.00, 1.00, 1.00] y=0.753 (norm 0.792)
  init 3: x=[0.46, 0.00, 1.00, 0.80, 0.00, 0.00] y=0.71 (norm 0.194)
  init 4: x=[0.38, 0.00, 1.00, 0.40, 0.00, 0.00] y=0.734 (norm 0.528)
  init 5: x=[0.57, 0.00, 1.00, 1.00, 0.00, 0.00] y=0.709 (norm 0.181)
  trial 1: x=[0.37, 0.54, 0.00, 0.00, 1.00, 1.00] y=0.708 (norm 0.167)
  trial 2: x=[0.97, 0.36, 0.00, 0.00, 1.00, 1.00] y=0.75 (norm 0.750)
  trial 3: x=[0.02, 0.37, 0.00, 0.00, 1.00, 1.00] y=0.749 (norm 0.736)
  trial 4: x=[0.70, 0.41, 0.00, 0.00, 1.00, 1.00] y=0.747 (norm 0.708)
  trial 5: x=[0.38, 0.36, 0.00, 0.00, 1.00, 1.00] y=0.752 (norm 0.778)
  trial 6: x=[0.27, 0.41, 0.00, 0.00, 1.00, 1.00] y=0.756 (norm 0.833)
  trial 7: x=[0.13, 0.44, 0.00, 0.00, 1.00, 1.00] y=0.749 (norm 0.736)
  trial 8: x=[1.00, 0.00, 1.00, 0.00, 1.00, 0.00] y=0.744 (norm 0.667)
  trial 9: x=[0.96, 0.23, 0.00, 0.00, 1.00, 1.00] y=0.752 (norm 0.778)
  trial 10: x=[0.00, 0.00, 1.00, 0.00, 1.00, 0.00] y=0.746 (norm 0.694)
  trial 11: x=[0.33, 0.41, 0.00, 0.00, 1.00, 1.00] y=0.754 (norm 0.806)
  trial 12: x=[0.98, 1.00, 0.00, 0.00, 1.00, 1.00] y=0.7 (norm 0.056)
  trial 13: x=[0.00, 0.85, 0.00, 0.00, 1.00, 1.00] y=0.7 (norm 0.056)
  trial 14: x=[1.00, 0.00, 1.00, 0.00, 1.00, 0.00] y=0.733 (norm 0.514)
  trial 15: x=[0.93, 0.15, 0.00, 0.00, 1.00, 1.00] y=0.751 (norm 0.764)
  trial 16: x=[1.00, 0.73, 0.00, 0.00, 1.00, 1.00] y=0.7 (norm 0.056)
  trial 17: x=[0.04, 0.15, 0.00, 0.00, 1.00, 1.00] y=0.728 (norm 0.444)
  trial 18: x=[0.00, 0.00, 1.00, 0.00, 1.00, 0.00] y=0.712 (norm 0.222)
  trial 19: x=[1.00, 0.29, 0.00, 0.00, 1.00, 1.00] y=0.745 (norm 0.681)
  trial 20: x=[1.00, 0.49, 0.00, 0.00, 1.00, 1.00] y=0.73 (norm 0.472)
  trial 21: x=[0.52, 0.31, 0.00, 0.00, 1.00, 1.00] y=0.759 (norm 0.875)
  trial 22: x=[0.55, 0.25, 0.00, 0.00, 1.00, 1.00] y=0.752 (norm 0.778)
  trial 23: x=[0.49, 0.00, 1.00, 0.00, 1.00, 0.00] y=0.744 (norm 0.667)
  trial 24: x=[0.52, 0.32, 0.00, 0.00, 1.00, 1.00] y=0.76 (norm 0.889)
  trial 25: x=[0.00, 0.00, 1.00, 1.00, 0.00, 0.00] y=0.702 (norm 0.083)
