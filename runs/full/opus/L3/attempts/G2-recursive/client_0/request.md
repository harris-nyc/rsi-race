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

Goal: raise the average anytime score on unseen tasks, not on the traces shown.

1. Diagnose before editing.
   - Locate the losses. They can come early (weak picks after the warm start), late (stalls), or from task shape: many vs few configurations, many vs few dimensions, flat, plateaued or peaked score distributions.
   - Separate failures (crashes, timeouts, invalid indices) from weak choices. Fix failures first.
   - Read per-task curves, not only the mean. A change that helps a few tasks a lot and hurts many a little is usually overfit.
   - In traces, count repeated identical scores. If the policy keeps getting the same value back, it is not learning. Check whether its surrogate expresses uncertainty.
   - Check degenerate inputs explicitly: all warm-start scores tied, constant or one-hot columns, duplicate configurations, tiny score ranges, non-finite values.

2. Form one hypothesis and make one coherent change.
   - State the mechanism: why should this choice find good configurations earlier?
   - Prefer changes that generalize: calibrated surrogates, monotone-invariant score transforms, exploration that decays as evidence grows, robust tie handling.
   - Know which standard methods the current policy must beat. If a frozen baseline is stronger, close that gap before inventing new ideas.
   - Avoid tuning constants to the shown tasks. Justify every constant without reference to them, for example by dimension scaling or unit-cube geometry.

3. Respect the budget and the no-tools rule.
   - You may not be able to run code. Write defensively: guard every degenerate case and wrap the main path in a fallback chain that always returns a valid index. Keep everything deterministic given the seed.
   - Bound cost on paper for the largest pending set and the largest dimension. Keep the cost linear in pending rows. Use analytic gradients and few optimizer iterations for any inner fit.
   - Re-read the code for shape errors, sign errors in gradients, and division by zero before submitting.

4. Make a checkable prediction.
   - Name the tasks or trial ranges that should improve, roughly by how much, and the result that would show the idea was wrong.

5. Revise these instructions only where the evidence shows the process failed. Keep them general, short and free of task-specific facts.

=== CURRENT POLICY (policy.py) ===
"""Generation 1 policy: Gaussian-process expected improvement on rank-normalised scores.

Why this replaces 1-nearest-neighbour greedy search:
  * 1-NN predictions carry no uncertainty. When scores sit on plateaus (many tied values),
    1-NN keeps proposing neighbours of points that share the incumbent value, and those
    neighbours return the same value. Expected improvement (EI) gives little value to points
    the model is already sure about, so it moves away from a plateau it has already mapped.
  * When the warm start is entirely tied, 1-NN predictions all tie and the pick is random.
    Here that case falls back to a space-filling (maximin) choice.
  * Raw scores are task-scaled and can be flat or heavy-tailed. Scores are therefore mapped to
    normal scores by rank, with ties sharing an average rank. This makes the surrogate
    invariant to monotone rescaling and robust to outliers and tiny score ranges.

Model: ARD Matern-5/2 GP with MAP hyperparameters. The log-lengthscale prior is centred at
log(0.5) + 0.5*log(d), because distances in the unit cube grow like sqrt(d). Weak priors on
signal and noise variance. L-BFGS-B with analytic gradients, 3 starts. Constant columns are
dropped. Every step is wrapped: on any error the policy falls back to deterministic 1-NN,
then to a seeded random index, so it always returns a valid index.

Cost: hyperparameter fitting is O(k^3 + k^2 d) per evaluation with k <= 30. Prediction is
O(m k d). Both are far below 1 s for m in the tens of thousands.
"""
import numpy as np
from scipy.linalg import solve_triangular, cho_solve
from scipy.optimize import minimize
from scipy.special import ndtr, ndtri
from scipy.stats import rankdata

_LOG2PI = float(np.log(2.0 * np.pi))
_INV_SQRT2PI = float(1.0 / np.sqrt(2.0 * np.pi))
JITTER = 1e-8

# Priors (fixed from generic reasoning about standardised targets in a unit cube).
LS_SD = 1.0                      # sd of log-lengthscale prior
SF_SD = 1.0                      # sd of log signal-variance prior (centred at log 1)
SN_MU = float(np.log(1e-2))      # centre of log noise-variance prior
SN_SD = 2.0
LS_BOUNDS = (float(np.log(0.02)), float(np.log(50.0)))
SF_BOUNDS = (float(np.log(0.05)), float(np.log(20.0)))
SN_BOUNDS = (float(np.log(1e-6)), float(np.log(1.0)))


def _as2d(a):
    a = np.asarray(a, dtype=float)
    if a.ndim == 1:
        a = a.reshape(-1, 1)
    return np.nan_to_num(a, nan=0.0, posinf=1.0, neginf=0.0)


def _clean_y(y):
    y = np.asarray(y, dtype=float).ravel()
    fin = np.isfinite(y)
    if not fin.any():
        return np.zeros_like(y)
    return np.where(fin, y, y[fin].min())


def _rank_normal(y):
    k = len(y)
    r = rankdata(y, method="average")
    z = ndtri((r - 0.5) / k)
    z = z - z.mean()
    s = z.std()
    if not np.isfinite(s) or s < 1e-12:
        return None
    return z / s


def _prep(Xo, Xp):
    lo = np.minimum(Xo.min(0), Xp.min(0))
    hi = np.maximum(Xo.max(0), Xp.max(0))
    span = hi - lo
    keep = span > 1e-12
    if not keep.any():
        return None, None
    sp = span[keep]
    l0 = lo[keep]
    return (Xo[:, keep] - l0) / sp, (Xp[:, keep] - l0) / sp


def _sqdist(A, B):
    d = (A * A).sum(1)[:, None] + (B * B).sum(1)[None, :] - 2.0 * (A @ B.T)
    return np.maximum(d, 0.0)


def _kc(S):
    s = np.sqrt(5.0 * np.maximum(S, 0.0))
    return (1.0 + s + s * s / 3.0) * np.exp(-s)


def _fit(Xo, z):
    k, d = Xo.shape
    D2 = (Xo[:, None, :] - Xo[None, :, :]) ** 2
    mu0 = float(np.log(0.5) + 0.5 * np.log(d))
    I = np.eye(k)
    zeros = np.zeros(d + 2)

    def f(theta):
        ll = theta[:d]
        lsf = theta[d]
        lsn = theta[d + 1]
        inv = np.exp(-2.0 * ll)
        S = np.maximum(D2 @ inv, 0.0)
        s = np.sqrt(5.0 * S)
        e = np.exp(-s)
        Kc = (1.0 + s + s * s / 3.0) * e
        sf2 = np.exp(lsf)
        sn2 = np.exp(lsn)
        K = sf2 * Kc + (sn2 + JITTER) * I
        try:
            L = np.linalg.cholesky(K)
        except np.linalg.LinAlgError:
            return 1e10, zeros.copy()
        alpha = cho_solve((L, True), z)
        Kinv = cho_solve((L, True), I)
        nll = 0.5 * float(z @ alpha) + float(np.log(np.diag(L)).sum()) + 0.5 * k * _LOG2PI
        W = np.outer(alpha, alpha) - Kinv
        G = (sf2 * 5.0 / 3.0) * (1.0 + s) * e
        g_ll = -0.5 * np.einsum("ab,abj->j", W * G, D2) * inv
        g_sf = -0.5 * float(np.sum(W * (sf2 * Kc)))
        g_sn = -0.5 * sn2 * float(np.trace(W))
        nll += 0.5 * float(np.sum(((ll - mu0) / LS_SD) ** 2))
        nll += 0.5 * (lsf / SF_SD) ** 2 + 0.5 * ((lsn - SN_MU) / SN_SD) ** 2
        g_ll = g_ll + (ll - mu0) / LS_SD ** 2
        g_sf += lsf / SF_SD ** 2
        g_sn += (lsn - SN_MU) / SN_SD ** 2
        grad = np.concatenate([g_ll, [g_sf, g_sn]])
        if not np.isfinite(nll) or not np.all(np.isfinite(grad)):
            return 1e10, zeros.copy()
        return float(nll), grad

    bounds = [LS_BOUNDS] * d + [SF_BOUNDS, SN_BOUNDS]
    lo = np.array([b[0] for b in bounds])
    hi = np.array([b[1] for b in bounds])
    best_f, best_x = np.inf, None
    for off in (0.0, -1.0, 1.0):
        x0 = np.clip(np.concatenate([np.full(d, mu0 + off), [0.0, SN_MU]]), lo, hi)
        try:
            res = minimize(f, x0, jac=True, method="L-BFGS-B", bounds=bounds,
                           options={"maxiter": 80})
            fx, xx = float(res.fun), np.clip(np.asarray(res.x, float), lo, hi)
        except Exception:
            fx, xx = f(x0)[0], x0
        if np.isfinite(fx) and fx < best_f:
            best_f, best_x = fx, xx
    if best_x is None or best_f >= 1e10:
        return None
    return best_x


def _posterior(Xo, z, Xp, theta):
    d = Xo.shape[1]
    ls = np.exp(theta[:d])
    sf2 = float(np.exp(theta[d]))
    sn2 = float(np.exp(theta[d + 1]))
    A = Xo / ls
    B = Xp / ls
    K = sf2 * _kc(_sqdist(A, A)) + (sn2 + JITTER) * np.eye(len(A))
    L = np.linalg.cholesky(K)
    alpha = cho_solve((L, True), z)
    Ks = sf2 * _kc(_sqdist(B, A))
    mu = Ks @ alpha
    V = solve_triangular(L, Ks.T, lower=True)
    var = np.maximum(sf2 - (V * V).sum(0), 1e-12)
    return mu, np.sqrt(var)


def _tiebreak(score, rng):
    score = np.nan_to_num(np.asarray(score, float), nan=-np.inf, posinf=np.inf, neginf=-np.inf)
    fin = np.isfinite(score)
    if not fin.any():
        return int(rng.integers(len(score)))
    scale = max(float(np.abs(score[fin]).max()), 1e-300)
    score = np.where(fin, score, -np.inf) + 1e-12 * scale * rng.random(len(score))
    return int(np.argmax(score))


def _gp_ei(Xo, y, Xp, seed):
    rng = np.random.default_rng(seed)
    m = Xp.shape[0]
    Xo2, Xp2 = _prep(Xo, Xp)
    if Xo2 is None:
        return int(rng.integers(m))
    z = _rank_normal(y)
    if z is None:
        # All observed scores tied: no signal yet, so fill space (maximin distance).
        return _tiebreak(_sqdist(Xp2, Xo2).min(1), rng)
    theta = _fit(Xo2, z)
    if theta is None:
        raise RuntimeError("fit failed")
    mu, sd = _posterior(Xo2, z, Xp2, theta)
    sd = np.maximum(sd, 1e-9)
    u = (mu - z.max()) / sd
    ei = np.maximum(sd * (u * ndtr(u) + _INV_SQRT2PI * np.exp(-0.5 * u * u)), 0.0)
    if not np.all(np.isfinite(ei)) or float(ei.max()) <= 1e-300:
        return _tiebreak(mu + 2.0 * sd, rng)
    return _tiebreak(ei, rng)


def _nn(Xo, y, Xp, seed):
    rng = np.random.default_rng(seed)
    pred = y[np.argmin(_sqdist(Xp, Xo), axis=1)]
    return _tiebreak(pred, rng)


def suggest(X_observed, y_observed, X_pending, seed):
    Xp = _as2d(X_pending)
    m = Xp.shape[0]
    if m <= 1:
        return 0
    try:
        Xo = _as2d(X_observed)
        y = _clean_y(y_observed)
        with np.errstate(all="ignore"):
            idx = _gp_ei(Xo, y, Xp, seed)
        if 0 <= idx < m:
            return int(idx)
    except Exception:
        pass
    try:
        Xo = _as2d(X_observed)
        y = _clean_y(y_observed)
        with np.errstate(all="ignore"):
            idx = _nn(Xo, y, Xp, seed)
        if 0 <= idx < m:
            return int(idx)
    except Exception:
        pass
    return int(np.random.default_rng(seed).integers(m))

DEVELOPMENT EVIDENCE (dev tasks only; these tasks are never used for selection or test)
Current policy: mean dev score 0.9432 over 12 tasks x 3 starts. Policy failures: 0 episodes. CPU/decision mean 0.006s, max 0.014s.
Branch history: G1 promoted
Previous attempts in this line of work (what was tried, in the proposer's own words):
  G1 promoted (dev 0.9432): Failure: the 1-NN surrogate has no notion of uncertainty, and that hurts most on tasks with tied or plateaued scores.

- **D03.** The trace shows two recorded values in alternation. 13 of 25 trials returned the incumbent's own value and the others returned the low value. No higher level was found, and the averaged incumbent stayed frozen at 0.660 from trial 1 to trial 15.
- **D05.** The warm start
Previous attempt: promoted. beat the current policy on held-out selection tasks
  Its dev score was 0.9432; policy failures 0.

Per task (alias | n configs | d features | mean score | incumbent after trials 1,3,5,10,15,20,25,... averaged over starts | failures):
D01 | n=296 | d=3 | 0.977 | 0.836 0.931 0.934 1.000 1.000 1.000 1.000 | 0
D02 | n=9874 | d=8 | 0.834 | 0.769 0.806 0.806 0.829 0.847 0.847 0.870 | 0
D03 | n=5971 | d=6 | 0.911 | 0.741 0.770 0.770 0.918 1.000 1.000 1.000 | 0
D04 | n=970 | d=6 | 0.974 | 0.910 0.937 0.952 0.955 0.989 1.000 1.000 | 0
D05 | n=99 | d=2 | 0.920 | 0.333 0.438 1.000 1.000 1.000 1.000 1.000 | 0
D06 | n=112 | d=8 | 0.999 | 0.981 1.000 1.000 1.000 1.000 1.000 1.000 | 0
D07 | n=8793 | d=10 | 0.955 | 0.812 0.871 0.919 0.968 0.969 0.994 0.994 | 0
D08 | n=483 | d=2 | 0.853 | 0.667 0.667 0.667 0.667 1.000 1.000 1.000 | 0
D09 | n=2618 | d=18 | 0.995 | 0.987 0.993 0.994 0.994 0.995 0.998 1.000 | 0
D10 | n=1979 | d=10 | 0.995 | 0.989 0.989 0.993 0.995 0.996 0.996 0.997 | 0
D11 | n=200 | d=9 | 0.910 | 0.881 0.905 0.905 0.905 0.917 0.917 0.917 | 0
D12 | n=672 | d=9 | 0.993 | 0.964 0.981 0.985 0.996 0.997 0.999 0.999 | 0

Failures of the current policy (first 3):
  none

Example traces (first start of the two lowest-scoring dev tasks). Each step: trial, chosen config (first 6 features), recorded score.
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
D08 (score 1.000; best possible normalized 1.000):
  init 1: x=[0.01, 0.15] y=0.6533 (norm 0.000)
  init 2: x=[0.94, 0.00] y=1 (norm 1.000)
  init 3: x=[0.75, 0.00] y=0.6533 (norm 0.000)
  init 4: x=[0.76, 0.03] y=0.6533 (norm 0.000)
  init 5: x=[0.64, 0.00] y=0.6533 (norm 0.000)
  trial 1: x=[0.99, 0.00] y=0.6625 (norm 0.027)
  trial 2: x=[0.92, 0.36] y=0.6533 (norm 0.000)
  trial 3: x=[0.91, 0.00] y=0.6533 (norm 0.000)
  trial 4: x=[0.27, 0.95] y=0.6533 (norm 0.000)
  trial 5: x=[0.61, 0.85] y=0.6533 (norm 0.000)
  trial 6: x=[0.09, 0.80] y=0.6533 (norm 0.000)
  trial 7: x=[0.99, 0.45] y=0.6533 (norm 0.000)
  trial 8: x=[0.25, 0.00] y=0.9995 (norm 0.999)
  trial 9: x=[0.33, 0.00] y=0.9995 (norm 0.999)
  trial 10: x=[0.29, 0.27] y=0.6533 (norm 0.000)
  trial 11: x=[0.14, 0.00] y=0.9335 (norm 0.808)
  trial 12: x=[0.38, 0.00] y=1 (norm 1.000)
  trial 13: x=[0.39, 0.00] y=0.9995 (norm 0.999)
  trial 14: x=[0.41, 0.00] y=0.9995 (norm 0.999)
  trial 15: x=[0.55, 0.41] y=0.6533 (norm 0.000)
  trial 16: x=[0.29, 0.00] y=0.9995 (norm 0.999)
  trial 17: x=[0.00, 0.45] y=0.6533 (norm 0.000)
  trial 18: x=[0.45, 0.00] y=1 (norm 1.000)
  trial 19: x=[0.45, 0.00] y=1 (norm 1.000)
  trial 20: x=[0.45, 0.00] y=1 (norm 1.000)
  trial 21: x=[0.46, 0.00] y=1 (norm 1.000)
  trial 22: x=[0.46, 0.00] y=1 (norm 1.000)
  trial 23: x=[0.47, 0.00] y=0.6533 (norm 0.000)
  trial 24: x=[0.37, 0.00] y=0.9995 (norm 0.999)
  trial 25: x=[0.38, 0.00] y=0.9995 (norm 0.999)
