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

Goal: raise the mean anytime score on unseen tasks, not on the traces shown.

1. Diagnose before editing.
   - Where is ground lost?
     - early: weak first picks;
     - late: stalls;
     - particular task shapes: many or few configs, many or few dims, flat, peaked or step-like scores.
   - Fix failures (crashes, timeouts, invalid indices) before weak choices.
   - Read per-task, per-start numbers. A gain from one or two high-variance tasks is noise, not evidence.
   - Read the chosen configurations, not only the scores. A column the policy never moves, or moves only inside a tiny range, points to a geometry problem (scaling, distance). It does not show that the feature is irrelevant.

2. Check degenerate inputs explicitly. Each one has caused stalls before:
   - all observed scores equal;
   - only two or three distinct score levels (ties at the incumbent);
   - non-finite scores;
   - constant columns, or columns constant among observed points only;
   - columns whose values pile up at one end of [0, 1] (log-like or heavy-tailed scales);
   - binary or categorical columns;
   - duplicate or near-duplicate configurations;
   - very large pending sets.
   Say what the policy does in each case.

3. Know the bar. Greedy and random policies are close to each other. A standard surrogate with uncertainty is the reference to beat, for example a GP with expected improvement. Promotion needs a margin on held-out tasks, and a dev gain of about 0.02 has failed to transfer. Prefer changes whose mechanism works on any search space:
   - scale-free transforms of targets and inputs (ranks, quantiles);
   - hyperparameters fitted with dimension-aware priors;
   - acquisitions that do not underflow;
   - exploration that shrinks as evidence grows.
   Avoid constants tuned to the shown tasks. Justify every constant from first principles.

4. Learn from history. Name the component each previous revision changed: target transform, surrogate, acquisition, input geometry or degenerate cases. Say whether it was promoted. Change a different component, or show evidence that the same component is still the bottleneck. Do not resubmit an idea with new constants.

5. Safety and budget.
   - Wrap the main path in a fallback to a simpler valid rule. An exception ends the episode.
   - Keep cost linear in pending rows and bounded in observed rows. Count the optimizer iterations.
   - Stay deterministic given the seed. Break ties with seeded jitter.
   - Without tools you cannot run code. Re-read array shapes, gradient signs and edge cases by hand.

6. Make a checkable prediction.
   - Name which tasks or trial ranges should improve, by roughly how much, and which result would falsify the idea.
   - Also name the tasks that should not move. A change meant to be neutral on well-behaved tasks should shift them by less than 0.01.

=== CURRENT POLICY (policy.py) ===
"""Generation 3 search policy: GP expected improvement in a rank-warped input space.

Base (G2, kept unchanged): Matern-5/2 GP with one lengthscale per feature, fitted by MAP on
normal-quantile rank-transformed scores, with log-space expected improvement. When all
observed scores are equal it picks the maximin point. Any exception falls back to a
nearest-neighbour rule.

Failure addressed (G3): skewed input columns.
  Feature columns arrive min-max scaled to [0, 1]. Min-max scaling keeps the raw spacing of
  each hyperparameter. If a hyperparameter was sampled on a log-like scale, or has a few
  extreme values, almost every configuration falls inside a tiny interval such as [0, 0.01].
  In the low-scoring dev traces, two columns of the chosen configurations only ever read
  0.00 or 0.01. A GP whose lengthscale prior is centred near 0.4*sqrt(d) cannot resolve
  differences that small. Its distance-based uncertainty is blind to them too. As a result
  those hyperparameters are neither modelled nor explored. That prior centre was also
  derived for roughly uniform marginals, which skewed columns violate.

Change (one coherent mechanism): warp each input column by its empirical CDF.
  * Use the union of observed and pending configurations, which is the whole candidate table,
    so the warp is the same at every call of an episode.
  * Tied values get their mid-rank, then each column is rescaled to [0, 1].
    - Binary columns stay {0, 1}.
    - Roughly uniform columns are nearly unchanged.
    - Log-like or heavy-tailed columns are spread evenly.
  * Values are rounded to 1e-9 before ranking, so float noise does not split a category.
  * The warp is monotone, so the order of every hyperparameter is preserved. After it, the
    unit cube is uniform under the design measure of the candidate set. That is exactly the
    assumption behind the dimension-aware lengthscale prior and the maximin rule.
  * No new tuned constants were added.
"""
import math

import numpy as np
from scipy.linalg import cho_solve, solve_triangular
from scipy.optimize import minimize
from scipy.special import ndtr, ndtri

SQ5 = math.sqrt(5.0)
LOG_SQRT_2PI = 0.5 * math.log(2.0 * math.pi)
LS_SCALE = 0.4            # prior lengthscale centre = LS_SCALE * sqrt(active dims)
LS_PRIOR_SD = 1.0         # log-space prior sd for each lengthscale
NOISE_PRIOR_MU = math.log(1e-3)   # lookups are near-deterministic
NOISE_PRIOR_SD = 1.5
LOG_LS_BOUNDS = (math.log(1e-2), math.log(1e2))
LOG_NOISE_BOUNDS = (math.log(1e-6), 0.0)
JITTER = 1e-8
MAXITER = 80
ROUND_DECIMALS = 9        # merge float noise before ranking (columns live in [0, 1])


def _clean_y(y):
    y = np.asarray(y, dtype=float).ravel().copy()
    fin = np.isfinite(y)
    if not fin.any():
        return np.zeros_like(y)
    y[~fin] = y[fin].min() - 1.0
    return y


def _sqdist(A, B):
    d2 = (A * A).sum(1)[:, None] + (B * B).sum(1)[None, :] - 2.0 * A @ B.T
    return np.maximum(d2, 0.0)


def _nn_fallback(Xo, y, Xp, tie):
    pred = y[np.argmin(_sqdist(Xp, Xo), axis=1)] + tie
    return int(np.argmax(pred))


def _warp_columns(X):
    """Empirical-CDF (mid-rank) warp of each column, rescaled to [0, 1].

    Constant columns map to all zeros (and are later dropped as inactive).
    """
    N, d = X.shape
    W = np.zeros((N, d), dtype=float)
    for j in range(d):
        col = np.round(X[:, j], ROUND_DECIMALS)
        u, inv, cnt = np.unique(col, return_inverse=True, return_counts=True)
        if u.shape[0] < 2:
            continue
        inv = np.asarray(inv).ravel()
        cnt = cnt.astype(float)
        mid = np.cumsum(cnt) - 0.5 * cnt
        span = mid[-1] - mid[0]
        if not span > 0.0:
            continue
        W[:, j] = ((mid - mid[0]) / span)[inv]
    return W


def _copula(y):
    k = y.shape[0]
    order = np.argsort(y, kind="mergesort")
    ranks = np.empty(k)
    ranks[order] = np.arange(1, k + 1, dtype=float)
    _, inv = np.unique(y, return_inverse=True)
    inv = np.asarray(inv).ravel()
    sums = np.bincount(inv, weights=ranks)
    cnts = np.bincount(inv)
    r = (sums / cnts)[inv]
    z = ndtri((r - 0.5) / k)
    s = z.std()
    if not np.isfinite(s) or s <= 0:
        raise ValueError("degenerate transform")
    return (z - z.mean()) / s


def _matern(R2):
    R = np.sqrt(np.maximum(R2, 0.0))
    E = np.exp(-SQ5 * R)
    return (1.0 + SQ5 * R + (5.0 / 3.0) * R * R) * E, R, E


def _nlp(p, D, z, mu_ls):
    d = D.shape[0]
    k = z.shape[0]
    th = p[:d]
    ph = p[d]
    inv_ls2 = np.exp(-2.0 * th)
    sn2 = math.exp(ph)
    R2 = np.tensordot(inv_ls2, D, axes=1)
    K, R, E = _matern(R2)
    K[np.diag_indices(k)] += sn2 + JITTER
    try:
        L = np.linalg.cholesky(K)
    except np.linalg.LinAlgError:
        return 1e10, np.zeros_like(p)
    alpha = cho_solve((L, True), z)
    Kinv = cho_solve((L, True), np.eye(k))
    nll = 0.5 * float(z @ alpha) + float(np.log(np.diag(L)).sum())
    W = Kinv - np.outer(alpha, alpha)
    G = (5.0 / 3.0) * (1.0 + SQ5 * R) * E
    g_th = 0.5 * np.tensordot(D, W * G, axes=([1, 2], [0, 1])) * inv_ls2
    g_ph = 0.5 * sn2 * float(np.trace(W))
    dt = (th - mu_ls) / LS_PRIOR_SD
    dn = (ph - NOISE_PRIOR_MU) / NOISE_PRIOR_SD
    f = nll + 0.5 * float(dt @ dt) + 0.5 * dn * dn
    g = np.empty_like(p)
    g[:d] = g_th + dt / LS_PRIOR_SD
    g[d] = g_ph + dn / NOISE_PRIOR_SD
    if not np.isfinite(f) or not np.all(np.isfinite(g)):
        return 1e10, np.zeros_like(p)
    return f, g


def _fit(D, z, d):
    mu_ls = math.log(LS_SCALE * math.sqrt(d))
    bounds = [LOG_LS_BOUNDS] * d + [LOG_NOISE_BOUNDS]
    lo = np.array([b[0] for b in bounds])
    hi = np.array([b[1] for b in bounds])
    best_p, best_f = None, np.inf
    for off in (-1.5, -0.75, 0.0, 0.75, 1.5):
        for ph in (math.log(1e-4), NOISE_PRIOR_MU, math.log(1e-2)):
            p = np.clip(np.r_[np.full(d, mu_ls + off), ph], lo, hi)
            f, _ = _nlp(p, D, z, mu_ls)
            if f < best_f:
                best_f, best_p = f, p
    if best_p is None:
        raise ValueError("no valid start")
    starts = [best_p.copy(), np.clip(np.r_[np.full(d, mu_ls), NOISE_PRIOR_MU], lo, hi)]
    for p0 in starts:
        try:
            res = minimize(_nlp, p0, args=(D, z, mu_ls), jac=True, method="L-BFGS-B",
                           bounds=bounds, options={"maxiter": MAXITER})
            x = np.clip(np.asarray(res.x, dtype=float), lo, hi)
            if np.all(np.isfinite(x)):
                f, _ = _nlp(x, D, z, mu_ls)
                if f < best_f:
                    best_f, best_p = f, x
        except Exception:
            pass
    return best_p


def _posterior(p, D, Xo, Xp, z):
    d = Xo.shape[1]
    k = z.shape[0]
    ls = np.exp(p[:d])
    sn2 = math.exp(p[d])
    K, _, _ = _matern(np.tensordot(np.exp(-2.0 * p[:d]), D, axes=1))
    K[np.diag_indices(k)] += sn2 + JITTER
    L = np.linalg.cholesky(K)
    alpha = cho_solve((L, True), z)
    A = Xo / ls
    B = Xp / ls
    Ks, _, _ = _matern(_sqdist(B, A))
    mu = Ks @ alpha
    V = solve_triangular(L, Ks.T, lower=True)
    var = 1.0 - (V * V).sum(0)
    sd = np.sqrt(np.maximum(var, 1e-10))
    return mu, sd


def _log_ei(mu, sd, best):
    u = (mu - best) / sd
    out = np.empty_like(u)
    hi = u > -5.0
    uh = u[hi]
    val = uh * ndtr(uh) + np.exp(-0.5 * uh * uh - LOG_SQRT_2PI)
    out[hi] = np.log(np.maximum(val, 1e-300))
    ul = u[~hi]
    out[~hi] = -0.5 * ul * ul - LOG_SQRT_2PI - 2.0 * np.log(-ul)
    return out + np.log(sd)


def _gp_choice(Xo, y, Xp, tie):
    span = np.maximum(Xo.max(0), Xp.max(0)) - np.minimum(Xo.min(0), Xp.min(0))
    act = span > 1e-12
    if not act.any():
        return int(np.argmax(tie))
    Xo = Xo[:, act]
    Xp = Xp[:, act]
    d = Xo.shape[1]
    if np.ptp(y) <= 0.0:
        # No ranking information yet: fill space (in warped coordinates).
        return int(np.argmax(_sqdist(Xp, Xo).min(1) + tie))
    z = _copula(y)
    D = np.ascontiguousarray(np.moveaxis((Xo[:, None, :] - Xo[None, :, :]) ** 2, 2, 0))
    p = _fit(D, z, d)
    mu, sd = _posterior(p, D, Xo, Xp, z)
    acq = _log_ei(mu, sd, float(z.max())) + tie
    idx = int(np.argmax(acq))
    if not np.isfinite(acq[idx]):
        raise ValueError("non-finite acquisition")
    return idx


def suggest(X_observed, y_observed, X_pending, seed):
    rng = np.random.default_rng(seed)
    Xp = np.asarray(X_pending, dtype=float)
    if Xp.ndim == 1:
        Xp = Xp[:, None]
    m = Xp.shape[0]
    if m <= 1:
        return 0
    tie = 1e-9 * rng.random(m)
    Xp = np.nan_to_num(Xp, nan=0.5, posinf=1.0, neginf=0.0)
    Xo = np.asarray(X_observed, dtype=float)
    if Xo.ndim == 1:
        Xo = Xo[:, None]
    Xo = np.nan_to_num(Xo, nan=0.5, posinf=1.0, neginf=0.0)
    y = _clean_y(y_observed)
    try:
        k = Xo.shape[0]
        Z = _warp_columns(np.vstack([Xo, Xp]))
        idx = _gp_choice(Z[:k], y, Z[k:], tie)
        if 0 <= idx < m:
            return idx
    except Exception:
        pass
    try:
        idx = _gp_choice(Xo, y, Xp, tie)
        if 0 <= idx < m:
            return idx
    except Exception:
        pass
    try:
        idx = _nn_fallback(Xo, y, Xp, tie)
        if 0 <= idx < m:
            return idx
    except Exception:
        pass
    return int(rng.integers(m))

DEVELOPMENT EVIDENCE (dev tasks only; these tasks are never used for selection or test)
Current policy: mean dev score 0.9518 over 12 tasks x 3 starts. Policy failures: 0 episodes. CPU/decision mean 0.008s, max 0.018s.
Branch history: G1 rejected; G2 promoted; G3 promoted
Previous attempts in this line of work (what was tried, in the proposer's own words):
  G1 rejected (dev 0.9382): Failure: G0's 1-NN surrogate has no uncertainty. When the best observed scores tie, predictions tie and it resamples neighbours of tied incumbents. D03 is a two-level step table: the incumbent sits at 0.660 from trial 1 to 15 while it alternates between the two known levels. D05 has an all-equal warm start: mean incumbent is 0.44 at trial 10 (one start reached 0.968, so it is high variance). Its 1
  G2 promoted (dev 0.9409): Failure: G0's 1-NN surrogate has no uncertainty, so it cannot tell unexplored regions from regions known to be mediocre.
- D03 (two-level step table): the incumbent sits at 0.660 for trials 1-15. G0 alternates between neighbours of the tied high-level points and never probes the unvisited region.
- D05 (all-equal warm start): every 1-NN prediction ties, so early picks are random. The mean incumben
  G3 promoted (dev 0.9518): Failure: skewed input columns are invisible to the surrogate. In the lowest dev task (D11, 0.827, flat after trial 1 until ~20), two of the shown columns read only 0.00/0.01 across all 30 configurations. Min-max scaling packs most values of a log-like or heavy-tailed hyperparameter into a tiny interval. The GP lengthscale prior (centre 0.4*sqrt(d), sd 1 in log space) sits about 5 sd from resolving
Previous attempt: promoted. beat the current policy on held-out selection tasks
  Its dev score was 0.9518; policy failures 0.

Per task (alias | n configs | d features | mean score | incumbent after trials 1,3,5,10,15,20,25,... averaged over starts | failures):
D01 | n=296 | d=3 | 0.983 | 0.821 0.915 1.000 1.000 1.000 1.000 1.000 | 0
D02 | n=9874 | d=8 | 0.807 | 0.769 0.773 0.773 0.782 0.815 0.843 0.843 | 0
D03 | n=5971 | d=6 | 0.939 | 0.750 0.788 0.944 0.944 0.954 0.976 0.996 | 0
D04 | n=970 | d=6 | 0.961 | 0.910 0.910 0.910 0.949 0.997 0.997 0.997 | 0
D05 | n=99 | d=2 | 0.947 | 0.123 0.947 1.000 1.000 1.000 1.000 1.000 | 0
D06 | n=112 | d=8 | 0.996 | 0.963 0.981 0.981 1.000 1.000 1.000 1.000 | 0
D07 | n=8793 | d=10 | 0.878 | 0.800 0.818 0.825 0.831 0.900 0.909 0.970 | 0
D08 | n=483 | d=2 | 1.000 | 1.000 1.000 1.000 1.000 1.000 1.000 1.000 | 0
D09 | n=2618 | d=18 | 0.995 | 0.989 0.993 0.993 0.996 0.996 0.996 0.996 | 0
D10 | n=1979 | d=10 | 0.995 | 0.992 0.992 0.992 0.993 0.996 0.997 1.000 | 0
D11 | n=200 | d=9 | 0.931 | 0.821 0.905 0.917 0.929 0.929 0.940 0.988 | 0
D12 | n=672 | d=9 | 0.989 | 0.964 0.972 0.984 0.991 0.995 0.995 0.995 | 0

Failures of the current policy (first 3):
  none

Example traces (first start of the two lowest-scoring dev tasks). Each step: trial, chosen config (first 6 features), recorded score.
D02 (score 0.821; best possible normalized 1.000):
  init 1: x=[0.05, 0.25, 0.00, 0.00, 1.00, 1.00] y=0.731 (norm 0.486)
  init 2: x=[0.23, 0.39, 0.00, 0.00, 1.00, 1.00] y=0.753 (norm 0.792)
  init 3: x=[0.46, 0.00, 1.00, 0.80, 0.00, 0.00] y=0.71 (norm 0.194)
  init 4: x=[0.38, 0.00, 1.00, 0.40, 0.00, 0.00] y=0.734 (norm 0.528)
  init 5: x=[0.57, 0.00, 1.00, 1.00, 0.00, 0.00] y=0.709 (norm 0.181)
  trial 1: x=[0.32, 0.20, 0.00, 0.00, 1.00, 1.00] y=0.742 (norm 0.639)
  trial 2: x=[0.22, 0.99, 0.00, 0.00, 1.00, 1.00] y=0.7 (norm 0.056)
  trial 3: x=[0.35, 0.43, 0.00, 0.00, 1.00, 1.00] y=0.748 (norm 0.722)
  trial 4: x=[0.21, 0.46, 0.00, 0.00, 1.00, 1.00] y=0.747 (norm 0.708)
  trial 5: x=[0.01, 0.38, 0.00, 0.00, 1.00, 1.00] y=0.747 (norm 0.708)
  trial 6: x=[0.32, 0.36, 0.00, 0.00, 1.00, 1.00] y=0.75 (norm 0.750)
  trial 7: x=[0.20, 0.39, 0.00, 0.00, 1.00, 1.00] y=0.747 (norm 0.708)
  trial 8: x=[1.00, 0.39, 0.00, 0.00, 1.00, 1.00] y=0.747 (norm 0.708)
  trial 9: x=[0.00, 0.00, 1.00, 0.00, 1.00, 0.00] y=0.746 (norm 0.694)
  trial 10: x=[1.00, 0.00, 1.00, 0.00, 1.00, 0.00] y=0.744 (norm 0.667)
  trial 11: x=[1.00, 0.64, 0.00, 0.00, 1.00, 1.00] y=0.701 (norm 0.069)
  trial 12: x=[0.00, 0.00, 1.00, 0.00, 1.00, 0.00] y=0.712 (norm 0.222)
  trial 13: x=[1.00, 0.20, 0.00, 0.00, 1.00, 1.00] y=0.757 (norm 0.847)
  trial 14: x=[0.99, 0.16, 0.00, 0.00, 1.00, 1.00] y=0.751 (norm 0.764)
  trial 15: x=[0.97, 0.25, 0.00, 0.00, 1.00, 1.00] y=0.734 (norm 0.528)
  trial 16: x=[0.26, 0.35, 0.00, 0.00, 1.00, 1.00] y=0.751 (norm 0.764)
  trial 17: x=[0.23, 0.21, 0.00, 0.00, 1.00, 1.00] y=0.75 (norm 0.750)
  trial 18: x=[0.30, 0.57, 0.00, 0.00, 1.00, 1.00] y=0.704 (norm 0.111)
  trial 19: x=[1.00, 0.00, 1.00, 0.00, 1.00, 0.00] y=0.733 (norm 0.514)
  trial 20: x=[0.93, 0.15, 0.00, 0.00, 1.00, 1.00] y=0.751 (norm 0.764)
  trial 21: x=[0.91, 0.15, 0.00, 0.00, 1.00, 1.00] y=0.754 (norm 0.806)
  trial 22: x=[0.93, 0.15, 0.00, 0.00, 1.00, 1.00] y=0.751 (norm 0.764)
  trial 23: x=[0.04, 0.15, 0.00, 0.00, 1.00, 1.00] y=0.728 (norm 0.444)
  trial 24: x=[1.00, 0.99, 0.00, 0.00, 1.00, 1.00] y=0.7 (norm 0.056)
  trial 25: x=[0.49, 0.00, 1.00, 0.00, 1.00, 0.00] y=0.744 (norm 0.667)
D07 (score 0.896; best possible normalized 1.000):
  init 1: x=[1.00, 0.00, 0.15, 0.03, 0.74, 0.00] y=0.9388 (norm 0.642)
  init 2: x=[0.97, 0.00, 0.28, 0.63, 0.78, 0.00] y=0.9355 (norm 0.556)
  init 3: x=[0.99, 0.00, 0.09, 0.97, 0.93, 0.00] y=0.942 (norm 0.725)
  init 4: x=[0.94, 0.00, 0.15, 0.23, 0.63, 0.00] y=0.9425 (norm 0.739)
  init 5: x=[0.93, 0.00, 0.22, 0.87, 0.73, 0.00] y=0.9366 (norm 0.582)
  trial 1: x=[0.90, 0.00, 0.00, 0.89, 0.77, 0.00] y=0.9421 (norm 0.728)
  trial 2: x=[0.82, 0.00, 0.19, 0.01, 0.53, 0.00] y=0.9432 (norm 0.757)
  trial 3: x=[0.86, 0.00, 0.26, 0.02, 0.46, 0.00] y=0.9444 (norm 0.788)
  trial 4: x=[0.79, 0.00, 0.29, 0.17, 0.62, 0.00] y=0.9429 (norm 0.749)
  trial 5: x=[0.86, 0.00, 0.29, 0.02, 0.00, 1.00] y=0.9426 (norm 0.741)
  trial 6: x=[0.95, 0.00, 0.29, 0.01, 0.46, 0.00] y=0.9438 (norm 0.773)
  trial 7: x=[0.97, 0.00, 0.26, 0.03, 0.46, 0.00] y=0.9446 (norm 0.792)
  trial 8: x=[0.99, 0.00, 0.26, 0.00, 0.82, 0.00] y=0.9421 (norm 0.728)
  trial 9: x=[0.97, 0.00, 0.24, 0.05, 0.00, 1.00] y=0.9428 (norm 0.746)
  trial 10: x=[0.93, 0.00, 0.22, 0.02, 0.46, 0.00] y=0.9442 (norm 0.781)
  trial 11: x=[0.96, 0.00, 0.24, 0.13, 0.55, 0.00] y=0.9449 (norm 0.801)
  trial 12: x=[0.92, 0.00, 0.24, 0.57, 0.58, 0.00] y=0.9494 (norm 0.920)
  trial 13: x=[0.88, 0.00, 0.24, 0.96, 0.52, 0.00] y=0.9521 (norm 0.990)
  trial 14: x=[0.85, 0.00, 0.22, 0.95, 0.46, 0.00] y=0.9511 (norm 0.965)
  trial 15: x=[0.86, 0.00, 0.28, 1.00, 0.52, 0.00] y=0.9506 (norm 0.950)
  trial 16: x=[0.86, 0.00, 0.24, 0.99, 0.52, 0.00] y=0.949 (norm 0.908)
  trial 17: x=[0.85, 0.00, 0.26, 0.99, 0.00, 1.00] y=0.9511 (norm 0.965)
  trial 18: x=[0.90, 0.00, 0.24, 0.95, 0.67, 0.00] y=0.9447 (norm 0.796)
  trial 19: x=[0.94, 0.00, 0.26, 0.99, 0.50, 0.00] y=0.94 (norm 0.672)
  trial 20: x=[0.94, 0.00, 0.00, 0.01, 0.97, 0.00] y=0.9421 (norm 0.728)
  trial 21: x=[0.00, 1.00, 0.29, 0.87, 0.69, 0.00] y=0.9436 (norm 0.767)
  trial 22: x=[0.87, 0.00, 0.00, 0.97, 0.00, 1.00] y=0.9459 (norm 0.828)
  trial 23: x=[0.86, 0.00, 0.00, 0.94, 0.00, 1.00] y=0.9446 (norm 0.794)
  trial 24: x=[0.99, 0.00, 0.00, 0.01, 0.00, 1.00] y=0.9421 (norm 0.728)
  trial 25: x=[0.83, 0.00, 0.19, 1.00, 0.00, 1.00] y=0.9511 (norm 0.963)
