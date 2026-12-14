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

Goal: raise the mean anytime score on unseen tasks, not on the traces shown.

1. Diagnose before editing.
   - Where is ground lost? Early (weak first picks), late (stalls), or particular task shapes (many/few configs, many/few dims, flat, peaked or step-like scores)?
   - Fix failures (crashes, timeouts, invalid indices) before weak choices.
   - Read per-task, per-start numbers. A gain from one or two high-variance tasks is noise, not evidence.

2. Check degenerate inputs explicitly. Each one has caused stalls before:
   - all observed scores equal;
   - only two or three distinct score levels (ties at the incumbent);
   - non-finite scores;
   - constant columns;
   - columns that are constant among observed points but vary among pending ones;
   - duplicate configurations;
   - very large pending sets.
   Say what the policy does in each case.

3. Know the bar. Greedy and random policies are close to each other. A standard surrogate with uncertainty, for example a GP with expected improvement, is the reference to beat. Promotion needs a margin on held-out tasks, and a dev gain of about 0.02 has failed to transfer. Prefer changes with a mechanism that works on any search space:
   - scale-free target transforms (ranks/quantiles);
   - hyperparameters fitted with dimension-aware priors;
   - acquisitions that do not underflow;
   - exploration that shrinks as evidence grows.
   Avoid constants tuned to the shown tasks. Justify every constant from first principles.

4. Learn from rejected attempts. Before proposing, state what the previous rejected revision did and why yours differs. Do not resubmit the same idea with new constants. If the last change was a surrogate swap, consider the acquisition, the transform or the degenerate-case handling instead, or the reverse.

5. Safety and budget.
   - Wrap the main path in a fallback to a simple valid rule. An exception ends the episode.
   - Keep cost linear in pending rows and bounded in observed rows. Count the optimizer iterations.
   - Stay deterministic given the seed. Break ties with seeded jitter.
   - Without tools you cannot run code. Re-read array shapes, gradient signs and edge cases by hand.

6. Make a checkable prediction. Name which tasks or trial ranges should improve, by roughly how much, and which result would falsify the idea.

7. Edit these instructions only where evidence shows the process failed. Keep them general, short and free of task-specific facts.

=== CURRENT POLICY (policy.py) ===
"""Generation 2 search policy: Gaussian-process expected improvement on rank-transformed scores.

Failure addressed: G0 predicts each untried configuration as the score of its nearest tried
neighbour. It has no uncertainty, so it cannot tell "unexplored" from "known to be mediocre".
When the best scores tie it resamples the tied neighbourhoods:
  * step-like tables (two score levels) stall at the first level;
  * an all-equal warm start leaves it effectively choosing at random.

Change (one coherent mechanism): a calibrated surrogate with uncertainty.
  1. Scores are mapped to normal quantiles of their ranks (ties get averaged ranks) and then
     standardized. This makes the model independent of the raw score scale, outliers and
     diverged runs.
  2. A Matern-5/2 GP with one lengthscale per feature. Lengthscales and noise are fitted by
     maximum a posteriori (analytic gradients, L-BFGS-B).
  3. The lengthscale prior is centred at 0.4*sqrt(d_active). With that centre, two random
     points in the unit cube have prior correlation of about 0.5 in any dimension.
  4. Expected improvement over the best observed transformed score is computed in log space
     so that it never underflows to all-zero.
  5. Degenerate cases:
       * all observed scores equal: choose the pending point farthest from all observed points
         (maximin);
       * columns constant across observed and pending points are dropped;
       * non-finite scores are treated as worst.
  6. Any exception falls back to the G0 nearest-neighbour rule, so an episode never crashes.

Constants were chosen from the argument above, not tuned to tasks.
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
        # No ranking information yet: fill space.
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
Current policy: mean dev score 0.9409 over 12 tasks x 3 starts. Policy failures: 0 episodes. CPU/decision mean 0.006s, max 0.014s.
Branch history: G1 rejected; G2 promoted
Previous attempts in this line of work (what was tried, in the proposer's own words):
  G1 rejected (dev 0.9382): Failure: G0's 1-NN surrogate has no uncertainty. When the best observed scores tie, predictions tie and it resamples neighbours of tied incumbents. D03 is a two-level step table: the incumbent sits at 0.660 from trial 1 to 15 while it alternates between the two known levels. D05 has an all-equal warm start: mean incumbent is 0.44 at trial 10 (one start reached 0.968, so it is high variance). Its 1
  G2 promoted (dev 0.9409): Failure: G0's 1-NN surrogate has no uncertainty, so it cannot tell unexplored regions from regions known to be mediocre.
- D03 (two-level step table): the incumbent sits at 0.660 for trials 1-15. G0 alternates between neighbours of the tied high-level points and never probes the unvisited region.
- D05 (all-equal warm start): every 1-NN prediction ties, so early picks are random. The mean incumben
Previous attempt: promoted. beat the current policy on held-out selection tasks
  Its dev score was 0.9409; policy failures 0.

Per task (alias | n configs | d features | mean score | incumbent after trials 1,3,5,10,15,20,25,... averaged over starts | failures):
D01 | n=296 | d=3 | 0.983 | 0.867 0.931 0.950 1.000 1.000 1.000 1.000 | 0
D02 | n=9874 | d=8 | 0.855 | 0.773 0.810 0.838 0.852 0.866 0.880 0.880 | 0
D03 | n=5971 | d=6 | 0.932 | 0.741 0.765 0.818 0.931 1.000 1.000 1.000 | 0
D04 | n=970 | d=6 | 0.957 | 0.910 0.910 0.910 0.944 0.944 1.000 1.000 | 0
D05 | n=99 | d=2 | 0.933 | 0.333 0.667 1.000 1.000 1.000 1.000 1.000 | 0
D06 | n=112 | d=8 | 0.999 | 0.981 1.000 1.000 1.000 1.000 1.000 1.000 | 0
D07 | n=8793 | d=10 | 0.974 | 0.828 0.973 0.980 0.985 0.985 0.989 0.989 | 0
D08 | n=483 | d=2 | 0.853 | 0.667 0.667 0.667 0.667 1.000 1.000 1.000 | 0
D09 | n=2618 | d=18 | 0.993 | 0.986 0.993 0.993 0.993 0.993 0.993 0.993 | 0
D10 | n=1979 | d=10 | 0.992 | 0.982 0.985 0.992 0.993 0.993 0.993 0.994 | 0
D11 | n=200 | d=9 | 0.827 | 0.821 0.821 0.821 0.821 0.821 0.845 0.845 | 0
D12 | n=672 | d=9 | 0.991 | 0.964 0.972 0.985 0.994 0.996 0.996 0.997 | 0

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
  trial 2: x=[0.24, 0.00, 0.00, 0.17, 0.87, 1.00] y=0.6964 (norm 0.393)
  trial 3: x=[0.14, 0.00, 0.00, 0.10, 0.93, 1.00] y=0.6913 (norm 0.286)
  trial 4: x=[0.39, 0.00, 0.01, 0.30, 0.87, 1.00] y=0.6827 (norm 0.107)
  trial 5: x=[0.03, 0.00, 0.00, 0.27, 0.43, 1.00] y=0.6895 (norm 0.250)
  trial 6: x=[0.20, 0.00, 0.00, 0.39, 0.99, 0.00] y=0.6964 (norm 0.393)
  trial 7: x=[0.79, 0.00, 0.00, 0.58, 0.23, 0.00] y=0.7136 (norm 0.750)
  trial 8: x=[0.76, 0.00, 0.00, 0.46, 0.61, 0.00] y=0.7153 (norm 0.786)
  trial 9: x=[0.75, 0.00, 0.00, 0.37, 0.07, 1.00] y=0.7118 (norm 0.714)
  trial 10: x=[0.73, 0.00, 0.00, 0.59, 0.12, 0.00] y=0.7136 (norm 0.750)
  trial 11: x=[0.85, 0.00, 0.00, 0.21, 0.76, 0.00] y=0.693 (norm 0.321)
  trial 12: x=[0.72, 0.00, 0.00, 0.47, 0.93, 0.00] y=0.6947 (norm 0.357)
  trial 13: x=[0.80, 0.00, 0.00, 0.21, 0.24, 1.00] y=0.7033 (norm 0.536)
  trial 14: x=[0.98, 0.00, 0.00, 0.42, 0.50, 1.00] y=0.705 (norm 0.571)
  trial 15: x=[1.00, 0.00, 0.00, 0.32, 0.30, 0.00] y=0.6964 (norm 0.393)
  trial 16: x=[0.28, 0.00, 0.00, 0.06, 0.49, 0.00] y=0.7015 (norm 0.500)
  trial 17: x=[0.77, 0.00, 0.00, 0.30, 0.67, 1.00] y=0.6947 (norm 0.357)
  trial 18: x=[0.90, 0.00, 0.00, 0.42, 0.08, 1.00] y=0.7136 (norm 0.750)
  trial 19: x=[0.92, 0.00, 0.00, 0.32, 0.05, 1.00] y=0.7153 (norm 0.786)
  trial 20: x=[0.91, 0.00, 0.00, 0.23, 0.83, 1.00] y=0.6861 (norm 0.179)
  trial 21: x=[0.85, 0.00, 0.00, 0.53, 0.43, 0.00] y=0.7136 (norm 0.750)
  trial 22: x=[0.67, 0.00, 0.00, 0.44, 0.25, 0.00] y=0.7136 (norm 0.750)
  trial 23: x=[0.88, 0.00, 0.00, 0.52, 0.04, 1.00] y=0.7136 (norm 0.750)
  trial 24: x=[0.71, 0.00, 0.00, 0.36, 0.16, 1.00] y=0.717 (norm 0.821)
  trial 25: x=[0.68, 0.00, 0.00, 0.36, 0.23, 1.00] y=0.7067 (norm 0.607)
D08 (score 1.000; best possible normalized 1.000):
  init 1: x=[0.01, 0.15] y=0.6533 (norm 0.000)
  init 2: x=[0.94, 0.00] y=1 (norm 1.000)
  init 3: x=[0.75, 0.00] y=0.6533 (norm 0.000)
  init 4: x=[0.76, 0.03] y=0.6533 (norm 0.000)
  init 5: x=[0.64, 0.00] y=0.6533 (norm 0.000)
  trial 1: x=[0.99, 0.00] y=0.6625 (norm 0.027)
  trial 2: x=[0.93, 0.18] y=0.6533 (norm 0.000)
  trial 3: x=[0.91, 0.00] y=0.6533 (norm 0.000)
  trial 4: x=[0.95, 0.00] y=1 (norm 1.000)
  trial 5: x=[0.94, 0.00] y=1 (norm 1.000)
  trial 6: x=[0.32, 0.60] y=0.6533 (norm 0.000)
  trial 7: x=[0.94, 0.00] y=0.6533 (norm 0.000)
  trial 8: x=[0.90, 0.62] y=0.6533 (norm 0.000)
  trial 9: x=[0.09, 0.80] y=0.6533 (norm 0.000)
  trial 10: x=[0.61, 0.85] y=0.6533 (norm 0.000)
  trial 11: x=[0.26, 0.00] y=0.9995 (norm 0.999)
  trial 12: x=[0.35, 0.00] y=0.9995 (norm 0.999)
  trial 13: x=[0.19, 0.00] y=0.9995 (norm 0.999)
  trial 14: x=[0.39, 0.00] y=0.9995 (norm 0.999)
  trial 15: x=[0.38, 0.22] y=0.6533 (norm 0.000)
  trial 16: x=[0.00, 0.00] y=0.866 (norm 0.614)
  trial 17: x=[0.27, 0.95] y=0.6533 (norm 0.000)
  trial 18: x=[0.00, 0.45] y=0.6533 (norm 0.000)
  trial 19: x=[0.18, 0.00] y=0.9995 (norm 0.999)
  trial 20: x=[0.99, 0.34] y=0.6533 (norm 0.000)
  trial 21: x=[0.00, 0.00] y=0.9995 (norm 0.999)
  trial 22: x=[0.22, 0.00] y=0.9995 (norm 0.999)
  trial 23: x=[0.00, 0.00] y=0.6533 (norm 0.000)
  trial 24: x=[0.38, 0.00] y=1 (norm 1.000)
  trial 25: x=[0.39, 0.00] y=0.9995 (norm 0.999)
