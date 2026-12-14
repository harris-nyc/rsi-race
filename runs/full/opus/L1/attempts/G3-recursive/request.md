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

Goal: raise the average anytime score on unseen tasks. The anytime score is the mean normalized best-so-far over all trials, so early trials count as much as late ones.

1. Diagnose before editing.
 - Find where the policy loses ground. By trial range: weak first picks after the warm start, or late stalls. By task shape: many vs few configurations, many vs few features, flat, plateaued or discrete scores, constant or one-hot columns.
 - Read traces for repeated scores. If many configurations share one score, or all warm-start scores are equal, check what the policy does with the resulting ties. Does it still spread evaluations, or does it resample one basin?
 - Ask whether the policy has any notion of uncertainty. A purely greedy prediction cannot tell a near neighbour from a far one.
 - Separate failures (crash, timeout, invalid index) from weak choices, and fix failures first. Look at per-task scores, not only the mean.

2. Form one hypothesis and make one coherent change.
 - State the mechanism. Name the task shapes it should help and the ones it could hurt.
 - Compare against the strongest known baseline, not only the current policy. Promotion needs a margin, so matching a standard method is not enough.
 - Prefer general mechanisms:
   - calibrated surrogates with uncertainty
   - scale-free target transforms such as ranks
   - priors that scale with dimension
   - robust handling of ties, duplicates, constant columns and non-finite values
 - If the policy already has a calibrated surrogate, prefer targeted fixes to its weak spots over a wholesale rewrite. Weak spots include fits with very few points, too much exploration late in the budget, and categorical columns.
 - Do not tune constants to the tasks you were shown. Justify each constant by a principle or a published default.

3. Make the code correct without running it. If no tools are allowed, nothing can be tested, so:
 - Wrap new logic so that any exception falls back to a simpler valid rule. Always return an int in range.
 - Hand-check array shapes and gradient signs. Check numerically fragile expressions: logs of tiny values, exp overflow, zero variance.
 - Avoid heavy imports. Cap optimizer iterations.
 - Keep the result deterministic given the seed.

4. Respect the budget.
 - Estimate cost for the worst case: more than 10,000 pending rows, about 30 observed rows, dozens of features, 1 s CPU.
 - Cost should scale at most as pending rows x observed rows x features.

5. Make a checkable prediction.
 - Say which tasks and trial ranges should move, and roughly by how much.
 - Say what result would show the idea was wrong, including timing.

6. Edit these instructions only where evidence shows the process itself failed. Keep them general, short and free of task-specific facts.

=== CURRENT POLICY (policy.py) ===
"""Generation 1 search policy: Gaussian-process expected improvement on rank-transformed scores.

Failure addressed: the 1-nearest-neighbour greedy policy has no notion of uncertainty and
predicts the same value over whole regions. When several observed configurations share the
top score, or all warm-start scores are equal, the predictions tie across most of the space
and the choice is a random tie-break. Such plateaus are common in tables with discrete or
flat scores. The policy then keeps resampling one basin instead of moving to unexplored regions.

Change (one coherent surrogate + acquisition replacement):
  * Scores -> average ranks -> standard normal quantiles (Gaussian copula). This removes the
    scale, is robust to outliers or diverged runs, and treats ties correctly.
  * GP with a Matern-5/2 ARD kernel. Hyperparameters are fitted by MAP with an analytic gradient
    (L-BFGS-B, 2 starts, capped iterations). The lengthscale prior median grows with sqrt(d)
    (a published dimension-scaled default: LogNormal(sqrt2 + 0.5*log d, sqrt3)), because the
    typical distance between points in a unit cube grows with sqrt(d).
  * Log expected improvement, computed stably, so far-away candidates are still ranked when
    plain EI underflows.
  * Constant columns are dropped. If all observed scores are equal, the policy picks the pending
    point farthest from all observed points (maximin), which is space-filling.
  * Any exception falls back to the previous 1-NN greedy rule, then to a seeded random index.

Constants are published defaults or numerical safeguards. None were tuned to any task.
"""
import math
import numpy as np
from scipy.linalg import cholesky, cho_solve, solve_triangular
from scipy.optimize import minimize
from scipy.special import ndtr, ndtri, erfcx

SQ5 = math.sqrt(5.0)
LOG_2PI = math.log(2.0 * math.pi)
SQRT_2PI = math.sqrt(2.0 * math.pi)
SQRT_HALF_PI = math.sqrt(0.5 * math.pi)
INV_SQRT2 = 1.0 / math.sqrt(2.0)

LS_MU0 = math.sqrt(2.0)          # dimension-scaled lengthscale prior (log-space mean offset)
LS_SIG = math.sqrt(3.0)          # its log-space std (broad)
SF2_PRIOR_SIG = 1.0              # signal variance prior: log sf2 ~ N(0, 1) on standardized targets
SN2_PRIOR_MU = math.log(1e-2)    # noise prior: small noise relative to unit signal
SN2_PRIOR_SIG = 2.0
LOG_LS_BOUNDS = (math.log(1e-2), math.log(1e2))
LOG_SF2_BOUNDS = (math.log(0.05), math.log(20.0))
LOG_SN2_BOUNDS = (math.log(1e-6), math.log(1.0))
JITTER = 1e-8
MAXITER = 80
MAXFUN = 200


def _avg_rank(y):
    k = y.shape[0]
    order = np.argsort(y, kind="mergesort")
    ys = y[order]
    ranks = np.empty(k, dtype=float)
    i = 0
    while i < k:
        j = i
        while j + 1 < k and ys[j + 1] == ys[i]:
            j += 1
        ranks[order[i:j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    return ranks


def _copula(y):
    k = y.shape[0]
    if k < 2 or not (np.max(y) > np.min(y)):
        return None
    r = _avg_rank(y)
    z = ndtri((r - 0.5) / k)
    s = float(z.std())
    if not np.isfinite(s) or s < 1e-12:
        return None
    return (z - z.mean()) / s


def _nll_factory(Dsq, z, mu_ls):
    k = Dsq.shape[0]
    d = Dsq.shape[2]
    I = np.eye(k)
    bad = (1e10, np.zeros(d + 2))

    def f(theta):
        ll = theta[:d]
        lsf = float(theta[d])
        lsn = float(theta[d + 1])
        S = Dsq * np.exp(-2.0 * ll)                 # (k, k, d) scaled squared diffs
        r2 = S.sum(axis=2)
        s = SQ5 * np.sqrt(np.maximum(r2, 0.0))
        e = np.exp(-s)
        sf2 = math.exp(lsf)
        sn2 = math.exp(lsn)
        Kf = sf2 * (1.0 + s + (5.0 / 3.0) * r2) * e
        K = Kf + (sn2 + JITTER) * I
        try:
            L = cholesky(K, lower=True, check_finite=False)
        except Exception:
            return bad
        a = cho_solve((L, True), z, check_finite=False)
        Kinv = cho_solve((L, True), I, check_finite=False)
        W = np.outer(a, a) - Kinv
        nll = 0.5 * float(z @ a) + float(np.log(np.diag(L)).sum())
        # dK/dlog(ell_j) = (5/3) sf2 (1 + sqrt5 r) exp(-sqrt5 r) * D_j^2 / ell_j^2
        G = (5.0 / 3.0) * sf2 * (1.0 + s) * e
        g = np.empty(d + 2)
        g[:d] = -0.5 * np.einsum("ab,abj->j", W * G, S)
        g[d] = -0.5 * float(np.sum(W * Kf))
        g[d + 1] = -0.5 * float(np.trace(W)) * sn2
        dl = (ll - mu_ls) / LS_SIG
        nll += 0.5 * float(dl @ dl)
        g[:d] += dl / LS_SIG
        nll += 0.5 * (lsf / SF2_PRIOR_SIG) ** 2
        g[d] += lsf / (SF2_PRIOR_SIG ** 2)
        dn = (lsn - SN2_PRIOR_MU) / SN2_PRIOR_SIG
        nll += 0.5 * dn * dn
        g[d + 1] += dn / SN2_PRIOR_SIG
        if not np.isfinite(nll) or not np.all(np.isfinite(g)):
            return bad
        return float(nll), g

    return f


def _fit(Xo, z):
    k, d = Xo.shape
    diff = Xo[:, None, :] - Xo[None, :, :]
    Dsq = diff * diff
    mu_ls = LS_MU0 + 0.5 * math.log(d)
    f = _nll_factory(Dsq, z, mu_ls)
    bounds = [LOG_LS_BOUNDS] * d + [LOG_SF2_BOUNDS, LOG_SN2_BOUNDS]
    lo = np.array([b[0] for b in bounds])
    hi = np.array([b[1] for b in bounds])
    starts = []
    for ls0 in (mu_ls, mu_ls - LS_SIG):
        x0 = np.concatenate([np.full(d, ls0), [0.0, SN2_PRIOR_MU]])
        starts.append(np.clip(x0, lo, hi))
    best_x = starts[0]
    best_v = f(best_x)[0]
    for x0 in starts:
        try:
            res = minimize(f, x0, jac=True, method="L-BFGS-B", bounds=bounds,
                           options={"maxiter": MAXITER, "maxfun": MAXFUN})
            x = np.clip(np.asarray(res.x, dtype=float), lo, hi)
            v = f(x)[0]
            if np.isfinite(v) and v < best_v:
                best_x, best_v = x, v
        except Exception:
            continue
    return best_x


def _posterior(Xo, z, Xp, theta):
    k, d = Xo.shape
    ell = np.exp(theta[:d])
    sf2 = math.exp(float(theta[d]))
    sn2 = math.exp(float(theta[d + 1]))
    A = Xo / ell
    B = Xp / ell
    diff = A[:, None, :] - A[None, :, :]
    r2o = (diff * diff).sum(axis=2)
    so = SQ5 * np.sqrt(r2o)
    K = sf2 * (1.0 + so + (5.0 / 3.0) * r2o) * np.exp(-so) + (sn2 + JITTER) * np.eye(k)
    L = cholesky(K, lower=True, check_finite=False)
    alpha = cho_solve((L, True), z, check_finite=False)
    a2 = (A * A).sum(axis=1)
    r2 = (B * B).sum(axis=1)[:, None] + a2[None, :] - 2.0 * (B @ A.T)
    r2 = np.maximum(r2, 0.0)
    s = SQ5 * np.sqrt(r2)
    Ks = sf2 * (1.0 + s + (5.0 / 3.0) * r2) * np.exp(-s)       # (m, k)
    mu = Ks @ alpha
    V = solve_triangular(L, Ks.T, lower=True, check_finite=False)  # (k, m)
    var = np.maximum(sf2 - (V * V).sum(axis=0), 1e-10 * sf2)
    return mu, np.sqrt(var)


def _log_ei(mu, sd, best):
    u = (mu - best) / sd
    out = np.empty_like(u)
    pos = u >= 0.0
    neg = ~pos
    with np.errstate(all="ignore"):
        up = u[pos]
        out[pos] = np.log(up * ndtr(up) + np.exp(-0.5 * up * up) / SQRT_2PI)
        un = u[neg]
        # h(u) = phi(u) * (1 + u * Phi(u)/phi(u)),  Phi/phi = sqrt(pi/2) * erfcx(-u/sqrt2)
        ratio = 1.0 + un * SQRT_HALF_PI * erfcx(-un * INV_SQRT2)
        ratio = np.maximum(ratio, 1e-300)
        out[neg] = -0.5 * un * un - 0.5 * LOG_2PI + np.log(ratio)
    return out + np.log(sd)


def _maximin(Xo, Xp, tie):
    a2 = (Xo * Xo).sum(axis=1)
    d2 = (Xp * Xp).sum(axis=1)[:, None] + a2[None, :] - 2.0 * (Xp @ Xo.T)
    dmin = np.maximum(d2, 0.0).min(axis=1)
    return int(np.argmax(dmin + tie))


def _suggest_gp(Xo, y, Xp, rng):
    m = Xp.shape[0]
    tie = 1e-9 * rng.random(m)
    allX = np.vstack([Xo, Xp])
    span = allX.max(axis=0) - allX.min(axis=0)
    keep = span > 1e-12
    if not np.any(keep):
        return int(np.argmax(tie))
    Xo = Xo[:, keep]
    Xp = Xp[:, keep]
    z = _copula(y)
    if z is None:
        return _maximin(Xo, Xp, tie)
    theta = _fit(Xo, z)
    mu, sd = _posterior(Xo, z, Xp, theta)
    lei = _log_ei(mu, sd, float(z.max()))
    lei = np.where(np.isfinite(lei), lei, -np.inf)
    if not np.any(np.isfinite(lei)):
        raise ValueError("no finite acquisition value")
    return int(np.argmax(lei + tie))


def _fallback_1nn(Xo, y, Xp, rng):
    d = (Xp * Xp).sum(1)[:, None] + (Xo * Xo).sum(1)[None, :] - 2.0 * Xp @ Xo.T
    pred = y[np.argmin(d, axis=1)]
    pred = pred + 1e-12 * rng.random(len(pred))
    return int(np.argmax(pred))


def suggest(X_observed, y_observed, X_pending, seed):
    Xp = np.atleast_2d(np.asarray(X_pending, dtype=float))
    m = Xp.shape[0]
    if m <= 1:
        return 0
    Xo = np.atleast_2d(np.asarray(X_observed, dtype=float))
    Xp = np.nan_to_num(Xp, nan=0.5, posinf=1.0, neginf=0.0)
    Xo = np.nan_to_num(Xo, nan=0.5, posinf=1.0, neginf=0.0)
    y = np.asarray(y_observed, dtype=float).ravel()
    fin = np.isfinite(y)
    if np.any(fin):
        y = np.where(fin, y, y[fin].min())
    else:
        y = np.zeros_like(y)
    try:
        idx = _suggest_gp(Xo, y, Xp, np.random.default_rng(seed))
        if 0 <= idx < m:
            return int(idx)
    except Exception:
        pass
    try:
        idx = _fallback_1nn(Xo, y, Xp, np.random.default_rng(seed))
        if 0 <= idx < m:
            return int(idx)
    except Exception:
        pass
    return int(np.random.default_rng(seed).integers(m))

DEVELOPMENT EVIDENCE (dev tasks only; these tasks are never used for selection or test)
Current policy: mean dev score 0.9320 over 12 tasks x 3 starts. Policy failures: 0 episodes. CPU/decision mean 0.005s, max 0.013s.
Branch history: G1 promoted; G2 rejected
Previous attempts in this line of work (what was tried, in the proposer's own words):
  G1 promoted (dev 0.9320): Failure: the 1-NN greedy surrogate has no uncertainty and gives tied predictions across whole regions. On plateaued or discrete scores the choice becomes a random tie-break inside the current basin. D03: two warm-start points tie at the top value, and the incumbent stays at 0.660 from trial 1 to 15 while the policy alternates between the two known score levels. D05: all warm-start scores are equal
  G2 rejected (dev 0.9086): Failure: global GP-EI over-explores the boundary. Its dimension-scaled lengthscales stay long with 5–30 points, so the mean extrapolates trends to the edges, where variance is also largest.
- D02 trace: 23 of 25 picks have the first feature ≤0.04 or ≥0.93, while all warm-start values lie in 0.05–0.57. The only improvement (trial 15) was a local move from the best warm-start point.
- D11 trace: 22 
Previous attempt: rejected. valid but did not beat the current policy on held-out selection tasks
  Its dev score was 0.9086; policy failures 0.

Per task (alias | n configs | d features | mean score | incumbent after trials 1,3,5,10,15,20,25,... averaged over starts | failures):
D01 | n=296 | d=3 | 0.973 | 0.818 0.859 0.954 1.000 1.000 1.000 1.000 | 0
D02 | n=9874 | d=8 | 0.802 | 0.769 0.769 0.769 0.792 0.801 0.833 0.838 | 0
D03 | n=5971 | d=6 | 0.906 | 0.660 0.699 0.834 0.883 0.931 1.000 1.000 | 0
D04 | n=970 | d=6 | 0.980 | 0.955 0.955 0.955 0.955 1.000 1.000 1.000 | 0
D05 | n=99 | d=2 | 0.921 | 0.333 0.632 0.947 1.000 1.000 1.000 1.000 | 0
D06 | n=112 | d=8 | 0.998 | 0.972 0.991 1.000 1.000 1.000 1.000 1.000 | 0
D07 | n=8793 | d=10 | 0.949 | 0.818 0.821 0.937 0.970 0.978 0.978 0.978 | 0
D08 | n=483 | d=2 | 0.853 | 0.667 0.667 0.667 0.667 1.000 1.000 1.000 | 0
D09 | n=2618 | d=18 | 0.992 | 0.988 0.988 0.988 0.992 0.992 0.996 0.997 | 0
D10 | n=1979 | d=10 | 0.995 | 0.984 0.991 0.992 0.995 0.997 0.997 0.997 | 0
D11 | n=200 | d=9 | 0.821 | 0.821 0.821 0.821 0.821 0.821 0.821 0.821 | 0
D12 | n=672 | d=9 | 0.994 | 0.964 0.976 0.995 0.997 0.999 0.999 0.999 | 0

Failures of the current policy (first 3):
  none

Example traces (first start of the two lowest-scoring dev tasks). Each step: trial, chosen config (first 6 features), recorded score.
D02 (score 0.804; best possible normalized 1.000):
  init 1: x=[0.05, 0.25, 0.00, 0.00, 1.00, 1.00] y=0.731 (norm 0.486)
  init 2: x=[0.23, 0.39, 0.00, 0.00, 1.00, 1.00] y=0.753 (norm 0.792)
  init 3: x=[0.46, 0.00, 1.00, 0.80, 0.00, 0.00] y=0.71 (norm 0.194)
  init 4: x=[0.38, 0.00, 1.00, 0.40, 0.00, 0.00] y=0.734 (norm 0.528)
  init 5: x=[0.57, 0.00, 1.00, 1.00, 0.00, 0.00] y=0.709 (norm 0.181)
  trial 1: x=[0.25, 0.00, 1.00, 1.00, 0.00, 0.00] y=0.706 (norm 0.139)
  trial 2: x=[1.00, 0.00, 1.00, 0.00, 1.00, 0.00] y=0.744 (norm 0.667)
  trial 3: x=[1.00, 0.00, 1.00, 0.00, 1.00, 0.00] y=0.733 (norm 0.514)
  trial 4: x=[1.00, 0.99, 0.00, 0.00, 1.00, 1.00] y=0.7 (norm 0.056)
  trial 5: x=[0.00, 0.00, 1.00, 0.00, 1.00, 0.00] y=0.746 (norm 0.694)
  trial 6: x=[0.01, 0.98, 0.00, 0.00, 1.00, 1.00] y=0.7 (norm 0.056)
  trial 7: x=[0.17, 0.48, 0.00, 0.00, 1.00, 1.00] y=0.732 (norm 0.500)
  trial 8: x=[1.00, 0.00, 1.00, 0.00, 1.00, 0.00] y=0.743 (norm 0.653)
  trial 9: x=[0.00, 0.00, 1.00, 0.00, 1.00, 0.00] y=0.712 (norm 0.222)
  trial 10: x=[0.99, 0.16, 0.00, 0.00, 1.00, 1.00] y=0.751 (norm 0.764)
  trial 11: x=[0.95, 0.37, 0.00, 0.00, 1.00, 1.00] y=0.752 (norm 0.778)
  trial 12: x=[0.99, 0.53, 0.00, 0.00, 1.00, 1.00] y=0.705 (norm 0.125)
  trial 13: x=[1.00, 0.41, 0.00, 0.00, 1.00, 1.00] y=0.742 (norm 0.639)
  trial 14: x=[0.01, 0.76, 0.00, 0.00, 1.00, 1.00] y=0.702 (norm 0.083)
  trial 15: x=[0.03, 0.35, 0.00, 0.00, 1.00, 1.00] y=0.755 (norm 0.819)
  trial 16: x=[0.01, 0.36, 0.00, 0.00, 1.00, 1.00] y=0.749 (norm 0.736)
  trial 17: x=[0.93, 0.32, 0.00, 0.00, 1.00, 1.00] y=0.747 (norm 0.708)
  trial 18: x=[0.04, 0.15, 0.00, 0.00, 1.00, 1.00] y=0.728 (norm 0.444)
  trial 19: x=[0.99, 0.31, 0.00, 0.00, 1.00, 1.00] y=0.744 (norm 0.667)
  trial 20: x=[0.01, 0.38, 0.00, 0.00, 1.00, 1.00] y=0.747 (norm 0.708)
  trial 21: x=[0.03, 0.30, 0.00, 0.00, 1.00, 1.00] y=0.744 (norm 0.667)
  trial 22: x=[0.02, 0.65, 0.00, 0.00, 1.00, 1.00] y=0.702 (norm 0.083)
  trial 23: x=[0.02, 0.40, 0.00, 0.00, 1.00, 1.00] y=0.752 (norm 0.778)
  trial 24: x=[1.00, 0.85, 0.00, 0.00, 1.00, 1.00] y=0.698 (norm 0.028)
  trial 25: x=[0.01, 0.42, 0.00, 0.00, 1.00, 1.00] y=0.751 (norm 0.764)
D11 (score 0.821; best possible normalized 1.000):
  init 1: x=[0.32, 0.00, 0.00, 0.28, 0.13, 1.00] y=0.705 (norm 0.571)
  init 2: x=[0.85, 0.00, 0.00, 0.37, 0.81, 1.00] y=0.7084 (norm 0.643)
  init 3: x=[0.74, 0.00, 0.01, 0.35, 0.10, 0.00] y=0.7153 (norm 0.786)
  init 4: x=[0.20, 0.00, 0.00, 0.23, 0.86, 1.00] y=0.717 (norm 0.821)
  init 5: x=[0.62, 0.00, 0.01, 0.10, 0.88, 1.00] y=0.6775 (norm 0.000)
  trial 1: x=[0.12, 0.00, 0.00, 0.59, 0.08, 0.00] y=0.7136 (norm 0.750)
  trial 2: x=[0.14, 0.00, 0.00, 0.06, 0.99, 0.00] y=0.6998 (norm 0.464)
  trial 3: x=[0.00, 1.00, 0.00, 0.34, 0.20, 1.00] y=0.7101 (norm 0.679)
  trial 4: x=[0.90, 0.00, 0.00, 0.27, 0.04, 0.00] y=0.7118 (norm 0.714)
  trial 5: x=[0.85, 0.00, 0.00, 0.23, 0.03, 0.00] y=0.7101 (norm 0.679)
  trial 6: x=[0.01, 0.00, 0.00, 0.59, 0.24, 0.00] y=0.7136 (norm 0.750)
  trial 7: x=[0.82, 0.00, 0.00, 0.50, 0.95, 0.00] y=0.7033 (norm 0.536)
  trial 8: x=[0.03, 0.00, 0.00, 0.10, 0.07, 1.00] y=0.7118 (norm 0.714)
  trial 9: x=[0.04, 0.00, 0.01, 0.13, 0.98, 1.00] y=0.7101 (norm 0.679)
  trial 10: x=[0.83, 0.00, 0.00, 0.06, 0.01, 0.00] y=0.6998 (norm 0.464)
  trial 11: x=[0.90, 0.00, 0.01, 0.45, 0.08, 1.00] y=0.7136 (norm 0.750)
  trial 12: x=[0.06, 0.00, 0.01, 0.52, 0.99, 1.00] y=0.693 (norm 0.321)
  trial 13: x=[0.26, 0.00, 0.00, 0.54, 0.01, 0.00] y=0.7136 (norm 0.750)
  trial 14: x=[0.96, 0.00, 0.00, 0.36, 0.89, 0.00] y=0.6964 (norm 0.393)
  trial 15: x=[0.24, 0.00, 0.00, 0.41, 0.01, 0.00] y=0.7136 (norm 0.750)
  trial 16: x=[0.57, 0.00, 0.00, 0.19, 0.03, 1.00] y=0.6947 (norm 0.357)
  trial 17: x=[0.09, 0.00, 0.00, 0.27, 0.98, 0.00] y=0.6913 (norm 0.286)
  trial 18: x=[0.57, 0.00, 0.00, 0.37, 0.02, 1.00] y=0.7136 (norm 0.750)
  trial 19: x=[0.88, 0.00, 0.00, 0.52, 0.04, 1.00] y=0.7136 (norm 0.750)
  trial 20: x=[0.56, 0.00, 0.00, 0.26, 0.02, 0.00] y=0.705 (norm 0.571)
  trial 21: x=[0.30, 0.00, 0.00, 0.23, 0.03, 1.00] y=0.7084 (norm 0.643)
  trial 22: x=[0.16, 0.00, 0.00, 0.31, 0.05, 0.00] y=0.7118 (norm 0.714)
  trial 23: x=[0.39, 0.00, 0.01, 0.50, 0.04, 1.00] y=0.7136 (norm 0.750)
  trial 24: x=[0.73, 0.00, 0.00, 0.59, 0.12, 0.00] y=0.7136 (norm 0.750)
  trial 25: x=[0.49, 0.00, 0.00, 0.59, 0.30, 1.00] y=0.7136 (norm 0.750)
