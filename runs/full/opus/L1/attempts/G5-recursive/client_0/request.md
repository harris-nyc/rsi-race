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

Goal: raise the average anytime score on unseen tasks. The anytime score is the mean normalized best-so-far over all trials, so early trials count as much as late ones.

1. Diagnose before editing.
 - Find where the policy loses ground: weak first picks, early stalls, late stalls. Group tasks by shape: many vs few configurations, many vs few features, flat, plateaued or discrete scores.
 - Inspect the inputs, not only the scores. In the traces, check how each feature's values are spread:
   - bunched near one end, which suggests a skewed or log-like scale stored linearly
   - a few discrete levels
   - one-hot groups
   - constant columns
   A surrogate cannot separate configurations that differ only in the second decimal.
 - Read traces for repeated scores. If picks keep returning the same score, ask whether the model can tell those configurations apart at all.
 - Ask whether the policy has a notion of uncertainty, and where its exploration is spent.
 - Separate failures (crash, timeout, invalid index) from weak choices, and fix failures first. Look at per-task scores, not only the mean.

2. Learn from rejected revisions.
 - A rejected change is evidence. Do not retry the same mechanism without new evidence explaining why it failed.
 - A revision that curbed exploration of range edges was rejected. Good settings can lie at the edge of a range, so do not treat edge-seeking as a failure by default.

3. Form one hypothesis and make one coherent change.
 - State the mechanism. Name the task shapes it should help and those it could hurt. Argue that it is neutral where its trigger is absent.
 - Compare against the strongest known baseline. Promotion needs a margin.
 - Prefer general mechanisms:
   - calibrated surrogates with uncertainty
   - scale-free transforms of targets and inputs, such as ranks and empirical CDFs
   - priors that scale with dimension
   - robust handling of ties, duplicates, constant columns and non-finite values
 - If the policy already has a calibrated surrogate, prefer targeted fixes to its weak spots over a rewrite.
 - Do not tune constants to the tasks you were shown. Justify each constant by a principle or a published default.

4. Make the code correct without running it.
 - Wrap new logic so any exception falls back to the previous rule. Always return an int in range.
 - Hand-check:
   - array shapes and gradient signs
   - logs of tiny values and exp overflow
   - zero variance and single-level columns
 - Avoid heavy imports. Cap optimizer iterations. Keep the result deterministic given the seed.

5. Respect the budget. Plan for the worst case: more than 10,000 pending rows, about 30 observed rows, dozens of features, 1 s CPU. Cost should scale at most as pending rows x observed rows x features, plus one sort per column.

=== CURRENT POLICY (policy.py) ===
"""Generation 2 search policy: GP expected improvement on rank-transformed scores, with
empirical-CDF (rank) warping of the input features over the whole candidate table.

Failure addressed: features are min-max scaled to [0, 1] from the configurations. When a
hyperparameter is spread on a skewed or log-like scale but stored linearly, almost every
configuration lands in a tiny interval near one end, such as 0.00-0.01. The GP sees these
configurations as practically identical in that coordinate, and its Matern lengthscales
(prior median ~ 4*sqrt(d)) cannot resolve them. The search then treats a meaningful
hyperparameter as constant and keeps sampling one region whose scores repeat.
Dev trace D11 shows this: two columns are 0.00/0.01 for nearly all picks, 8 of 25 picks
return the identical score, and the incumbent never moves from the warm start.

Change (one coherent input transform; the surrogate and acquisition are unchanged):
  * Each feature is replaced by its average-rank (mid-rank) empirical CDF computed over ALL
    configurations in the table (observed + pending, i.e. the same set on every call), then
    rescaled to [0, 1]. This is the nonparametric analogue of input warping and the input-side
    twin of the output copula already in use. It is monotone, so the ordering of every feature
    is preserved. Binary and one-hot columns map back to {0, 1}, so they are unchanged. A
    column whose values are evenly spread is close to the identity, so tasks without skewed
    features should barely change. Bunched columns are spread by population.
  * Single-level columns are dropped, as before.
  * If warping raises, the raw-feature path is used. Any GP exception falls back to the 1-NN rule,
    then to a seeded random index.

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
ROUND_DEC = 12                   # merge float-noise duplicates before ranking features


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


def _warp_inputs(Xo, Xp):
    """Mid-rank empirical CDF of each column over observed + pending rows, rescaled to [0, 1].

    Returns (warped observed, warped pending, keep mask). Columns with a single level are dropped.
    Consecutive levels are spaced by the mean of their counts, so the spacing follows the
    population rather than the raw scale. Two-level columns map to exactly {0, 1}.
    """
    k = Xo.shape[0]
    allX = np.vstack([Xo, Xp])
    n, d = allX.shape
    W = np.zeros((n, d), dtype=float)
    keep = np.zeros(d, dtype=bool)
    for j in range(d):
        col = np.round(allX[:, j], ROUND_DEC)
        u, inv, cnt = np.unique(col, return_inverse=True, return_counts=True)
        if u.shape[0] < 2:
            continue
        cnt = cnt.astype(float)
        mid = np.cumsum(cnt) - 0.5 * (cnt - 1.0)      # average 1-based rank of each level
        span = float(mid[-1] - mid[0])
        if not (span > 0.0):
            continue
        v = (mid - mid[0]) / span
        W[:, j] = v[np.asarray(inv).ravel()]
        keep[j] = True
    return W[:k][:, keep], W[k:][:, keep], keep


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


def _raw_keep(Xo, Xp):
    allX = np.vstack([Xo, Xp])
    span = allX.max(axis=0) - allX.min(axis=0)
    keep = span > 1e-12
    return Xo[:, keep], Xp[:, keep], keep


def _suggest_gp(Xo, y, Xp, rng):
    m = Xp.shape[0]
    tie = 1e-9 * rng.random(m)
    try:
        Wo, Wp, keep = _warp_inputs(Xo, Xp)
        if not (np.all(np.isfinite(Wo)) and np.all(np.isfinite(Wp))):
            raise ValueError("non-finite warped inputs")
    except Exception:
        Wo, Wp, keep = _raw_keep(Xo, Xp)
    if not np.any(keep):
        return int(np.argmax(tie))
    z = _copula(y)
    if z is None:
        return _maximin(Wo, Wp, tie)
    theta = _fit(Wo, z)
    mu, sd = _posterior(Wo, z, Wp, theta)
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
Current policy: mean dev score 0.9571 over 12 tasks x 3 starts. Policy failures: 0 episodes. CPU/decision mean 0.006s, max 0.017s.
Branch history: G1 promoted; G2 rejected; G3 promoted; G4 rejected
Previous attempts in this line of work (what was tried, in the proposer's own words):
  G2 rejected (dev 0.9086): Failure: global GP-EI over-explores the boundary. Its dimension-scaled lengthscales stay long with 5–30 points, so the mean extrapolates trends to the edges, where variance is also largest.
- D02 trace: 23 of 25 picks have the first feature ≤0.04 or ≥0.93, while all warm-start values lie in 0.05–0.57. The only improvement (trial 15) was a local move from the best warm-start point.
- D11 trace: 22 
  G3 promoted (dev 0.9571): Failure: features are min-max scaled from the configurations. A hyperparameter on a skewed or log-like scale stored linearly ends up with almost every configuration packed near one end. In the D11 trace, two columns are 0.00/0.01 for nearly every pick. The GP, whose lengthscale prior median is about 4*sqrt(d), treats such columns as constant and cannot separate the configurations. It then resample
  G4 rejected (dev 0.9575): Failure: in the lowest-scoring dev traces, many picks return a score already recorded exactly. In one trace, 13 of 25 picks return one identical below-incumbent score. They share one feature in its upper range while the other features vary widely, and the incumbent stalls from trial 1 to 13. The configurations are distinguishable, so G3's input warping does not apply. The cause is the stationary G
Previous attempt: rejected. valid but did not beat the current policy on held-out selection tasks
  Its dev score was 0.9575; policy failures 0.

Per task (alias | n configs | d features | mean score | incumbent after trials 1,3,5,10,15,20,25,... averaged over starts | failures):
D01 | n=296 | d=3 | 0.973 | 0.860 0.873 0.953 1.000 1.000 1.000 1.000 | 0
D02 | n=9874 | d=8 | 0.804 | 0.769 0.769 0.769 0.773 0.796 0.833 0.875 | 0
D03 | n=5971 | d=6 | 0.948 | 0.685 0.846 0.951 0.984 0.989 0.989 0.989 | 0
D04 | n=970 | d=6 | 0.985 | 0.910 0.910 0.982 0.997 1.000 1.000 1.000 | 0
D05 | n=99 | d=2 | 0.949 | 0.123 0.947 1.000 1.000 1.000 1.000 1.000 | 0
D06 | n=112 | d=8 | 0.998 | 0.972 0.991 1.000 1.000 1.000 1.000 1.000 | 0
D07 | n=8793 | d=10 | 0.959 | 0.801 0.950 0.950 0.970 0.970 0.971 0.978 | 0
D08 | n=483 | d=2 | 1.000 | 1.000 1.000 1.000 1.000 1.000 1.000 1.000 | 0
D09 | n=2618 | d=18 | 0.995 | 0.992 0.992 0.992 0.995 0.995 0.997 0.997 | 0
D10 | n=1979 | d=10 | 0.993 | 0.984 0.986 0.988 0.992 0.996 0.996 0.997 | 0
D11 | n=200 | d=9 | 0.890 | 0.821 0.821 0.821 0.845 0.929 0.952 0.952 | 0
D12 | n=672 | d=9 | 0.992 | 0.967 0.974 0.978 0.996 0.998 1.000 1.000 | 0

Failures of the current policy (first 3):
  none

Example traces (first start of the two lowest-scoring dev tasks). Each step: trial, chosen config (first 6 features), recorded score.
D02 (score 0.809; best possible normalized 1.000):
  init 1: x=[0.05, 0.25, 0.00, 0.00, 1.00, 1.00] y=0.731 (norm 0.486)
  init 2: x=[0.23, 0.39, 0.00, 0.00, 1.00, 1.00] y=0.753 (norm 0.792)
  init 3: x=[0.46, 0.00, 1.00, 0.80, 0.00, 0.00] y=0.71 (norm 0.194)
  init 4: x=[0.38, 0.00, 1.00, 0.40, 0.00, 0.00] y=0.734 (norm 0.528)
  init 5: x=[0.57, 0.00, 1.00, 1.00, 0.00, 0.00] y=0.709 (norm 0.181)
  trial 1: x=[0.25, 0.00, 1.00, 1.00, 0.00, 0.00] y=0.707 (norm 0.153)
  trial 2: x=[1.00, 0.00, 1.00, 0.00, 1.00, 0.00] y=0.744 (norm 0.667)
  trial 3: x=[1.00, 0.00, 1.00, 0.00, 1.00, 0.00] y=0.733 (norm 0.514)
  trial 4: x=[1.00, 0.99, 0.00, 0.00, 1.00, 1.00] y=0.7 (norm 0.056)
  trial 5: x=[0.00, 0.00, 1.00, 0.00, 1.00, 0.00] y=0.746 (norm 0.694)
  trial 6: x=[0.01, 0.98, 0.00, 0.00, 1.00, 1.00] y=0.7 (norm 0.056)
  trial 7: x=[0.35, 0.48, 0.00, 0.00, 1.00, 1.00] y=0.733 (norm 0.514)
  trial 8: x=[1.00, 0.00, 1.00, 0.00, 1.00, 0.00] y=0.743 (norm 0.653)
  trial 9: x=[0.00, 0.00, 1.00, 0.00, 1.00, 0.00] y=0.746 (norm 0.694)
  trial 10: x=[0.94, 0.37, 0.00, 0.00, 1.00, 1.00] y=0.745 (norm 0.681)
  trial 11: x=[0.01, 0.42, 0.00, 0.00, 1.00, 1.00] y=0.751 (norm 0.764)
  trial 12: x=[0.97, 0.40, 0.00, 0.00, 1.00, 1.00] y=0.747 (norm 0.708)
  trial 13: x=[0.06, 0.39, 0.00, 0.00, 1.00, 1.00] y=0.753 (norm 0.792)
  trial 14: x=[0.02, 0.40, 0.00, 0.00, 1.00, 1.00] y=0.752 (norm 0.778)
  trial 15: x=[0.05, 0.37, 0.00, 0.00, 1.00, 1.00] y=0.747 (norm 0.708)
  trial 16: x=[0.98, 0.72, 0.00, 0.00, 1.00, 1.00] y=0.7 (norm 0.056)
  trial 17: x=[0.69, 0.15, 0.00, 0.00, 1.00, 1.00] y=0.75 (norm 0.750)
  trial 18: x=[0.08, 0.85, 0.00, 0.00, 1.00, 1.00] y=0.698 (norm 0.028)
  trial 19: x=[0.02, 0.59, 0.00, 0.00, 1.00, 1.00] y=0.703 (norm 0.097)
  trial 20: x=[0.04, 0.15, 0.00, 0.00, 1.00, 1.00] y=0.728 (norm 0.444)
  trial 21: x=[1.00, 0.20, 0.00, 0.00, 1.00, 1.00] y=0.757 (norm 0.847)
  trial 22: x=[0.99, 0.21, 0.00, 0.00, 1.00, 1.00] y=0.76 (norm 0.889)
  trial 23: x=[0.95, 0.24, 0.00, 0.00, 1.00, 1.00] y=0.743 (norm 0.653)
  trial 24: x=[0.98, 0.19, 0.00, 0.00, 1.00, 1.00] y=0.753 (norm 0.792)
  trial 25: x=[0.36, 0.21, 0.00, 0.00, 1.00, 1.00] y=0.742 (norm 0.639)
D11 (score 0.904; best possible normalized 1.000):
  init 1: x=[0.32, 0.00, 0.00, 0.28, 0.13, 1.00] y=0.705 (norm 0.571)
  init 2: x=[0.85, 0.00, 0.00, 0.37, 0.81, 1.00] y=0.7084 (norm 0.643)
  init 3: x=[0.74, 0.00, 0.01, 0.35, 0.10, 0.00] y=0.7153 (norm 0.786)
  init 4: x=[0.20, 0.00, 0.00, 0.23, 0.86, 1.00] y=0.717 (norm 0.821)
  init 5: x=[0.62, 0.00, 0.01, 0.10, 0.88, 1.00] y=0.6775 (norm 0.000)
  trial 1: x=[0.26, 0.00, 0.00, 0.54, 0.01, 0.00] y=0.7136 (norm 0.750)
  trial 2: x=[0.26, 0.00, 0.00, 0.00, 0.93, 0.00] y=0.7015 (norm 0.500)
  trial 3: x=[0.00, 1.00, 0.00, 0.34, 0.20, 1.00] y=0.7101 (norm 0.679)
  trial 4: x=[0.12, 0.00, 0.00, 0.59, 0.08, 0.00] y=0.7136 (norm 0.750)
  trial 5: x=[0.89, 0.00, 0.00, 0.57, 0.71, 0.00] y=0.7136 (norm 0.750)
  trial 6: x=[0.90, 0.00, 0.01, 0.45, 0.08, 1.00] y=0.7136 (norm 0.750)
  trial 7: x=[0.14, 0.00, 0.00, 0.06, 0.99, 0.00] y=0.6998 (norm 0.464)
  trial 8: x=[0.09, 0.00, 0.00, 0.53, 0.24, 0.00] y=0.7136 (norm 0.750)
  trial 9: x=[0.01, 0.00, 0.00, 0.59, 0.24, 0.00] y=0.7136 (norm 0.750)
  trial 10: x=[0.93, 0.00, 0.00, 0.00, 0.98, 1.00] y=0.681 (norm 0.071)
  trial 11: x=[0.49, 0.00, 0.00, 0.59, 0.30, 1.00] y=0.7136 (norm 0.750)
  trial 12: x=[0.09, 0.00, 0.00, 0.59, 0.71, 0.00] y=0.7136 (norm 0.750)
  trial 13: x=[0.49, 0.00, 0.00, 0.21, 0.17, 1.00] y=0.6913 (norm 0.286)
  trial 14: x=[0.59, 0.00, 0.00, 0.21, 0.35, 0.00] y=0.7221 (norm 0.929)
  trial 15: x=[0.14, 0.00, 0.00, 0.06, 0.63, 0.00] y=0.7256 (norm 1.000)
  trial 16: x=[0.98, 0.00, 0.00, 0.06, 0.51, 1.00] y=0.7187 (norm 0.857)
  trial 17: x=[0.34, 0.00, 0.00, 0.06, 0.67, 0.00] y=0.7015 (norm 0.500)
  trial 18: x=[0.33, 0.00, 0.01, 0.40, 0.93, 0.00] y=0.693 (norm 0.321)
  trial 19: x=[0.60, 0.00, 0.00, 0.56, 1.00, 1.00] y=0.7136 (norm 0.750)
  trial 20: x=[0.41, 0.00, 0.00, 0.54, 0.54, 0.00] y=0.7136 (norm 0.750)
  trial 21: x=[0.90, 0.00, 0.00, 0.57, 0.56, 0.00] y=0.7136 (norm 0.750)
  trial 22: x=[0.39, 0.00, 0.01, 0.50, 0.04, 1.00] y=0.7136 (norm 0.750)
  trial 23: x=[0.98, 0.00, 0.00, 0.15, 0.96, 1.00] y=0.7221 (norm 0.929)
  trial 24: x=[0.68, 0.00, 0.00, 0.32, 0.10, 0.00] y=0.705 (norm 0.571)
  trial 25: x=[0.22, 0.00, 0.00, 0.56, 0.47, 0.00] y=0.7136 (norm 0.750)
