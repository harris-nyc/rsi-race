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
# Research strategy (G4)

Goal: raise the mean anytime score on unseen tasks, not on the traces shown.

1. Diagnose before editing.
   - Where is ground lost?
     - early: weak first picks;
     - late: stalls;
     - task shapes: many or few configs, many or few dims, flat, peaked or step-like scores.
   - Fix failures (crashes, timeouts, invalid indices) before weak choices.
   - Read per-task, per-start numbers. A gain from one or two high-variance tasks is noise.
   - Read the chosen configurations, not only scores.
     - A column never moved, or moved only in a tiny range, points to geometry (scaling, distance).
     - A column that jumps erratically while others stay put means the model treats it as irrelevant. That may be a lengthscale fitted from too few points, not a fact.

2. Check degenerate inputs explicitly. Each one has caused stalls before:
   - all scores equal;
   - two or three distinct levels;
   - non-finite scores;
   - constant columns, overall or among observed points only;
   - columns piled at one end of [0, 1];
   - binary, categorical or one-hot groups;
   - duplicate or near-duplicate configurations;
   - very large pending sets.
   Say what the policy does in each case.

3. Know the bar.
   - Greedy and random are close. A GP with expected improvement is the reference.
   - Promotion needs a margin on held-out tasks. A dev gain of about 0.02 has failed to transfer.
   - Prefer mechanisms that work on any search space:
     - scale-free transforms (ranks, quantiles);
     - dimension-aware priors;
     - acquisitions that do not underflow;
     - exploration that shrinks as evidence grows;
     - honest uncertainty about hyperparameters, not only function values.
   - Justify every constant from first principles. Avoid constants tuned to the shown tasks.

4. Learn from history. Components changed so far:
   - G2: surrogate and acquisition (rank-target GP, log-EI). Promoted.
   - G3: input geometry (empirical-CDF warp). Promoted.
   - G4: hyperparameter inference (Laplace-integrated EI).
   Name the component your revision changes. Change a different one, or show evidence that the same one is still the bottleneck. Do not resubmit an idea with new constants. Not yet addressed: structure of categorical or conditional columns, non-myopic acquisition, picks when only 5 points are known.

5. Safety and budget.
   - Wrap the main path in a fallback to a simpler valid rule. An exception ends the episode.
   - Scale any repeated per-candidate work (samples, restarts) by m*k, so the largest pending set stays well under the CPU limit.
   - Count optimizer iterations and posterior passes.
   - Stay deterministic given the seed. Break ties with seeded jitter.
   - Without tools you cannot run code. Re-read by hand:
     - shapes;
     - gradient and Hessian signs;
     - triangular-solve directions;
     - edge cases.

6. Make a checkable prediction.

=== CURRENT POLICY (policy.py) ===
"""Generation 4 search policy: hyperparameter-integrated GP expected improvement.

Kept from G2/G3:
  * Matern-5/2 ARD GP on normal-quantile rank-transformed scores, with log-space EI.
  * Empirical-CDF warp of every input column over the whole candidate table.
  * Maximin choice when all observed scores are equal.
  * Nearest-neighbour and random fallbacks.

Failure addressed (G4): overconfident lengthscales.
  In the lowest dev traces the incumbent stays flat for trials 1-10. During that time the chosen
  configurations hug the incumbent in some columns while other columns jump around erratically.
  That is what an ARD GP does when its single MAP lengthscale vector, fitted from 5-15 points,
  calls a column irrelevant: posterior sd is flat along it, EI is indifferent to it, and the
  column is only ever moved by accident. The jump in the one trace came when such a column
  happened to reach new values.

Change (one component: hyperparameter inference):
  * Integrate EI over a Laplace approximation of the hyperparameter posterior instead of using
    the MAP point alone.
  * Hessian: central differences of the analytic gradient at the MAP.
  * Curvature: the likelihood part is clipped to be positive semi-definite, then the prior
    precision is added back. The approximation is therefore never wider than the prior, and
    never narrower than the data justify.
  * Members: the MAP plus up to N_HP_SAMPLES draws. EI is averaged in linear space with a
    stable log-mean-exp.
  * Cost: the number of draws shrinks with m*k*(k+d), so very large pending sets fall back to
    MAP-only EI.
  * Any failure in this step reverts to plain MAP EI.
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
N_HP_SAMPLES = 10         # max Laplace draws in addition to the MAP
WORK_BUDGET = 2.0e8       # ~flops allowed for all posterior passes in one decision
FD_STEP = 1e-3            # log-space step for the finite-difference Hessian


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
    """Empirical-CDF (mid-rank) warp of each column, rescaled to [0, 1]."""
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


def _bounds(d):
    bounds = [LOG_LS_BOUNDS] * d + [LOG_NOISE_BOUNDS]
    lo = np.array([b[0] for b in bounds])
    hi = np.array([b[1] for b in bounds])
    return bounds, lo, hi


def _fit(D, z, d):
    mu_ls = math.log(LS_SCALE * math.sqrt(d))
    bounds, lo, hi = _bounds(d)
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


def _laplace_samples(p, D, z, d, n, rng):
    """Draw n hyperparameter vectors from a prior-bounded Laplace approximation at p."""
    mu_ls = math.log(LS_SCALE * math.sqrt(d))
    _, lo, hi = _bounds(d)
    q = p.shape[0]
    H = np.empty((q, q))
    for i in range(q):
        e = np.zeros(q)
        e[i] = FD_STEP
        fp, gp = _nlp(p + e, D, z, mu_ls)
        fm, gm = _nlp(p - e, D, z, mu_ls)
        if not (fp < 1e10 and fm < 1e10):
            raise ValueError("hessian evaluation failed")
        H[:, i] = (gp - gm) / (2.0 * FD_STEP)
    H = 0.5 * (H + H.T)
    if not np.all(np.isfinite(H)):
        raise ValueError("non-finite hessian")
    prec = np.r_[np.full(d, LS_PRIOR_SD ** -2), NOISE_PRIOR_SD ** -2]
    # Likelihood curvature, clipped to PSD; prior precision added back.
    w, V = np.linalg.eigh(H - np.diag(prec))
    if not np.all(np.isfinite(w)):
        raise ValueError("non-finite eigenvalues")
    w = np.maximum(w, 0.0)
    Hp = (V * w) @ V.T + np.diag(prec)
    Lh = np.linalg.cholesky(0.5 * (Hp + Hp.T))
    eps = rng.standard_normal((n, q))
    # x = Lh^{-T} eps  =>  Cov(x) = (Lh Lh^T)^{-1} = Hp^{-1}
    delta = solve_triangular(Lh, eps.T, lower=True, trans="T").T
    S = np.clip(p[None, :] + delta, lo, hi)
    return [S[i] for i in range(n) if np.all(np.isfinite(S[i]))]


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


def _gp_choice(Xo, y, Xp, tie, rng):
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
    best = float(z.max())
    base = _log_ei(mu, sd, best)
    logs = [base]
    k = z.shape[0]
    m = Xp.shape[0]
    unit = float(m) * float(k) * float(k + d + 10)
    n_extra = min(N_HP_SAMPLES, int(WORK_BUDGET // max(unit, 1.0)) - 1)
    if n_extra >= 1:
        try:
            samples = _laplace_samples(p, D, z, d, n_extra, rng)
        except Exception:
            samples = []
        for ps in samples:
            try:
                mu_s, sd_s = _posterior(ps, D, Xo, Xp, z)
                la = _log_ei(mu_s, sd_s, best)
                if np.all(np.isfinite(la)):
                    logs.append(la)
            except Exception:
                pass
    if len(logs) == 1:
        acq = base
    else:
        Lm = np.vstack(logs)
        mx = Lm.max(0)
        acq = mx + np.log(np.exp(Lm - mx[None, :]).mean(0))
        if not np.all(np.isfinite(acq)):
            acq = base
    acq = acq + tie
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
        idx = _gp_choice(Z[:k], y, Z[k:], tie, rng)
        if 0 <= idx < m:
            return idx
    except Exception:
        pass
    try:
        idx = _gp_choice(Xo, y, Xp, tie, rng)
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
Current policy: mean dev score 0.9567 over 12 tasks x 3 starts. Policy failures: 0 episodes. CPU/decision mean 0.017s, max 0.081s.
Branch history: G1 rejected; G2 promoted; G3 promoted; G4 promoted
Previous attempts in this line of work (what was tried, in the proposer's own words):
  G2 promoted (dev 0.9409): Failure: G0's 1-NN surrogate has no uncertainty, so it cannot tell unexplored regions from regions known to be mediocre.
- D03 (two-level step table): the incumbent sits at 0.660 for trials 1-15. G0 alternates between neighbours of the tied high-level points and never probes the unvisited region.
- D05 (all-equal warm start): every 1-NN prediction ties, so early picks are random. The mean incumben
  G3 promoted (dev 0.9518): Failure: skewed input columns are invisible to the surrogate. In the lowest dev task (D11, 0.827, flat after trial 1 until ~20), two of the shown columns read only 0.00/0.01 across all 30 configurations. Min-max scaling packs most values of a log-like or heavy-tailed hyperparameter into a tiny interval. The GP lengthscale prior (centre 0.4*sqrt(d), sd 1 in log space) sits about 5 sd from resolving
  G4 promoted (dev 0.9567): Failure: the largest dev tables, D02 (0.807) and D07 (0.878), stall with a flat incumbent for trials 1-10. Their traces show a specific pattern: configurations hug the incumbent in some columns while other columns jump erratically. In D07 the 4th shown column went 0.89, 0.01, 0.02, 0.17, 0.02...; in D02 the 1st did the same. D07 only jumped at trial 12, when that column happened to reach 0.57-0.96
Previous attempt: promoted. beat the current policy on held-out selection tasks
  Its dev score was 0.9567; policy failures 0.

Per task (alias | n configs | d features | mean score | incumbent after trials 1,3,5,10,15,20,25,... averaged over starts | failures):
D01 | n=296 | d=3 | 0.975 | 0.821 0.902 0.954 1.000 1.000 1.000 1.000 | 0
D02 | n=9874 | d=8 | 0.856 | 0.769 0.782 0.833 0.856 0.861 0.875 0.917 | 0
D03 | n=5971 | d=6 | 0.864 | 0.807 0.807 0.807 0.807 0.807 0.960 0.976 | 0
D04 | n=970 | d=6 | 0.978 | 0.910 0.910 0.947 0.984 0.992 0.997 0.997 | 0
D05 | n=99 | d=2 | 0.947 | 0.123 0.947 1.000 1.000 1.000 1.000 1.000 | 0
D06 | n=112 | d=8 | 0.996 | 0.963 0.981 1.000 1.000 1.000 1.000 1.000 | 0
D07 | n=8793 | d=10 | 0.955 | 0.795 0.872 0.891 0.980 0.984 0.986 0.986 | 0
D08 | n=483 | d=2 | 1.000 | 1.000 1.000 1.000 1.000 1.000 1.000 1.000 | 0
D09 | n=2618 | d=18 | 0.995 | 0.992 0.994 0.994 0.996 0.996 0.996 0.996 | 0
D10 | n=1979 | d=10 | 0.996 | 0.989 0.989 0.992 0.995 0.998 1.000 1.000 | 0
D11 | n=200 | d=9 | 0.922 | 0.821 0.893 0.893 0.917 0.917 0.952 0.988 | 0
D12 | n=672 | d=9 | 0.995 | 0.964 0.991 0.993 0.997 0.999 1.000 1.000 | 0

Failures of the current policy (first 3):
  none

Example traces (first start of the two lowest-scoring dev tasks). Each step: trial, chosen config (first 6 features), recorded score.
D02 (score 0.833; best possible normalized 1.000):
  init 1: x=[0.05, 0.25, 0.00, 0.00, 1.00, 1.00] y=0.731 (norm 0.486)
  init 2: x=[0.23, 0.39, 0.00, 0.00, 1.00, 1.00] y=0.753 (norm 0.792)
  init 3: x=[0.46, 0.00, 1.00, 0.80, 0.00, 0.00] y=0.71 (norm 0.194)
  init 4: x=[0.38, 0.00, 1.00, 0.40, 0.00, 0.00] y=0.734 (norm 0.528)
  init 5: x=[0.57, 0.00, 1.00, 1.00, 0.00, 0.00] y=0.709 (norm 0.181)
  trial 1: x=[0.32, 0.42, 0.00, 0.00, 1.00, 1.00] y=0.753 (norm 0.792)
  trial 2: x=[0.27, 0.73, 0.00, 0.00, 1.00, 1.00] y=0.7 (norm 0.056)
  trial 3: x=[0.97, 0.39, 0.00, 0.00, 1.00, 1.00] y=0.746 (norm 0.694)
  trial 4: x=[0.01, 0.42, 0.00, 0.00, 1.00, 1.00] y=0.753 (norm 0.792)
  trial 5: x=[0.02, 0.00, 1.00, 0.00, 1.00, 0.00] y=0.712 (norm 0.222)
  trial 6: x=[0.13, 0.41, 0.00, 0.00, 1.00, 1.00] y=0.754 (norm 0.806)
  trial 7: x=[0.11, 0.48, 0.00, 0.00, 1.00, 1.00] y=0.732 (norm 0.500)
  trial 8: x=[1.00, 0.00, 1.00, 0.00, 1.00, 0.00] y=0.744 (norm 0.667)
  trial 9: x=[0.98, 1.00, 0.00, 0.00, 1.00, 1.00] y=0.7 (norm 0.056)
  trial 10: x=[0.00, 0.00, 1.00, 0.00, 1.00, 0.00] y=0.746 (norm 0.694)
  trial 11: x=[0.93, 0.15, 0.00, 0.00, 1.00, 1.00] y=0.751 (norm 0.764)
  trial 12: x=[0.02, 0.37, 0.00, 0.00, 1.00, 1.00] y=0.749 (norm 0.736)
  trial 13: x=[0.99, 0.59, 0.00, 0.00, 1.00, 1.00] y=0.703 (norm 0.097)
  trial 14: x=[0.02, 0.86, 0.00, 0.00, 1.00, 1.00] y=0.7 (norm 0.056)
  trial 15: x=[0.03, 0.40, 0.00, 0.00, 1.00, 1.00] y=0.753 (norm 0.792)
  trial 16: x=[0.04, 0.15, 0.00, 0.00, 1.00, 1.00] y=0.728 (norm 0.444)
  trial 17: x=[1.00, 0.00, 1.00, 0.00, 1.00, 0.00] y=0.733 (norm 0.514)
  trial 18: x=[0.58, 0.30, 0.00, 0.00, 1.00, 1.00] y=0.757 (norm 0.847)
  trial 19: x=[0.73, 0.28, 0.00, 0.00, 1.00, 1.00] y=0.752 (norm 0.778)
  trial 20: x=[0.46, 0.30, 0.00, 0.00, 1.00, 1.00] y=0.745 (norm 0.681)
  trial 21: x=[0.61, 0.32, 0.00, 0.00, 1.00, 1.00] y=0.761 (norm 0.903)
  trial 22: x=[0.61, 0.36, 0.00, 0.00, 1.00, 1.00] y=0.755 (norm 0.819)
  trial 23: x=[0.64, 0.33, 0.00, 0.00, 1.00, 1.00] y=0.756 (norm 0.833)
  trial 24: x=[0.58, 0.32, 0.00, 0.00, 1.00, 1.00] y=0.766 (norm 0.972)
  trial 25: x=[0.56, 0.33, 0.00, 0.00, 1.00, 1.00] y=0.76 (norm 0.889)
D03 (score 0.841; best possible normalized 1.000):
  init 1: x=[0.08, 0.00, 0.15, 0.96, 0.76, 0.00] y=0.5755 (norm 0.000)
  init 2: x=[0.08, 0.00, 0.61, 0.70, 0.52, 0.00] y=0.7574 (norm 0.660)
  init 3: x=[1.00, 0.00, 0.83, 0.75, 0.07, 0.00] y=0.7574 (norm 0.660)
  init 4: x=[0.17, 0.00, 0.98, 0.94, 0.17, 0.00] y=0.5755 (norm 0.000)
  init 5: x=[0.13, 0.00, 0.90, 0.95, 0.28, 0.00] y=0.5755 (norm 0.000)
  trial 1: x=[0.80, 0.00, 0.56, 0.43, 0.28, 0.00] y=0.7878 (norm 0.771)
  trial 2: x=[0.65, 0.00, 0.24, 0.54, 0.59, 0.00] y=0.7574 (norm 0.660)
  trial 3: x=[0.88, 0.00, 0.47, 0.47, 0.14, 0.00] y=0.7574 (norm 0.660)
  trial 4: x=[0.88, 0.00, 0.78, 0.61, 0.38, 0.00] y=0.7574 (norm 0.660)
  trial 5: x=[0.75, 0.00, 0.61, 0.76, 0.31, 0.00] y=0.7574 (norm 0.660)
  trial 6: x=[0.83, 0.00, 0.25, 0.50, 0.24, 0.00] y=0.7671 (norm 0.695)
  trial 7: x=[0.53, 0.00, 0.92, 0.43, 0.28, 0.00] y=0.7878 (norm 0.771)
  trial 8: x=[0.07, 0.00, 0.69, 0.38, 0.24, 0.00] y=0.7884 (norm 0.772)
  trial 9: x=[0.05, 0.00, 0.85, 0.64, 0.21, 0.00] y=0.7574 (norm 0.660)
  trial 10: x=[0.02, 0.00, 0.42, 0.67, 0.24, 0.00] y=0.7574 (norm 0.660)
  trial 11: x=[0.05, 0.00, 0.71, 0.53, 0.52, 0.00] y=0.7574 (norm 0.660)
  trial 12: x=[0.05, 0.00, 0.63, 0.41, 0.10, 0.00] y=0.7574 (norm 0.660)
  trial 13: x=[0.98, 0.00, 0.71, 0.56, 0.24, 0.00] y=0.7574 (norm 0.660)
  trial 14: x=[0.18, 0.00, 0.64, 0.60, 0.28, 0.00] y=0.7574 (norm 0.660)
  trial 15: x=[0.05, 0.00, 0.63, 0.62, 0.31, 0.00] y=0.7574 (norm 0.660)
  trial 16: x=[0.00, 1.00, 0.53, 0.72, 0.00, 1.00] y=0.7574 (norm 0.660)
  trial 17: x=[0.95, 0.00, 0.00, 1.00, 0.00, 1.00] y=0.5755 (norm 0.000)
  trial 18: x=[0.55, 0.00, 0.22, 0.21, 0.00, 1.00] y=0.8481 (norm 0.989)
  trial 19: x=[0.82, 0.00, 0.34, 0.58, 0.00, 1.00] y=0.7574 (norm 0.660)
  trial 20: x=[0.23, 0.00, 0.20, 0.66, 0.00, 1.00] y=0.7574 (norm 0.660)
  trial 21: x=[0.00, 1.00, 0.15, 1.00, 0.97, 0.00] y=0.5755 (norm 0.000)
  trial 22: x=[0.50, 0.00, 0.78, 0.79, 0.00, 1.00] y=0.7574 (norm 0.660)
  trial 23: x=[0.62, 0.00, 0.78, 0.68, 0.03, 0.00] y=0.7574 (norm 0.660)
  trial 24: x=[0.00, 1.00, 0.00, 0.61, 0.90, 0.00] y=0.7574 (norm 0.660)
  trial 25: x=[0.00, 1.00, 0.41, 0.93, 0.00, 1.00] y=0.5755 (norm 0.000)
