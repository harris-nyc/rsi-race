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

Goal: raise the average anytime score on unseen tasks, not on the traces shown.

1. Diagnose before editing.
   - Locate the losses. They can come early (weak picks after the warm start), late (stalls), or from task shape: many vs few configs or dimensions, and flat, plateaued or peaked scores.
   - Separate failures (crashes, timeouts, invalid indices) from weak choices. Fix failures first.
   - Read per-task curves, not only the mean. A change that helps a few tasks a lot and hurts many a little is usually overfit.
   - In traces, count repeated identical scores and picks that return the floor value. Ask where those picks sit: next to the incumbent, on the cube boundary, or in sparsely populated parts of a column.
   - Treat the candidate set as data. Per-column distributions (skew, point masses, few levels) show how the space was sampled. Min-max distance may not match how many candidates lie between two values.
   - Check degenerate inputs: all warm-start scores tied, constant or one-hot columns, duplicates, tiny score ranges, non-finite values.

2. Form one hypothesis and make one coherent change.
   - State the mechanism: why should this choice find good configurations earlier?
   - Prefer changes that generalize: calibrated surrogates, monotone-invariant transforms of scores and inputs, exploration that decays with evidence, robust tie handling.
   - If you cannot test, hedge the new choice. Keep the previous model as an alternative and weight the two by fitted evidence, so a wrong idea falls back toward known behaviour.
   - Know which standard methods you must beat, and close gaps to stronger baselines first.
   - Do not tune constants to the shown tasks. Justify each one by dimension scaling, unit-cube geometry or invariance.

3. Respect the budget and the no-tools rule.
   - You may not be able to run code. Guard degenerate cases, keep a fallback chain that always returns a valid index, and stay deterministic given the seed.
   - Bound cost on paper for the largest pending set and dimension. Keep cost near-linear in pending rows. Use analytic gradients and few optimizer iterations.
   - Hand-trace new code once on a tiny case (k=5, d=2, ties, one constant column). Check shapes, signs and divisions, and check that every function's return signature matches its callers.

4. Make a checkable prediction: which tasks or trial ranges should move, by how much, and what result would refute the idea. Include a trace-level signature (for example, fewer floor-valued picks), not only the mean.

5. Open problems worth weighing next: repeated sampling of points tied with the incumbent, and slow first 5-10 trials on large candidate sets.

6. Revise these instructions only where evidence shows the process failed. Keep them general, short and free of task-specific facts.

=== CURRENT POLICY (policy.py) ===
"""Generation 2 policy: GP expected improvement, averaged over two input scalings.

Failure addressed (G1): the GP worked in min-max scaled feature space. Posterior sd grows
with distance from observed points in that space, so expected improvement (EI) is drawn to
regions with a large geometric extent. When a column is skewed, has a point mass, or has
unevenly spaced levels, much of its range holds only a few candidate rows. Trials then go
to those few, atypical rows. The candidate set is finite and known, and the best
configuration is one of its rows, so exploration should be spent in proportion to where
rows actually are.

Change: a second, density-warped representation. Each column is replaced by its empirical
CDF (average ranks) over all rows (observed plus pending), then rescaled to [0, 1]. This
transform is monotone per column, so trends keep their direction. Binary columns stay
{0, 1}, and evenly spread columns are almost unchanged. Distance now reflects how many
candidates lie between two values. The policy does not bet on the warp blindly. It fits the
G1 GP on both representations, with identical priors and the same number of
hyperparameters, and averages their EI surfaces with weights proportional to
exp(-MAP objective). If the raw scaling explains the data better, behaviour reverts toward
G1. When all observed scores tie, maximin space filling runs in the warped space, so it
covers the population of rows rather than empty corners.

Unchanged from G1: rank-normal score transform with tied average ranks, ARD Matern-5/2 GP,
MAP fit with analytic gradients, and the fallback chain (GP -> 1-NN -> seeded random).

Cost: per-column ranking is O(n log n * d). There are two GP fits, each O(k^3 + k^2 d) with
k <= 30. Two predictions cost O(m k d). All of this is well below 1 s for m in the tens of
thousands.
"""
import numpy as np
from scipy.linalg import solve_triangular, cho_solve
from scipy.optimize import minimize
from scipy.special import ndtr, ndtri
from scipy.stats import rankdata

_LOG2PI = float(np.log(2.0 * np.pi))
_INV_SQRT2PI = float(1.0 / np.sqrt(2.0 * np.pi))
JITTER = 1e-8

LS_SD = 1.0
SF_SD = 1.0
SN_MU = float(np.log(1e-2))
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


def _ecdf_warp(Xall):
    """Per-column average-rank transform over all rows, rescaled to [0, 1]."""
    n, d = Xall.shape
    out = np.empty((n, d), dtype=float)
    for j in range(d):
        out[:, j] = rankdata(Xall[:, j], method="average")
    lo = out.min(0)
    hi = out.max(0)
    span = hi - lo
    span = np.where(span > 0, span, 1.0)
    return (out - lo) / span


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
    """MAP fit. Returns (theta, objective) or None."""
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
            xx = np.clip(np.asarray(res.x, float), lo, hi)
            fx = float(f(xx)[0])
        except Exception:
            fx, xx = f(x0)[0], x0
        if np.isfinite(fx) and fx < best_f:
            best_f, best_x = fx, xx
    if best_x is None or not np.isfinite(best_f) or best_f >= 1e10:
        return None
    return best_x, float(best_f)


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


def _ei(mu, sd, best):
    sd = np.maximum(sd, 1e-9)
    u = (mu - best) / sd
    return np.maximum(sd * (u * ndtr(u) + _INV_SQRT2PI * np.exp(-0.5 * u * u)), 0.0)


def _tiebreak(score, rng):
    score = np.nan_to_num(np.asarray(score, float), nan=-np.inf, posinf=np.inf, neginf=-np.inf)
    fin = np.isfinite(score)
    if not fin.any():
        return int(rng.integers(len(score)))
    scale = max(float(np.abs(score[fin]).max()), 1e-300)
    score = np.where(fin, score, -np.inf) + 1e-12 * scale * rng.random(len(score))
    return int(np.argmax(score))


def _model(Xo2, z, Xp2):
    fit = _fit(Xo2, z)
    if fit is None:
        return None
    theta, obj = fit
    mu, sd = _posterior(Xo2, z, Xp2, theta)
    ei = _ei(mu, sd, float(z.max()))
    if not (np.all(np.isfinite(mu)) and np.all(np.isfinite(sd)) and np.all(np.isfinite(ei))):
        return None
    return obj, ei, mu, sd


def _gp_ei(Xo, y, Xp, seed):
    rng = np.random.default_rng(seed)
    m = Xp.shape[0]
    k = Xo.shape[0]

    reps = []
    try:
        Wall = _ecdf_warp(np.vstack([Xo, Xp]))
        if np.all(np.isfinite(Wall)):
            reps.append((Wall[:k], Wall[k:]))
    except Exception:
        pass
    reps.append((Xo, Xp))

    prepped = []
    for A, B in reps:
        try:
            A2, B2 = _prep(A, B)
        except Exception:
            A2, B2 = None, None
        if A2 is not None:
            prepped.append((A2, B2))
    if not prepped:
        return int(rng.integers(m))

    z = _rank_normal(y)
    if z is None:
        # No signal yet: maximin space filling in the first (density-warped) space.
        A2, B2 = prepped[0]
        return _tiebreak(_sqdist(B2, A2).min(1), rng)

    results = []
    for A2, B2 in prepped:
        try:
            r = _model(A2, z, B2)
        except Exception:
            r = None
        if r is not None:
            results.append(r)
    if not results:
        raise RuntimeError("all fits failed")

    objs = np.array([r[0] for r in results], dtype=float)
    w = np.exp(-(objs - objs.min()))
    w = w / w.sum()
    acq = np.zeros(m)
    ucb = np.zeros(m)
    for wi, r in zip(w, results):
        acq += wi * r[1]
        ucb += wi * (r[2] + 2.0 * r[3])
    if not np.all(np.isfinite(acq)) or float(acq.max()) <= 1e-300:
        return _tiebreak(ucb, rng)
    return _tiebreak(acq, rng)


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
Current policy: mean dev score 0.9556 over 12 tasks x 3 starts. Policy failures: 0 episodes. CPU/decision mean 0.013s, max 0.027s.
Branch history: G1 promoted; G2 promoted; G3 rejected; G4 rejected
Previous attempts in this line of work (what was tried, in the proposer's own words):
  G2 promoted (dev 0.9556): Failure: G1 places its GP in min-max scaled feature space, so EI exploration follows geometric volume rather than where candidate rows lie. In the D08 trace, most candidates (and every non-floor score) sit at a point mass of feature 2 near 0. Even so, 8 of 25 trials went to the sparsely populated range 0.27–0.95 of that feature and all returned the floor value, and the averaged incumbent stayed at
  G3 rejected (dev 0.9552): Failure: stalls on plateaus. In the D03 trace, the warm start has floor scores at high values of one feature and tied plateau scores at lower values. Trials 1-11 all returned the plateau value. Each one kept that feature in 0.54-0.75, next to the plateau points, while the other columns varied freely. The first lower pick (trial 12) improved, and later improvements stayed low.

A zero-mean stationa
  G4 rejected (dev 0.9560): Failure: wasted trials that change only uninformative columns. In the D03 trace, trials 1-11 held the influential feature 4 inside its already-measured plateau interval (0.54-0.75). They pushed the other columns to 0 or 1, and every trial returned the plateau value. In the D02 trace, 5 trials returned the floor. All 5 had feature 2 >= 0.57, and feature 1 alternated between extremes. The full ARD k
Previous attempt: rejected. valid but did not beat the current policy on held-out selection tasks
  Its dev score was 0.9560; policy failures 0.

Per task (alias | n configs | d features | mean score | incumbent after trials 1,3,5,10,15,20,25,... averaged over starts | failures):
D01 | n=296 | d=3 | 0.985 | 0.835 0.944 0.982 1.000 1.000 1.000 1.000 | 0
D02 | n=9874 | d=8 | 0.834 | 0.769 0.801 0.829 0.833 0.843 0.843 0.856 | 0
D03 | n=5971 | d=6 | 0.891 | 0.695 0.752 0.770 0.770 0.996 1.000 1.000 | 0
D04 | n=970 | d=6 | 0.965 | 0.910 0.910 0.910 0.951 1.000 1.000 1.000 | 0
D05 | n=99 | d=2 | 0.947 | 0.123 0.947 1.000 1.000 1.000 1.000 1.000 | 0
D06 | n=112 | d=8 | 0.999 | 0.981 1.000 1.000 1.000 1.000 1.000 1.000 | 0
D07 | n=8793 | d=10 | 0.940 | 0.800 0.844 0.847 0.960 0.967 0.983 0.990 | 0
D08 | n=483 | d=2 | 1.000 | 1.000 1.000 1.000 1.000 1.000 1.000 1.000 | 0
D09 | n=2618 | d=18 | 0.994 | 0.982 0.988 0.992 0.995 0.996 0.996 0.996 | 0
D10 | n=1979 | d=10 | 0.997 | 0.985 0.991 0.995 0.999 0.999 0.999 0.999 | 0
D11 | n=200 | d=9 | 0.921 | 0.881 0.905 0.917 0.929 0.929 0.929 0.929 | 0
D12 | n=672 | d=9 | 0.993 | 0.964 0.981 0.983 0.996 0.997 0.997 0.999 | 0

Failures of the current policy (first 3):
  none

Example traces (first start of the two lowest-scoring dev tasks). Each step: trial, chosen config (first 6 features), recorded score.
D02 (score 0.873; best possible normalized 1.000):
  init 1: x=[0.05, 0.25, 0.00, 0.00, 1.00, 1.00] y=0.731 (norm 0.486)
  init 2: x=[0.23, 0.39, 0.00, 0.00, 1.00, 1.00] y=0.753 (norm 0.792)
  init 3: x=[0.46, 0.00, 1.00, 0.80, 0.00, 0.00] y=0.71 (norm 0.194)
  init 4: x=[0.38, 0.00, 1.00, 0.40, 0.00, 0.00] y=0.734 (norm 0.528)
  init 5: x=[0.57, 0.00, 1.00, 1.00, 0.00, 0.00] y=0.709 (norm 0.181)
  trial 1: x=[0.36, 0.57, 0.00, 0.00, 1.00, 1.00] y=0.702 (norm 0.083)
  trial 2: x=[1.00, 0.36, 0.00, 0.00, 1.00, 1.00] y=0.75 (norm 0.750)
  trial 3: x=[0.02, 0.37, 0.00, 0.00, 1.00, 1.00] y=0.749 (norm 0.736)
  trial 4: x=[0.48, 0.39, 0.00, 0.00, 1.00, 1.00] y=0.759 (norm 0.875)
  trial 5: x=[0.52, 0.36, 0.00, 0.00, 1.00, 1.00] y=0.757 (norm 0.847)
  trial 6: x=[0.61, 0.41, 0.00, 0.00, 1.00, 1.00] y=0.754 (norm 0.806)
  trial 7: x=[0.98, 1.00, 0.00, 0.00, 1.00, 1.00] y=0.7 (norm 0.056)
  trial 8: x=[0.00, 0.00, 1.00, 0.00, 1.00, 0.00] y=0.746 (norm 0.694)
  trial 9: x=[0.93, 0.15, 0.00, 0.00, 1.00, 1.00] y=0.751 (norm 0.764)
  trial 10: x=[1.00, 0.00, 1.00, 0.00, 1.00, 0.00] y=0.744 (norm 0.667)
  trial 11: x=[0.01, 0.98, 0.00, 0.00, 1.00, 1.00] y=0.7 (norm 0.056)
  trial 12: x=[0.62, 0.29, 0.00, 0.00, 1.00, 1.00] y=0.76 (norm 0.889)
  trial 13: x=[0.58, 0.25, 0.00, 0.00, 1.00, 1.00] y=0.753 (norm 0.792)
  trial 14: x=[0.00, 0.00, 1.00, 0.00, 1.00, 0.00] y=0.712 (norm 0.222)
  trial 15: x=[1.00, 0.00, 1.00, 0.00, 1.00, 0.00] y=0.733 (norm 0.514)
  trial 16: x=[0.72, 0.31, 0.00, 0.00, 1.00, 1.00] y=0.755 (norm 0.819)
  trial 17: x=[1.00, 0.64, 0.00, 0.00, 1.00, 1.00] y=0.701 (norm 0.069)
  trial 18: x=[0.00, 0.00, 1.00, 1.00, 0.00, 0.00] y=0.702 (norm 0.083)
  trial 19: x=[0.49, 0.00, 1.00, 0.00, 1.00, 0.00] y=0.747 (norm 0.708)
  trial 20: x=[0.45, 0.15, 0.00, 0.00, 1.00, 1.00] y=0.744 (norm 0.667)
  trial 21: x=[1.00, 0.27, 0.00, 0.00, 1.00, 1.00] y=0.74 (norm 0.611)
  trial 22: x=[0.48, 0.33, 0.00, 0.00, 1.00, 1.00] y=0.756 (norm 0.833)
  trial 23: x=[1.00, 0.00, 1.00, 1.00, 0.00, 0.00] y=0.725 (norm 0.403)
  trial 24: x=[0.00, 0.70, 0.00, 0.00, 1.00, 1.00] y=0.702 (norm 0.083)
  trial 25: x=[0.47, 0.32, 0.00, 0.00, 1.00, 1.00] y=0.745 (norm 0.681)
D03 (score 0.848; best possible normalized 1.000):
  init 1: x=[0.08, 0.00, 0.15, 0.96, 0.76, 0.00] y=0.5755 (norm 0.000)
  init 2: x=[0.08, 0.00, 0.61, 0.70, 0.52, 0.00] y=0.7574 (norm 0.660)
  init 3: x=[1.00, 0.00, 0.83, 0.75, 0.07, 0.00] y=0.7574 (norm 0.660)
  init 4: x=[0.17, 0.00, 0.98, 0.94, 0.17, 0.00] y=0.5755 (norm 0.000)
  init 5: x=[0.13, 0.00, 0.90, 0.95, 0.28, 0.00] y=0.5755 (norm 0.000)
  trial 1: x=[0.87, 0.00, 0.32, 0.61, 0.10, 0.00] y=0.7574 (norm 0.660)
  trial 2: x=[1.00, 0.00, 0.98, 0.66, 0.86, 0.00] y=0.7574 (norm 0.660)
  trial 3: x=[0.70, 0.00, 0.90, 0.63, 0.00, 1.00] y=0.7574 (norm 0.660)
  trial 4: x=[0.00, 1.00, 0.92, 0.58, 0.72, 0.00] y=0.7574 (norm 0.660)
  trial 5: x=[0.48, 0.00, 0.98, 0.54, 0.03, 0.00] y=0.7574 (norm 0.660)
  trial 6: x=[0.00, 1.00, 0.53, 0.72, 0.00, 1.00] y=0.7574 (norm 0.660)
  trial 7: x=[0.00, 1.00, 0.07, 0.67, 0.17, 0.00] y=0.7574 (norm 0.660)
  trial 8: x=[0.00, 1.00, 0.88, 0.72, 0.28, 0.00] y=0.7574 (norm 0.660)
  trial 9: x=[0.97, 0.00, 0.24, 0.72, 0.00, 1.00] y=0.7574 (norm 0.660)
  trial 10: x=[0.83, 0.00, 0.88, 0.70, 0.10, 0.00] y=0.7574 (norm 0.660)
  trial 11: x=[0.17, 0.00, 0.00, 0.56, 0.00, 1.00] y=0.7574 (norm 0.660)
  trial 12: x=[0.20, 0.00, 0.17, 0.26, 0.86, 0.00] y=0.8357 (norm 0.944)
  trial 13: x=[0.28, 0.00, 0.44, 0.20, 0.97, 0.00] y=0.8511 (norm 1.000)
  trial 14: x=[0.45, 0.00, 0.88, 0.17, 1.00, 0.00] y=0.8442 (norm 0.975)
  trial 15: x=[0.55, 0.00, 0.22, 0.21, 0.00, 1.00] y=0.8481 (norm 0.989)
  trial 16: x=[0.82, 0.00, 0.51, 0.26, 0.55, 0.00] y=0.8314 (norm 0.929)
  trial 17: x=[0.52, 0.00, 0.20, 0.39, 0.76, 0.00] y=0.804 (norm 0.829)
  trial 18: x=[0.08, 0.00, 0.73, 0.34, 0.48, 0.00] y=0.8166 (norm 0.875)
  trial 19: x=[0.92, 0.00, 1.00, 0.22, 0.17, 0.00] y=0.7781 (norm 0.735)
  trial 20: x=[0.93, 0.00, 0.80, 0.44, 0.97, 0.00] y=0.7966 (norm 0.802)
  trial 21: x=[0.27, 0.00, 0.42, 0.36, 0.07, 0.00] y=0.7574 (norm 0.660)
  trial 22: x=[0.65, 0.00, 0.14, 0.27, 0.93, 0.00] y=0.833 (norm 0.934)
  trial 23: x=[0.95, 0.00, 0.00, 1.00, 0.00, 1.00] y=0.5755 (norm 0.000)
  trial 24: x=[0.00, 1.00, 0.15, 1.00, 0.97, 0.00] y=0.5755 (norm 0.000)
  trial 25: x=[0.28, 0.00, 0.07, 0.53, 1.00, 0.00] y=0.7574 (norm 0.660)
