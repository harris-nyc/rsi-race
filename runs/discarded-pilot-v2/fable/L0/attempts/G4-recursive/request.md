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
# Research strategy (G2)

Goal of each revision: raise the average anytime score on unseen tasks, not on the traces you were shown.

0. Validity first.
   - A proposal that breaks a format rule scores nothing; one was lost only because this file exceeded its length limit. Keep it under 2500 characters and every block well inside its limit.
   - With no tools you cannot run code: write short, plain array code you can trace by hand, check every shape, and wrap the decision in a try/except that falls back to a simpler valid choice.

1. Diagnose before editing.
   - Find where the policy loses ground: early trials, late stalls, or task shapes (many vs few configurations or dimensions, flat vs peaked scores).
   - Read traces for mechanisms: repeated picks beside tried points, runs of identical scores (plateaus, all-equal warm starts), tiny score ranges, picks piling up on the boundary.
   - Fix failures (crashes, timeouts, invalid indices) before weak choices.
   - Look at per-task scores; helping a few tasks a lot while hurting many a little is usually overfit.

2. One hypothesis, one coherent change.
   - State the mechanism: why should it find good configurations earlier?
   - The policy is now model-based (a surrogate with uncertainty plus an improvement-based acquisition). Do not replace it wholesale unless the evidence shows it lost to the simpler policy before it. Refine the weakest component the traces point to: score transform, smoothness and noise priors, per-dimension relevance, first picks when all scores are equal, boundary over-sampling, too much exploration late in the budget.
   - Any task that got worse than under the previous policy names the component to fix.
   - Do not tune constants to the shown tasks; justify each by scale or dimension arguments.

3. Respect the budget. Keep cost linear in pending rows and far below the CPU limit for the largest pending set. Stay deterministic given the seed.

4. Make a checkable prediction: which task shapes or trial ranges improve, by how much, and what result would show the idea was wrong. If the previous prediction failed, explain why first.

5. Keep a record. Name the mechanism and the single change in the rationale so later revisions do not repeat a rejected idea. A revision that was not promoted is evidence against its mechanism or its size.

6. Change these instructions only where the evidence shows the process failed. Keep them general, short and free of task-specific facts.

=== CURRENT POLICY (policy.py) ===
"""Generation 2 search policy: Gaussian-process surrogate with expected improvement.

Replaces the 1-nearest-neighbour greedy rule, which had no notion of uncertainty and so
stalled on plateaus, ties and all-equal warm starts.

  * Scores: the tail below the median is log-compressed (so failed runs do not dominate the
    fit), then scores are standardized.
  * Surrogate: constant-mean Matern-5/2 Gaussian process. Mean and variance are profiled out
    (restricted likelihood). A shared lengthscale and a nugget are chosen on a small grid with
    a weak prior centred on a dimension-scaled lengthscale. A penalized coordinate search then
    lengthens or shortens individual dimensions (relevance of each feature).
  * Acquisition: expected improvement over the best observed score.
  * All observed scores equal: pick the untried configuration farthest from every tried one.
  * Any exception falls back to the old nearest-neighbour rule, then to a valid index.

Constants are set from scale and dimension arguments, not tuned on the development tasks:
  LS_GRID     shared lengthscale as a multiple of sqrt(d); 0.5*sqrt(d) puts two random points
              of the unit cube at a scaled distance of about 0.8 in any dimension
  NUGGETS     noise-to-signal ratios from near-interpolation to clearly noisy
  SD_*        prior widths in natural-log units (one e-fold)
  MAX_CAND    cap on pending rows scored per decision, to keep CPU bounded
"""
import math

import numpy as np
from scipy.linalg import solve_triangular
from scipy.special import ndtr

SQRT5 = math.sqrt(5.0)
SQRT2PI = math.sqrt(2.0 * math.pi)
LN2 = math.log(2.0)

LS_GRID = (0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5, 2.5)
LS_CENTER = 0.5
NUGGETS = (1e-6, 1e-4, 1e-3, 1e-2, 1e-1)
SD_GLOBAL = 1.0
SD_ARD = 1.0
ARD_MAX_STEP = 3          # each dimension may move by at most a factor 2**3 either way
ARD_MAX_FITS = 160
MAX_CAND = 40000


def _sqdist(A, B):
    d2 = (A * A).sum(1)[:, None] + (B * B).sum(1)[None, :] - 2.0 * (A @ B.T)
    return np.maximum(d2, 0.0)


def _matern52(sq):
    a = SQRT5 * np.sqrt(sq)
    return (1.0 + a + (5.0 / 3.0) * sq) * np.exp(-a)


def _transform(y):
    """Monotone, outlier-robust standardization. Returns None if the scores are constant."""
    top = float(y.max())
    bot = float(y.min())
    if not (top - bot > 1e-12 * (abs(top) + abs(bot))):
        return None
    med = float(np.median(y))
    s = top - med
    if s <= 1e-9 * (top - bot):
        s = med - bot
    t = y.astype(float).copy()
    low = y < med
    if low.any():
        t[low] = med - s * np.log1p((med - y[low]) / s)
    sd = float(t.std())
    if not (sd > 0.0) or not math.isfinite(sd):
        return None
    return (t - t.mean()) / sd


def _fit(S, g, y):
    """Fit for scaled squared distances S (k, k), nugget g, standardized y. None on failure."""
    try:
        k = y.shape[0]
        K = _matern52(np.maximum(S, 0.0))
        K[np.diag_indices(k)] = 1.0 + g
        L = np.linalg.cholesky(K)
        A = solve_triangular(L, np.column_stack((y, np.ones(k))), lower=True)
        ay = A[:, 0]
        a1 = A[:, 1]
        s11 = float(a1 @ a1)
        mu = float(a1 @ ay) / s11
        res = ay - mu * a1
        sig2 = max(float(res @ res) / max(k - 1, 1), 1e-10)
        ll = (-0.5 * (k - 1) * math.log(sig2)
              - float(np.log(np.diag(L)).sum())
              - 0.5 * math.log(s11))
        if not math.isfinite(ll):
            return None
        return ll, L, mu, sig2, res, a1, s11
    except Exception:
        return None


def _maximin(Xc, Xo, rng):
    d2 = _sqdist(Xc, Xo).min(1)
    return int(np.argmax(d2 + 1e-12 * rng.random(d2.shape[0])))


def _ei_pick(Xo, yt, Xc, rng):
    k, d = Xo.shape
    diff = Xo[:, None, :] - Xo[None, :, :]
    D = np.ascontiguousarray(np.transpose(diff * diff, (2, 0, 1)))    # (d, k, k)
    Dsum = D.sum(0)
    rootd = math.sqrt(d)

    # 1) shared lengthscale and nugget on a grid
    best = None
    for c in LS_GRID:
        ell = c * rootd
        S = Dsum / (ell * ell)
        pen = 0.5 * (math.log(c / LS_CENTER) / SD_GLOBAL) ** 2
        for g in NUGGETS:
            f = _fit(S, g, yt)
            if f is None:
                continue
            sc = f[0] - pen
            if best is None or sc > best[0]:
                best = (sc, f, ell, g, pen)
    if best is None:
        raise RuntimeError("no valid surrogate fit")
    cur, fit, l0, g, pen_g = best

    # 2) per-dimension relevance: penalized coordinate search in factor-of-2 steps
    logm = np.zeros(d)
    if d >= 2:
        w = np.full(d, 1.0 / (l0 * l0))
        S = Dsum / (l0 * l0)
        cpen = 0.5 * (LN2 / SD_ARD) ** 2
        fits = 0
        for _sweep in range(2):
            changed = False
            for j in range(d):
                for step in (1.0, -1.0):
                    moved = False
                    while abs(logm[j] + step) <= ARD_MAX_STEP and fits < ARD_MAX_FITS:
                        nl = float(logm[j] + step)
                        w_new = 1.0 / (l0 * 2.0 ** nl) ** 2
                        S_new = S + (w_new - w[j]) * D[j]
                        f_new = _fit(S_new, g, yt)
                        fits += 1
                        if f_new is None:
                            break
                        pen = pen_g + cpen * (float(logm @ logm) - float(logm[j]) ** 2 + nl * nl)
                        sc = f_new[0] - pen
                        if sc > cur + 1e-6:
                            S = S_new
                            w[j] = w_new
                            logm[j] = nl
                            cur = sc
                            fit = f_new
                            moved = True
                            changed = True
                        else:
                            break
                    if moved:
                        break
            if not changed:
                break
        # 3) re-pick the nugget for the final lengthscales
        pen_all = pen_g + cpen * float(logm @ logm)
        for g2 in NUGGETS:
            if g2 == g:
                continue
            f2 = _fit(S, g2, yt)
            if f2 is not None and f2[0] - pen_all > cur + 1e-6:
                cur = f2[0] - pen_all
                fit = f2

    # 4) posterior on the candidates and expected improvement
    ls = l0 * np.power(2.0, logm)
    _, L, mu, sig2, res, a1, s11 = fit
    Ks = _matern52(_sqdist(Xc / ls, Xo / ls))             # (m, k)
    V = solve_triangular(L, Ks.T, lower=True)              # (k, m)
    mean = mu + V.T @ res
    u = 1.0 - V.T @ a1
    var = 1.0 - (V * V).sum(0) + u * u / s11
    sd = np.sqrt(sig2 * np.maximum(var, 1e-12))
    best_y = float(yt.max())
    z = (mean - best_y) / sd
    ei = sd * (z * ndtr(z) + np.exp(-0.5 * z * z) / SQRT2PI)
    ei = np.where(np.isfinite(ei), ei, 0.0)
    top = float(ei.max())
    if top > 1e-14:
        score = ei + 1e-9 * top * rng.random(ei.shape[0])
    else:
        score = mean + sd
        score = np.where(np.isfinite(score), score, -np.inf)
        score = score + 1e-12 * rng.random(score.shape[0])
    return int(np.argmax(score))


def _gp_suggest(Xo, y, Xp, seed):
    rng = np.random.default_rng(seed)
    m = Xp.shape[0]
    if m <= 1:
        return 0
    fin = np.isfinite(y)
    if not fin.any():
        y = np.zeros_like(y)
    elif not fin.all():
        y = np.where(fin, y, y[fin].min())

    cand = None
    Xc = Xp
    if m > MAX_CAND:
        cand = np.sort(rng.choice(m, size=MAX_CAND, replace=False))
        Xc = Xp[cand]
    Xc = np.nan_to_num(Xc, nan=0.5, posinf=1.0, neginf=0.0)
    Xo = np.nan_to_num(Xo, nan=0.5, posinf=1.0, neginf=0.0)

    lo = np.minimum(Xc.min(0), Xo.min(0))
    hi = np.maximum(Xc.max(0), Xo.max(0))
    keep = (hi - lo) > 1e-9
    if not keep.any():
        pick = int(rng.integers(Xc.shape[0]))
    else:
        Xc = Xc[:, keep]
        Xo = Xo[:, keep]
        yt = _transform(y)
        if yt is None:
            pick = _maximin(Xc, Xo, rng)
        else:
            pick = _ei_pick(Xo, yt, Xc, rng)
    if cand is not None:
        return int(cand[pick])
    return int(pick)


def _nn_fallback(Xo, y, Xp, seed):
    rng = np.random.default_rng(seed)
    yy = np.where(np.isfinite(y), y, -1e300)
    pred = yy[np.argmin(_sqdist(Xp, Xo), axis=1)]
    pred = pred + 1e-12 * rng.random(pred.shape[0])
    return int(np.argmax(pred))


def suggest(X_observed, y_observed, X_pending, seed):
    m = len(X_pending)
    try:
        Xp = np.atleast_2d(np.asarray(X_pending, dtype=float))
        Xo = np.atleast_2d(np.asarray(X_observed, dtype=float))
        y = np.asarray(y_observed, dtype=float).ravel()
        m = Xp.shape[0]
    except Exception:
        return int(seed) % max(int(m), 1)
    try:
        idx = int(_gp_suggest(Xo, y, Xp, seed))
        if 0 <= idx < m:
            return idx
    except Exception:
        pass
    try:
        idx = int(_nn_fallback(Xo, y, Xp, seed))
        if 0 <= idx < m:
            return idx
    except Exception:
        pass
    return int(seed) % max(int(m), 1)

DEVELOPMENT EVIDENCE (dev tasks only; these tasks are never used for selection or test)
Current policy: mean dev score 0.9462 over 12 tasks x 3 starts. Policy failures: 0 episodes. CPU/decision mean 0.003s, max 0.008s.
Branch history: G1 invalid; G2 promoted; G3 rejected
Previous attempts in this line of work (what was tried, in the proposer's own words):
  G1 invalid (dev n/a): (no proposal)
  G2 promoted (dev 0.9462): Failure: the 1-nearest-neighbour greedy rule has no uncertainty. Every untried point is predicted as its nearest tried score, so on a plateau it keeps drawing points beside tied incumbents and never leaves (lowest dev task: incumbent frozen at 0.660 through trial 15, mean 0.692). When all five warm-start scores are equal, every candidate ties and the pick is random (second-lowest task: 0.35 after 
  G3 rejected (dev 0.9352): Failure: on the lowest dev task (D11) the incumbent stayed frozen at 0.821 through trial 20, while 18 of the 25 trials in the shown start returned one exact score (0.7136) that was already below the incumbent. Pushing the trace through the policy's transform puts the plateau at 0, the incumbent at +1 and the mixed region around the incumbent below 0 on average. A stationary GP gives the flat plate
Previous attempt: rejected. valid but did not beat the current policy on held-out selection tasks
  Its dev score was 0.9352; policy failures 0.

Per task (alias | n configs | d features | mean score | incumbent after trials 1,3,5,10,15,20,25,... averaged over starts | failures):
D01 | n=296 | d=3 | 0.982 | 0.833 0.920 0.967 1.000 1.000 1.000 1.000 | 0
D02 | n=9874 | d=8 | 0.845 | 0.778 0.778 0.778 0.852 0.856 0.866 0.894 | 0
D03 | n=5971 | d=6 | 0.971 | 0.755 0.832 0.974 0.996 1.000 1.000 1.000 | 0
D04 | n=970 | d=6 | 0.990 | 0.928 0.955 0.986 1.000 1.000 1.000 1.000 | 0
D05 | n=99 | d=2 | 0.935 | 0.333 0.719 1.000 1.000 1.000 1.000 1.000 | 0
D06 | n=112 | d=8 | 0.999 | 0.972 1.000 1.000 1.000 1.000 1.000 1.000 | 0
D07 | n=8793 | d=10 | 0.978 | 0.814 0.970 0.970 0.982 0.990 0.990 0.996 | 0
D08 | n=483 | d=2 | 0.853 | 0.667 0.667 0.667 0.667 1.000 1.000 1.000 | 0
D09 | n=2618 | d=18 | 0.994 | 0.982 0.989 0.993 0.994 0.996 0.996 0.998 | 0
D10 | n=1979 | d=10 | 0.990 | 0.982 0.984 0.984 0.991 0.992 0.994 0.996 | 0
D11 | n=200 | d=9 | 0.824 | 0.821 0.821 0.821 0.821 0.821 0.821 0.845 | 0
D12 | n=672 | d=9 | 0.992 | 0.968 0.975 0.987 0.996 0.997 0.997 0.999 | 0

Failures of the current policy (first 3):
  none

Example traces (first start of the two lowest-scoring dev tasks). Each step: trial, chosen config (first 6 features), recorded score.
D11 (score 0.821; best possible normalized 1.000):
  init 1: x=[0.32, 0.00, 0.00, 0.28, 0.13, 1.00] y=0.705 (norm 0.571)
  init 2: x=[0.85, 0.00, 0.00, 0.37, 0.81, 1.00] y=0.7084 (norm 0.643)
  init 3: x=[0.74, 0.00, 0.01, 0.35, 0.10, 0.00] y=0.7153 (norm 0.786)
  init 4: x=[0.20, 0.00, 0.00, 0.23, 0.86, 1.00] y=0.717 (norm 0.821)
  init 5: x=[0.62, 0.00, 0.01, 0.10, 0.88, 1.00] y=0.6775 (norm 0.000)
  trial 1: x=[0.12, 0.00, 0.00, 0.59, 0.08, 0.00] y=0.7136 (norm 0.750)
  trial 2: x=[0.14, 0.00, 0.00, 0.06, 0.99, 0.00] y=0.6998 (norm 0.464)
  trial 3: x=[0.01, 0.00, 0.00, 0.59, 0.24, 0.00] y=0.7136 (norm 0.750)
  trial 4: x=[0.00, 1.00, 0.00, 0.34, 0.20, 1.00] y=0.7101 (norm 0.679)
  trial 5: x=[0.79, 0.00, 0.00, 0.58, 0.23, 0.00] y=0.7136 (norm 0.750)
  trial 6: x=[0.14, 0.00, 0.00, 0.10, 0.93, 1.00] y=0.6913 (norm 0.286)
  trial 7: x=[0.73, 0.00, 0.00, 0.59, 0.12, 0.00] y=0.7136 (norm 0.750)
  trial 8: x=[0.89, 0.00, 0.00, 0.57, 0.71, 0.00] y=0.7136 (norm 0.750)
  trial 9: x=[0.83, 0.00, 0.00, 0.06, 0.01, 0.00] y=0.6998 (norm 0.464)
  trial 10: x=[0.49, 0.00, 0.00, 0.59, 0.30, 1.00] y=0.7136 (norm 0.750)
  trial 11: x=[0.09, 0.00, 0.00, 0.59, 0.71, 0.00] y=0.7136 (norm 0.750)
  trial 12: x=[0.85, 0.00, 0.00, 0.56, 0.81, 0.00] y=0.7136 (norm 0.750)
  trial 13: x=[0.60, 0.00, 0.00, 0.56, 1.00, 1.00] y=0.7136 (norm 0.750)
  trial 14: x=[0.06, 0.00, 0.01, 0.52, 0.99, 1.00] y=0.693 (norm 0.321)
  trial 15: x=[0.67, 0.00, 0.00, 0.57, 0.14, 0.00] y=0.7136 (norm 0.750)
  trial 16: x=[0.90, 0.00, 0.00, 0.57, 0.56, 0.00] y=0.7136 (norm 0.750)
  trial 17: x=[0.26, 0.00, 0.00, 0.54, 0.01, 0.00] y=0.7136 (norm 0.750)
  trial 18: x=[0.90, 0.00, 0.01, 0.45, 0.08, 1.00] y=0.7136 (norm 0.750)
  trial 19: x=[0.90, 0.00, 0.00, 0.42, 0.08, 1.00] y=0.7136 (norm 0.750)
  trial 20: x=[0.88, 0.00, 0.00, 0.52, 0.04, 1.00] y=0.7136 (norm 0.750)
  trial 21: x=[0.93, 0.00, 0.00, 0.53, 0.78, 0.00] y=0.7136 (norm 0.750)
  trial 22: x=[0.24, 0.00, 0.00, 0.41, 0.01, 0.00] y=0.7136 (norm 0.750)
  trial 23: x=[0.09, 0.00, 0.00, 0.53, 0.24, 0.00] y=0.7136 (norm 0.750)
  trial 24: x=[0.82, 0.00, 0.00, 0.50, 0.95, 0.00] y=0.7033 (norm 0.536)
  trial 25: x=[0.57, 0.00, 0.00, 0.37, 0.02, 1.00] y=0.7136 (norm 0.750)
D02 (score 0.811; best possible normalized 1.000):
  init 1: x=[0.05, 0.25, 0.00, 0.00, 1.00, 1.00] y=0.731 (norm 0.486)
  init 2: x=[0.23, 0.39, 0.00, 0.00, 1.00, 1.00] y=0.753 (norm 0.792)
  init 3: x=[0.46, 0.00, 1.00, 0.80, 0.00, 0.00] y=0.71 (norm 0.194)
  init 4: x=[0.38, 0.00, 1.00, 0.40, 0.00, 0.00] y=0.734 (norm 0.528)
  init 5: x=[0.57, 0.00, 1.00, 1.00, 0.00, 0.00] y=0.709 (norm 0.181)
  trial 1: x=[1.00, 0.99, 0.00, 0.00, 1.00, 1.00] y=0.7 (norm 0.056)
  trial 2: x=[0.36, 0.52, 0.00, 0.00, 1.00, 1.00] y=0.714 (norm 0.250)
  trial 3: x=[0.00, 0.00, 1.00, 0.00, 1.00, 0.00] y=0.746 (norm 0.694)
  trial 4: x=[0.00, 0.00, 1.00, 0.00, 1.00, 0.00] y=0.712 (norm 0.222)
  trial 5: x=[1.00, 0.00, 1.00, 0.00, 1.00, 0.00] y=0.744 (norm 0.667)
  trial 6: x=[0.00, 0.00, 1.00, 0.00, 1.00, 0.00] y=0.746 (norm 0.694)
  trial 7: x=[0.16, 0.37, 0.00, 0.00, 1.00, 1.00] y=0.75 (norm 0.750)
  trial 8: x=[0.35, 0.37, 0.00, 0.00, 1.00, 1.00] y=0.75 (norm 0.750)
  trial 9: x=[0.02, 0.40, 0.00, 0.00, 1.00, 1.00] y=0.752 (norm 0.778)
  trial 10: x=[0.51, 0.41, 0.00, 0.00, 1.00, 1.00] y=0.752 (norm 0.778)
  trial 11: x=[0.28, 0.40, 0.00, 0.00, 1.00, 1.00] y=0.754 (norm 0.806)
  trial 12: x=[0.24, 0.41, 0.00, 0.00, 1.00, 1.00] y=0.752 (norm 0.778)
  trial 13: x=[0.36, 0.40, 0.00, 0.00, 1.00, 1.00] y=0.753 (norm 0.792)
  trial 14: x=[0.72, 0.41, 0.00, 0.00, 1.00, 1.00] y=0.748 (norm 0.722)
  trial 15: x=[0.46, 0.00, 1.00, 0.00, 1.00, 0.00] y=0.748 (norm 0.722)
  trial 16: x=[0.21, 0.40, 0.00, 0.00, 1.00, 1.00] y=0.754 (norm 0.806)
  trial 17: x=[0.42, 0.33, 0.00, 0.00, 1.00, 1.00] y=0.748 (norm 0.722)
  trial 18: x=[0.19, 0.40, 0.00, 0.00, 1.00, 1.00] y=0.756 (norm 0.833)
  trial 19: x=[1.00, 0.29, 0.00, 0.00, 1.00, 1.00] y=0.745 (norm 0.681)
  trial 20: x=[0.01, 0.76, 0.00, 0.00, 1.00, 1.00] y=0.702 (norm 0.083)
  trial 21: x=[0.93, 0.15, 0.00, 0.00, 1.00, 1.00] y=0.751 (norm 0.764)
  trial 22: x=[1.00, 0.20, 0.00, 0.00, 1.00, 1.00] y=0.757 (norm 0.847)
  trial 23: x=[0.12, 0.40, 0.00, 0.00, 1.00, 1.00] y=0.755 (norm 0.819)
  trial 24: x=[0.95, 0.21, 0.00, 0.00, 1.00, 1.00] y=0.752 (norm 0.778)
  trial 25: x=[0.98, 0.18, 0.00, 0.00, 1.00, 1.00] y=0.757 (norm 0.847)
