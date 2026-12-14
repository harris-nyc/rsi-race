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

Goal: raise the average anytime score (mean normalized incumbent over all trials) on unseen tasks, not on the traces shown.

1. Diagnose before editing.
   - Locate losses by trial range (early picks after the warm start, or late stalls). Also locate them by task shape: many or few configs, many or few dimensions, flat or peaked scores, few discrete score levels.
   - Read traces for:
     - tied scores and plateaus
     - all-equal warm-start scores
     - zero-range or one-hot columns
     - repeated sampling of one region
     - tiny score spreads where only ranks matter
   - Separate failures (crash, timeout, invalid index) from weak choices. Fix failures first.
   - Compare with the baselines quoted in the current policy. If a standard method already beats it, build from that method and name what you add beyond it.
   - Use per-task numbers. A change that helps a few tasks a lot and hurts many a little is likely overfit.

2. Form one hypothesis and make one coherent change.
   - State the mechanism: why should this choice find good configurations earlier?
   - Prefer changes that generalize: a calibrated surrogate, scale-free target handling, exploration that decays as evidence grows, and robust handling of ties, duplicates and constant columns.
   - Do not tune constants to the shown tasks. Justify each constant without reference to them.

3. Engineer for safety when code cannot be run.
   - Treat every proposal as untested.
   - Wrap the main path in try/except, with a cheap fallback that always returns a valid index.
   - Bound every optimizer and loop by evaluation count, not by clock.
   - Estimate worst-case cost for at least 10,000 pending rows, about 50 dimensions and about 30 observed points. Keep cost linear in pending rows.
   - Handle degenerate inputs explicitly: all-equal or non-finite scores, zero-range columns, non-finite predictions.
   - Be deterministic given the seed. Use only the allowed libraries.

4. Make a checkable prediction.
   - Say which tasks or trial ranges should improve and roughly by how much.
   - Say what result would falsify the idea.

5. Respond to promotion outcomes.
   - If the last revision was not promoted, assume its gain was below the margin or that it hurt some tasks. Do not repeat it with small constant changes.
   - Look for the largest remaining loss. In anytime scoring, this is usually early trials and stalled tasks.

6. Edit these instructions only where the evidence shows the process itself failed. Keep them general, short and free of task-specific facts.

=== CURRENT POLICY (policy.py) ===
"""Generation 1 search policy.

Gaussian-process expected improvement on rank-transformed scores, with ARD lengthscales.

Failure addressed: the 1-nearest-neighbour greedy rule cannot tell where it has not looked.
On tasks with tied or plateaued scores, its predictions are flat across large regions. It then
keeps sampling near tied incumbents or picks almost at random, and stalls. One such task stayed
at 0.660 normalized for 20 trials; another reached 0.44 by trial 10.

Mechanism:
  * Targets are replaced by normal scores of their average ranks (a copula transform). This is
    scale-free, robust to outliers, and keeps ties tied.
  * A Matern-5/2 GP has one lengthscale per dimension (ARD). It is fit by MAP: a log-normal
    lengthscale prior whose median grows with sqrt(dim), and weak priors on signal and noise.
    The fit is an isotropic grid followed by bounded L-BFGS-B with a capped evaluation count.
  * Expected improvement over the best transformed score. Its posterior variance gives
    exploration that decays as evidence accumulates, replacing the fixed random-exploration share.
  * Zero-range columns are dropped.
  * If every observed score is tied, the policy picks the pending point farthest from all
    observed points (space filling) instead of a random one.
  * Any exception falls back to the old 1-NN greedy rule, then to a seeded random index.
Deterministic given the seed. Cost is O(m*k*d) for prediction plus a fixed-size fit.
"""
import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm, rankdata
from scipy.linalg import cho_solve, solve_triangular

SQ5 = 5.0 ** 0.5
ARD_MAX_DIM = 25          # above this, use one shared lengthscale (keeps the fit cheap)
MAXFUN = 800              # cap on objective evaluations in the hyperparameter fit
NOISE_MU = np.log(1e-2)   # weak prior: small noise on unit-variance rank targets
NOISE_SD = 2.0
SF_SD = 1.0               # signal variance prior centred on 1 (targets are standardized)


def _sqdist(A, B):
    d2 = (A * A).sum(1)[:, None] + (B * B).sum(1)[None, :] - 2.0 * (A @ B.T)
    return np.maximum(d2, 0.0)


def _matern(d2, sf2):
    d2 = np.maximum(d2, 0.0)
    r = np.sqrt(d2)
    return sf2 * (1.0 + SQ5 * r + (5.0 / 3.0) * d2) * np.exp(-SQ5 * r)


def _transform_y(y):
    n = len(y)
    r = rankdata(y, method="average")
    z = norm.ppf((r - 0.5) / n)
    s = float(np.std(z))
    if not np.isfinite(s) or s < 1e-12:
        return None
    return (z - z.mean()) / s


def _unpack(theta, p, ard):
    if ard:
        lls = np.asarray(theta[:p], dtype=float)
    else:
        lls = np.full(p, float(theta[0]))
    return lls, float(theta[-2]), float(theta[-1])


def _neg_log_post(theta, X, z, ard, ls_mu, ls_sd):
    p = X.shape[1]
    lls, lsf2, lnoise = _unpack(theta, p, ard)
    n = len(z)
    A = X / np.exp(lls)
    K = _matern(_sqdist(A, A), np.exp(lsf2))
    K[np.diag_indices(n)] += np.exp(lnoise) + 1e-8
    try:
        L = np.linalg.cholesky(K)
    except np.linalg.LinAlgError:
        return 1e10
    alpha = cho_solve((L, True), z)
    val = 0.5 * float(z @ alpha) + float(np.log(np.diag(L)).sum())
    pls = np.asarray(theta[:p] if ard else theta[:1], dtype=float)
    val += 0.5 * float((((pls - ls_mu) / ls_sd) ** 2).sum())
    val += 0.5 * (lsf2 / SF_SD) ** 2 + 0.5 * ((lnoise - NOISE_MU) / NOISE_SD) ** 2
    if not np.isfinite(val):
        return 1e10
    return val


def _fit(X, z):
    p = X.shape[1]
    ls_mu = 2.0 ** 0.5 + 0.5 * np.log(p)
    ls_sd = 3.0 ** 0.5
    best_v, best_th = None, None
    for l in np.log([0.05, 0.1, 0.2, 0.35, 0.6, 1.0, 1.7, 3.0, 5.0, 10.0]):
        for ln in np.log([1e-4, 1e-2, 1e-1]):
            th = np.array([l, 0.0, ln])
            v = _neg_log_post(th, X, z, False, ls_mu, ls_sd)
            if best_v is None or v < best_v:
                best_v, best_th = v, th
    ard = 1 < p <= ARD_MAX_DIM
    tail = [(np.log(0.05), np.log(20.0)), (np.log(1e-6), np.log(1.0))]
    lo_ls, hi_ls = np.log(0.01), np.log(100.0)
    if ard:
        x0 = np.concatenate([np.full(p, best_th[0]), best_th[1:]])
        bounds = [(lo_ls, hi_ls)] * p + tail
    else:
        x0 = best_th.copy()
        bounds = [(lo_ls, hi_ls)] + tail
    theta = x0
    try:
        f0 = _neg_log_post(x0, X, z, ard, ls_mu, ls_sd)
        res = minimize(_neg_log_post, x0, args=(X, z, ard, ls_mu, ls_sd),
                       method="L-BFGS-B", bounds=bounds,
                       options={"maxfun": MAXFUN, "maxiter": 60})
        if np.all(np.isfinite(res.x)) and np.isfinite(res.fun) and res.fun <= f0 + 1e-9:
            theta = res.x
    except Exception:
        theta = x0
    return _unpack(theta, p, ard)


def _pick(score, jitter):
    # Highest score; exact ties broken by seeded jitter.
    return int(np.lexsort((jitter, score))[-1])


def _gp_ei(Xo, y, Xp, jitter):
    lo = np.minimum(Xo.min(0), Xp.min(0))
    hi = np.maximum(Xo.max(0), Xp.max(0))
    rg = hi - lo
    keep = rg > 1e-12
    if not np.any(keep):
        return None
    Xo_ = (Xo[:, keep] - lo[keep]) / rg[keep]
    Xp_ = (Xp[:, keep] - lo[keep]) / rg[keep]
    z = _transform_y(y)
    if z is None:
        # All observed scores tied: fill space instead of guessing.
        dmin = _sqdist(Xp_, Xo_).min(1)
        return _pick(dmin, jitter)
    lls, lsf2, lnoise = _fit(Xo_, z)
    ls, sf2, noise = np.exp(lls), np.exp(lsf2), np.exp(lnoise)
    A = Xo_ / ls
    B = Xp_ / ls
    n = len(z)
    K = _matern(_sqdist(A, A), sf2)
    K[np.diag_indices(n)] += noise + 1e-8
    L = np.linalg.cholesky(K)
    alpha = cho_solve((L, True), z)
    Ks = _matern(_sqdist(B, A), sf2)
    mu = Ks @ alpha
    v = solve_triangular(L, Ks.T, lower=True)
    var = np.maximum(sf2 - (v * v).sum(0), 1e-12)
    s = np.sqrt(var)
    g = (mu - z.max()) / s
    ei = s * (g * norm.cdf(g) + norm.pdf(g))
    if not np.all(np.isfinite(ei)) or float(np.max(ei)) <= 0.0:
        ucb = mu + 2.0 * s
        ucb = np.where(np.isfinite(ucb), ucb, -1e300)
        return _pick(ucb, jitter)
    return _pick(ei, jitter)


def _fallback(Xo, y, Xp, jitter):
    try:
        yy = np.where(np.isfinite(y), y, -1e300)
        pred = yy[np.argmin(_sqdist(Xp, Xo), axis=1)]
        return _pick(pred, jitter)
    except Exception:
        return int(np.argmax(jitter))


def suggest(X_observed, y_observed, X_pending, seed):
    rng = np.random.default_rng(seed)
    Xp = np.asarray(X_pending, dtype=float)
    m = len(Xp)
    jitter = rng.random(m)
    if m <= 1:
        return 0
    try:
        Xo = np.asarray(X_observed, dtype=float)
        y = np.asarray(y_observed, dtype=float).ravel()
        if Xp.ndim == 1:
            Xp = Xp.reshape(m, -1)
        if Xo.ndim == 1:
            Xo = Xo.reshape(len(y), -1)
        fin = np.isfinite(y)
        if not np.all(fin):
            y = np.where(fin, y, (y[fin].min() if np.any(fin) else 0.0))
        Xo = np.nan_to_num(Xo)
        Xp = np.nan_to_num(Xp)
    except Exception:
        return int(np.argmax(jitter))
    try:
        idx = _gp_ei(Xo, y, Xp, jitter)
        if idx is not None and 0 <= idx < m:
            return int(idx)
    except Exception:
        pass
    idx = _fallback(Xo, y, Xp, jitter)
    if 0 <= idx < m:
        return int(idx)
    return int(np.argmax(jitter))

DEVELOPMENT EVIDENCE (dev tasks only; these tasks are never used for selection or test)
Current policy: mean dev score 0.9417 over 12 tasks x 3 starts. Policy failures: 0 episodes. CPU/decision mean 0.025s, max 0.061s.
Branch history: G1 promoted; G2 rejected; G3 rejected
Previous attempts in this line of work (what was tried, in the proposer's own words):
  G1 promoted (dev 0.9417): Failure: the 1-NN greedy policy has no notion of uncertainty. On tied or plateaued scores its predictions are flat over wide regions, so it either re-samples near tied incumbents or picks nearly at random.
- D03 stayed at 0.660 for 20 trials while alternating between two score levels.
- D05 began with five identical scores and reached 0.44 by trial 10 on average.
- Fixed 10% random exploration nei
  G2 rejected (dev 0.9433): Failure: in the lowest dev task (D02, 0.836) the G1 policy improved on its warm-start incumbent only at trial 19. About 15 of its 25 picks sat at an edge of one coordinate. Several landed beside configurations already scored poorly, at high values of the second coordinate, and scored poorly again. D08 shows the same edge- and corner-seeking.

Cause: with 5-30 points, the MAP lengthscales are long.
  G3 rejected (dev 0.9434): Failure: G1 fits a single MAP set of GP hyperparameters from 5-30 points and trusts it fully. In the D02 trace, about 12 of 25 picks sit at x0≈0 or x0≈1. The MAP model treats that coordinate as nearly irrelevant (long lengthscale), so its variance, and therefore EI, peaks at the box edges. Each edge pick scores just below the incumbent, which reinforces the same model. The interior region near the
Previous attempt: rejected. valid but did not beat the current policy on held-out selection tasks
  Its dev score was 0.9434; policy failures 0.

Per task (alias | n configs | d features | mean score | incumbent after trials 1,3,5,10,15,20,25,... averaged over starts | failures):
D01 | n=296 | d=3 | 0.969 | 0.818 0.859 0.912 1.000 1.000 1.000 1.000 | 0
D02 | n=9874 | d=8 | 0.836 | 0.769 0.782 0.824 0.833 0.843 0.856 0.866 | 0
D03 | n=5971 | d=6 | 0.931 | 0.660 0.699 0.854 0.934 1.000 1.000 1.000 | 0
D04 | n=970 | d=6 | 0.973 | 0.955 0.955 0.955 0.955 0.955 1.000 1.000 | 0
D05 | n=99 | d=2 | 0.907 | 0.333 0.438 0.947 1.000 1.000 1.000 1.000 | 0
D06 | n=112 | d=8 | 0.997 | 0.972 0.991 0.991 1.000 1.000 1.000 1.000 | 0
D07 | n=8793 | d=10 | 0.948 | 0.851 0.923 0.924 0.936 0.974 0.975 0.983 | 0
D08 | n=483 | d=2 | 0.853 | 0.667 0.667 0.667 0.667 1.000 1.000 1.000 | 0
D09 | n=2618 | d=18 | 0.995 | 0.988 0.992 0.992 0.995 0.998 0.998 0.998 | 0
D10 | n=1979 | d=10 | 0.996 | 0.984 0.986 0.992 0.998 0.998 0.998 0.998 | 0
D11 | n=200 | d=9 | 0.902 | 0.881 0.881 0.881 0.905 0.905 0.905 0.929 | 0
D12 | n=672 | d=9 | 0.992 | 0.967 0.980 0.980 0.995 0.997 1.000 1.000 | 0

Failures of the current policy (first 3):
  none

Example traces (first start of the two lowest-scoring dev tasks). Each step: trial, chosen config (first 6 features), recorded score.
D02 (score 0.808; best possible normalized 1.000):
  init 1: x=[0.05, 0.25, 0.00, 0.00, 1.00, 1.00] y=0.731 (norm 0.486)
  init 2: x=[0.23, 0.39, 0.00, 0.00, 1.00, 1.00] y=0.753 (norm 0.792)
  init 3: x=[0.46, 0.00, 1.00, 0.80, 0.00, 0.00] y=0.71 (norm 0.194)
  init 4: x=[0.38, 0.00, 1.00, 0.40, 0.00, 0.00] y=0.734 (norm 0.528)
  init 5: x=[0.57, 0.00, 1.00, 1.00, 0.00, 0.00] y=0.709 (norm 0.181)
  trial 1: x=[0.25, 0.00, 1.00, 1.00, 0.00, 0.00] y=0.706 (norm 0.139)
  trial 2: x=[0.48, 0.97, 0.00, 0.00, 1.00, 1.00] y=0.7 (norm 0.056)
  trial 3: x=[0.99, 0.47, 0.00, 0.00, 1.00, 1.00] y=0.738 (norm 0.583)
  trial 4: x=[0.02, 0.46, 0.00, 0.00, 1.00, 1.00] y=0.745 (norm 0.681)
  trial 5: x=[0.05, 0.37, 0.00, 0.00, 1.00, 1.00] y=0.747 (norm 0.708)
  trial 6: x=[0.04, 0.70, 0.00, 0.00, 1.00, 1.00] y=0.702 (norm 0.083)
  trial 7: x=[1.00, 0.41, 0.00, 0.00, 1.00, 1.00] y=0.742 (norm 0.639)
  trial 8: x=[0.41, 0.39, 0.00, 0.00, 1.00, 1.00] y=0.751 (norm 0.764)
  trial 9: x=[0.99, 0.32, 0.00, 0.00, 1.00, 1.00] y=0.744 (norm 0.667)
  trial 10: x=[0.25, 0.43, 0.00, 0.00, 1.00, 1.00] y=0.748 (norm 0.722)
  trial 11: x=[0.01, 0.36, 0.00, 0.00, 1.00, 1.00] y=0.749 (norm 0.736)
  trial 12: x=[0.99, 0.16, 0.00, 0.00, 1.00, 1.00] y=0.751 (norm 0.764)
  trial 13: x=[0.04, 0.15, 0.00, 0.00, 1.00, 1.00] y=0.728 (norm 0.444)
  trial 14: x=[1.00, 0.27, 0.00, 0.00, 1.00, 1.00] y=0.74 (norm 0.611)
  trial 15: x=[0.97, 0.55, 0.00, 0.00, 1.00, 1.00] y=0.701 (norm 0.069)
  trial 16: x=[0.93, 0.15, 0.00, 0.00, 1.00, 1.00] y=0.751 (norm 0.764)
  trial 17: x=[0.99, 0.79, 0.00, 0.00, 1.00, 1.00] y=0.698 (norm 0.028)
  trial 18: x=[1.00, 0.00, 1.00, 0.00, 1.00, 0.00] y=0.744 (norm 0.667)
  trial 19: x=[0.48, 0.33, 0.00, 0.00, 1.00, 1.00] y=0.756 (norm 0.833)
  trial 20: x=[0.55, 0.27, 0.00, 0.00, 1.00, 1.00] y=0.752 (norm 0.778)
  trial 21: x=[0.54, 0.29, 0.00, 0.00, 1.00, 1.00] y=0.756 (norm 0.833)
  trial 22: x=[0.55, 0.30, 0.00, 0.00, 1.00, 1.00] y=0.758 (norm 0.861)
  trial 23: x=[0.01, 0.98, 0.00, 0.00, 1.00, 1.00] y=0.7 (norm 0.056)
  trial 24: x=[0.60, 0.20, 0.00, 0.00, 1.00, 1.00] y=0.75 (norm 0.750)
  trial 25: x=[0.62, 0.37, 0.00, 0.00, 1.00, 1.00] y=0.758 (norm 0.861)
D08 (score 1.000; best possible normalized 1.000):
  init 1: x=[0.01, 0.15] y=0.6533 (norm 0.000)
  init 2: x=[0.94, 0.00] y=1 (norm 1.000)
  init 3: x=[0.75, 0.00] y=0.6533 (norm 0.000)
  init 4: x=[0.76, 0.03] y=0.6533 (norm 0.000)
  init 5: x=[0.64, 0.00] y=0.6533 (norm 0.000)
  trial 1: x=[0.99, 0.34] y=0.6533 (norm 0.000)
  trial 2: x=[0.99, 0.00] y=0.6625 (norm 0.027)
  trial 3: x=[0.91, 0.00] y=0.6533 (norm 0.000)
  trial 4: x=[0.95, 0.00] y=1 (norm 1.000)
  trial 5: x=[0.94, 0.00] y=0.6533 (norm 0.000)
  trial 6: x=[0.27, 0.95] y=0.6533 (norm 0.000)
  trial 7: x=[0.09, 0.80] y=0.6533 (norm 0.000)
  trial 8: x=[0.00, 0.00] y=0.6533 (norm 0.000)
  trial 9: x=[0.00, 0.00] y=0.866 (norm 0.614)
  trial 10: x=[0.22, 0.87] y=0.6533 (norm 0.000)
  trial 11: x=[0.61, 0.85] y=0.6533 (norm 0.000)
  trial 12: x=[0.42, 0.84] y=0.6533 (norm 0.000)
  trial 13: x=[0.00, 0.00] y=0.9995 (norm 0.999)
  trial 14: x=[0.01, 0.00] y=0.9995 (norm 0.999)
  trial 15: x=[0.09, 0.79] y=0.6533 (norm 0.000)
  trial 16: x=[0.01, 0.00] y=0.7568 (norm 0.299)
  trial 17: x=[0.03, 0.00] y=0.999 (norm 0.997)
  trial 18: x=[0.03, 0.00] y=0.9995 (norm 0.999)
  trial 19: x=[0.99, 0.45] y=0.6533 (norm 0.000)
  trial 20: x=[0.03, 0.00] y=0.7872 (norm 0.386)
  trial 21: x=[0.00, 0.45] y=0.6533 (norm 0.000)
  trial 22: x=[0.01, 0.36] y=0.6533 (norm 0.000)
  trial 23: x=[0.98, 0.00] y=1 (norm 1.000)
  trial 24: x=[0.99, 0.00] y=0.6533 (norm 0.000)
  trial 25: x=[0.95, 0.38] y=0.6533 (norm 0.000)
