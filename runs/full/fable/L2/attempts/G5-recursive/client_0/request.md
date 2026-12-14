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

Goal of each revision: raise the average anytime score on unseen tasks, not on the traces you were shown.

0. Check the last prediction first.
   - Read the previous rationale and prediction in the policy docstring and the new evidence. State whether it held. If a component did not deliver, remove or simplify it before adding anything; do not stack fixes on an unverified base.
   - Treat every constant listed in the policy docstring as unvalidated until the evidence supports it.

1. Diagnose before editing.
   - Find where the policy loses ground: early trials (weak first picks after the warm start), late trials (stalls), or task shapes (many vs few configurations, many vs few dimensions, flat vs peaked scores).
   - Read the traces for wasted trials: count picks whose score equals a value already seen, picks made after the incumbent stopped improving, and picks at extreme corners of the space. Repeated values mean plateaus or ties; corner picks mean the surrogate's uncertainty is too large far from data.
   - Separate failures (crashes, timeouts, invalid indices) from weak choices. Fix failures first. Check the reported CPU per decision against the limit on the largest task.
   - Look at per-task scores, not only the mean. A change that helps a few tasks a lot and hurts many a little is usually overfit. List the tasks that got worse and explain why.

2. Form one hypothesis and make one coherent change.
   - State the mechanism: why should this find good configurations earlier?
   - Prefer changes that generalize: surrogate calibration, exploration that decays as evidence grows, robust handling of ties, outliers, one-hot columns and duplicate configurations.
   - The budget is short. If early trials are weak in many dimensions, reduce exploration there (smoother prior, restricting candidates to the neighbourhood of the best points, a less optimistic acquisition). If late trials stall, increase it. Change one of these, not both.
   - Do not tune constants to the shown tasks. Give each changed constant a reason that does not depend on them.

3. Verify without running code when no tools are allowed.
   - Desk-check every array shape and every index mapping line by line. Trace one decision by hand with 5 observed rows, including the all-equal-scores case and a constant feature column.
   - Guard each numerical step (factorization failure, zero variance, non-finite values, underflow of the acquisition) and keep a fallback chain ending in a valid random index, so no exception can end an episode.
   - Keep cost linear in pending rows and do hyperparameter search only on the small observed-by-observed matrix. Keep everything deterministic given the seed; use no clocks.
   - Use only the permitted libraries. Say plainly in the rationale what was not tested.

4. Make a checkable prediction.

=== CURRENT POLICY (policy.py) ===
"""Generation 1 search policy: Gaussian-process surrogate + expected improvement.

Why: the generation-0 rule (score of the nearest tried configuration, greedy) has no notion of
uncertainty. On plateau-shaped tasks every prediction ties at the incumbent, so it keeps
re-sampling a known plateau, and with an all-equal warm start it is a random search.

What this does on each decision:
  1. Robust target transform: centre at the median, scale by the standard deviation, compress
     only the lower tail with log1p (bad or diverged runs should not dominate the fit; the upper
     tail, which decides the score, is left linear), then standardize.
  2. Matern-5/2 Gaussian process with a constant (generalized-least-squares) mean, a
     noise-to-signal ratio, and the signal variance integrated out under a weak
     inverse-gamma prior.
  3. Hyperparameters by penalized marginal likelihood: a small isotropic grid, then a few
     rounds of per-dimension halving/doubling of length-scales (ARD) on the k x k matrix only.
  4. Expected improvement over the best observed value on up to MAX_CAND pending rows,
     computed in chunks (cost linear in pending rows).
  5. If all observed scores are equal: pick the pending row farthest from every tried row.
  6. Any numerical failure falls back to the generation-0 nearest-neighbour rule, then to a
     random valid index, so an episode is never ended by an exception.

Constants (reasoned, not tuned on the development tasks; this revision was written without
running any code, so none of them has been validated empirically):
  ELL_CENTER = 0.6   prior centre of each length-scale is 0.6*sqrt(d). Two random points in
                     [0,1]^d are about sqrt(d/6) = 0.41*sqrt(d) apart, so the prior correlation
                     at a typical distance is about 0.7: smooth, but not flat.
  ELL_PRIOR_SD = 1.5 log-normal width per dimension; a 2x change costs about 0.1 nat.
  ISO_MULTS          isotropic grid, 1/8x to 4x of the centre in factors of 2.
  ETAS               noise-to-signal grid, decades 1e-4 .. 1e-1; weak prior centred on 1e-2.
  NU0 = 1            one pseudo-observation of unit variance (targets are standardized).
  ARD_MIN_OBS = 8    below this, per-dimension length-scales are not identifiable.
"""
import math

import numpy as np

try:
    from scipy.special import ndtr as _ndtr
except Exception:  # pragma: no cover - SciPy is expected, but never depend on it
    _ndtr = None

ELL_CENTER = 0.6
ELL_PRIOR_SD = 1.5
ISO_MULTS = (0.125, 0.25, 0.5, 1.0, 2.0, 4.0)
ETAS = (1e-4, 1e-3, 1e-2, 1e-1)
ETA_MIN = 1e-4
ETA_MAX = 1.0
ETA_CENTER = 1e-2
ETA_PRIOR_SD = 1.5 * math.log(10.0)
NU0 = 1.0
ARD_MIN_OBS = 8
ARD_MAX_DIM = 120
MAX_LOG_MULT = math.log(16.0)
JITTER = 1e-8
CHUNK = 8192
MAX_CAND = 50000

_SQRT5 = math.sqrt(5.0)
_LOG2 = math.log(2.0)
_INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)
_INV_SQRT2 = 1.0 / math.sqrt(2.0)


def _norm_cdf(z):
    if _ndtr is not None:
        return _ndtr(z)
    return np.array([0.5 * math.erfc(-v * _INV_SQRT2) for v in z.tolist()], dtype=float)


def _matern52(S):
    a = _SQRT5 * np.sqrt(np.maximum(S, 0.0))
    return (1.0 + a + a * a / 3.0) * np.exp(-a)


def _sqdist(A, B):
    d2 = (A * A).sum(1)[:, None] + (B * B).sum(1)[None, :] - 2.0 * (A @ B.T)
    return np.maximum(d2, 0.0)


def _eta_pen(eta):
    t = math.log(eta) - math.log(ETA_CENTER)
    return t * t / (2.0 * ETA_PRIOR_SD * ETA_PRIOR_SD)


def _transform(y):
    """Median-centred, lower-tail-compressed, standardized targets (y is not constant)."""
    med = float(np.median(y))
    sd = float(y.std())
    u = (y - med) / sd
    neg = u < 0.0
    u = np.where(neg, -np.log1p(np.where(neg, -u, 0.0)), u)
    s2 = float(u.std())
    if not (s2 > 0.0) or not math.isfinite(s2):
        raise ValueError("degenerate targets")
    return (u - float(u.mean())) / s2


def _fit(S, eta, yz, full=False):
    """Negative log marginal likelihood (signal variance integrated out, GLS mean)."""
    k = yz.shape[0]
    R = _matern52(S)
    R.flat[::k + 1] += eta + JITTER
    try:
        L = np.linalg.cholesky(R)
    except np.linalg.LinAlgError:
        return None
    B = np.empty((k, 2), dtype=float)
    B[:, 0] = yz
    B[:, 1] = 1.0
    try:
        A = np.linalg.solve(L, B)
    except np.linalg.LinAlgError:
        return None
    ay = A[:, 0]
    a1 = A[:, 1]
    den = float(a1 @ a1)
    if not (den > 0.0) or not math.isfinite(den):
        return None
    mu = float(a1 @ ay) / den
    res = ay - mu * a1
    sq = float(res @ res)
    dg = np.diag(L)
    if not np.all(dg > 0.0):
        return None
    val = 0.5 * (k + NU0) * math.log(NU0 + sq) + float(np.log(dg).sum())
    if not math.isfinite(val):
        return None
    if full:
        return val, L, mu, res, sq
    return val


def _maximin(Xo, Xc, rng):
    mc = Xc.shape[0]
    out = np.empty(mc, dtype=float)
    for s in range(0, mc, CHUNK):
        out[s:s + CHUNK] = _sqdist(Xc[s:s + CHUNK], Xo).min(1)
    out = out + 1e-9 * (float(out.max()) + 1e-12) * rng.random(mc)
    return int(np.argmax(out))


def _nn_greedy(X_observed, y_observed, Xp, rng):
    """Generation-0 rule, used only as a fallback."""
    Xo = np.nan_to_num(np.asarray(X_observed, dtype=float))
    y = np.nan_to_num(np.asarray(y_observed, dtype=float).ravel(), nan=-1e300, neginf=-1e300)
    m = Xp.shape[0]
    pred = np.empty(m, dtype=float)
    for s in range(0, m, CHUNK):
        d = _sqdist(np.nan_to_num(Xp[s:s + CHUNK]), Xo)
        pred[s:s + CHUNK] = y[np.argmin(d, axis=1)]
    pred = pred + 1e-12 * rng.random(m)
    return int(np.argmax(pred))


def _core(X_observed, y_observed, Xp, rng):
    m = Xp.shape[0]
    y = np.asarray(y_observed, dtype=float).ravel()
    k = y.shape[0]
    Xo = np.asarray(X_observed, dtype=float).reshape(k, -1)

    fin = np.isfinite(y)
    if not fin.any():
        return int(rng.integers(m))
    if not fin.all():
        y = np.where(fin, y, float(y[fin].min()))

    if m > MAX_CAND:
        cand = np.sort(rng.choice(m, size=MAX_CAND, replace=False))
        Xc = Xp[cand]
    else:
        cand = None
        Xc = Xp
    Xo = np.nan_to_num(Xo, nan=0.5, posinf=1.0, neginf=0.0)
    Xc = np.nan_to_num(Xc, nan=0.5, posinf=1.0, neginf=0.0)
    mc = Xc.shape[0]

    # drop columns that never vary on this task
    lo = np.minimum(Xo.min(0), Xc.min(0))
    hi = np.maximum(Xo.max(0), Xc.max(0))
    act = (hi - lo) > 1e-12
    if not act.any():
        return int(rng.integers(m))
    Xo = Xo[:, act]
    Xc = Xc[:, act]
    d = Xo.shape[1]

    def _out(pick):
        pick = int(pick)
        return int(cand[pick]) if cand is not None else pick

    # no information in the scores yet: go where nothing has been tried
    y_max = float(y.max())
    y_rng = y_max - float(y.min())
    if not (y_rng > 1e-12 * max(1.0, abs(y_max))):
        return _out(_maximin(Xo, Xc, rng))

    yz = _transform(y)

    # per-dimension squared differences among observed rows: (d, k, k)
    XT = Xo.T
    D2 = (XT[:, :, None] - XT[:, None, :]) ** 2
    S_iso = D2.sum(0)
    c = ELL_CENTER * math.sqrt(d)
    inv2s = 1.0 / (2.0 * ELL_PRIOR_SD * ELL_PRIOR_SD)

    # stage 1: isotropic grid
    best = None
    for mult in ISO_MULTS:
        ell = c * mult
        lm = math.log(mult)
        pen_l = d * lm * lm * inv2s
        S_try = S_iso / (ell * ell)
        for eta in ETAS:
            r = _fit(S_try, eta, yz)
            if r is None:
                continue
            v = r + pen_l + _eta_pen(eta)
            if best is None or v < best[0]:
                best = (v, mult, eta)
    if best is None:
        raise ValueError("no valid surrogate")
    cur, mult, eta = best
    logm = np.full(d, math.log(mult))
    w = np.full(d, 1.0 / (c * mult) ** 2)
    S = S_iso * float(w[0])

    # stage 2: coordinate-wise length-scale refinement (ARD), k x k work only
    if k >= ARD_MIN_OBS and 2 <= d <= ARD_MAX_DIM:
        varies = D2.reshape(d, -1).max(1) > 0.0
        rounds = 3 if d <= 40 else 1
        pen_sum = float((logm * logm).sum())
        c2 = c * c
        for _ in range(rounds):
            improved = False
            for j in range(d):
                if not varies[j]:
                    continue
                Dj = D2[j]
                old = float(logm[j])
                wj = float(w[j])
                step_best = None
                for step in (-_LOG2, _LOG2):
                    nl = old + step
                    if abs(nl) > MAX_LOG_MULT + 1e-9:
                        continue
                    wn = math.exp(-2.0 * nl) / c2
                    S_try = S + (wn - wj) * Dj
                    r = _fit(S_try, eta, yz)
                    if r is None:
                        continue
                    ps = pen_sum - old * old + nl * nl
                    v = r + ps * inv2s + _eta_pen(eta)
                    if v < cur - 1e-6 and (step_best is None or v < step_best[0]):
                        step_best = (v, nl, wn, S_try, ps)
                if step_best is not None:
                    cur, nl, wn, S, pen_sum = step_best
                    logm[j] = nl
                    w[j] = wn
                    improved = True
            eta_best = None
            for e2 in (eta * 10.0, eta / 10.0):
                if e2 < ETA_MIN * 0.999 or e2 > ETA_MAX * 1.001:
                    continue
                r = _fit(S, e2, yz)
                if r is None:
                    continue
                v = r + pen_sum * inv2s + _eta_pen(e2)
                if v < cur - 1e-6 and (eta_best is None or v < eta_best[0]):
                    eta_best = (v, e2)
            if eta_best is not None:
                cur, eta = eta_best
                improved = True
            if not improved:
                break

    full = _fit(S, eta, yz, full=True)
    if full is None:
        raise ValueError("final fit failed")
    _, L, mu, res, sq = full
    sigma2 = (NU0 + sq) / (NU0 + k)
    Linv = np.linalg.solve(L, np.eye(k))
    LinvT = np.ascontiguousarray(Linv.T)
    wv = LinvT @ res                      # R^{-1} (y - mu)

    sw = np.sqrt(np.maximum(w, 0.0))
    Xo_s = Xo * sw
    fbest = float(yz.max())
    ei = np.empty(mc, dtype=float)
    zz = np.empty(mc, dtype=float)
    for s in range(0, mc, CHUNK):
        Xs = Xc[s:s + CHUNK] * sw
        Ks = _matern52(_sqdist(Xs, Xo_s))
        mean = mu + Ks @ wv
        V = Ks @ LinvT
        var = 1.0 + eta - (V * V).sum(1)
        sd = np.sqrt(sigma2 * np.maximum(var, 1e-10))
        z = (mean - fbest) / sd
        pdf = _INV_SQRT_2PI * np.exp(-0.5 * z * z)
        ei[s:s + CHUNK] = sd * (z * _norm_cdf(z) + pdf)
        zz[s:s + CHUNK] = z

    u = rng.random(mc)
    ei = np.nan_to_num(ei, nan=0.0, posinf=0.0, neginf=0.0)
    ei_max = float(ei.max())
    if ei_max > 0.0:
        score = ei * (1.0 + 1e-9 * u)
    else:
        # expected improvement underflowed everywhere: rank by standardized gap instead
        score = np.nan_to_num(zz, nan=-1e300, posinf=1e300, neginf=-1e300) + 1e-9 * u
    return _out(np.argmax(score))


def suggest(X_observed, y_observed, X_pending, seed):
    rng = np.random.default_rng(seed)
    Xp = np.asarray(X_pending, dtype=float)
    if Xp.ndim != 2:
        Xp = Xp.reshape(len(Xp), -1)
    m = Xp.shape[0]
    if m <= 1:
        return 0
    fallback = int(rng.integers(m))
    try:
        idx = int(_core(X_observed, y_observed, Xp, rng))
        if 0 <= idx < m:
            return idx
    except Exception:
        pass
    try:
        idx = int(_nn_greedy(X_observed, y_observed, Xp, np.random.default_rng(seed)))
        if 0 <= idx < m:
            return idx
    except Exception:
        pass
    return fallback

DEVELOPMENT EVIDENCE (dev tasks only; these tasks are never used for selection or test)
Current policy: mean dev score 0.9367 over 12 tasks x 3 starts. Policy failures: 0 episodes. CPU/decision mean 0.003s, max 0.007s.
Branch history: G1 promoted; G2 rejected; G3 rejected; G4 rejected
Previous attempts in this line of work (what was tried, in the proposer's own words):
  G2 rejected (dev 0.9467): Failure: late stalls caused by crediting noise as attainable improvement. Four tasks (D11, D02, D03, D08) carry about 79% of the dev loss, and all four are stalls. In the D11 trace, 23 of 25 picks have the sixth feature at 0 and 13 return the identical value 0.7136, just under the incumbent 0.717. In D02, 8 of the last 9 picks form a tight cluster returning 0.752-0.756 against an incumbent of 0.75
  G3 rejected (dev 0.9589): Failure: the surrogate cannot see squashed columns. In the D11 trace, feature 2 prints 0.00 in 29 of 30 rows and feature 3 prints 0.00 or 0.01 in all 30. Min-max scaling of a skewed column puts nearly every configuration in the bottom 1% of its range. The shortest length-scale the fit allows is 1/16 of the prior centre (about 0.11 at d=9), so those differences are invisible. The policy varied feat
  G4 rejected (dev 0.9378): Failure: stalls. About 60% of dev loss is an incumbent that stops improving (D11 flat at 0.821 for all 25 trials, D02 at 0.866, D03 at 0.887; D08 flat for 10+ trials). In the D11 trace 13 picks return the identical 0.7136; in D02 the last 9 picks stay in one cluster. G2 and G3 each fixed one inferred cause, raised dev and were rejected, so this revision targets the symptom the policy can observe a
Previous attempt: rejected. valid but did not beat the current policy on held-out selection tasks
  Its dev score was 0.9378; policy failures 0.

Per task (alias | n configs | d features | mean score | incumbent after trials 1,3,5,10,15,20,25,... averaged over starts | failures):
D01 | n=296 | d=3 | 0.985 | 0.855 0.932 0.982 1.000 1.000 1.000 1.000 | 0
D02 | n=9874 | d=8 | 0.850 | 0.787 0.810 0.843 0.843 0.866 0.866 0.866 | 0
D03 | n=5971 | d=6 | 0.872 | 0.732 0.846 0.883 0.887 0.887 0.887 0.887 | 0
D04 | n=970 | d=6 | 0.990 | 0.928 0.961 0.992 0.992 1.000 1.000 1.000 | 0
D05 | n=99 | d=2 | 0.926 | 0.333 0.719 1.000 1.000 1.000 1.000 1.000 | 0
D06 | n=112 | d=8 | 0.999 | 0.972 1.000 1.000 1.000 1.000 1.000 1.000 | 0
D07 | n=8793 | d=10 | 0.965 | 0.850 0.924 0.924 0.982 0.983 0.986 0.987 | 0
D08 | n=483 | d=2 | 0.853 | 0.667 0.667 0.667 0.667 1.000 1.000 1.000 | 0
D09 | n=2618 | d=18 | 0.994 | 0.988 0.988 0.993 0.994 0.995 0.997 0.997 | 0
D10 | n=1979 | d=10 | 0.992 | 0.984 0.984 0.990 0.992 0.994 0.995 0.995 | 0
D11 | n=200 | d=9 | 0.821 | 0.821 0.821 0.821 0.821 0.821 0.821 0.821 | 0
D12 | n=672 | d=9 | 0.991 | 0.968 0.972 0.986 0.991 0.998 0.998 0.998 | 0

Failures of the current policy (first 3):
  none

Example traces (first start of the two lowest-scoring dev tasks). Each step: trial, chosen config (first 6 features), recorded score.
D11 (score 0.821; best possible normalized 1.000):
  init 1: x=[0.32, 0.00, 0.00, 0.28, 0.13, 1.00] y=0.705 (norm 0.571)
  init 2: x=[0.85, 0.00, 0.00, 0.37, 0.81, 1.00] y=0.7084 (norm 0.643)
  init 3: x=[0.74, 0.00, 0.01, 0.35, 0.10, 0.00] y=0.7153 (norm 0.786)
  init 4: x=[0.20, 0.00, 0.00, 0.23, 0.86, 1.00] y=0.717 (norm 0.821)
  init 5: x=[0.62, 0.00, 0.01, 0.10, 0.88, 1.00] y=0.6775 (norm 0.000)
  trial 1: x=[0.02, 0.00, 0.00, 0.43, 0.43, 0.00] y=0.7084 (norm 0.643)
  trial 2: x=[0.01, 0.00, 0.00, 0.59, 0.24, 0.00] y=0.7136 (norm 0.750)
  trial 3: x=[0.12, 0.00, 0.00, 0.50, 0.95, 0.00] y=0.6981 (norm 0.429)
  trial 4: x=[0.00, 1.00, 0.00, 0.34, 0.20, 1.00] y=0.7101 (norm 0.679)
  trial 5: x=[0.90, 0.00, 0.00, 0.27, 0.04, 0.00] y=0.7118 (norm 0.714)
  trial 6: x=[0.56, 0.00, 0.00, 0.26, 0.02, 0.00] y=0.705 (norm 0.571)
  trial 7: x=[0.85, 0.00, 0.00, 0.23, 0.03, 0.00] y=0.7101 (norm 0.679)
  trial 8: x=[0.26, 0.00, 0.00, 0.54, 0.01, 0.00] y=0.7136 (norm 0.750)
  trial 9: x=[0.12, 0.00, 0.00, 0.59, 0.08, 0.00] y=0.7136 (norm 0.750)
  trial 10: x=[0.24, 0.00, 0.00, 0.41, 0.01, 0.00] y=0.7136 (norm 0.750)
  trial 11: x=[0.16, 0.00, 0.00, 0.31, 0.05, 0.00] y=0.7118 (norm 0.714)
  trial 12: x=[0.89, 0.00, 0.00, 0.28, 0.17, 0.00] y=0.7067 (norm 0.607)
  trial 13: x=[0.12, 0.00, 0.00, 0.36, 0.16, 0.00] y=0.7136 (norm 0.750)
  trial 14: x=[0.02, 0.00, 0.00, 0.35, 0.21, 0.00] y=0.7118 (norm 0.714)
  trial 15: x=[0.73, 0.00, 0.00, 0.59, 0.12, 0.00] y=0.7136 (norm 0.750)
  trial 16: x=[0.67, 0.00, 0.00, 0.57, 0.14, 0.00] y=0.7136 (norm 0.750)
  trial 17: x=[0.42, 0.00, 0.00, 0.38, 0.17, 0.00] y=0.717 (norm 0.821)
  trial 18: x=[0.14, 0.00, 0.00, 0.10, 0.93, 1.00] y=0.6913 (norm 0.286)
  trial 19: x=[0.68, 0.00, 0.00, 0.32, 0.10, 0.00] y=0.705 (norm 0.571)
  trial 20: x=[0.79, 0.00, 0.00, 0.58, 0.23, 0.00] y=0.7136 (norm 0.750)
  trial 21: x=[0.20, 0.00, 0.01, 0.50, 0.19, 0.00] y=0.7136 (norm 0.750)
  trial 22: x=[0.09, 0.00, 0.00, 0.53, 0.24, 0.00] y=0.7136 (norm 0.750)
  trial 23: x=[0.57, 0.00, 0.00, 0.52, 0.37, 0.00] y=0.7136 (norm 0.750)
  trial 24: x=[0.36, 0.00, 0.00, 0.53, 0.32, 0.00] y=0.7136 (norm 0.750)
  trial 25: x=[0.67, 0.00, 0.00, 0.44, 0.25, 0.00] y=0.7136 (norm 0.750)
D02 (score 0.817; best possible normalized 1.000):
  init 1: x=[0.05, 0.25, 0.00, 0.00, 1.00, 1.00] y=0.731 (norm 0.486)
  init 2: x=[0.23, 0.39, 0.00, 0.00, 1.00, 1.00] y=0.753 (norm 0.792)
  init 3: x=[0.46, 0.00, 1.00, 0.80, 0.00, 0.00] y=0.71 (norm 0.194)
  init 4: x=[0.38, 0.00, 1.00, 0.40, 0.00, 0.00] y=0.734 (norm 0.528)
  init 5: x=[0.57, 0.00, 1.00, 1.00, 0.00, 0.00] y=0.709 (norm 0.181)
  trial 1: x=[1.00, 0.99, 0.00, 0.00, 1.00, 1.00] y=0.7 (norm 0.056)
  trial 2: x=[0.00, 0.93, 0.00, 0.00, 1.00, 1.00] y=0.7 (norm 0.056)
  trial 3: x=[0.56, 0.15, 0.00, 0.00, 1.00, 1.00] y=0.739 (norm 0.597)
  trial 4: x=[0.99, 0.47, 0.00, 0.00, 1.00, 1.00] y=0.738 (norm 0.583)
  trial 5: x=[0.01, 0.42, 0.00, 0.00, 1.00, 1.00] y=0.751 (norm 0.764)
  trial 6: x=[0.01, 0.42, 0.00, 0.00, 1.00, 1.00] y=0.751 (norm 0.764)
  trial 7: x=[0.81, 0.38, 0.00, 0.00, 1.00, 1.00] y=0.746 (norm 0.694)
  trial 8: x=[0.29, 0.45, 0.00, 0.00, 1.00, 1.00] y=0.748 (norm 0.722)
  trial 9: x=[0.01, 0.38, 0.00, 0.00, 1.00, 1.00] y=0.747 (norm 0.708)
  trial 10: x=[0.42, 0.37, 0.00, 0.00, 1.00, 1.00] y=0.747 (norm 0.708)
  trial 11: x=[0.27, 0.41, 0.00, 0.00, 1.00, 1.00] y=0.756 (norm 0.833)
  trial 12: x=[0.52, 0.41, 0.00, 0.00, 1.00, 1.00] y=0.753 (norm 0.792)
  trial 13: x=[0.37, 0.00, 1.00, 0.00, 1.00, 0.00] y=0.751 (norm 0.764)
  trial 14: x=[1.00, 0.00, 1.00, 0.00, 1.00, 0.00] y=0.733 (norm 0.514)
  trial 15: x=[0.00, 0.00, 1.00, 0.00, 1.00, 0.00] y=0.746 (norm 0.694)
  trial 16: x=[1.00, 0.00, 1.00, 0.00, 1.00, 0.00] y=0.744 (norm 0.667)
  trial 17: x=[0.24, 0.41, 0.00, 0.00, 1.00, 1.00] y=0.752 (norm 0.778)
  trial 18: x=[0.13, 0.41, 0.00, 0.00, 1.00, 1.00] y=0.754 (norm 0.806)
  trial 19: x=[0.01, 0.70, 0.00, 0.00, 1.00, 1.00] y=0.702 (norm 0.083)
  trial 20: x=[0.33, 0.41, 0.00, 0.00, 1.00, 1.00] y=0.754 (norm 0.806)
  trial 21: x=[0.32, 0.41, 0.00, 0.00, 1.00, 1.00] y=0.752 (norm 0.778)
  trial 22: x=[0.32, 0.42, 0.00, 0.00, 1.00, 1.00] y=0.753 (norm 0.792)
  trial 23: x=[0.39, 0.40, 0.00, 0.00, 1.00, 1.00] y=0.756 (norm 0.833)
  trial 24: x=[0.51, 0.41, 0.00, 0.00, 1.00, 1.00] y=0.752 (norm 0.778)
  trial 25: x=[0.28, 0.40, 0.00, 0.00, 1.00, 1.00] y=0.754 (norm 0.806)
