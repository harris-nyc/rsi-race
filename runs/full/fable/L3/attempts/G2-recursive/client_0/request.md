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

1. Diagnose before editing.
   - Locate the loss: early trials (weak first picks), late trials (stalls), or task shapes (many vs few configurations or dimensions, flat vs peaked scores).
   - In each trace, count wasted trials: picks whose result only repeats a value already seen, or that sit next to earlier picks without beating the incumbent. Many wasted trials mean the policy lacks uncertainty or mishandles ties; fix that before anything else.
   - Check score shape: exact ties, plateaus, a few very low outliers, tiny absolute differences. The policy must behave sensibly in all four.
   - Separate failures (crashes, timeouts, invalid indices) from weak choices. Fix failures first.
   - Read per-task scores, not only the mean. A change that helps a few tasks a lot and hurts many a little is usually overfit.
   - Compare with any reference baselines quoted in the policy file. If a standard method is reported above the current policy, reach that level reliably before trying anything novel.

2. One hypothesis, one coherent change.
   - State the mechanism: why should this find good configurations earlier?
   - Treat the policy as components: score transform, surrogate and its hyperparameters, acquisition rule, no-signal rule, safety fallback. Change one per revision so the result is attributable, and say which one.
   - If the last revision was promoted, keep its structure and test its weakest component. If it was not, first ask from the traces whether it explored too much early (incumbent after trials 1-5 worse than before) or too little late, and correct that single thing rather than rewriting.
   - Prefer changes that generalize: calibrated uncertainty, exploration that shrinks as evidence grows, robustness to ties, outliers, one-hot columns, duplicates and irrelevant dimensions.
   - Do not tune constants to the shown tasks. Justify each constant by an argument independent of them.

3. Write code that is correct without being run.
   - You may have no way to execute anything. Trace array shapes line by line; prefer closed-form steps and fixed-size searches over iterative optimizers whose cost or convergence you cannot observe.
   - Bound work explicitly (evaluation counters, caps on rows); keep cost linear in pending rows.
   - Wrap the decision in a safety net that always returns a valid index, and keep it deterministic given the seed.
   - Report honestly what was not tested.

4. Make a checkable prediction.
   - Name the tasks or trial ranges that should improve, by roughly how much, and what result would show the idea was wrong. Include one prediction about where the change may lose ground.

5. Maintain these instructions.

=== CURRENT POLICY (policy.py) ===
"""Generation 1 search policy: Gaussian-process expected improvement with a robust fit.

Replaces the 1-nearest-neighbour greedy rule (which has no notion of uncertainty and keeps
re-sampling tied plateaus) with one calibrated surrogate:

  * Features: constant columns dropped, remaining columns rescaled to [0, 1].
  * Scores: low outliers winsorized (median - 2 sd, three passes), then standardized. The
    argmax is never altered; only very bad results are pulled towards the bulk so that they
    do not flatten the differences among good configurations.
  * Surrogate: zero-mean GP, Matern-5/2 kernel with one lengthscale per feature (ARD), a
    nugget chosen from a small grid, and the signal variance profiled out analytically.
    Hyperparameters are a MAP estimate found with a fixed-budget search: an isotropic grid
    followed by coordinate-wise doubling/halving of each lengthscale under a weak log-normal
    prior. No iterative optimizer, so the cost per decision is bounded and deterministic.
  * Acquisition: expected improvement over the best observed score. If EI underflows
    everywhere, mean + sd is used instead.
  * All scores tied (no signal at all): pick the pending configuration farthest from every
    observed one (space filling) instead of a random one.
  * Any numerical failure falls back to a seeded random valid index, so an episode never ends
    on an exception.

Constants are generic defaults chosen from first principles, not tuned on the shown tasks:
  lengthscale prior centre 0.5*sqrt(d) (corner-to-corner distance of the unit cube is about
  two lengthscales), prior sd 1.5 in log space, nugget grid 1e-4/1e-2/1e-1, clip at 2 sd.
"""
import numpy as np
from scipy.linalg import solve_triangular
from scipy.special import ndtr

_SQRT5 = 5.0 ** 0.5
_INV_SQRT_2PI = 0.3989422804014327
_NOISES = (1e-4, 1e-2, 1e-1)
_JITTER = 1e-8
_LS_GRID = (0.1, 0.2, 0.4, 0.8, 1.6)      # multiples of sqrt(d)
_LS_CENTER = 0.5                           # prior centre, multiple of sqrt(d)
_LS_SPAN = 32.0                            # lengthscales stay within centre / 32 .. centre * 32
_PRIOR_SD = 1.5
_CLIP_SD = 2.0
_MAX_EVALS = 400
_MAX_PENDING = 100000


def _rng(seed):
    try:
        s = abs(int(seed))
    except Exception:
        s = 0
    return np.random.default_rng(s)


def _clean(X):
    X = np.array(X, dtype=float)
    if X.ndim == 1:
        X = X.reshape(-1, 1)
    X = X.reshape(X.shape[0], -1)
    if not np.isfinite(X).all():
        X = np.nan_to_num(X, nan=0.5, posinf=1.0, neginf=0.0)
    return X


def _sqdist(B, A):
    D2 = (B * B).sum(1)[:, None] + (A * A).sum(1)[None, :] - 2.0 * (B @ A.T)
    return np.maximum(D2, 0.0)


def _matern52(D2):
    a = _SQRT5 * np.sqrt(np.maximum(D2, 0.0))
    return (1.0 + a + (a * a) / 3.0) * np.exp(-a)


def _transform(y):
    """Winsorize the low tail, then standardize. Returns (z, has_signal)."""
    z = np.array(y, dtype=float).ravel()
    good = np.isfinite(z)
    if not good.all():
        if not good.any():
            return np.zeros(len(z)), False
        z[~good] = z[good].min()
    for _ in range(3):
        s = float(z.std())
        if not (s > 0.0):
            break
        z = np.maximum(z, float(np.median(z)) - _CLIP_SD * s)
    s = float(z.std())
    if not (s > 1e-13 * (float(np.abs(z).max()) + 1e-300)):
        return np.zeros(len(z)), False
    return (z - z.mean()) / s, True


def _fit(Xo, z):
    """MAP estimate of per-feature log lengthscales and the nugget (fixed evaluation budget)."""
    k, d = Xo.shape
    diff2 = (Xo[:, None, :] - Xo[None, :, :]) ** 2          # (k, k, d)
    eye = np.eye(k)
    center = float(np.log(_LS_CENTER * np.sqrt(d)))
    lo = center - float(np.log(_LS_SPAN))
    hi = center + float(np.log(_LS_SPAN))
    evals = [0]

    def objective(D2, log_ls, noise):
        evals[0] += 1
        K = _matern52(D2) + (noise + _JITTER) * eye
        try:
            L = np.linalg.cholesky(K)
        except np.linalg.LinAlgError:
            return np.inf
        w = solve_triangular(L, z, lower=True, check_finite=False)
        q = float(w @ w)
        if not np.isfinite(q) or not (q > 0.0):
            return np.inf
        dev = (log_ls - center) / _PRIOR_SD
        val = 0.5 * k * np.log(q / k) + float(np.log(np.diag(L)).sum()) + 0.5 * float(dev @ dev)
        return float(val) if np.isfinite(val) else np.inf

    # Stage 1: isotropic grid.
    base = diff2.sum(axis=2)
    best_f = np.inf
    best_l = center
    ni = len(_NOISES) - 1
    for mult in _LS_GRID:
        l = float(np.log(mult * np.sqrt(d)))
        D2 = base * np.exp(-2.0 * l)
        vec = np.full(d, l)
        for cand, noise in enumerate(_NOISES):
            f = objective(D2, vec, noise)
            if f < best_f:
                best_f, best_l, ni = f, l, cand
    log_ls = np.full(d, float(best_l))
    if not np.isfinite(best_f):
        return log_ls, _NOISES[ni]

    # Stage 2: coordinate-wise doubling / halving of each lengthscale.
    if d <= 40:
        sweeps = 2
    elif d <= 150:
        sweeps = 1
    else:
        sweeps = 0
    step = float(np.log(2.0))
    for _sweep in range(sweeps):
        inv2 = np.exp(-2.0 * log_ls)
        D2 = diff2 @ inv2
        moved_any = False
        for j in range(d):
            if evals[0] >= _MAX_EVALS:
                break
            for direction in (1.0, -1.0):
                moved = False
                for _step in range(3):
                    new = float(log_ls[j] + direction * step)
                    if new > hi or new < lo:
                        break
                    trial = log_ls.copy()
                    trial[j] = new
                    new_inv = float(np.exp(-2.0 * new))
                    D2_new = D2 + diff2[:, :, j] * (new_inv - inv2[j])
                    f = objective(D2_new, trial, _NOISES[ni])
                    if f < best_f - 1e-6:
                        best_f = f
                        log_ls = trial
                        inv2[j] = new_inv
                        D2 = D2_new
                        moved = True
                    else:
                        break
                if moved:
                    moved_any = True
                    break
        for cand in range(len(_NOISES)):
            if cand == ni:
                continue
            f = objective(D2, log_ls, _NOISES[cand])
            if f < best_f - 1e-6:
                best_f = f
                ni = cand
                moved_any = True
        if not moved_any or evals[0] >= _MAX_EVALS:
            break
    return log_ls, _NOISES[ni]


def _gp_ei(Xo, z, Xp):
    """Expected improvement of every pending row under the fitted GP."""
    k = Xo.shape[0]
    log_ls, noise = _fit(Xo, z)
    inv_ls = np.exp(-log_ls)
    A = Xo * inv_ls
    B = Xp * inv_ls
    K0 = _matern52(_sqdist(A, A))
    K0 = 0.5 * (K0 + K0.T)
    eye = np.eye(k)
    L = None
    for extra in (0.0, 1e-6, 1e-4, 1e-2):
        try:
            cand = np.linalg.cholesky(K0 + (noise + _JITTER + extra) * eye)
        except np.linalg.LinAlgError:
            continue
        if np.isfinite(cand).all():
            L = cand
            break
    if L is None:
        raise FloatingPointError("kernel matrix not positive definite")
    Linv = solve_triangular(L, eye, lower=True, check_finite=False)
    w = Linv @ z
    sigma2 = max(float(w @ w) / k, 1e-12)
    alpha = Linv.T @ w
    Ks = _matern52(_sqdist(B, A))                           # (m, k)
    mu = Ks @ alpha
    V = Ks @ Linv.T
    var = sigma2 * np.maximum(1.0 - np.einsum('ij,ij->i', V, V), 1e-10)
    s = np.sqrt(var)
    u = (mu - float(z.max())) / s
    ei = s * (u * ndtr(u) + _INV_SQRT_2PI * np.exp(-0.5 * u * u))
    ei = np.where(np.isfinite(ei), ei, 0.0)
    if not (float(ei.max()) > 0.0):
        return mu + s
    return ei


def _argmax_tiebreak(score, rng):
    score = np.asarray(score, dtype=float)
    good = np.isfinite(score)
    if not good.any():
        return int(rng.integers(len(score)))
    top = float(np.abs(score[good]).max())
    s = np.where(good, score, -np.inf)
    s = s + 1e-9 * max(top, 1e-300) * rng.random(len(s))
    return int(np.argmax(s))


def _suggest(X_observed, y_observed, X_pending, seed):
    rng = _rng(seed)
    Xo = _clean(X_observed)
    Xp = _clean(X_pending)
    m = Xp.shape[0]
    if m <= 1:
        return 0
    y = np.asarray(y_observed, dtype=float).ravel()
    k = min(len(y), Xo.shape[0])
    Xo = Xo[:k]
    y = y[:k]

    sub = None
    if m > _MAX_PENDING:
        sub = np.sort(rng.choice(m, size=_MAX_PENDING, replace=False))
        Xp = Xp[sub]

    lo = np.minimum(Xo.min(axis=0), Xp.min(axis=0))
    hi = np.maximum(Xo.max(axis=0), Xp.max(axis=0))
    span = hi - lo
    keep = span > 1e-12
    if not keep.any():
        pick = int(rng.integers(Xp.shape[0]))
    else:
        Xo = (Xo[:, keep] - lo[keep]) / span[keep]
        Xp = (Xp[:, keep] - lo[keep]) / span[keep]
        z, has_signal = _transform(y)
        if has_signal:
            score = _gp_ei(Xo, z, Xp)
        else:
            score = _sqdist(Xp, Xo).min(axis=1)             # space filling when all scores tie
        pick = _argmax_tiebreak(score, rng)
    if sub is not None:
        pick = int(sub[pick])
    return int(pick)


def suggest(X_observed, y_observed, X_pending, seed):
    m = int(np.shape(X_pending)[0])
    try:
        idx = int(_suggest(X_observed, y_observed, X_pending, seed))
        if 0 <= idx < m:
            return idx
    except Exception:
        pass
    try:
        return int(_rng(seed).integers(m))
    except Exception:
        return 0

DEVELOPMENT EVIDENCE (dev tasks only; these tasks are never used for selection or test)
Current policy: mean dev score 0.9403 over 12 tasks x 3 starts. Policy failures: 0 episodes. CPU/decision mean 0.004s, max 0.012s.
Branch history: G1 promoted
Previous attempts in this line of work (what was tried, in the proposer's own words):
  G1 promoted (dev 0.9403): Failure: the 1-nearest-neighbour greedy rule has no uncertainty estimate, so it stalls on ties and plateaus. In the D03 trace, 13 of 25 trials return exactly the incumbent value and the other 12 the low value, so the incumbent never moves from 0.660. D05 starts with all five scores tied, so its first picks are effectively arbitrary (incumbent 0.35 after 5 trials). D11 and D02 also plateau, at 0.86
Previous attempt: promoted. beat the current policy on held-out selection tasks
  Its dev score was 0.9403; policy failures 0.

Per task (alias | n configs | d features | mean score | incumbent after trials 1,3,5,10,15,20,25,... averaged over starts | failures):
D01 | n=296 | d=3 | 0.980 | 0.832 0.921 0.965 1.000 1.000 1.000 1.000 | 0
D02 | n=9874 | d=8 | 0.837 | 0.769 0.769 0.787 0.833 0.843 0.870 0.880 | 0
D03 | n=5971 | d=6 | 0.938 | 0.660 0.806 0.879 0.935 1.000 1.000 1.000 | 0
D04 | n=970 | d=6 | 0.954 | 0.910 0.910 0.910 0.910 0.977 1.000 1.000 | 0
D05 | n=99 | d=2 | 0.891 | 0.333 0.438 0.737 1.000 1.000 1.000 1.000 | 0
D06 | n=112 | d=8 | 0.999 | 0.978 0.996 1.000 1.000 1.000 1.000 1.000 | 0
D07 | n=8793 | d=10 | 0.959 | 0.823 0.896 0.925 0.979 0.984 0.984 0.989 | 0
D08 | n=483 | d=2 | 0.853 | 0.667 0.667 0.667 0.667 1.000 1.000 1.000 | 0
D09 | n=2618 | d=18 | 0.993 | 0.985 0.989 0.992 0.994 0.994 0.997 0.997 | 0
D10 | n=1979 | d=10 | 0.993 | 0.989 0.991 0.992 0.992 0.992 0.995 0.995 | 0
D11 | n=200 | d=9 | 0.895 | 0.821 0.845 0.869 0.893 0.905 0.905 0.940 | 0
D12 | n=672 | d=9 | 0.991 | 0.964 0.978 0.983 0.993 0.998 0.999 0.999 | 0

Failures of the current policy (first 3):
  none

Example traces (first start of the two lowest-scoring dev tasks). Each step: trial, chosen config (first 6 features), recorded score.
D02 (score 0.844; best possible normalized 1.000):
  init 1: x=[0.05, 0.25, 0.00, 0.00, 1.00, 1.00] y=0.731 (norm 0.486)
  init 2: x=[0.23, 0.39, 0.00, 0.00, 1.00, 1.00] y=0.753 (norm 0.792)
  init 3: x=[0.46, 0.00, 1.00, 0.80, 0.00, 0.00] y=0.71 (norm 0.194)
  init 4: x=[0.38, 0.00, 1.00, 0.40, 0.00, 0.00] y=0.734 (norm 0.528)
  init 5: x=[0.57, 0.00, 1.00, 1.00, 0.00, 0.00] y=0.709 (norm 0.181)
  trial 1: x=[0.39, 0.50, 0.00, 0.00, 1.00, 1.00] y=0.722 (norm 0.361)
  trial 2: x=[0.00, 0.00, 1.00, 0.00, 1.00, 0.00] y=0.746 (norm 0.694)
  trial 3: x=[0.00, 0.00, 1.00, 0.00, 1.00, 0.00] y=0.712 (norm 0.222)
  trial 4: x=[1.00, 0.00, 1.00, 0.00, 1.00, 0.00] y=0.744 (norm 0.667)
  trial 5: x=[0.00, 0.00, 1.00, 0.00, 1.00, 0.00] y=0.746 (norm 0.694)
  trial 6: x=[0.20, 0.94, 0.00, 0.00, 1.00, 1.00] y=0.7 (norm 0.056)
  trial 7: x=[0.23, 0.25, 0.00, 0.00, 1.00, 1.00] y=0.745 (norm 0.681)
  trial 8: x=[0.19, 0.40, 0.00, 0.00, 1.00, 1.00] y=0.756 (norm 0.833)
  trial 9: x=[0.36, 0.00, 1.00, 0.00, 1.00, 0.00] y=0.758 (norm 0.861)
  trial 10: x=[0.56, 0.00, 1.00, 0.00, 1.00, 0.00] y=0.745 (norm 0.681)
  trial 11: x=[0.24, 0.00, 1.00, 0.00, 1.00, 0.00] y=0.749 (norm 0.736)
  trial 12: x=[0.01, 0.43, 0.00, 0.00, 1.00, 1.00] y=0.751 (norm 0.764)
  trial 13: x=[0.56, 0.15, 0.00, 0.00, 1.00, 1.00] y=0.739 (norm 0.597)
  trial 14: x=[1.00, 0.00, 1.00, 0.00, 1.00, 0.00] y=0.733 (norm 0.514)
  trial 15: x=[0.13, 0.37, 0.00, 0.00, 1.00, 1.00] y=0.751 (norm 0.764)
  trial 16: x=[0.11, 0.48, 0.00, 0.00, 1.00, 1.00] y=0.732 (norm 0.500)
  trial 17: x=[0.99, 0.32, 0.00, 0.00, 1.00, 1.00] y=0.744 (norm 0.667)
  trial 18: x=[1.00, 0.39, 0.00, 0.00, 1.00, 1.00] y=0.747 (norm 0.708)
  trial 19: x=[1.00, 0.73, 0.00, 0.00, 1.00, 1.00] y=0.7 (norm 0.056)
  trial 20: x=[0.01, 0.36, 0.00, 0.00, 1.00, 1.00] y=0.749 (norm 0.736)
  trial 21: x=[0.01, 0.38, 0.00, 0.00, 1.00, 1.00] y=0.747 (norm 0.708)
  trial 22: x=[0.97, 0.39, 0.00, 0.00, 1.00, 1.00] y=0.746 (norm 0.694)
  trial 23: x=[0.99, 0.21, 0.00, 0.00, 1.00, 1.00] y=0.76 (norm 0.889)
  trial 24: x=[1.00, 0.20, 0.00, 0.00, 1.00, 1.00] y=0.757 (norm 0.847)
  trial 25: x=[0.96, 0.23, 0.00, 0.00, 1.00, 1.00] y=0.752 (norm 0.778)
D08 (score 1.000; best possible normalized 1.000):
  init 1: x=[0.01, 0.15] y=0.6533 (norm 0.000)
  init 2: x=[0.94, 0.00] y=1 (norm 1.000)
  init 3: x=[0.75, 0.00] y=0.6533 (norm 0.000)
  init 4: x=[0.76, 0.03] y=0.6533 (norm 0.000)
  init 5: x=[0.64, 0.00] y=0.6533 (norm 0.000)
  trial 1: x=[0.99, 0.00] y=0.6625 (norm 0.027)
  trial 2: x=[0.27, 0.95] y=0.6533 (norm 0.000)
  trial 3: x=[0.90, 0.62] y=0.6533 (norm 0.000)
  trial 4: x=[0.00, 0.00] y=0.6533 (norm 0.000)
  trial 5: x=[0.09, 0.80] y=0.6533 (norm 0.000)
  trial 6: x=[0.99, 0.45] y=0.6533 (norm 0.000)
  trial 7: x=[0.00, 0.00] y=0.866 (norm 0.614)
  trial 8: x=[0.00, 0.00] y=0.9995 (norm 0.999)
  trial 9: x=[0.01, 0.00] y=0.9995 (norm 0.999)
  trial 10: x=[0.01, 0.00] y=0.7568 (norm 0.299)
  trial 11: x=[0.01, 0.01] y=0.6533 (norm 0.000)
  trial 12: x=[0.22, 0.87] y=0.6533 (norm 0.000)
  trial 13: x=[0.99, 0.00] y=0.6533 (norm 0.000)
  trial 14: x=[0.01, 0.00] y=0.6533 (norm 0.000)
  trial 15: x=[0.09, 0.79] y=0.6533 (norm 0.000)
  trial 16: x=[0.98, 0.00] y=1 (norm 1.000)
  trial 17: x=[0.98, 0.00] y=1 (norm 1.000)
  trial 18: x=[0.98, 0.00] y=0.6533 (norm 0.000)
  trial 19: x=[0.98, 0.00] y=1 (norm 1.000)
  trial 20: x=[0.98, 0.00] y=0.6533 (norm 0.000)
  trial 21: x=[0.02, 0.00] y=0.6533 (norm 0.000)
  trial 22: x=[0.61, 0.85] y=0.6533 (norm 0.000)
  trial 23: x=[0.96, 0.00] y=0.6533 (norm 0.000)
  trial 24: x=[0.03, 0.00] y=0.999 (norm 0.997)
  trial 25: x=[0.03, 0.00] y=0.7872 (norm 0.386)
