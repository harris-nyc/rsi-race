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

Goal: raise the average anytime score on unseen tasks, not on the shown traces. Promotion needs a clear margin: fix a structural failure shared by a class of tasks, not constants.

1. Diagnose before editing.
- Rank tasks by lost score and longest stall; work on the largest. Is the loss early (weak first picks), late (stalls) or tied to a task shape?
- Count wasted trials (no gain over the incumbent) and ask where they went: regions holding few candidates (geometry over-weights empty space), box edges (extrapolated uncertainty), or beside the incumbent (too little exploration).
- Read printed coordinates against scores. Picks that print alike but score very differently mean noise or a feature scale hiding structure; a repeated floor value with rare high scores means a narrow good region. Decide which first.
- Fix crashes, timeouts and invalid indices before weak choices.
- Read per-task scores. Helping a few tasks a lot while hurting many a little is usually overfit.

2. One hypothesis, one coherent change, with a stated mechanism.
- Components: feature representation, score transform, surrogate and hyperparameters, acquisition, no-signal rule, safety fallback. Change one per revision and name it.
- Ledger. G1: probabilistic surrogate with expected improvement replaced nearest-neighbour greedy (promoted). G2: features replaced by per-column ranks among distinct values.
- Last revision promoted: keep it and test the weakest remaining component. Untested: noise handling (incumbent from the posterior mean, not the best noisy observation; wider nugget grid) and acquisition on floor plateaus.
- Last revision not promoted: do not rewrite. Try the milder form of the same idea (for G2: average raw and rank coordinates, or choose between them by marginal likelihood); revert only if traces show the idea was wrong.
- Prefer what generalizes: invariance to monotone rescaling of features and scores, calibrated uncertainty, robustness to ties, plateaus, outliers, duplicates, irrelevant dimensions.
- Do not tune constants to the shown tasks; justify each independently of them.

3. Write code that is correct without being run.
- Trace array shapes line by line; prefer closed-form steps and fixed-size searches over iterative optimizers.
- Estimate worst-case cost by counting array elements for the largest plausible rows x columns; guard costly steps with a size test and a cheaper path.
- Keep the safety net: always a valid index, deterministic given the seed.
- Report what was not tested.

4. Make a checkable prediction: which tasks or trial ranges improve, by how much, what would show the idea was wrong, where it may lose ground.

5. Maintain these instructions: update the ledger, delete what did not help.

=== CURRENT POLICY (policy.py) ===
"""Generation 2 search policy: Gaussian-process expected improvement on rank-warped features.

Structure kept from generation 1 (promoted): robust score transform, ARD Matern-5/2 GP with a
fixed-budget MAP fit, expected improvement, space filling when all scores tie, safety fallback.

The one change in this generation is the feature representation:

  * Generation 1 used the min-max scaled columns as given. When a column is skewed (for
    example a quantity that varies over orders of magnitude but is scaled linearly), most
    candidates crowd into a sliver of the axis. The GP then cannot resolve the structure
    inside that sliver (it lies below the smallest admissible lengthscale and is treated as
    noise), while the nearly empty remainder of the axis looks like a large unexplored volume
    and attracts exploration and space-filling picks.
  * Now every column is replaced by the rank of its value among the DISTINCT values of that
    column (observed and pending rows together), scaled to [0, 1]. This is invariant to any
    monotone rescaling of a feature: it recovers log-like scales, leaves evenly spaced grids,
    binary and one-hot columns exactly as they were, and gives every region a volume in
    proportion to the number of distinct settings it holds. Ranking among distinct values
    (not all rows) keeps a large block of identical values (such as an imputed inactive
    parameter) as a single level next to its neighbours instead of opening a gap.
  * The union of observed and pending rows is the same set at every call of an episode, so
    the warp is stable from trial to trial.
  * Cost guard: the warp needs one sort per column. If rows * columns exceeds 1.5 million
    elements the generation-1 min-max features are used instead, so the cost per decision
    stays bounded on very large tasks.

Unchanged components:
  * Scores: low outliers winsorized (median - 2 sd, three passes), then standardized.
  * Surrogate: zero-mean GP, Matern-5/2, one lengthscale per feature, nugget from a small
    grid, signal variance profiled out; MAP fit by an isotropic grid followed by
    coordinate-wise doubling/halving under a weak log-normal prior.
  * Acquisition: expected improvement over the best observed score (mean + sd if EI
    underflows everywhere).
  * All scores tied: pick the pending configuration farthest from every observed one (now
    measured in the rank-warped space).
  * Any numerical failure falls back to a seeded random valid index.

Constants are generic defaults, not tuned on the shown tasks:
  lengthscale prior centre 0.5*sqrt(d), prior sd 1.5 in log space, nugget grid
  1e-4/1e-2/1e-1, clip at 2 sd, values equal to 12 decimals count as the same level.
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
_MAX_RANK_ELEMS = 1500000                  # rows * columns above which the rank warp is skipped
_RANK_DECIMALS = 12                        # values equal to this many decimals are one level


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


def _minmax_features(Xo, Xp):
    """Generation-1 representation: drop constant columns, rescale the rest to [0, 1]."""
    lo = np.minimum(Xo.min(axis=0), Xp.min(axis=0))
    hi = np.maximum(Xo.max(axis=0), Xp.max(axis=0))
    span = hi - lo
    keep = span > 1e-12
    if not keep.any():
        return Xo[:, :0], Xp[:, :0]
    Fo = (Xo[:, keep] - lo[keep]) / span[keep]
    Fp = (Xp[:, keep] - lo[keep]) / span[keep]
    return Fo, Fp


def _rank_features(Xo, Xp):
    """Replace each column by the rank of its value among the column's distinct values.

    Ranks are scaled to [0, 1]; columns with a single distinct value are dropped.
    Returns (features of observed rows, features of pending rows).
    """
    k = Xo.shape[0]
    Z = np.vstack([Xo, Xp])                                  # (k + m, d)
    n, d = Z.shape
    out = np.empty((n, d), dtype=float)
    keep = np.zeros(d, dtype=bool)
    for j in range(d):
        col = np.round(Z[:, j], _RANK_DECIMALS)
        uniq, inv = np.unique(col, return_inverse=True)
        q = int(uniq.shape[0])
        if q < 2:
            continue
        out[:, j] = np.asarray(inv, dtype=float).reshape(-1) / float(q - 1)
        keep[j] = True
    out = out[:, keep]
    return out[:k], out[k:]


def _features(Xo, Xp):
    """Rank-warped features when affordable, min-max features otherwise."""
    rows = Xo.shape[0] + Xp.shape[0]
    cols = max(int(Xo.shape[1]), 1)
    if rows * cols <= _MAX_RANK_ELEMS:
        try:
            Fo, Fp = _rank_features(Xo, Xp)
            if np.isfinite(Fo).all() and np.isfinite(Fp).all():
                return Fo, Fp
        except Exception:
            pass
    return _minmax_features(Xo, Xp)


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

    Fo, Fp = _features(Xo, Xp)
    if Fo.shape[1] == 0 or Fp.shape[0] != Xp.shape[0]:
        pick = int(rng.integers(Xp.shape[0]))
    else:
        z, has_signal = _transform(y)
        if has_signal:
            score = _gp_ei(Fo, z, Fp)
        else:
            score = _sqdist(Fp, Fo).min(axis=1)             # space filling when all scores tie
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
Current policy: mean dev score 0.9566 over 12 tasks x 3 starts. Policy failures: 0 episodes. CPU/decision mean 0.003s, max 0.011s.
Branch history: G1 promoted; G2 promoted; G3 rejected; G4 rejected
Previous attempts in this line of work (what was tried, in the proposer's own words):
  G2 promoted (dev 0.9566): Failure: features arrive min-max scaled, so a skewed column crowds most candidates into a sliver of its axis. In the D08 trace, picks that print identically (x about [0.98, 0.00]) alternate between 1.0 and the floor 0.653. That structure sits below the smallest lengthscale the GP may use (centre/32), so it is fitted as noise. Meanwhile 7 of 25 trials go to the nearly empty x2 > 0.4 region and all 
  G3 rejected (dev 0.9520): Failure: the acquisition treats residual scatter as measurement error, but every result is a table lookup, so scatter is attainable upside. EI compared the best recorded score with the latent mean and latent variance only. Once the best region is sampled, its latent variance collapses and EI moves to unexplored corners. In the D02 trace, trials 5, 9, 24 and 25 go to edges and score norm 0.06-0.25,
  G4 rejected (dev 0.9566): Failure: the joint ARD kernel has to relearn each one-coordinate effect at every combination of the other coordinates. D02 (d=8): x2=0.54 scored norm 0.15 and x2=1.00 scored 0.06, yet trials 9 and 24 go to x2=0.77 and 0.98 at another x1 (0.08, 0.06). 9 of 25 trials explore and none improves; all four gains come from picks near earlier good points. D11 (d=9): picks with x4>=0.41 return exactly 0.71
Previous attempt: rejected. valid but did not beat the current policy on held-out selection tasks
  Its dev score was 0.9566; policy failures 0.

Per task (alias | n configs | d features | mean score | incumbent after trials 1,3,5,10,15,20,25,... averaged over starts | failures):
D01 | n=296 | d=3 | 0.980 | 0.832 0.936 0.947 1.000 1.000 1.000 1.000 | 0
D02 | n=9874 | d=8 | 0.824 | 0.769 0.778 0.787 0.824 0.843 0.843 0.856 | 0
D03 | n=5971 | d=6 | 0.937 | 0.709 0.794 0.879 0.984 0.984 0.984 0.984 | 0
D04 | n=970 | d=6 | 0.977 | 0.955 0.955 0.955 0.955 0.992 1.000 1.000 | 0
D05 | n=99 | d=2 | 0.937 | 0.123 0.789 1.000 1.000 1.000 1.000 1.000 | 0
D06 | n=112 | d=8 | 0.997 | 0.975 0.981 1.000 1.000 1.000 1.000 1.000 | 0
D07 | n=8793 | d=10 | 0.947 | 0.795 0.897 0.897 0.956 0.967 0.974 0.985 | 0
D08 | n=483 | d=2 | 1.000 | 1.000 1.000 1.000 1.000 1.000 1.000 1.000 | 0
D09 | n=2618 | d=18 | 0.994 | 0.992 0.992 0.992 0.995 0.996 0.996 0.996 | 0
D10 | n=1979 | d=10 | 0.991 | 0.982 0.984 0.989 0.992 0.993 0.994 0.994 | 0
D11 | n=200 | d=9 | 0.900 | 0.821 0.821 0.881 0.905 0.929 0.929 0.929 | 0
D12 | n=672 | d=9 | 0.995 | 0.968 0.987 0.996 0.997 0.998 0.998 0.998 | 0

Failures of the current policy (first 3):
  none

Example traces (first start of the two lowest-scoring dev tasks). Each step: trial, chosen config (first 6 features), recorded score.
D02 (score 0.823; best possible normalized 1.000):
  init 1: x=[0.05, 0.25, 0.00, 0.00, 1.00, 1.00] y=0.731 (norm 0.486)
  init 2: x=[0.23, 0.39, 0.00, 0.00, 1.00, 1.00] y=0.753 (norm 0.792)
  init 3: x=[0.46, 0.00, 1.00, 0.80, 0.00, 0.00] y=0.71 (norm 0.194)
  init 4: x=[0.38, 0.00, 1.00, 0.40, 0.00, 0.00] y=0.734 (norm 0.528)
  init 5: x=[0.57, 0.00, 1.00, 1.00, 0.00, 0.00] y=0.709 (norm 0.181)
  trial 1: x=[0.39, 0.54, 0.00, 0.00, 1.00, 1.00] y=0.707 (norm 0.153)
  trial 2: x=[0.78, 0.36, 0.00, 0.00, 1.00, 1.00] y=0.749 (norm 0.736)
  trial 3: x=[0.02, 0.37, 0.00, 0.00, 1.00, 1.00] y=0.749 (norm 0.736)
  trial 4: x=[0.00, 0.00, 1.00, 0.00, 1.00, 0.00] y=0.712 (norm 0.222)
  trial 5: x=[0.98, 1.00, 0.00, 0.00, 1.00, 1.00] y=0.7 (norm 0.056)
  trial 6: x=[1.00, 0.41, 0.00, 0.00, 1.00, 1.00] y=0.742 (norm 0.639)
  trial 7: x=[1.00, 0.00, 1.00, 0.00, 1.00, 0.00] y=0.744 (norm 0.667)
  trial 8: x=[0.00, 0.00, 1.00, 0.00, 1.00, 0.00] y=0.746 (norm 0.694)
  trial 9: x=[0.00, 0.77, 0.00, 0.00, 1.00, 1.00] y=0.702 (norm 0.083)
  trial 10: x=[0.01, 0.36, 0.00, 0.00, 1.00, 1.00] y=0.749 (norm 0.736)
  trial 11: x=[0.02, 0.40, 0.00, 0.00, 1.00, 1.00] y=0.752 (norm 0.778)
  trial 12: x=[0.91, 0.15, 0.00, 0.00, 1.00, 1.00] y=0.754 (norm 0.806)
  trial 13: x=[0.04, 0.15, 0.00, 0.00, 1.00, 1.00] y=0.728 (norm 0.444)
  trial 14: x=[1.00, 0.20, 0.00, 0.00, 1.00, 1.00] y=0.757 (norm 0.847)
  trial 15: x=[1.00, 0.18, 0.00, 0.00, 1.00, 1.00] y=0.756 (norm 0.833)
  trial 16: x=[0.97, 0.25, 0.00, 0.00, 1.00, 1.00] y=0.734 (norm 0.528)
  trial 17: x=[0.98, 0.18, 0.00, 0.00, 1.00, 1.00] y=0.757 (norm 0.847)
  trial 18: x=[0.86, 0.19, 0.00, 0.00, 1.00, 1.00] y=0.757 (norm 0.847)
  trial 19: x=[1.00, 0.00, 1.00, 0.00, 1.00, 0.00] y=0.733 (norm 0.514)
  trial 20: x=[0.94, 0.19, 0.00, 0.00, 1.00, 1.00] y=0.755 (norm 0.819)
  trial 21: x=[0.98, 0.19, 0.00, 0.00, 1.00, 1.00] y=0.753 (norm 0.792)
  trial 22: x=[0.81, 0.18, 0.00, 0.00, 1.00, 1.00] y=0.758 (norm 0.861)
  trial 23: x=[0.77, 0.18, 0.00, 0.00, 1.00, 1.00] y=0.759 (norm 0.875)
  trial 24: x=[0.01, 0.98, 0.00, 0.00, 1.00, 1.00] y=0.7 (norm 0.056)
  trial 25: x=[1.00, 0.00, 1.00, 0.40, 0.00, 0.00] y=0.714 (norm 0.250)
D11 (score 0.947; best possible normalized 1.000):
  init 1: x=[0.32, 0.00, 0.00, 0.28, 0.13, 1.00] y=0.705 (norm 0.571)
  init 2: x=[0.85, 0.00, 0.00, 0.37, 0.81, 1.00] y=0.7084 (norm 0.643)
  init 3: x=[0.74, 0.00, 0.01, 0.35, 0.10, 0.00] y=0.7153 (norm 0.786)
  init 4: x=[0.20, 0.00, 0.00, 0.23, 0.86, 1.00] y=0.717 (norm 0.821)
  init 5: x=[0.62, 0.00, 0.01, 0.10, 0.88, 1.00] y=0.6775 (norm 0.000)
  trial 1: x=[0.36, 0.00, 0.00, 0.37, 0.68, 0.00] y=0.6998 (norm 0.464)
  trial 2: x=[0.85, 0.00, 0.00, 0.23, 0.03, 0.00] y=0.7101 (norm 0.679)
  trial 3: x=[0.06, 0.00, 0.00, 0.30, 0.50, 1.00] y=0.7067 (norm 0.607)
  trial 4: x=[0.98, 0.00, 0.00, 0.15, 0.96, 1.00] y=0.7221 (norm 0.929)
  trial 5: x=[0.98, 0.00, 0.00, 0.06, 0.51, 1.00] y=0.7187 (norm 0.857)
  trial 6: x=[0.33, 0.00, 0.01, 0.40, 0.93, 0.00] y=0.693 (norm 0.321)
  trial 7: x=[0.00, 1.00, 0.00, 0.34, 0.20, 1.00] y=0.7101 (norm 0.679)
  trial 8: x=[0.83, 0.00, 0.00, 0.51, 0.35, 1.00] y=0.7136 (norm 0.750)
  trial 9: x=[0.26, 0.00, 0.00, 0.54, 0.01, 0.00] y=0.7136 (norm 0.750)
  trial 10: x=[0.90, 0.00, 0.01, 0.45, 0.08, 1.00] y=0.7136 (norm 0.750)
  trial 11: x=[0.39, 0.00, 0.01, 0.50, 0.04, 1.00] y=0.7136 (norm 0.750)
  trial 12: x=[0.89, 0.00, 0.00, 0.57, 0.71, 0.00] y=0.7136 (norm 0.750)
  trial 13: x=[0.71, 0.00, 0.00, 0.24, 0.95, 1.00] y=0.7153 (norm 0.786)
  trial 14: x=[0.59, 0.00, 0.00, 0.21, 0.35, 0.00] y=0.7221 (norm 0.929)
  trial 15: x=[0.14, 0.00, 0.00, 0.06, 0.63, 0.00] y=0.7256 (norm 1.000)
  trial 16: x=[0.34, 0.00, 0.00, 0.06, 0.67, 0.00] y=0.7015 (norm 0.500)
  trial 17: x=[0.84, 0.00, 0.00, 0.34, 0.96, 1.00] y=0.6947 (norm 0.357)
  trial 18: x=[0.09, 0.00, 0.00, 0.53, 0.24, 0.00] y=0.7136 (norm 0.750)
  trial 19: x=[0.36, 0.00, 0.00, 0.06, 0.32, 1.00] y=0.7238 (norm 0.964)
  trial 20: x=[0.57, 0.00, 0.00, 0.19, 0.03, 1.00] y=0.6947 (norm 0.357)
  trial 21: x=[0.12, 0.00, 0.00, 0.59, 0.08, 0.00] y=0.7136 (norm 0.750)
  trial 22: x=[0.57, 0.00, 0.00, 0.37, 0.02, 1.00] y=0.7136 (norm 0.750)
  trial 23: x=[0.83, 0.00, 0.00, 0.06, 0.01, 0.00] y=0.6998 (norm 0.464)
  trial 24: x=[0.24, 0.00, 0.00, 0.41, 0.01, 0.00] y=0.7136 (norm 0.750)
  trial 25: x=[0.90, 0.00, 0.00, 0.57, 0.56, 0.00] y=0.7136 (norm 0.750)
