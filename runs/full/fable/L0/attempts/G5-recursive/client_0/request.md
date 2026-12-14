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

Goal of each revision: raise the average anytime score on unseen tasks, not on the traces you were shown. The score is the mean incumbent over all trials, so early picks count most.

1. Diagnose before editing.
   - Locate the loss: early trials (weak first picks), late trials (stalls), or task shapes (many vs few configurations or dimensions, flat, tied or two-level score distributions, low outliers).
   - Read the traces step by step. Ask of each pick: was it informed by the data so far? Flag (a) picks inside regions already shown to be bad, (b) repeated picks returning a value already seen many times, (c) picks decided by a tie-break rather than by the model, (d) picks at extreme corners with no supporting trend.
   - Check the fallback path: if development scores look like the previous policy, the new code may be raising and silently falling back. Compare CPU per decision with what the new method should cost.
   - Separate failures (crashes, timeouts, invalid indices) from weak choices. Fix failures first.
   - Use per-task scores, not only the mean. A gain on few tasks with small losses on many is usually overfit.

2. One hypothesis, one coherent change.
   - State the mechanism: why should this find good configurations earlier?
   - If the last revision was promoted, refine its weakest component. If it was not, decide from the evidence whether the idea was wrong or the implementation was, and say which.
   - Candidate components to examine one at a time: output transform (outliers, ties, skew), surrogate prior strength with very few observations, noise handling and the choice of incumbent, exploration level given the short budget, behaviour when all observed scores are equal, duplicate or near-duplicate configurations.
   - Do not tune constants to the shown tasks. Justify every constant with an argument that would hold on unseen search spaces.

3. Write code that is right without being run.
   - You may have no way to execute code. Desk-check every array shape, every division and square root, and every branch for the smallest and largest inputs.
   - Keep a guarded fallback so an exception never ends an episode, and always return a valid index.
   - Prefer fixed evaluation counts over open-ended optimizers so cost is predictable. Keep cost linear in pending rows and well inside the CPU limit; keep the result deterministic given the seed.

4. Make a checkable prediction.
   - Name the tasks or trial ranges that should improve, by roughly how much, the expected CPU per decision, and the result that would show the idea was wrong.
   - State plainly what was not verified.

5. Improve these instructions only where the evidence shows the process itself failed (a failure mode the strategy did not prompt you to check). Keep them general, short and free of task-specific facts.

=== CURRENT POLICY (policy.py) ===
"""Generation 1 search policy: Gaussian-process expected improvement (NumPy, optional SciPy).

Replaces the 1-nearest-neighbour greedy rule. That rule gave every untried configuration in
the incumbent's neighbourhood the same prediction, broke the tie at random, and had no notion
of uncertainty or trend, so it stalled on plateaus and re-sampled regions already known to be bad.

Model
  * Inputs: constant columns dropped; remaining columns used as given (already in [0, 1]).
  * Outputs: low outliers clipped at median - 3 robust sigmas, then standardized.
  * Kernel: Matern-5/2 with one lengthscale per dimension (ARD), homoscedastic noise.
  * Hyperparameters: MAP estimate. Log-normal lengthscale prior whose median grows with
    sqrt(d) so the prior correlation between random points does not depend on dimension;
    weak priors on noise and amplitude. Fitted by an isotropic grid followed by a few
    coordinate sweeps (derivative-free, fixed evaluation count, deterministic).
Acquisition
  * Expected improvement over the best posterior mean at the observed points, evaluated on
    every pending row (cost linear in pending rows).
  * If all observed scores are equal, choose the pending row with the largest posterior
    variance (what EI reduces to on flat data).
Safety
  * Any exception falls back to the previous 1-nearest-neighbour rule, then to index 0.

Constants are set from general reasoning (see comments), not tuned on the shown tasks.
"""
import math

import numpy as np

try:
    from scipy.special import ndtr as _ndtr
except Exception:  # SciPy missing or broken: use math.erfc instead
    _ndtr = None

SQRT2 = math.sqrt(2.0)
SQRT5 = math.sqrt(5.0)
SQRT2PI = math.sqrt(2.0 * math.pi)

# Lengthscale prior: log ls ~ N(0.5*log(d) - 0.5, LS_PRIOR_SD^2). Random points in [0,1]^d have
# squared distance about d/6, so ls proportional to sqrt(d) keeps prior correlation near 0.75.
LS_PRIOR_SD = 1.0
LS_LOG_MIN = math.log(0.05)
LS_LOG_MAX = math.log(50.0)
ISO_OFFSETS = (-1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5)
SWEEP_STEPS = (0.7, 0.7, 0.35)

# Noise-to-signal ratio grid (table lookups are repeatable, but the response is not smooth).
LOG_ETA_GRID = tuple(math.log(v) for v in (1e-4, 1e-3, 1e-2, 1e-1))
LOG_ETA_MU = math.log(1e-3)
LOG_ETA_SD = 2.5

# Amplitude (signal variance, in standardized units): 1-D grid, weak prior centred on 1.
LOG_S2_GRID = np.linspace(-6.9, 6.9, 47)
LOG_S2_SD = 3.0

JITTER = 1e-8
CHUNK = 20000


def _norm_cdf(z):
    if _ndtr is not None:
        return _ndtr(z)
    flat = np.asarray(z, dtype=float).ravel()
    out = np.array([0.5 * math.erfc(-v / SQRT2) for v in flat.tolist()], dtype=float)
    return out.reshape(np.shape(z))


def _matern52(r2):
    r2 = np.maximum(r2, 0.0)
    r = np.sqrt(r2)
    return (1.0 + SQRT5 * r + (5.0 / 3.0) * r2) * np.exp(-SQRT5 * r)


def _ls_prior_mean(dd):
    return 0.5 * math.log(dd) - 0.5


def _standardize(y):
    """Clip low outliers, standardize. Returns (z, flat_flag)."""
    y = np.array(y, dtype=float).ravel()
    n = y.shape[0]
    med = float(np.median(y))
    s = 1.4826 * float(np.median(np.abs(y - med)))
    if not s > 0.0:
        s = float(y.std())
    if s > 0.0:
        y = np.maximum(y, med - 3.0 * s)
    mean = float(y.mean())
    sd = float(y.std())
    if not sd > 1e-12 * (1.0 + abs(mean)):
        return np.zeros(n), True
    return (y - mean) / sd, False


def _objective(log_ls, log_eta, D, z, mu_ls):
    """Negative log posterior (up to a constant) and the best amplitude on the grid."""
    n = z.shape[0]
    w = np.exp(-2.0 * log_ls)
    C = _matern52(np.tensordot(w, D, axes=1))
    A = C + (math.exp(log_eta) + JITTER) * np.eye(n)
    try:
        L = np.linalg.cholesky(A)
        u = np.linalg.solve(L, z)
    except np.linalg.LinAlgError:
        return np.inf, 1.0
    q = float(u @ u)
    logdet = 2.0 * float(np.log(np.diag(L)).sum())
    vals = 0.5 * (q * np.exp(-LOG_S2_GRID) + n * LOG_S2_GRID)
    vals = vals + LOG_S2_GRID ** 2 / (2.0 * LOG_S2_SD ** 2)
    i = int(np.argmin(vals))
    f = float(vals[i]) + 0.5 * logdet
    f += float(((log_ls - mu_ls) ** 2).sum()) / (2.0 * LS_PRIOR_SD ** 2)
    f += (log_eta - LOG_ETA_MU) ** 2 / (2.0 * LOG_ETA_SD ** 2)
    if not math.isfinite(f):
        return np.inf, 1.0
    return f, float(math.exp(float(LOG_S2_GRID[i])))


def _fit(D, z, dd):
    """Isotropic grid, then coordinate sweeps over per-dimension lengthscales and noise."""
    mu_ls = _ls_prior_mean(dd)
    best_f = np.inf
    best_ls = np.full(dd, min(max(mu_ls, LS_LOG_MIN), LS_LOG_MAX))
    best_eta = LOG_ETA_GRID[1]
    for t in ISO_OFFSETS:
        ls = np.full(dd, min(max(mu_ls + t, LS_LOG_MIN), LS_LOG_MAX))
        for le in LOG_ETA_GRID:
            f, _ = _objective(ls, le, D, z, mu_ls)
            if f < best_f:
                best_f, best_ls, best_eta = f, ls, le
    if not math.isfinite(best_f):
        return best_ls, best_eta
    if dd <= 60:
        steps = SWEEP_STEPS
    elif dd <= 200:
        steps = SWEEP_STEPS[:1]
    else:
        steps = ()
    for step in steps:
        for j in range(dd):
            base = float(best_ls[j])
            for sgn in (1.0, -1.0):
                v = min(max(base + sgn * step, LS_LOG_MIN), LS_LOG_MAX)
                if v == base:
                    continue
                cand = best_ls.copy()
                cand[j] = v
                f, _ = _objective(cand, best_eta, D, z, mu_ls)
                if f < best_f - 1e-9:
                    best_f, best_ls = f, cand
                    break
        for le in LOG_ETA_GRID:
            if le == best_eta:
                continue
            f, _ = _objective(best_ls, le, D, z, mu_ls)
            if f < best_f - 1e-9:
                best_f, best_eta = f, le
    return best_ls, best_eta


def _pick(score, rng):
    score = np.where(np.isfinite(score), score, -np.inf)
    mx = float(score.max())
    if not math.isfinite(mx):
        return int(rng.integers(len(score)))
    cand = np.flatnonzero(score >= mx - 1e-12 * abs(mx))
    if len(cand) <= 1:
        return int(np.argmax(score))
    return int(cand[int(rng.integers(len(cand)))])


def _gp_suggest(Xo, y, Xp, rng):
    m = Xp.shape[0]
    lo = np.minimum(Xo.min(axis=0), Xp.min(axis=0))
    hi = np.maximum(Xo.max(axis=0), Xp.max(axis=0))
    keep = (hi - lo) > 1e-12
    dd = int(keep.sum())
    if dd == 0:
        return int(rng.integers(m))
    Xo = np.ascontiguousarray(Xo[:, keep])
    Xp = Xp[:, keep]
    z, flat = _standardize(y)
    n = z.shape[0]
    mu_ls = _ls_prior_mean(dd)

    if flat:
        log_ls = np.full(dd, min(max(mu_ls, LS_LOG_MIN), LS_LOG_MAX))
        log_eta = LOG_ETA_GRID[1]
        s2 = 1.0
    else:
        diff = Xo[:, None, :] - Xo[None, :, :]
        D = np.ascontiguousarray(np.transpose(diff * diff, (2, 0, 1)))
        log_ls, log_eta = _fit(D, z, dd)
        _, s2 = _objective(log_ls, log_eta, D, z, mu_ls)

    inv_ls = np.exp(-log_ls)
    Ao = Xo * inv_ls
    so = (Ao * Ao).sum(axis=1)
    C = _matern52(so[:, None] + so[None, :] - 2.0 * (Ao @ Ao.T))
    A = C + (math.exp(log_eta) + JITTER) * np.eye(n)
    L = np.linalg.cholesky(A)
    Linv = np.linalg.solve(L, np.eye(n))
    alpha = Linv.T @ (Linv @ z)
    best = float((C @ alpha).max())

    mu_all = np.zeros(m)
    sd_all = np.zeros(m)
    for start in range(0, m, CHUNK):
        stop = min(start + CHUNK, m)
        B = Xp[start:stop] * inv_ls
        sb = (B * B).sum(axis=1)
        Ks = _matern52(sb[:, None] + so[None, :] - 2.0 * (B @ Ao.T))
        V = Ks @ Linv.T
        var = s2 * np.maximum(1.0 - (V * V).sum(axis=1), 1e-12)
        sd_all[start:stop] = np.sqrt(var)
        if not flat:
            mu_all[start:stop] = Ks @ alpha

    if flat:
        return _pick(sd_all, rng)

    zz = (mu_all - best) / sd_all
    ei = sd_all * (zz * _norm_cdf(zz) + np.exp(-0.5 * zz * zz) / SQRT2PI)
    ei = np.where(np.isfinite(ei), ei, -np.inf)
    if not float(ei.max()) > 1e-150:
        # EI has underflowed everywhere; its ordering is then governed by the z-score.
        return _pick(zz, rng)
    return _pick(ei, rng)


def _nn_fallback(Xo, y, Xp, rng):
    d = (Xp * Xp).sum(1)[:, None] + (Xo * Xo).sum(1)[None, :] - 2.0 * Xp @ Xo.T
    pred = y[np.argmin(d, axis=1)]
    pred = pred + 1e-12 * rng.random(len(pred))
    return int(np.argmax(pred))


def suggest(X_observed, y_observed, X_pending, seed):
    Xp = np.asarray(X_pending, dtype=float)
    if Xp.ndim != 2:
        Xp = Xp.reshape(len(Xp), -1)
    m = int(Xp.shape[0])
    if m <= 1:
        return 0
    try:
        rng = np.random.default_rng(seed)
    except Exception:
        rng = np.random.default_rng(abs(int(seed)))
    idx = None
    try:
        Xo = np.asarray(X_observed, dtype=float)
        if Xo.ndim != 2:
            Xo = Xo.reshape(len(Xo), -1)
        Xo = np.nan_to_num(Xo, nan=0.5, posinf=1.0, neginf=0.0)
        Xp = np.nan_to_num(Xp, nan=0.5, posinf=1.0, neginf=0.0)
        y = np.array(y_observed, dtype=float).ravel()
        fin = np.isfinite(y)
        if not fin.any():
            y = np.zeros(len(y))
        elif not fin.all():
            y[~fin] = y[fin].min()
        try:
            idx = _gp_suggest(Xo, y, Xp, rng)
        except Exception:
            idx = None
        if idx is None or not (0 <= int(idx) < m):
            idx = _nn_fallback(Xo, y, Xp, rng)
    except Exception:
        idx = 0
    idx = int(idx)
    if idx < 0 or idx >= m:
        idx = 0
    return idx

DEVELOPMENT EVIDENCE (dev tasks only; these tasks are never used for selection or test)
Current policy: mean dev score 0.9382 over 12 tasks x 3 starts. Policy failures: 0 episodes. CPU/decision mean 0.004s, max 0.009s.
Branch history: G1 promoted; G2 rejected; G3 rejected; G4 rejected
Previous attempts in this line of work (what was tried, in the proposer's own words):
  G2 rejected (dev 0.9407): Failure: EI is computed against the best posterior mean at observed points. When noise is fitted high, the best recorded score is smoothed away and the threshold falls to the level of a well-sampled plateau, so points predicted at that level keep z near 0 and positive EI. D11 trace: 16 of 25 picks returned exactly 0.7136, below the 0.717 recorded at the start, and the incumbent never moved; picks 
  G3 rejected (dev 0.9410): Failure: in the D11 trace 16 of 25 picks returned exactly 0.7136, below the 0.717 recorded at the start, and the incumbent never moved. D08 also stalls for 10 trials; I only infer the same cause there, as no trace was shown. The GP assumes a continuous response with equal noise everywhere. The table instead has regimes where many different configurations return one identical value. A pick landing 
  G4 rejected (dev 0.9506): Failure: in the D11 trace, two of the six shown feature columns are unusable by the surrogate. The second reads 0.00 in 29 of 30 shown rows and the third only 0.00-0.01, although every column spans [0,1]. Such columns are crowded near 0 by min-max scaling of a skewed raw unit. With a lengthscale floor of 0.05 the GP treats those rows as identical in these columns. 16 of 25 picks then returned the 
Previous attempt: rejected. valid but did not beat the current policy on held-out selection tasks
  Its dev score was 0.9506; policy failures 0.

Per task (alias | n configs | d features | mean score | incumbent after trials 1,3,5,10,15,20,25,... averaged over starts | failures):
D01 | n=296 | d=3 | 0.984 | 0.852 0.926 0.965 1.000 1.000 1.000 1.000 | 0
D02 | n=9874 | d=8 | 0.821 | 0.769 0.769 0.769 0.810 0.833 0.861 0.880 | 0
D03 | n=5971 | d=6 | 0.944 | 0.741 0.794 0.883 0.988 1.000 1.000 1.000 | 0
D04 | n=970 | d=6 | 0.975 | 0.910 0.910 0.910 0.985 1.000 1.000 1.000 | 0
D05 | n=99 | d=2 | 0.935 | 0.333 0.719 1.000 1.000 1.000 1.000 1.000 | 0
D06 | n=112 | d=8 | 0.999 | 0.972 1.000 1.000 1.000 1.000 1.000 1.000 | 0
D07 | n=8793 | d=10 | 0.948 | 0.836 0.863 0.900 0.965 0.966 0.985 0.985 | 0
D08 | n=483 | d=2 | 0.854 | 0.667 0.667 0.667 0.676 1.000 1.000 1.000 | 0
D09 | n=2618 | d=18 | 0.992 | 0.982 0.982 0.987 0.995 0.995 0.995 0.995 | 0
D10 | n=1979 | d=10 | 0.993 | 0.982 0.991 0.991 0.994 0.994 0.996 0.996 | 0
D11 | n=200 | d=9 | 0.825 | 0.821 0.821 0.821 0.821 0.821 0.833 0.833 | 0
D12 | n=672 | d=9 | 0.990 | 0.965 0.970 0.982 0.989 0.995 0.996 0.998 | 0

Failures of the current policy (first 3):
  none

Example traces (first start of the two lowest-scoring dev tasks). Each step: trial, chosen config (first 6 features), recorded score.
D02 (score 0.854; best possible normalized 1.000):
  init 1: x=[0.05, 0.25, 0.00, 0.00, 1.00, 1.00] y=0.731 (norm 0.486)
  init 2: x=[0.23, 0.39, 0.00, 0.00, 1.00, 1.00] y=0.753 (norm 0.792)
  init 3: x=[0.46, 0.00, 1.00, 0.80, 0.00, 0.00] y=0.71 (norm 0.194)
  init 4: x=[0.38, 0.00, 1.00, 0.40, 0.00, 0.00] y=0.734 (norm 0.528)
  init 5: x=[0.57, 0.00, 1.00, 1.00, 0.00, 0.00] y=0.709 (norm 0.181)
  trial 1: x=[0.51, 0.61, 0.00, 0.00, 1.00, 1.00] y=0.701 (norm 0.069)
  trial 2: x=[0.21, 0.00, 1.00, 0.00, 1.00, 0.00] y=0.716 (norm 0.278)
  trial 3: x=[0.21, 0.99, 0.00, 0.00, 1.00, 1.00] y=0.7 (norm 0.056)
  trial 4: x=[0.00, 0.00, 1.00, 0.00, 1.00, 0.00] y=0.746 (norm 0.694)
  trial 5: x=[1.00, 0.00, 1.00, 0.00, 1.00, 0.00] y=0.744 (norm 0.667)
  trial 6: x=[0.00, 0.00, 1.00, 0.00, 1.00, 0.00] y=0.746 (norm 0.694)
  trial 7: x=[1.00, 0.36, 0.00, 0.00, 1.00, 1.00] y=0.75 (norm 0.750)
  trial 8: x=[0.01, 0.38, 0.00, 0.00, 1.00, 1.00] y=0.747 (norm 0.708)
  trial 9: x=[1.00, 0.39, 0.00, 0.00, 1.00, 1.00] y=0.747 (norm 0.708)
  trial 10: x=[0.55, 0.36, 0.00, 0.00, 1.00, 1.00] y=0.76 (norm 0.889)
  trial 11: x=[1.00, 0.00, 1.00, 0.40, 0.00, 0.00] y=0.714 (norm 0.250)
  trial 12: x=[0.53, 0.35, 0.00, 0.00, 1.00, 1.00] y=0.758 (norm 0.861)
  trial 13: x=[0.52, 0.36, 0.00, 0.00, 1.00, 1.00] y=0.757 (norm 0.847)
  trial 14: x=[0.70, 0.29, 0.00, 0.00, 1.00, 1.00] y=0.757 (norm 0.847)
  trial 15: x=[0.99, 0.16, 0.00, 0.00, 1.00, 1.00] y=0.751 (norm 0.764)
  trial 16: x=[0.63, 0.34, 0.00, 0.00, 1.00, 1.00] y=0.751 (norm 0.764)
  trial 17: x=[0.99, 0.27, 0.00, 0.00, 1.00, 1.00] y=0.737 (norm 0.569)
  trial 18: x=[0.96, 0.34, 0.00, 0.00, 1.00, 1.00] y=0.748 (norm 0.722)
  trial 19: x=[0.95, 0.35, 0.00, 0.00, 1.00, 1.00] y=0.745 (norm 0.681)
  trial 20: x=[0.01, 0.35, 0.00, 0.00, 1.00, 1.00] y=0.745 (norm 0.681)
  trial 21: x=[0.49, 0.37, 0.00, 0.00, 1.00, 1.00] y=0.76 (norm 0.889)
  trial 22: x=[0.51, 0.38, 0.00, 0.00, 1.00, 1.00] y=0.757 (norm 0.847)
  trial 23: x=[0.69, 0.15, 0.00, 0.00, 1.00, 1.00] y=0.75 (norm 0.750)
  trial 24: x=[0.48, 0.37, 0.00, 0.00, 1.00, 1.00] y=0.759 (norm 0.875)
  trial 25: x=[0.53, 0.38, 0.00, 0.00, 1.00, 1.00] y=0.757 (norm 0.847)
D11 (score 0.821; best possible normalized 1.000):
  init 1: x=[0.32, 0.00, 0.00, 0.28, 0.13, 1.00] y=0.705 (norm 0.571)
  init 2: x=[0.85, 0.00, 0.00, 0.37, 0.81, 1.00] y=0.7084 (norm 0.643)
  init 3: x=[0.74, 0.00, 0.01, 0.35, 0.10, 0.00] y=0.7153 (norm 0.786)
  init 4: x=[0.20, 0.00, 0.00, 0.23, 0.86, 1.00] y=0.717 (norm 0.821)
  init 5: x=[0.62, 0.00, 0.01, 0.10, 0.88, 1.00] y=0.6775 (norm 0.000)
  trial 1: x=[0.03, 0.00, 0.00, 0.27, 0.43, 1.00] y=0.6895 (norm 0.250)
  trial 2: x=[0.12, 0.00, 0.00, 0.59, 0.08, 0.00] y=0.7136 (norm 0.750)
  trial 3: x=[0.93, 0.00, 0.00, 0.53, 0.78, 0.00] y=0.7136 (norm 0.750)
  trial 4: x=[0.12, 0.00, 0.00, 0.50, 0.95, 0.00] y=0.6981 (norm 0.429)
  trial 5: x=[0.90, 0.00, 0.00, 0.27, 0.04, 0.00] y=0.7118 (norm 0.714)
  trial 6: x=[0.73, 0.00, 0.00, 0.59, 0.12, 0.00] y=0.7136 (norm 0.750)
  trial 7: x=[0.00, 1.00, 0.00, 0.34, 0.20, 1.00] y=0.7101 (norm 0.679)
  trial 8: x=[0.85, 0.00, 0.00, 0.23, 0.03, 0.00] y=0.7101 (norm 0.679)
  trial 9: x=[0.26, 0.00, 0.00, 0.54, 0.01, 0.00] y=0.7136 (norm 0.750)
  trial 10: x=[0.83, 0.00, 0.00, 0.06, 0.01, 0.00] y=0.6998 (norm 0.464)
  trial 11: x=[0.67, 0.00, 0.00, 0.57, 0.14, 0.00] y=0.7136 (norm 0.750)
  trial 12: x=[0.90, 0.00, 0.00, 0.57, 0.56, 0.00] y=0.7136 (norm 0.750)
  trial 13: x=[0.09, 0.00, 0.00, 0.59, 0.71, 0.00] y=0.7136 (norm 0.750)
  trial 14: x=[0.06, 0.00, 0.00, 0.51, 0.68, 1.00] y=0.7136 (norm 0.750)
  trial 15: x=[0.06, 0.00, 0.01, 0.52, 0.99, 1.00] y=0.693 (norm 0.321)
  trial 16: x=[0.04, 0.00, 0.00, 0.00, 0.54, 0.00] y=0.705 (norm 0.571)
  trial 17: x=[0.90, 0.00, 0.01, 0.45, 0.08, 1.00] y=0.7136 (norm 0.750)
  trial 18: x=[0.90, 0.00, 0.00, 0.42, 0.08, 1.00] y=0.7136 (norm 0.750)
  trial 19: x=[0.85, 0.00, 0.00, 0.53, 0.43, 0.00] y=0.7136 (norm 0.750)
  trial 20: x=[0.79, 0.00, 0.00, 0.58, 0.23, 0.00] y=0.7136 (norm 0.750)
  trial 21: x=[0.60, 0.00, 0.00, 0.56, 1.00, 1.00] y=0.7136 (norm 0.750)
  trial 22: x=[0.89, 0.00, 0.00, 0.57, 0.71, 0.00] y=0.7136 (norm 0.750)
  trial 23: x=[0.89, 0.00, 0.00, 0.52, 0.62, 1.00] y=0.7136 (norm 0.750)
  trial 24: x=[0.22, 0.00, 0.00, 0.35, 0.11, 1.00] y=0.7118 (norm 0.714)
  trial 25: x=[0.57, 0.00, 0.00, 0.37, 0.02, 1.00] y=0.7136 (norm 0.750)
