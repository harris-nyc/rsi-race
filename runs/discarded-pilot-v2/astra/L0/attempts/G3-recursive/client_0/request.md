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
# Research strategy

Optimize the average incumbent throughout the episode on unseen tasks. Treat development evidence as a diagnostic sample.

1. Locate the recoverable loss.
   - Check validity, runtime and memory first.
   - Compare early, middle and final incumbent values by task. Estimate how much regret comes from delayed discoveries versus never finding a competitive configuration.
   - Separate a poor initial incumbent, a long plateau and a strong incumbent with little remaining headroom. Compare individual traces with the averages over starts. A successful example can come from a poorly performing task.

2. Diagnose the decision mechanism.
   - Reconstruct what the current rule can distinguish from the observations available at the time of each decision.
   - Check what happens when scores are all equal, many observations share the best score, or one observation is exceptional. Determine whether uncertainty promotes useful coverage, whether extrapolation is justified, and whether proximity reflects relevant coordinates.
   - Distinguish evidence of a failure from a conjecture about its cause. Consider an alternative explanation before selecting the change.

3. Make one coherent intervention.
   - State which decisions should change, why their outcomes should improve and where the intervention could hurt.
   - Preserve useful behavior on strong tasks. Prefer scale-independent assumptions and regularization appropriate for very few observations.
   - If combining hypotheses, explain how evidence changes their relative influence and inspect the limiting case of no information.
   - Avoid identifying tasks, encoding trace-specific feature directions or fitting constants to a handful of examples.

4. Audit the implementation.
   - Check deterministic indexing, ties, duplicate rows, constant coordinates, singular systems and small pending pools.
   - Estimate the largest intermediate allocation and arithmetic cost including any factors for dimensions, observations and alternative hypotheses. Bound work before allocating large arrays.
   - Use only permitted tools. Clearly distinguish measured results from estimates and untested predictions.

5. Make the next revision informative.
   - Predict a numerical change in a specified trial range and an aggregate outcome. Give a result that would contradict the proposed mechanism.
   - When new evidence arrives, compare it with the prediction before changing the policy again. Check whether gains are concentrated in a few starts and whether losses elsewhere offset them.
   - Treat a promotion decision as limited aggregate evidence. Do not infer hidden scores from it.
   - Revise these instructions when a concrete diagnostic or design omission becomes apparent. Keep them general and self-contained.

=== CURRENT POLICY (policy.py) ===
"""Bayesian optimization with uncertainty about feature relevance."""

import numpy as np
from scipy.special import ndtr, ndtri


# Prior probability is split equally between a joint response and
# responses dominated by one coordinate.
AXIS_SHARE = 0.75
NOISE = 0.04
MAX_AXES = 32
WORK_LIMIT = 6000000


def _targets(y):
    """Normal scores with identical midranks for tied observations."""
    lower = (y[:, None] > y[None, :]).sum(axis=1)
    equal = (y[:, None] == y[None, :]).sum(axis=1)
    q = (lower + 0.5 * equal) / len(y)
    return ndtri(q)


def _kernels(a, b, axes, effective_dim):
    """Joint Matern 5/2 covariance and axis-dominant alternatives."""
    aa = np.einsum("ij,ij->i", a, a)
    bb = np.einsum("ij,ij->i", b, b)
    dist2 = aa[:, None] + bb[None, :]
    dist2 -= 2.0 * np.einsum("ij,kj->ik", a, b)
    np.maximum(dist2, 0.0, out=dist2)

    # A length scale of one third of a coordinate's range.
    # For the joint kernel use the corresponding RMS displacement.
    r = np.empty((len(axes) + 1, len(a), len(b)), dtype=float)
    r[0] = np.sqrt((45.0 / effective_dim) * dist2)
    if len(axes):
        r[1:] = a[:, axes].T[:, :, None] - b[:, axes].T[:, None, :]
        np.abs(r[1:], out=r[1:])
        r[1:] *= np.sqrt(45.0)

    cov = (1.0 + r + r * r / 3.0) * np.exp(-r)
    # Retain joint variation even under a dominant-axis hypothesis.
    cov[1:] *= AXIS_SHARE
    cov[1:] += (1.0 - AXIS_SHARE) * cov[0]
    return cov, dist2


def _inverse_cholesky(chol):
    """Batched forward substitution for small triangular factors."""
    n = chol.shape[1]
    inv = np.broadcast_to(np.eye(n), chol.shape).copy()
    for i in range(n):
        if i:
            inv[:, i, :] -= np.einsum(
                "bi,bij->bj", chol[:, i, :i], inv[:, :i, :]
            )
        inv[:, i, :] /= chol[:, i, i, None]
    return inv


def _fit(x, z, axes, effective_dim):
    cov, _ = _kernels(x, x, axes, effective_dim)
    diag = np.arange(len(x))
    cov[:, diag, diag] = 1.0 + NOISE
    chol = np.linalg.cholesky(cov)
    white = _inverse_cholesky(chol)
    target = np.einsum("bij,j->bi", white, z)

    # Integrate over relevance hypotheses instead of fitting a separate
    # continuous length scale for every feature from very few scores.
    logw = np.zeros(len(cov))
    if len(axes):
        logw[1:] = -np.log(float(len(axes)))
    if np.ptp(z) > 0.0:
        logw -= 0.5 * np.einsum("bi,bi->b", target, target)
        logw -= np.log(np.diagonal(chol, axis1=1, axis2=2)).sum(axis=1)
    # With no response variation, retain the prior over hypotheses.
    weight = np.exp(logw - logw.max())
    weight /= weight.sum()
    return white, target, weight


def _acquisition(a, x, axes, effective_dim, white, target, weight, best):
    cross, dist2 = _kernels(a, x, axes, effective_dim)
    projected = np.einsum("bnk,bjk->bnj", cross, white)
    mean = np.einsum("bnj,bj->bn", projected, target)
    var = 1.0 - np.einsum("bnj,bnj->bn", projected, projected)
    sd = np.sqrt(np.maximum(var, 1e-14))
    delta = mean - best
    t = delta / sd
    ei = delta * ndtr(t) + sd * np.exp(-0.5 * t * t) / np.sqrt(2.0 * np.pi)
    np.maximum(ei, 0.0, out=ei)
    utility = np.einsum("b,bn->n", weight, ei)
    repeated = dist2.min(axis=1) <= 1e-13
    return utility, repeated


def suggest(X_observed, y_observed, X_pending, seed) -> int:
    m = len(X_pending)
    if m == 1:
        return 0

    rng = np.random.default_rng(int(seed) % (1 << 64))
    x = np.asarray(X_observed, dtype=float)
    y = np.asarray(y_observed, dtype=float).reshape(-1)
    k, d = x.shape

    # Bound candidate work for unusually large pools and feature counts.
    limit = max(1, min(50000, WORK_LIMIT // (k * (d + 1))))
    indices = None
    if m > limit:
        indices = rng.choice(m, size=limit, replace=False)
        pending = np.asarray(X_pending[indices], dtype=float)
    else:
        pending = np.asarray(X_pending, dtype=float)

    pool = np.concatenate((x, pending), axis=0)
    active = np.flatnonzero(np.ptp(pool, axis=0) > 0.0)
    if not len(active):
        return int(rng.integers(m))

    # A uniform coordinate contributes one effective dimension.
    # Sparse indicators and almost constant coordinates contribute less.
    variance = np.var(pool, axis=0)
    effective_dim = max(1.0, float(np.minimum(12.0 * variance, 1.0).sum()))
    del pool

    if len(active) > MAX_AXES:
        axes = np.sort(rng.choice(active, size=MAX_AXES, replace=False))
    elif len(active) == 1 and effective_dim == 1.0:
        # In one dimension the two covariance hypotheses coincide.
        axes = np.empty(0, dtype=int)
    else:
        axes = active

    z = _targets(y)
    white, target, weight = _fit(x, z, axes, effective_dim)
    best = float(z.max())

    n = len(pending)
    utility = np.empty(n)
    repeated = np.empty(n, dtype=bool)
    batch = max(1, 262144 // ((len(axes) + 1) * k))
    for start in range(0, n, batch):
        stop = min(start + batch, n)
        utility[start:stop], repeated[start:stop] = _acquisition(
            pending[start:stop], x, axes, effective_dim,
            white, target, weight, best
        )

    if not repeated.all():
        utility[repeated] = -np.inf

    ties = np.flatnonzero(utility == utility.max())
    chosen = int(ties[int(rng.integers(len(ties)))])
    return chosen if indices is None else int(indices[chosen])

DEVELOPMENT EVIDENCE (dev tasks only; these tasks are never used for selection or test)
Current policy: mean dev score 0.9425 over 12 tasks x 3 starts. Policy failures: 0 episodes. CPU/decision mean 0.008s, max 0.063s.
Branch history: G1 promoted; G2 invalid
Previous attempts in this line of work (what was tried, in the proposer's own words):
  G1 promoted (dev 0.9425): The current policy gives every candidate nearest to a best observation the same prediction. Its tie-break then samples that region without distinguishing well-covered points from informative ones. D03's first start spends all 25 decisions on two score levels without improving. D05's successful example hides substantial delays across starts, with a mean incumbent of only 0.438 at trial 10 despite r
  G2 invalid (dev n/a): (no proposal)
Previous attempt: invalid. rejected before running: researcher.md is 3021 chars (limit 3000)

Per task (alias | n configs | d features | mean score | incumbent after trials 1,3,5,10,15,20,25,... averaged over starts | failures):
D01 | n=296 | d=3 | 0.987 | 0.880 0.955 0.979 1.000 1.000 1.000 1.000 | 0
D02 | n=9874 | d=8 | 0.838 | 0.778 0.806 0.806 0.806 0.870 0.875 0.875 | 0
D03 | n=5971 | d=6 | 0.965 | 0.660 0.765 0.993 1.000 1.000 1.000 1.000 | 0
D04 | n=970 | d=6 | 0.993 | 0.928 0.973 1.000 1.000 1.000 1.000 1.000 | 0
D05 | n=99 | d=2 | 0.915 | 0.053 0.719 1.000 1.000 1.000 1.000 1.000 | 0
D06 | n=112 | d=8 | 0.999 | 0.981 1.000 1.000 1.000 1.000 1.000 1.000 | 0
D07 | n=8793 | d=10 | 0.958 | 0.886 0.918 0.965 0.967 0.968 0.968 0.968 | 0
D08 | n=483 | d=2 | 0.827 | 0.667 0.667 0.667 0.667 1.000 1.000 1.000 | 0
D09 | n=2618 | d=18 | 0.993 | 0.981 0.988 0.992 0.993 0.995 0.995 0.996 | 0
D10 | n=1979 | d=10 | 0.992 | 0.982 0.987 0.991 0.991 0.993 0.995 0.997 | 0
D11 | n=200 | d=9 | 0.853 | 0.821 0.821 0.821 0.869 0.869 0.869 0.869 | 0
D12 | n=672 | d=9 | 0.991 | 0.965 0.973 0.986 0.994 0.997 0.998 0.998 | 0

Failures of the current policy (first 3):
  none

Example traces (first start of the two lowest-scoring dev tasks). Each step: trial, chosen config (first 6 features), recorded score.
D08 (score 1.000; best possible normalized 1.000):
  init 1: x=[0.01, 0.15] y=0.6533 (norm 0.000)
  init 2: x=[0.94, 0.00] y=1 (norm 1.000)
  init 3: x=[0.75, 0.00] y=0.6533 (norm 0.000)
  init 4: x=[0.76, 0.03] y=0.6533 (norm 0.000)
  init 5: x=[0.64, 0.00] y=0.6533 (norm 0.000)
  trial 1: x=[0.99, 0.00] y=0.6625 (norm 0.027)
  trial 2: x=[0.99, 0.45] y=0.6533 (norm 0.000)
  trial 3: x=[0.27, 0.95] y=0.6533 (norm 0.000)
  trial 4: x=[0.61, 0.85] y=0.6533 (norm 0.000)
  trial 5: x=[0.28, 0.53] y=0.6533 (norm 0.000)
  trial 6: x=[0.99, 0.12] y=0.6533 (norm 0.000)
  trial 7: x=[0.00, 0.45] y=0.6533 (norm 0.000)
  trial 8: x=[0.28, 0.00] y=1 (norm 1.000)
  trial 9: x=[0.26, 0.00] y=0.9995 (norm 0.999)
  trial 10: x=[0.35, 0.00] y=0.9995 (norm 0.999)
  trial 11: x=[0.25, 0.16] y=0.6533 (norm 0.000)
  trial 12: x=[0.00, 0.00] y=0.9995 (norm 0.999)
  trial 13: x=[0.16, 0.00] y=0.9995 (norm 0.999)
  trial 14: x=[0.09, 0.80] y=0.6533 (norm 0.000)
  trial 15: x=[0.72, 0.59] y=0.6533 (norm 0.000)
  trial 16: x=[0.90, 0.62] y=0.6533 (norm 0.000)
  trial 17: x=[0.16, 0.00] y=0.9995 (norm 0.999)
  trial 18: x=[0.57, 0.30] y=0.6533 (norm 0.000)
  trial 19: x=[0.39, 0.00] y=0.9995 (norm 0.999)
  trial 20: x=[0.53, 0.63] y=0.6533 (norm 0.000)
  trial 21: x=[0.00, 0.00] y=0.866 (norm 0.614)
  trial 22: x=[0.28, 0.00] y=0.9217 (norm 0.774)
  trial 23: x=[0.99, 0.00] y=0.6533 (norm 0.000)
  trial 24: x=[0.80, 0.26] y=0.6533 (norm 0.000)
  trial 25: x=[0.44, 0.00] y=1 (norm 1.000)
D02 (score 0.844; best possible normalized 1.000):
  init 1: x=[0.05, 0.25, 0.00, 0.00, 1.00, 1.00] y=0.731 (norm 0.486)
  init 2: x=[0.23, 0.39, 0.00, 0.00, 1.00, 1.00] y=0.753 (norm 0.792)
  init 3: x=[0.46, 0.00, 1.00, 0.80, 0.00, 0.00] y=0.71 (norm 0.194)
  init 4: x=[0.38, 0.00, 1.00, 0.40, 0.00, 0.00] y=0.734 (norm 0.528)
  init 5: x=[0.57, 0.00, 1.00, 1.00, 0.00, 0.00] y=0.709 (norm 0.181)
  trial 1: x=[0.66, 0.74, 0.00, 0.00, 1.00, 1.00] y=0.699 (norm 0.042)
  trial 2: x=[0.24, 0.00, 1.00, 0.00, 1.00, 0.00] y=0.751 (norm 0.764)
  trial 3: x=[0.24, 0.00, 1.00, 0.00, 1.00, 0.00] y=0.713 (norm 0.236)
  trial 4: x=[0.28, 0.15, 0.00, 0.00, 1.00, 1.00] y=0.751 (norm 0.764)
  trial 5: x=[0.22, 0.99, 0.00, 0.00, 1.00, 1.00] y=0.7 (norm 0.056)
  trial 6: x=[1.00, 0.39, 0.00, 0.00, 1.00, 1.00] y=0.747 (norm 0.708)
  trial 7: x=[0.01, 0.47, 0.00, 0.00, 1.00, 1.00] y=0.739 (norm 0.597)
  trial 8: x=[1.00, 0.00, 1.00, 0.00, 1.00, 0.00] y=0.744 (norm 0.667)
  trial 9: x=[0.69, 0.15, 0.00, 0.00, 1.00, 1.00] y=0.75 (norm 0.750)
  trial 10: x=[0.00, 0.00, 1.00, 0.00, 1.00, 0.00] y=0.746 (norm 0.694)
  trial 11: x=[1.00, 0.00, 1.00, 0.00, 1.00, 0.00] y=0.733 (norm 0.514)
  trial 12: x=[0.51, 0.37, 0.00, 0.00, 1.00, 1.00] y=0.756 (norm 0.833)
  trial 13: x=[0.55, 0.35, 0.00, 0.00, 1.00, 1.00] y=0.76 (norm 0.889)
  trial 14: x=[0.45, 0.15, 0.00, 0.00, 1.00, 1.00] y=0.744 (norm 0.667)
  trial 15: x=[0.64, 0.33, 0.00, 0.00, 1.00, 1.00] y=0.756 (norm 0.833)
  trial 16: x=[0.99, 0.31, 0.00, 0.00, 1.00, 1.00] y=0.744 (norm 0.667)
  trial 17: x=[1.00, 0.00, 1.00, 0.40, 0.00, 0.00] y=0.714 (norm 0.250)
  trial 18: x=[0.57, 0.45, 0.00, 0.00, 1.00, 1.00] y=0.747 (norm 0.708)
  trial 19: x=[0.00, 0.00, 1.00, 1.00, 0.00, 0.00] y=0.702 (norm 0.083)
  trial 20: x=[0.55, 0.00, 1.00, 0.00, 1.00, 0.00] y=0.741 (norm 0.625)
  trial 21: x=[0.48, 0.33, 0.00, 0.00, 1.00, 1.00] y=0.756 (norm 0.833)
  trial 22: x=[0.00, 0.00, 1.00, 0.40, 0.00, 0.00] y=0.724 (norm 0.389)
  trial 23: x=[1.00, 0.00, 1.00, 1.00, 0.00, 0.00] y=0.725 (norm 0.403)
  trial 24: x=[0.47, 0.32, 0.00, 0.00, 1.00, 1.00] y=0.745 (norm 0.681)
  trial 25: x=[0.99, 0.16, 0.00, 0.00, 1.00, 1.00] y=0.751 (norm 0.764)
