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

Optimize the mean incumbent over the entire episode on unseen tasks. Use development results to diagnose mechanisms and estimate opportunity.

1. Check eligibility first.
   Read the fixed rules and output contract before designing a change. Reserve generous space below every character limit. When counting tools are unavailable, aim for at most two thirds of each prose allowance. Check marker order, complete files and the required function signature before submitting. A rejected proposal provides no evidence about search quality.

2. Locate recoverable loss.
   Estimate lost incumbent area by task and trial range. Separate delayed discovery, persistent plateaus and limited initial headroom. Compare the displayed start with the averages. Never attribute a failure to a successful start or reconstruct unobserved outcomes from an average.

3. Diagnose a mechanism.
   Explain which candidates the current rule treats similarly and why that can matter. Inspect the limiting cases of identical scores, frequent ties, an exceptional incumbent and conflicting nearby observations. Distinguish coverage of numeric ranges from coverage of available configurations. Rounded coordinates and truncated traces cannot establish exact duplicates or feature distributions.

4. Choose one coherent intervention.
   State the evidence, a competing explanation and the decisions expected to change. Preserve useful behavior where the suspected weakness is absent. Prefer scale-independent assumptions suitable for few observations. For competing hypotheses, check their prior mass, how evidence updates it, and their behavior with no score variation. Avoid identifying tasks or encoding feature directions from examples.

5. Audit implementation.
   Check deterministic indexing, constant columns, repeated levels, singular systems, tiny pools and extreme dimensions. Budget candidate selection, preprocessing, fitting and prediction separately. Bound peak allocations and total work across alternatives. Distinguish static estimates from measurements.

6. Learn from the revision.
   Predict a numerical early or middle incumbent change and an aggregate outcome. State what would undermine the mechanism. On the next revision compare these predictions with available evidence, including collateral losses on strong tasks. Separate invalid submissions from evaluated failures. Treat promotion as limited aggregate evidence and never infer hidden scores. Update this strategy when a diagnostic omission becomes clear.

=== CURRENT POLICY (policy.py) ===
"""Bayesian optimization with uncertainty about relevance and input spacing."""

import numpy as np
from scipy.special import ndtr, ndtri


AXIS_SHARE = 0.75
NOISE = 0.04
MAX_AXES = 32
MAX_COLUMNS = 512
# Reserve enough work for two alternative input geometries.
WORK_LIMIT = 3000000
# A quarter of the nominal coordinate length scale.
MIN_WARP = 1.0 / 12.0


def _targets(y):
    """Normal scores with identical midranks for tied observations."""
    lower = (y[:, None] > y[None, :]).sum(axis=1)
    equal = (y[:, None] == y[None, :]).sum(axis=1)
    q = (lower + 0.5 * equal) / len(y)
    return ndtri(q)


def _geometries(pool, active):
    """Offer equal spacing of distinct levels when spacing is irregular.

    Repeated levels retain a common location. Their frequencies do not
    determine distances, which avoids magnifying frequent default values.
    """
    warped = None
    for j in active:
        levels, inverse = np.unique(pool[:, j], return_inverse=True)
        if len(levels) <= 2:
            continue
        grid = np.linspace(levels[0], levels[-1], len(levels))
        if np.max(np.abs(grid - levels)) < MIN_WARP:
            continue
        if warped is None:
            warped = pool.copy()
        warped[:, j] = grid[inverse.reshape(-1)]
    if warped is None:
        return (pool,)
    return (pool, warped)


def _effective_dim(pool):
    variance = np.var(pool, axis=0)
    return max(1.0, float(np.minimum(12.0 * variance, 1.0).sum()))


def _kernels(a, b, axes, effective_dim):
    """Joint Matern 5/2 covariance and axis-dominant alternatives."""
    aa = np.einsum("ij,ij->i", a, a)
    bb = np.einsum("ij,ij->i", b, b)
    dist2 = aa[:, None] + bb[None, :]
    dist2 -= 2.0 * np.einsum("ij,kj->ik", a, b)
    np.maximum(dist2, 0.0, out=dist2)

    r = np.empty((len(axes) + 1, len(a), len(b)), dtype=float)
    r[0] = np.sqrt((45.0 / effective_dim) * dist2)
    if len(axes):
        r[1:] = a[:, axes].T[:, :, None] - b[:, axes].T[:, None, :]
        np.abs(r[1:], out=r[1:])
        r[1:] *= np.sqrt(45.0)

    cov = (1.0 + r + r * r / 3.0) * np.exp(-r)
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

    # Each geometry receives the same total prior mass. Within it,
    # split mass equally between joint and axis-dominant responses.
    logw = np.zeros(len(cov))
    if len(axes):
        logw[1:] = -np.log(float(len(axes)))
    if np.ptp(z) > 0.0:
        logw -= 0.5 * np.einsum("bi,bi->b", target, target)
        logw -= np.log(np.diagonal(chol, axis1=1, axis2=2)).sum(axis=1)
    # Keep unnormalized evidence for comparison across geometries.
    return white, target, logw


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
    k, original_d = X_observed.shape
    y = np.asarray(y_observed, dtype=float).reshape(-1)

    # Bound both coordinate sorting and covariance work for wide inputs.
    columns = None
    d = min(original_d, MAX_COLUMNS)
    if original_d > d:
        columns = np.sort(rng.choice(original_d, size=d, replace=False))

    limit = max(1, min(50000, WORK_LIMIT // (k * (d + 1))))
    indices = None
    if m > limit:
        indices = rng.choice(m, size=limit, replace=False)

    if columns is None:
        x = np.asarray(X_observed, dtype=float)
        if indices is None:
            pending = np.asarray(X_pending, dtype=float)
        else:
            pending = np.asarray(X_pending[indices], dtype=float)
    else:
        x = np.asarray(X_observed[:, columns], dtype=float)
        if indices is None:
            pending = np.asarray(X_pending[:, columns], dtype=float)
        else:
            pending = np.asarray(X_pending[np.ix_(indices, columns)], dtype=float)

    pool = np.concatenate((x, pending), axis=0)
    active = np.flatnonzero(np.ptp(pool, axis=0) > 0.0)
    if not len(active):
        return int(rng.integers(m))

    if len(active) > MAX_AXES:
        axes = np.sort(rng.choice(active, size=MAX_AXES, replace=False))
    elif len(active) == 1:
        axes = np.empty(0, dtype=int)
    else:
        axes = active

    geometries = _geometries(pool, active)
    z = _targets(y)
    best = float(z.max())

    fits = []
    log_weights = []
    for geometry in geometries:
        effective_dim = _effective_dim(geometry)
        white, target, logw = _fit(geometry[:k], z, axes, effective_dim)
        fits.append((effective_dim, white, target))
        log_weights.append(logw)

    # Normalize once across both spacing and relevance hypotheses.
    log_weights = np.stack(log_weights)
    weights = np.exp(log_weights - log_weights.max())
    weights /= weights.sum()

    n = len(pending)
    utility = np.zeros(n)
    repeated = np.ones(n, dtype=bool)
    batch = max(1, 262144 // ((len(axes) + 1) * k))
    for g, geometry in enumerate(geometries):
        effective_dim, white, target = fits[g]
        for start in range(0, n, batch):
            stop = min(start + batch, n)
            value, duplicate = _acquisition(
                geometry[k + start:k + stop], geometry[:k],
                axes, effective_dim, white, target, weights[g], best
            )
            utility[start:stop] += value
            # A compressed but distinct level may be resolved by the warp.
            repeated[start:stop] &= duplicate

    if not repeated.all():
        utility[repeated] = -np.inf

    ties = np.flatnonzero(utility == utility.max())
    chosen = int(ties[int(rng.integers(len(ties)))])
    return chosen if indices is None else int(indices[chosen])

DEVELOPMENT EVIDENCE (dev tasks only; these tasks are never used for selection or test)
Current policy: mean dev score 0.9540 over 12 tasks x 3 starts. Policy failures: 0 episodes. CPU/decision mean 0.015s, max 0.098s.
Branch history: G1 promoted; G2 invalid; G3 promoted; G4 rejected
Previous attempts in this line of work (what was tried, in the proposer's own words):
  G2 invalid (dev n/a): (no proposal)
  G3 promoted (dev 0.9540): The current policy learns which coordinates matter but assumes their supplied numeric spacing is meaningful. Two configurations differing only by 0.005 on one coordinate have prior correlation above 0.9998 even under the most sensitive kernel. Distinct configurations in compressed regions can consequently receive little exploration.

D08 loses approximately 13 normalized incumbent-trials across th
  G4 rejected (dev 0.9530): D02 and D11 account for about 56% of total development shortfall. In the displayed D02 start, the initial incumbent survives 17 decisions before a better region is discovered and immediately refined. D11 never improves its initial incumbent.

The current policy varies relevant coordinates and spacing but gives every joint response the same dimension-adjusted smoothness. At effective dimension six,
Previous attempt: rejected. valid but did not beat the current policy on held-out selection tasks
  Its dev score was 0.9530; policy failures 0.

Per task (alias | n configs | d features | mean score | incumbent after trials 1,3,5,10,15,20,25,... averaged over starts | failures):
D01 | n=296 | d=3 | 0.987 | 0.880 0.955 0.979 1.000 1.000 1.000 1.000 | 0
D02 | n=9874 | d=8 | 0.849 | 0.787 0.815 0.815 0.847 0.847 0.889 0.889 | 0
D03 | n=5971 | d=6 | 0.914 | 0.660 0.727 0.741 0.903 1.000 1.000 1.000 | 0
D04 | n=970 | d=6 | 0.991 | 0.928 0.950 0.989 1.000 1.000 1.000 1.000 | 0
D05 | n=99 | d=2 | 0.949 | 0.386 0.719 1.000 1.000 1.000 1.000 1.000 | 0
D06 | n=112 | d=8 | 0.999 | 0.981 1.000 1.000 1.000 1.000 1.000 1.000 | 0
D07 | n=8793 | d=10 | 0.955 | 0.886 0.937 0.937 0.967 0.967 0.967 0.967 | 0
D08 | n=483 | d=2 | 0.987 | 0.667 1.000 1.000 1.000 1.000 1.000 1.000 | 0
D09 | n=2618 | d=18 | 0.994 | 0.987 0.990 0.991 0.993 0.997 0.997 0.997 | 0
D10 | n=1979 | d=10 | 0.992 | 0.982 0.987 0.991 0.991 0.993 0.995 0.997 | 0
D11 | n=200 | d=9 | 0.840 | 0.821 0.821 0.821 0.821 0.821 0.869 0.869 | 0
D12 | n=672 | d=9 | 0.991 | 0.965 0.978 0.980 0.995 0.997 0.998 0.998 | 0

Failures of the current policy (first 3):
  none

Example traces (first start of the two lowest-scoring dev tasks). Each step: trial, chosen config (first 6 features), recorded score.
D11 (score 0.821; best possible normalized 1.000):
  init 1: x=[0.32, 0.00, 0.00, 0.28, 0.13, 1.00] y=0.705 (norm 0.571)
  init 2: x=[0.85, 0.00, 0.00, 0.37, 0.81, 1.00] y=0.7084 (norm 0.643)
  init 3: x=[0.74, 0.00, 0.01, 0.35, 0.10, 0.00] y=0.7153 (norm 0.786)
  init 4: x=[0.20, 0.00, 0.00, 0.23, 0.86, 1.00] y=0.717 (norm 0.821)
  init 5: x=[0.62, 0.00, 0.01, 0.10, 0.88, 1.00] y=0.6775 (norm 0.000)
  trial 1: x=[0.06, 0.00, 0.01, 0.52, 0.99, 1.00] y=0.693 (norm 0.321)
  trial 2: x=[0.06, 0.00, 0.00, 0.06, 0.66, 1.00] y=0.6998 (norm 0.464)
  trial 3: x=[0.20, 0.00, 0.01, 0.50, 0.19, 0.00] y=0.7136 (norm 0.750)
  trial 4: x=[1.00, 0.00, 0.00, 0.32, 0.30, 0.00] y=0.6964 (norm 0.393)
  trial 5: x=[0.24, 0.00, 0.00, 0.41, 0.01, 0.00] y=0.7136 (norm 0.750)
  trial 6: x=[0.24, 0.00, 0.00, 0.17, 0.87, 1.00] y=0.6964 (norm 0.393)
  trial 7: x=[0.90, 0.00, 0.00, 0.27, 0.04, 0.00] y=0.7118 (norm 0.714)
  trial 8: x=[0.56, 0.00, 0.00, 0.26, 0.02, 0.00] y=0.705 (norm 0.571)
  trial 9: x=[0.24, 0.00, 0.00, 0.06, 0.99, 0.00] y=0.6964 (norm 0.393)
  trial 10: x=[0.83, 0.00, 0.00, 0.06, 0.01, 0.00] y=0.6998 (norm 0.464)
  trial 11: x=[0.90, 0.00, 0.01, 0.45, 0.08, 1.00] y=0.7136 (norm 0.750)
  trial 12: x=[0.79, 0.00, 0.00, 0.58, 0.23, 0.00] y=0.7136 (norm 0.750)
  trial 13: x=[0.00, 1.00, 0.00, 0.34, 0.20, 1.00] y=0.7101 (norm 0.679)
  trial 14: x=[0.73, 0.00, 0.00, 0.59, 0.12, 0.00] y=0.7136 (norm 0.750)
  trial 15: x=[0.12, 0.00, 0.00, 0.50, 0.95, 0.00] y=0.6981 (norm 0.429)
  trial 16: x=[0.03, 0.00, 0.00, 0.10, 0.07, 1.00] y=0.7118 (norm 0.714)
  trial 17: x=[0.12, 0.00, 0.00, 0.59, 0.08, 0.00] y=0.7136 (norm 0.750)
  trial 18: x=[0.93, 0.00, 0.00, 0.53, 0.78, 0.00] y=0.7136 (norm 0.750)
  trial 19: x=[0.09, 0.00, 0.00, 0.59, 0.71, 0.00] y=0.7136 (norm 0.750)
  trial 20: x=[0.88, 0.00, 0.00, 0.52, 0.04, 1.00] y=0.7136 (norm 0.750)
  trial 21: x=[0.67, 0.00, 0.00, 0.13, 0.17, 1.00] y=0.6998 (norm 0.464)
  trial 22: x=[0.60, 0.00, 0.00, 0.56, 1.00, 1.00] y=0.7136 (norm 0.750)
  trial 23: x=[0.06, 0.00, 0.00, 0.51, 0.68, 1.00] y=0.7136 (norm 0.750)
  trial 24: x=[0.56, 0.00, 0.00, 0.50, 0.48, 1.00] y=0.7136 (norm 0.750)
  trial 25: x=[0.41, 0.00, 0.00, 0.54, 0.54, 0.00] y=0.7136 (norm 0.750)
D02 (score 0.827; best possible normalized 1.000):
  init 1: x=[0.05, 0.25, 0.00, 0.00, 1.00, 1.00] y=0.731 (norm 0.486)
  init 2: x=[0.23, 0.39, 0.00, 0.00, 1.00, 1.00] y=0.753 (norm 0.792)
  init 3: x=[0.46, 0.00, 1.00, 0.80, 0.00, 0.00] y=0.71 (norm 0.194)
  init 4: x=[0.38, 0.00, 1.00, 0.40, 0.00, 0.00] y=0.734 (norm 0.528)
  init 5: x=[0.57, 0.00, 1.00, 1.00, 0.00, 0.00] y=0.709 (norm 0.181)
  trial 1: x=[0.66, 0.72, 0.00, 0.00, 1.00, 1.00] y=0.7 (norm 0.056)
  trial 2: x=[0.24, 0.00, 1.00, 0.00, 1.00, 0.00] y=0.752 (norm 0.778)
  trial 3: x=[0.24, 0.00, 1.00, 0.00, 1.00, 0.00] y=0.713 (norm 0.236)
  trial 4: x=[0.28, 0.15, 0.00, 0.00, 1.00, 1.00] y=0.751 (norm 0.764)
  trial 5: x=[0.22, 0.99, 0.00, 0.00, 1.00, 1.00] y=0.7 (norm 0.056)
  trial 6: x=[1.00, 0.41, 0.00, 0.00, 1.00, 1.00] y=0.742 (norm 0.639)
  trial 7: x=[0.01, 0.47, 0.00, 0.00, 1.00, 1.00] y=0.739 (norm 0.597)
  trial 8: x=[1.00, 0.00, 1.00, 0.00, 1.00, 0.00] y=0.744 (norm 0.667)
  trial 9: x=[0.71, 0.15, 0.00, 0.00, 1.00, 1.00] y=0.752 (norm 0.778)
  trial 10: x=[0.00, 0.00, 1.00, 0.00, 1.00, 0.00] y=0.746 (norm 0.694)
  trial 11: x=[1.00, 0.00, 1.00, 0.00, 1.00, 0.00] y=0.733 (norm 0.514)
  trial 12: x=[1.00, 0.00, 1.00, 0.40, 0.00, 0.00] y=0.714 (norm 0.250)
  trial 13: x=[0.53, 0.00, 1.00, 0.00, 1.00, 0.00] y=0.75 (norm 0.750)
  trial 14: x=[0.99, 0.16, 0.00, 0.00, 1.00, 1.00] y=0.751 (norm 0.764)
  trial 15: x=[0.56, 0.15, 0.00, 0.00, 1.00, 1.00] y=0.739 (norm 0.597)
  trial 16: x=[0.83, 0.16, 0.00, 0.00, 1.00, 1.00] y=0.752 (norm 0.778)
  trial 17: x=[0.00, 0.00, 1.00, 1.00, 0.00, 0.00] y=0.702 (norm 0.083)
  trial 18: x=[0.57, 0.34, 0.00, 0.00, 1.00, 1.00] y=0.76 (norm 0.889)
  trial 19: x=[0.59, 0.33, 0.00, 0.00, 1.00, 1.00] y=0.761 (norm 0.903)
  trial 20: x=[0.61, 0.32, 0.00, 0.00, 1.00, 1.00] y=0.761 (norm 0.903)
  trial 21: x=[0.67, 0.32, 0.00, 0.00, 1.00, 1.00] y=0.749 (norm 0.736)
  trial 22: x=[0.00, 0.00, 1.00, 0.40, 0.00, 0.00] y=0.724 (norm 0.389)
  trial 23: x=[0.55, 0.41, 0.00, 0.00, 1.00, 1.00] y=0.755 (norm 0.819)
  trial 24: x=[1.00, 0.00, 1.00, 1.00, 0.00, 0.00] y=0.725 (norm 0.403)
  trial 25: x=[0.99, 0.32, 0.00, 0.00, 1.00, 1.00] y=0.744 (norm 0.667)
