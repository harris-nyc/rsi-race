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
# Research strategy

Optimize the mean best-so-far score across the full evaluation horizon on unseen tasks. Keep one coherent, falsifiable hypothesis per revision.

## Diagnose the decision

First separate invalid decisions and timeouts from weak search. Compare early, middle and late incumbent gains across tasks and starts. Estimate how much recoverable score each failure represents by considering both its size and duration.

Read individual traces alongside their aggregate curves. Check whether an example start is representative. A successful start on a weak task can reveal the value of early discovery without explaining why other starts failed.

For each suspected failure, reconstruct what the policy could know before the choice. Distinguish flat observations, broad prediction ties, weak evidence about feature relevance, excessive uncertainty and repeated exploitation. Rounded printed scores may conceal differences. Avoid inferring unobserved outcomes or task identities.

## Design the revision

Identify the decision rule responsible for the failure and explain how the proposed change would rank competing configurations differently. Include a regime where the change could hurt. Preserve useful behavior in regimes already performing well.

When combining multiple assumptions, check their total prior influence as dimension changes, how little evidence is available initially, and whether repeated scores can create unwarranted confidence. Check what the rule does when every observed score ties, when one observation is exceptional and when several configurations share feature values.

Prefer general statistical or computational reasons for constants. Avoid special cases derived from individual traces. Keep unrelated components stable so the next result is interpretable.

## Verify and learn

Respect the fixed interface and tool restrictions. Account for the largest intermediate arrays, total prediction work, numerical conditioning, deterministic tie handling and index mapping after any sampling. Distinguish measured resource use from estimates.

Before seeing results, predict a quantitative change in a specified trial range and an overall outcome. State what would contradict the mechanism. On the next revision, compare available evidence with that prediction, including regressions and start variability. Promotion alone cannot establish why a change worked.

Update these instructions when an omission in the research process has affected diagnosis, design or verification. Keep them general and self-contained.

=== CURRENT POLICY (policy.py) ===
"""Bayesian optimization with uncertainty about the geometry of the response."""

import math

import numpy as np
from scipy.special import ndtri, stdtr


# The four prior families have equal total probability. Within the last
# family, each possible dominant coordinate has equal prior probability.
_NOISE = 0.04
_PRIOR_DF = 4.0

# Bound prediction work and temporary storage on unusually large pools.
_MAX_COLUMNS = 128
_MAX_ROWS = 50000
_MAX_PREDICTIONS = 600000
_MAX_CROSS_ENTRIES = 6400000
_BLOCK_ENTRIES = 1000000


def _targets(y):
    """Normal scores using the midpoint of each tied probability interval."""
    y = np.where(np.isnan(y), -np.inf, y)
    below = np.sum(y[None, :] < y[:, None], axis=1)
    equal = np.sum(y[None, :] == y[:, None], axis=1)
    z = ndtri((below + 0.5 * equal) / len(y))
    z -= z.mean()
    scale = np.sqrt(np.mean(z * z))
    if scale > 1e-12:
        return z / scale, False
    return np.zeros_like(z), True


def _matern(r):
    # Matern 5/2 with length scale one third of the input range.
    t = (3.0 * math.sqrt(5.0)) * r
    return (1.0 + t + (t * t) / 3.0) * np.exp(-t)


def _kernels(a, b):
    """Return joint, additive and single-dominant-axis correlations."""
    delta = np.abs(a.T[:, :, None] - b.T[:, None, :])
    r2 = np.einsum("ijk,ijk->jk", delta, delta) / a.shape[1]
    r = np.sqrt(r2)

    local = _matern(2.0 * r)
    smooth = _matern(r)

    # Retain a joint residual even under the dominant-axis hypothesis.
    # This allows interactions and distinguishes points on the same level.
    axes = _matern(delta)
    axes *= 0.75
    axes += 0.25 * local[None, :, :]
    additive = axes.mean(axis=0)
    return [local, smooth, additive, *axes], r2 == 0.0


def _inverse_factors(cov):
    """Batched inverse Cholesky factors of small positive definite matrices."""
    L = np.linalg.cholesky(cov)
    W = np.zeros_like(L)
    n = L.shape[1]
    for i in range(n):
        W[:, i, i] = 1.0
        if i:
            W[:, i, :i] = -np.einsum(
                "pi,pij->pj", L[:, i, :i], W[:, :i, :i]
            )
        W[:, i, :i + 1] /= L[:, i, i, None]
    logdet_half = np.log(np.diagonal(L, axis1=1, axis2=2)).sum(axis=1)
    return W, logdet_half


def _fit(x, z, flat):
    """Integrate a constant mean and an uncertain common signal scale."""
    n, d = x.shape
    kernels, _ = _kernels(x, x)
    cov = np.stack(kernels)
    diag = np.arange(n)
    cov[:, diag, diag] += _NOISE

    W, logdet_half = _inverse_factors(cov)
    one = W.sum(axis=2)
    response = np.einsum("pij,j->pi", W, z)
    q = np.einsum("pi,pi->p", one, one)
    intercept = np.einsum("pi,pi->p", one, response) / q
    residual = response - intercept[:, None] * one
    rss = np.einsum("pi,pi->p", residual, residual)

    # A weak scale prior prevents tiny samples or repeated scores from
    # producing arbitrarily confident predictions.
    df = _PRIOR_DF + n - 1.0
    scale2 = (_PRIOR_DF + rss) / df

    log_weight = np.zeros(d + 3)
    log_weight[3:] = -math.log(d)
    if not flat:
        log_weight -= logdet_half + 0.5 * np.log(q)
        log_weight -= 0.5 * df * np.log(scale2)

    weight = np.exp(log_weight - log_weight.max())
    weight /= weight.sum()
    return W, one, q, intercept, residual, scale2, df, weight


def _acquisition(points, x, best, flat, fit):
    W, one, q, intercept, residual, scale2, df, weight = fit
    kernels, duplicates = _kernels(points, x)
    value = np.zeros(len(points))

    # Constant in the first partial moment of a Student t distribution.
    log_density_zero = (
        math.lgamma((df + 1.0) / 2.0)
        - math.lgamma(df / 2.0)
        - 0.5 * math.log(df * math.pi)
    )
    moment = math.exp(log_density_zero) * df / (df - 1.0)

    for j, cross in enumerate(kernels):
        if weight[j] < 1e-10:
            continue
        # Whiten the cross-covariances. Explicit contractions keep all
        # large calculations linear in the number of pending rows.
        t = np.einsum("ij,kj->ik", cross, W[j])
        mean_correction = 1.0 - np.einsum("ij,j->i", t, one[j])
        variance = 1.0 - np.einsum("ij,ij->i", t, t)
        variance += (mean_correction * mean_correction) / q[j]
        sd = np.sqrt(scale2[j] * np.maximum(variance, 1e-14))

        if flat:
            # All observations tie. Expected improvement is proportional
            # to uncertainty, with no evidence favoring a particular axis.
            value += weight[j] * sd
        else:
            gap = intercept[j] - best + np.einsum(
                "ij,j->i", t, residual[j]
            )
            h = gap / sd
            tail = moment * np.power(
                1.0 + h * h / df, -0.5 * (df - 1.0)
            )
            improvement = gap * stdtr(df, h) + sd * tail
            value += weight[j] * np.maximum(improvement, 0.0)

    value[duplicates.any(axis=1)] = -np.inf
    return value


def suggest(X_observed, y_observed, X_pending, seed) -> int:
    rng = np.random.default_rng(int(seed) % (1 << 64))
    observed = np.asarray(X_observed)
    pending = np.asarray(X_pending)
    n, original_d = observed.shape
    m = len(pending)
    if m <= 1:
        return 0
    if original_d == 0:
        return int(rng.integers(m))

    # Evaluate the complete pool whenever feasible. For extreme dimensions
    # or pool sizes, use a deterministic uniform sample within the budget.
    d = min(original_d, _MAX_COLUMNS)
    families = d + 3
    limit = max(1, min(
        _MAX_ROWS,
        _MAX_PREDICTIONS // families,
        _MAX_CROSS_ENTRIES // (families * n),
    ))
    if m > limit:
        rows = rng.choice(m, size=limit, replace=False)
    else:
        rows = np.arange(m)

    if d < original_d:
        cols = np.sort(rng.choice(original_d, size=d, replace=False))
        x = np.asarray(observed[:, cols], dtype=float)
        p = np.asarray(pending[np.ix_(rows, cols)], dtype=float)
    else:
        x = np.asarray(observed, dtype=float)
        p = np.asarray(pending[rows], dtype=float)

    # Constant columns provide neither distance nor evidence for an axis.
    active = ((x.min(axis=0) != x.max(axis=0))
              | (p.min(axis=0) != p.max(axis=0))
              | (x[0] != p[0]))
    if not np.any(active):
        return int(rows[rng.integers(len(rows))])
    x = np.ascontiguousarray(x[:, active])
    p = np.ascontiguousarray(p[:, active])

    z, flat = _targets(np.asarray(y_observed, dtype=float))
    try:
        fit = _fit(x, z, flat)
    except np.linalg.LinAlgError:
        return int(rows[rng.integers(len(rows))])

    block = max(1, _BLOCK_ENTRIES // ((x.shape[1] + 3) * n))
    values = np.empty(len(rows))
    best = float(z.max())
    for start in range(0, len(rows), block):
        stop = min(start + block, len(rows))
        values[start:stop] = _acquisition(
            p[start:stop], x, best, flat, fit
        )

    finite = np.isfinite(values)
    if not finite.any():
        return int(rows[rng.integers(len(rows))])
    maximum = values[finite].max()
    ties = np.flatnonzero(finite & (values >= maximum - 1e-12))
    return int(rows[ties[rng.integers(len(ties))]])

DEVELOPMENT EVIDENCE (dev tasks only; these tasks are never used for selection or test)
Current policy: mean dev score 0.9236 over 12 tasks x 3 starts. Policy failures: 0 episodes. CPU/decision mean 0.015s, max 0.089s.
Branch history: G1 promoted; G2 rejected; G3 rejected; G4 rejected
Previous attempts in this line of work (what was tried, in the proposer's own words):
  G2 rejected (dev 0.9378): D03's first start spends 24 of 25 trials with the fourth coordinate between 0.55 and 0.67 at displayed precision. Every trial returns the same displayed score, leaving the incumbent at 0.660. D08 also shows sharply different outcomes among apparently close configurations, although its displayed start already has an optimum.

The current kernels assume that equal raw distances imply equal similarit
  G3 rejected (dev 0.9526): D03's first start spends 24 of 25 decisions in a narrow band of the fourth coordinate, with no displayed improvement. The initial observations are consistent with a threshold separating two plateaus. The existing dominant-axis model can instead interpolate a smooth peak, repeatedly rewarding candidates near its interior. The trace cannot establish which response shape is correct.

I added a fifth 
  G4 rejected (dev 0.9227): The current acquisition treats the first and last trials alike. It values uncertainty at the chosen configuration without considering how much observing it would teach us about other available choices. In D08's displayed start, trials 2–6 all returned the displayed floor despite probing widely separated configurations. That start already had the optimum, so it illustrates the behavior without esta
Previous attempt: rejected. valid but did not beat the current policy on held-out selection tasks
  Its dev score was 0.9227; policy failures 0.

Per task (alias | n configs | d features | mean score | incumbent after trials 1,3,5,10,15,20,25,... averaged over starts | failures):
D01 | n=296 | d=3 | 0.981 | 0.823 0.934 0.949 1.000 1.000 1.000 1.000 | 0
D02 | n=9874 | d=8 | 0.828 | 0.801 0.801 0.815 0.824 0.833 0.843 0.852 | 0
D03 | n=5971 | d=6 | 0.781 | 0.660 0.660 0.773 0.773 0.773 0.810 0.878 | 0
D04 | n=970 | d=6 | 0.991 | 0.928 0.962 0.989 0.997 1.000 1.000 1.000 | 0
D05 | n=99 | d=2 | 0.938 | 0.333 0.719 1.000 1.000 1.000 1.000 1.000 | 0
D06 | n=112 | d=8 | 0.999 | 0.972 1.000 1.000 1.000 1.000 1.000 1.000 | 0
D07 | n=8793 | d=10 | 0.958 | 0.864 0.927 0.964 0.964 0.964 0.966 0.966 | 0
D08 | n=483 | d=2 | 0.813 | 0.667 0.667 0.667 0.667 1.000 1.000 1.000 | 0
D09 | n=2618 | d=18 | 0.994 | 0.981 0.989 0.994 0.995 0.996 0.996 0.996 | 0
D10 | n=1979 | d=10 | 0.991 | 0.982 0.984 0.984 0.989 0.993 0.997 0.999 | 0
D11 | n=200 | d=9 | 0.821 | 0.821 0.821 0.821 0.821 0.821 0.821 0.821 | 0
D12 | n=672 | d=9 | 0.990 | 0.965 0.974 0.979 0.992 0.998 0.998 0.998 | 0

Failures of the current policy (first 3):
  none

Example traces (first start of the two lowest-scoring dev tasks). Each step: trial, chosen config (first 6 features), recorded score.
D03 (score 0.660; best possible normalized 1.000):
  init 1: x=[0.08, 0.00, 0.15, 0.96, 0.76, 0.00] y=0.5755 (norm 0.000)
  init 2: x=[0.08, 0.00, 0.61, 0.70, 0.52, 0.00] y=0.7574 (norm 0.660)
  init 3: x=[1.00, 0.00, 0.83, 0.75, 0.07, 0.00] y=0.7574 (norm 0.660)
  init 4: x=[0.17, 0.00, 0.98, 0.94, 0.17, 0.00] y=0.5755 (norm 0.000)
  init 5: x=[0.13, 0.00, 0.90, 0.95, 0.28, 0.00] y=0.5755 (norm 0.000)
  trial 1: x=[0.93, 0.00, 0.61, 0.50, 0.31, 0.00] y=0.7574 (norm 0.660)
  trial 2: x=[0.83, 0.00, 0.66, 0.67, 0.00, 1.00] y=0.7574 (norm 0.660)
  trial 3: x=[0.83, 0.00, 0.46, 0.60, 0.03, 0.00] y=0.7574 (norm 0.660)
  trial 4: x=[0.97, 0.00, 0.85, 0.60, 0.10, 0.00] y=0.7574 (norm 0.660)
  trial 5: x=[0.82, 0.00, 0.73, 0.55, 0.97, 0.00] y=0.7574 (norm 0.660)
  trial 6: x=[0.88, 0.00, 0.69, 0.65, 0.48, 0.00] y=0.7574 (norm 0.660)
  trial 7: x=[0.23, 0.00, 0.66, 0.56, 0.62, 0.00] y=0.7574 (norm 0.660)
  trial 8: x=[0.00, 1.00, 0.78, 0.60, 1.00, 0.00] y=0.7574 (norm 0.660)
  trial 9: x=[0.35, 0.00, 0.47, 0.60, 0.00, 1.00] y=0.7574 (norm 0.660)
  trial 10: x=[0.95, 0.00, 0.05, 0.62, 0.52, 0.00] y=0.7574 (norm 0.660)
  trial 11: x=[0.00, 1.00, 0.00, 0.61, 0.90, 0.00] y=0.7574 (norm 0.660)
  trial 12: x=[0.90, 0.00, 0.07, 0.65, 0.00, 1.00] y=0.7574 (norm 0.660)
  trial 13: x=[0.03, 0.00, 0.12, 0.61, 0.07, 0.00] y=0.7574 (norm 0.660)
  trial 14: x=[0.97, 0.00, 0.97, 0.64, 0.00, 1.00] y=0.7574 (norm 0.660)
  trial 15: x=[0.17, 0.00, 0.00, 0.56, 0.00, 1.00] y=0.7574 (norm 0.660)
  trial 16: x=[0.97, 0.00, 0.86, 0.65, 0.07, 0.00] y=0.7574 (norm 0.660)
  trial 17: x=[0.13, 0.00, 0.47, 0.59, 0.45, 0.00] y=0.7574 (norm 0.660)
  trial 18: x=[0.02, 0.00, 0.71, 0.62, 0.72, 0.00] y=0.7574 (norm 0.660)
  trial 19: x=[1.00, 0.00, 1.00, 0.58, 0.55, 0.00] y=0.7574 (norm 0.660)
  trial 20: x=[0.82, 0.00, 0.34, 0.58, 0.00, 1.00] y=0.7574 (norm 0.660)
  trial 21: x=[0.00, 1.00, 0.07, 0.67, 0.17, 0.00] y=0.7574 (norm 0.660)
  trial 22: x=[0.45, 0.00, 0.95, 0.59, 1.00, 0.00] y=0.7574 (norm 0.660)
  trial 23: x=[0.78, 0.00, 0.05, 0.61, 0.97, 0.00] y=0.7574 (norm 0.660)
  trial 24: x=[0.92, 0.00, 0.31, 0.58, 0.76, 0.00] y=0.7574 (norm 0.660)
  trial 25: x=[0.50, 0.00, 0.08, 0.61, 0.10, 0.00] y=0.7574 (norm 0.660)
D08 (score 1.000; best possible normalized 1.000):
  init 1: x=[0.01, 0.15] y=0.6533 (norm 0.000)
  init 2: x=[0.94, 0.00] y=1 (norm 1.000)
  init 3: x=[0.75, 0.00] y=0.6533 (norm 0.000)
  init 4: x=[0.76, 0.03] y=0.6533 (norm 0.000)
  init 5: x=[0.64, 0.00] y=0.6533 (norm 0.000)
  trial 1: x=[0.99, 0.00] y=0.6625 (norm 0.027)
  trial 2: x=[0.27, 0.95] y=0.6533 (norm 0.000)
  trial 3: x=[0.99, 0.45] y=0.6533 (norm 0.000)
  trial 4: x=[0.66, 0.74] y=0.6533 (norm 0.000)
  trial 5: x=[0.28, 0.53] y=0.6533 (norm 0.000)
  trial 6: x=[0.99, 0.12] y=0.6533 (norm 0.000)
  trial 7: x=[0.29, 0.00] y=0.9995 (norm 0.999)
  trial 8: x=[0.38, 0.22] y=0.6533 (norm 0.000)
  trial 9: x=[0.15, 0.00] y=0.9995 (norm 0.999)
  trial 10: x=[0.09, 0.79] y=0.6533 (norm 0.000)
  trial 11: x=[0.00, 0.45] y=0.6533 (norm 0.000)
  trial 12: x=[0.00, 0.00] y=0.866 (norm 0.614)
  trial 13: x=[0.41, 0.00] y=0.7264 (norm 0.211)
  trial 14: x=[0.90, 0.62] y=0.6533 (norm 0.000)
  trial 15: x=[0.68, 0.47] y=0.6533 (norm 0.000)
  trial 16: x=[0.22, 0.00] y=0.9995 (norm 0.999)
  trial 17: x=[0.42, 0.84] y=0.6533 (norm 0.000)
  trial 18: x=[0.90, 0.00] y=1 (norm 1.000)
  trial 19: x=[0.90, 0.00] y=1 (norm 1.000)
  trial 20: x=[0.90, 0.00] y=1 (norm 1.000)
  trial 21: x=[0.91, 0.00] y=0.6533 (norm 0.000)
  trial 22: x=[0.11, 0.00] y=0.9995 (norm 0.999)
  trial 23: x=[0.51, 0.57] y=0.6533 (norm 0.000)
  trial 24: x=[0.24, 0.08] y=0.6533 (norm 0.000)
  trial 25: x=[0.82, 0.26] y=0.6533 (norm 0.000)
