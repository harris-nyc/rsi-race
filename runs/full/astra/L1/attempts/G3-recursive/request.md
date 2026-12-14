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

Optimize average anytime performance on unseen tasks. Use only the supplied evidence and authorized development tools.

## Diagnose the lost score

Check validity and resource failures first. For each task, separate the final remaining gap from the cost of discovering improvements late. The latter equals the final incumbent minus the episode mean. A strong finish can conceal a costly delay.

Compare early, middle and late incumbent changes across tasks. Identify which tasks contribute most to the deficit and how much improvement is available elsewhere. Keep development results separate from statistics pooled across other splits.

Check whether each example trace represents its task average. When one start and a multi-start mean are available, estimate the average of the other starts. Avoid explaining an aggregate failure from a successful example.

## Identify the mechanism

Inspect which regions were visited before each improvement. Look for repeated outcomes, neglected coordinate ranges, concentration near incumbents and long stretches without progress. Printed precision may conceal small differences. Distinguish observed evidence from conjectures about unvisited configurations.

Read the policy closely enough to explain how its decision rule could produce that behavior. For uncertainty-based search, consider whether the problem is the predicted ordering, confidence away from observations, or the tradeoff between them. Check what the policy does when all scores are equal.

## Plan one revision

Choose one failure mechanism with room to improve the anytime metric. Preserve working behavior elsewhere. Give a general reason for each new assumption and identify a regime where it could hurt. Prefer a controlled change over accumulating unrelated heuristics.

If a previous prediction is available, assess it against comparable evidence before selecting the next hypothesis. A promotion decision alone cannot identify which mechanism worked.

## Check feasibility and make a prediction

Trace shapes, index mappings, repeated observations, score scaling and numerical edge cases. Estimate worst-case work and peak memory including every hypothesis and candidate block. Leave CPU headroom. Distinguish estimates from measured results.

Predict a measurable change in a trial range on comparable starts, include an overall performance guardrail and state what would falsify the hypothesis. Report unresolved risks honestly. Keep these instructions general and revise them when the evidence reveals a gap in the research process.

=== CURRENT POLICY (policy.py) ===
"""Bayesian optimization with a mixture of joint and coordinate-wise kernels."""

import math

import numpy as np
from scipy.special import ndtri, stdtr


# Bounds on the number of cross-covariance entries evaluated and stored.
_MAX_WORK = 6400000
_BLOCK_WORK = 1000000
_MAX_ROWS = 32768
_MAX_FEATURES = 64

# A small independent residual allows nearby configurations to disagree.
_NUGGET = 0.03


def _matern(r, length):
    t = (math.sqrt(5.0) / length) * r
    return (1.0 + t * (1.0 + t / 3.0)) * np.exp(-t)


def _kernels(a, b):
    """Return all covariance hypotheses and a mask for observed locations."""
    d = a.shape[1]
    out = np.empty((d + 3, len(a), len(b)), dtype=float)
    squared = np.zeros((len(a), len(b)), dtype=float)

    for j in range(d):
        diff = a[:, j, None] - b[None, :, j]
        squared += diff * diff
        out[j + 3] = _matern(np.abs(diff), 1.0 / 3.0)

    duplicate = np.any(squared == 0.0, axis=1)
    rms = np.sqrt(squared / d)

    # Joint hypotheses cover relatively local and broad variation.
    out[0] = _matern(rms, 1.0 / 6.0)
    out[1] = _matern(rms, 1.0 / 2.0)

    # One additive hypothesis and one focused on each coordinate.
    # Retain joint variation even under a strong main effect.
    out[2] = np.mean(out[3:], axis=0)
    out[2:] *= 0.75
    out[2:] += 0.125 * (out[0] + out[1])
    return out, duplicate


def _responses(y):
    """Normal scores with exact ties assigned their common midrank."""
    y = np.asarray(y, dtype=float).reshape(-1)
    y = np.where(np.isnan(y), -np.inf, y)
    _, inverse, counts = np.unique(
        y, return_inverse=True, return_counts=True
    )
    p = (np.cumsum(counts) - 0.5 * counts) / len(y)
    return ndtri(p[inverse.reshape(-1)]), len(counts) == 1


def _inverse_cholesky(cov):
    """Batched triangular inversion for the small observed matrices."""
    lower = np.linalg.cholesky(cov)
    inv = np.zeros_like(lower)
    for i in range(lower.shape[1]):
        inv[:, i, i] = 1.0
        if i:
            inv[:, i, :i] = -np.einsum(
                "bi,bij->bj", lower[:, i, :i], inv[:, :i, :i]
            )
        inv[:, i, :i + 1] /= lower[:, i, i, None]
    logdet_half = np.log(
        np.diagonal(lower, axis1=1, axis2=2)
    ).sum(axis=1)
    return inv, logdet_half


def _fit(x, y, flat):
    """Integrate a constant mean and a common unknown response scale."""
    n, d = x.shape
    cov, _ = _kernels(x, x)
    diag = np.arange(n)
    cov[:, diag, diag] += _NUGGET
    inv, logdet_half = _inverse_cholesky(cov)

    ones = inv.sum(axis=2)
    target = np.einsum("bij,j->bi", inv, y)
    precision = np.einsum("bi,bi->b", ones, ones)
    mean = np.einsum("bi,bi->b", ones, target) / precision
    residual = target - mean[:, None] * ones

    # Equal prior mass for joint, additive and single-coordinate families.
    # More dimensions should not grant the last family more total mass.
    prior = np.empty(d + 3, dtype=float)
    prior[:2] = 1.0 / 6.0
    prior[2] = 1.0 / 3.0
    prior[3:] = 1.0 / (3.0 * d)

    if flat:
        # There is no information about relative response scales yet.
        scale2 = np.ones_like(prior)
        weights = prior
    else:
        df = n - 1
        scale2 = np.einsum("bi,bi->b", residual, residual) / df
        scale2 = np.maximum(scale2, 1e-15)
        log_weight = (
            np.log(prior)
            - logdet_half
            - 0.5 * np.log(precision)
            - 0.5 * df * np.log(scale2)
        )
        weights = np.exp(log_weight - np.max(log_weight))
        weights /= weights.sum()

    return inv, ones, precision, mean, residual, scale2, weights


def _acquisition(cross, fit, best, df, density_constant, flat):
    """Posterior average of Student-t expected improvement."""
    inv, ones, precision, mean, residual, scale2, weights = fit
    value = np.zeros(cross.shape[1], dtype=float)

    for j, weight in enumerate(weights):
        if weight < 1e-9:
            continue

        # Whiten cross-covariances without a large threaded matrix solve.
        a = np.einsum("ij,kj->ik", cross[j], inv[j])
        offset = 1.0 - np.einsum("ij,j->i", a, ones[j])
        var = (
            1.0
            - np.einsum("ij,ij->i", a, a)
            + offset * offset / precision[j]
        )
        sigma = np.sqrt(scale2[j] * np.maximum(var, 1e-14))

        if flat:
            # With all outcomes tied, seek unexplored locations.
            value += weight * sigma
            continue

        delta = (
            mean[j] + np.einsum("ij,j->i", a, residual[j]) - best
        )
        z = delta / sigma
        z2 = z * z
        density = density_constant * np.power(
            1.0 + z2 / df, -0.5 * (df + 1)
        )
        improvement = (
            delta * stdtr(df, z)
            + sigma * (df + z2) * density / (df - 1)
        )
        value += weight * np.maximum(improvement, 0.0)

    return value


def suggest(X_observed, y_observed, X_pending, seed) -> int:
    m = len(X_pending)
    if m <= 1:
        return 0

    rng = np.random.default_rng(int(seed) % (1 << 64))
    xo = np.asarray(X_observed)
    xp = np.asarray(X_pending)
    n, d = xo.shape
    if d == 0:
        return int(rng.integers(m))

    # Bound both feature and candidate work on unusually large inputs.
    columns = None
    if d > _MAX_FEATURES:
        columns = np.sort(
            rng.choice(d, size=_MAX_FEATURES, replace=False)
        )
        d = _MAX_FEATURES

    cap = max(1, min(_MAX_ROWS, _MAX_WORK // (n * (d + 3))))
    rows = None
    if m > cap:
        rows = rng.choice(m, size=cap, replace=False)

    if columns is not None:
        xo = xo[:, columns]
        if rows is None:
            xp = xp[:, columns]
        else:
            xp = xp[np.ix_(rows, columns)]
    elif rows is not None:
        xp = xp[rows]

    xo = np.asarray(xo, dtype=float)
    xp = np.asarray(xp, dtype=float)

    # Preserve dimensions that vary only among unobserved configurations.
    active = np.any(xo != xo[0], axis=0) | np.any(xp != xo[0], axis=0)
    if not np.any(active):
        return int(rng.integers(m))
    if not np.all(active):
        xo = xo[:, active]
        xp = xp[:, active]

    y, flat = _responses(y_observed)
    fit = _fit(xo, y, flat)
    best = float(np.max(y))
    df = n - 1
    density_constant = math.exp(
        math.lgamma(0.5 * (df + 1))
        - math.lgamma(0.5 * df)
        - 0.5 * math.log(df * math.pi)
    )

    block = max(1, _BLOCK_WORK // (n * (xo.shape[1] + 3)))
    values = np.empty(len(xp), dtype=float)
    duplicate = np.empty(len(xp), dtype=bool)
    for start in range(0, len(xp), block):
        stop = min(start + block, len(xp))
        cross, seen = _kernels(xp[start:stop], xo)
        duplicate[start:stop] = seen
        values[start:stop] = _acquisition(
            cross, fit, best, df, density_constant, flat
        )
        del cross

    if not np.all(duplicate):
        values[duplicate] = -np.inf

    maximum = np.max(values)
    ties = np.flatnonzero(values == maximum)
    choice = int(ties[int(rng.integers(len(ties)))])
    return choice if rows is None else int(rows[choice])

DEVELOPMENT EVIDENCE (dev tasks only; these tasks are never used for selection or test)
Current policy: mean dev score 0.9324 over 12 tasks x 3 starts. Policy failures: 0 episodes. CPU/decision mean 0.016s, max 0.096s.
Branch history: G1 promoted; G2 rejected
Previous attempts in this line of work (what was tried, in the proposer's own words):
  G1 promoted (dev 0.9324): The nearest-neighbour policy gives every candidate in a winning region the same prediction, then breaks ties randomly. This can repeatedly sample dense regions despite little progress. On D03 the first start never improved, and its first 20 choices all had fourth-coordinate values above 0.5. Across starts the incumbent stayed at 0.660 through trial 15. D05 also shows why a single successful trace 
  G2 rejected (dev 0.9336): D08 loses 0.200 entirely to discovery delay, accounting for about a quarter of the total dev deficit. Its mean incumbent stays at 0.667 through trial 15. The illustrated start already has an optimum, so it cannot explain that delay directly. It does expose a geometric weakness. Trials 21 and 22 have displayed coordinates (0.90, 0.00) and (0.91, 0.00) with normalized outcomes 1 and 0. Even the shor
Previous attempt: rejected. valid but did not beat the current policy on held-out selection tasks
  Its dev score was 0.9336; policy failures 0.

Per task (alias | n configs | d features | mean score | incumbent after trials 1,3,5,10,15,20,25,... averaged over starts | failures):
D01 | n=296 | d=3 | 0.990 | 0.895 0.947 1.000 1.000 1.000 1.000 1.000 | 0
D02 | n=9874 | d=8 | 0.821 | 0.769 0.769 0.769 0.810 0.847 0.847 0.870 | 0
D03 | n=5971 | d=6 | 0.844 | 0.660 0.770 0.770 0.887 0.887 0.887 0.887 | 0
D04 | n=970 | d=6 | 0.988 | 0.910 0.932 0.989 1.000 1.000 1.000 1.000 | 0
D05 | n=99 | d=2 | 0.938 | 0.333 0.719 1.000 1.000 1.000 1.000 1.000 | 0
D06 | n=112 | d=8 | 0.999 | 0.972 1.000 1.000 1.000 1.000 1.000 1.000 | 0
D07 | n=8793 | d=10 | 0.941 | 0.801 0.855 0.921 0.962 0.964 0.966 0.966 | 0
D08 | n=483 | d=2 | 0.800 | 0.667 0.667 0.667 0.667 0.667 1.000 1.000 | 0
D09 | n=2618 | d=18 | 0.994 | 0.981 0.981 0.989 0.995 0.997 0.997 0.997 | 0
D10 | n=1979 | d=10 | 0.994 | 0.982 0.983 0.990 0.994 0.997 0.998 0.998 | 0
D11 | n=200 | d=9 | 0.888 | 0.821 0.881 0.881 0.881 0.905 0.905 0.905 | 0
D12 | n=672 | d=9 | 0.994 | 0.964 0.982 0.988 0.997 0.997 0.998 0.999 | 0

Failures of the current policy (first 3):
  none

Example traces (first start of the two lowest-scoring dev tasks). Each step: trial, chosen config (first 6 features), recorded score.
D08 (score 1.000; best possible normalized 1.000):
  init 1: x=[0.01, 0.15] y=0.6533 (norm 0.000)
  init 2: x=[0.94, 0.00] y=1 (norm 1.000)
  init 3: x=[0.75, 0.00] y=0.6533 (norm 0.000)
  init 4: x=[0.76, 0.03] y=0.6533 (norm 0.000)
  init 5: x=[0.64, 0.00] y=0.6533 (norm 0.000)
  trial 1: x=[0.99, 0.45] y=0.6533 (norm 0.000)
  trial 2: x=[0.27, 0.95] y=0.6533 (norm 0.000)
  trial 3: x=[0.99, 0.00] y=0.6625 (norm 0.027)
  trial 4: x=[0.73, 0.74] y=0.6533 (norm 0.000)
  trial 5: x=[0.28, 0.53] y=0.6533 (norm 0.000)
  trial 6: x=[0.99, 0.12] y=0.6533 (norm 0.000)
  trial 7: x=[0.26, 0.00] y=0.9995 (norm 0.999)
  trial 8: x=[0.00, 0.00] y=0.9995 (norm 0.999)
  trial 9: x=[0.09, 0.79] y=0.6533 (norm 0.000)
  trial 10: x=[0.14, 0.00] y=0.9335 (norm 0.808)
  trial 11: x=[0.39, 0.00] y=0.9995 (norm 0.999)
  trial 12: x=[0.38, 0.22] y=0.6533 (norm 0.000)
  trial 13: x=[0.00, 0.45] y=0.6533 (norm 0.000)
  trial 14: x=[0.53, 0.63] y=0.6533 (norm 0.000)
  trial 15: x=[0.90, 0.62] y=0.6533 (norm 0.000)
  trial 16: x=[0.69, 0.38] y=0.6533 (norm 0.000)
  trial 17: x=[0.61, 0.85] y=0.6533 (norm 0.000)
  trial 18: x=[0.32, 0.00] y=0.9995 (norm 0.999)
  trial 19: x=[0.90, 0.00] y=1 (norm 1.000)
  trial 20: x=[0.90, 0.00] y=1 (norm 1.000)
  trial 21: x=[0.90, 0.00] y=1 (norm 1.000)
  trial 22: x=[0.91, 0.00] y=0.6533 (norm 0.000)
  trial 23: x=[0.00, 0.00] y=0.866 (norm 0.614)
  trial 24: x=[0.99, 0.00] y=0.6533 (norm 0.000)
  trial 25: x=[0.45, 0.00] y=1 (norm 1.000)
D02 (score 0.858; best possible normalized 1.000):
  init 1: x=[0.05, 0.25, 0.00, 0.00, 1.00, 1.00] y=0.731 (norm 0.486)
  init 2: x=[0.23, 0.39, 0.00, 0.00, 1.00, 1.00] y=0.753 (norm 0.792)
  init 3: x=[0.46, 0.00, 1.00, 0.80, 0.00, 0.00] y=0.71 (norm 0.194)
  init 4: x=[0.38, 0.00, 1.00, 0.40, 0.00, 0.00] y=0.734 (norm 0.528)
  init 5: x=[0.57, 0.00, 1.00, 1.00, 0.00, 0.00] y=0.709 (norm 0.181)
  trial 1: x=[1.00, 0.99, 0.00, 0.00, 1.00, 1.00] y=0.7 (norm 0.056)
  trial 2: x=[0.26, 0.00, 1.00, 0.00, 1.00, 0.00] y=0.753 (norm 0.792)
  trial 3: x=[0.25, 0.00, 1.00, 0.00, 1.00, 0.00] y=0.715 (norm 0.264)
  trial 4: x=[0.69, 0.00, 1.00, 0.00, 1.00, 0.00] y=0.748 (norm 0.722)
  trial 5: x=[0.34, 0.54, 0.00, 0.00, 1.00, 1.00] y=0.706 (norm 0.139)
  trial 6: x=[0.00, 0.00, 1.00, 0.00, 1.00, 0.00] y=0.746 (norm 0.694)
  trial 7: x=[1.00, 0.00, 1.00, 0.00, 1.00, 0.00] y=0.744 (norm 0.667)
  trial 8: x=[1.00, 0.36, 0.00, 0.00, 1.00, 1.00] y=0.75 (norm 0.750)
  trial 9: x=[0.69, 0.15, 0.00, 0.00, 1.00, 1.00] y=0.75 (norm 0.750)
  trial 10: x=[1.00, 0.00, 1.00, 0.00, 1.00, 0.00] y=0.733 (norm 0.514)
  trial 11: x=[0.56, 0.33, 0.00, 0.00, 1.00, 1.00] y=0.76 (norm 0.889)
  trial 12: x=[0.59, 0.33, 0.00, 0.00, 1.00, 1.00] y=0.761 (norm 0.903)
  trial 13: x=[1.00, 0.00, 1.00, 0.40, 0.00, 0.00] y=0.714 (norm 0.250)
  trial 14: x=[0.67, 0.34, 0.00, 0.00, 1.00, 1.00] y=0.756 (norm 0.833)
  trial 15: x=[0.48, 0.27, 0.00, 0.00, 1.00, 1.00] y=0.742 (norm 0.639)
  trial 16: x=[0.00, 0.00, 1.00, 0.40, 0.00, 0.00] y=0.724 (norm 0.389)
  trial 17: x=[0.74, 0.39, 0.00, 0.00, 1.00, 1.00] y=0.746 (norm 0.694)
  trial 18: x=[0.05, 1.00, 0.00, 0.00, 1.00, 1.00] y=0.7 (norm 0.056)
  trial 19: x=[0.00, 0.00, 1.00, 1.00, 0.00, 0.00] y=0.702 (norm 0.083)
  trial 20: x=[0.99, 0.16, 0.00, 0.00, 1.00, 1.00] y=0.751 (norm 0.764)
  trial 21: x=[1.00, 0.00, 1.00, 1.00, 0.00, 0.00] y=0.725 (norm 0.403)
  trial 22: x=[0.46, 0.00, 1.00, 0.00, 1.00, 0.00] y=0.75 (norm 0.750)
  trial 23: x=[0.62, 0.00, 1.00, 0.00, 1.00, 0.00] y=0.734 (norm 0.528)
  trial 24: x=[0.61, 0.78, 0.00, 0.00, 1.00, 1.00] y=0.698 (norm 0.028)
  trial 25: x=[0.33, 0.15, 0.00, 0.00, 1.00, 1.00] y=0.744 (norm 0.667)
