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

Optimize the mean incumbent across the entire episode on unseen tasks. Use only the evidence and tools explicitly authorized for the current revision.

1. Locate the loss.
   - Check validity and resource failures first. Compare early, middle and late incumbent curves and estimate how much cumulative improvement each interval could contribute.
   - Separate difficulty at initialization from failure to improve. If warm-start scores are missing, state the limitation.
   - Compare individual traces with their across-start averages. A successful example from a low-scoring task may conceal large variation between starts. Never assume the displayed start represents the average.
   - Discount decisions after the optimum is reached. Distinguish an unchanged incumbent from unchanged observed scores. Printed score ties may reflect rounding.

2. Explain the mechanism.
   - Read the actual decision rule. Determine how it orders candidates when scores tie, observations disagree locally, or many candidates share a prediction.
   - Identify one failure that the rule can plausibly cause. Give a competing explanation and distinguish direct evidence from inference.
   - Check whether the suspected failure also matters beyond the worst examples. Preserve behavior that already works well.

3. Design one coherent revision.
   - Specify how the new rule should change a decision before choosing constants. Use assumptions that transfer across task scales, dimensions and pool sizes.
   - Prefer regularization when estimating many quantities from few observations. Explain what the rule does before enough observations distinguish alternatives.
   - If the previous revision changed several interacting components, use new evidence to isolate the next change. A promotion outcome alone cannot identify which component helped.
   - Avoid fitting constants to aliases, isolated traces or a binary promotion outcome.

4. Audit the implementation.
   - Check deterministic seeded choices, original row indexing, flat or tiny score ranges, duplicates, constant features and a single remaining candidate.
   - Account for the largest intermediate arrays, repeated fitting work and candidate scoring cost. Bound expensive operations. Report untested timing and numerical assumptions honestly.

5. Predict and learn.
   - Give a measurable prediction about an incumbent interval or a decision pattern, with a magnitude and a result that would undermine the hypothesis.
   - Compare future evidence against that prediction, including regressions. Update these instructions only to address a concrete weakness in the research process. Keep them general and self-contained.

=== CURRENT POLICY (policy.py) ===
"""Regularized Gaussian-process search with expected improvement."""

import numpy as np
from scipy.linalg.lapack import dpotri
from scipy.optimize import minimize
from scipy.special import ndtr


# The prior gives a typical pair of configurations appreciably less
# than unit correlation, independently of the number of features.
PRIOR_MASS = 2.0
LENGTH = 1.0 / 3.0
NUGGET = 0.02

# Bound the work and temporary storage for unusually large pools.
MAX_FEATURES = 256
MAX_CANDIDATES = 24576
MAX_PAIR_FEATURES = 8000000
BLOCK_PAIR_FEATURES = 400000


def _targets(y):
    """Blend relative score differences with tie-preserving ranks."""
    if np.max(y) == np.min(y):
        return np.zeros(len(y), dtype=float)
    scaled = y / np.max(np.abs(y))
    span = np.ptp(scaled)
    raw = (scaled - np.min(scaled)) / span
    less = (y[:, None] > y[None, :]).sum(axis=1)
    equal = (y[:, None] == y[None, :]).sum(axis=1)
    rank = (less + 0.5 * (equal - 1)) / (len(y) - 1)
    return 0.5 * (raw + rank)


def _distances(a, b):
    """Per-coordinate dissimilarities from a Matern 3/2 covariance."""
    t = np.abs(a[:, None, :] - b[None, :, :])
    t *= np.sqrt(3.0) / LENGTH
    return np.maximum(0.0, 1.0 - (1.0 + t) * np.exp(-t))


def _kernel(distances, weights):
    # Exponentiating a weighted sum of coordinate covariances gives
    # a positive semidefinite kernel incorporating interactions.
    return np.exp(-np.einsum("ijk,k->ij", distances, weights))


def _state(distances, weights):
    """Precision projected off an unknown constant mean."""
    K = _kernel(distances, weights)
    K.flat[::len(K) + 1] += NUGGET
    L = np.linalg.cholesky(K)
    logdet = 2.0 * np.log(np.diag(L)).sum()
    inv, info = dpotri(L, lower=1)
    if info != 0:
        raise np.linalg.LinAlgError("Covariance inversion failed")
    inv = np.tril(inv) + np.tril(inv, -1).T
    v = inv.sum(axis=1)
    s = v.sum()
    h = v / s
    P = inv - np.outer(v, h)
    return K, logdet, P, h, s


def _fit(x, y):
    """Shrink log feature weights toward an exchangeable prior."""
    n, d = x.shape
    distances = _distances(x, x)
    prior = PRIOR_MASS / d
    flat = np.ptp(y) == 0.0
    theta = np.zeros(d)

    if not flat:
        def objective(t):
            weights = prior * np.exp(t)
            K, logdet, P, h, s = _state(distances, weights)
            b = np.einsum("ij,j->i", P, y)
            scale = max(float(np.dot(y, b)) / (n - 1), 1e-14)
            # Restricted likelihood with the output scale profiled out
            # and an independent unit-normal prior on log weight shifts.
            loss = 0.5 * (
                logdet + np.log(s) + (n - 1) * np.log(scale)
                + np.dot(t, t)
            )
            sensitivity = P - np.outer(b, b) / scale
            grad = t - 0.5 * weights * np.einsum(
                "ij,ijk->k", sensitivity * K, distances
            )
            return float(loss), grad

        result = minimize(
            objective, theta, jac=True, method="L-BFGS-B",
            bounds=[(-3.0, 3.0)] * d,
            options={"maxiter": 12, "maxfun": 24, "maxls": 8,
                     "ftol": 1e-6, "gtol": 1e-4}
        )
        if np.all(np.isfinite(result.x)) and np.isfinite(result.fun):
            theta = result.x

    weights = prior * np.exp(theta)
    _, _, P, h, s = _state(distances, weights)
    b = np.einsum("ij,j->i", P, y)
    mean = float(np.dot(h, y))
    scale = max(float(np.dot(y, b)) / (n - 1), 1e-14)
    return weights, P, h, s, b, mean, scale, flat


def _acquisition(a, x, best, fit):
    weights, P, h, s, b, mean, scale, flat = fit
    cross = _kernel(_distances(a, x), weights)

    # Ordinary kriging variance includes uncertainty in the mean.
    projected = np.einsum("ij,jk->ik", cross, P)
    var = (1.0 + 1.0 / s
           - 2.0 * np.einsum("ij,j->i", cross, h)
           - np.einsum("ij,ij->i", projected, cross))
    var = np.maximum(var, 1e-14)

    if flat:
        # With no score contrast, cover uncertain regions.
        value = var
    else:
        improvement = mean + np.einsum("ij,j->i", cross, b) - best
        sd = np.sqrt(scale * var)
        z = improvement / sd
        value = (improvement * ndtr(z)
                 + sd * np.exp(-0.5 * z * z) / np.sqrt(2.0 * np.pi))
        value = np.maximum(value, 0.0)

    # Avoid repeating observed coordinates when alternatives exist.
    value[np.max(cross, axis=1) >= 1.0 - 1e-14] = -np.inf
    return value


def suggest(X_observed, y_observed, X_pending, seed) -> int:
    rng = np.random.default_rng(int(seed) % (1 << 64))
    observed = np.asarray(X_observed)
    pending = np.asarray(X_pending)
    m, d = pending.shape
    n = len(observed)
    if m == 1:
        return 0
    if d == 0:
        return int(rng.integers(m))

    if d > MAX_FEATURES:
        cols = np.sort(rng.choice(d, MAX_FEATURES, replace=False))
    else:
        cols = np.arange(d)

    limit = min(MAX_CANDIDATES,
                max(1, MAX_PAIR_FEATURES // (n * len(cols))))
    if m > limit:
        rows = rng.choice(m, limit, replace=False)
    else:
        rows = np.arange(m)

    x = np.asarray(observed[:, cols], dtype=float)
    a = np.asarray(pending[np.ix_(rows, cols)], dtype=float)
    active = (np.maximum(x.max(axis=0), a.max(axis=0))
              > np.minimum(x.min(axis=0), a.min(axis=0)))
    if not np.any(active):
        return int(rows[rng.integers(len(rows))])

    x = np.ascontiguousarray(x[:, active])
    a = np.ascontiguousarray(a[:, active])
    y = _targets(np.asarray(y_observed, dtype=float).reshape(-1))
    best = float(np.max(y))

    try:
        fit = _fit(x, y)
        block = max(1, min(2048, BLOCK_PAIR_FEATURES // (n * x.shape[1])))
        values = np.empty(len(rows))
        for start in range(0, len(rows), block):
            end = min(start + block, len(rows))
            values[start:end] = _acquisition(a[start:end], x, best, fit)
    except np.linalg.LinAlgError:
        # Retain a coverage-based decision if numerical fitting fails.
        values = np.empty(len(rows))
        block = max(1, BLOCK_PAIR_FEATURES // (n * x.shape[1]))
        for start in range(0, len(rows), block):
            dist = _distances(a[start:start + block], x).sum(axis=2)
            values[start:start + block] = dist.min(axis=1)

    values[~np.isfinite(values)] = -np.inf
    winners = np.flatnonzero(values == np.max(values))
    return int(rows[winners[rng.integers(len(winners))]])

DEVELOPMENT EVIDENCE (dev tasks only; these tasks are never used for selection or test)
Current policy: mean dev score 0.9184 over 12 tasks x 3 starts. Policy failures: 0 episodes. CPU/decision mean 0.005s, max 0.026s.
Branch history: G1 promoted
Previous attempts in this line of work (what was tried, in the proposer's own words):
  G1 promoted (dev 0.9184): The current policy assigns every candidate in a winning nearest-neighbour region the same prediction. Its random tie-break ignores both conflicting nearby observations and how thoroughly a region has been searched. In the D03 trace, all 25 decisions return one of two score levels without improving the initial incumbent. D05 also exposes a diagnostic problem: its displayed start scores 0.968 while 
Previous attempt: promoted. beat the current policy on held-out selection tasks
  Its dev score was 0.9184; policy failures 0.

Per task (alias | n configs | d features | mean score | incumbent after trials 1,3,5,10,15,20,25,... averaged over starts | failures):
D01 | n=296 | d=3 | 0.972 | 0.835 0.909 0.928 0.992 1.000 1.000 1.000 | 0
D02 | n=9874 | d=8 | 0.864 | 0.819 0.819 0.819 0.833 0.870 0.898 0.926 | 0
D03 | n=5971 | d=6 | 0.750 | 0.660 0.660 0.660 0.770 0.773 0.773 0.773 | 0
D04 | n=970 | d=6 | 0.948 | 0.932 0.943 0.943 0.943 0.952 0.955 0.955 | 0
D05 | n=99 | d=2 | 0.923 | 0.053 0.842 1.000 1.000 1.000 1.000 1.000 | 0
D06 | n=112 | d=8 | 0.999 | 0.972 1.000 1.000 1.000 1.000 1.000 1.000 | 0
D07 | n=8793 | d=10 | 0.970 | 0.801 0.902 0.971 0.982 0.985 0.993 0.993 | 0
D08 | n=483 | d=2 | 0.787 | 0.667 0.667 0.667 0.667 0.667 1.000 1.000 | 0
D09 | n=2618 | d=18 | 0.993 | 0.981 0.982 0.985 0.995 0.995 0.996 0.996 | 0
D10 | n=1979 | d=10 | 0.991 | 0.982 0.983 0.983 0.990 0.994 0.994 0.995 | 0
D11 | n=200 | d=9 | 0.832 | 0.821 0.821 0.821 0.821 0.845 0.845 0.845 | 0
D12 | n=672 | d=9 | 0.993 | 0.969 0.975 0.978 0.997 0.998 0.999 1.000 | 0

Failures of the current policy (first 3):
  none

Example traces (first start of the two lowest-scoring dev tasks). Each step: trial, chosen config (first 6 features), recorded score.
D03 (score 0.660; best possible normalized 1.000):
  init 1: x=[0.08, 0.00, 0.15, 0.96, 0.76, 0.00] y=0.5755 (norm 0.000)
  init 2: x=[0.08, 0.00, 0.61, 0.70, 0.52, 0.00] y=0.7574 (norm 0.660)
  init 3: x=[1.00, 0.00, 0.83, 0.75, 0.07, 0.00] y=0.7574 (norm 0.660)
  init 4: x=[0.17, 0.00, 0.98, 0.94, 0.17, 0.00] y=0.5755 (norm 0.000)
  init 5: x=[0.13, 0.00, 0.90, 0.95, 0.28, 0.00] y=0.5755 (norm 0.000)
  trial 1: x=[0.88, 0.00, 0.69, 0.65, 0.48, 0.00] y=0.7574 (norm 0.660)
  trial 2: x=[0.83, 0.00, 0.66, 0.67, 0.00, 1.00] y=0.7574 (norm 0.660)
  trial 3: x=[0.80, 0.00, 0.51, 0.69, 0.07, 0.00] y=0.7574 (norm 0.660)
  trial 4: x=[1.00, 0.00, 0.63, 0.71, 0.31, 0.00] y=0.7574 (norm 0.660)
  trial 5: x=[0.97, 0.00, 0.86, 0.65, 0.07, 0.00] y=0.7574 (norm 0.660)
  trial 6: x=[0.62, 0.00, 0.78, 0.68, 0.03, 0.00] y=0.7574 (norm 0.660)
  trial 7: x=[0.92, 0.00, 0.78, 0.72, 0.97, 0.00] y=0.7574 (norm 0.660)
  trial 8: x=[0.85, 0.00, 0.85, 0.69, 0.48, 0.00] y=0.7574 (norm 0.660)
  trial 9: x=[0.00, 1.00, 0.75, 0.68, 0.52, 0.00] y=0.7574 (norm 0.660)
  trial 10: x=[0.02, 0.00, 0.80, 0.68, 0.83, 0.00] y=0.7574 (norm 0.660)
  trial 11: x=[0.97, 0.00, 0.27, 0.70, 0.03, 0.00] y=0.7574 (norm 0.660)
  trial 12: x=[0.87, 0.00, 0.78, 0.72, 0.07, 0.00] y=0.7574 (norm 0.660)
  trial 13: x=[1.00, 0.00, 0.78, 0.69, 0.38, 0.00] y=0.7574 (norm 0.660)
  trial 14: x=[0.00, 1.00, 0.53, 0.72, 0.00, 1.00] y=0.7574 (norm 0.660)
  trial 15: x=[0.02, 0.00, 0.59, 0.70, 0.03, 0.00] y=0.7574 (norm 0.660)
  trial 16: x=[0.97, 0.00, 0.24, 0.72, 0.00, 1.00] y=0.7574 (norm 0.660)
  trial 17: x=[0.98, 0.00, 0.98, 0.69, 0.86, 0.00] y=0.7574 (norm 0.660)
  trial 18: x=[0.18, 0.00, 0.42, 0.66, 0.00, 1.00] y=0.7574 (norm 0.660)
  trial 19: x=[0.42, 0.00, 0.88, 0.66, 0.00, 1.00] y=0.7574 (norm 0.660)
  trial 20: x=[0.00, 1.00, 0.07, 0.67, 0.17, 0.00] y=0.7574 (norm 0.660)
  trial 21: x=[0.00, 1.00, 0.88, 0.72, 0.28, 0.00] y=0.7574 (norm 0.660)
  trial 22: x=[0.15, 0.00, 0.92, 0.70, 0.21, 0.00] y=0.7574 (norm 0.660)
  trial 23: x=[0.40, 0.00, 0.02, 0.69, 0.66, 0.00] y=0.7574 (norm 0.660)
  trial 24: x=[0.10, 0.00, 0.07, 0.66, 0.03, 0.00] y=0.7574 (norm 0.660)
  trial 25: x=[0.32, 0.00, 0.41, 0.66, 0.76, 0.00] y=0.7574 (norm 0.660)
D08 (score 1.000; best possible normalized 1.000):
  init 1: x=[0.01, 0.15] y=0.6533 (norm 0.000)
  init 2: x=[0.94, 0.00] y=1 (norm 1.000)
  init 3: x=[0.75, 0.00] y=0.6533 (norm 0.000)
  init 4: x=[0.76, 0.03] y=0.6533 (norm 0.000)
  init 5: x=[0.64, 0.00] y=0.6533 (norm 0.000)
  trial 1: x=[0.99, 0.45] y=0.6533 (norm 0.000)
  trial 2: x=[0.99, 0.00] y=0.6625 (norm 0.027)
  trial 3: x=[0.90, 0.00] y=1 (norm 1.000)
  trial 4: x=[0.92, 0.10] y=0.6533 (norm 0.000)
  trial 5: x=[0.27, 0.95] y=0.6533 (norm 0.000)
  trial 6: x=[0.53, 0.63] y=0.6533 (norm 0.000)
  trial 7: x=[0.91, 0.00] y=0.6533 (norm 0.000)
  trial 8: x=[0.09, 0.79] y=0.6533 (norm 0.000)
  trial 9: x=[0.25, 0.00] y=0.9995 (norm 0.999)
  trial 10: x=[0.35, 0.00] y=0.9995 (norm 0.999)
  trial 11: x=[0.16, 0.00] y=0.9995 (norm 0.999)
  trial 12: x=[0.29, 0.00] y=0.9995 (norm 0.999)
  trial 13: x=[0.31, 0.40] y=0.6533 (norm 0.000)
  trial 14: x=[0.00, 0.00] y=0.866 (norm 0.614)
  trial 15: x=[0.19, 0.00] y=0.9995 (norm 0.999)
  trial 16: x=[0.23, 0.00] y=0.9995 (norm 0.999)
  trial 17: x=[0.39, 0.00] y=0.9995 (norm 0.999)
  trial 18: x=[0.31, 0.00] y=1 (norm 1.000)
  trial 19: x=[0.32, 0.00] y=0.9995 (norm 0.999)
  trial 20: x=[0.41, 0.00] y=0.9995 (norm 0.999)
  trial 21: x=[0.33, 0.00] y=0.9995 (norm 0.999)
  trial 22: x=[0.14, 0.00] y=0.9335 (norm 0.808)
  trial 23: x=[0.28, 0.00] y=1 (norm 1.000)
  trial 24: x=[0.28, 0.00] y=0.9217 (norm 0.774)
  trial 25: x=[0.42, 0.00] y=1 (norm 1.000)
