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

Optimize the average best-so-far score across the full episode on unseen tasks. Follow the fixed interface, resource limits and tool restrictions.

## Diagnose the loss

Check validity and runtime first. Then locate the largest remaining losses by task and trial interval. Estimate how much each interval can contribute to the overall mean. A long early plateau can matter more than a poor final result.

Distinguish the average over starts from an individual trace. Compare the traced start's score with its task average before using it to explain a failure. Examine decisions before the best result was found. Later decisions cannot explain losses already incurred.

For each informative trace, inspect score ties, feature variation, repeated neighborhoods and the timing of improvements. Check whether one coordinate separates recorded outcomes across otherwise dissimilar configurations. Treat rounded values as approximate. Never infer an unseen optimum or a task identity.

## Form one testable hypothesis

Explain which part of the current decision rule produces the observed behavior. Separate observations from interpretations. Identify a competing explanation and a setting where the proposed change could hurt.

Make one coherent revision. Preserve useful behavior outside the diagnosed failure. Prefer mechanisms that work across score scales, pool sizes and feature types. With few observations, regularize learned parameters and account for uncertainty. Avoid constants chosen to fit individual traces.

If the current policy fits a surrogate, inspect its assumptions about geometry, score transformation, observation noise and exploration. Decide which assumption is most suspect before adding complexity. Consider a simplification when a mechanism lacks supporting evidence.

## Verify and learn

When permitted, compare paired starts, early incumbent curves, per-task differences, worst-case runtime and failures. Check whether gains survive removing the largest contributor. When execution is prohibited, reason through the corresponding edge cases and explicitly label predictions as untested.

Audit flat scores, ties, duplicate rows, constant columns, small pools, extreme scales and large inputs. Bound temporary storage and expensive operations. Ensure all randomness follows the supplied seed and indices refer to the original pending array.

State a quantitative prediction with a trial range, an aggregate measure and an outcome that would challenge the hypothesis. A promotion decision alone cannot identify which mechanism worked.

Revise these instructions only to address a demonstrated weakness in the research process. Keep them general, concise and free of task-specific information.

=== CURRENT POLICY (policy.py) ===
"""Sequential search with a regularized Gaussian process and expected improvement."""

import math

import numpy as np
from scipy.linalg.lapack import dpotri
from scipy.optimize import minimize
from scipy.special import ndtri, stdtr


# Bound the expensive parts of prediction independently of the pool size.
_MAX_ROWS = 32768
_MAX_COLUMNS = 128
_PAIR_WORK = 6000000
_QUADRATIC_WORK = 25000000
_BLOCK = 2048


def _features(observed, pending):
    """Blend original geometry with empirical marginal ranks, preserving ties."""
    n = len(observed)
    x = np.concatenate((observed, pending), axis=0).astype(float, copy=False)
    np.nan_to_num(x, copy=False, nan=0.5, posinf=1.0, neginf=0.0)
    keep = np.ptp(x, axis=0) > 0.0
    x = x[:, keep]
    for j in range(x.shape[1]):
        v = x[:, j]
        _, inverse, counts = np.unique(
            v, return_inverse=True, return_counts=True
        )
        mid = (np.cumsum(counts) - 0.5 * counts) / len(v)
        x[:, j] = 0.5 * (v + mid[inverse.reshape(-1)])
    return np.ascontiguousarray(x[:n]), np.ascontiguousarray(x[n:])


def _targets(y):
    """Normal scores with a common midrank for equal observations."""
    _, inverse, counts = np.unique(
        y, return_inverse=True, return_counts=True
    )
    probabilities = (np.cumsum(counts) - 0.5 * counts) / len(y)
    return ndtri(probabilities)[inverse.reshape(-1)]


def _parameters(theta):
    # Independent standard-normal priors in these coordinates shrink the
    # metric toward equal weights and a moderate correlation length.
    length = 0.35 * math.exp(0.65 * theta[0])
    noise = 0.03 * math.exp(1.5 * theta[1])
    logits = 1.25 * theta[2:]
    weights = np.exp(logits - np.max(logits))
    weights /= weights.sum()
    return 5.0 / (length * length), noise, weights


def _matern(t):
    """Matern 5/2 correlation and its negative derivative in squared radius."""
    r = np.sqrt(t)
    e = np.exp(-r)
    return (1.0 + r + t / 3.0) * e, (1.0 + r) * e / 6.0


def _inverse_and_logdet(matrix):
    chol = np.linalg.cholesky(matrix)
    logdet = 2.0 * np.log(np.diag(chol)).sum()
    lower, info = dpotri(chol, lower=1)
    if info != 0:
        raise np.linalg.LinAlgError("Covariance inversion failed")
    inverse = np.tril(lower) + np.tril(lower, -1).T
    return inverse, logdet


def _fit(x, z):
    """Fit a shared metric for additive and joint correlations."""
    n, d = x.shape
    df = n - 1
    differences = x.T[:, :, None] - x.T[:, None, :]
    squared = differences * differences
    initial = np.zeros(d + 2)
    flat = np.ptp(z) == 0.0

    def evaluate(theta, posterior=False):
        multiplier, noise, weights = _parameters(theta)
        t = squared * multiplier
        joint_t = np.einsum("i,ijk->jk", weights, t)
        individual, derivative = _matern(t)
        joint, joint_derivative = _matern(joint_t)
        additive = np.einsum("i,ijk->jk", weights, individual)
        covariance = 0.5 * (additive + joint)
        covariance.flat[::n + 1] += noise

        inverse, logdet = _inverse_and_logdet(covariance)
        h = inverse.sum(axis=1)
        precision = h.sum()
        intercept = np.dot(h, z) / precision
        centered = z - intercept
        alpha = np.einsum("ij,j->i", inverse, centered)
        q = max(float(np.dot(centered, alpha)), 1e-14)

        if posterior:
            return (
                multiplier, weights, inverse, h, precision,
                intercept, alpha, q / df
            )

        # Restricted likelihood integrates out the unknown constant mean
        # and overall signal variance. The final term is the prior penalty.
        loss = 0.5 * (
            logdet + math.log(precision) + df * math.log(q / df)
            + np.dot(theta, theta)
        )
        projected = inverse - np.outer(h, h) / precision
        g = 0.5 * (projected - (df / q) * np.outer(alpha, alpha))

        gradient = theta.copy()
        length_term = np.einsum("i,ijk,ijk->jk", weights, derivative, t)
        length_term += joint_derivative * joint_t
        gradient[0] += 0.65 * np.sum(g * length_term)
        gradient[1] += 1.5 * noise * np.trace(g)

        dw = 0.5 * (
            np.einsum("ijk,jk->i", individual, g)
            - np.einsum("ijk,jk->i", t, g * joint_derivative)
        )
        gradient[2:] += 1.25 * weights * (dw - np.dot(weights, dw))
        return float(loss), gradient

    theta = initial
    if not flat:
        # Keep the best evaluated point even if the optimization budget
        # expires before the convergence test succeeds.
        best_loss = [float("inf")]
        best_theta = [initial]

        def objective(point):
            loss, grad = evaluate(point)
            if np.isfinite(loss) and loss < best_loss[0]:
                best_loss[0] = loss
                best_theta[0] = point.copy()
            return loss, grad

        try:
            minimize(
                objective, initial, jac=True, method="L-BFGS-B",
                bounds=[(-3.0, 3.0)] * len(initial),
                options={
                    "maxiter": 16, "maxfun": 24, "maxls": 6,
                    "ftol": 1e-6, "gtol": 1e-4
                }
            )
            theta = best_theta[0]
        except (np.linalg.LinAlgError, FloatingPointError, ValueError):
            theta = initial

    return evaluate(theta, posterior=True)


def _cross_covariance(x, candidates, multiplier, weights):
    shape = (len(candidates), len(x))
    additive = np.zeros(shape)
    joint_t = np.zeros(shape)
    for j, weight in enumerate(weights):
        delta = candidates[:, j, None] - x[None, :, j]
        t = (delta * delta) * multiplier
        joint_t += weight * t
        r = np.sqrt(t)
        additive += weight * ((1.0 + r + t / 3.0) * np.exp(-r))
    nearest = np.min(joint_t, axis=1)
    r = np.sqrt(joint_t)
    joint = (1.0 + r + joint_t / 3.0) * np.exp(-r)
    return 0.5 * (additive + joint), nearest


def _acquisition(x, pending, z, fit):
    multiplier, weights, inverse, h, precision, mean, alpha, scale = fit
    df = len(x) - 1
    flat = np.ptp(z) == 0.0
    incumbent = np.max(z)
    log_normalizer = (
        math.lgamma(0.5 * (df + 1)) - math.lgamma(0.5 * df)
        - 0.5 * math.log(df * math.pi)
    )
    result = np.empty(len(pending))

    for start in range(0, len(pending), _BLOCK):
        block = pending[start:start + _BLOCK]
        cross, nearest = _cross_covariance(x, block, multiplier, weights)
        solved = np.einsum("ij,jk->ik", cross, inverse)
        correction = 1.0 - np.einsum("ij,j->i", cross, h)
        variance = (
            1.0 - np.einsum("ij,ij->i", solved, cross)
            + correction * correction / precision
        )
        variance = np.maximum(variance, 1e-14)

        if flat:
            # With no observed score contrast, seek information about
            # unexplored regions using the prior metric.
            value = variance
        else:
            gain = mean + np.einsum("ij,j->i", cross, alpha) - incumbent
            sigma = np.sqrt(scale * variance)
            u = gain / sigma
            u2 = u * u
            density = np.exp(
                log_normalizer - 0.5 * (df + 1) * np.log1p(u2 / df)
            )
            # Student-t expected improvement, accounting for uncertainty
            # in the scale estimated from a small number of observations.
            value = gain * stdtr(df, u)
            value += sigma * ((df + u2) / (df - 1)) * density
            value = np.maximum(value, 0.0)

        value[nearest == 0.0] = -np.inf
        result[start:start + len(block)] = value

    return result


def suggest(X_observed, y_observed, X_pending, seed) -> int:
    rng = np.random.default_rng(seed)
    observed = np.asarray(X_observed)
    pending = np.asarray(X_pending)
    y = np.asarray(y_observed, dtype=float).reshape(-1)
    m, d = pending.shape
    n = len(y)

    if m == 1:
        return 0
    if d == 0:
        return int(rng.integers(m))

    # Typical pools are scored in full. On unusually large inputs, sample
    # before constructing temporary arrays to keep resource use bounded.
    width = min(d, _MAX_COLUMNS)
    limit = max(1, min(
        _MAX_ROWS,
        _PAIR_WORK // (n * width),
        _QUADRATIC_WORK // (n * n)
    ))
    rows = None
    if m > limit:
        rows = rng.choice(m, size=limit, replace=False)

    if d > width:
        columns = np.sort(rng.choice(d, size=width, replace=False))
        observed = observed[:, columns]
        if rows is None:
            pending = pending[:, columns]
        else:
            pending = pending[np.ix_(rows, columns)]
    elif rows is not None:
        pending = pending[rows]

    x, candidates = _features(observed, pending)

    def original_index(i):
        return int(i if rows is None else rows[i])

    if x.shape[1] == 0:
        return original_index(rng.integers(len(candidates)))

    y = np.where(np.isnan(y), -np.inf, y)
    z = _targets(y)
    try:
        fit = _fit(x, z)
        values = _acquisition(x, candidates, z, fit)
    except (np.linalg.LinAlgError, FloatingPointError, ValueError):
        # Numerical fallback uses coverage without fitting hyperparameters.
        values = np.empty(len(candidates))
        for start in range(0, len(candidates), _BLOCK):
            block = candidates[start:start + _BLOCK]
            distances = np.zeros((len(block), n))
            for j in range(x.shape[1]):
                delta = block[:, j, None] - x[None, :, j]
                distances += delta * delta
            values[start:start + len(block)] = distances.min(axis=1)

    values[~np.isfinite(values)] = -np.inf
    best = np.max(values)
    if best == -np.inf:
        return original_index(rng.integers(len(candidates)))
    ties = np.flatnonzero(values == best)
    return original_index(ties[rng.integers(len(ties))])

DEVELOPMENT EVIDENCE (dev tasks only; these tasks are never used for selection or test)
Current policy: mean dev score 0.9617 over 12 tasks x 3 starts. Policy failures: 0 episodes. CPU/decision mean 0.006s, max 0.027s.
Branch history: G1 promoted
Previous attempts in this line of work (what was tried, in the proposer's own words):
  G1 promoted (dev 0.9617): The current policy gives every pending configuration in a winning nearest-neighbor region the same prediction. It cannot distinguish support from several observations, learn which features matter, or direct exploration toward uncertain regions.

D03's traced start remained at 0.660 for all 25 decisions. At displayed precision, the fourth coordinate separates the two observed score levels across ot
Previous attempt: promoted. beat the current policy on held-out selection tasks
  Its dev score was 0.9617; policy failures 0.

Per task (alias | n configs | d features | mean score | incumbent after trials 1,3,5,10,15,20,25,... averaged over starts | failures):
D01 | n=296 | d=3 | 0.982 | 0.832 0.934 0.954 1.000 1.000 1.000 1.000 | 0
D02 | n=9874 | d=8 | 0.847 | 0.815 0.843 0.843 0.847 0.852 0.852 0.852 | 0
D03 | n=5971 | d=6 | 0.983 | 0.831 0.989 0.989 0.993 0.996 0.996 1.000 | 0
D04 | n=970 | d=6 | 0.971 | 0.910 0.932 0.952 0.955 0.997 1.000 1.000 | 0
D05 | n=99 | d=2 | 0.960 | 0.386 0.947 1.000 1.000 1.000 1.000 1.000 | 0
D06 | n=112 | d=8 | 0.999 | 0.991 1.000 1.000 1.000 1.000 1.000 1.000 | 0
D07 | n=8793 | d=10 | 0.958 | 0.860 0.860 0.956 0.963 0.978 0.985 0.993 | 0
D08 | n=483 | d=2 | 1.000 | 1.000 1.000 1.000 1.000 1.000 1.000 1.000 | 0
D09 | n=2618 | d=18 | 0.993 | 0.985 0.990 0.990 0.995 0.995 0.995 0.995 | 0
D10 | n=1979 | d=10 | 0.993 | 0.982 0.982 0.988 0.993 0.996 0.997 0.999 | 0
D11 | n=200 | d=9 | 0.860 | 0.821 0.821 0.821 0.869 0.869 0.881 0.917 | 0
D12 | n=672 | d=9 | 0.993 | 0.964 0.977 0.989 0.997 0.997 0.998 0.999 | 0

Failures of the current policy (first 3):
  none

Example traces (first start of the two lowest-scoring dev tasks). Each step: trial, chosen config (first 6 features), recorded score.
D02 (score 0.845; best possible normalized 1.000):
  init 1: x=[0.05, 0.25, 0.00, 0.00, 1.00, 1.00] y=0.731 (norm 0.486)
  init 2: x=[0.23, 0.39, 0.00, 0.00, 1.00, 1.00] y=0.753 (norm 0.792)
  init 3: x=[0.46, 0.00, 1.00, 0.80, 0.00, 0.00] y=0.71 (norm 0.194)
  init 4: x=[0.38, 0.00, 1.00, 0.40, 0.00, 0.00] y=0.734 (norm 0.528)
  init 5: x=[0.57, 0.00, 1.00, 1.00, 0.00, 0.00] y=0.709 (norm 0.181)
  trial 1: x=[1.00, 0.90, 0.00, 0.00, 1.00, 1.00] y=0.7 (norm 0.056)
  trial 2: x=[0.28, 0.00, 1.00, 0.00, 1.00, 0.00] y=0.757 (norm 0.847)
  trial 3: x=[0.24, 0.00, 1.00, 0.00, 1.00, 0.00] y=0.713 (norm 0.236)
  trial 4: x=[0.44, 0.00, 1.00, 0.00, 1.00, 0.00] y=0.748 (norm 0.722)
  trial 5: x=[0.15, 0.00, 1.00, 0.00, 1.00, 0.00] y=0.749 (norm 0.736)
  trial 6: x=[0.30, 0.99, 0.00, 0.00, 1.00, 1.00] y=0.7 (norm 0.056)
  trial 7: x=[1.00, 0.00, 1.00, 0.00, 1.00, 0.00] y=0.744 (norm 0.667)
  trial 8: x=[0.00, 0.00, 1.00, 0.00, 1.00, 0.00] y=0.746 (norm 0.694)
  trial 9: x=[0.99, 0.16, 0.00, 0.00, 1.00, 1.00] y=0.751 (norm 0.764)
  trial 10: x=[0.56, 0.15, 0.00, 0.00, 1.00, 1.00] y=0.739 (norm 0.597)
  trial 11: x=[1.00, 0.00, 1.00, 0.00, 1.00, 0.00] y=0.733 (norm 0.514)
  trial 12: x=[1.00, 0.00, 1.00, 0.00, 1.00, 0.00] y=0.743 (norm 0.653)
  trial 13: x=[1.00, 0.41, 0.00, 0.00, 1.00, 1.00] y=0.742 (norm 0.639)
  trial 14: x=[0.00, 0.00, 1.00, 0.00, 1.00, 0.00] y=0.746 (norm 0.694)
  trial 15: x=[0.01, 0.15, 0.00, 0.00, 1.00, 1.00] y=0.724 (norm 0.389)
  trial 16: x=[0.31, 0.32, 0.00, 0.00, 1.00, 1.00] y=0.744 (norm 0.667)
  trial 17: x=[0.22, 0.56, 0.00, 0.00, 1.00, 1.00] y=0.702 (norm 0.083)
  trial 18: x=[0.52, 0.00, 1.00, 0.00, 1.00, 0.00] y=0.749 (norm 0.736)
  trial 19: x=[1.00, 0.18, 0.00, 0.00, 1.00, 1.00] y=0.756 (norm 0.833)
  trial 20: x=[1.00, 0.00, 1.00, 0.40, 0.00, 0.00] y=0.714 (norm 0.250)
  trial 21: x=[0.93, 0.15, 0.00, 0.00, 1.00, 1.00] y=0.751 (norm 0.764)
  trial 22: x=[0.00, 0.00, 1.00, 1.00, 0.00, 0.00] y=0.702 (norm 0.083)
  trial 23: x=[0.93, 0.15, 0.00, 0.00, 1.00, 1.00] y=0.751 (norm 0.764)
  trial 24: x=[0.71, 0.15, 0.00, 0.00, 1.00, 1.00] y=0.752 (norm 0.778)
  trial 25: x=[0.00, 0.00, 1.00, 0.00, 1.00, 0.00] y=0.712 (norm 0.222)
D11 (score 0.929; best possible normalized 1.000):
  init 1: x=[0.32, 0.00, 0.00, 0.28, 0.13, 1.00] y=0.705 (norm 0.571)
  init 2: x=[0.85, 0.00, 0.00, 0.37, 0.81, 1.00] y=0.7084 (norm 0.643)
  init 3: x=[0.74, 0.00, 0.01, 0.35, 0.10, 0.00] y=0.7153 (norm 0.786)
  init 4: x=[0.20, 0.00, 0.00, 0.23, 0.86, 1.00] y=0.717 (norm 0.821)
  init 5: x=[0.62, 0.00, 0.01, 0.10, 0.88, 1.00] y=0.6775 (norm 0.000)
  trial 1: x=[0.07, 0.00, 0.00, 0.53, 0.60, 0.00] y=0.7136 (norm 0.750)
  trial 2: x=[0.12, 0.00, 0.00, 0.36, 0.16, 0.00] y=0.7136 (norm 0.750)
  trial 3: x=[0.98, 0.00, 0.00, 0.34, 0.66, 0.00] y=0.693 (norm 0.321)
  trial 4: x=[0.14, 0.00, 0.00, 0.06, 0.99, 0.00] y=0.6998 (norm 0.464)
  trial 5: x=[0.00, 1.00, 0.00, 0.34, 0.20, 1.00] y=0.7101 (norm 0.679)
  trial 6: x=[0.20, 0.00, 0.01, 0.50, 0.19, 0.00] y=0.7136 (norm 0.750)
  trial 7: x=[0.22, 0.00, 0.00, 0.35, 0.11, 1.00] y=0.7118 (norm 0.714)
  trial 8: x=[0.56, 0.00, 0.00, 0.26, 0.02, 0.00] y=0.705 (norm 0.571)
  trial 9: x=[0.36, 0.00, 0.00, 0.06, 0.32, 1.00] y=0.7238 (norm 0.964)
  trial 10: x=[0.98, 0.00, 0.00, 0.06, 0.51, 1.00] y=0.7187 (norm 0.857)
  trial 11: x=[0.83, 0.00, 0.00, 0.51, 0.35, 1.00] y=0.7136 (norm 0.750)
  trial 12: x=[0.90, 0.00, 0.01, 0.45, 0.08, 1.00] y=0.7136 (norm 0.750)
  trial 13: x=[0.98, 0.00, 0.00, 0.15, 0.96, 1.00] y=0.7221 (norm 0.929)
  trial 14: x=[0.57, 0.00, 0.00, 0.10, 0.27, 1.00] y=0.7067 (norm 0.607)
  trial 15: x=[0.03, 0.00, 0.00, 0.10, 0.07, 1.00] y=0.7118 (norm 0.714)
  trial 16: x=[0.57, 0.00, 0.00, 0.52, 0.37, 0.00] y=0.7136 (norm 0.750)
  trial 17: x=[0.26, 0.00, 0.00, 0.54, 0.01, 0.00] y=0.7136 (norm 0.750)
  trial 18: x=[0.71, 0.00, 0.00, 0.24, 0.95, 1.00] y=0.7153 (norm 0.786)
  trial 19: x=[0.14, 0.00, 0.00, 0.06, 0.63, 0.00] y=0.7256 (norm 1.000)
  trial 20: x=[0.26, 0.00, 0.00, 0.00, 0.93, 0.00] y=0.7015 (norm 0.500)
  trial 21: x=[0.88, 0.00, 0.00, 0.52, 0.04, 1.00] y=0.7136 (norm 0.750)
  trial 22: x=[0.85, 0.00, 0.00, 0.23, 0.03, 0.00] y=0.7101 (norm 0.679)
  trial 23: x=[0.09, 0.00, 0.00, 0.53, 0.24, 0.00] y=0.7136 (norm 0.750)
  trial 24: x=[0.85, 0.00, 0.00, 0.56, 0.81, 0.00] y=0.7136 (norm 0.750)
  trial 25: x=[0.06, 0.00, 0.01, 0.52, 0.99, 1.00] y=0.693 (norm 0.321)
