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

Optimize mean best-so-far performance across the episode on unseen tasks. Respect the fixed interface, resource limits and tool restrictions.

## Account for the loss

Check validity and runtime first. Estimate each task's contribution to the total shortfall from perfect performance. Use incumbent curves to distinguish delayed discovery from persistent plateaus. Prioritize losses that could plausibly transfer across tasks.

Compare each traced start with its task average. Inspect decisions preceding improvements and those during long plateaus. Count observable patterns before proposing a mechanism. Examples include concentration near coordinate extremes, recurring feature combinations, score ties and the number of trials since an improvement.

Treat displayed coordinates as rounded projections. Similar visible coordinates can conceal substantial differences elsewhere. Without the pending pool, selection frequencies alone cannot establish a preference relative to availability. Never infer task identities or unseen outcomes.

## Connect behavior to a decision rule

Identify a specific assumption that could produce the measured pattern. Work through its effect on candidate ordering in a simple limiting case. Separate predictions about the decision rule from predictions about the resulting scores.

For a fitted surrogate, distinguish predictive mean, uncertainty, target transformation and acquisition threshold. Examine how each responds to nearby conflicting observations, distant candidates, repeated values and small samples. Check whether a proposed modification changes multiple properties unintentionally.

Name a competing explanation and a regime where the change could hurt. Preserve mechanisms with evidence of success. Make one coherent revision with a clear comparison against the current policy. Regularize added flexibility and avoid constants derived from individual traces.

## Learn from the revision

Read prior predictions alongside outcomes when available. Distinguish a change that failed to alter behavior from one that altered behavior without improving scores. A promotion decision alone cannot establish the mechanism.

When permitted, compare paired starts, early incumbent curves, per-task differences and the mean excluding the largest gain. Check runtime and failures. When execution is prohibited, label predictions untested and reason through the implementation directly.

Audit ties, flat scores, duplicate rows, constant columns, extreme scales, small pools and large inputs. Check analytic derivatives at zero distances and parameter bounds. Confirm deterministic randomness, original pending indices and bounded temporary storage.

Predict a quantitative change in an observable decision pattern and an aggregate score over a specified trial range. State what result would weaken the hypothesis. Prefer at least one measure likely to remain available if the displayed traces change.

=== CURRENT POLICY (policy.py) ===
"""Sequential search with a learned mixture of smooth and rough correlations."""

import math

import numpy as np
from scipy.linalg.lapack import dpotri
from scipy.optimize import minimize
from scipy.special import ndtri, stdtr


_MAX_ROWS = 32768
_MAX_COLUMNS = 128
_PAIR_WORK = 6000000
_QUADRATIC_WORK = 25000000
_BLOCK = 2048

# Match the two correlations at one characteristic length. This lets
# their mixture primarily control local regularity.
_ROOT5 = math.sqrt(5.0)
_ROUGH_RATE = 1.0 - math.log(1.0 + _ROOT5 + 5.0 / 3.0) / _ROOT5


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
    # Independent standard-normal priors regularize the metric, noise,
    # and log odds of the rough component.
    length = 0.35 * math.exp(0.65 * theta[0])
    noise = 0.03 * math.exp(1.5 * theta[1])
    roughness = 1.0 / (1.0 + math.exp(-theta[2]))
    logits = 1.25 * theta[3:]
    weights = np.exp(logits - np.max(logits))
    weights /= weights.sum()
    return 5.0 / (length * length), noise, roughness, weights


def _correlation(t, roughness, derivatives=False):
    """Convex mixture of Matern 5/2 and exponential correlations.

    t is five times squared distance in units of the fitted length.
    Return the negative derivative in t and the derivative in mixture
    fraction when requested.
    """
    r = np.sqrt(t)
    e = np.exp(-r)
    smooth = (1.0 + r + t / 3.0) * e

    if roughness == 0.0 and not derivatives:
        return smooth

    rough = np.exp(-_ROUGH_RATE * r)
    contrast = rough - smooth
    kernel = smooth + roughness * contrast

    if not derivatives:
        return kernel

    slope = (1.0 - roughness) * (1.0 + r) * e / 6.0

    # At zero distance the metric derivatives of the covariance are
    # zero. Avoid evaluating the singular radial factor there.
    radial = np.divide(
        rough, r, out=np.zeros_like(r), where=r > 0.0
    )
    slope += 0.5 * roughness * _ROUGH_RATE * radial
    return kernel, slope, contrast


def _inverse_and_logdet(matrix):
    chol = np.linalg.cholesky(matrix)
    logdet = 2.0 * np.log(np.diag(chol)).sum()
    lower, info = dpotri(chol, lower=1)
    if info != 0:
        raise np.linalg.LinAlgError("Covariance inversion failed")
    inverse = np.tril(lower) + np.tril(lower, -1).T
    return inverse, logdet


def _fit(x, z):
    """Fit shared geometry and roughness for additive and joint effects."""
    n, d = x.shape
    df = n - 1
    differences = x.T[:, :, None] - x.T[:, None, :]
    squared = differences * differences
    initial = np.zeros(d + 3)
    flat = np.ptp(z) == 0.0

    def evaluate(theta, posterior=False):
        multiplier, noise, roughness, weights = _parameters(theta)
        if flat:
            # Preserve the original coverage rule without score contrast.
            roughness = 0.0

        t = squared * multiplier
        joint_t = np.einsum("i,ijk->jk", weights, t)

        if posterior:
            individual = _correlation(t, roughness)
            joint = _correlation(joint_t, roughness)
        else:
            individual, derivative, contrast = _correlation(
                t, roughness, derivatives=True
            )
            joint, joint_derivative, joint_contrast = _correlation(
                joint_t, roughness, derivatives=True
            )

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
                multiplier, roughness, weights, inverse, h, precision,
                intercept, alpha, q / df
            )

        # Restricted likelihood integrates out constant mean and scale.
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

        mixture_term = np.einsum("i,ijk->jk", weights, contrast)
        mixture_term += joint_contrast
        gradient[2] += (
            0.5 * roughness * (1.0 - roughness)
            * np.sum(g * mixture_term)
        )

        dw = 0.5 * (
            np.einsum("ijk,jk->i", individual, g)
            - np.einsum("ijk,jk->i", t, g * joint_derivative)
        )
        gradient[3:] += 1.25 * weights * (dw - np.dot(weights, dw))
        return float(loss), gradient

    theta = initial
    if not flat:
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


def _cross_covariance(x, candidates, multiplier, roughness, weights):
    shape = (len(candidates), len(x))
    additive = np.zeros(shape)
    joint_t = np.zeros(shape)
    for j, weight in enumerate(weights):
        delta = candidates[:, j, None] - x[None, :, j]
        t = (delta * delta) * multiplier
        joint_t += weight * t
        additive += weight * _correlation(t, roughness)
    nearest = np.min(joint_t, axis=1)
    joint = _correlation(joint_t, roughness)
    return 0.5 * (additive + joint), nearest


def _acquisition(x, pending, z, fit):
    (
        multiplier, roughness, weights, inverse, h, precision,
        mean, alpha, scale
    ) = fit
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
        cross, nearest = _cross_covariance(
            x, block, multiplier, roughness, weights
        )
        solved = np.einsum("ij,jk->ik", cross, inverse)
        correction = 1.0 - np.einsum("ij,j->i", cross, h)
        variance = (
            1.0 - np.einsum("ij,ij->i", solved, cross)
            + correction * correction / precision
        )
        variance = np.maximum(variance, 1e-14)

        if flat:
            value = variance
        else:
            gain = mean + np.einsum("ij,j->i", cross, alpha) - incumbent
            sigma = np.sqrt(scale * variance)
            u = gain / sigma
            u2 = u * u
            density = np.exp(
                log_normalizer - 0.5 * (df + 1) * np.log1p(u2 / df)
            )
            # Student-t expected improvement integrates scale uncertainty.
            value = gain * stdtr(df, u)
            value += sigma * ((df + u2) / (df - 1)) * density
            value = np.maximum(value, 0.0)

        value[nearest == 0.0] = -np.inf
        result[start:start + len(block)] = value

    return result


def suggest(X_observed, y_observed, X_pending, seed) -> int:
    rng = np.random.default_rng(abs(int(seed)))
    observed = np.asarray(X_observed)
    pending = np.asarray(X_pending)
    y = np.asarray(y_observed, dtype=float).reshape(-1)
    m, d = pending.shape
    n = len(y)

    if m == 1:
        return 0
    if d == 0:
        return int(rng.integers(m))

    # Bound both coordinatewise covariance work and posterior solves.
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
Current policy: mean dev score 0.9645 over 12 tasks x 3 starts. Policy failures: 0 episodes. CPU/decision mean 0.011s, max 0.060s.
Branch history: G1 promoted; G2 promoted; G3 rejected; G4 rejected
Previous attempts in this line of work (what was tried, in the proposer's own words):
  G2 promoted (dev 0.9645): D02 and D11 account for about 64% of the total development shortfall. D02's traced start is representative of its mean. It found 0.847 at trial 2 and never improved. In 12 of the remaining 23 trials, its first coordinate was at most 0.01 or at least 0.99 at displayed precision. D11's trace is considerably better than its average, limiting what it explains.

My hypothesis is that the smooth covaria
  G3 rejected (dev 0.9661): D02 and D11 account for roughly two thirds of the development shortfall. On D02, trial 2 scored 0.778 normalized. The next four visits sharing its displayed coordinates 3–6 all had the first coordinate at an endpoint. An interior visit at trial 21 matched the incumbent and trial 22 improved it. Hidden coordinates and candidate availability limit this evidence. D11's displayed start also outperform
  G4 rejected (dev 0.9642): D02 and D11 account for about 66% of development shortfall. Both show a weakness in ordinary normal ranks. After D02 trial 2, the leading scores differ by 0.001, against a median pairwise difference of 0.022. The transformation assigns them a gap of about 0.67 normal-score units, regardless of how small their raw difference becomes. The runner-up's displayed feature combination then receives four 
Previous attempt: rejected. valid but did not beat the current policy on held-out selection tasks
  Its dev score was 0.9642; policy failures 0.

Per task (alias | n configs | d features | mean score | incumbent after trials 1,3,5,10,15,20,25,... averaged over starts | failures):
D01 | n=296 | d=3 | 0.992 | 0.850 0.982 1.000 1.000 1.000 1.000 1.000 | 0
D02 | n=9874 | d=8 | 0.855 | 0.833 0.833 0.833 0.838 0.866 0.866 0.884 | 0
D03 | n=5971 | d=6 | 0.986 | 0.831 0.989 0.993 0.996 1.000 1.000 1.000 | 0
D04 | n=970 | d=6 | 0.990 | 0.910 0.961 0.997 1.000 1.000 1.000 1.000 | 0
D05 | n=99 | d=2 | 0.960 | 0.386 0.947 1.000 1.000 1.000 1.000 1.000 | 0
D06 | n=112 | d=8 | 0.999 | 0.972 1.000 1.000 1.000 1.000 1.000 1.000 | 0
D07 | n=8793 | d=10 | 0.948 | 0.817 0.860 0.939 0.962 0.967 0.977 0.979 | 0
D08 | n=483 | d=2 | 1.000 | 1.000 1.000 1.000 1.000 1.000 1.000 1.000 | 0
D09 | n=2618 | d=18 | 0.994 | 0.985 0.991 0.991 0.995 0.995 0.995 0.996 | 0
D10 | n=1979 | d=10 | 0.995 | 0.982 0.982 0.993 0.996 0.997 0.997 0.999 | 0
D11 | n=200 | d=9 | 0.862 | 0.821 0.821 0.821 0.869 0.869 0.893 0.905 | 0
D12 | n=672 | d=9 | 0.994 | 0.965 0.973 0.989 0.998 0.998 0.999 0.999 | 0

Failures of the current policy (first 3):
  none

Example traces (first start of the two lowest-scoring dev tasks). Each step: trial, chosen config (first 6 features), recorded score.
D02 (score 0.809; best possible normalized 1.000):
  init 1: x=[0.05, 0.25, 0.00, 0.00, 1.00, 1.00] y=0.731 (norm 0.486)
  init 2: x=[0.23, 0.39, 0.00, 0.00, 1.00, 1.00] y=0.753 (norm 0.792)
  init 3: x=[0.46, 0.00, 1.00, 0.80, 0.00, 0.00] y=0.71 (norm 0.194)
  init 4: x=[0.38, 0.00, 1.00, 0.40, 0.00, 0.00] y=0.734 (norm 0.528)
  init 5: x=[0.57, 0.00, 1.00, 1.00, 0.00, 0.00] y=0.709 (norm 0.181)
  trial 1: x=[1.00, 0.99, 0.00, 0.00, 1.00, 1.00] y=0.7 (norm 0.056)
  trial 2: x=[0.23, 0.00, 1.00, 0.00, 1.00, 0.00] y=0.752 (norm 0.778)
  trial 3: x=[0.31, 0.76, 0.00, 0.00, 1.00, 1.00] y=0.698 (norm 0.028)
  trial 4: x=[1.00, 0.00, 1.00, 0.00, 1.00, 0.00] y=0.744 (norm 0.667)
  trial 5: x=[0.00, 0.00, 1.00, 0.00, 1.00, 0.00] y=0.712 (norm 0.222)
  trial 6: x=[1.00, 0.39, 0.00, 0.00, 1.00, 1.00] y=0.747 (norm 0.708)
  trial 7: x=[0.40, 0.39, 0.00, 0.00, 1.00, 1.00] y=0.75 (norm 0.750)
  trial 8: x=[0.00, 0.00, 1.00, 0.00, 1.00, 0.00] y=0.746 (norm 0.694)
  trial 9: x=[0.20, 0.44, 0.00, 0.00, 1.00, 1.00] y=0.746 (norm 0.694)
  trial 10: x=[0.91, 0.15, 0.00, 0.00, 1.00, 1.00] y=0.754 (norm 0.806)
  trial 11: x=[0.75, 0.15, 0.00, 0.00, 1.00, 1.00] y=0.752 (norm 0.778)
  trial 12: x=[0.99, 0.16, 0.00, 0.00, 1.00, 1.00] y=0.751 (norm 0.764)
  trial 13: x=[1.00, 0.00, 1.00, 0.00, 1.00, 0.00] y=0.733 (norm 0.514)
  trial 14: x=[0.51, 0.15, 0.00, 0.00, 1.00, 1.00] y=0.739 (norm 0.597)
  trial 15: x=[1.00, 0.27, 0.00, 0.00, 1.00, 1.00] y=0.74 (norm 0.611)
  trial 16: x=[0.62, 0.00, 1.00, 0.00, 1.00, 0.00] y=0.746 (norm 0.694)
  trial 17: x=[0.91, 0.15, 0.00, 0.00, 1.00, 1.00] y=0.749 (norm 0.736)
  trial 18: x=[0.04, 0.15, 0.00, 0.00, 1.00, 1.00] y=0.728 (norm 0.444)
  trial 19: x=[0.73, 0.36, 0.00, 0.00, 1.00, 1.00] y=0.746 (norm 0.694)
  trial 20: x=[0.99, 0.52, 0.00, 0.00, 1.00, 1.00] y=0.71 (norm 0.194)
  trial 21: x=[0.37, 0.00, 1.00, 0.00, 1.00, 0.00] y=0.754 (norm 0.806)
  trial 22: x=[0.35, 0.00, 1.00, 0.00, 1.00, 0.00] y=0.758 (norm 0.861)
  trial 23: x=[0.41, 0.00, 1.00, 0.00, 1.00, 0.00] y=0.75 (norm 0.750)
  trial 24: x=[0.30, 0.00, 1.00, 0.00, 1.00, 0.00] y=0.752 (norm 0.778)
  trial 25: x=[1.00, 0.00, 1.00, 0.40, 0.00, 0.00] y=0.714 (norm 0.250)
D11 (score 0.914; best possible normalized 1.000):
  init 1: x=[0.32, 0.00, 0.00, 0.28, 0.13, 1.00] y=0.705 (norm 0.571)
  init 2: x=[0.85, 0.00, 0.00, 0.37, 0.81, 1.00] y=0.7084 (norm 0.643)
  init 3: x=[0.74, 0.00, 0.01, 0.35, 0.10, 0.00] y=0.7153 (norm 0.786)
  init 4: x=[0.20, 0.00, 0.00, 0.23, 0.86, 1.00] y=0.717 (norm 0.821)
  init 5: x=[0.62, 0.00, 0.01, 0.10, 0.88, 1.00] y=0.6775 (norm 0.000)
  trial 1: x=[0.07, 0.00, 0.00, 0.53, 0.60, 0.00] y=0.7136 (norm 0.750)
  trial 2: x=[0.09, 0.00, 0.00, 0.27, 0.98, 0.00] y=0.6913 (norm 0.286)
  trial 3: x=[0.98, 0.00, 0.00, 0.34, 0.66, 0.00] y=0.693 (norm 0.321)
  trial 4: x=[0.00, 1.00, 0.00, 0.34, 0.20, 1.00] y=0.7101 (norm 0.679)
  trial 5: x=[0.26, 0.00, 0.00, 0.54, 0.01, 0.00] y=0.7136 (norm 0.750)
  trial 6: x=[0.20, 0.00, 0.01, 0.50, 0.19, 0.00] y=0.7136 (norm 0.750)
  trial 7: x=[0.22, 0.00, 0.00, 0.35, 0.11, 1.00] y=0.7118 (norm 0.714)
  trial 8: x=[0.83, 0.00, 0.00, 0.06, 0.01, 0.00] y=0.6998 (norm 0.464)
  trial 9: x=[0.71, 0.00, 0.00, 0.24, 0.95, 1.00] y=0.7153 (norm 0.786)
  trial 10: x=[0.36, 0.00, 0.00, 0.06, 0.32, 1.00] y=0.7238 (norm 0.964)
  trial 11: x=[0.98, 0.00, 0.00, 0.06, 0.51, 1.00] y=0.7187 (norm 0.857)
  trial 12: x=[0.83, 0.00, 0.00, 0.51, 0.35, 1.00] y=0.7136 (norm 0.750)
  trial 13: x=[0.45, 0.00, 0.01, 0.21, 0.29, 0.00] y=0.7084 (norm 0.643)
  trial 14: x=[0.57, 0.00, 0.00, 0.10, 0.27, 1.00] y=0.7067 (norm 0.607)
  trial 15: x=[0.98, 0.00, 0.00, 0.15, 0.96, 1.00] y=0.7221 (norm 0.929)
  trial 16: x=[0.79, 0.00, 0.00, 0.58, 0.23, 0.00] y=0.7136 (norm 0.750)
  trial 17: x=[0.90, 0.00, 0.01, 0.45, 0.08, 1.00] y=0.7136 (norm 0.750)
  trial 18: x=[0.03, 0.00, 0.00, 0.10, 0.07, 1.00] y=0.7118 (norm 0.714)
  trial 19: x=[0.85, 0.00, 0.00, 0.56, 0.81, 0.00] y=0.7136 (norm 0.750)
  trial 20: x=[0.02, 0.00, 0.00, 0.13, 0.43, 0.00] y=0.705 (norm 0.571)
  trial 21: x=[0.88, 0.00, 0.00, 0.52, 0.04, 1.00] y=0.7136 (norm 0.750)
  trial 22: x=[0.69, 0.00, 0.00, 0.21, 0.79, 1.00] y=0.7221 (norm 0.929)
  trial 23: x=[0.73, 0.00, 0.00, 0.59, 0.12, 0.00] y=0.7136 (norm 0.750)
  trial 24: x=[0.89, 0.00, 0.00, 0.52, 0.62, 1.00] y=0.7136 (norm 0.750)
  trial 25: x=[0.14, 0.00, 0.00, 0.06, 0.63, 0.00] y=0.7256 (norm 1.000)
