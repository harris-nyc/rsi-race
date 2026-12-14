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

Optimize average incumbent quality throughout the episode on unseen tasks. Preserve the interface, deterministic behavior and resource limits.

## Diagnose the loss

Check validity and worst-case decision cost first. Separate numerical failures and timeouts from unsuccessful choices.

Compare early, middle and late incumbent gains. Estimate how much remaining score is available in each interval. Prioritize delays that affect many subsequent trials.

Distinguish individual traces from averages across starts. A strong example can conceal a severe failure on other starts. Compare its early incumbent with the reported average before drawing conclusions. Treat rounded scores and coordinates as approximate.

For a stalled trace, examine whether the observations distinguish candidates, whether the policy repeatedly samples a region with little remaining uncertainty, and whether it overlooks informative variation along individual features. Distinguish an initially flat response from a plateau reached after discovering a good region.

## Make one revision

State one failure mechanism and explain how the proposed change alters candidate ordering when that mechanism occurs. Identify an observable consequence that could disprove the explanation.

Preserve successful behavior where possible. Consider the tradeoff between finding new promising regions and refining a known good one. Check how the proposed rule behaves with identical scores, a single exceptional score, conflicting nearby observations, irrelevant features and duplicate configurations.

Use only information available at decision time. Avoid tuning to aliases, particular coordinates, score scales or the apparent identities of tasks.

## Check feasibility

Account separately for fitting on observed rows and scoring pending rows. Bound expensive work, temporary arrays and optimization iterations. Check numerical stability, deterministic tie handling and the mapping from candidate subsets back to original indices.

When execution is unavailable, reason through the first decision, a flat history and the largest decision. Explicitly distinguish untested assumptions from measured results.

## Evaluate and update

Predict a quantitative change over a specified trial range and identify a plausible regression. Compare paired starts when available. Check whether an average gain comes from broad improvements or one exceptional task.

A promotion result alone cannot identify which mechanism worked. Keep unresolved explanations provisional. Revise these instructions when the evidence reveals a recurring diagnostic or experimental blind spot.

=== CURRENT POLICY (policy.py) ===
"""Sequential search by expected improvement under a shared covariance model."""

import numpy as np
from scipy.linalg import cholesky
from scipy.linalg.lapack import dpotri
from scipy.optimize import minimize
from scipy.special import gammaln, ndtri, stdtr


# A small residual variance allows nearby configurations to disagree.
_NUGGET = 0.025
# Prior degrees of freedom for the unknown response variance.
_PRIOR_DF = 4.0
# Matern 3/2 correlation with length scale one third of the feature range.
_RATE = 3.0 * np.sqrt(3.0)

# Bound the amount of work even on unusually large configuration tables.
_MAX_ROWS = 24576
_MAX_FEATURES = 256
_PAIR_BUDGET = 10000000
_BATCH = 2048


def _targets(y):
    """Blend relative score gaps with a tie-aware normal rank transform."""
    if np.all(y == y[0]):
        return np.zeros_like(y), True

    raw = y / np.max(np.abs(y))
    raw = raw - raw.min()
    raw = raw - raw.mean()
    raw = raw / max(np.sqrt(np.mean(raw * raw)), 1e-15)

    below = np.sum(y[None, :] < y[:, None], axis=1)
    equal = np.sum(y[None, :] == y[:, None], axis=1)
    ranks = ndtri((below + 0.5 * equal) / len(y))
    ranks -= ranks.mean()
    ranks /= max(np.sqrt(np.mean(ranks * ranks)), 1e-15)

    z = raw + ranks
    z /= max(np.sqrt(np.mean(z * z)), 1e-15)
    return z, False


def _axis_kernel(a, b):
    t = np.subtract.outer(a, b)
    np.abs(t, out=t)
    t *= _RATE
    return (1.0 + t) * np.exp(-t)


def _kernel(s):
    # The first term shares evidence across individual features.
    # The fourth power permits interactions and more localized effects.
    s2 = s * s
    return 0.5 * (s + s2 * s2)


def _weights(theta):
    w = np.exp(theta - np.max(theta))
    return w / w.sum()


def _factor(s):
    c = _kernel(s)
    c.flat[::len(c) + 1] += _NUGGET
    lower = cholesky(c, lower=True, check_finite=False)
    half_logdet = np.sum(np.log(np.diag(lower)))
    inverse, info = dpotri(lower, lower=1)
    if info != 0:
        raise np.linalg.LinAlgError("Covariance inversion failed")
    inverse = np.tril(inverse) + np.tril(inverse, -1).T
    return inverse, half_logdet


def _fit(parts, z, flat):
    """Regularized feature relevance fit using only observed pairs."""
    d, n, _ = parts.shape
    df = n + _PRIOR_DF

    def objective(theta):
        w = _weights(theta)
        s = np.einsum("h,hij->ij", w, parts, optimize=False)
        inverse, half_logdet = _factor(s)
        alpha = inverse @ z
        scale_sum = _PRIOR_DF + z @ alpha

        # Integrate out the response variance. A unit normal prior on
        # log weights shrinks relevance toward equal weights.
        value = (half_logdet + 0.5 * df * np.log(scale_sum)
                 + 0.5 * np.dot(theta, theta))

        g = 0.5 * (inverse - (df / scale_sum) * np.outer(alpha, alpha))
        g *= 0.5 + 2.0 * s * s * s
        dw = np.einsum("ij,hij->h", g, parts, optimize=False)
        gradient = w * (dw - np.dot(w, dw)) + theta
        return float(value), gradient

    theta = np.zeros(d)
    if not flat and d > 1:
        result = minimize(
            objective, theta, method="L-BFGS-B", jac=True,
            bounds=[(-4.0, 4.0)] * d,
            options={"maxiter": 12, "maxfun": 20, "maxls": 6,
                     "ftol": 1e-6, "gtol": 1e-4}
        )
        if np.isfinite(result.fun) and np.all(np.isfinite(result.x)):
            theta = result.x

    w = _weights(theta)
    s = np.einsum("h,hij->ij", w, parts, optimize=False)
    inverse, _ = _factor(s)
    alpha = inverse @ z
    scale2 = (_PRIOR_DF + z @ alpha) / df
    return w, inverse, alpha, scale2, df


def _acquisition(x, observed, w, inverse, alpha, scale2, df, best, flat):
    s = np.zeros((len(x), len(observed)))
    for j in range(len(w)):
        s += w[j] * _axis_kernel(x[:, j], observed[:, j])

    cross = _kernel(s)
    projected = np.einsum("ij,jk->ik", cross, inverse, optimize=False)
    variance = 1.0 - np.einsum("ij,ij->i", projected, cross,
                               optimize=False)
    variance = np.maximum(variance, 1e-12)

    # With identical responses there is no supported direction of
    # improvement. Seek the least predictable available configuration.
    if flat:
        return variance

    mean = np.einsum("ij,j->i", cross, alpha, optimize=False)
    sigma = np.sqrt(scale2 * variance)
    improvement = mean - best
    t = improvement / sigma

    # Expected positive improvement under the Student-t predictive law.
    log_norm = (gammaln(0.5 * (df + 1.0)) - gammaln(0.5 * df)
                - 0.5 * np.log(df * np.pi))
    density = np.exp(log_norm - 0.5 * (df + 1.0)
                     * np.log1p(t * t / df))
    ei = (improvement * stdtr(df, t)
          + sigma * ((df + t * t) / (df - 1.0)) * density)
    return np.maximum(ei, 0.0)


def suggest(X_observed, y_observed, X_pending, seed) -> int:
    rng = np.random.default_rng(int(seed) % (1 << 64))
    pending = np.asarray(X_pending)
    observed = np.asarray(X_observed)
    y = np.asarray(y_observed, dtype=float).reshape(-1)
    m, d = pending.shape
    n = len(y)

    if m == 1:
        return 0
    if d == 0 or not np.all(np.isfinite(y)):
        return int(rng.integers(m))

    if d > _MAX_FEATURES:
        columns = rng.choice(d, _MAX_FEATURES, replace=False)
    else:
        columns = np.arange(d)

    count = min(m, _MAX_ROWS,
                max(1, _PAIR_BUDGET // (n * len(columns))))
    if count < m:
        rows = rng.choice(m, count, replace=False)
    else:
        rows = np.arange(m)

    xo = np.asarray(observed[:, columns], dtype=float)
    xp = np.asarray(pending[np.ix_(rows, columns)], dtype=float)

    # Constant columns carry no information about differences.
    active = (np.maximum(xo.max(axis=0), xp.max(axis=0))
              > np.minimum(xo.min(axis=0), xp.min(axis=0)))
    if not np.any(active):
        return int(rows[rng.integers(count)])
    xo = xo[:, active]
    xp = xp[:, active]

    z, flat = _targets(y)
    parts = np.empty((xo.shape[1], n, n))
    for j in range(xo.shape[1]):
        parts[j] = _axis_kernel(xo[:, j], xo[:, j])

    try:
        w, inverse, alpha, scale2, df = _fit(parts, z, flat)
    except np.linalg.LinAlgError:
        # Retain a deterministic coverage rule in case of numerical failure.
        s = np.zeros((count, n))
        for j in range(xo.shape[1]):
            s += _axis_kernel(xp[:, j], xo[:, j])
        return int(rows[np.argmin(s.max(axis=1))])

    scores = np.empty(count)
    best = float(z.max())
    for start in range(0, count, _BATCH):
        stop = min(start + _BATCH, count)
        scores[start:stop] = _acquisition(
            xp[start:stop], xo, w, inverse, alpha, scale2, df, best, flat
        )

    finite = np.isfinite(scores)
    if not np.any(finite):
        return int(rows[rng.integers(count)])
    scores[~finite] = -np.inf
    maximum = scores.max()
    tolerance = 1e-12 * max(1.0, abs(maximum))
    tied = np.flatnonzero(scores >= maximum - tolerance)
    return int(rows[tied[rng.integers(len(tied))]])

DEVELOPMENT EVIDENCE (dev tasks only; these tasks are never used for selection or test)
Current policy: mean dev score 0.9349 over 12 tasks x 3 starts. Policy failures: 0 episodes. CPU/decision mean 0.004s, max 0.017s.
Branch history: G1 promoted
Previous attempts in this line of work (what was tried, in the proposer's own words):
  G1 promoted (dev 0.9349): The current policy gives every candidate nearest to a top-scoring observation the same prediction. Random tie-breaking ignores both proximity and how thoroughly a region has been sampled. D03's first start spent all 25 decisions on two score levels without improving its incumbent. D05's illustrated start reached 0.842 immediately, yet its trial-one average was only 0.281. The successful example co
Previous attempt: promoted. beat the current policy on held-out selection tasks
  Its dev score was 0.9349; policy failures 0.

Per task (alias | n configs | d features | mean score | incumbent after trials 1,3,5,10,15,20,25,... averaged over starts | failures):
D01 | n=296 | d=3 | 0.977 | 0.835 0.909 0.947 1.000 1.000 1.000 1.000 | 0
D02 | n=9874 | d=8 | 0.852 | 0.796 0.806 0.806 0.806 0.838 0.912 0.912 | 0
D03 | n=5971 | d=6 | 0.939 | 0.660 0.770 0.879 0.976 1.000 1.000 1.000 | 0
D04 | n=970 | d=6 | 0.967 | 0.910 0.943 0.943 0.952 0.955 1.000 1.000 | 0
D05 | n=99 | d=2 | 0.919 | 0.053 0.737 1.000 1.000 1.000 1.000 1.000 | 0
D06 | n=112 | d=8 | 0.999 | 0.972 1.000 1.000 1.000 1.000 1.000 1.000 | 0
D07 | n=8793 | d=10 | 0.964 | 0.801 0.900 0.967 0.973 0.977 0.985 0.993 | 0
D08 | n=483 | d=2 | 0.787 | 0.667 0.667 0.667 0.667 0.667 1.000 1.000 | 0
D09 | n=2618 | d=18 | 0.994 | 0.986 0.987 0.992 0.995 0.995 0.995 0.996 | 0
D10 | n=1979 | d=10 | 0.994 | 0.982 0.987 0.987 0.996 0.997 0.997 0.997 | 0
D11 | n=200 | d=9 | 0.836 | 0.821 0.821 0.821 0.821 0.845 0.845 0.857 | 0
D12 | n=672 | d=9 | 0.992 | 0.969 0.978 0.987 0.992 0.998 0.999 0.999 | 0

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
  trial 2: x=[0.90, 0.62] y=0.6533 (norm 0.000)
  trial 3: x=[0.27, 0.95] y=0.6533 (norm 0.000)
  trial 4: x=[0.91, 0.14] y=0.6533 (norm 0.000)
  trial 5: x=[0.29, 0.00] y=0.9995 (norm 0.999)
  trial 6: x=[0.18, 0.00] y=0.9995 (norm 0.999)
  trial 7: x=[0.31, 0.40] y=0.6533 (norm 0.000)
  trial 8: x=[0.41, 0.00] y=0.9995 (norm 0.999)
  trial 9: x=[0.12, 0.68] y=0.6533 (norm 0.000)
  trial 10: x=[0.61, 0.85] y=0.6533 (norm 0.000)
  trial 11: x=[0.89, 0.00] y=0.6533 (norm 0.000)
  trial 12: x=[0.49, 0.00] y=0.8836 (norm 0.664)
  trial 13: x=[0.36, 0.00] y=0.9995 (norm 0.999)
  trial 14: x=[0.24, 0.08] y=0.6533 (norm 0.000)
  trial 15: x=[0.00, 0.00] y=0.866 (norm 0.614)
  trial 16: x=[0.51, 0.57] y=0.6533 (norm 0.000)
  trial 17: x=[0.11, 0.00] y=0.9995 (norm 0.999)
  trial 18: x=[0.00, 0.45] y=0.6533 (norm 0.000)
  trial 19: x=[0.42, 0.84] y=0.6533 (norm 0.000)
  trial 20: x=[0.95, 0.38] y=0.6533 (norm 0.000)
  trial 21: x=[0.08, 0.00] y=0.9995 (norm 0.999)
  trial 22: x=[0.73, 0.74] y=0.6533 (norm 0.000)
  trial 23: x=[0.38, 0.00] y=1 (norm 1.000)
  trial 24: x=[0.37, 0.00] y=0.9995 (norm 0.999)
  trial 25: x=[0.33, 0.00] y=0.9995 (norm 0.999)
D11 (score 0.823; best possible normalized 1.000):
  init 1: x=[0.32, 0.00, 0.00, 0.28, 0.13, 1.00] y=0.705 (norm 0.571)
  init 2: x=[0.85, 0.00, 0.00, 0.37, 0.81, 1.00] y=0.7084 (norm 0.643)
  init 3: x=[0.74, 0.00, 0.01, 0.35, 0.10, 0.00] y=0.7153 (norm 0.786)
  init 4: x=[0.20, 0.00, 0.00, 0.23, 0.86, 1.00] y=0.717 (norm 0.821)
  init 5: x=[0.62, 0.00, 0.01, 0.10, 0.88, 1.00] y=0.6775 (norm 0.000)
  trial 1: x=[0.11, 0.00, 0.00, 0.39, 0.75, 0.00] y=0.7101 (norm 0.679)
  trial 2: x=[0.19, 0.00, 0.00, 0.36, 0.93, 1.00] y=0.693 (norm 0.321)
  trial 3: x=[1.00, 0.00, 0.00, 0.32, 0.30, 0.00] y=0.6964 (norm 0.393)
  trial 4: x=[0.00, 1.00, 0.00, 0.34, 0.20, 1.00] y=0.7101 (norm 0.679)
  trial 5: x=[0.73, 0.00, 0.00, 0.59, 0.12, 0.00] y=0.7136 (norm 0.750)
  trial 6: x=[0.06, 0.00, 0.01, 0.52, 0.99, 1.00] y=0.693 (norm 0.321)
  trial 7: x=[0.85, 0.00, 0.00, 0.23, 0.03, 0.00] y=0.7101 (norm 0.679)
  trial 8: x=[0.28, 0.00, 0.00, 0.06, 0.49, 0.00] y=0.7015 (norm 0.500)
  trial 9: x=[0.76, 0.00, 0.00, 0.46, 0.61, 0.00] y=0.7153 (norm 0.786)
  trial 10: x=[0.74, 0.00, 0.00, 0.56, 0.65, 0.00] y=0.7136 (norm 0.750)
  trial 11: x=[0.73, 0.00, 0.00, 0.34, 0.96, 0.00] y=0.6947 (norm 0.357)
  trial 12: x=[0.06, 0.00, 0.00, 0.06, 0.66, 1.00] y=0.6998 (norm 0.464)
  trial 13: x=[0.90, 0.00, 0.00, 0.57, 0.56, 0.00] y=0.7136 (norm 0.750)
  trial 14: x=[0.79, 0.00, 0.00, 0.58, 0.23, 0.00] y=0.7136 (norm 0.750)
  trial 15: x=[0.29, 0.00, 0.00, 0.41, 0.78, 1.00] y=0.693 (norm 0.321)
  trial 16: x=[0.14, 0.00, 0.00, 0.17, 0.79, 0.00] y=0.681 (norm 0.071)
  trial 17: x=[0.20, 0.00, 0.01, 0.50, 0.19, 0.00] y=0.7136 (norm 0.750)
  trial 18: x=[0.02, 0.00, 0.00, 0.43, 0.43, 0.00] y=0.7084 (norm 0.643)
  trial 19: x=[0.45, 0.00, 0.00, 0.49, 0.51, 0.00] y=0.7136 (norm 0.750)
  trial 20: x=[0.03, 0.00, 0.00, 0.27, 0.43, 1.00] y=0.6895 (norm 0.250)
  trial 21: x=[0.24, 0.00, 0.00, 0.41, 0.01, 0.00] y=0.7136 (norm 0.750)
  trial 22: x=[0.90, 0.00, 0.01, 0.45, 0.08, 1.00] y=0.7136 (norm 0.750)
  trial 23: x=[0.58, 0.00, 0.00, 0.46, 0.20, 0.00] y=0.7136 (norm 0.750)
  trial 24: x=[0.41, 0.00, 0.00, 0.54, 0.54, 0.00] y=0.7136 (norm 0.750)
  trial 25: x=[0.26, 0.00, 0.00, 0.00, 0.18, 1.00] y=0.7187 (norm 0.857)
