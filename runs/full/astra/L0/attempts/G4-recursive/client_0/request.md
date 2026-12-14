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

## Locate recoverable loss

Check validity and worst-case decision cost first. Separate numerical failures and timeouts from unsuccessful choices.

Estimate each task's contribution to the total deficit from perfect performance. Compare early, middle and late incumbent gains. Prioritize delays affecting many subsequent trials.

Compare illustrated starts with aggregate curves before diagnosing a failure. When possible subtract the illustrated incumbent from the sum across starts to estimate the remaining starts' average. A trace already at the optimum cannot explain a deficit on other starts. A flat incumbent curve does not establish that all observed responses were equal.

## Identify the mechanism

Separate candidate representation, response transformation, predictive fit and acquisition. Identify which stage could cause a poor ordering and give a competing explanation.

For geometry changes, distinguish exact ties from similar printed coordinates. Check whether a feature's occupied range is concentrated, whether distances reflect meaningful variation, and whether changing distances would suppress exploration of rare values. Rounded traces alone cannot establish the distribution of pending rows.

For acquisition changes, distinguish a lack of useful predictions from excessive confidence or an inappropriate tradeoff between exploration and refinement. Consider both the value of an immediate gain and the remaining opportunities to benefit from information.

## Make one revision

Describe a candidate ordering that should change and a situation where successful behavior should remain intact. Keep unrelated components fixed. Justify constants using the scale or uncertainty of the underlying calculation where possible.

Reason through identical responses, one exceptional score, conflicting neighbors, irrelevant features, repeated coordinates, duplicates and a nearly exhausted candidate set.

Avoid tuning to aliases, individual coordinates, score scales or inferred task identities. Use only information available at decision time.

## Verify and learn

Account for preprocessing, fitting and candidate scoring separately. Bound temporary arrays, optimization iterations and any sampling. Check numerical stability, deterministic ties and original row indices.

When execution is unavailable, inspect the first decision, a flat history and the largest decision analytically. Label untested assumptions explicitly.

Predict a quantitative change for a specified interval and a plausible regression. Compare paired starts when available. Report whether gains are broad or concentrated, and check early improvements against late losses.

=== CURRENT POLICY (policy.py) ===
"""Sequential search by expected improvement with density-aware input scaling."""

import numpy as np
from scipy.linalg import cholesky
from scipy.linalg.lapack import dpotri
from scipy.optimize import minimize
from scipy.special import gammaln, ndtri, stdtr


_NUGGET = 0.025
_PRIOR_DF = 4.0
_RATE = 3.0 * np.sqrt(3.0)

# Allow a discrepancy of one third of the kernel length scale between
# the original coordinate and its normalized empirical midrank.
_WARP_TOL = 1.0 / 9.0

_MAX_ROWS = 24576
_MAX_FEATURES = 256
_PAIR_BUDGET = 10000000
_BATCH = 2048


def _warp_inputs(xo, xp):
    """Expand crowded coordinate ranges while retaining raw distances.

    Pool evaluated and candidate rows so that a change in evaluation
    status alone cannot change the geometry of a fully scored table.
    """
    n = len(xo)
    x = np.concatenate((xo, xp), axis=0)

    for j in range(x.shape[1]):
        levels, inverse, counts = np.unique(
            x[:, j], return_inverse=True, return_counts=True
        )
        if len(levels) <= 2:
            continue

        # Equal coordinates share a midrank. Normalize the two extreme
        # midranks to the endpoints of the feature range.
        mid = np.cumsum(counts, dtype=float) - 0.5 * counts
        quantile = (mid - mid[0]) / (mid[-1] - mid[0])
        delta = quantile - levels
        discrepancy = float(np.max(np.abs(delta)))

        # Use the smallest convex adjustment that brings the maximum
        # discrepancy within tolerance. Near-uniform axes are unchanged.
        if discrepancy > _WARP_TOL:
            weight = 1.0 - _WARP_TOL / discrepancy
            warped = levels + weight * delta
            x[:, j] = warped[inverse.reshape(-1)]

    return x[:n], x[n:]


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
    # Share evidence across individual features and allow interactions.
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

        # Integrate out response variance and shrink log relevance
        # toward equal weights.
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

    active = (np.maximum(xo.max(axis=0), xp.max(axis=0))
              > np.minimum(xo.min(axis=0), xp.min(axis=0)))
    if not np.any(active):
        return int(rows[rng.integers(count)])
    xo = xo[:, active]
    xp = xp[:, active]

    # Apply the same coordinate transformation to every kernel evaluation.
    xo, xp = _warp_inputs(xo, xp)

    z, flat = _targets(y)
    parts = np.empty((xo.shape[1], n, n))
    for j in range(xo.shape[1]):
        parts[j] = _axis_kernel(xo[:, j], xo[:, j])

    try:
        w, inverse, alpha, scale2, df = _fit(parts, z, flat)
    except np.linalg.LinAlgError:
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
Current policy: mean dev score 0.9592 over 12 tasks x 3 starts. Policy failures: 0 episodes. CPU/decision mean 0.005s, max 0.028s.
Branch history: G1 promoted; G2 promoted; G3 rejected
Previous attempts in this line of work (what was tried, in the proposer's own words):
  G1 promoted (dev 0.9349): The current policy gives every candidate nearest to a top-scoring observation the same prediction. Random tie-breaking ignores both proximity and how thoroughly a region has been sampled. D03's first start spent all 25 decisions on two score levels without improving its incumbent. D05's illustrated start reached 0.842 immediately, yet its trial-one average was only 0.281. The successful example co
  G2 promoted (dev 0.9592): D08, D11 and D02 account for about 67% of the aggregate development deficit. D08's illustrated start was already optimal, while its average incumbent remained at 0.667 through trial 15. D11's illustrated start only improved at trial 25. Both traces show features crowded near zero at the displayed precision.

The current kernel assigns correlation above 0.998 to coordinates 0.01 apart. Even fitting
  G3 rejected (dev 0.9669): D03 contributes about 23% of the current development deficit. Its mean incumbent stays at 0.660 through trial five. In the illustrated start, seven successive choices reproduce the initial maximum. The fourth displayed coordinate separates the initial poor and better observations, yet the search moves only gradually toward smaller values before a substantial improvement at trial eight.

The statio
Previous attempt: rejected. valid but did not beat the current policy on held-out selection tasks
  Its dev score was 0.9669; policy failures 0.

Per task (alias | n configs | d features | mean score | incumbent after trials 1,3,5,10,15,20,25,... averaged over starts | failures):
D01 | n=296 | d=3 | 0.977 | 0.835 0.909 0.947 1.000 1.000 1.000 1.000 | 0
D02 | n=9874 | d=8 | 0.869 | 0.810 0.810 0.819 0.866 0.870 0.907 0.921 | 0
D03 | n=5971 | d=6 | 0.888 | 0.660 0.660 0.660 0.883 0.980 1.000 1.000 | 0
D04 | n=970 | d=6 | 0.965 | 0.910 0.910 0.910 0.955 1.000 1.000 1.000 | 0
D05 | n=99 | d=2 | 0.971 | 0.333 1.000 1.000 1.000 1.000 1.000 1.000 | 0
D06 | n=112 | d=8 | 0.999 | 0.963 1.000 1.000 1.000 1.000 1.000 1.000 | 0
D07 | n=8793 | d=10 | 0.953 | 0.801 0.885 0.890 0.967 0.977 0.997 0.998 | 0
D08 | n=483 | d=2 | 1.000 | 1.000 1.000 1.000 1.000 1.000 1.000 1.000 | 0
D09 | n=2618 | d=18 | 0.994 | 0.991 0.991 0.992 0.995 0.995 0.995 0.995 | 0
D10 | n=1979 | d=10 | 0.997 | 0.988 0.992 0.992 0.999 0.999 0.999 0.999 | 0
D11 | n=200 | d=9 | 0.907 | 0.821 0.857 0.857 0.905 0.929 0.929 0.988 | 0
D12 | n=672 | d=9 | 0.991 | 0.969 0.978 0.984 0.991 0.996 0.999 0.999 | 0

Failures of the current policy (first 3):
  none

Example traces (first start of the two lowest-scoring dev tasks). Each step: trial, chosen config (first 6 features), recorded score.
D02 (score 0.844; best possible normalized 1.000):
  init 1: x=[0.05, 0.25, 0.00, 0.00, 1.00, 1.00] y=0.731 (norm 0.486)
  init 2: x=[0.23, 0.39, 0.00, 0.00, 1.00, 1.00] y=0.753 (norm 0.792)
  init 3: x=[0.46, 0.00, 1.00, 0.80, 0.00, 0.00] y=0.71 (norm 0.194)
  init 4: x=[0.38, 0.00, 1.00, 0.40, 0.00, 0.00] y=0.734 (norm 0.528)
  init 5: x=[0.57, 0.00, 1.00, 1.00, 0.00, 0.00] y=0.709 (norm 0.181)
  trial 1: x=[0.34, 0.77, 0.00, 0.00, 1.00, 1.00] y=0.698 (norm 0.028)
  trial 2: x=[0.22, 0.00, 1.00, 0.00, 1.00, 0.00] y=0.75 (norm 0.750)
  trial 3: x=[1.00, 0.39, 0.00, 0.00, 1.00, 1.00] y=0.747 (norm 0.708)
  trial 4: x=[1.00, 0.00, 1.00, 0.00, 1.00, 0.00] y=0.744 (norm 0.667)
  trial 5: x=[0.18, 0.00, 1.00, 0.00, 1.00, 0.00] y=0.72 (norm 0.333)
  trial 6: x=[0.47, 0.40, 0.00, 0.00, 1.00, 1.00] y=0.756 (norm 0.833)
  trial 7: x=[0.58, 0.42, 0.00, 0.00, 1.00, 1.00] y=0.75 (norm 0.750)
  trial 8: x=[0.38, 0.36, 0.00, 0.00, 1.00, 1.00] y=0.752 (norm 0.778)
  trial 9: x=[0.37, 0.47, 0.00, 0.00, 1.00, 1.00] y=0.743 (norm 0.653)
  trial 10: x=[0.51, 0.15, 0.00, 0.00, 1.00, 1.00] y=0.739 (norm 0.597)
  trial 11: x=[0.52, 0.00, 1.00, 0.00, 1.00, 0.00] y=0.748 (norm 0.722)
  trial 12: x=[0.70, 0.36, 0.00, 0.00, 1.00, 1.00] y=0.75 (norm 0.750)
  trial 13: x=[0.00, 0.00, 1.00, 0.00, 1.00, 0.00] y=0.746 (norm 0.694)
  trial 14: x=[0.98, 1.00, 0.00, 0.00, 1.00, 1.00] y=0.7 (norm 0.056)
  trial 15: x=[0.48, 0.35, 0.00, 0.00, 1.00, 1.00] y=0.757 (norm 0.847)
  trial 16: x=[0.49, 0.34, 0.00, 0.00, 1.00, 1.00] y=0.757 (norm 0.847)
  trial 17: x=[0.49, 0.34, 0.00, 0.00, 1.00, 1.00] y=0.757 (norm 0.847)
  trial 18: x=[0.51, 0.35, 0.00, 0.00, 1.00, 1.00] y=0.76 (norm 0.889)
  trial 19: x=[1.00, 0.00, 1.00, 0.40, 0.00, 0.00] y=0.714 (norm 0.250)
  trial 20: x=[0.55, 0.30, 0.00, 0.00, 1.00, 1.00] y=0.758 (norm 0.861)
  trial 21: x=[0.85, 0.29, 0.00, 0.00, 1.00, 1.00] y=0.743 (norm 0.653)
  trial 22: x=[0.74, 0.00, 1.00, 0.00, 1.00, 0.00] y=0.746 (norm 0.694)
  trial 23: x=[0.30, 0.31, 0.00, 0.00, 1.00, 1.00] y=0.749 (norm 0.736)
  trial 24: x=[0.01, 0.38, 0.00, 0.00, 1.00, 1.00] y=0.747 (norm 0.708)
  trial 25: x=[0.57, 0.34, 0.00, 0.00, 1.00, 1.00] y=0.76 (norm 0.889)
D03 (score 0.903; best possible normalized 1.000):
  init 1: x=[0.08, 0.00, 0.15, 0.96, 0.76, 0.00] y=0.5755 (norm 0.000)
  init 2: x=[0.08, 0.00, 0.61, 0.70, 0.52, 0.00] y=0.7574 (norm 0.660)
  init 3: x=[1.00, 0.00, 0.83, 0.75, 0.07, 0.00] y=0.7574 (norm 0.660)
  init 4: x=[0.17, 0.00, 0.98, 0.94, 0.17, 0.00] y=0.5755 (norm 0.000)
  init 5: x=[0.13, 0.00, 0.90, 0.95, 0.28, 0.00] y=0.5755 (norm 0.000)
  trial 1: x=[0.88, 0.00, 0.69, 0.65, 0.48, 0.00] y=0.7574 (norm 0.660)
  trial 2: x=[0.83, 0.00, 0.66, 0.67, 0.00, 1.00] y=0.7574 (norm 0.660)
  trial 3: x=[0.45, 0.00, 0.58, 0.68, 0.03, 0.00] y=0.7574 (norm 0.660)
  trial 4: x=[0.00, 1.00, 0.56, 0.68, 0.21, 0.00] y=0.7574 (norm 0.660)
  trial 5: x=[0.00, 1.00, 0.78, 0.60, 1.00, 0.00] y=0.7574 (norm 0.660)
  trial 6: x=[0.82, 0.00, 0.37, 0.72, 1.00, 0.00] y=0.7574 (norm 0.660)
  trial 7: x=[1.00, 0.00, 0.14, 0.54, 0.21, 0.00] y=0.7574 (norm 0.660)
  trial 8: x=[0.55, 0.00, 0.22, 0.21, 0.00, 1.00] y=0.8481 (norm 0.989)
  trial 9: x=[0.17, 0.00, 0.00, 0.56, 0.00, 1.00] y=0.7574 (norm 0.660)
  trial 10: x=[0.45, 0.00, 0.88, 0.17, 1.00, 0.00] y=0.8442 (norm 0.975)
  trial 11: x=[0.28, 0.00, 0.44, 0.20, 0.97, 0.00] y=0.8511 (norm 1.000)
  trial 12: x=[0.82, 0.00, 0.51, 0.26, 0.55, 0.00] y=0.8314 (norm 0.929)
  trial 13: x=[0.43, 0.00, 0.49, 1.00, 0.00, 1.00] y=0.5755 (norm 0.000)
  trial 14: x=[0.20, 0.00, 0.17, 0.26, 0.86, 0.00] y=0.8357 (norm 0.944)
  trial 15: x=[0.00, 1.00, 0.49, 0.86, 0.59, 0.00] y=0.7574 (norm 0.660)
  trial 16: x=[0.47, 0.00, 0.31, 0.28, 0.52, 0.00] y=0.827 (norm 0.913)
  trial 17: x=[0.92, 0.00, 1.00, 0.22, 0.17, 0.00] y=0.7781 (norm 0.735)
  trial 18: x=[0.88, 0.00, 0.29, 0.88, 0.00, 1.00] y=0.7574 (norm 0.660)
  trial 19: x=[0.90, 0.00, 0.36, 0.26, 0.86, 0.00] y=0.8343 (norm 0.939)
  trial 20: x=[0.65, 0.00, 0.14, 0.27, 0.93, 0.00] y=0.833 (norm 0.934)
  trial 21: x=[0.38, 0.00, 0.59, 0.82, 0.00, 1.00] y=0.7574 (norm 0.660)
  trial 22: x=[0.55, 0.00, 0.76, 0.88, 0.97, 0.00] y=0.7574 (norm 0.660)
  trial 23: x=[0.00, 1.00, 0.29, 0.91, 0.90, 0.00] y=0.5923 (norm 0.061)
  trial 24: x=[0.85, 0.00, 0.00, 0.84, 0.93, 0.00] y=0.7574 (norm 0.660)
  trial 25: x=[0.27, 0.00, 0.42, 0.36, 0.07, 0.00] y=0.7574 (norm 0.660)
