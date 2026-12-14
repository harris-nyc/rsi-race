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

Optimize mean anytime performance on unseen tasks. Use development evidence to investigate mechanisms and treat promotion as a separate, noisy observation.

1. Audit validity and resource use first. Check the interface, seed determinism, numerical stability, candidate index mapping and maximum array sizes. Distinguish executed checks from theoretical estimates. Respect the available tools.

2. Account for lost reward. Estimate the contribution of each task to the aggregate deficit and separate early, middle and late losses. Prioritize changes that can affect decisions while substantial reward remains recoverable.

3. Check whether the displayed starts represent the failures. When an example and a multi-start mean are available, derive the average of the remaining starts. A perfect example can reveal the behavior of the decision rule but cannot explain losses on other starts.

4. For each proposed mechanism, identify the earliest decision at which the necessary evidence was available. Separate observations before that decision from outcomes revealed later. Discount examples of wasted trials after a near-optimal incumbent when estimating potential gains. Never infer unobserved features or counterfactual scores from a partial trace.

5. Inspect the policy mathematically. Describe which observations can influence a candidate and under what conditions that influence disappears. Consider ties, isolated high scores, repeated configurations, redundant features, uneven feature densities and sparse data. Identify a setting where the proposed change should hurt.

6. Choose one coherent intervention. Preserve unrelated behavior and, where practical, use paired comparisons sharing the same random draws and candidate pools. Explain the scale of new constants. Account for both fitting and prediction costs, including temporary arrays.

7. Predict a numerical change in a time-specific metric and an aggregate metric. Specify evidence that would challenge the mechanism. When results arrive, compare them with the prediction across tasks and starts. Check sensitivity to the largest gain and regressions on previously strong tasks. Promotion alone cannot isolate a cause.

8. Improve these instructions when the research process reveals a concrete weakness. Keep them general, self-contained and free of task identities, answers and external state.

=== CURRENT POLICY (policy.py) ===
"""Rank-based Bayesian search with uncertainty over feature interactions."""
import math

import numpy as np
from scipy.spatial.distance import cdist
from scipy.special import ndtri, stdtr


MAX_ROWS = 16384
MAX_FEATURES = 128
MAX_ENTRIES = 262144

N_PRIOR = 128
N_PREDICT = 8
PRIOR_DF = 4.0

# The alternative covariance allocates twice as much prior variance
# to transferable main effects as to joint interactions.
MAIN_FRACTION = 2.0 / 3.0
MAIN_LENGTH = 0.25
BLOCK_SIZE = 4


def _midranks(x):
    _, inverse, counts = np.unique(x, return_inverse=True, return_counts=True)
    probabilities = (np.cumsum(counts) - 0.5 * counts) / len(x)
    return probabilities[inverse.reshape(-1)]


def _covariance(squared_distance):
    """Matern 5/2 correlation."""
    r = np.sqrt(5.0 * squared_distance)
    return (1.0 + r + r * r / 3.0) * np.exp(-r)


def _main_covariance(x, z, weights):
    """Weighted sum of independent one-dimensional correlations."""
    # Reuse each feature's correlations across all relevance draws.
    # Blocking bounds the temporary feature-by-observation-by-candidate
    # array even when the pending pool reaches the entry limit.
    a = np.ascontiguousarray(x.T)
    b = np.ascontiguousarray(z.T)
    result = np.empty((len(weights), len(x), len(z)))
    factor = -0.5 / (MAIN_LENGTH * MAIN_LENGTH)
    for start in range(0, len(x), BLOCK_SIZE):
        stop = min(start + BLOCK_SIZE, len(x))
        kernel = a[:, start:stop, None] - b[:, None, :]
        np.square(kernel, out=kernel)
        kernel *= factor
        np.exp(kernel, out=kernel)
        np.einsum(
            "hd,dij->hij",
            weights,
            kernel,
            out=result[:, start:stop, :],
            optimize=False,
        )
        del kernel
    return result


def _whiten(lower, rhs):
    """In-place forward substitution for batches of small systems."""
    for i in range(lower.shape[-1]):
        if i:
            rhs[..., i, :] -= np.einsum(
                "...j,...jk->...k",
                lower[..., i, :i],
                rhs[..., :i, :],
                optimize=False,
            )
        rhs[..., i, :] /= lower[..., i, i, None]
    return rhs


def _posterior(x, pair_variance, target, rng):
    """Compare paired interaction and main-effect covariance priors."""
    n, d = x.shape
    h = N_PRIOR

    length = 0.25 * 8.0 ** ((np.arange(h) + 0.5) / h)

    log_weights = rng.standard_normal((h, d))
    log_weights *= rng.uniform(0.0, 3.0, size=(h, 1))
    log_weights -= log_weights.max(axis=1, keepdims=True)
    weights = np.exp(log_weights)

    # The additive component has unit marginal variance for every draw.
    main_weights = weights / weights.sum(axis=1, keepdims=True)
    normalizer = np.einsum("hd,d->h", weights, pair_variance)
    weights /= (normalizer * length ** 2)[:, None]

    noise = np.exp(rng.uniform(math.log(0.001), math.log(0.1), size=h))
    differences = (x[:, None, :] - x[None, :, :]) ** 2
    distances = np.einsum(
        "hd,ijd->hij", weights, differences, optimize=False
    )
    radial = _covariance(distances)
    hybrid = _main_covariance(x, x, main_weights)
    hybrid *= MAIN_FRACTION
    hybrid += (1.0 - MAIN_FRACTION) * radial

    # Both families use the same relevance draws, interaction lengths,
    # observation noise, variance prior and prior probability.
    covariance = np.stack((radial, hybrid), axis=0)
    diag = np.arange(n)
    covariance[..., diag, diag] += noise[None, :, None]
    lower = np.linalg.cholesky(covariance)

    rhs = np.broadcast_to(target[:, None], (2, h, n, 1)).copy()
    white = _whiten(lower, rhs)[..., 0]
    energy = np.einsum("fhi,fhi->fh", white, white, optimize=False)
    df = PRIOR_DF + n

    if np.ptp(target) == 0.0:
        mass = np.ones((2, h))
    else:
        log_mass = -np.log(
            np.diagonal(lower, axis1=-2, axis2=-1)
        ).sum(axis=-1)
        log_mass -= 0.5 * df * np.log1p(energy / PRIOR_DF)
        mass = np.exp(log_mass - log_mass.max())

    # Stratify the marginal distribution of the shared draws, then
    # integrate both families conditionally at each selected draw.
    marginal = mass.sum(axis=0)
    cumulative = np.cumsum(marginal)
    points = cumulative[-1] * (np.arange(N_PREDICT) + 0.5) / N_PREDICT
    chosen = np.searchsorted(cumulative, points)
    chosen, multiplicity = np.unique(chosen, return_counts=True)
    mixture = mass[:, chosen] / marginal[None, chosen]
    mixture *= multiplicity[None, :]
    scales = (PRIOR_DF + energy) / df
    return (
        weights[chosen],
        main_weights[chosen],
        lower[:, chosen],
        white[:, chosen],
        scales[:, chosen],
        mixture,
    )


def _expected_improvement(delta, scale, df, log_constant):
    """Expected positive improvement under a Student-t prediction."""
    u = delta / scale
    density = np.exp(
        log_constant - 0.5 * (df + 1.0) * np.log1p(u * u / df)
    )
    improvement = (
        delta * stdtr(df, u)
        + scale * (df + u * u) * density / (df - 1.0)
    )
    return np.maximum(improvement, 0.0)


def suggest(X_observed, y_observed, X_pending, seed) -> int:
    rng = np.random.default_rng(int(seed) % (1 << 64))
    observed = np.asarray(X_observed)
    pending = np.asarray(X_pending)
    y = np.asarray(y_observed, dtype=float).reshape(-1)
    m, d = pending.shape
    n = len(y)

    if m == 1:
        return 0
    if d == 0:
        return int(rng.integers(m))

    if d > MAX_FEATURES:
        columns = rng.choice(d, MAX_FEATURES, replace=False)
    else:
        columns = np.arange(d)
    count = min(m, MAX_ROWS, MAX_ENTRIES // len(columns))
    if count < m:
        rows = rng.choice(m, count, replace=False)
    else:
        rows = np.arange(m)

    x = np.concatenate(
        (observed[:, columns], pending[np.ix_(rows, columns)]), axis=0
    ).astype(float, copy=False)
    active = np.ptp(x, axis=0) > 0.0
    if not np.any(active):
        return int(rows[rng.integers(count)])
    x = np.ascontiguousarray(x[:, active])

    # Blend geometric spacing with empirical feature quantiles.
    for j in range(x.shape[1]):
        x[:, j] = 0.5 * (x[:, j] + _midranks(x[:, j]))
    pair_variance = 2.0 * np.var(x, axis=0)
    train = x[:n]
    candidates = x[n:]

    target = ndtri(_midranks(y))
    target -= target.mean()
    best = float(target.max())

    weights, main_weights, lower, white, scales, mixture = _posterior(
        train, pair_variance, target, rng
    )
    df = PRIOR_DF + n
    log_constant = (
        math.lgamma(0.5 * (df + 1.0))
        - math.lgamma(0.5 * df)
        - 0.5 * math.log(df * math.pi)
    )

    main_cross = _main_covariance(train, candidates, main_weights)
    acquisition = np.zeros(count)
    duplicate = None

    for h in range(len(weights)):
        metric = np.sqrt(weights[h])
        distances = cdist(
            train * metric, candidates * metric, metric="sqeuclidean"
        )
        if duplicate is None:
            duplicate = np.min(distances, axis=0) == 0.0

        radial = _covariance(distances)
        del distances
        hybrid = main_cross[h]
        hybrid *= MAIN_FRACTION
        hybrid += (1.0 - MAIN_FRACTION) * radial

        # Form both cross-covariances before whitening either in place.
        for family, cross in enumerate((radial, hybrid)):
            coefficient = mixture[family, h]
            if coefficient == 0.0:
                continue
            projected = _whiten(lower[family, h], cross)
            mean = np.einsum(
                "i,ij->j", white[family, h], projected, optimize=False
            )
            variance = 1.0 - np.einsum(
                "ij,ij->j", projected, projected, optimize=False
            )
            scale = np.sqrt(
                scales[family, h] * np.maximum(variance, 1e-12)
            )
            acquisition += coefficient * _expected_improvement(
                mean - best, scale, df, log_constant
            )
            del projected
        del radial, hybrid

    if not np.all(duplicate):
        acquisition[duplicate] = -np.inf

    maximum = np.max(acquisition)
    ties = np.flatnonzero(acquisition >= maximum - 1e-12)
    return int(rows[ties[rng.integers(len(ties))]])

DEVELOPMENT EVIDENCE (dev tasks only; these tasks are never used for selection or test)
Current policy: mean dev score 0.9668 over 12 tasks x 3 starts. Policy failures: 0 episodes. CPU/decision mean 0.015s, max 0.077s.
Branch history: G1 promoted; G2 promoted
Previous attempts in this line of work (what was tried, in the proposer's own words):
  G1 promoted (dev 0.9650): The current policy assigns the same prediction to every candidate sharing its nearest observation. Its exploitation choices cannot distinguish a well-sampled plateau from an uncertain extension of that plateau. D03 illustrates the risk. Its first start never improves on the warm-start incumbent, and its multi-start incumbent stays at 0.660 through trial 15. D05 also shows why a successful individu
  G2 promoted (dev 0.9668): D02 and D11 account for about 56% of the total development deficit. D11's displayed start is perfect, while its other two starts average approximately 0.867. D02's other starts average 0.832. Its displayed trace also shows three poor outcomes with the second visible feature at or above 0.71 across different first-feature values. This suggests a transferable feature effect, although partial traces 
Previous attempt: promoted. beat the current policy on held-out selection tasks
  Its dev score was 0.9668; policy failures 0.

Per task (alias | n configs | d features | mean score | incumbent after trials 1,3,5,10,15,20,25,... averaged over starts | failures):
D01 | n=296 | d=3 | 0.984 | 0.863 0.949 0.965 1.000 1.000 1.000 1.000 | 0
D02 | n=9874 | d=8 | 0.817 | 0.769 0.773 0.773 0.833 0.833 0.833 0.843 | 0
D03 | n=5971 | d=6 | 0.988 | 0.778 0.989 0.989 1.000 1.000 1.000 1.000 | 0
D04 | n=970 | d=6 | 0.984 | 0.910 0.943 0.945 1.000 1.000 1.000 1.000 | 0
D05 | n=99 | d=2 | 0.948 | 0.368 0.719 1.000 1.000 1.000 1.000 1.000 | 0
D06 | n=112 | d=8 | 0.999 | 0.979 0.997 1.000 1.000 1.000 1.000 1.000 | 0
D07 | n=8793 | d=10 | 0.973 | 0.844 0.945 0.970 0.980 0.987 0.987 0.987 | 0
D08 | n=483 | d=2 | 1.000 | 1.000 1.000 1.000 1.000 1.000 1.000 1.000 | 0
D09 | n=2618 | d=18 | 0.994 | 0.988 0.990 0.994 0.995 0.995 0.996 0.997 | 0
D10 | n=1979 | d=10 | 0.995 | 0.992 0.993 0.993 0.994 0.994 0.996 0.998 | 0
D11 | n=200 | d=9 | 0.928 | 0.821 0.845 0.845 0.893 0.976 0.976 0.988 | 0
D12 | n=672 | d=9 | 0.992 | 0.964 0.976 0.991 0.995 0.996 0.997 0.998 | 0

Failures of the current policy (first 3):
  none

Example traces (first start of the two lowest-scoring dev tasks). Each step: trial, chosen config (first 6 features), recorded score.
D02 (score 0.834; best possible normalized 1.000):
  init 1: x=[0.05, 0.25, 0.00, 0.00, 1.00, 1.00] y=0.731 (norm 0.486)
  init 2: x=[0.23, 0.39, 0.00, 0.00, 1.00, 1.00] y=0.753 (norm 0.792)
  init 3: x=[0.46, 0.00, 1.00, 0.80, 0.00, 0.00] y=0.71 (norm 0.194)
  init 4: x=[0.38, 0.00, 1.00, 0.40, 0.00, 0.00] y=0.734 (norm 0.528)
  init 5: x=[0.57, 0.00, 1.00, 1.00, 0.00, 0.00] y=0.709 (norm 0.181)
  trial 1: x=[0.38, 0.61, 0.00, 0.00, 1.00, 1.00] y=0.701 (norm 0.069)
  trial 2: x=[0.19, 0.00, 1.00, 0.00, 1.00, 0.00] y=0.716 (norm 0.278)
  trial 3: x=[0.13, 0.00, 1.00, 0.40, 0.00, 0.00] y=0.728 (norm 0.444)
  trial 4: x=[0.20, 0.17, 0.00, 0.00, 1.00, 1.00] y=0.744 (norm 0.667)
  trial 5: x=[1.00, 0.00, 1.00, 0.00, 1.00, 0.00] y=0.744 (norm 0.667)
  trial 6: x=[1.00, 0.36, 0.00, 0.00, 1.00, 1.00] y=0.75 (norm 0.750)
  trial 7: x=[0.56, 0.27, 0.00, 0.00, 1.00, 1.00] y=0.757 (norm 0.847)
  trial 8: x=[0.69, 0.15, 0.00, 0.00, 1.00, 1.00] y=0.75 (norm 0.750)
  trial 9: x=[0.45, 0.28, 0.00, 0.00, 1.00, 1.00] y=0.747 (norm 0.708)
  trial 10: x=[0.00, 0.00, 1.00, 0.00, 1.00, 0.00] y=0.746 (norm 0.694)
  trial 11: x=[0.70, 0.34, 0.00, 0.00, 1.00, 1.00] y=0.752 (norm 0.778)
  trial 12: x=[0.98, 1.00, 0.00, 0.00, 1.00, 1.00] y=0.7 (norm 0.056)
  trial 13: x=[1.00, 0.00, 1.00, 0.00, 1.00, 0.00] y=0.733 (norm 0.514)
  trial 14: x=[0.56, 0.15, 0.00, 0.00, 1.00, 1.00] y=0.739 (norm 0.597)
  trial 15: x=[1.00, 0.20, 0.00, 0.00, 1.00, 1.00] y=0.757 (norm 0.847)
  trial 16: x=[1.00, 0.27, 0.00, 0.00, 1.00, 1.00] y=0.74 (norm 0.611)
  trial 17: x=[1.00, 0.00, 1.00, 0.00, 1.00, 0.00] y=0.743 (norm 0.653)
  trial 18: x=[0.46, 0.00, 1.00, 0.00, 1.00, 0.00] y=0.747 (norm 0.708)
  trial 19: x=[1.00, 0.00, 1.00, 0.40, 0.00, 0.00] y=0.714 (norm 0.250)
  trial 20: x=[0.99, 0.16, 0.00, 0.00, 1.00, 1.00] y=0.751 (norm 0.764)
  trial 21: x=[0.01, 0.98, 0.00, 0.00, 1.00, 1.00] y=0.7 (norm 0.056)
  trial 22: x=[0.00, 0.00, 1.00, 0.00, 1.00, 0.00] y=0.746 (norm 0.694)
  trial 23: x=[1.00, 0.41, 0.00, 0.00, 1.00, 1.00] y=0.742 (norm 0.639)
  trial 24: x=[0.00, 0.00, 1.00, 1.00, 0.00, 0.00] y=0.702 (norm 0.083)
  trial 25: x=[0.93, 0.15, 0.00, 0.00, 1.00, 1.00] y=0.751 (norm 0.764)
D11 (score 0.936; best possible normalized 1.000):
  init 1: x=[0.32, 0.00, 0.00, 0.28, 0.13, 1.00] y=0.705 (norm 0.571)
  init 2: x=[0.85, 0.00, 0.00, 0.37, 0.81, 1.00] y=0.7084 (norm 0.643)
  init 3: x=[0.74, 0.00, 0.01, 0.35, 0.10, 0.00] y=0.7153 (norm 0.786)
  init 4: x=[0.20, 0.00, 0.00, 0.23, 0.86, 1.00] y=0.717 (norm 0.821)
  init 5: x=[0.62, 0.00, 0.01, 0.10, 0.88, 1.00] y=0.6775 (norm 0.000)
  trial 1: x=[0.11, 0.00, 0.00, 0.39, 0.75, 0.00] y=0.7101 (norm 0.679)
  trial 2: x=[0.26, 0.00, 0.00, 0.54, 0.01, 0.00] y=0.7136 (norm 0.750)
  trial 3: x=[0.06, 0.00, 0.01, 0.52, 0.99, 1.00] y=0.693 (norm 0.321)
  trial 4: x=[0.06, 0.00, 0.00, 0.30, 0.50, 1.00] y=0.7067 (norm 0.607)
  trial 5: x=[0.71, 0.00, 0.00, 0.24, 0.95, 1.00] y=0.7153 (norm 0.786)
  trial 6: x=[0.85, 0.00, 0.00, 0.23, 0.03, 0.00] y=0.7101 (norm 0.679)
  trial 7: x=[0.36, 0.00, 0.00, 0.06, 0.32, 1.00] y=0.7238 (norm 0.964)
  trial 8: x=[0.98, 0.00, 0.00, 0.06, 0.51, 1.00] y=0.7187 (norm 0.857)
  trial 9: x=[0.83, 0.00, 0.00, 0.06, 0.01, 0.00] y=0.6998 (norm 0.464)
  trial 10: x=[0.33, 0.00, 0.01, 0.40, 0.93, 0.00] y=0.693 (norm 0.321)
  trial 11: x=[0.26, 0.00, 0.00, 0.00, 0.93, 0.00] y=0.7015 (norm 0.500)
  trial 12: x=[0.57, 0.00, 0.00, 0.10, 0.27, 1.00] y=0.7067 (norm 0.607)
  trial 13: x=[0.00, 1.00, 0.00, 0.34, 0.20, 1.00] y=0.7101 (norm 0.679)
  trial 14: x=[0.01, 0.00, 0.00, 0.59, 0.24, 0.00] y=0.7136 (norm 0.750)
  trial 15: x=[0.26, 0.00, 0.00, 0.00, 0.18, 1.00] y=0.7187 (norm 0.857)
  trial 16: x=[0.98, 0.00, 0.00, 0.15, 0.96, 1.00] y=0.7221 (norm 0.929)
  trial 17: x=[0.03, 0.00, 0.00, 0.10, 0.07, 1.00] y=0.7118 (norm 0.714)
  trial 18: x=[0.62, 0.00, 0.00, 0.06, 0.74, 1.00] y=0.7221 (norm 0.929)
  trial 19: x=[0.41, 0.00, 0.00, 0.17, 0.48, 0.00] y=0.7136 (norm 0.750)
  trial 20: x=[0.90, 0.00, 0.01, 0.45, 0.08, 1.00] y=0.7136 (norm 0.750)
  trial 21: x=[0.81, 0.00, 0.00, 0.10, 0.55, 1.00] y=0.6981 (norm 0.429)
  trial 22: x=[0.14, 0.00, 0.00, 0.06, 0.63, 0.00] y=0.7256 (norm 1.000)
  trial 23: x=[0.09, 0.00, 0.00, 0.53, 0.24, 0.00] y=0.7136 (norm 0.750)
  trial 24: x=[0.28, 0.00, 0.00, 0.06, 0.49, 0.00] y=0.7015 (norm 0.500)
  trial 25: x=[0.92, 0.00, 0.00, 0.32, 0.05, 1.00] y=0.7153 (norm 0.786)
