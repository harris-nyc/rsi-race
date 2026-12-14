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

Optimize mean anytime performance on unseen tasks. Treat development results as evidence about mechanisms and promotion as a separate, noisy observation.

1. Audit validity first. Check the interface, deterministic randomness, numerical stability, index mapping, array sizes and worst-case work. Distinguish executed checks from estimates. Follow the available tool restrictions.

2. Allocate the aggregate deficit across tasks and early, middle and late trials. Estimate how much reward remains recoverable at the first decision a proposed change could affect. Discount wasted trials after an excellent incumbent.

3. Check whether displayed starts represent the losses. Derive the average of undisplayed starts when possible. Separate information available before each decision from outcomes revealed later. Never infer missing features, acquisition values or counterfactual scores from partial traces.

4. Audit the full path from recorded scores to decisions. Write down the target transformation, predictive distribution, acquisition utility and evaluation objective in their respective units. Check what happens to small score gaps, ties, extreme predictions and the incumbent as observations accumulate. A well-fitted predictor can still optimize a misleading utility.

5. Identify the cause of a candidate preference mathematically. Compare a plausible nearby candidate with an uncertain distant candidate, varying predicted mean and variance separately. For mixtures, distinguish support across many components from a large contribution by a few. Check limiting cases and identify a setting where the proposed change should hurt.

6. Choose one coherent intervention. Preserve unrelated behavior, random draws and candidate pools where practical. Derive new scales from the problem or prior assumptions and explain their sensitivity. Check fitting and prediction costs, including temporary arrays.

7. Predict both a behavioral change and a reward change before seeing results. Specify a time-specific metric, aggregate metric and evidence that would challenge the mechanism. When permitted, compare choices on identical histories separately from full episodes. The former tests the decision rule and the latter measures compounded effects.

8. Reconcile results with predictions across starts and tasks. Check sensitivity to the largest gain and regressions on previously strong tasks. If behavior changed without reward gains, reconsider the proposed mechanism before strengthening it. If behavior barely changed, investigate whether the intervention was active. Promotion alone cannot distinguish these outcomes.

9. Revise these instructions when the research process reveals a concrete weakness. Keep them self-contained, general and free of task identities, answers and external state.

=== CURRENT POLICY (policy.py) ===
"""Rank-based Bayesian search with bounded improvement in the upper tail."""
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


def _bounded_improvement(delta, scale, cap, df, log_constant):
    """Expectation of min(max(prediction - best, 0), cap)."""
    gain = _expected_improvement(delta, scale, df, log_constant)
    gain -= _expected_improvement(delta - cap, scale, df, log_constant)
    # Protect against cancellation in the tails.
    return np.clip(gain, 0.0, cap, out=gain)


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

    ranks = _midranks(y)
    target = ndtri(ranks)

    # Saturate at the midpoint of the remaining probability interval
    # above the best observed midrank. Compute the gap before centering
    # so that ties and nonzero target means are handled consistently.
    top_rank = float(ranks.max())
    cap = float(ndtri(0.5 * (1.0 + top_rank)) - target.max())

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
            acquisition += coefficient * _bounded_improvement(
                mean - best, scale, cap, df, log_constant
            )
            del projected
        del radial, hybrid

    if not np.all(duplicate):
        acquisition[duplicate] = -np.inf

    maximum = np.max(acquisition)
    ties = np.flatnonzero(acquisition >= maximum - 1e-12)
    return int(rows[ties[rng.integers(len(ties))]])

DEVELOPMENT EVIDENCE (dev tasks only; these tasks are never used for selection or test)
Current policy: mean dev score 0.9623 over 12 tasks x 3 starts. Policy failures: 0 episodes. CPU/decision mean 0.020s, max 0.106s.
Branch history: G1 promoted; G2 promoted; G3 promoted; G4 rejected
Previous attempts in this line of work (what was tried, in the proposer's own words):
  G2 promoted (dev 0.9668): D02 and D11 account for about 56% of the total development deficit. D11's displayed start is perfect, while its other two starts average approximately 0.867. D02's other starts average 0.832. Its displayed trace also shows three poor outcomes with the second visible feature at or above 0.71 across different first-feature values. This suggests a transferable feature effect, although partial traces 
  G3 promoted (dev 0.9623): D02 and D11 contribute approximately 64% of the development deficit. D02's undisplayed starts average 0.809, so its displayed stagnation is relevant. After trial 11, 11 of its remaining 14 choices have a displayed first coordinate within 0.02 of a boundary. None improves the incumbent. The partial trace cannot establish why those candidates were selected.

The policy has a specific acquisition mis
  G4 rejected (dev 0.9613): D02 and D11 account for approximately 48% of the development deficit. D02's mean incumbent stays at 0.884 from trial 10 through 25, leaving about half its total deficit in the final 15 trials. Its trace shows repeated unsuccessful exploration, although it cannot establish the acquisition values responsible.

The policy fits a residual variance to recorded scores, then discards that variance when p
Previous attempt: rejected. valid but did not beat the current policy on held-out selection tasks
  Its dev score was 0.9613; policy failures 0.

Per task (alias | n configs | d features | mean score | incumbent after trials 1,3,5,10,15,20,25,... averaged over starts | failures):
D01 | n=296 | d=3 | 0.969 | 0.815 0.918 0.921 1.000 1.000 1.000 1.000 | 0
D02 | n=9874 | d=8 | 0.863 | 0.796 0.796 0.815 0.884 0.884 0.884 0.884 | 0
D03 | n=5971 | d=6 | 0.951 | 0.741 0.770 0.879 0.993 1.000 1.000 1.000 | 0
D04 | n=970 | d=6 | 0.963 | 0.910 0.910 0.910 0.955 1.000 1.000 1.000 | 0
D05 | n=99 | d=2 | 0.948 | 0.368 0.719 1.000 1.000 1.000 1.000 1.000 | 0
D06 | n=112 | d=8 | 0.999 | 0.981 1.000 1.000 1.000 1.000 1.000 1.000 | 0
D07 | n=8793 | d=10 | 0.956 | 0.853 0.893 0.910 0.973 0.974 0.986 0.986 | 0
D08 | n=483 | d=2 | 1.000 | 1.000 1.000 1.000 1.000 1.000 1.000 1.000 | 0
D09 | n=2618 | d=18 | 0.995 | 0.993 0.994 0.994 0.994 0.995 0.997 0.997 | 0
D10 | n=1979 | d=10 | 0.994 | 0.986 0.986 0.992 0.994 0.996 0.997 0.998 | 0
D11 | n=200 | d=9 | 0.919 | 0.821 0.821 0.821 0.929 0.929 0.988 0.988 | 0
D12 | n=672 | d=9 | 0.990 | 0.964 0.981 0.985 0.992 0.994 0.995 0.998 | 0

Failures of the current policy (first 3):
  none

Example traces (first start of the two lowest-scoring dev tasks). Each step: trial, chosen config (first 6 features), recorded score.
D02 (score 0.845; best possible normalized 1.000):
  init 1: x=[0.05, 0.25, 0.00, 0.00, 1.00, 1.00] y=0.731 (norm 0.486)
  init 2: x=[0.23, 0.39, 0.00, 0.00, 1.00, 1.00] y=0.753 (norm 0.792)
  init 3: x=[0.46, 0.00, 1.00, 0.80, 0.00, 0.00] y=0.71 (norm 0.194)
  init 4: x=[0.38, 0.00, 1.00, 0.40, 0.00, 0.00] y=0.734 (norm 0.528)
  init 5: x=[0.57, 0.00, 1.00, 1.00, 0.00, 0.00] y=0.709 (norm 0.181)
  trial 1: x=[0.31, 0.53, 0.00, 0.00, 1.00, 1.00] y=0.705 (norm 0.125)
  trial 2: x=[0.19, 0.00, 1.00, 0.00, 1.00, 0.00] y=0.72 (norm 0.333)
  trial 3: x=[0.21, 0.35, 0.00, 0.00, 1.00, 1.00] y=0.75 (norm 0.750)
  trial 4: x=[0.14, 0.00, 1.00, 0.00, 1.00, 0.00] y=0.744 (norm 0.667)
  trial 5: x=[0.98, 1.00, 0.00, 0.00, 1.00, 1.00] y=0.7 (norm 0.056)
  trial 6: x=[1.00, 0.36, 0.00, 0.00, 1.00, 1.00] y=0.75 (norm 0.750)
  trial 7: x=[0.99, 0.16, 0.00, 0.00, 1.00, 1.00] y=0.751 (norm 0.764)
  trial 8: x=[1.00, 0.00, 1.00, 0.00, 1.00, 0.00] y=0.744 (norm 0.667)
  trial 9: x=[0.69, 0.15, 0.00, 0.00, 1.00, 1.00] y=0.75 (norm 0.750)
  trial 10: x=[0.54, 0.32, 0.00, 0.00, 1.00, 1.00] y=0.759 (norm 0.875)
  trial 11: x=[0.46, 0.26, 0.00, 0.00, 1.00, 1.00] y=0.743 (norm 0.653)
  trial 12: x=[0.62, 0.37, 0.00, 0.00, 1.00, 1.00] y=0.758 (norm 0.861)
  trial 13: x=[0.56, 0.18, 0.00, 0.00, 1.00, 1.00] y=0.746 (norm 0.694)
  trial 14: x=[1.00, 0.00, 1.00, 0.00, 1.00, 0.00] y=0.733 (norm 0.514)
  trial 15: x=[0.01, 0.79, 0.00, 0.00, 1.00, 1.00] y=0.7 (norm 0.056)
  trial 16: x=[1.00, 0.29, 0.00, 0.00, 1.00, 1.00] y=0.745 (norm 0.681)
  trial 17: x=[0.78, 0.38, 0.00, 0.00, 1.00, 1.00] y=0.747 (norm 0.708)
  trial 18: x=[1.00, 0.00, 1.00, 0.40, 0.00, 0.00] y=0.714 (norm 0.250)
  trial 19: x=[0.64, 0.00, 1.00, 0.00, 1.00, 0.00] y=0.747 (norm 0.708)
  trial 20: x=[0.99, 0.53, 0.00, 0.00, 1.00, 1.00] y=0.705 (norm 0.125)
  trial 21: x=[0.00, 0.00, 1.00, 1.00, 0.00, 0.00] y=0.702 (norm 0.083)
  trial 22: x=[0.62, 0.00, 1.00, 0.00, 1.00, 0.00] y=0.734 (norm 0.528)
  trial 23: x=[0.00, 0.00, 1.00, 0.00, 1.00, 0.00] y=0.746 (norm 0.694)
  trial 24: x=[0.01, 0.15, 0.00, 0.00, 1.00, 1.00] y=0.724 (norm 0.389)
  trial 25: x=[1.00, 0.73, 0.00, 0.00, 1.00, 1.00] y=0.7 (norm 0.056)
D11 (score 0.947; best possible normalized 1.000):
  init 1: x=[0.32, 0.00, 0.00, 0.28, 0.13, 1.00] y=0.705 (norm 0.571)
  init 2: x=[0.85, 0.00, 0.00, 0.37, 0.81, 1.00] y=0.7084 (norm 0.643)
  init 3: x=[0.74, 0.00, 0.01, 0.35, 0.10, 0.00] y=0.7153 (norm 0.786)
  init 4: x=[0.20, 0.00, 0.00, 0.23, 0.86, 1.00] y=0.717 (norm 0.821)
  init 5: x=[0.62, 0.00, 0.01, 0.10, 0.88, 1.00] y=0.6775 (norm 0.000)
  trial 1: x=[0.11, 0.00, 0.00, 0.39, 0.75, 0.00] y=0.7101 (norm 0.679)
  trial 2: x=[1.00, 0.00, 0.00, 0.32, 0.30, 0.00] y=0.6964 (norm 0.393)
  trial 3: x=[0.20, 0.00, 0.01, 0.50, 0.19, 0.00] y=0.7136 (norm 0.750)
  trial 4: x=[0.22, 0.00, 0.00, 0.35, 0.11, 1.00] y=0.7118 (norm 0.714)
  trial 5: x=[0.06, 0.00, 0.01, 0.52, 0.99, 1.00] y=0.693 (norm 0.321)
  trial 6: x=[0.68, 0.00, 0.00, 0.32, 0.10, 0.00] y=0.705 (norm 0.571)
  trial 7: x=[0.71, 0.00, 0.00, 0.24, 0.95, 1.00] y=0.7153 (norm 0.786)
  trial 8: x=[0.36, 0.00, 0.00, 0.06, 0.32, 1.00] y=0.7238 (norm 0.964)
  trial 9: x=[0.57, 0.00, 0.00, 0.10, 0.27, 1.00] y=0.7067 (norm 0.607)
  trial 10: x=[0.14, 0.00, 0.00, 0.06, 0.63, 0.00] y=0.7256 (norm 1.000)
  trial 11: x=[0.28, 0.00, 0.00, 0.06, 0.49, 0.00] y=0.7015 (norm 0.500)
  trial 12: x=[0.59, 0.00, 0.00, 0.21, 0.35, 0.00] y=0.7221 (norm 0.929)
  trial 13: x=[0.09, 0.00, 0.00, 0.53, 0.24, 0.00] y=0.7136 (norm 0.750)
  trial 14: x=[0.41, 0.00, 0.00, 0.17, 0.48, 0.00] y=0.7136 (norm 0.750)
  trial 15: x=[0.26, 0.00, 0.00, 0.54, 0.01, 0.00] y=0.7136 (norm 0.750)
  trial 16: x=[0.02, 0.00, 0.00, 0.35, 0.21, 0.00] y=0.7118 (norm 0.714)
  trial 17: x=[0.93, 0.00, 0.00, 0.13, 0.88, 0.00] y=0.6878 (norm 0.214)
  trial 18: x=[0.00, 1.00, 0.00, 0.34, 0.20, 1.00] y=0.7101 (norm 0.679)
  trial 19: x=[0.89, 0.00, 0.00, 0.57, 0.71, 0.00] y=0.7136 (norm 0.750)
  trial 20: x=[0.98, 0.00, 0.00, 0.06, 0.51, 1.00] y=0.7187 (norm 0.857)
  trial 21: x=[0.34, 0.00, 0.00, 0.06, 0.67, 0.00] y=0.7015 (norm 0.500)
  trial 22: x=[0.81, 0.00, 0.00, 0.37, 0.55, 1.00] y=0.6964 (norm 0.393)
  trial 23: x=[0.57, 0.00, 0.00, 0.19, 0.03, 1.00] y=0.6947 (norm 0.357)
  trial 24: x=[0.07, 0.00, 0.00, 0.53, 0.60, 0.00] y=0.7136 (norm 0.750)
  trial 25: x=[0.90, 0.00, 0.00, 0.27, 0.04, 0.00] y=0.7118 (norm 0.714)
