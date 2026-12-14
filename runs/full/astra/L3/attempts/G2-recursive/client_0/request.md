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

Optimize the mean anytime score on unseen tasks. Treat development evidence as a way to test mechanisms. Promotion is a separate, noisy observation.

1. Audit validity and cost first. Check the interface, determinism, numerical stability, candidate index mapping, and worst-case array sizes. Record which checks were executed and which remain theoretical. Respect the permitted tools.

2. Locate the lost reward. Compare early, middle and late incumbent curves and estimate the remaining headroom in each interval. Separate persistent stalls from slow starts and isolated failures. Compare example traces with their multi-start summaries before attributing aggregate performance to an example.

3. Inspect the decision rule itself. Identify configurations or regions that it cannot distinguish. Ask what happens with equal scores, an isolated high score, redundant features, repeated configurations, very different feature densities, and sparse observations. Rounded trace values may conceal distinct recorded scores. Distinguish observed facts from explanations that require unavailable counterfactuals.

4. Choose one consequential failure and one coherent intervention. Explain how it changes the next decision, why the effect should generalize, and where it might hurt. Preserve unrelated behavior when possible. Give scale-independent reasons for constants and account for all added computational work.

5. Evaluate evidence across tasks and starts. Pay attention to regressions on tasks with modest remaining headroom as well as gains on difficult tasks. A gain concentrated in a single example deserves a sensitivity check. Compare against supplied reference results only when their evaluation populations agree.

6. Before submitting, predict a numerical change in an observable metric and specify a result that would challenge the mechanism. If earlier predictions and outcomes are supplied, revisit them before proposing additional changes. A failed promotion alone cannot identify which component failed.

7. Revise these instructions only to address a demonstrated weakness in the research process. Keep them general and self-contained. Never encode task identities, answers, or external state.

=== CURRENT POLICY (policy.py) ===
"""Rank-based Bayesian search with uncertainty over feature relevance."""
import math

import numpy as np
from scipy.spatial.distance import cdist
from scipy.special import ndtri, stdtr


# Bound both the candidate set and the work spent on its features.
MAX_ROWS = 16384
MAX_FEATURES = 128
MAX_ENTRIES = 262144

# Prior samples are inexpensive on the observed data. Only a small
# posterior quadrature is evaluated against the pending configurations.
N_PRIOR = 128
N_PREDICT = 8
PRIOR_DF = 4.0


def _midranks(x):
    _, inverse, counts = np.unique(x, return_inverse=True, return_counts=True)
    probabilities = (np.cumsum(counts) - 0.5 * counts) / len(x)
    return probabilities[inverse.reshape(-1)]


def _covariance(squared_distance):
    """Matern 5/2 correlation."""
    r = np.sqrt(5.0 * squared_distance)
    return (1.0 + r + r * r / 3.0) * np.exp(-r)


def _whiten(lower, rhs):
    """In-place forward substitution, supporting batches of small systems."""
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
    """Fit a finite prior over correlation lengths and observation noise."""
    n, d = x.shape
    h = N_PRIOR

    # Length is expressed relative to the RMS distance between two
    # configurations. The prior covers local and broad correlations.
    length = 0.25 * 8.0 ** ((np.arange(h) + 0.5) / h)

    # Vary the degree of anisotropy without changing the overall distance
    # scale. Small spreads give nearly equal relevance to every feature.
    log_weights = rng.standard_normal((h, d))
    log_weights *= rng.uniform(0.0, 3.0, size=(h, 1))
    log_weights -= log_weights.max(axis=1, keepdims=True)
    weights = np.exp(log_weights)
    normalizer = np.einsum("hd,d->h", weights, pair_variance)
    weights /= (normalizer * length ** 2)[:, None]

    # A positive nugget permits rough scores and repeated configurations.
    noise = np.exp(rng.uniform(math.log(0.001), math.log(0.1), size=h))
    differences = (x[:, None, :] - x[None, :, :]) ** 2
    distances = np.einsum(
        "hd,ijd->hij", weights, differences, optimize=False
    )
    covariance = _covariance(distances)
    diag = np.arange(n)
    covariance[:, diag, diag] += noise[:, None]
    lower = np.linalg.cholesky(covariance)

    rhs = np.broadcast_to(target[None, :, None], (h, n, 1)).copy()
    white = _whiten(lower, rhs)[:, :, 0]
    energy = np.einsum("hi,hi->h", white, white)
    df = PRIOR_DF + n

    # Integrate out the common variance with an inverse-gamma prior.
    # All-equal outcomes carry no ordinal evidence about feature relevance.
    if np.ptp(target) == 0.0:
        mass = np.ones(h)
    else:
        log_mass = -np.log(np.diagonal(lower, axis1=1, axis2=2)).sum(axis=1)
        log_mass -= 0.5 * df * np.log1p(energy / PRIOR_DF)
        mass = np.exp(log_mass - log_mass.max())

    # Stratified posterior integration in increasing length-scale order.
    cumulative = np.cumsum(mass)
    points = cumulative[-1] * (np.arange(N_PREDICT) + 0.5) / N_PREDICT
    chosen = np.searchsorted(cumulative, points)
    chosen, multiplicity = np.unique(chosen, return_counts=True)
    scales = (PRIOR_DF + energy) / df
    return weights, lower, white, scales, chosen, multiplicity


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

    # Uniform subsampling bounds work for unusually large search spaces.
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

    # Preserve geometric spacing while reducing sensitivity to skewed
    # feature distributions. Equal feature values remain equal.
    for j in range(x.shape[1]):
        x[:, j] = 0.5 * (x[:, j] + _midranks(x[:, j]))
    pair_variance = 2.0 * np.var(x, axis=0)
    train = x[:n]
    candidates = x[n:]

    # Midranks make the search invariant to monotone score transformations.
    target = ndtri(_midranks(y))
    target -= target.mean()
    best = float(target.max())

    weights, lower, white, scales, chosen, multiplicity = _posterior(
        train, pair_variance, target, rng
    )
    df = PRIOR_DF + n
    log_constant = (
        math.lgamma(0.5 * (df + 1.0))
        - math.lgamma(0.5 * df)
        - 0.5 * math.log(df * math.pi)
    )

    acquisition = np.zeros(count)
    duplicate = None
    for h, copies in zip(chosen, multiplicity):
        metric = np.sqrt(weights[h])
        distances = cdist(
            train * metric, candidates * metric, metric="sqeuclidean"
        )
        if duplicate is None:
            duplicate = np.min(distances, axis=0) == 0.0

        cross = _covariance(distances)
        del distances
        projected = _whiten(lower[h], cross)
        mean = np.einsum("i,ij->j", white[h], projected, optimize=False)
        variance = 1.0 - np.einsum(
            "ij,ij->j", projected, projected, optimize=False
        )
        scale = np.sqrt(scales[h] * np.maximum(variance, 1e-12))
        acquisition += copies * _expected_improvement(
            mean - best, scale, df, log_constant
        )
        del projected, cross

    if not np.all(duplicate):
        acquisition[duplicate] = -np.inf

    # Randomize numerically indistinguishable choices reproducibly.
    maximum = np.max(acquisition)
    ties = np.flatnonzero(acquisition >= maximum - 1e-12)
    return int(rows[ties[rng.integers(len(ties))]])

DEVELOPMENT EVIDENCE (dev tasks only; these tasks are never used for selection or test)
Current policy: mean dev score 0.9650 over 12 tasks x 3 starts. Policy failures: 0 episodes. CPU/decision mean 0.008s, max 0.043s.
Branch history: G1 promoted
Previous attempts in this line of work (what was tried, in the proposer's own words):
  G1 promoted (dev 0.9650): The current policy assigns the same prediction to every candidate sharing its nearest observation. Its exploitation choices cannot distinguish a well-sampled plateau from an uncertain extension of that plateau. D03 illustrates the risk. Its first start never improves on the warm-start incumbent, and its multi-start incumbent stays at 0.660 through trial 15. D05 also shows why a successful individu
Previous attempt: promoted. beat the current policy on held-out selection tasks
  Its dev score was 0.9650; policy failures 0.

Per task (alias | n configs | d features | mean score | incumbent after trials 1,3,5,10,15,20,25,... averaged over starts | failures):
D01 | n=296 | d=3 | 0.984 | 0.821 0.953 0.977 1.000 1.000 1.000 1.000 | 0
D02 | n=9874 | d=8 | 0.855 | 0.769 0.819 0.819 0.856 0.875 0.884 0.889 | 0
D03 | n=5971 | d=6 | 0.961 | 0.825 0.825 0.901 0.993 0.996 0.996 1.000 | 0
D04 | n=970 | d=6 | 0.978 | 0.910 0.944 0.944 0.985 0.997 0.997 1.000 | 0
D05 | n=99 | d=2 | 0.960 | 0.667 0.719 1.000 1.000 1.000 1.000 1.000 | 0
D06 | n=112 | d=8 | 0.999 | 0.975 1.000 1.000 1.000 1.000 1.000 1.000 | 0
D07 | n=8793 | d=10 | 0.950 | 0.800 0.815 0.915 0.977 0.977 0.977 0.992 | 0
D08 | n=483 | d=2 | 1.000 | 1.000 1.000 1.000 1.000 1.000 1.000 1.000 | 0
D09 | n=2618 | d=18 | 0.994 | 0.986 0.992 0.992 0.994 0.996 0.996 0.996 | 0
D10 | n=1979 | d=10 | 0.994 | 0.982 0.989 0.989 0.994 0.995 0.998 0.998 | 0
D11 | n=200 | d=9 | 0.911 | 0.881 0.881 0.881 0.881 0.905 0.940 0.976 | 0
D12 | n=672 | d=9 | 0.993 | 0.965 0.988 0.990 0.995 0.998 0.998 0.998 | 0

Failures of the current policy (first 3):
  none

Example traces (first start of the two lowest-scoring dev tasks). Each step: trial, chosen config (first 6 features), recorded score.
D02 (score 0.901; best possible normalized 1.000):
  init 1: x=[0.05, 0.25, 0.00, 0.00, 1.00, 1.00] y=0.731 (norm 0.486)
  init 2: x=[0.23, 0.39, 0.00, 0.00, 1.00, 1.00] y=0.753 (norm 0.792)
  init 3: x=[0.46, 0.00, 1.00, 0.80, 0.00, 0.00] y=0.71 (norm 0.194)
  init 4: x=[0.38, 0.00, 1.00, 0.40, 0.00, 0.00] y=0.734 (norm 0.528)
  init 5: x=[0.57, 0.00, 1.00, 1.00, 0.00, 0.00] y=0.709 (norm 0.181)
  trial 1: x=[0.42, 0.71, 0.00, 0.00, 1.00, 1.00] y=0.7 (norm 0.056)
  trial 2: x=[0.20, 0.00, 1.00, 0.00, 1.00, 0.00] y=0.717 (norm 0.292)
  trial 3: x=[0.34, 0.17, 0.00, 0.00, 1.00, 1.00] y=0.744 (norm 0.667)
  trial 4: x=[1.00, 0.00, 1.00, 0.00, 1.00, 0.00] y=0.744 (norm 0.667)
  trial 5: x=[0.20, 0.00, 1.00, 0.00, 1.00, 0.00] y=0.747 (norm 0.708)
  trial 6: x=[1.00, 0.39, 0.00, 0.00, 1.00, 1.00] y=0.747 (norm 0.708)
  trial 7: x=[0.21, 0.16, 0.00, 0.00, 1.00, 1.00] y=0.743 (norm 0.653)
  trial 8: x=[0.17, 0.48, 0.00, 0.00, 1.00, 1.00] y=0.732 (norm 0.500)
  trial 9: x=[0.53, 0.34, 0.00, 0.00, 1.00, 1.00] y=0.761 (norm 0.903)
  trial 10: x=[0.93, 0.15, 0.00, 0.00, 1.00, 1.00] y=0.751 (norm 0.764)
  trial 11: x=[0.67, 0.30, 0.00, 0.00, 1.00, 1.00] y=0.765 (norm 0.958)
  trial 12: x=[0.78, 0.27, 0.00, 0.00, 1.00, 1.00] y=0.748 (norm 0.722)
  trial 13: x=[1.00, 0.00, 1.00, 0.00, 1.00, 0.00] y=0.733 (norm 0.514)
  trial 14: x=[0.62, 0.15, 0.00, 0.00, 1.00, 1.00] y=0.739 (norm 0.597)
  trial 15: x=[0.98, 1.00, 0.00, 0.00, 1.00, 1.00] y=0.7 (norm 0.056)
  trial 16: x=[1.00, 0.29, 0.00, 0.00, 1.00, 1.00] y=0.745 (norm 0.681)
  trial 17: x=[0.00, 0.00, 1.00, 0.40, 0.00, 0.00] y=0.724 (norm 0.389)
  trial 18: x=[0.57, 0.00, 1.00, 0.00, 1.00, 0.00] y=0.747 (norm 0.708)
  trial 19: x=[1.00, 0.00, 1.00, 0.40, 0.00, 0.00] y=0.714 (norm 0.250)
  trial 20: x=[0.01, 0.98, 0.00, 0.00, 1.00, 1.00] y=0.7 (norm 0.056)
  trial 21: x=[0.60, 0.40, 0.00, 0.00, 1.00, 1.00] y=0.75 (norm 0.750)
  trial 22: x=[0.00, 0.00, 1.00, 0.00, 1.00, 0.00] y=0.746 (norm 0.694)
  trial 23: x=[1.00, 0.46, 0.00, 0.00, 1.00, 1.00] y=0.737 (norm 0.569)
  trial 24: x=[0.00, 0.00, 1.00, 1.00, 0.00, 0.00] y=0.702 (norm 0.083)
  trial 25: x=[0.99, 0.16, 0.00, 0.00, 1.00, 1.00] y=0.751 (norm 0.764)
D11 (score 1.000; best possible normalized 1.000):
  init 1: x=[0.32, 0.00, 0.00, 0.28, 0.13, 1.00] y=0.705 (norm 0.571)
  init 2: x=[0.85, 0.00, 0.00, 0.37, 0.81, 1.00] y=0.7084 (norm 0.643)
  init 3: x=[0.74, 0.00, 0.01, 0.35, 0.10, 0.00] y=0.7153 (norm 0.786)
  init 4: x=[0.20, 0.00, 0.00, 0.23, 0.86, 1.00] y=0.717 (norm 0.821)
  init 5: x=[0.62, 0.00, 0.01, 0.10, 0.88, 1.00] y=0.6775 (norm 0.000)
  trial 1: x=[0.14, 0.00, 0.00, 0.06, 0.63, 0.00] y=0.7256 (norm 1.000)
  trial 2: x=[0.11, 0.00, 0.00, 0.39, 0.75, 0.00] y=0.7101 (norm 0.679)
  trial 3: x=[0.28, 0.00, 0.00, 0.06, 0.49, 0.00] y=0.7015 (norm 0.500)
  trial 4: x=[0.06, 0.00, 0.00, 0.30, 0.50, 1.00] y=0.7067 (norm 0.607)
  trial 5: x=[0.14, 0.00, 0.00, 0.17, 0.79, 0.00] y=0.681 (norm 0.071)
  trial 6: x=[0.12, 0.00, 0.00, 0.36, 0.16, 0.00] y=0.7136 (norm 0.750)
  trial 7: x=[0.89, 0.00, 0.00, 0.57, 0.71, 0.00] y=0.7136 (norm 0.750)
  trial 8: x=[0.85, 0.00, 0.00, 0.23, 0.03, 0.00] y=0.7101 (norm 0.679)
  trial 9: x=[0.98, 0.00, 0.00, 0.15, 0.96, 1.00] y=0.7221 (norm 0.929)
  trial 10: x=[0.36, 0.00, 0.00, 0.06, 0.32, 1.00] y=0.7238 (norm 0.964)
  trial 11: x=[0.90, 0.00, 0.01, 0.45, 0.08, 1.00] y=0.7136 (norm 0.750)
  trial 12: x=[0.98, 0.00, 0.00, 0.06, 0.51, 1.00] y=0.7187 (norm 0.857)
  trial 13: x=[0.26, 0.00, 0.00, 0.00, 0.93, 0.00] y=0.7015 (norm 0.500)
  trial 14: x=[0.59, 0.00, 0.00, 0.21, 0.35, 0.00] y=0.7221 (norm 0.929)
  trial 15: x=[0.04, 0.00, 0.01, 0.13, 0.98, 1.00] y=0.7101 (norm 0.679)
  trial 16: x=[0.00, 1.00, 0.00, 0.34, 0.20, 1.00] y=0.7101 (norm 0.679)
  trial 17: x=[0.33, 0.00, 0.01, 0.40, 0.93, 0.00] y=0.693 (norm 0.321)
  trial 18: x=[0.57, 0.00, 0.00, 0.10, 0.27, 1.00] y=0.7067 (norm 0.607)
  trial 19: x=[0.09, 0.00, 0.00, 0.53, 0.24, 0.00] y=0.7136 (norm 0.750)
  trial 20: x=[0.67, 0.00, 0.00, 0.57, 0.14, 0.00] y=0.7136 (norm 0.750)
  trial 21: x=[0.69, 0.00, 0.00, 0.21, 0.79, 1.00] y=0.7221 (norm 0.929)
  trial 22: x=[0.36, 0.00, 0.00, 0.53, 0.32, 0.00] y=0.7136 (norm 0.750)
  trial 23: x=[0.85, 0.00, 0.00, 0.53, 0.43, 0.00] y=0.7136 (norm 0.750)
  trial 24: x=[0.90, 0.00, 0.00, 0.42, 0.08, 1.00] y=0.7136 (norm 0.750)
  trial 25: x=[0.04, 0.00, 0.00, 0.00, 0.54, 0.00] y=0.705 (norm 0.571)
