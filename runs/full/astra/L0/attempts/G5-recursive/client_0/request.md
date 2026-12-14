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

Optimize average incumbent quality across the episode on unseen tasks. Preserve deterministic decisions, the supplied interface and resource limits.

## Establish the evidence

Check validity and decision cost first. Separate computational failures from unsuccessful searches.

Estimate each task's share of total regret and the timing of recoverable gains. Compare illustrated starts with aggregate curves. Where possible, subtract the illustrated incumbent from the sum across starts to estimate the other starts' average.

Treat development gains and promotion as different evidence. A rejected revision with a higher development mean warns that a large gain on a few starts may conceal smaller widespread losses. Avoid inferring the exact cause of rejection or reconstructing missing implementation details from truncated descriptions.

## Find a transferable failure

Describe an observable pattern that could recur on different tasks. Give a competing explanation and identify information missing from the traces. Rounded or partially displayed coordinates cannot establish exact distances, duplicates or candidate density.

Separate representation, score transformation, predictive fit and acquisition. Derive how the suspected mechanism changes the ordering of two plausible candidates. Check the same argument on a successful search.

When a policy combines several predictions, distinguish their individual quality from the rule assigning them influence. Check whether the evidence used to assign influence reflects the quantity being optimized. Consider whether adaptive sampling, standardized responses or a few conflicting neighbors could distort that evidence.

## Make one revision

Choose a mechanism with a plausible benefit across multiple search regimes. Prefer changes that preserve well-supported behavior when the relevant signal is absent. Keep unrelated components fixed and justify constants from existing scales or uncertainty.

Reason through flat responses, an exceptional observation, repeated scores, contradictory neighbors, redundant dimensions, sparse candidate sets and nearly exhausted tables. Check how the first decision could change and how subsequent observations could reverse that change.

Avoid tuning to aliases, individual coordinates, inferred identities or particular score scales.

## Verify and learn

Bound preprocessing, fitting and candidate scoring separately, including temporary arrays and repeated calculations. Check numerical stability, seeded ties and original row indices.

Use only authorized tools. Without execution, distinguish algebraic checks from empirical claims and report unresolved runtime or behavior risks.

=== CURRENT POLICY (policy.py) ===
"""Sequential search by expected improvement across plausible length scales."""

import numpy as np
from scipy.linalg import cholesky
from scipy.linalg.lapack import dpotri
from scipy.optimize import minimize
from scipy.special import gammaln, ndtri, stdtr


_NUGGET = 0.025
_PRIOR_DF = 4.0
_RATE = 3.0 * np.sqrt(3.0)

# Prior mass on length scales 2/3, 1/3 and 1/6 respectively.
_SCALE_PRIOR = np.array([0.25, 0.5, 0.25])

_WARP_TOL = 1.0 / 9.0

_MAX_ROWS = 24576
_MAX_FEATURES = 256
_PAIR_BUDGET = 10000000
_BATCH = 2048


def _warp_inputs(xo, xp):
    """Expand crowded coordinate ranges while retaining raw distances."""
    n = len(xo)
    x = np.concatenate((xo, xp), axis=0)

    for j in range(x.shape[1]):
        levels, inverse, counts = np.unique(
            x[:, j], return_inverse=True, return_counts=True
        )
        if len(levels) <= 2:
            continue

        mid = np.cumsum(counts, dtype=float) - 0.5 * counts
        quantile = (mid - mid[0]) / (mid[-1] - mid[0])
        delta = quantile - levels
        discrepancy = float(np.max(np.abs(delta)))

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


def _axis_kernels(a, b, base_only):
    """Compute the three correlations with one exponential per distance."""
    t = np.subtract.outer(a, b)
    np.abs(t, out=t)
    t *= _RATE

    if base_only:
        return ((1.0 + t) * np.exp(-t),)

    t *= 0.5
    decay = np.exp(-t)
    wide = (1.0 + t) * decay

    t *= 2.0
    decay *= decay
    base = (1.0 + t) * decay

    t *= 2.0
    decay *= decay
    local = (1.0 + t) * decay

    return wide, base, local


def _kernel(s):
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
    """Fit shared relevance weights with length scale marginalized."""
    scales, d, n, _ = parts.shape
    df = n + _PRIOR_DF
    log_prior = np.zeros(1) if flat else np.log(_SCALE_PRIOR)

    def evaluate(theta, final=False):
        w = _weights(theta)
        log_joint = log_prior.copy()
        gradients = np.empty((scales, d))
        models = []

        for h in range(scales):
            s = np.einsum("j,jab->ab", w, parts[h], optimize=False)
            inverse, half_logdet = _factor(s)
            alpha = inverse @ z
            scale_sum = _PRIOR_DF + z @ alpha

            # Constants common to all length scales cancel.
            log_joint[h] -= half_logdet + 0.5 * df * np.log(scale_sum)

            if final:
                models.append((inverse, alpha, scale_sum / df))
            else:
                g = 0.5 * (
                    inverse - (df / scale_sum) * np.outer(alpha, alpha)
                )
                g *= 0.5 + 2.0 * s * s * s
                gradients[h] = np.einsum(
                    "ab,jab->j", g, parts[h], optimize=False
                )

        peak = float(np.max(log_joint))
        mass = np.exp(log_joint - peak)
        total = float(mass.sum())
        probabilities = mass / total

        if final:
            return w, probabilities, models, df

        # The gradient of the negative log mixture evidence is the
        # posterior average of the component gradients.
        value = -peak - np.log(total) + 0.5 * np.dot(theta, theta)
        dw = np.einsum("h,hj->j", probabilities, gradients, optimize=False)
        gradient = w * (dw - np.dot(w, dw)) + theta
        return float(value), gradient

    theta = np.zeros(d)
    if not flat and d > 1:
        result = minimize(
            evaluate, theta, method="L-BFGS-B", jac=True,
            bounds=[(-4.0, 4.0)] * d,
            options={"maxiter": 12, "maxfun": 20, "maxls": 6,
                     "ftol": 1e-6, "gtol": 1e-4}
        )
        if np.isfinite(result.fun) and np.all(np.isfinite(result.x)):
            theta = result.x

    return evaluate(theta, final=True)


def _acquisition(x, observed, w, probabilities, models, df, best, flat):
    scales = len(models)
    similarities = np.zeros((scales, len(x), len(observed)))

    for j in range(len(w)):
        axes = _axis_kernels(x[:, j], observed[:, j], flat)
        for h, axis in enumerate(axes):
            axis *= w[j]
            similarities[h] += axis

    scores = np.zeros(len(x))
    log_norm = (gammaln(0.5 * (df + 1.0)) - gammaln(0.5 * df)
                - 0.5 * np.log(df * np.pi))

    for h, (inverse, alpha, scale2) in enumerate(models):
        cross = _kernel(similarities[h])
        projected = np.einsum("ij,jk->ik", cross, inverse, optimize=False)
        variance = 1.0 - np.einsum(
            "ij,ij->i", projected, cross, optimize=False
        )
        variance = np.maximum(variance, 1e-12)

        if flat:
            return variance

        mean = np.einsum("ij,j->i", cross, alpha, optimize=False)
        sigma = np.sqrt(scale2 * variance)
        improvement = mean - best
        t = improvement / sigma

        density = np.exp(
            log_norm - 0.5 * (df + 1.0) * np.log1p(t * t / df)
        )
        ei = (improvement * stdtr(df, t)
              + sigma * ((df + t * t) / (df - 1.0)) * density)

        # Integrate improvement itself, retaining distinct predictive
        # means and uncertainties for each plausible length scale.
        scores += probabilities[h] * np.maximum(ei, 0.0)

    return scores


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
    xo, xp = _warp_inputs(xo, xp)

    z, flat = _targets(y)
    scales = 1 if flat else len(_SCALE_PRIOR)
    parts = np.empty((scales, xo.shape[1], n, n))
    for j in range(xo.shape[1]):
        for h, axis in enumerate(_axis_kernels(xo[:, j], xo[:, j], flat)):
            parts[h, j] = axis

    try:
        w, probabilities, models, df = _fit(parts, z, flat)
    except np.linalg.LinAlgError:
        s = np.zeros((count, n))
        for j in range(xo.shape[1]):
            s += _axis_kernels(xp[:, j], xo[:, j], True)[0]
        return int(rows[np.argmin(s.max(axis=1))])

    scores = np.empty(count)
    best = float(z.max())
    for start in range(0, count, _BATCH):
        stop = min(start + _BATCH, count)
        scores[start:stop] = _acquisition(
            xp[start:stop], xo, w, probabilities, models, df, best, flat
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
Current policy: mean dev score 0.9612 over 12 tasks x 3 starts. Policy failures: 0 episodes. CPU/decision mean 0.009s, max 0.056s.
Branch history: G1 promoted; G2 promoted; G3 rejected; G4 promoted
Previous attempts in this line of work (what was tried, in the proposer's own words):
  G2 promoted (dev 0.9592): D08, D11 and D02 account for about 67% of the aggregate development deficit. D08's illustrated start was already optimal, while its average incumbent remained at 0.667 through trial 15. D11's illustrated start only improved at trial 25. Both traces show features crowded near zero at the displayed precision.

The current kernel assigns correlation above 0.998 to coordinates 0.01 apart. Even fitting
  G3 rejected (dev 0.9669): D03 contributes about 23% of the current development deficit. Its mean incumbent stays at 0.660 through trial five. In the illustrated start, seven successive choices reproduce the initial maximum. The fourth displayed coordinate separates the initial poor and better observations, yet the search moves only gradually toward smaller values before a substantial improvement at trial eight.

The statio
  G4 promoted (dev 0.9612): D02 accounts for approximately 27% of the development deficit. Its mean incumbent rises only from 0.810 to 0.819 over the first five trials. The illustrated search initially extrapolates from a good observation to a poor result, then makes its first gain at trial six. The other two starts average approximately 0.882 over the episode, so the difficulty extends beyond the illustrated start.

The cur
Previous attempt: promoted. beat the current policy on held-out selection tasks
  Its dev score was 0.9612; policy failures 0.

Per task (alias | n configs | d features | mean score | incumbent after trials 1,3,5,10,15,20,25,... averaged over starts | failures):
D01 | n=296 | d=3 | 0.984 | 0.844 0.942 0.982 1.000 1.000 1.000 1.000 | 0
D02 | n=9874 | d=8 | 0.836 | 0.810 0.810 0.810 0.819 0.838 0.843 0.898 | 0
D03 | n=5971 | d=6 | 0.935 | 0.660 0.770 0.770 1.000 1.000 1.000 1.000 | 0
D04 | n=970 | d=6 | 0.977 | 0.932 0.932 0.932 0.955 1.000 1.000 1.000 | 0
D05 | n=99 | d=2 | 0.971 | 0.333 1.000 1.000 1.000 1.000 1.000 1.000 | 0
D06 | n=112 | d=8 | 0.999 | 0.963 1.000 1.000 1.000 1.000 1.000 1.000 | 0
D07 | n=8793 | d=10 | 0.962 | 0.801 0.907 0.907 0.976 0.992 0.995 0.995 | 0
D08 | n=483 | d=2 | 1.000 | 1.000 1.000 1.000 1.000 1.000 1.000 1.000 | 0
D09 | n=2618 | d=18 | 0.995 | 0.991 0.991 0.995 0.996 0.996 0.996 0.996 | 0
D10 | n=1979 | d=10 | 0.997 | 0.988 0.992 0.995 0.999 0.999 0.999 0.999 | 0
D11 | n=200 | d=9 | 0.887 | 0.821 0.821 0.821 0.905 0.905 0.940 0.940 | 0
D12 | n=672 | d=9 | 0.991 | 0.969 0.977 0.990 0.991 0.992 0.998 0.999 | 0

Failures of the current policy (first 3):
  none

Example traces (first start of the two lowest-scoring dev tasks). Each step: trial, chosen config (first 6 features), recorded score.
D02 (score 0.823; best possible normalized 1.000):
  init 1: x=[0.05, 0.25, 0.00, 0.00, 1.00, 1.00] y=0.731 (norm 0.486)
  init 2: x=[0.23, 0.39, 0.00, 0.00, 1.00, 1.00] y=0.753 (norm 0.792)
  init 3: x=[0.46, 0.00, 1.00, 0.80, 0.00, 0.00] y=0.71 (norm 0.194)
  init 4: x=[0.38, 0.00, 1.00, 0.40, 0.00, 0.00] y=0.734 (norm 0.528)
  init 5: x=[0.57, 0.00, 1.00, 1.00, 0.00, 0.00] y=0.709 (norm 0.181)
  trial 1: x=[0.32, 0.76, 0.00, 0.00, 1.00, 1.00] y=0.698 (norm 0.028)
  trial 2: x=[1.00, 0.39, 0.00, 0.00, 1.00, 1.00] y=0.747 (norm 0.708)
  trial 3: x=[0.22, 0.00, 1.00, 0.00, 1.00, 0.00] y=0.752 (norm 0.778)
  trial 4: x=[1.00, 0.00, 1.00, 0.00, 1.00, 0.00] y=0.744 (norm 0.667)
  trial 5: x=[0.19, 0.44, 0.00, 0.00, 1.00, 1.00] y=0.75 (norm 0.750)
  trial 6: x=[0.38, 0.38, 0.00, 0.00, 1.00, 1.00] y=0.75 (norm 0.750)
  trial 7: x=[0.22, 0.00, 1.00, 0.00, 1.00, 0.00] y=0.718 (norm 0.306)
  trial 8: x=[0.00, 0.00, 1.00, 0.00, 1.00, 0.00] y=0.746 (norm 0.694)
  trial 9: x=[0.22, 0.35, 0.00, 0.00, 1.00, 1.00] y=0.749 (norm 0.736)
  trial 10: x=[0.64, 0.41, 0.00, 0.00, 1.00, 1.00] y=0.753 (norm 0.792)
  trial 11: x=[0.72, 0.41, 0.00, 0.00, 1.00, 1.00] y=0.748 (norm 0.722)
  trial 12: x=[0.55, 0.41, 0.00, 0.00, 1.00, 1.00] y=0.755 (norm 0.819)
  trial 13: x=[0.53, 0.42, 0.00, 0.00, 1.00, 1.00] y=0.753 (norm 0.792)
  trial 14: x=[0.56, 0.50, 0.00, 0.00, 1.00, 1.00] y=0.728 (norm 0.444)
  trial 15: x=[0.55, 1.00, 0.00, 0.00, 1.00, 1.00] y=0.7 (norm 0.056)
  trial 16: x=[0.56, 0.15, 0.00, 0.00, 1.00, 1.00] y=0.739 (norm 0.597)
  trial 17: x=[0.02, 0.40, 0.00, 0.00, 1.00, 1.00] y=0.752 (norm 0.778)
  trial 18: x=[0.57, 0.38, 0.00, 0.00, 1.00, 1.00] y=0.755 (norm 0.819)
  trial 19: x=[0.58, 0.38, 0.00, 0.00, 1.00, 1.00] y=0.754 (norm 0.806)
  trial 20: x=[0.55, 0.00, 1.00, 0.00, 1.00, 0.00] y=0.748 (norm 0.722)
  trial 21: x=[0.53, 0.38, 0.00, 0.00, 1.00, 1.00] y=0.757 (norm 0.847)
  trial 22: x=[0.53, 0.33, 0.00, 0.00, 1.00, 1.00] y=0.761 (norm 0.903)
  trial 23: x=[0.52, 0.31, 0.00, 0.00, 1.00, 1.00] y=0.759 (norm 0.875)
  trial 24: x=[0.48, 0.33, 0.00, 0.00, 1.00, 1.00] y=0.756 (norm 0.833)
  trial 25: x=[0.61, 0.31, 0.00, 0.00, 1.00, 1.00] y=0.764 (norm 0.944)
D11 (score 0.913; best possible normalized 1.000):
  init 1: x=[0.32, 0.00, 0.00, 0.28, 0.13, 1.00] y=0.705 (norm 0.571)
  init 2: x=[0.85, 0.00, 0.00, 0.37, 0.81, 1.00] y=0.7084 (norm 0.643)
  init 3: x=[0.74, 0.00, 0.01, 0.35, 0.10, 0.00] y=0.7153 (norm 0.786)
  init 4: x=[0.20, 0.00, 0.00, 0.23, 0.86, 1.00] y=0.717 (norm 0.821)
  init 5: x=[0.62, 0.00, 0.01, 0.10, 0.88, 1.00] y=0.6775 (norm 0.000)
  trial 1: x=[0.07, 0.00, 0.00, 0.53, 0.60, 0.00] y=0.7136 (norm 0.750)
  trial 2: x=[0.12, 0.00, 0.00, 0.36, 0.16, 0.00] y=0.7136 (norm 0.750)
  trial 3: x=[0.98, 0.00, 0.00, 0.34, 0.66, 0.00] y=0.693 (norm 0.321)
  trial 4: x=[0.20, 0.00, 0.01, 0.50, 0.19, 0.00] y=0.7136 (norm 0.750)
  trial 5: x=[0.06, 0.00, 0.00, 0.30, 0.50, 1.00] y=0.7067 (norm 0.607)
  trial 6: x=[0.26, 0.00, 0.00, 0.54, 0.01, 0.00] y=0.7136 (norm 0.750)
  trial 7: x=[0.68, 0.00, 0.00, 0.32, 0.10, 0.00] y=0.705 (norm 0.571)
  trial 8: x=[0.09, 0.00, 0.00, 0.53, 0.24, 0.00] y=0.7136 (norm 0.750)
  trial 9: x=[0.20, 0.00, 0.00, 0.39, 0.99, 0.00] y=0.6964 (norm 0.393)
  trial 10: x=[0.36, 0.00, 0.00, 0.06, 0.32, 1.00] y=0.7238 (norm 0.964)
  trial 11: x=[0.98, 0.00, 0.00, 0.06, 0.51, 1.00] y=0.7187 (norm 0.857)
  trial 12: x=[0.83, 0.00, 0.00, 0.51, 0.35, 1.00] y=0.7136 (norm 0.750)
  trial 13: x=[0.79, 0.00, 0.00, 0.58, 0.23, 0.00] y=0.7136 (norm 0.750)
  trial 14: x=[0.98, 0.00, 0.00, 0.15, 0.96, 1.00] y=0.7221 (norm 0.929)
  trial 15: x=[0.71, 0.00, 0.00, 0.24, 0.95, 1.00] y=0.7153 (norm 0.786)
  trial 16: x=[0.57, 0.00, 0.00, 0.10, 0.27, 1.00] y=0.7067 (norm 0.607)
  trial 17: x=[0.12, 0.00, 0.00, 0.59, 0.08, 0.00] y=0.7136 (norm 0.750)
  trial 18: x=[0.02, 0.00, 0.00, 0.13, 0.43, 0.00] y=0.705 (norm 0.571)
  trial 19: x=[0.90, 0.00, 0.00, 0.42, 0.08, 1.00] y=0.7136 (norm 0.750)
  trial 20: x=[0.85, 0.00, 0.00, 0.53, 0.43, 0.00] y=0.7136 (norm 0.750)
  trial 21: x=[0.33, 0.00, 0.00, 0.52, 0.61, 1.00] y=0.7136 (norm 0.750)
  trial 22: x=[0.47, 0.00, 0.00, 0.38, 0.10, 1.00] y=0.7101 (norm 0.679)
  trial 23: x=[0.85, 0.00, 0.00, 0.56, 0.81, 0.00] y=0.7136 (norm 0.750)
  trial 24: x=[0.41, 0.00, 0.00, 0.17, 0.48, 0.00] y=0.7136 (norm 0.750)
  trial 25: x=[0.93, 0.00, 0.00, 0.00, 0.98, 1.00] y=0.681 (norm 0.071)
