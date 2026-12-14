"""Generation 5 search policy: GP surrogate + log expected improvement averaged over
two input geometries, with a plateau-escape rule whose escape pick is re-targeted.

What changed from generation 4 (everything else is unchanged)
  Failure addressed: the generation-4 escape pick (largest posterior sd in pool-rank
  geometry) did not escape. Read by pick type, the escape picks mostly landed in a
  part of the pool where low scores were already known, and a sparse range of one
  column was never visited at all. Two causes:
    1. Rank geometry gives every column resolution in proportion to pool mass. A
       sparse range of a column is squeezed into a sliver, so rows there look
       "explained" by the nearest observed row, however far away they are in raw
       units. When the plateau was found by random draws it occupies the dense part
       of the pool, so the improvement is likely to sit exactly in what ranks hide.
    2. Largest sd ignores the scores. A novel combination of feature values inside
       a region that has only returned low scores is still "novel".

  Rule (only the escape pick changes; trigger and alternation are as before):
    * Escape turns alternate between the raw-geometry sd and the rank-geometry sd.
      Raw is used when the number of observed rows is 2 mod 4, rank when it is
      0 mod 4. This hedges between "improvement lies in a sparse range of a
      column" (raw) and "in an untested combination of common values" (rank).
    * Rows whose nearest observed row (distance under the fitted length-scales of
      that geometry) scored in the lower half of the observed range of the
      transformed scores are skipped. If no row is left the skip is dropped.
  Worst case: as in generation 4, at most half of the decisions made while 3+
  scores are tied at the maximum are diverted from expected improvement; at most a
  quarter go to raw-geometry tails. Decisions without such ties are identical to
  generation 4.

Unchanged mechanism
  * Plateau trigger: at least TIE_MIN observed scores tied at the maximum and an even
    number of observed rows. Other decisions are ordinary expected improvement.
  * Two geometries: raw columns, and per-column pool mid-rank (empirical CDF).
  * y transform: scores far below the median are log-compressed, then standardised.
  * Surrogate: ordinary-kriging GP, ARD Matern-5/2 kernel, small noise term.
  * Hyper-parameters: MAP with a log-normal prior on each length-scale centred at
    0.5*sqrt(d); fixed isotropic grid followed by a bounded coordinate search.
  * Acquisition: evidence-weighted average of the two expected improvements.
  * All observed scores equal -> largest posterior uncertainty.
  * Any numerical failure in one geometry drops that geometry; failure of both falls
    back to the nearest-neighbour rule; the returned index is always validated.
"""
import math

import numpy as np
from scipy.linalg import solve_triangular
from scipy.special import ndtr

SQRT5 = math.sqrt(5.0)
LOG_SQRT_2PI = 0.5 * math.log(2.0 * math.pi)
INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)

JITTER = 1e-6                       # numerical floor on the diagonal (correlation units)
ELL_CENTER = 0.5                    # prior median length-scale, in units of sqrt(d)
ELL_PRIOR_SD = 1.0                  # prior sd of log length-scale
ELL_HALF_RANGE = 3.0                # hard bounds: prior median * exp(+-3)
ISO_OFFSETS = (-1.8, -1.2, -0.6, 0.0, 0.6, 1.2, 1.8)   # isotropic grid (log units)
COORD_STEPS = (1.0, 1.0, 0.5)       # coordinate-search step per sweep (log units)
LOG_ETA_GRID = tuple(math.log(v) for v in (1e-5, 1e-3, 1e-2, 1e-1))  # noise / signal
LOG_ETA_CENTER = math.log(1e-3)
LOG_ETA_SD = 2.5
MAX_COORD_EVALS = 480               # hard cap on likelihood evaluations in the search
MAX_PENDING = 60000                 # rows scored per decision (seeded subsample above)
WINSOR = 2.0                        # compress scores below median - 2*(best - median)

# Rows used to estimate each column's empirical CDF. With 20000 rows the CDF error is
# at most about 0.5/sqrt(20000) = 0.0035, far below the shortest length-scale the
# model can use (0.5*sqrt(d)*exp(-3) >= 0.025), so a larger reference adds nothing.
REF_CAP = 20000
GEOM_TOL = 1e-6                     # geometries closer than this are the same model
BAD_FIT = 1e6                       # evidence value given to a fit with no finite optimum

# Plateau escape. Two equal scores can be a coincidence of rounding; three at the
# maximum is a pattern. Scores closer than a millionth of the observed range are
# indistinguishable for the normalised score, so they count as tied.
TIE_MIN = 3
TIE_REL = 1e-6


def _tie_mask(y):
    """Boolean mask (n,) of finite observed scores tied with the best one."""
    y = np.asarray(y, dtype=float).ravel()
    ok = np.isfinite(y)
    mask = np.zeros(y.shape[0], dtype=bool)
    if not ok.any():
        return mask
    top = float(y[ok].max())
    low = float(y[ok].min())
    tol = max(1e-12 * max(1.0, abs(top)), TIE_REL * (top - low))
    mask[ok] = y[ok] >= top - tol
    return mask


def _poor_mask(ys):
    """Boolean mask (n,) of observed rows in the lower half of the observed range.

    ys are the transformed scores (finite by construction). The midpoint between
    the worst and the best observed value is invariant to shifts and scalings of
    the scores; the transform has already compressed extreme low outliers.
    """
    ys = np.asarray(ys, dtype=float).ravel()
    top = float(ys.max())
    low = float(ys.min())
    return ys < 0.5 * (top + low)


def _transform_y(y):
    """Monotone, robust standardisation. Returns (ys, informative)."""
    y = np.array(y, dtype=float).ravel()
    ok = np.isfinite(y)
    if not ok.all():
        fill = float(y[ok].min()) if ok.any() else 0.0
        y = np.where(ok, y, fill)
    med = float(np.median(y))
    top = float(y.max())
    s = top - med
    if s > 1e-12 * max(1.0, abs(top)):
        lo = med - WINSOR * s
        below = y < lo
        if below.any():
            y = y.copy()
            y[below] = lo - s * np.log1p((lo - y[below]) / s)
    mean = float(y.mean())
    sd = float(y.std())
    if not (sd > 1e-12 * max(1.0, abs(mean))):
        return np.zeros_like(y), False
    ys = (y - mean) / sd
    if not np.all(np.isfinite(ys)):
        return np.zeros_like(y), False
    return ys, True


def _rank_warp(Xo, Xp):
    """Per-column empirical CDF (mid-rank) over the pool, rescaled to [0, 1].

    Xo: (n, d), Xp: (m, d). Returns (Wo, Wp) with the same shapes.
    Ties share one value; a two-level column maps to {0, 1}; an evenly spread column
    is returned (almost) unchanged. Cost: one sort and two binary searches per column.
    """
    n = Xo.shape[0]
    X = np.vstack([Xo, Xp])                                   # (N, d)
    N, d = X.shape
    ref_idx = None
    if N > REF_CAP:
        ref_idx = np.linspace(0, N - 1, REF_CAP).astype(np.int64)
    W = np.empty_like(X)
    for j in range(d):
        col = X[:, j]
        ref = np.sort(col if ref_idx is None else col[ref_idx])
        left = np.searchsorted(ref, col, side="left")
        right = np.searchsorted(ref, col, side="right")
        r = 0.5 * (left + right)                              # mid-rank, float (N,)
        lo = float(r.min())
        hi = float(r.max())
        if hi - lo > 1e-9:
            W[:, j] = (r - lo) / (hi - lo)
        else:
            W[:, j] = col
    return np.ascontiguousarray(W[:n]), np.ascontiguousarray(W[n:])


def _matern52(r2):
    r2 = np.maximum(r2, 0.0)
    a = SQRT5 * np.sqrt(r2)
    return (1.0 + a + (5.0 / 3.0) * r2) * np.exp(-a)


def _neg_log_post(D2, rhs, log_ell, log_eta, center):
    """Negative concentrated log marginal likelihood plus log-normal priors."""
    n = rhs.shape[0]
    w = np.exp(-2.0 * log_ell)
    K = _matern52((D2 @ w).reshape(n, n))
    K.flat[:: n + 1] += math.exp(log_eta) + JITTER
    try:
        L = np.linalg.cholesky(K)
    except np.linalg.LinAlgError:
        return np.inf
    A = solve_triangular(L, rhs, lower=True, check_finite=False)
    a = A[:, 0]
    b = A[:, 1]
    bb = float(b @ b)
    if not (bb > 0.0):
        return np.inf
    mu = float(b @ a) / bb
    res = a - mu * b
    s2 = max(float(res @ res) / n, 1e-10)
    val = 0.5 * n * math.log(s2) + float(np.log(np.diag(L)).sum())
    val += 0.5 * float((((log_ell - center) / ELL_PRIOR_SD) ** 2).sum())
    val += 0.5 * ((log_eta - LOG_ETA_CENTER) / LOG_ETA_SD) ** 2
    if not np.isfinite(val):
        return np.inf
    return float(val)


def _fit(Xo, ys, rng):
    """MAP length-scales (log), noise ratio (log) and the attained objective value."""
    n, d = Xo.shape
    diff = Xo[:, None, :] - Xo[None, :, :]
    D2 = np.ascontiguousarray((diff * diff).reshape(n * n, d))
    rhs = np.column_stack([ys, np.ones(n)])
    center = math.log(ELL_CENTER * math.sqrt(d))
    lo = center - ELL_HALF_RANGE
    hi = center + ELL_HALF_RANGE

    best_val = np.inf
    best_ell = np.full(d, center)
    best_eta = LOG_ETA_GRID[1]
    for off in ISO_OFFSETS:
        ell = np.full(d, center + off)
        for le in LOG_ETA_GRID:
            v = _neg_log_post(D2, rhs, ell, le, center)
            if v < best_val:
                best_val, best_ell, best_eta = v, ell, le

    if np.isfinite(best_val):
        order = rng.permutation(d)
        evals = 0
        for step in COORD_STEPS:
            for j in order:
                if evals >= MAX_COORD_EVALS:
                    break
                cur = float(best_ell[j])
                for delta in (-step, step):
                    new = min(max(cur + delta, lo), hi)
                    if abs(new - cur) < 1e-9:
                        continue
                    cand = best_ell.copy()
                    cand[j] = new
                    v = _neg_log_post(D2, rhs, cand, best_eta, center)
                    evals += 1
                    if v < best_val - 1e-9:
                        best_val, best_ell = v, cand
        for le in LOG_ETA_GRID:
            v = _neg_log_post(D2, rhs, best_ell, le, center)
            if v < best_val - 1e-9:
                best_val, best_eta = v, le
    return best_ell, best_eta, float(best_val)


def _posterior(Xo, ys, Xp, log_ell, log_eta):
    """Ordinary-kriging posterior mean and latent standard deviation at Xp."""
    n = Xo.shape[0]
    sw = np.exp(-log_ell)
    Xos = Xo * sw
    Xps = Xp * sw
    diff = Xos[:, None, :] - Xos[None, :, :]
    K = _matern52((diff * diff).sum(axis=2))
    K.flat[:: n + 1] += math.exp(log_eta) + JITTER
    L = np.linalg.cholesky(K)
    rhs = np.column_stack([ys, np.ones(n)])
    A = solve_triangular(L, rhs, lower=True, check_finite=False)
    a = A[:, 0]
    b = A[:, 1]
    bb = float(b @ b)
    mu = float(b @ a) / bb
    res = a - mu * b
    s2 = max(float(res @ res) / n, 1e-10)

    r2 = (Xps * Xps).sum(axis=1)[:, None] + (Xos * Xos).sum(axis=1)[None, :] \
        - 2.0 * (Xps @ Xos.T)
    Kpo = _matern52(r2)                                        # (m, n)
    V = solve_triangular(L, np.ascontiguousarray(Kpo.T), lower=True,
                         check_finite=False)                   # (n, m)
    mean = mu + res @ V                                        # (m,)
    q = (V * V).sum(axis=0)
    u = 1.0 - b @ V
    var = s2 * np.maximum(1.0 - q + (u * u) / bb, 1e-12)
    sd = np.sqrt(var)
    if not (np.all(np.isfinite(mean)) and np.all(np.isfinite(sd))):
        raise FloatingPointError("non-finite posterior")
    return mean, sd


def _log_ei(mean, sd, best):
    """log of expected improvement, stable for very negative z."""
    z = (mean - best) / sd
    out = np.empty_like(z)
    hi = z > -6.0
    zh = z[hi]
    h = INV_SQRT_2PI * np.exp(-0.5 * zh * zh) + zh * ndtr(zh)
    out[hi] = np.log(np.maximum(h, 1e-300))
    lo = ~hi
    z2 = z[lo] * z[lo]
    out[lo] = -0.5 * z2 - LOG_SQRT_2PI - np.log(z2) \
        + np.log1p(-3.0 / z2 + 15.0 / (z2 * z2))
    return out + np.log(sd)


def _explore_pick(Ao, Ap, log_ell, sd, poor, rng):
    """Escape pick in one geometry.

    Ao: (n, d) observed rows, Ap: (m, d) pending rows (same geometry), log_ell: (d,)
    fitted log length-scales, sd: (m,) posterior sd, poor: (n,) bool mask of observed
    rows in the lower half of the observed score range.
    Returns the index (into Ap) of the row with the largest sd among rows whose
    nearest observed row is not poor; all rows if that set is empty. None if unusable.
    """
    sd = np.asarray(sd, dtype=float).ravel()
    m = sd.shape[0]
    usable = np.isfinite(sd)                                   # (m,)
    if m == 0 or not usable.any():
        return None
    poor = np.asarray(poor, dtype=bool).ravel()
    if poor.shape[0] == Ao.shape[0] and poor.any() and not poor.all():
        sw = np.exp(-np.asarray(log_ell, dtype=float))         # (d,)
        A = Ao * sw                                            # (n, d)
        B = Ap * sw                                            # (m, d)
        r2 = (B * B).sum(axis=1)[:, None] + (A * A).sum(axis=1)[None, :] \
            - 2.0 * (B @ A.T)                                  # (m, n)
        r2 = np.where(np.isfinite(r2), r2, np.inf)
        near = np.argmin(r2, axis=1)                           # (m,)
        ok = usable & ~poor[near]
        if ok.any():
            usable = ok
    top_sd = float(sd[usable].max())
    if not (np.isfinite(top_sd) and top_sd > 0.0):
        return None
    score = np.where(usable, sd / top_sd, -np.inf) + 1e-9 * rng.random(m)
    return int(np.argmax(score))


def _gp_suggest(Xo, y, Xp, rng):
    m = Xp.shape[0]
    n_obs = int(Xo.shape[0])
    Xo = np.nan_to_num(Xo, nan=0.5, posinf=1.0, neginf=0.0)
    Xp = np.nan_to_num(Xp, nan=0.5, posinf=1.0, neginf=0.0)

    cand = None
    if m > MAX_PENDING:
        cand = np.sort(rng.choice(m, size=MAX_PENDING, replace=False))
        Xp = Xp[cand]

    lo = np.minimum(Xo.min(axis=0), Xp.min(axis=0))
    hi = np.maximum(Xo.max(axis=0), Xp.max(axis=0))
    keep = (hi - lo) > 1e-12
    if not keep.any():
        return int(rng.integers(m))
    Xo = np.ascontiguousarray(Xo[:, keep])
    Xp = np.ascontiguousarray(Xp[:, keep])
    d = Xo.shape[1]

    ys, informative = _transform_y(y)
    best = float(ys.max())

    # Candidate geometries: raw always; rank only if it differs from raw.
    geoms = [(Xo, Xp)]
    try:
        Wo, Wp = _rank_warp(Xo, Xp)
        if np.all(np.isfinite(Wo)) and np.all(np.isfinite(Wp)):
            gap = max(float(np.abs(Wo - Xo).max()), float(np.abs(Wp - Xp).max()))
            if gap > GEOM_TOL:
                geoms.append((Wo, Wp))
    except Exception:
        pass

    default_ell = np.full(d, math.log(ELL_CENTER * math.sqrt(d)))
    vals = []
    leis = []
    fits = []                       # (is_rank, Ao, Ap, log_ell, sd) per usable geometry
    for gi, (Ao, Ap) in enumerate(geoms):
        try:
            if informative:
                log_ell, log_eta, val = _fit(Ao, ys, rng)
            else:
                log_ell, log_eta, val = default_ell, LOG_ETA_GRID[1], 0.0
            if not np.isfinite(val):
                val = BAD_FIT
            mean, sd = _posterior(Ao, ys, Ap, log_ell, log_eta)
            lei = _log_ei(mean, sd, best)                      # (rows scored,)
            lei = np.where(np.isfinite(lei), lei, -np.inf)
            vals.append(float(val))
            leis.append(lei)
            fits.append((gi > 0, Ao, Ap, np.asarray(log_ell, dtype=float), sd))
        except Exception:
            continue
    if not leis:
        raise FloatingPointError("no usable surrogate")

    # Plateau escape: the incumbent value has been returned at least TIE_MIN times, so
    # rows the model thinks are "like the incumbent" return that same value. On every
    # second decision take a row least explained by the data instead: raw geometry
    # when the observed count is 2 mod 4, rank geometry when it is 0 mod 4, skipping
    # rows whose nearest observed row scored in the lower half of the observed range.
    if informative and (n_obs % 2 == 0):
        try:
            if int(np.count_nonzero(_tie_mask(y))) >= TIE_MIN:
                want_rank = (n_obs % 4 == 0)
                chosen = fits[-1]
                for f in fits:
                    if bool(f[0]) == want_rank:
                        chosen = f
                j = _explore_pick(chosen[1], chosen[2], chosen[3], chosen[4],
                                  _poor_mask(ys), rng)
                if j is not None:
                    j = int(j)
                    if cand is not None:
                        j = int(cand[j])
                    return j
        except Exception:
            pass

    # Evidence-weighted average of expected improvement, computed in log space.
    vmin = min(vals)
    acq = leis[0] - (vals[0] - vmin)
    for i in range(1, len(leis)):
        acq = np.logaddexp(acq, leis[i] - (vals[i] - vmin))
    acq = np.where(np.isfinite(acq), acq, -np.inf)
    acq = acq + 1e-9 * rng.random(acq.shape[0])               # deterministic tie-break
    j = int(np.argmax(acq))
    if cand is not None:
        j = int(cand[j])
    return j


def _nn_fallback(Xo, y, Xp, rng):
    """Generation-0 rule (without random exploration)."""
    Xo = np.nan_to_num(Xo, nan=0.5, posinf=1.0, neginf=0.0)
    Xp = np.nan_to_num(Xp, nan=0.5, posinf=1.0, neginf=0.0)
    y = np.nan_to_num(y, nan=-1e300, posinf=1e300, neginf=-1e300)
    d2 = (Xp * Xp).sum(axis=1)[:, None] + (Xo * Xo).sum(axis=1)[None, :] \
        - 2.0 * (Xp @ Xo.T)
    pred = y[np.argmin(d2, axis=1)]
    pred = pred + 1e-12 * rng.random(pred.shape[0])
    return int(np.argmax(pred))


def suggest(X_observed, y_observed, X_pending, seed):
    try:
        s = int(seed) % (2 ** 32)
    except Exception:
        s = 0
    Xp = np.asarray(X_pending, dtype=float)
    m = int(Xp.shape[0])
    if m <= 1:
        return 0
    Xp = Xp.reshape(m, -1)
    y = np.asarray(y_observed, dtype=float).ravel()
    Xo = np.asarray(X_observed, dtype=float).reshape(y.shape[0], -1)

    try:
        with np.errstate(all="ignore"):
            idx = _gp_suggest(Xo, y, Xp, np.random.default_rng(s))
        if 0 <= idx < m:
            return int(idx)
    except Exception:
        pass
    try:
        with np.errstate(all="ignore"):
            idx = _nn_fallback(Xo, y, Xp, np.random.default_rng(s))
        if 0 <= idx < m:
            return int(idx)
    except Exception:
        pass
    return 0
