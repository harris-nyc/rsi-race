"""Generation 4 search policy: GP surrogate + log expected improvement averaged over
two input geometries, with a plateau-escape rule for tied incumbents.

What changed from generation 3 (everything else is unchanged)
  Failure addressed: when several observed scores are exactly equal to the best one,
  the incumbent sits on a plateau (a degenerate outcome that many configurations
  share). A pick that the model predicts to be "like the incumbent" then returns the
  same value again, so its true improvement is zero, yet expected improvement credits
  it with about 0.4 * sd. Each extra tied point also shrinks the fitted signal
  variance, which makes unexplored regions look hopeless. The policy therefore keeps
  sampling the plateau for a large part of the budget.

  Rule: if at least TIE_MIN observed scores are tied at the maximum, every second
  decision (even number of observed rows) ignores expected improvement and takes the
  pending row with the largest posterior standard deviation, i.e. the row least
  explained by anything observed so far under the fitted length-scales. The standard
  deviation is taken from the pool-rank geometry when it is available, because in raw
  units isolated rows in sparse tails look unexplored merely for being isolated.
  The other decisions are ordinary expected improvement.

  Why alternate: ties at the maximum cannot distinguish a degenerate plateau (leave it)
  from a rounded flat optimum (stay). Splitting decisions equally bounds the cost of
  the wrong guess at half of the trials made while the tie lasts. The rule switches
  itself off as soon as a strictly better score is observed, and never fires when
  fewer than TIE_MIN scores share the maximum, so behaviour on tasks without such
  ties is identical to generation 3.

Unchanged mechanism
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


def _ties_at_max(y):
    """Number of finite observed scores tied with the best one."""
    y = np.asarray(y, dtype=float).ravel()
    y = y[np.isfinite(y)]
    if y.size == 0:
        return 0
    top = float(y.max())
    low = float(y.min())
    tol = max(1e-12 * max(1.0, abs(top)), TIE_REL * (top - low))
    return int(np.count_nonzero(y >= top - tol))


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
    sds = []
    for Ao, Ap in geoms:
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
            sds.append(sd)
        except Exception:
            continue
    if not leis:
        raise FloatingPointError("no usable surrogate")

    # Plateau escape: the incumbent value has been returned at least TIE_MIN times, so
    # rows the model thinks are "like the incumbent" return that same value. On every
    # second decision take the row least explained by the data instead. The last
    # successful geometry is the rank one whenever it exists and fitted.
    if informative and (n_obs % 2 == 0):
        try:
            if _ties_at_max(y) >= TIE_MIN:
                sd = sds[-1]                                   # (rows scored,)
                top_sd = float(sd.max())
                if np.isfinite(top_sd) and top_sd > 0.0:
                    score = sd / top_sd + 1e-9 * rng.random(sd.shape[0])
                    j = int(np.argmax(score))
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
