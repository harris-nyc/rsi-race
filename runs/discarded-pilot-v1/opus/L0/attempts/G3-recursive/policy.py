"""Generation 3 search policy: GP expected improvement on rank-transformed scores, with a
stall-adaptive improvement target.

Failure addressed: the GP-EI policy (G1) still exploits basins and plateaus long after they
stop paying off. In one dev trace, 10 of 25 picks returned the same sub-incumbent value while
the best-so-far never moved. Several weak tasks show the same pattern as long flat stretches
of the incumbent curve followed by a late jump. Tied or plateaued observations push the
fitted lengthscale up, which shrinks posterior uncertainty everywhere. EI then ranks
candidates almost by the mean and keeps sampling the plateau edge. A previous attempt fixed
the surrogate (per-dimension lengthscales). It gained little and was not promoted.

Mechanism of this revision (decision rule only; the surrogate is unchanged from G1):
  * The episode score uses the best value found so far. Exploring after the optimum is found
    costs nothing, while exploiting a basin that has stopped improving costs every remaining
    trial. So exploration pressure should respond to evidence of stalling.
  * s = number of consecutive trials (after the 5 warm-start rows) that did not strictly
    beat the best-so-far. A tie with the best counts as a non-improvement, so resampling a
    plateau at the incumbent level also counts as stalling.
  * EI is computed against the target fbest + xi, with xi = 0 while s < STALL_GRACE. xi then
    grows by XI_STEP per extra stalled trial, up to XI_CAP. All are in units of the
    standardized copula score (one standard deviation of the observed score distribution),
    so they are scale-free. Any strict improvement resets xi to 0, which restores G1's
    behaviour.
  * A raised target suppresses candidates whose mean is at or below the incumbent level and
    whose uncertainty is small, which is exactly the plateau resampling seen in the traces.
    It favours candidates with real upside.
  * EI is evaluated in log space with an asymptotic tail, so large targets never underflow to
    zero and never silently fall back to a different rule.
Assumption: rows of X_observed are in evaluation order, with the warm start first. If that
is false, s is arbitrary but every returned index is still valid.
Every numerical path is guarded. On any exception it falls back to 1-NN greedy, then to a
seeded random index.
Cost is O(m*k*d + m*k^2) per decision, computed in chunks.
"""
import numpy as np
from scipy.linalg import cholesky, solve_triangular
from scipy.special import ndtr, ndtri

# Fixed, generic constants (chosen a priori, not tuned to any task):
LS_GRID_REL = np.exp(np.linspace(np.log(0.03), np.log(2.0), 14))  # x sqrt(d_eff)
NOISE_GRID = (1e-4, 1e-2, 1e-1)   # noise variance relative to unit signal variance
LS_PRIOR_CENTER = 0.3             # prior median lengthscale, units of sqrt(d_eff)
LS_PRIOR_SD = 1.5                 # prior sd of log lengthscale (weak)
JITTER = 1e-8
CHUNK = 4096
N_INIT = 5                        # warm-start rows supplied by the episode
STALL_GRACE = 3                   # non-improving trials tolerated before raising the target
XI_STEP = 0.5                     # target increase per extra stalled trial (copula sd units)
XI_CAP = 2.0                      # max target offset (about incumbent-minus-median distance)
_INV_SQRT_2PI = 1.0 / np.sqrt(2.0 * np.pi)
_LOG_SQRT_2PI = 0.5 * np.log(2.0 * np.pi)


def _sqdist(A, B):
    d2 = (A * A).sum(1)[:, None] + (B * B).sum(1)[None, :] - 2.0 * (A @ B.T)
    return np.maximum(d2, 0.0)


def _matern52(d2, ls):
    r = np.sqrt(d2) / ls
    s5r = np.sqrt(5.0) * r
    return (1.0 + s5r + (5.0 / 3.0) * r * r) * np.exp(-s5r)


def _avg_rank(y):
    n = len(y)
    order = np.argsort(y, kind="mergesort")
    ys = y[order]
    ranks = np.empty(n, dtype=float)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and ys[j + 1] == ys[i]:
            j += 1
        ranks[order[i:j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    return ranks


def _copula(y):
    n = len(y)
    u = (_avg_rank(y) - 0.5) / n
    z = ndtri(u)
    sd = z.std()
    if not np.isfinite(sd) or sd <= 1e-12:
        return None
    return (z - z.mean()) / sd


def _stall_count(y):
    """Consecutive trials after the warm start that did not strictly beat the best so far."""
    n0 = min(N_INIT, len(y))
    if n0 <= 0:
        return 0
    best = float(np.max(y[:n0]))
    s = 0
    for v in y[n0:]:
        v = float(v)
        if v > best:
            best = v
            s = 0
        else:
            s += 1
    return s


def _target_offset(s):
    return float(min(XI_CAP, XI_STEP * max(0, s - STALL_GRACE + 1)))


def _log_h(zz):
    """log(phi(z) + z*Phi(z)) with a stable asymptotic tail for very negative z."""
    out = np.empty_like(zz)
    hi = zz > -6.0
    if hi.any():
        zh = zz[hi]
        h = zh * ndtr(zh) + _INV_SQRT_2PI * np.exp(-0.5 * zh * zh)
        out[hi] = np.log(np.maximum(h, 1e-300))
    lo = ~hi
    if lo.any():
        zl = zz[lo]
        with np.errstate(invalid="ignore", divide="ignore"):
            out[lo] = -0.5 * zl * zl - _LOG_SQRT_2PI - 2.0 * np.log(-zl)
    return out


def _fit(Xo, z, d_eff):
    k = Xo.shape[0]
    D2 = _sqdist(Xo, Xo)
    scale = np.sqrt(float(max(d_eff, 1)))
    eye = np.eye(k)
    best = None
    for rel in LS_GRID_REL:
        ls = rel * scale
        K0 = _matern52(D2, ls)
        prior = -0.5 * (np.log(rel / LS_PRIOR_CENTER) / LS_PRIOR_SD) ** 2
        for nz in NOISE_GRID:
            K = K0 + (nz + JITTER) * eye
            try:
                L = cholesky(K, lower=True)
            except Exception:
                continue
            a = solve_triangular(L, z, lower=True)
            ll = -0.5 * float(a @ a) - float(np.log(np.diag(L)).sum()) + prior
            if not np.isfinite(ll):
                continue
            if best is None or ll > best[0]:
                best = (ll, ls, nz, L)
    return best


def _min_sqdist(Xp, Xo):
    m = Xp.shape[0]
    out = np.empty(m)
    for s in range(0, m, CHUNK):
        out[s:s + CHUNK] = _sqdist(Xp[s:s + CHUNK], Xo).min(1)
    return out


def _gp_ei(Xo, y, Xp, rng, xi):
    m = Xp.shape[0]
    tie = 1e-12 * rng.random(m)
    z = _copula(y) if np.ptp(y) > 0 else None
    if z is None:
        # No ordering information yet: go where nothing has been tried.
        return int(np.argmax(_min_sqdist(Xp, Xo) + tie))
    rng_cols = np.maximum(Xp.max(0), Xo.max(0)) - np.minimum(Xp.min(0), Xo.min(0))
    d_eff = int((rng_cols > 1e-12).sum())
    fit = _fit(Xo, z, d_eff)
    if fit is None:
        raise RuntimeError("GP fit failed")
    _, ls, _, L = fit
    alpha = solve_triangular(L.T, solve_triangular(L, z, lower=True), lower=False)
    target = float(z.max()) + float(xi)
    acq = np.empty(m)
    mu_all = np.empty(m)
    for s in range(0, m, CHUNK):
        Ks = _matern52(_sqdist(Xp[s:s + CHUNK], Xo), ls)
        mu = Ks @ alpha
        v = solve_triangular(L, Ks.T, lower=True)
        var = np.maximum(1.0 - (v * v).sum(0), 1e-12)
        sd = np.sqrt(var)
        zz = (mu - target) / sd
        acq[s:s + CHUNK] = np.log(sd) + _log_h(zz)
        mu_all[s:s + CHUNK] = mu
    acq = np.where(np.isfinite(acq), acq, -np.inf)
    if np.isfinite(acq).any():
        return int(np.argmax(acq + tie))
    mu_all = np.where(np.isfinite(mu_all), mu_all, -np.inf)
    if np.isfinite(mu_all).any():
        return int(np.argmax(mu_all + tie))
    raise RuntimeError("acquisition not finite")


def _nn(Xo, y, Xp, rng):
    m = Xp.shape[0]
    best = np.empty(m)
    for s in range(0, m, CHUNK):
        best[s:s + CHUNK] = y[np.argmin(_sqdist(Xp[s:s + CHUNK], Xo), axis=1)]
    return int(np.argmax(best + 1e-12 * rng.random(m)))


def _valid(i, m):
    return isinstance(i, int) and 0 <= i < m


def suggest(X_observed, y_observed, X_pending, seed):
    Xp = np.asarray(X_pending, dtype=float)
    m = int(Xp.shape[0])
    if m <= 1:
        return 0
    rng = np.random.default_rng(seed)
    try:
        Xp = Xp.reshape(m, -1)
        Xp = np.nan_to_num(Xp, nan=0.5, posinf=1.0, neginf=0.0)
        y = np.asarray(y_observed, dtype=float).ravel()
        Xo = np.asarray(X_observed, dtype=float).reshape(len(y), -1)
        Xo = np.nan_to_num(Xo, nan=0.5, posinf=1.0, neginf=0.0)
        fin = np.isfinite(y)
        if not fin.all():
            y = np.where(fin, y, y[fin].min() if fin.any() else 0.0)
    except Exception:
        return int(np.random.default_rng(seed).integers(m))
    try:
        xi = _target_offset(_stall_count(y))
        if not np.isfinite(xi):
            xi = 0.0
    except Exception:
        xi = 0.0
    try:
        i = _gp_ei(Xo, y, Xp, np.random.default_rng(seed), xi)
        if _valid(i, m):
            return i
    except Exception:
        pass
    try:
        i = _nn(Xo, y, Xp, np.random.default_rng(seed))
        if _valid(i, m):
            return i
    except Exception:
        pass
    return int(rng.integers(m))
