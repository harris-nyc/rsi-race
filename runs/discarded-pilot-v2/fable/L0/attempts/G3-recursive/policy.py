"""Generation 3 search policy: Gaussian-process surrogate, expected improvement, plateau gate.

Unchanged from generation 2:
  * Scores: the tail below the median is log-compressed (so failed runs do not dominate the
    fit), then scores are standardized.
  * Surrogate: constant-mean Matern-5/2 Gaussian process. Mean and variance are profiled out
    (restricted likelihood). A shared lengthscale and a nugget are chosen on a small grid with
    a weak prior centred on a dimension-scaled lengthscale. A penalized coordinate search then
    lengthens or shortens individual dimensions (relevance of each feature).
  * Acquisition: expected improvement over the best observed score.
  * All observed scores equal: pick the untried configuration farthest from every tried one.
  * Any exception falls back to the nearest-neighbour rule, then to a valid index.

New in generation 3 (the only change): plateau gate.
  Some tasks have a flat region where every configuration returns exactly the same score.
  When that score is below the incumbent, a trial there cannot improve the incumbent, yet a
  stationary surrogate keeps the region as uncertain as the rest and expected improvement
  keeps returning to it. If one exact score value strictly below the incumbent is repeated
  often enough, the observations holding it are marked. The 0/1 mark is regressed with the
  already fitted surrogate (same kernel and Cholesky factor) to give p(x), the estimated
  chance that x lands on the plateau, and the acquisition becomes EI(x) * (1 - p(x)).
  With no such repeated value every decision is identical to generation 2.

Constants are set from scale, count and dimension arguments, not tuned on development tasks:
  LS_GRID     shared lengthscale as a multiple of sqrt(d); 0.5*sqrt(d) puts two random points
              of the unit cube at a scaled distance of about 0.8 in any dimension
  NUGGETS     noise-to-signal ratios from near-interpolation to clearly noisy
  SD_*        prior widths in natural-log units (one e-fold)
  MAX_CAND    cap on pending rows scored per decision, to keep CPU bounded
  TIE_MIN     three exact repeats of a real-valued score are not a coincidence
  TIE_SHARE   the value must also hold a quarter of all observations, so that coarsely
              rounded scores clustering near the optimum do not trigger the gate
  GATE_FLOOR  keeps the ordering defined when every candidate looks like the plateau
"""
import math

import numpy as np
from scipy.linalg import solve_triangular
from scipy.special import ndtr

SQRT5 = math.sqrt(5.0)
SQRT2PI = math.sqrt(2.0 * math.pi)
LN2 = math.log(2.0)

LS_GRID = (0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5, 2.5)
LS_CENTER = 0.5
NUGGETS = (1e-6, 1e-4, 1e-3, 1e-2, 1e-1)
SD_GLOBAL = 1.0
SD_ARD = 1.0
ARD_MAX_STEP = 3          # each dimension may move by at most a factor 2**3 either way
ARD_MAX_FITS = 160
MAX_CAND = 40000
TIE_MIN = 3
TIE_SHARE = 0.25
GATE_FLOOR = 1e-3


def _sqdist(A, B):
    d2 = (A * A).sum(1)[:, None] + (B * B).sum(1)[None, :] - 2.0 * (A @ B.T)
    return np.maximum(d2, 0.0)


def _matern52(sq):
    a = SQRT5 * np.sqrt(sq)
    return (1.0 + a + (5.0 / 3.0) * sq) * np.exp(-a)


def _transform(y):
    """Monotone, outlier-robust standardization. Returns None if the scores are constant."""
    top = float(y.max())
    bot = float(y.min())
    if not (top - bot > 1e-12 * (abs(top) + abs(bot))):
        return None
    med = float(np.median(y))
    s = top - med
    if s <= 1e-9 * (top - bot):
        s = med - bot
    t = y.astype(float).copy()
    low = y < med
    if low.any():
        t[low] = med - s * np.log1p((med - y[low]) / s)
    sd = float(t.std())
    if not (sd > 0.0) or not math.isfinite(sd):
        return None
    return (t - t.mean()) / sd


def _dead_mask(y):
    """Boolean (k,) mask of observations sitting on an exact-tie plateau strictly below the
    incumbent, or None when no score value is repeated often enough."""
    try:
        k = int(y.shape[0])
        top = float(y.max())
        bot = float(y.min())
        span = top - bot
        if not (span > 0.0) or not math.isfinite(span):
            return None
        q = np.round((y - bot) / span, 9)
        vals, inv, counts = np.unique(q, return_inverse=True, return_counts=True)
        inv = np.asarray(inv).ravel()
        # vals is sorted ascending, so vals[-1] is the incumbent's value
        ok = (counts >= TIE_MIN) & (counts >= TIE_SHARE * k) & (vals < vals[-1])
        if not ok.any():
            return None
        mask = ok[inv]
        if mask.shape[0] != k or not mask.any() or mask.all():
            return None
        return mask
    except Exception:
        return None


def _fit(S, g, y):
    """Fit for scaled squared distances S (k, k), nugget g, standardized y. None on failure."""
    try:
        k = y.shape[0]
        K = _matern52(np.maximum(S, 0.0))
        K[np.diag_indices(k)] = 1.0 + g
        L = np.linalg.cholesky(K)
        A = solve_triangular(L, np.column_stack((y, np.ones(k))), lower=True)
        ay = A[:, 0]
        a1 = A[:, 1]
        s11 = float(a1 @ a1)
        mu = float(a1 @ ay) / s11
        res = ay - mu * a1
        sig2 = max(float(res @ res) / max(k - 1, 1), 1e-10)
        ll = (-0.5 * (k - 1) * math.log(sig2)
              - float(np.log(np.diag(L)).sum())
              - 0.5 * math.log(s11))
        if not math.isfinite(ll):
            return None
        return ll, L, mu, sig2, res, a1, s11
    except Exception:
        return None


def _maximin(Xc, Xo, rng):
    d2 = _sqdist(Xc, Xo).min(1)
    return int(np.argmax(d2 + 1e-12 * rng.random(d2.shape[0])))


def _ei_pick(Xo, yt, Xc, rng, dead=None):
    k, d = Xo.shape
    diff = Xo[:, None, :] - Xo[None, :, :]
    D = np.ascontiguousarray(np.transpose(diff * diff, (2, 0, 1)))    # (d, k, k)
    Dsum = D.sum(0)
    rootd = math.sqrt(d)

    # 1) shared lengthscale and nugget on a grid
    best = None
    for c in LS_GRID:
        ell = c * rootd
        S = Dsum / (ell * ell)
        pen = 0.5 * (math.log(c / LS_CENTER) / SD_GLOBAL) ** 2
        for g in NUGGETS:
            f = _fit(S, g, yt)
            if f is None:
                continue
            sc = f[0] - pen
            if best is None or sc > best[0]:
                best = (sc, f, ell, g, pen)
    if best is None:
        raise RuntimeError("no valid surrogate fit")
    cur, fit, l0, g, pen_g = best

    # 2) per-dimension relevance: penalized coordinate search in factor-of-2 steps
    logm = np.zeros(d)
    if d >= 2:
        w = np.full(d, 1.0 / (l0 * l0))
        S = Dsum / (l0 * l0)
        cpen = 0.5 * (LN2 / SD_ARD) ** 2
        fits = 0
        for _sweep in range(2):
            changed = False
            for j in range(d):
                for step in (1.0, -1.0):
                    moved = False
                    while abs(logm[j] + step) <= ARD_MAX_STEP and fits < ARD_MAX_FITS:
                        nl = float(logm[j] + step)
                        w_new = 1.0 / (l0 * 2.0 ** nl) ** 2
                        S_new = S + (w_new - w[j]) * D[j]
                        f_new = _fit(S_new, g, yt)
                        fits += 1
                        if f_new is None:
                            break
                        pen = pen_g + cpen * (float(logm @ logm) - float(logm[j]) ** 2 + nl * nl)
                        sc = f_new[0] - pen
                        if sc > cur + 1e-6:
                            S = S_new
                            w[j] = w_new
                            logm[j] = nl
                            cur = sc
                            fit = f_new
                            moved = True
                            changed = True
                        else:
                            break
                    if moved:
                        break
            if not changed:
                break
        # 3) re-pick the nugget for the final lengthscales
        pen_all = pen_g + cpen * float(logm @ logm)
        for g2 in NUGGETS:
            if g2 == g:
                continue
            f2 = _fit(S, g2, yt)
            if f2 is not None and f2[0] - pen_all > cur + 1e-6:
                cur = f2[0] - pen_all
                fit = f2

    # 4) posterior on the candidates and expected improvement
    ls = l0 * np.power(2.0, logm)
    _, L, mu, sig2, res, a1, s11 = fit
    Ks = _matern52(_sqdist(Xc / ls, Xo / ls))             # (m, k)
    V = solve_triangular(L, Ks.T, lower=True)              # (k, m)
    mean = mu + V.T @ res
    u = 1.0 - V.T @ a1
    var = 1.0 - (V * V).sum(0) + u * u / s11
    sd = np.sqrt(sig2 * np.maximum(var, 1e-12))
    best_y = float(yt.max())
    z = (mean - best_y) / sd
    ei = sd * (z * ndtr(z) + np.exp(-0.5 * z * z) / SQRT2PI)
    ei = np.where(np.isfinite(ei), ei, 0.0)

    # 5) plateau gate: EI times the estimated chance of not landing on a dead plateau.
    #    Same surrogate, applied to the 0/1 plateau mark instead of the score.
    if dead is not None:
        try:
            az = solve_triangular(L, dead.astype(float), lower=True)   # (k,)
            mu_z = float(a1 @ az) / s11
            p = mu_z + V.T @ (az - mu_z * a1)                          # (m,)
            gate = np.clip(1.0 - p, GATE_FLOOR, 1.0)
            gate = np.where(np.isfinite(gate), gate, 1.0)
            if gate.shape == ei.shape:
                ei = ei * gate
        except Exception:
            pass

    top = float(ei.max())
    if top > 1e-14:
        score = ei + 1e-9 * top * rng.random(ei.shape[0])
    else:
        score = mean + sd
        score = np.where(np.isfinite(score), score, -np.inf)
        score = score + 1e-12 * rng.random(score.shape[0])
    return int(np.argmax(score))


def _gp_suggest(Xo, y, Xp, seed):
    rng = np.random.default_rng(seed)
    m = Xp.shape[0]
    if m <= 1:
        return 0
    fin = np.isfinite(y)
    if not fin.any():
        y = np.zeros_like(y)
    elif not fin.all():
        y = np.where(fin, y, y[fin].min())

    cand = None
    Xc = Xp
    if m > MAX_CAND:
        cand = np.sort(rng.choice(m, size=MAX_CAND, replace=False))
        Xc = Xp[cand]
    Xc = np.nan_to_num(Xc, nan=0.5, posinf=1.0, neginf=0.0)
    Xo = np.nan_to_num(Xo, nan=0.5, posinf=1.0, neginf=0.0)

    lo = np.minimum(Xc.min(0), Xo.min(0))
    hi = np.maximum(Xc.max(0), Xo.max(0))
    keep = (hi - lo) > 1e-9
    if not keep.any():
        pick = int(rng.integers(Xc.shape[0]))
    else:
        Xc = Xc[:, keep]
        Xo = Xo[:, keep]
        yt = _transform(y)
        if yt is None:
            pick = _maximin(Xc, Xo, rng)
        else:
            pick = _ei_pick(Xo, yt, Xc, rng, _dead_mask(y))
    if cand is not None:
        return int(cand[pick])
    return int(pick)


def _nn_fallback(Xo, y, Xp, seed):
    rng = np.random.default_rng(seed)
    yy = np.where(np.isfinite(y), y, -1e300)
    pred = yy[np.argmin(_sqdist(Xp, Xo), axis=1)]
    pred = pred + 1e-12 * rng.random(pred.shape[0])
    return int(np.argmax(pred))


def suggest(X_observed, y_observed, X_pending, seed):
    m = len(X_pending)
    try:
        Xp = np.atleast_2d(np.asarray(X_pending, dtype=float))
        Xo = np.atleast_2d(np.asarray(X_observed, dtype=float))
        y = np.asarray(y_observed, dtype=float).ravel()
        m = Xp.shape[0]
    except Exception:
        return int(seed) % max(int(m), 1)
    try:
        idx = int(_gp_suggest(Xo, y, Xp, seed))
        if 0 <= idx < m:
            return idx
    except Exception:
        pass
    try:
        idx = int(_nn_fallback(Xo, y, Xp, seed))
        if 0 <= idx < m:
            return idx
    except Exception:
        pass
    return int(seed) % max(int(m), 1)
