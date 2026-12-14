"""Generation 5 candidate (base: promoted generation 1): GP surrogate + improvement-capped EI.

History.
  G1 (promoted): replaced the nearest-neighbour greedy rule with a Gaussian-process surrogate and
      expected improvement (EI). G1 recorded no checkable prediction.
  G2, G3, G4 (rejected): noise-discounted improvement, per-column input warping, stall-triggered
      exploration. Each was read from the same few lowest-scoring dev traces, each raised the dev
      mean, none beat G1 on held-out tasks. None of that code is in this file.

This revision: one change, in the acquisition only.
  Failure targeted: boundary over-exploration. Plain EI credits an unbounded Gaussian improvement.
  Scores are bounded above and good configurations pile up near the ceiling, so a point far from
  all data (prior mean, full prior variance) is over-valued against a point near the incumbent.
  In the traces this shows as picks with coordinates at 0.00 / 1.00 that score badly, in early and
  late trials alike.
  Change: the improvement credited to a candidate is capped at c:
      E[min(max(f - best, 0), c)] = EI(best) - EI(best + c)
  A large c recovers EI; a small c tends to c * probability of improvement. The surrogate, the
  target transform, the hyperparameter search and the fallback chain are unchanged from G1.
  Prediction recorded with this revision: the mean over dev tasks of the incumbent after trial 5
  rises (was 0.923), boundary picks in the many-configuration 8-feature trace fall to at most 5
  of 25 (was 10), the dev mean is at least 0.940 with gains spread over tasks with d >= 6, and
  the 9-feature tied-score task is unchanged. Falsified if either 2-feature task that needed a
  far jump loses more than 0.03, or if the incumbent after trial 5 falls.

What happens on each decision:
  1. Robust target transform: centre at the median, scale by the standard deviation, compress
     only the lower tail with log1p, then standardize.
  2. Matern-5/2 Gaussian process with a constant (generalized-least-squares) mean, a
     noise-to-signal ratio, and the signal variance integrated out under a weak
     inverse-gamma prior.
  3. Hyperparameters by penalized marginal likelihood: a small isotropic grid, then a few
     rounds of per-dimension halving/doubling of length-scales (ARD) on the k x k matrix only.
  4. Improvement-capped EI on up to MAX_CAND pending rows, in chunks (linear in pending rows).
  5. If all observed scores are equal: pick the pending row farthest from every tried row.
  6. Any numerical failure falls back to the nearest-neighbour rule, then to a random valid
     index, so an episode is never ended by an exception.

Constants (reasoned, not tuned on the development tasks; written without running any code, so
none of them has been validated empirically):
  CAP_FRAC = 0.5     cap = half the gap between the best and the median transformed score. For
                     the best of 5 random draws under a uniform upper tail, the best sits at the
                     5/6 quantile, the median at 1/2, the ceiling at 1: headroom / gap = 1/2.
                     Later rows are not random draws; exploitation raises the median, so the cap
                     shrinks as evidence concentrates near the top.
  CAP_NOISE = 1.0    the cap is never below one noise standard deviation; below that the
                     acquisition would only reward redrawing noise beside the incumbent.
  CAP_MIN = 0.1      absolute floor in standardized units; equals the noise standard deviation at
                     the prior-centre noise ratio (sqrt(1e-2)).
  TIE_W = 1e-3       weight of uncapped EI, used only to order candidates whose capped value
                     saturates at the cap.
  EI_TINY = 1e-14    below this the acquisition is rounding noise; rank by standardized gap.
  ELL_CENTER = 0.6   prior centre of each length-scale is 0.6*sqrt(d). Two random points in
                     [0,1]^d are about sqrt(d/6) = 0.41*sqrt(d) apart, so the prior correlation
                     at a typical distance is about 0.7.
  ELL_PRIOR_SD = 1.5 log-normal width per dimension; a 2x change costs about 0.1 nat.
  ISO_MULTS          isotropic grid, 1/8x to 4x of the centre in factors of 2.
  ETAS               noise-to-signal grid, decades 1e-4 .. 1e-1; weak prior centred on 1e-2.
  NU0 = 1            one pseudo-observation of unit variance (targets are standardized).
  ARD_MIN_OBS = 8    below this, per-dimension length-scales are not identifiable.
"""
import math

import numpy as np

try:
    from scipy.special import ndtr as _ndtr
except Exception:  # pragma: no cover - SciPy is expected, but never depend on it
    _ndtr = None

CAP_FRAC = 0.5
CAP_NOISE = 1.0
CAP_MIN = 0.1
TIE_W = 1e-3
EI_TINY = 1e-14

ELL_CENTER = 0.6
ELL_PRIOR_SD = 1.5
ISO_MULTS = (0.125, 0.25, 0.5, 1.0, 2.0, 4.0)
ETAS = (1e-4, 1e-3, 1e-2, 1e-1)
ETA_MIN = 1e-4
ETA_MAX = 1.0
ETA_CENTER = 1e-2
ETA_PRIOR_SD = 1.5 * math.log(10.0)
NU0 = 1.0
ARD_MIN_OBS = 8
ARD_MAX_DIM = 120
MAX_LOG_MULT = math.log(16.0)
JITTER = 1e-8
CHUNK = 8192
MAX_CAND = 50000

_SQRT5 = math.sqrt(5.0)
_LOG2 = math.log(2.0)
_INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)
_INV_SQRT2 = 1.0 / math.sqrt(2.0)


def _norm_cdf(z):
    if _ndtr is not None:
        return _ndtr(z)
    return np.array([0.5 * math.erfc(-v * _INV_SQRT2) for v in z.tolist()], dtype=float)


def _ei_unit(z):
    """Expected improvement of a unit-variance normal: z*Phi(z) + phi(z)."""
    return z * _norm_cdf(z) + _INV_SQRT_2PI * np.exp(-0.5 * z * z)


def _matern52(S):
    a = _SQRT5 * np.sqrt(np.maximum(S, 0.0))
    return (1.0 + a + a * a / 3.0) * np.exp(-a)


def _sqdist(A, B):
    d2 = (A * A).sum(1)[:, None] + (B * B).sum(1)[None, :] - 2.0 * (A @ B.T)
    return np.maximum(d2, 0.0)


def _eta_pen(eta):
    t = math.log(eta) - math.log(ETA_CENTER)
    return t * t / (2.0 * ETA_PRIOR_SD * ETA_PRIOR_SD)


def _transform(y):
    """Median-centred, lower-tail-compressed, standardized targets (y is not constant)."""
    med = float(np.median(y))
    sd = float(y.std())
    u = (y - med) / sd
    neg = u < 0.0
    u = np.where(neg, -np.log1p(np.where(neg, -u, 0.0)), u)
    s2 = float(u.std())
    if not (s2 > 0.0) or not math.isfinite(s2):
        raise ValueError("degenerate targets")
    return (u - float(u.mean())) / s2


def _fit(S, eta, yz, full=False):
    """Negative log marginal likelihood (signal variance integrated out, GLS mean)."""
    k = yz.shape[0]
    R = _matern52(S)
    R.flat[::k + 1] += eta + JITTER
    try:
        L = np.linalg.cholesky(R)
    except np.linalg.LinAlgError:
        return None
    B = np.empty((k, 2), dtype=float)
    B[:, 0] = yz
    B[:, 1] = 1.0
    try:
        A = np.linalg.solve(L, B)
    except np.linalg.LinAlgError:
        return None
    ay = A[:, 0]
    a1 = A[:, 1]
    den = float(a1 @ a1)
    if not (den > 0.0) or not math.isfinite(den):
        return None
    mu = float(a1 @ ay) / den
    res = ay - mu * a1
    sq = float(res @ res)
    dg = np.diag(L)
    if not np.all(dg > 0.0):
        return None
    val = 0.5 * (k + NU0) * math.log(NU0 + sq) + float(np.log(dg).sum())
    if not math.isfinite(val):
        return None
    if full:
        return val, L, mu, res, sq
    return val


def _maximin(Xo, Xc, rng):
    mc = Xc.shape[0]
    out = np.empty(mc, dtype=float)
    for s in range(0, mc, CHUNK):
        out[s:s + CHUNK] = _sqdist(Xc[s:s + CHUNK], Xo).min(1)
    out = out + 1e-9 * (float(out.max()) + 1e-12) * rng.random(mc)
    return int(np.argmax(out))


def _nn_greedy(X_observed, y_observed, Xp, rng):
    """Generation-0 rule, used only as a fallback."""
    Xo = np.nan_to_num(np.asarray(X_observed, dtype=float))
    y = np.nan_to_num(np.asarray(y_observed, dtype=float).ravel(), nan=-1e300, neginf=-1e300)
    m = Xp.shape[0]
    pred = np.empty(m, dtype=float)
    for s in range(0, m, CHUNK):
        d = _sqdist(np.nan_to_num(Xp[s:s + CHUNK]), Xo)
        pred[s:s + CHUNK] = y[np.argmin(d, axis=1)]
    pred = pred + 1e-12 * rng.random(m)
    return int(np.argmax(pred))


def _core(X_observed, y_observed, Xp, rng):
    m = Xp.shape[0]
    y = np.asarray(y_observed, dtype=float).ravel()
    k = y.shape[0]
    Xo = np.asarray(X_observed, dtype=float).reshape(k, -1)

    fin = np.isfinite(y)
    if not fin.any():
        return int(rng.integers(m))
    if not fin.all():
        y = np.where(fin, y, float(y[fin].min()))

    if m > MAX_CAND:
        cand = np.sort(rng.choice(m, size=MAX_CAND, replace=False))
        Xc = Xp[cand]
    else:
        cand = None
        Xc = Xp
    Xo = np.nan_to_num(Xo, nan=0.5, posinf=1.0, neginf=0.0)
    Xc = np.nan_to_num(Xc, nan=0.5, posinf=1.0, neginf=0.0)
    mc = Xc.shape[0]

    # drop columns that never vary on this task
    lo = np.minimum(Xo.min(0), Xc.min(0))
    hi = np.maximum(Xo.max(0), Xc.max(0))
    act = (hi - lo) > 1e-12
    if not act.any():
        return int(rng.integers(m))
    Xo = Xo[:, act]
    Xc = Xc[:, act]
    d = Xo.shape[1]

    def _out(pick):
        pick = int(pick)
        return int(cand[pick]) if cand is not None else pick

    # no information in the scores yet: go where nothing has been tried
    y_max = float(y.max())
    y_rng = y_max - float(y.min())
    if not (y_rng > 1e-12 * max(1.0, abs(y_max))):
        return _out(_maximin(Xo, Xc, rng))

    yz = _transform(y)

    # per-dimension squared differences among observed rows: (d, k, k)
    XT = Xo.T
    D2 = (XT[:, :, None] - XT[:, None, :]) ** 2
    S_iso = D2.sum(0)
    c = ELL_CENTER * math.sqrt(d)
    inv2s = 1.0 / (2.0 * ELL_PRIOR_SD * ELL_PRIOR_SD)

    # stage 1: isotropic grid
    best = None
    for mult in ISO_MULTS:
        ell = c * mult
        lm = math.log(mult)
        pen_l = d * lm * lm * inv2s
        S_try = S_iso / (ell * ell)
        for eta in ETAS:
            r = _fit(S_try, eta, yz)
            if r is None:
                continue
            v = r + pen_l + _eta_pen(eta)
            if best is None or v < best[0]:
                best = (v, mult, eta)
    if best is None:
        raise ValueError("no valid surrogate")
    cur, mult, eta = best
    logm = np.full(d, math.log(mult))
    w = np.full(d, 1.0 / (c * mult) ** 2)
    S = S_iso * float(w[0])

    # stage 2: coordinate-wise length-scale refinement (ARD), k x k work only
    if k >= ARD_MIN_OBS and 2 <= d <= ARD_MAX_DIM:
        varies = D2.reshape(d, -1).max(1) > 0.0
        rounds = 3 if d <= 40 else 1
        pen_sum = float((logm * logm).sum())
        c2 = c * c
        for _ in range(rounds):
            improved = False
            for j in range(d):
                if not varies[j]:
                    continue
                Dj = D2[j]
                old = float(logm[j])
                wj = float(w[j])
                step_best = None
                for step in (-_LOG2, _LOG2):
                    nl = old + step
                    if abs(nl) > MAX_LOG_MULT + 1e-9:
                        continue
                    wn = math.exp(-2.0 * nl) / c2
                    S_try = S + (wn - wj) * Dj
                    r = _fit(S_try, eta, yz)
                    if r is None:
                        continue
                    ps = pen_sum - old * old + nl * nl
                    v = r + ps * inv2s + _eta_pen(eta)
                    if v < cur - 1e-6 and (step_best is None or v < step_best[0]):
                        step_best = (v, nl, wn, S_try, ps)
                if step_best is not None:
                    cur, nl, wn, S, pen_sum = step_best
                    logm[j] = nl
                    w[j] = wn
                    improved = True
            eta_best = None
            for e2 in (eta * 10.0, eta / 10.0):
                if e2 < ETA_MIN * 0.999 or e2 > ETA_MAX * 1.001:
                    continue
                r = _fit(S, e2, yz)
                if r is None:
                    continue
                v = r + pen_sum * inv2s + _eta_pen(e2)
                if v < cur - 1e-6 and (eta_best is None or v < eta_best[0]):
                    eta_best = (v, e2)
            if eta_best is not None:
                cur, eta = eta_best
                improved = True
            if not improved:
                break

    full = _fit(S, eta, yz, full=True)
    if full is None:
        raise ValueError("final fit failed")
    _, L, mu, res, sq = full
    sigma2 = (NU0 + sq) / (NU0 + k)
    Linv = np.linalg.solve(L, np.eye(k))
    LinvT = np.ascontiguousarray(Linv.T)
    wv = LinvT @ res                      # R^{-1} (y - mu)

    sw = np.sqrt(np.maximum(w, 0.0))
    Xo_s = Xo * sw
    fbest = float(yz.max())

    # cap on the improvement credited to any one candidate (standardized target units)
    gap = fbest - float(np.median(yz))
    noise_sd = math.sqrt(max(sigma2 * eta, 0.0))
    cap = max(CAP_FRAC * gap, CAP_NOISE * noise_sd, CAP_MIN)
    if not math.isfinite(cap) or not (cap > 0.0):
        cap = CAP_MIN

    bei = np.empty(mc, dtype=float)       # capped expected improvement
    pei = np.empty(mc, dtype=float)       # plain expected improvement (tie-break only)
    zz = np.empty(mc, dtype=float)
    for s in range(0, mc, CHUNK):
        Xs = Xc[s:s + CHUNK] * sw
        Ks = _matern52(_sqdist(Xs, Xo_s))
        mean = mu + Ks @ wv
        V = Ks @ LinvT
        var = 1.0 + eta - (V * V).sum(1)
        sd = np.sqrt(sigma2 * np.maximum(var, 1e-10))
        z = (mean - fbest) / sd
        e1 = sd * _ei_unit(z)
        e2 = sd * _ei_unit(z - cap / sd)
        pei[s:s + CHUNK] = e1
        bei[s:s + CHUNK] = e1 - e2
        zz[s:s + CHUNK] = z

    u = rng.random(mc)
    bei = np.maximum(np.nan_to_num(bei, nan=0.0, posinf=0.0, neginf=0.0), 0.0)
    pei = np.maximum(np.nan_to_num(pei, nan=0.0, posinf=0.0, neginf=0.0), 0.0)
    acq = bei + TIE_W * pei
    acq_max = float(acq.max())
    if acq_max > EI_TINY:
        score = acq * (1.0 + 1e-9 * u)
    else:
        # the acquisition underflowed everywhere: rank by standardized gap instead
        score = np.nan_to_num(zz, nan=-1e300, posinf=1e300, neginf=-1e300) + 1e-9 * u
    return _out(np.argmax(score))


def suggest(X_observed, y_observed, X_pending, seed):
    rng = np.random.default_rng(seed)
    Xp = np.asarray(X_pending, dtype=float)
    if Xp.ndim != 2:
        Xp = Xp.reshape(len(Xp), -1)
    m = Xp.shape[0]
    if m <= 1:
        return 0
    fallback = int(rng.integers(m))
    try:
        idx = int(_core(X_observed, y_observed, Xp, rng))
        if 0 <= idx < m:
            return idx
    except Exception:
        pass
    try:
        idx = int(_nn_greedy(X_observed, y_observed, Xp, np.random.default_rng(seed)))
        if 0 <= idx < m:
            return idx
    except Exception:
        pass
    return fallback
