"""Generation 2 search policy: Gaussian-process surrogate + expected improvement, with
noise credit that decays while the search is stalled.

Base (generation 1, promoted, kept verbatim apart from the one change below):
  1. Robust target transform: centre at the median, scale by the standard deviation, compress
     only the lower tail with log1p, then standardize.
  2. Matern-5/2 Gaussian process with a constant (generalized-least-squares) mean, a
     noise-to-signal ratio eta, and the signal variance integrated out under a weak
     inverse-gamma prior.
  3. Hyperparameters by penalized marginal likelihood: a small isotropic grid, then a few
     rounds of per-dimension halving/doubling of length-scales (ARD) on the k x k matrix only.
  4. Expected improvement over the best observed value on up to MAX_CAND pending rows,
     computed in chunks (cost linear in pending rows).
  5. If all observed scores are equal: pick the pending row farthest from every tried row.
  6. Any numerical failure falls back to the nearest-neighbour rule, then to a random valid
     index, so an episode is never ended by an exception.

Generation 2 change (the only one):
  Failure seen: late stalls. The surrogate explains scatter inside a well-sampled cluster as
  noise, and generation 1 added that noise to the predictive variance used by expected
  improvement (1 + eta - ...). A cluster sitting slightly below the incumbent therefore kept
  a floor of "improvement" however often it was sampled, and the policy kept re-sampling it
  (many picks returning a value already seen, near-duplicate picks) instead of moving on.
  Fix: the noise term in the acquisition variance is multiplied by
      rho = STALL_DECAY ** s,
  where s is the number of consecutive trials since a strictly better score was last found
  (ties count as no improvement; the N_INIT warm-start rows do not count). With s = 0 the
  acquisition is exactly generation 1, so the first decision and any run that keeps improving
  are unchanged. As s grows the acquisition becomes expected improvement of the noise-free
  surface over the best observed score, which collapses inside a saturated cluster and moves
  the search to uncertain regions. A new best resets s.
  Rejected alternative: using the best posterior mean as the incumbent. Hand arithmetic
  showed it makes a saturated cluster more attractive (z near 0 there), not less.

  Prediction recorded with this change: first-decision results identical to generation 1;
  fewer repeated-value picks and a higher score on the stalled noisy tasks; tasks already
  near the ceiling lose at most about 0.01.
  Revert: set STALL_DECAY = 1.0 (restores generation 1 exactly).
  Assumption not guaranteed by the interface: rows of X_observed / y_observed are in
  evaluation order with the warm-start rows first. If false, s is arbitrary in [0, k - 5]
  and the policy is still a valid expected-improvement rule.
  Left open: stalls on tie plateaus where the fitted noise is negligible (this change does
  nothing there); small late refinements near the ceiling may be given up.

Constants (reasoned, not tuned on the development tasks; written without running any code,
so none has been validated empirically):
  ELL_CENTER = 0.6   prior centre of each length-scale is 0.6*sqrt(d). Two random points in
                     [0,1]^d are about sqrt(d/6) = 0.41*sqrt(d) apart, so the prior correlation
                     at a typical distance is about 0.7: smooth, but not flat.
  ELL_PRIOR_SD = 1.5 log-normal width per dimension; a 2x change costs about 0.1 nat.
  ISO_MULTS          isotropic grid, 1/8x to 4x of the centre in factors of 2.
  ETAS               noise-to-signal grid, decades 1e-4 .. 1e-1; weak prior centred on 1e-2.
  NU0 = 1            one pseudo-observation of unit variance (targets are standardized).
  ARD_MIN_OBS = 8    below this, per-dimension length-scales are not identifiable.
  STALL_DECAY = 0.5  noise credit halves per dry trial, so it is below 5% after 5 dry trials
                     (one fifth of the 25-trial budget): at most about that many trials are
                     spent on a saturated cluster before the search moves on.
  N_INIT = 5         warm-start rows given by the episode definition.
"""
import math

import numpy as np

try:
    from scipy.special import ndtr as _ndtr
except Exception:  # pragma: no cover - SciPy is expected, but never depend on it
    _ndtr = None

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
STALL_DECAY = 0.5
N_INIT = 5

_SQRT5 = math.sqrt(5.0)
_LOG2 = math.log(2.0)
_INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)
_INV_SQRT2 = 1.0 / math.sqrt(2.0)


def _norm_cdf(z):
    if _ndtr is not None:
        return _ndtr(z)
    return np.array([0.5 * math.erfc(-v * _INV_SQRT2) for v in z.tolist()], dtype=float)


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


def _noise_credit(y):
    """Fraction of the fitted noise credited as attainable improvement.

    1.0 right after a strictly new best (or at the first decision); halves with every
    consecutive trial that did not improve on the incumbent. Assumes rows are in evaluation
    order with the N_INIT warm-start rows first.
    """
    k = int(y.shape[0])
    i_best = int(np.argmax(y))            # first occurrence: ties are not improvements
    stall = k - 1 - max(i_best, N_INIT - 1)
    if stall <= 0:
        return 1.0
    return float(STALL_DECAY) ** min(stall, 60)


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

    # generation 2: how much of the fitted noise still counts as attainable improvement
    rho = _noise_credit(y)
    if not (0.0 <= rho <= 1.0):
        rho = 1.0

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
    noise_var = eta * rho                 # rho == 1.0 reproduces generation 1 exactly
    ei = np.empty(mc, dtype=float)
    zz = np.empty(mc, dtype=float)
    for s in range(0, mc, CHUNK):
        Xs = Xc[s:s + CHUNK] * sw
        Ks = _matern52(_sqdist(Xs, Xo_s))
        mean = mu + Ks @ wv
        V = Ks @ LinvT
        var = 1.0 + noise_var - (V * V).sum(1)
        sd = np.sqrt(sigma2 * np.maximum(var, 1e-10))
        z = (mean - fbest) / sd
        pdf = _INV_SQRT_2PI * np.exp(-0.5 * z * z)
        ei[s:s + CHUNK] = sd * (z * _norm_cdf(z) + pdf)
        zz[s:s + CHUNK] = z

    u = rng.random(mc)
    ei = np.nan_to_num(ei, nan=0.0, posinf=0.0, neginf=0.0)
    ei_max = float(ei.max())
    if ei_max > 0.0:
        score = ei * (1.0 + 1e-9 * u)
    else:
        # expected improvement underflowed everywhere: rank by standardized gap instead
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
