"""Generation 4 search policy: GP + expected improvement, with a stall-triggered explorer.

History of this line of work
  G1 (promoted): Gaussian-process surrogate + expected improvement (EI) replaced the
     nearest-neighbour greedy rule. Dev mean 0.9367.
  G2 (rejected, dev 0.9467): stopped crediting noise as attainable improvement.
  G3 (rejected, dev 0.9589): made squashed feature columns visible to the surrogate.
  Both rejected attempts fixed one cause inferred from one or two traces. Both raised the dev
  mean and neither beat G1 on held-out tasks.

What G4 changes (one mechanism; everything else is G1 unchanged)
  Symptom: the incumbent stops improving. About 60% of G1's dev loss is "final gap" on tasks
  that stall; the traces show runs of picks returning an already-seen value or sitting in one
  cluster. Instead of guessing the cause, the policy reacts to the symptom it can observe:
    stall = number of most recent consecutive trials that did not raise the best score
            (rows of X_observed are assumed to be in evaluation order, warm start first).
    If stall >= STALL_MIN and (stall - STALL_MIN) is even, the decision is exploratory:
      among pending rows whose posterior mean is in the top half, take the row farthest
      from every tried row. Distance is measured on per-column mid-ranks, so it does not
      inherit the surrogate's fitted length-scales and skewed columns still count.
    Otherwise the decision is G1's EI pick, with the same random-number call order, so it is
    identical to G1 on identical inputs.
  An improvement resets the stall count, which gives EI STALL_MIN trials to exploit a discovery.
  Best-so-far cannot decrease, so an exploratory pick costs at most delayed exploitation.

Prediction recorded for the next revision to check
  Dev incumbents after trials 1 and 3 identical to G1 on every task (first exploratory pick is
  trial 5). Dev mean >= 0.945, gain from the stalled tasks; no task at >= 0.985 loses more
  than 0.005. If a task where G1 found a late jump by itself gets clearly worse, the
  alternation is delaying EI and should be removed.

What each decision does
  1. Robust target transform (median centre, lower tail compressed with log1p, standardized).
  2. Matern-5/2 GP, constant GLS mean, noise-to-signal ratio, signal variance integrated out.
  3. Penalized marginal likelihood: isotropic grid, then coordinate-wise ARD refinement.
  4. EI over the best observed value on up to MAX_CAND pending rows (chunked).
  5. Stalled and on an exploratory turn: gated rank-space farthest-point pick (see above).
  6. All observed scores equal: pending row farthest from every tried row (unchanged from G1).
  7. Any failure falls back to nearest-neighbour greedy, then to a random valid index.

Constants (reasoned, not tuned on the development tasks; nothing here was run, so none of them
has been validated empirically):
  ELL_CENTER = 0.6, ELL_PRIOR_SD = 1.5, ISO_MULTS, ETAS, NU0 = 1, ARD_MIN_OBS = 8: as in G1.
  N_INIT = 5         warm-start size fixed by the evaluation rules.
  STALL_MIN = 4      four straight misses (16% of the budget) before any exploratory pick, so
                     the first four trials are always G1's.
  alternation        EI keeps every second stalled decision, so the explorer can at most
                     double the wait for an improvement EI would have found by itself.
  top-half gate      the gate can never remove more than half of the pool; regions far from
                     data revert to the prior mean, which sits mid-pack, so they stay reachable.
  RANK_MAX_CELLS     cap on (rows x columns) for the per-column sort; above it raw coordinates
                     are used, to keep the decision well under the CPU limit.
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

N_INIT = 5
STALL_MIN = 4
RANK_MAX_CELLS = 1500000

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


def _midrank_cols(A):
    """Per-column mid-ranks in (0, 1]; equal values share one rank. A is (n, d), n >= 2."""
    n, d = A.shape
    R = np.empty((n, d), dtype=float)
    half = 0.5 / n
    for j in range(d):
        a = A[:, j]
        o = np.argsort(a, kind="stable")
        sa = a[o]
        new = np.empty(n, dtype=bool)
        new[0] = True
        new[1:] = sa[1:] != sa[:-1]
        starts = np.flatnonzero(new)
        ends = np.empty(starts.shape[0], dtype=float)
        ends[:-1] = starts[1:]
        ends[-1] = n
        mid = (starts + ends) * half
        gid = np.cumsum(new) - 1
        r = np.empty(n, dtype=float)
        r[o] = mid[gid]
        R[:, j] = r
    return R


def _explore_pick(Xo, Xc, mean_c, u):
    """Farthest untried row (rank-space distance) among rows with top-half posterior mean.

    Returns an index into Xc, or None if no candidate is distinct from the tried rows.
    """
    k = Xo.shape[0]
    mc, d = Xc.shape
    if (k + mc) * d <= RANK_MAX_CELLS:
        R = _midrank_cols(np.vstack([Xo, Xc]))
        Ro = R[:k]
        Rc = R[k:]
    else:
        Ro = Xo
        Rc = Xc
    mu_c = np.nan_to_num(mean_c, nan=-1e300, posinf=1e300, neginf=-1e300)
    gate = mu_c >= float(np.median(mu_c))
    if not gate.any():
        gate = np.ones(mc, dtype=bool)
    nov = np.empty(mc, dtype=float)
    for s in range(0, mc, CHUNK):
        nov[s:s + CHUNK] = _sqdist(Rc[s:s + CHUNK], Ro).min(1)
    nov = np.nan_to_num(nov, nan=0.0, posinf=0.0, neginf=0.0)
    nov = np.where(gate, nov, -1.0)
    top = float(nov.max())
    if not (top > 1e-12):
        return None
    return int(np.argmax(nov * (1.0 + 1e-9 * u)))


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

    # stall detector: trials since the incumbent last improved (rows in evaluation order)
    i_star = int(np.argmax(y))
    stall = (k - 1) - max(i_star, N_INIT - 1)
    explore = (stall >= STALL_MIN) and ((stall - STALL_MIN) % 2 == 0)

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
    ei = np.empty(mc, dtype=float)
    zz = np.empty(mc, dtype=float)
    mean_all = np.empty(mc, dtype=float)
    for s in range(0, mc, CHUNK):
        Xs = Xc[s:s + CHUNK] * sw
        Ks = _matern52(_sqdist(Xs, Xo_s))
        mean = mu + Ks @ wv
        V = Ks @ LinvT
        var = 1.0 + eta - (V * V).sum(1)
        sd = np.sqrt(sigma2 * np.maximum(var, 1e-10))
        z = (mean - fbest) / sd
        pdf = _INV_SQRT_2PI * np.exp(-0.5 * z * z)
        ei[s:s + CHUNK] = sd * (z * _norm_cdf(z) + pdf)
        zz[s:s + CHUNK] = z
        mean_all[s:s + CHUNK] = mean

    u = rng.random(mc)
    ei = np.nan_to_num(ei, nan=0.0, posinf=0.0, neginf=0.0)
    ei_max = float(ei.max())
    if ei_max > 0.0:
        score = ei * (1.0 + 1e-9 * u)
    else:
        # expected improvement underflowed everywhere: rank by standardized gap instead
        score = np.nan_to_num(zz, nan=-1e300, posinf=1e300, neginf=-1e300) + 1e-9 * u
    pick = int(np.argmax(score))

    # stalled, and it is the explorer's turn: try something unlike everything tried so far
    if explore:
        try:
            alt = _explore_pick(Xo, Xc, mean_all, u)
        except Exception:
            alt = None
        if alt is not None and 0 <= int(alt) < mc:
            pick = int(alt)
    return _out(pick)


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
