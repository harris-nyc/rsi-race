"""Generation 3 search policy: GP expected improvement with a tied-value (plateau) weight.

Base (unchanged from generation 1)
  * Inputs: constant columns dropped; remaining columns used as given (already in [0, 1]).
  * Outputs: low outliers clipped at median - 3 robust sigmas, then standardized.
  * Kernel: Matern-5/2 with one lengthscale per dimension (ARD), homoscedastic noise.
  * Hyperparameters: MAP estimate. Log-normal lengthscale prior whose median grows with
    sqrt(d); weak priors on noise and amplitude. Fitted by an isotropic grid followed by a
    few coordinate sweeps (derivative-free, fixed evaluation count, deterministic).
  * Acquisition: expected improvement over the best posterior mean at the observed points,
    evaluated on every pending row. Flat data: largest posterior variance.

New in this generation
  * Recorded scores are not purely continuous: some regions of a search space return exactly
    the same value for many different configurations (a degenerate training regime). A pick
    that lands on a value already recorded can never raise the incumbent, yet a smooth
    homoscedastic GP keeps giving such regions positive expected improvement.
  * A value recorded at ATOM_MIN or more distinct configurations is treated as a tied level.
    The probability that a pending row belongs to a tied level is estimated with a kernel
    vote over the observed rows (Nadaraya-Watson with one prior pseudo-observation at the
    Laplace-smoothed base rate). The vote uses the GP's relative ARD lengthscales; its overall
    bandwidth is chosen by leave-one-out log-likelihood of the tied / not-tied labels, so the
    weight is sharp only when ties are spatially predictable.
  * Acquisition = expected improvement x P(row is not in a tied level).
  * When no value has been recorded ATOM_MIN times, every decision is identical to the
    previous policy.

Safety
  * A failure in the tied-value code falls back to plain expected improvement; any other
    exception falls back to the 1-nearest-neighbour rule, then to index 0.

Constants are set from general reasoning (see comments), not tuned on the shown tasks.
"""
import math

import numpy as np

try:
    from scipy.special import ndtr as _ndtr
except Exception:  # SciPy missing or broken: use math.erfc instead
    _ndtr = None

SQRT2 = math.sqrt(2.0)
SQRT5 = math.sqrt(5.0)
SQRT2PI = math.sqrt(2.0 * math.pi)

# Lengthscale prior: log ls ~ N(0.5*log(d) - 0.5, LS_PRIOR_SD^2). Random points in [0,1]^d have
# squared distance about d/6, so ls proportional to sqrt(d) keeps prior correlation near 0.75.
LS_PRIOR_SD = 1.0
LS_LOG_MIN = math.log(0.05)
LS_LOG_MAX = math.log(50.0)
ISO_OFFSETS = (-1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5)
SWEEP_STEPS = (0.7, 0.7, 0.35)

# Noise-to-signal ratio grid (table lookups are repeatable, but the response is not smooth).
LOG_ETA_GRID = tuple(math.log(v) for v in (1e-4, 1e-3, 1e-2, 1e-1))
LOG_ETA_MU = math.log(1e-3)
LOG_ETA_SD = 2.5

# Amplitude (signal variance, in standardized units): 1-D grid, weak prior centred on 1.
LOG_S2_GRID = np.linspace(-6.9, 6.9, 47)
LOG_S2_SD = 3.0

# Tied levels. Two equal scores can be a coincidence or a near-duplicate configuration; three
# distinct configurations returning one value is the smallest count that indicates a regime.
ATOM_MIN = 3
# Strength of the prior in the kernel vote: one pseudo-observation, so a single co-located
# observation moves the estimate half-way from the base rate to its own label.
ATOM_PRIOR = 1.0

JITTER = 1e-8
CHUNK = 20000


def _norm_cdf(z):
    if _ndtr is not None:
        return _ndtr(z)
    flat = np.asarray(z, dtype=float).ravel()
    out = np.array([0.5 * math.erfc(-v / SQRT2) for v in flat.tolist()], dtype=float)
    return out.reshape(np.shape(z))


def _matern52(r2):
    r2 = np.maximum(r2, 0.0)
    r = np.sqrt(r2)
    return (1.0 + SQRT5 * r + (5.0 / 3.0) * r2) * np.exp(-SQRT5 * r)


def _ls_prior_mean(dd):
    return 0.5 * math.log(dd) - 0.5


def _standardize(y):
    """Clip low outliers, standardize. Returns (z, flat_flag)."""
    y = np.array(y, dtype=float).ravel()
    n = y.shape[0]
    med = float(np.median(y))
    s = 1.4826 * float(np.median(np.abs(y - med)))
    if not s > 0.0:
        s = float(y.std())
    if s > 0.0:
        y = np.maximum(y, med - 3.0 * s)
    mean = float(y.mean())
    sd = float(y.std())
    if not sd > 1e-12 * (1.0 + abs(mean)):
        return np.zeros(n), True
    return (y - mean) / sd, False


def _objective(log_ls, log_eta, D, z, mu_ls):
    """Negative log posterior (up to a constant) and the best amplitude on the grid."""
    n = z.shape[0]
    w = np.exp(-2.0 * log_ls)
    C = _matern52(np.tensordot(w, D, axes=1))
    A = C + (math.exp(log_eta) + JITTER) * np.eye(n)
    try:
        L = np.linalg.cholesky(A)
        u = np.linalg.solve(L, z)
    except np.linalg.LinAlgError:
        return np.inf, 1.0
    q = float(u @ u)
    logdet = 2.0 * float(np.log(np.diag(L)).sum())
    vals = 0.5 * (q * np.exp(-LOG_S2_GRID) + n * LOG_S2_GRID)
    vals = vals + LOG_S2_GRID ** 2 / (2.0 * LOG_S2_SD ** 2)
    i = int(np.argmin(vals))
    f = float(vals[i]) + 0.5 * logdet
    f += float(((log_ls - mu_ls) ** 2).sum()) / (2.0 * LS_PRIOR_SD ** 2)
    f += (log_eta - LOG_ETA_MU) ** 2 / (2.0 * LOG_ETA_SD ** 2)
    if not math.isfinite(f):
        return np.inf, 1.0
    return f, float(math.exp(float(LOG_S2_GRID[i])))


def _fit(D, z, dd):
    """Isotropic grid, then coordinate sweeps over per-dimension lengthscales and noise."""
    mu_ls = _ls_prior_mean(dd)
    best_f = np.inf
    best_ls = np.full(dd, min(max(mu_ls, LS_LOG_MIN), LS_LOG_MAX))
    best_eta = LOG_ETA_GRID[1]
    for t in ISO_OFFSETS:
        ls = np.full(dd, min(max(mu_ls + t, LS_LOG_MIN), LS_LOG_MAX))
        for le in LOG_ETA_GRID:
            f, _ = _objective(ls, le, D, z, mu_ls)
            if f < best_f:
                best_f, best_ls, best_eta = f, ls, le
    if not math.isfinite(best_f):
        return best_ls, best_eta
    if dd <= 60:
        steps = SWEEP_STEPS
    elif dd <= 200:
        steps = SWEEP_STEPS[:1]
    else:
        steps = ()
    for step in steps:
        for j in range(dd):
            base = float(best_ls[j])
            for sgn in (1.0, -1.0):
                v = min(max(base + sgn * step, LS_LOG_MIN), LS_LOG_MAX)
                if v == base:
                    continue
                cand = best_ls.copy()
                cand[j] = v
                f, _ = _objective(cand, best_eta, D, z, mu_ls)
                if f < best_f - 1e-9:
                    best_f, best_ls = f, cand
                    break
        for le in LOG_ETA_GRID:
            if le == best_eta:
                continue
            f, _ = _objective(best_ls, le, D, z, mu_ls)
            if f < best_f - 1e-9:
                best_f, best_eta = f, le
    return best_ls, best_eta


def _pick(score, rng):
    score = np.where(np.isfinite(score), score, -np.inf)
    mx = float(score.max())
    if not math.isfinite(mx):
        return int(rng.integers(len(score)))
    cand = np.flatnonzero(score >= mx - 1e-12 * abs(mx))
    if len(cand) <= 1:
        return int(np.argmax(score))
    return int(cand[int(rng.integers(len(cand)))])


def _atom_mask(Xo, y):
    """Boolean mask of observations whose raw score is shared by >= ATOM_MIN distinct rows."""
    n = int(y.shape[0])
    mask = np.zeros(n, dtype=bool)
    if n < ATOM_MIN:
        return mask
    span = float(y.max() - y.min())
    if not span > 0.0:
        return mask
    order = np.argsort(y, kind="stable")
    ys = y[order]
    tol = 1e-9 * span  # equal up to floating-point representation, relative to the score range
    start = 0
    for i in range(1, n + 1):
        if i == n or float(ys[i] - ys[i - 1]) > tol:
            if i - start >= ATOM_MIN:
                idx = order[start:i]
                # identical configurations returning identical scores are not evidence of a regime
                if int(np.unique(Xo[idx], axis=0).shape[0]) >= ATOM_MIN:
                    mask[idx] = True
            start = i
    return mask


def _atom_scale(Xo, a, log_ls, mu_ls, p0):
    """Bandwidth of the tied-level vote, chosen by leave-one-out log-likelihood.

    Candidates keep the GP's relative per-dimension lengthscales and place the overall level
    on the same grid around the prior median that the GP fit uses. Widest first, so a wider
    bandwidth is kept unless a narrower one predicts the held-out labels strictly better.
    """
    shape = log_ls - float(log_ls.mean())
    na = 1.0 - a
    best_ll = -np.inf
    best = np.clip(shape + mu_ls + max(ISO_OFFSETS), LS_LOG_MIN, LS_LOG_MAX)
    for t in sorted(ISO_OFFSETS, reverse=True):
        cand = np.clip(shape + mu_ls + t, LS_LOG_MIN, LS_LOG_MAX)
        A = Xo * np.exp(-cand)
        s = (A * A).sum(axis=1)
        K = _matern52(s[:, None] + s[None, :] - 2.0 * (A @ A.T))
        np.fill_diagonal(K, 0.0)
        p = (K @ a + ATOM_PRIOR * p0) / (K.sum(axis=1) + ATOM_PRIOR)
        p = np.clip(p, 1e-6, 1.0 - 1e-6)
        ll = float((a * np.log(p) + na * np.log(1.0 - p)).sum())
        if ll > best_ll + 1e-9:
            best_ll, best = ll, cand
    return best


def _atom_weights(Xo, y, Xp, log_ls, mu_ls):
    """P(pending row is not in a tied level) for every pending row; None when there are no ties."""
    atom = _atom_mask(Xo, y)
    if not bool(atom.any()):
        return None
    n = int(Xo.shape[0])
    m = int(Xp.shape[0])
    a = atom.astype(float)
    na = 1.0 - a
    # Laplace-smoothed base rate: strictly inside (0, 1) even when every observation is tied.
    p0 = (float(a.sum()) + 1.0) / (n + 2.0)
    log_c = _atom_scale(Xo, a, np.asarray(log_ls, dtype=float), mu_ls, p0)
    inv_c = np.exp(-log_c)
    Ac = Xo * inv_c
    sc = (Ac * Ac).sum(axis=1)
    w = np.ones(m)
    for start in range(0, m, CHUNK):
        stop = min(start + CHUNK, m)
        Bc = Xp[start:stop] * inv_c
        sbc = (Bc * Bc).sum(axis=1)
        Kc = _matern52(sbc[:, None] + sc[None, :] - 2.0 * (Bc @ Ac.T))
        # 1 - p written directly, so it is bounded below by (1 - p0) / (n + 1) > 0.
        w[start:stop] = (Kc @ na + ATOM_PRIOR * (1.0 - p0)) / (Kc.sum(axis=1) + ATOM_PRIOR)
    if not bool(np.all(np.isfinite(w))) or not float(w.min()) > 0.0:
        return None
    return w


def _gp_suggest(Xo, y, Xp, rng):
    m = Xp.shape[0]
    lo = np.minimum(Xo.min(axis=0), Xp.min(axis=0))
    hi = np.maximum(Xo.max(axis=0), Xp.max(axis=0))
    keep = (hi - lo) > 1e-12
    dd = int(keep.sum())
    if dd == 0:
        return int(rng.integers(m))
    Xo = np.ascontiguousarray(Xo[:, keep])
    Xp = Xp[:, keep]
    z, flat = _standardize(y)
    n = z.shape[0]
    mu_ls = _ls_prior_mean(dd)

    if flat:
        log_ls = np.full(dd, min(max(mu_ls, LS_LOG_MIN), LS_LOG_MAX))
        log_eta = LOG_ETA_GRID[1]
        s2 = 1.0
    else:
        diff = Xo[:, None, :] - Xo[None, :, :]
        D = np.ascontiguousarray(np.transpose(diff * diff, (2, 0, 1)))
        log_ls, log_eta = _fit(D, z, dd)
        _, s2 = _objective(log_ls, log_eta, D, z, mu_ls)

    inv_ls = np.exp(-log_ls)
    Ao = Xo * inv_ls
    so = (Ao * Ao).sum(axis=1)
    C = _matern52(so[:, None] + so[None, :] - 2.0 * (Ao @ Ao.T))
    A = C + (math.exp(log_eta) + JITTER) * np.eye(n)
    L = np.linalg.cholesky(A)
    Linv = np.linalg.solve(L, np.eye(n))
    alpha = Linv.T @ (Linv @ z)
    best = float((C @ alpha).max())

    mu_all = np.zeros(m)
    sd_all = np.zeros(m)
    for start in range(0, m, CHUNK):
        stop = min(start + CHUNK, m)
        B = Xp[start:stop] * inv_ls
        sb = (B * B).sum(axis=1)
        Ks = _matern52(sb[:, None] + so[None, :] - 2.0 * (B @ Ao.T))
        V = Ks @ Linv.T
        var = s2 * np.maximum(1.0 - (V * V).sum(axis=1), 1e-12)
        sd_all[start:stop] = np.sqrt(var)
        if not flat:
            mu_all[start:stop] = Ks @ alpha

    if flat:
        return _pick(sd_all, rng)

    # Tied-level weight. None (no ties, or any failure) leaves the previous behaviour untouched.
    w_all = None
    try:
        w_all = _atom_weights(Xo, np.asarray(y, dtype=float).ravel(), Xp, log_ls, mu_ls)
        if w_all is not None and w_all.shape[0] != m:
            w_all = None
    except Exception:
        w_all = None

    zz = (mu_all - best) / sd_all
    ei = sd_all * (zz * _norm_cdf(zz) + np.exp(-0.5 * zz * zz) / SQRT2PI)
    ei = np.where(np.isfinite(ei), ei, -np.inf)
    if not float(ei.max()) > 1e-150:
        # EI has underflowed everywhere; its ordering is then governed by the z-score.
        if w_all is None:
            return _pick(zz, rng)
        # With a weight, use the tail expansion log EI ~ log sd - z^2/2 - 2 log|z| + const.
        az = np.maximum(np.abs(zz), 1.0)
        log_ei = np.log(sd_all) - 0.5 * zz * zz - 2.0 * np.log(az) + np.log(w_all)
        return _pick(log_ei, rng)
    if w_all is not None:
        ei = ei * w_all
    return _pick(ei, rng)


def _nn_fallback(Xo, y, Xp, rng):
    d = (Xp * Xp).sum(1)[:, None] + (Xo * Xo).sum(1)[None, :] - 2.0 * Xp @ Xo.T
    pred = y[np.argmin(d, axis=1)]
    pred = pred + 1e-12 * rng.random(len(pred))
    return int(np.argmax(pred))


def suggest(X_observed, y_observed, X_pending, seed):
    Xp = np.asarray(X_pending, dtype=float)
    if Xp.ndim != 2:
        Xp = Xp.reshape(len(Xp), -1)
    m = int(Xp.shape[0])
    if m <= 1:
        return 0
    try:
        rng = np.random.default_rng(seed)
    except Exception:
        rng = np.random.default_rng(abs(int(seed)))
    idx = None
    try:
        Xo = np.asarray(X_observed, dtype=float)
        if Xo.ndim != 2:
            Xo = Xo.reshape(len(Xo), -1)
        Xo = np.nan_to_num(Xo, nan=0.5, posinf=1.0, neginf=0.0)
        Xp = np.nan_to_num(Xp, nan=0.5, posinf=1.0, neginf=0.0)
        y = np.array(y_observed, dtype=float).ravel()
        fin = np.isfinite(y)
        if not fin.any():
            y = np.zeros(len(y))
        elif not fin.all():
            y[~fin] = y[fin].min()
        try:
            idx = _gp_suggest(Xo, y, Xp, rng)
        except Exception:
            idx = None
        if idx is None or not (0 <= int(idx) < m):
            idx = _nn_fallback(Xo, y, Xp, rng)
    except Exception:
        idx = 0
    idx = int(idx)
    if idx < 0 or idx >= m:
        idx = 0
    return idx
