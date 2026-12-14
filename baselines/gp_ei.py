"""Reference baseline: Gaussian-process expected improvement (the standard HPO-B reference).

Isotropic Matern-5/2 + white noise on standardized scores, hyperparameters by marginal
likelihood (2 restarts). XI is tuned on development tasks only, then frozen.
"""
import warnings

import numpy as np
from scipy.stats import norm
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel

XI = 0.0


def suggest(X_observed, y_observed, X_pending, seed):
    Xo = np.asarray(X_observed, dtype=float)
    y = np.asarray(y_observed, dtype=float)
    z = (y - y.mean()) / (y.std() + 1e-12)
    k = ConstantKernel(1.0, (1e-2, 1e2)) * Matern(length_scale=1.0, length_scale_bounds=(1e-2, 1e2), nu=2.5) \
        + WhiteKernel(1e-3, (1e-6, 1e-1))
    gp = GaussianProcessRegressor(kernel=k, normalize_y=False, n_restarts_optimizer=2,
                                  random_state=seed % (2**31 - 1))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        gp.fit(Xo, z)
        mu, sd = gp.predict(np.asarray(X_pending, dtype=float), return_std=True)
    best = z.max()
    sd = np.maximum(sd, 1e-9)
    u = (mu - best - XI) / sd
    ei = sd * (u * norm.cdf(u) + norm.pdf(u))
    ei = ei + 1e-12 * np.random.default_rng(seed).random(len(ei))
    return int(np.argmax(ei))
