"""Reference baseline: ExtraTrees ensemble, optimistic acquisition mean + KAPPA * std across trees.

KAPPA and N_TREES are tuned on development tasks only (rsi-race tune-baselines), then frozen.
"""
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor

N_TREES = 64
KAPPA = 1.0


def suggest(X_observed, y_observed, X_pending, seed):
    y = np.asarray(y_observed, dtype=float)
    z = (y - y.mean()) / (y.std() + 1e-12)
    m = ExtraTreesRegressor(n_estimators=N_TREES, min_samples_leaf=1, max_features=1.0,
                            random_state=seed % (2**31 - 1), n_jobs=1)
    m.fit(np.asarray(X_observed, dtype=float), z)
    preds = np.stack([t.predict(np.asarray(X_pending, dtype=float)) for t in m.estimators_])
    acq = preds.mean(0) + KAPPA * preds.std(0)
    acq = acq + 1e-9 * np.random.default_rng(seed).random(len(acq))
    return int(np.argmax(acq))
