"""Reference baseline: uniform random choice among pending configurations."""
import numpy as np


def suggest(X_observed, y_observed, X_pending, seed):
    return int(np.random.default_rng(seed).integers(len(X_pending)))
