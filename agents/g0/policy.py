"""Generation 0 search policy (identical starting point for every lab).

Nearest-neighbour greedy search with random exploration, NumPy only.

  * With probability EPS, try a random untried configuration (exploration).
  * Otherwise predict each untried configuration's score as the score of its nearest tried
    configuration (1-nearest-neighbour), and try the one with the highest prediction.

Deliberately simple and recognizable. On development + selection tasks (25 decisions) it scores
0.925: above random search (0.905), level with an ExtraTrees ensemble (0.926) and below
Gaussian-process expected improvement (0.936), so a rewrite has to beat standard Bayesian
optimization to show a gain over the frozen baselines. (Other settings of this family scored
0.923-0.931, within noise; 0.1 was fixed before any model call.)

Constant (fixed before any model call, not tuned):
  EPS = 0.1   share of decisions that explore at random
"""
import numpy as np

EPS = 0.1


def suggest(X_observed, y_observed, X_pending, seed):
    rng = np.random.default_rng(seed)
    if rng.random() < EPS:
        return int(rng.integers(len(X_pending)))
    Xo = np.asarray(X_observed, dtype=float)
    Xp = np.asarray(X_pending, dtype=float)
    y = np.asarray(y_observed, dtype=float)
    d = (Xp * Xp).sum(1)[:, None] + (Xo * Xo).sum(1)[None, :] - 2.0 * Xp @ Xo.T
    pred = y[np.argmin(d, axis=1)]
    pred = pred + 1e-12 * rng.random(len(pred))      # deterministic tie-break
    return int(np.argmax(pred))
