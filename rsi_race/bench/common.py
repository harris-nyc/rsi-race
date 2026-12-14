"""Shared task representation for recorded-result HPO benchmarks.

A Task is one lookup table: every row is a configuration that was actually trained and
evaluated by the benchmark authors, with its recorded score. Nothing here trains a model;
"running a trial" means revealing a recorded result. Scores are oriented so larger is better.
"""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA = os.path.join(ROOT, "data")
TABLES = os.path.join(DATA, "tables")


@dataclass
class Task:
    task_id: str          # e.g. "hpob:5971:10093" (internal only, never shown to agents)
    bench: str            # "hpob" | "quicktune"
    space: str            # search space id (HPO-B) or Quick-Tune version
    group: str            # underlying dataset id; roles are disjoint on this
    X: np.ndarray         # (n, d) float64, training-independent scaling only
    y: np.ndarray         # (n,) float64, larger is better
    init: dict = field(default_factory=dict)   # seed name -> list of 5 row indices (official if available)

    @property
    def n(self) -> int:
        return int(self.X.shape[0])

    def digest(self) -> str:
        h = hashlib.sha256()
        h.update(self.task_id.encode())
        h.update(np.ascontiguousarray(self.X, dtype=np.float64).tobytes())
        h.update(np.ascontiguousarray(self.y, dtype=np.float64).tobytes())
        return h.hexdigest()


def table_path(task_id: str) -> str:
    bench, rest = task_id.split(":", 1)
    return os.path.join(TABLES, bench, rest.replace(":", "_") + ".npz")


def save_task(t: Task) -> str:
    p = table_path(t.task_id)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    np.savez(p, X=t.X.astype(np.float64), y=t.y.astype(np.float64),
             meta=np.array(json.dumps({"task_id": t.task_id, "bench": t.bench, "space": t.space,
                                       "group": t.group, "init": t.init})))
    return p


def load_task_file(task_id: str) -> Task:
    z = np.load(table_path(task_id), allow_pickle=False)
    m = json.loads(str(z["meta"]))
    return Task(m["task_id"], m["bench"], m["space"], m["group"], z["X"], z["y"], m.get("init", {}))


def scale_columns(X: np.ndarray) -> np.ndarray:
    """Min-max per column over the table's own configurations (uses X only, never y).
    Constant columns are dropped."""
    X = np.asarray(X, dtype=np.float64)
    lo, hi = np.nanmin(X, axis=0), np.nanmax(X, axis=0)
    keep = (hi - lo) > 1e-12
    X = (X[:, keep] - lo[keep]) / (hi[keep] - lo[keep])
    return np.nan_to_num(X, nan=0.0)


def sha256_file(path: str, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()
