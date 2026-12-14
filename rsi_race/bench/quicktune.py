"""Quick-Tune meta-dataset (Arango et al., ICLR 2024): recorded fine-tuning runs of pretrained
vision models on Meta-Album image datasets, at three dataset sizes (micro, mini, extended).

Shipped as plain zips (not LFS) in sebastianpinedaar/hpo-data, pinned below.
One task = one (size version, image dataset) table. Each row = one recorded fine-tuning run with
its hyperparameters (model, optimizer, lr, augmentation, ...). y = best recorded validation top-1
of that run. Columns derived from the run's outcome (max_eval_*, initial_eval_*, memory, curve
length, etc.) are removed so a configuration never reveals its own result.

Underlying dataset = the Meta-Album dataset code (e.g. PNU) shared across the three versions.
"""
from __future__ import annotations

import json
import os
import zipfile

import numpy as np
import pandas as pd

from .common import Task, save_task, scale_columns, sha256_file

PINNED = {  # sha256 of the zips in sebastianpinedaar/hpo-data @ 6b9b6f54
    "micro": "001b59d2cc0c16e93df972a98834072aa8bc3b4e79a8988e2f7ec201677f81fb",
    "mini": "06bc326eb4102f7c3b40e3e2c625713c6d616cabde5f24fac105456e75e6c77e",
    "extended": "e27cd8fcf26cd51fbeeaabd00f6439f1a8e7c78422c5ae52100adbeb3d8e6b38",
}
LEAKY_PREFIXES = ("cat__dataset_",)
LEAKY_COLUMNS = {
    "max_eval_top1", "max_eval_top5", "initial_eval_loss", "initial_eval_top1", "initial_eval_top5",
    "max_memory_allocated", "curve_length", "invalid_loss_value", "final_batch_size",
    "device_count", "distributed", "prefetcher", "rank", "world_size", "test_mode", "num_classes",
}


def log_wide_columns(X: np.ndarray) -> np.ndarray:
    """log10 for strictly positive columns spanning > 2 orders of magnitude (lr, weight decay).
    Depends on the configurations only, never on scores."""
    X = X.copy()
    for j in range(X.shape[1]):
        c = X[:, j]
        ok = np.isfinite(c)
        if ok.any() and (c[ok] > 0).all() and c[ok].max() / c[ok].min() > 100:
            X[ok, j] = np.log10(c[ok])
    return X


def build(zip_dir: str, versions=("micro", "mini", "extended"), pinned: dict | None = PINNED) -> list[str]:
    ids = []
    for v in versions:
        zp = os.path.join(zip_dir, f"{v}.zip")
        digest = sha256_file(zp)
        if pinned and pinned.get(v) and pinned[v] != digest:
            raise RuntimeError(f"quicktune {v}.zip checksum mismatch")
        z = zipfile.ZipFile(zp)
        args = pd.read_csv(z.open(f"{v}/unnormalized_args_table.csv"), index_col=0)
        args = args.apply(pd.to_numeric, errors="coerce")
        top1 = json.load(z.open(f"{v}/eval_top1.json"))
        cols = [c for c in args.columns
                if not c.startswith(LEAKY_PREFIXES) and c not in LEAKY_COLUMNS]
        for ds, runs in top1.items():
            code = ds.split("/")[-1]
            rows, ys = [], []
            for run_id, curve in runs.items():
                if run_id not in args.index or not isinstance(curve, list) or not curve:
                    continue
                vals = [c for c in curve if c is not None and np.isfinite(c)]
                if not vals:
                    continue
                rows.append(args.loc[run_id, cols].to_numpy(dtype=np.float64))
                ys.append(float(max(vals)))
            if len(rows) < 2:
                continue
            X = scale_columns(log_wide_columns(np.vstack(rows)))
            t = Task(f"quicktune:{v}:{code}", "quicktune", v, f"metaalbum-{code}", X,
                     np.asarray(ys, dtype=np.float64))
            save_task(t)
            ids.append(t.task_id)
    return ids


def zip_digests(zip_dir: str, versions=("micro", "mini", "extended")) -> dict:
    return {v: sha256_file(os.path.join(zip_dir, f"{v}.zip")) for v in versions}
