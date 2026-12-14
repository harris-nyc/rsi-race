"""HPO-B v3 (discrete). Pinned to the official meta-dataset zip.

Source: https://github.com/machinelearningnuremberg/HPO-B (MIT). The data zip lives in the
authors' repo sebastianpinedaar/hpo-data as a Git LFS object; its LFS pointer pins the content:
  oid sha256:ab1c439e50ffea3d8a3f1e0ad7ee7f03cd3c12df05576de84ad7c3b58fbf3358  size 261011374
We never redistribute the data; `rsi-race data` downloads and verifies it.

Roles follow the benchmark: meta-train -> dev, meta-validation -> selection, meta-test -> test.
"""
from __future__ import annotations

import json
import os
import zipfile

import numpy as np

from .common import DATA, Task, save_task, sha256_file

HPOB_URLS = [
    "https://media.githubusercontent.com/media/sebastianpinedaar/hpo-data/main/hpob-data.zip",
    "https://github.com/sebastianpinedaar/hpo-data/raw/refs/heads/main/hpob-data.zip",
]
HPOB_SHA256 = "ab1c439e50ffea3d8a3f1e0ad7ee7f03cd3c12df05576de84ad7c3b58fbf3358"
HPOB_BYTES = 261011374
HPOB_SOURCE_COMMIT = "f16c0c52c27ba4e928dd3ad648231726cb06a9ab"   # machinelearningnuremberg/HPO-B
HPOB_DATA_COMMIT = "6b9b6f54aeaad010760bba8f16ca0f070adcd63c"     # sebastianpinedaar/hpo-data

RAW = os.path.join(DATA, "raw")
ZIP = os.path.join(RAW, "hpob-data.zip")
ROLE_FILES = {"dev": "meta-train-dataset.json", "selection": "meta-validation-dataset.json",
              "test": "meta-test-dataset.json"}


def download(zip_path: str = ZIP) -> str:
    """Download (if missing) and verify. Uses urllib only; respects HTTPS_PROXY."""
    import urllib.request
    os.makedirs(os.path.dirname(zip_path), exist_ok=True)
    if not os.path.exists(zip_path) or os.path.getsize(zip_path) != HPOB_BYTES:
        last = None
        for url in HPOB_URLS:
            try:
                print(f"[data] downloading {url}")
                tmp = zip_path + ".part"
                urllib.request.urlretrieve(url, tmp)
                os.replace(tmp, zip_path)
                if os.path.getsize(zip_path) == HPOB_BYTES:
                    break
            except Exception as e:  # noqa: BLE001
                last = e
                print(f"[data] failed: {e}")
        else:
            raise RuntimeError(f"could not download HPO-B ({last}). Place hpob-data.zip at {zip_path}")
    got = sha256_file(zip_path)
    if got != HPOB_SHA256:
        raise RuntimeError(f"HPO-B checksum mismatch: {got} != {HPOB_SHA256}")
    return zip_path


def _open_member(z: zipfile.ZipFile, name: str):
    for m in z.namelist():
        if m.endswith("/" + name) or m == name:
            return z.open(m)
    raise FileNotFoundError(name)


def build(zip_path: str = ZIP) -> dict:
    """Extract every HPO-B v3 task into data/tables/hpob/. Returns {role: [task_id...]}."""
    download(zip_path)
    z = zipfile.ZipFile(zip_path)
    try:
        inits = json.load(_open_member(z, "bo-initializations.json"))
    except FileNotFoundError:
        inits = {}
    out = {}
    for role, fname in ROLE_FILES.items():
        meta = json.load(_open_member(z, fname))
        ids = []
        for space, dsets in meta.items():
            for ds, tab in dsets.items():
                X = np.asarray(tab["X"], dtype=np.float64)
                y = np.asarray(tab["y"], dtype=np.float64).reshape(-1)
                tid = f"hpob:{space}:{ds}"
                init = {}
                if role == "test" and space in inits and ds in inits[space]:
                    init = {k: [int(i) for i in v] for k, v in inits[space][ds].items()}
                t = Task(tid, "hpob", space, f"openml-{ds}", np.nan_to_num(X, nan=0.0), y, init)
                save_task(t)
                ids.append(tid)
        out[role] = ids
    with open(os.path.join(DATA, "hpob_roles.json"), "w") as f:
        json.dump(out, f)
    return out
