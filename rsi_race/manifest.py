"""Build and lock the task manifest: which recorded tables play dev / selection / test.

Predeclared rules (fixed before any model call; changing them changes the manifest hash):
  * eligible task: finite scores, >= MIN_ROWS configurations, not constant,
    and not saturated (< SATURATED_FRAC of rows tie the best score; such tasks are solved by
    the warm start alone and only add ties).
  * roles are disjoint on the underlying dataset. Priority test > selection > dev: a dataset that
    appears in a higher-priority role is removed from lower ones. Exclusions are reported.
  * within each role, tasks are drawn round-robin across search spaces with a fixed seed
    (stratified), preferring datasets not yet used in that role.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
from collections import defaultdict

import numpy as np

from .bench.common import DATA, load_task_file

MANIFESTS = os.path.join(DATA, "manifests")
ROLE_PRIORITY = ["test", "selection", "dev"]


def eligibility(t, min_rows: int, saturated_frac: float) -> str | None:
    y = t.y
    if not np.isfinite(y).all():
        return "non-finite scores"
    if t.n < min_rows:
        return f"too small ({t.n} < {min_rows} rows)"
    if float(y.max() - y.min()) <= 1e-12:
        return "constant scores"
    frac = float(np.mean(y >= y.max() - 1e-12))
    if frac >= saturated_frac:
        return f"saturated ({frac:.0%} of rows tie the best score)"
    return None


def _stratified(tasks: list, k: int | None, rng: random.Random) -> list:
    """Round-robin across spaces; within a space prefer unseen underlying datasets."""
    by_space = defaultdict(list)
    for t in tasks:
        by_space[t.space].append(t)
    for s in by_space:
        rng.shuffle(by_space[s])
    spaces = sorted(by_space)
    rng.shuffle(spaces)
    out, seen = [], set()
    if k is None:
        k = len(tasks)
    while len(out) < k and any(by_space.values()):
        for s in spaces:
            if len(out) >= k or not by_space[s]:
                continue
            pool = by_space[s]
            pick = next((t for t in pool if t.group not in seen), pool[0])
            pool.remove(pick)
            out.append(pick)
            seen.add(pick.group)
    return out


def _seeded_init(task_id: str, seed_idx: int, n: int, n_init: int) -> list[int]:
    h = int(hashlib.sha256(f"{task_id}|init|{seed_idx}".encode()).hexdigest()[:16], 16)
    r = np.random.default_rng(h)
    return sorted(int(i) for i in r.choice(n, size=n_init, replace=False))


def build_manifest(name: str, bench: str, candidates: dict, cfg: dict, sources: dict) -> dict:
    """candidates: {role: [task_id...]} native roles, or {"pool": [...]} to split by dataset."""
    rng = random.Random(cfg.get("split_seed", 20261212))
    n_init, n_trials, n_seeds = cfg["n_init"], cfg["n_trials"], cfg["n_seeds"]
    min_rows = cfg.get("min_rows", n_init + n_trials + 10)
    sat = cfg.get("saturated_frac", 0.25)
    exclusions = []

    loaded = {}
    def ok_tasks(ids, role):
        out = []
        for tid in ids:
            t = loaded.get(tid) or load_task_file(tid)
            loaded[tid] = t
            why = eligibility(t, min_rows, sat)
            if why:
                exclusions.append({"task_id": tid, "role": role, "reason": why})
            else:
                out.append(t)
        return out

    if "pool" in candidates:
        tasks = ok_tasks(candidates["pool"], "pool")
        groups = sorted({t.group for t in tasks})
        rng.shuffle(groups)
        g = cfg["group_split"]  # e.g. {"dev": 6, "selection": 8, "test": 16}
        cut = {"dev": groups[:g["dev"]],
               "selection": groups[g["dev"]:g["dev"] + g["selection"]],
               "test": groups[g["dev"] + g["selection"]:g["dev"] + g["selection"] + g["test"]]}
        native = {r: [t for t in tasks if t.group in set(cut[r])] for r in cut}
    else:
        native = {r: ok_tasks(candidates.get(r, []), r) for r in ROLE_PRIORITY}

    # Enforce disjoint underlying datasets across roles.
    taken = set()
    final = {}
    for role in ROLE_PRIORITY:
        keep = []
        for t in native.get(role, []):
            if t.group in taken:
                exclusions.append({"task_id": t.task_id, "role": role,
                                   "reason": "underlying dataset used by a higher-priority role"})
                continue
            keep.append(t)
        target = cfg["targets"].get(role)
        picked = _stratified(keep, target, rng)
        for t in keep:
            if t not in picked:
                exclusions.append({"task_id": t.task_id, "role": role, "reason": "not drawn (target size)"})
        final[role] = picked
        taken |= {t.group for t in picked}

    roles = {}
    for role, ts in final.items():
        rows = []
        for t in sorted(ts, key=lambda x: x.task_id):
            seeds = []
            for k in range(n_seeds):
                official = t.init.get(f"test{k}")
                if official and len(official) >= n_init:
                    seeds.append({"name": f"test{k}", "init": [int(i) for i in official[:n_init]], "official": True})
                else:
                    seeds.append({"name": f"s{k}", "init": _seeded_init(t.task_id, k, t.n, n_init), "official": False})
            rows.append({"task_id": t.task_id, "space": t.space, "group": t.group, "n": t.n,
                         "digest": t.digest(), "seeds": seeds})
        roles[role] = rows

    for a in ROLE_PRIORITY:
        for b in ROLE_PRIORITY:
            if a < b:
                ga = {r["group"] for r in roles[a]}
                gb = {r["group"] for r in roles[b]}
                assert not (ga & gb), f"roles {a} and {b} share datasets"

    m = {"name": name, "bench": bench, "budget": {"n_init": n_init, "n_trials": n_trials, "n_seeds": n_seeds},
         "rules": {"min_rows": min_rows, "saturated_frac": sat, "split_seed": cfg.get("split_seed", 20261212),
                   "targets": cfg["targets"], "group_split": cfg.get("group_split")},
         "sources": sources, "roles": roles, "exclusions": exclusions,
         "counts": {r: len(v) for r, v in roles.items()},
         "datasets": {r: len({x["group"] for x in v}) for r, v in roles.items()}}
    m["manifest_sha"] = manifest_hash(m)
    return m


def manifest_hash(m: dict) -> str:
    body = {k: v for k, v in m.items() if k not in ("manifest_sha", "locked", "exclusions")}
    return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()


def save(m: dict, lock: bool = False) -> str:
    os.makedirs(MANIFESTS, exist_ok=True)
    p = os.path.join(MANIFESTS, f"{m['name']}.json")
    if os.path.exists(p):
        old = json.load(open(p))
        if old.get("locked") and old["manifest_sha"] != m["manifest_sha"]:
            raise RuntimeError(f"{p} is locked with a different hash; refusing to overwrite")
    m = dict(m, locked=lock)
    json.dump(m, open(p, "w"), indent=1)
    return p


def load(name: str) -> dict:
    p = name if name.endswith(".json") else os.path.join(MANIFESTS, f"{name}.json")
    m = json.load(open(p))
    if manifest_hash(m) != m["manifest_sha"]:
        raise RuntimeError(f"manifest {p} was edited after creation (hash mismatch)")
    return m
