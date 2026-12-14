#!/usr/bin/env python3
"""Build the real-GPU recipe table on a rented H100 (stdlib only; run with the autoresearch uv env).

  # sweep: every recipe once (seed 0), resumable, appends to the CSV
  python3 scripts/gpu_sweep.py --autoresearch ~/neon-autoresearch --out data/transfer/gpt_table.csv
  # confirmation: re-run nominated recipes with 2 extra seeds
  python3 scripts/gpu_sweep.py --autoresearch ~/neon-autoresearch --out data/transfer/gpt_table.csv --ids 3 17 42 --seeds 1 2

Each run: copy of autoresearch prepare.py (TIME_BUDGET patched) + train.py (recipe constants patched, seed
set, a held-out test-shard evaluation appended), executed with the autoresearch project's uv environment.
"""
import argparse
import csv
import json
import os
import re
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
from rsi_race.transfer.gpt_space import patch_prepare, patch_train  # noqa: E402  (pure-stdlib functions)

FIELDS = ["recipe_id", "seed", "dev_bpb", "test_bpb", "status", "training_seconds", "num_steps", "wall_s", "error"]


def done_keys(path):
    if not os.path.exists(path):
        return set()
    return {(int(r["recipe_id"]), int(r["seed"])) for r in csv.DictReader(open(path))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--autoresearch", required=True, help="clone of harris-nyc/neon-autoresearch after scripts/setup data")
    ap.add_argument("--out", default=os.path.join(ROOT, "data", "transfer", "gpt_table.csv"))
    ap.add_argument("--ids", type=int, nargs="*", help="recipe ids (default: all)")
    ap.add_argument("--seeds", type=int, nargs="*", default=[0])
    a = ap.parse_args()
    spec = json.load(open(os.path.join(ROOT, "data", "transfer", "recipes.json")))
    recipes = {r["id"]: r for r in spec["recipes"]}
    ids = a.ids if a.ids else sorted(recipes)
    ar = os.path.abspath(os.path.expanduser(a.autoresearch))
    train_src, prep_src = open(os.path.join(ar, "train.py")).read(), open(os.path.join(ar, "prepare.py")).read()
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    new = not os.path.exists(a.out)
    have = done_keys(a.out)
    # data_setup puts the shards + tokenizer in <autoresearch>/data/cache, not prepare.py's ~/.cache default
    env = dict(os.environ, HF_HOME=os.path.join(ar, "hf_cache"), PYTHONUNBUFFERED="1",
               AUTORESEARCH_CACHE=os.environ.get("AUTORESEARCH_CACHE") or os.path.join(ar, "data", "cache"))
    fails_in_a_row = 0
    todo = [(i, s) for s in a.seeds for i in ids if (i, s) not in have]
    print(f"[sweep] {len(todo)} runs to do ({len(have)} already in {a.out})", flush=True)
    with open(a.out, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        for n, (i, s) in enumerate(todo, 1):
            wd = os.path.join(ROOT, "runs", "gpu_sweep", f"r{i:03d}_s{s}")
            os.makedirs(wd, exist_ok=True)
            open(os.path.join(wd, "prepare.py"), "w").write(patch_prepare(prep_src, spec["train_seconds"]))
            open(os.path.join(wd, "train.py"), "w").write(patch_train(train_src, recipes[i], seed=42 + s))
            t0 = time.time()
            try:
                p = subprocess.run(["uv", "run", "--project", ar, "python", "train.py"], cwd=wd, env=env,
                                   capture_output=True, text=True, timeout=spec["train_seconds"] + 900)
                outp = p.stdout + p.stderr
                code = p.returncode
            except subprocess.TimeoutExpired as e:
                outp, code = str(e), 124
            open(os.path.join(wd, "log.txt"), "w").write(outp)
            g = lambda k: (re.search(rf"^{k}:\s*([0-9.eE+-]+|nan|inf)", outp, re.M) or [None, None])[1]  # noqa: E731
            dev, test = g("val_bpb"), g("test_bpb")
            ok = code == 0 and dev not in (None, "nan", "inf") and test not in (None, "nan", "inf")
            row = {"recipe_id": i, "seed": s, "dev_bpb": dev or "", "test_bpb": test or "",
                   "status": "ok" if ok else "fail", "training_seconds": g("training_seconds") or "",
                   "num_steps": g("num_steps") or "", "wall_s": round(time.time() - t0, 1),
                   "error": "" if ok else outp.strip().splitlines()[-1][:200] if outp.strip() else f"exit {code}"}
            w.writerow(row)
            f.flush()
            fails_in_a_row = 0 if ok else fails_in_a_row + 1
            if fails_in_a_row >= 3:
                print(f"[sweep] ABORT: 3 runs in a row failed; last error: {row['error']}", flush=True)
                sys.exit(1)
            print(f"[sweep] {n}/{len(todo)} recipe {i} seed {s}: {row['status']} dev={dev} test={test} "
                  f"({row['wall_s']}s)", flush=True)


if __name__ == "__main__":
    main()
