"""Real-GPU check: frozen agents choose training recipes for a real small GPT.

On one rented H100 (run in parallel with the model rewrites; it does not depend on them):
  * 112 recipes drawn from a scrambled Sobol sequence over 5 knobs of the autoresearch train.py
    (learning-rate scale, warmup, warmdown, batch size, weight decay), fixed seed, predeclared.
  * Each recipe trains once for 90 s (same hardware, architecture, tokenizer, data). We record
    validation bits/byte (what agents see) and bits/byte on a held-out test shard (how they are scored).
  * Afterwards, nominated recipes get a 3-seed confirmation.
Replay (CPU, seconds): each frozen agent sees 5 recipes, picks 15 more by validation bpb, and
nominates the best one it saw. Score = the nominee's held-out test bpb (lower is better). The
physical training runs are shared by every agent; only the choices are replayed.
"""
from __future__ import annotations

import csv
import re

import numpy as np

N_RECIPES = 112
TRAIN_SECONDS = 90
N_INIT, N_PICKS = 5, 15
REPLAY_SEEDS = 5
SOBOL_SEED = 20261213
OVERHEAD_MIN = 1.75   # per run: process start + compile + two evals (val, test); measured on Sunday's first runs
BASE_LRS = {"EMBEDDING_LR": 0.6, "UNEMBEDDING_LR": 0.004, "MATRIX_LR": 0.04, "SCALAR_LR": 0.5}
BATCHES = [2**18, 2**19, 2**20]          # must be multiples of DEVICE_BATCH_SIZE * MAX_SEQ_LEN = 2**18
KNOBS = {  # name: (low, high) of the unit-cube mapping
    "log2_lr_scale": (-2.0, 1.5),
    "warmup_ratio": (0.0, 0.2),
    "warmdown_ratio": (0.2, 0.8),
    "batch_index": (0.0, 3.0),           # floor -> 0,1,2
    "weight_decay": (0.0, 0.4),
}


def recipes() -> list[dict]:
    from scipy.stats import qmc
    u = qmc.Sobol(d=len(KNOBS), scramble=True, seed=SOBOL_SEED).random(128)[:N_RECIPES]
    out = []
    for i, row in enumerate(u):
        v = {k: lo + x * (hi - lo) for (k, (lo, hi)), x in zip(KNOBS.items(), row)}
        out.append({"id": i, "lr_scale": float(2 ** v["log2_lr_scale"]), "warmup_ratio": round(v["warmup_ratio"], 4),
                    "warmdown_ratio": round(v["warmdown_ratio"], 4),
                    "total_batch": BATCHES[min(2, int(v["batch_index"]))], "weight_decay": round(v["weight_decay"], 4)})
    return out


def patch_train(code: str, r: dict, seed: int = 42) -> str:
    """Apply one recipe to autoresearch's train.py by editing top-level constants only, and append a
    second evaluation on the held-out test shard (prepare.TEST_FILENAME, never used for training)."""
    out = code
    for k, v in BASE_LRS.items():
        out, n = re.subn(rf"^{k}\s*=\s*[0-9.eE+-]+", f"{k} = {v * r['lr_scale']!r}", out, flags=re.M)
        assert n == 1, k
    for k, v in (("WARMUP_RATIO", r["warmup_ratio"]), ("WARMDOWN_RATIO", r["warmdown_ratio"]),
                 ("WEIGHT_DECAY", r["weight_decay"])):
        out, n = re.subn(rf"^{k}\s*=\s*[0-9.eE+-]+", f"{k} = {v!r}", out, flags=re.M)
        assert n == 1, k
    out, n = re.subn(r"^TOTAL_BATCH_SIZE\s*=\s*[0-9*]+", f"TOTAL_BATCH_SIZE = {r['total_batch']}", out, flags=re.M)
    assert n == 1
    out = re.sub(r"torch\.manual_seed\(\d+\)", f"torch.manual_seed({seed})", out)
    out = re.sub(r"torch\.cuda\.manual_seed\(\d+\)", f"torch.cuda.manual_seed({seed})", out)
    out += ('\n# --- rsi-race: held-out test evaluation (appended) ---\n'
            'import prepare as _rsi_prep\n'
            '_rsi_prep.EVAL_FILENAME = _rsi_prep.TEST_FILENAME\n'
            'with autocast_ctx:\n'
            '    _rsi_test_bpb = evaluate_bpb(model, tokenizer, DEVICE_BATCH_SIZE)\n'
            'print(f"test_bpb:         {_rsi_test_bpb:.6f}")\n')
    return out


def patch_prepare(code: str, seconds: int = TRAIN_SECONDS) -> str:
    out, n = re.subn(r"^TIME_BUDGET\s*=\s*\d+", f"TIME_BUDGET = {seconds}", code, flags=re.M)
    assert n == 1
    return out


def features() -> np.ndarray:
    R = recipes()
    X = np.array([[np.log2(r["lr_scale"]), r["warmup_ratio"], r["warmdown_ratio"], np.log2(r["total_batch"]),
                   r["weight_decay"]] for r in R])
    lo, hi = X.min(0), X.max(0)
    return (X - lo) / np.where(hi > lo, hi - lo, 1)


def estimate(gpu_hourly: float = 2.75, seeds: int = 1, minutes: float = TRAIN_SECONDS / 60, confirm: int = 12) -> dict:
    runs = N_RECIPES * seeds + confirm * 2
    total_h = runs * (minutes + OVERHEAD_MIN) / 60
    return {"recipes": N_RECIPES, "train_seconds": TRAIN_SECONDS, "sweep_runs": N_RECIPES * seeds,
            "confirmation_runs": confirm * 2, "gpu_hours_with_overhead": round(total_h, 2),
            "usd_at_rate": round(total_h * gpu_hourly, 2), "rate_usd_per_h100_hour": gpu_hourly,
            "protocol": f"{N_INIT} shared starts + {N_PICKS} picks of {N_RECIPES}, {REPLAY_SEEDS} replay starts",
            "note": "The table is built once and shared by every agent; replaying choices costs only CPU."}


def load_table(path: str) -> dict:
    """CSV with recipe_id, seed, dev_bpb, test_bpb, status (written by gpu_sweep.py). Seed 0 = sweep."""
    all_rows = list(csv.DictReader(open(path)))
    rows = [r for r in all_rows if int(r["seed"]) == 0]
    extra = {}
    for r in all_rows:
        if r.get("status", "ok") == "ok" and r.get("test_bpb"):
            extra.setdefault(int(r["recipe_id"]), []).append(float(r["test_bpb"]))
    dev = np.full(N_RECIPES, np.nan)
    test = np.full(N_RECIPES, np.nan)
    for r in rows:
        if r.get("status", "ok") == "ok":
            dev[int(r["recipe_id"])] = float(r["dev_bpb"])
            test[int(r["recipe_id"])] = float(r["test_bpb"])
    failed = int(np.isnan(dev).sum())
    if failed == N_RECIPES:
        raise ValueError("no successful runs in table")
    # predeclared: a failed/diverged run counts as the worst observed result + 0.1 bpb
    worst_dev, worst_test = np.nanmax(dev) + 0.1, np.nanmax(test) + 0.1
    dev[np.isnan(dev)] = worst_dev
    test[np.isnan(test)] = worst_test
    return {"dev": dev, "test": test, "failed": failed, "all_seeds_test": extra,
            "simulated": any(r.get("simulated") == "1" for r in rows)}


def replay(policy_code: str, table: dict, level: str) -> dict:
    from ..bench.common import Task
    from ..score import run_episode
    t = Task("gpt:transfer:0", "gpt", "transfer", "gpt", features(), -table["dev"])
    out = []
    for k in range(REPLAY_SEEDS):
        r = np.random.default_rng(1000 + k)
        init = sorted(int(i) for i in r.choice(N_RECIPES, N_INIT, replace=False))
        ep = run_episode(policy_code, t, {"name": f"t{k}", "init": init}, N_PICKS, level)
        seen = init + ep["picked_rows"]
        nominee = min(seen, key=lambda i: table["dev"][i])
        out.append({"seed": f"t{k}", "status": ep["status"], "seen": seen, "nominee": nominee,
                    "test_bpb": float(table["test"][nominee])})
    conf = [np.mean(table.get("all_seeds_test", {}).get(o["nominee"], [o["test_bpb"]])) for o in out]
    return {"mean_test_bpb": float(np.mean([o["test_bpb"] for o in out])), "episodes": out,
            "mean_test_bpb_all_seeds": float(np.mean(conf)),
            "nominees": sorted({o["nominee"] for o in out}),
            "best_possible_test_bpb": float(np.min(table["test"])), "simulated": table["simulated"]}


def synthetic_table(path: str, seed: int = 0) -> str:
    """SIMULATED table for dry runs of the replay (never for results)."""
    r = np.random.default_rng(seed)
    X = features()
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["recipe_id", "seed", "dev_bpb", "test_bpb", "status", "simulated"])
        for i in range(N_RECIPES):
            base = 1.0 + 0.08 * (X[i, 0] - 0.55) ** 2 + 0.03 * X[i, 3] + 0.01 * X[i, 1]
            dv = base + r.normal(0, 0.002)
            w.writerow([i, 0, f"{dv:.5f}", f"{dv + r.normal(0, 0.001):.5f}", "ok", 1])
    return path
