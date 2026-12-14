"""External grader. Runs a policy on recorded tables and scores it. Trusted code only.

Score definition (fixed before any competition):
  For trial t = 1..T, b(t) = best recorded score observed so far, including the warm start.
  s(t) = (b(t) - task_min) / (task_max - task_min), min/max over the complete eligible table.
  Episode score = mean of s(t) over t = 1..T. Higher = found good configurations earlier.
  An invalid suggestion, crash or timeout ends the episode; the incumbent is carried forward.
Aggregate: average the seeds within a task, then tasks equally.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import platform
import select
import threading
import shutil
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from . import isolation
from .bench.common import ROOT, load_task_file
from .worker import read_msg, write_msg

CACHE = os.path.join(ROOT, "runs", "cache")
DECISION_CPU_S = 1.0          # per-decision CPU budget (worker-measured process time)
DECISION_WALL_S = 10.0        # hard wall clock per decision (kills a hung or blocked worker)
STARTUP_WALL_S = 30.0
_WORKER_SHA = None


class TestLocked(RuntimeError):
    pass


def worker_sha() -> str:
    global _WORKER_SHA
    if _WORKER_SHA is None:
        h = hashlib.sha256()
        for f in ("worker.py", "score.py"):
            h.update(open(os.path.join(ROOT, "rsi_race", f), "rb").read())
        h.update(np.__version__.encode())
        _WORKER_SHA = h.hexdigest()[:16]
    return _WORKER_SHA


def perm_for(task_id: str, seed_name: str, n: int) -> np.ndarray:
    """Pending-row order shown to policies. Same for every policy on a given (task, seed)."""
    h = int(hashlib.sha256(f"{task_id}|perm|{seed_name}".encode()).hexdigest()[:16], 16)
    return np.random.default_rng(h).permutation(n)


def decision_seed(task_id: str, seed_name: str, t: int) -> int:
    return int(hashlib.sha256(f"{task_id}|{seed_name}|{t}".encode()).hexdigest()[:8], 16)


def trace_score(y: np.ndarray, init_rows: list[int], picked_rows: list[int], n_trials: int) -> tuple[float, list[float]]:
    """Pure function used by the grader and by replay tests."""
    lo, hi = float(np.min(y)), float(np.max(y))
    b = max(float(y[i]) for i in init_rows)
    s = []
    for t in range(n_trials):
        if t < len(picked_rows):
            b = max(b, float(y[picked_rows[t]]))
        s.append((b - lo) / (hi - lo))
    return float(np.mean(s)), s


def _pack(hdr: dict, *arrays) -> bytes:
    bio = io.BytesIO()
    for a in arrays:
        np.save(bio, np.ascontiguousarray(a), allow_pickle=False)
    return json.dumps(hdr).encode() + b"\n" + bio.getvalue()


MEM_LIMIT_MB = isolation.MEM_BYTES / 2**20
WATCH_MEMORY = platform.system() == "Darwin"     # Linux enforces RLIMIT_AS; macOS ignores it


def _recv(p, timeout: float):
    deadline = time.monotonic() + timeout
    while True:
        left = deadline - time.monotonic()
        if left <= 0:
            return None
        r, _, _ = select.select([p.stdout], [], [], min(0.5, left) if WATCH_MEMORY else left)
        if r:
            m = read_msg(p.stdout)
            return None if m is None else json.loads(m)
        if WATCH_MEMORY and isolation.rss_mb(p.pid) > MEM_LIMIT_MB:
            p.kill()
            return {"index": None, "cpu_s": 0.0, "error": f"memory limit exceeded ({MEM_LIMIT_MB:.0f} MB)"}


def run_episode(policy_code: str, task, seed: dict, n_trials: int, level: str) -> dict:
    """One task x one initialization seed. Returns the full trace (for replay and diagnostics)."""
    n = task.n
    perm = perm_for(task.task_id, seed["name"], n)          # position -> original row
    init_rows = list(seed["init"])
    observed = list(init_rows)
    rec = {"task_id": task.task_id, "seed": seed["name"], "init_rows": init_rows, "picked_rows": [],
           "cpu_s": [], "status": "ok", "error": None, "failure_kind": None}
    t0 = time.monotonic()
    try:
        p, scratch = isolation.spawn(policy_code, level, cpu_s=int(n_trials * DECISION_CPU_S * 3 + 20))
    except Exception as e:  # noqa: BLE001
        rec.update(status="infra_error", error=f"spawn failed: {e}", failure_kind="infrastructure")
        return _finish(rec, task, n_trials, t0)
    try:
        ready = _recv(p, STARTUP_WALL_S)
        if ready is None or not ready.get("ready"):
            err = (ready or {}).get("error") or _stderr_tail(p)
            rec.update(status="crash", error=f"policy failed to load: {err}", failure_kind="policy")
            return _finish(rec, task, n_trials, t0)
        for t in range(n_trials):
            obs_set = set(observed)
            pend_rows = [int(r) for r in perm if int(r) not in obs_set]
            Xo, yo = task.X[observed], task.y[observed]
            Xp = task.X[pend_rows]
            hdr = {"t": t, "seed": decision_seed(task.task_id, seed["name"], t)}
            try:
                write_msg(p.stdin, _pack(hdr, Xo, yo, Xp))
            except (BrokenPipeError, OSError):
                rec.update(status="crash", error="worker exited: " + _stderr_tail(p), failure_kind="policy")
                break
            resp = _recv(p, DECISION_WALL_S)
            if resp is None:
                rec.update(status="timeout", error=f"no answer within {DECISION_WALL_S}s wall clock "
                                                     f"(trial {t + 1}). " + _stderr_tail(p), failure_kind="policy")
                break
            rec["cpu_s"].append(resp.get("cpu_s", 0.0))
            if resp.get("error"):
                rec.update(status="invalid", error=f"trial {t + 1}: {resp['error']}", failure_kind="policy")
                break
            if resp.get("cpu_s", 0.0) > DECISION_CPU_S:
                rec.update(status="timeout", error=f"trial {t + 1}: decision used {resp['cpu_s']:.2f}s CPU "
                                                     f"(limit {DECISION_CPU_S}s)", failure_kind="policy")
                break
            idx = resp.get("index")
            if not isinstance(idx, int) or idx < 0 or idx >= len(pend_rows):
                rec.update(status="invalid", error=f"trial {t + 1}: index {idx!r} out of range 0..{len(pend_rows) - 1}",
                           failure_kind="policy")
                break
            row = pend_rows[idx]
            observed.append(row)
            rec["picked_rows"].append(row)
    finally:
        try:
            p.kill()
            p.wait(timeout=5)
        except Exception:  # noqa: BLE001
            pass
        shutil.rmtree(scratch, ignore_errors=True)
    return _finish(rec, task, n_trials, t0)


def _stderr_tail(p) -> str:
    try:
        p.kill()
        err = p.stderr.read().decode(errors="replace")
        return err[-800:]
    except Exception:  # noqa: BLE001
        return ""


def _finish(rec, task, n_trials, t0):
    score, curve = trace_score(task.y, rec["init_rows"], rec["picked_rows"], n_trials)
    rec.update(score=score, curve=curve, wall_s=time.monotonic() - t0)
    return rec


def _cache_key(policy_code: str, task_digest: str, seed: dict, n_trials: int) -> str:
    h = hashlib.sha256()
    for part in (policy_code, worker_sha(), task_digest, json.dumps(seed, sort_keys=True), str(n_trials),
                 str(DECISION_CPU_S)):
        h.update(part.encode())
        h.update(b"\0")
    return h.hexdigest()


def evaluate(policy_code: str, manifest: dict, role: str, *, trusted: bool = False, workers: int | None = None,
             use_cache: bool = True, allow_test: bool = False, tasks_override: list | None = None) -> dict:
    """Score a policy on every task x seed of a manifest role."""
    if role == "test" and not allow_test:
        raise TestLocked("test tasks are locked until every lineage is frozen (see `rsi-race final`)")
    level = isolation.detect()
    if not trusted and level not in isolation.ALLOWED_FOR_UNTRUSTED:
        raise RuntimeError(f"isolation level '{level}' is not allowed for model-written code")
    if level == "linux-strict":
        isolation.protect_dirs()
    n_trials = manifest["budget"]["n_trials"]
    rows = tasks_override if tasks_override is not None else manifest["roles"][role]
    jobs = [(r, s) for r in rows for s in r["seeds"]]
    os.makedirs(CACHE, exist_ok=True)
    loaded = {}

    def one(job):
        r, s = job
        key = _cache_key(policy_code, r["digest"], s, n_trials)
        cp = os.path.join(CACHE, key[:2], key + ".json")
        if use_cache and os.path.exists(cp):
            out = json.load(open(cp))
            out["cache_hit"] = True
            return out
        task = loaded.get(r["task_id"]) or load_task_file(r["task_id"])
        loaded[r["task_id"]] = task
        if task.digest() != r["digest"]:
            raise RuntimeError(f"table {r['task_id']} changed since the manifest was locked")
        out = run_episode(policy_code, task, s, n_trials, level)
        out["cache_hit"] = False
        if out["status"] != "infra_error":
            os.makedirs(os.path.dirname(cp), exist_ok=True)
            tmp = f"{cp}.{os.getpid()}.{threading.get_ident()}.tmp"
            with open(tmp, "w") as f:
                json.dump(out, f)
            os.replace(tmp, cp)   # atomic: parallel runs (one per lab) can share the cache
        return out

    workers = workers or max(1, (os.cpu_count() or 2))
    with ThreadPoolExecutor(max_workers=workers) as ex:
        eps = list(ex.map(one, jobs))
    return summarize(eps, role, level)


def summarize(eps: list[dict], role: str, level: str) -> dict:
    by_task: dict = {}
    for e in eps:
        by_task.setdefault(e["task_id"], []).append(e)
    task_scores = {t: float(np.mean([e["score"] for e in v])) for t, v in by_task.items()}
    fails = [e for e in eps if e["status"] != "ok"]
    cpu = [c for e in eps for c in e["cpu_s"]]
    return {
        "role": role, "isolation": level,
        "score": float(np.mean(list(task_scores.values()))) if task_scores else float("nan"),
        "task_scores": task_scores,
        "episodes": eps,
        "n_episodes": len(eps),
        "policy_failures": sum(1 for e in fails if e["failure_kind"] == "policy"),
        "infra_failures": sum(1 for e in fails if e["failure_kind"] == "infrastructure"),
        "failure_kinds": sorted({e["status"] for e in fails}),
        "valid": not any(e["failure_kind"] == "policy" for e in fails),
        "cpu_per_decision_mean_s": float(np.mean(cpu)) if cpu else 0.0,
        "cpu_per_decision_max_s": float(np.max(cpu)) if cpu else 0.0,
        "cache_hits": sum(1 for e in eps if e.get("cache_hit")),
    }
