"""Outer loop (trusted, immutable to contestants).

One lineage = 5 rewrite requests:
  G1 (shared)  -> forked into both branches (identical G1 by construction)
  G2-recursive, G2-fixed, G3-recursive, G3-fixed
Recursive branch: the ACTIVE strategy is the accepted researcher.md.
Fixed-designer branch: the ACTIVE strategy is always G0's researcher.md; proposed strategies are
archived, never activated. Both branches carry forward their own accepted policy and receive the
same format of development evidence. Three scheduled attempts per branch even after rejections.

Promotion: valid on every selection episode AND mean selection score > parent's + THRESHOLD.
Only "promoted / rejected (+ reason)" and dev diagnostics flow back to the next request.
Every request, reply, parse, evaluation and decision is saved; the run resumes from disk.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import random
import time

from . import parse as P
from . import prompt as PR
from . import score as S
from .bench.common import ROOT, load_task_file

THRESHOLD = 0.001
N_GENERATIONS = 5
STEPS = [(f"G{g}", "recursive", g) for g in range(1, N_GENERATIONS + 1)]
MAX_INFRA_RETRIES = 4
INFRA_BACKOFF_S = (20, 60, 180, 300)   # waits between re-issues (laptop sleep, wifi drop, rate limit)


def sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def g0_files() -> tuple[str, str]:
    d = os.path.join(ROOT, "agents", "g0")
    return open(os.path.join(d, "policy.py")).read(), open(os.path.join(d, "researcher.md")).read()


class Lineage:
    def __init__(self, run_dir: str, model_key: str, idx: int, client, manifest: dict, cfg: dict, evaluator=None):
        self.dir = os.path.join(run_dir, model_key, f"L{idx}")
        os.makedirs(os.path.join(self.dir, "attempts"), exist_ok=True)
        self.model_key, self.idx, self.client, self.m, self.cfg = model_key, idx, client, manifest, cfg
        self.evaluate = evaluator or self._evaluate
        self.state_path = os.path.join(self.dir, "state.json")
        self.events_path = os.path.join(self.dir, "events.jsonl")
        self.state = json.load(open(self.state_path)) if os.path.exists(self.state_path) else self._init_state()
        if self.state.get("blocked"):   # re-running the same command resumes a step blocked by infrastructure
            self.log(event="resumed_after_block", blocked=self.state.pop("blocked"))
            self._save()
        dev_ids = sorted(r["task_id"] for r in manifest["roles"]["dev"])
        self.alias = {t: f"D{i + 1:02d}" for i, t in enumerate(dev_ids)}

    # ---------------------------------------------------------------------------------------
    def _init_state(self) -> dict:
        pol, strat = g0_files()
        files = {sha(pol): pol, sha(strat): strat}
        g0_sel = self.evaluate(pol, "selection", trusted=True)
        base = {"policy": sha(pol), "strategy": sha(strat), "sel_score": g0_sel["score"], "history": [],
                "last_attempt": None, "effective_changes": 0, "strategy_activations": 0}
        st = {"model": self.model_key, "lineage": self.idx, "manifest_sha": self.m["manifest_sha"],
              "threshold": THRESHOLD, "g0": {"policy": sha(pol), "strategy": sha(strat), "sel_score": g0_sel["score"]},
              "branches": {"recursive": copy.deepcopy(base)},
              "done": [], "files": files, "flags": {"model_switch": False, "tool_use": 0, "refusals": 0,
                                                    "infra_retries": 0, "interrupted": 0},
              "simulated": bool(getattr(self.client, "simulated", False)), "created": time.time()}
        self._save(st)
        return st

    def _save(self, st=None):
        st = st or self.state
        tmp = self.state_path + ".tmp"
        json.dump(st, open(tmp, "w"), indent=1)
        os.replace(tmp, self.state_path)

    def log(self, **ev):
        ev["ts"] = time.time()
        with open(self.events_path, "a") as f:
            f.write(json.dumps(ev) + "\n")

    def _evaluate(self, code: str, role: str, trusted: bool = False) -> dict:
        return S.evaluate(code, self.m, role, trusted=trusted, workers=self.cfg.get("workers"))

    def file(self, h: str) -> str:
        return self.state["files"][h]

    # ---------------------------------------------------------------------------------------
    def run(self) -> dict:
        for step in STEPS:
            name = f"{step[0]}-{step[1]}"
            if name in self.state["done"]:
                continue
            ok = self._step(*step)
            if not ok:
                return self.state
        self.state["complete"] = True
        self._save()
        return self.state

    def _step(self, gen_name: str, branch: str, gen: int) -> bool:
        name = f"{gen_name}-{branch}"
        src = "recursive" if branch == "shared" else branch
        b = self.state["branches"][src]
        parent_pol, active_strat = self.file(b["policy"]), self.file(b["strategy"])
        adir = os.path.join(self.dir, "attempts", name)
        os.makedirs(adir, exist_ok=True)

        # Evidence: dev evaluation of the current parent + last attempt of this branch.
        dev = PR.annotate_dev(self.evaluate(parent_pol, "dev", trusted=(b["policy"] == self.state["g0"]["policy"])),
                              load_task_file)
        evidence = PR.evidence_summary(dev, self.alias, b["last_attempt"], b["history"], b.get("attempt_notes", []))
        request = PR.build_request(parent_pol, active_strat, evidence, self.m["budget"], S.DECISION_CPU_S)
        req_hash = sha(request)
        open(os.path.join(adir, "request.md"), "w").write(request)

        reply_path = os.path.join(adir, "reply.txt")
        meta_path = os.path.join(adir, "client.json")
        if os.path.exists(reply_path) and os.path.exists(meta_path) and \
                json.load(open(meta_path)).get("request_sha") == req_hash:
            meta = json.load(open(meta_path))
            text = open(reply_path).read()
            self.log(event="reply_reused_on_resume", step=name, request_sha=req_hash)
        else:
            if os.path.exists(os.path.join(adir, "started")):
                self.state["flags"]["interrupted"] += 1
                self.log(event="infra_interrupted", step=name, note="previous request did not finish; re-issuing")
            open(os.path.join(adir, "started"), "w").write(req_hash)
            self.log(event="request_started", step=name, request_sha=req_hash, parent_policy=b["policy"],
                     active_strategy=b["strategy"], branch=branch)
            res = None
            started_at = time.time()
            for attempt in range(MAX_INFRA_RETRIES + 1):
                res = self.client.propose(request, os.path.join(adir, f"client_{attempt}"),
                                          {"gen": gen, "branch": branch, "model": self.model_key})
                if res.infra_error is None:
                    break
                self.state["flags"]["infra_retries"] += 1
                self.log(event="infra_error", step=name, error=res.infra_error, attempt=attempt)
                if attempt < MAX_INFRA_RETRIES:
                    time.sleep(INFRA_BACKOFF_S[min(attempt, len(INFRA_BACKOFF_S) - 1)])
            meta = {k: v for k, v in res.__dict__.items() if k != "text"}
            meta["request_sha"] = req_hash
            meta["model_switched"] = res.model_switched
            meta["started_at"] = started_at
            meta["request_chars"] = len(request)
            meta["reply_chars"] = len(res.text or "")
            if res.infra_error is not None:
                json.dump(meta, open(os.path.join(adir, "client_failed.json"), "w"), indent=1)
                self.log(event="blocked_infra", step=name, error=res.infra_error)
                self.state["blocked"] = {"step": name, "error": res.infra_error}
                self._save()
                return False
            text = res.text or ""
            open(reply_path, "w").write(text)
            json.dump(meta, open(meta_path, "w"), indent=1)
        if meta.get("model_switched"):
            self.state["flags"]["model_switch"] = True
        self.state["flags"]["tool_use"] += int(meta.get("tool_events", 0))

        # Parse + validate + evaluate
        rec = {"step": name, "gen": gen, "branch": branch, "request_sha": req_hash,
               "parent_policy": b["policy"], "active_strategy": b["strategy"],
               "client": {k: meta.get(k) for k in ("client", "client_version", "model_requested", "model_reported",
                                                   "effort", "duration_s", "usage", "tool_events", "model_switched",
                                                   "simulated", "started_at", "request_chars", "reply_chars",
                                                   "refusal")}}
        cand = None
        try:
            prop = P.parse(text)
            problem = P.validate(prop)
            if problem:
                rec.update(status="invalid", reason=f"rejected before running: {problem}")
            else:
                cand = prop
        except P.ParseError as e:
            refusal = _looks_like_refusal(text)
            if refusal:
                self.state["flags"]["refusals"] += 1
            rec.update(status="refusal" if refusal else "invalid", reason=f"reply could not be parsed: {e}")
        cand_dev = None
        if cand is not None:
            for fname, body in (("policy.py", cand.policy), ("researcher.md", cand.strategy),
                                ("rationale.txt", cand.rationale + "\n\nPREDICTION: " + cand.prediction)):
                open(os.path.join(adir, fname), "w").write(body)
            self.state["files"][sha(cand.policy)] = cand.policy
            self.state["files"][sha(cand.strategy)] = cand.strategy
            rec.update(proposed_policy=sha(cand.policy), proposed_strategy=sha(cand.strategy),
                       rationale=cand.rationale, prediction=cand.prediction,
                       format_flags=getattr(cand, "flags", []))
            cand_dev = self.evaluate(cand.policy, "dev")
            sel = self.evaluate(cand.policy, "selection")
            rec.update(dev_score=cand_dev["score"], sel_score=sel["score"], sel_valid=sel["valid"],
                       sel_policy_failures=sel["policy_failures"], sel_infra_failures=sel["infra_failures"],
                       cpu_mean=sel["cpu_per_decision_mean_s"])
            if sel["infra_failures"] or cand_dev["infra_failures"]:
                # Infrastructure, not the model: stop here and resume later; the saved reply is reused.
                self.log(event="blocked_infra_eval", step=name)
                self.state["blocked"] = {"step": name, "error": "evaluation infrastructure failed"}
                self._save()
                return False
            elif not cand_dev["valid"]:
                # Only DEV errors are ever shown to the next request (never selection details).
                derr = next((e for e in cand_dev["episodes"] if e.get("error")), None)
                rec.update(status="invalid", reason="failed on development tasks: " +
                           (f"{self.alias.get(derr['task_id'], 'D??')}: {derr['status']}: {derr['error'][:300]}" if derr else "error"))
            elif not sel["valid"]:
                rec.update(status="invalid", reason="ran on development tasks but failed on held-out selection tasks "
                                                    "(crash, timeout or invalid index); no details are disclosed")
            elif sel["score"] > b["sel_score"] + THRESHOLD:
                rec.update(status="promoted", reason="beat the current policy on held-out selection tasks")
            else:
                rec.update(status="rejected", reason="valid but did not beat the current policy on held-out selection tasks")
            if int(meta.get("tool_events") or 0) > 0 and rec["status"] in ("promoted", "rejected"):
                # Pre-registered: answers must be text only for every lab. A proposal produced with tool calls
                # (e.g. running code in Codex or Antigravity) is not eligible, whatever its score.
                rec.update(status="tool_violation", reason="the session ran tools or commands; text-only answers are "
                                                           "required, so this proposal is not eligible")
        promoted = rec["status"] == "promoted"

        # Apply decision
        targets = [branch]
        for tb in targets:
            bb = self.state["branches"][tb]
            if promoted:
                bb["policy"] = sha(cand.policy)
                bb["sel_score"] = rec["sel_score"]
                bb["effective_changes"] += 1
                if tb == "recursive" and sha(cand.strategy) != bb["strategy"]:
                    bb["strategy"] = sha(cand.strategy)
                    bb["strategy_activations"] += 1
            bb["history"].append({"gen": gen, "status": rec["status"]})
            bb["last_attempt"] = {"status": rec["status"], "reason": rec.get("reason", ""),
                                  "dev": _slim(cand_dev) if cand_dev else None}
            # Same short memory of what was tried, in both arms: the branch's own previous attempts.
            bb.setdefault("attempt_notes", []).append({
                "gen": gen, "status": rec["status"],
                "rationale": (cand.rationale[:400] if cand else ""), "prediction": (cand.prediction[:200] if cand else ""),
                "dev_score": rec.get("dev_score")})
            bb.setdefault("accepted_by_gen", {})[str(gen)] = {"policy": bb["policy"], "strategy": bb["strategy"]}
        rec["accepted_next"] = {tb: {"policy": self.state["branches"][tb]["policy"],
                                     "strategy": self.state["branches"][tb]["strategy"]} for tb in targets}
        json.dump(rec, open(os.path.join(adir, "decision.json"), "w"), indent=1)
        self.log(event="decision", **{k: v for k, v in rec.items() if k not in ("rationale", "prediction")})
        self.state["done"].append(name)
        self._save()
        return True


def _slim(ev: dict) -> dict:
    keep = ("score", "task_scores", "policy_failures", "infra_failures", "valid")
    out = {k: ev[k] for k in keep}
    out["episodes"] = [{k: e.get(k) for k in ("task_id", "seed", "status", "error")} for e in ev["episodes"] if e.get("error")]
    return out


def _looks_like_refusal(text: str) -> bool:
    t = (text or "").lower()[:2000]
    return "=== file:" not in t and any(p in t for p in ("i can't help", "i cannot help", "i won't", "i'm not able to",
                                                          "i am not able to", "can't assist", "cannot assist"))


def run_all(run_dir: str, manifest: dict, clients: dict, lineages: int, cfg: dict, order_seed: int = 0,
            evaluator=None, extra: dict | None = None) -> dict:
    """Interleave lineages generation by generation in a seeded random model order."""
    os.makedirs(run_dir, exist_ok=True)
    jobs = [(k, i) for k in clients for i in range(lineages)]
    random.Random(order_seed).shuffle(jobs)
    rj = os.path.join(run_dir, "run.json")
    meta = {"order": jobs, "manifest": manifest["name"], "manifest_sha": manifest["manifest_sha"], "threshold": THRESHOLD,
            "simulated": any(getattr(c, "simulated", False) for c in clients.values()), "cfg": cfg, **(extra or {})}
    import fcntl
    with open(rj + ".lock", "w") as lk:      # parallel lab terminals share this file
        fcntl.flock(lk, fcntl.LOCK_EX)
        if os.path.exists(rj):
            old = json.load(open(rj))
            for k in ("manifest_sha", "threshold", "simulated", "headline"):
                if old.get(k) != meta.get(k):
                    raise RuntimeError(f"run.json mismatch on {k}: {old.get(k)} != {meta.get(k)}")
            meta["order"] = old["order"] + [j for j in jobs if j not in [tuple(x) for x in old["order"]]]
            meta["final_split"] = old.get("final_split", meta.get("final_split"))
        tmp = rj + f".{os.getpid()}.tmp"
        json.dump(meta, open(tmp, "w"), indent=1)
        os.replace(tmp, rj)
    lins = {(k, i): Lineage(run_dir, k, i, clients[k], manifest, cfg, evaluator) for k, i in jobs}
    for step in STEPS:
        name = f"{step[0]}-{step[1]}"
        for key in jobs:
            L = lins[key]
            if name in L.state["done"] or L.state.get("blocked"):
                continue
            print(f"[run] {key[0]} L{key[1]} {name}", flush=True)
            L._step(*step)
    for L in lins.values():
        if all(f"{s[0]}-{s[1]}" in L.state["done"] for s in STEPS):
            L.state["complete"] = True
            L._save()
    return {f"{k}/L{i}": lins[(k, i)].state for k, i in jobs}
