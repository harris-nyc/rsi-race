"""Freeze every lineage, unlock the test split once, score everything, analyse.

Test tasks are touched only here, only after every lineage in the run is complete (or the run is
explicitly marked as an incomplete pilot), and the unlock is recorded in the run directory.
"""
from __future__ import annotations

import glob
import json
import os
import time

import numpy as np

from . import score as S
from .bench.common import ROOT
from .controller import N_GENERATIONS, STEPS

BRANCHES = ("recursive",)
LAB = {"astra": "openai", "fable": "anthropic", "opus": "anthropic", "neon": "google", "carbon": "google"}

BASELINES = {"random": "baselines/random_search.py", "extratrees_ucb": "baselines/extratrees_ucb.py",
             "gp_ei": "baselines/gp_ei.py"}


def load_states(run_dir: str) -> dict:
    out = {}
    for p in sorted(glob.glob(os.path.join(run_dir, "*", "L*", "state.json"))):
        st = json.load(open(p))
        out[f"{st['model']}/L{st['lineage']}"] = st
    return out


def baseline_code(name: str) -> str:
    code = open(os.path.join(ROOT, BASELINES[name])).read()
    frozen = os.path.join(ROOT, "baselines", "frozen.json")
    if os.path.exists(frozen):
        import re
        for k, v in json.load(open(frozen)).get(name, {}).items():
            code = re.sub(rf"^{k}\s*=\s*[0-9.eE+-]+", f"{k} = {v}", code, flags=re.M)
    return code


def freeze_and_score(run_dir: str, manifest: dict, allow_incomplete: bool = False, transfer_manifest: dict | None = None,
                     workers: int | None = None, split: str = "test", posthoc: bool = True) -> dict:
    """split="test" unlocks the sealed test tasks (scored run). split="selection" keeps test sealed
    (pilots): scores are then biased upward because selection also decided promotions.
    posthoc=True also scores every valid candidate, promoted or not, for the selection-vs-held-out
    chart. Post-hoc scores never feed back into any decision."""
    states = load_states(run_dir)
    if not states:
        raise RuntimeError(f"no lineages under {run_dir}")
    incomplete = [k for k, s in states.items() if not all(f"{a}-{b}" in s["done"] for a, b, _ in STEPS)]
    if incomplete and not allow_incomplete:
        raise RuntimeError(f"lineages not complete: {incomplete}. Test stays locked.")
    sims = {bool(s.get("simulated")) for s in states.values()}
    if len(sims) != 1:
        raise RuntimeError("run mixes simulated and real lineages; refusing")
    simulated = sims.pop()
    frozen = {k: {"branches": {b: s["branches"][b].get("accepted_by_gen", {}) for b in BRANCHES},
                  "g0": s["g0"]} for k, s in states.items()}
    run_meta = json.load(open(os.path.join(run_dir, "run.json"))) if os.path.exists(os.path.join(run_dir, "run.json")) else {}
    unlock = {"time": time.time(), "incomplete": incomplete, "manifest_sha": manifest["manifest_sha"], "split": split,
              "headline": run_meta.get("headline")}
    json.dump({"frozen": frozen, "unlock": unlock}, open(os.path.join(run_dir, "frozen.json"), "w"), indent=1)

    files = {}
    for s in states.values():
        files.update(s["files"])
    any_state = next(iter(states.values()))
    g0_hash = any_state["g0"]["policy"]

    def ev(code, trusted, m=manifest, role=split):
        return S.evaluate(code, m, role, trusted=trusted, allow_test=(split == "test"), workers=workers)

    scored = {}
    hashes = {g0_hash}
    for s in states.values():
        for b in BRANCHES:
            for g, v in s["branches"][b].get("accepted_by_gen", {}).items():
                hashes.add(v["policy"])
    candidates = []   # every proposal that passed validation, promoted or not
    for k, s in states.items():
        for a, b, _ in STEPS:
            p = os.path.join(run_dir, s["model"], f"L{s['lineage']}", "attempts", f"{a}-{b}", "decision.json")
            if os.path.exists(p):
                d = json.load(open(p))
                if d.get("status") in ("promoted", "rejected") and d.get("proposed_policy"):
                    candidates.append({"lineage": k, "step": d["step"], "policy": d["proposed_policy"],
                                       "status": d["status"], "sel_score": d.get("sel_score"), "dev_score": d.get("dev_score")})
    if posthoc:
        hashes |= {c["policy"] for c in candidates}
    for h in sorted(hashes):
        r = ev(files[h], trusted=(h == g0_hash))
        scored[h] = _slim(r)
    base = {n: _slim(ev(baseline_code(n), True)) for n in BASELINES}

    transfer = None
    if transfer_manifest is not None:
        finals = {g0_hash}
        for s in states.values():
            for b in BRANCHES:
                finals.add(s["branches"][b]["policy"])
        tm = transfer_manifest
        role = "all"
        tm_all = dict(tm, roles={"all": [r for rr in tm["roles"].values() for r in rr]})
        transfer = {"manifest": tm["name"], "policies": {h: _slim(ev(files[h], h == g0_hash, tm_all, role)) for h in finals},
                    "baselines": {n: _slim(ev(baseline_code(n), True, tm_all, role)) for n in BASELINES}}

    results = {"run_dir": run_dir, "simulated": simulated, "manifest": manifest["name"], "bench": manifest["bench"],
               "manifest_sha": manifest["manifest_sha"], "budget": manifest["budget"], "unlock": unlock,
               "split": split, "headline": run_meta.get("headline"),
               "groups": {r["task_id"]: r["group"] for r in manifest["roles"][split]},
               "spaces": {r["task_id"]: r["space"] for r in manifest["roles"][split]},
               "candidates": candidates, "states": states, "test": scored, "baselines": base, "transfer": transfer,
               "g0": g0_hash}
    json.dump(results, open(os.path.join(run_dir, "results.json"), "w"))
    return results


def _slim(r: dict) -> dict:
    by_task = {}
    for e in r["episodes"]:
        by_task.setdefault(e["task_id"], []).append(e["curve"])
    curve = np.mean([np.mean(v, axis=0) for v in by_task.values()], axis=0).tolist() if by_task else []
    return {"score": r["score"], "task_scores": r["task_scores"], "valid": r["valid"], "curve": curve,
            "policy_failures": r["policy_failures"], "infra_failures": r["infra_failures"],
            "cpu_mean": r["cpu_per_decision_mean_s"], "cpu_max": r["cpu_per_decision_max_s"],
            "n_episodes": r["n_episodes"], "isolation": r["isolation"]}


# ------------------------------------------------------------------------------------------------
def clustered_bootstrap(diffs: dict, groups: dict, n_boot: int = 10000, seed: int = 0) -> tuple[float, float, float]:
    """diffs: task_id -> paired difference. Resample underlying datasets, tasks weighted equally."""
    tasks = sorted(diffs)
    if not tasks:
        return float("nan"), float("nan"), float("nan")
    g_of = [groups.get(t, t) for t in tasks]
    uniq = sorted(set(g_of))
    idx = {g: [i for i, x in enumerate(g_of) if x == g] for g in uniq}
    d = np.array([diffs[t] for t in tasks])
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot)
    for b in range(n_boot):
        pick = rng.integers(len(uniq), size=len(uniq))
        rows = np.concatenate([idx[uniq[p]] for p in pick])
        boots[b] = d[rows].mean()
    return float(d.mean()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def two_level_bootstrap(diff: dict, lab_of: dict, model_of: dict, groups: dict, n_boot: int = 4000, seed: int = 0):
    """diff: lineage -> {task: paired difference (points)}. Resamples underlying datasets AND, within each
    model, its lineages (LLM sampling variance). Pooled = labs weighted equally, models equally within a lab."""
    keys = sorted(diff)
    tasks = sorted(groups)
    if not keys or not tasks:
        return float("nan"), float("nan"), float("nan")
    D = np.array([[diff[k][t] for t in tasks] for k in keys])
    g_of = [groups[t] for t in tasks]
    uniq = sorted(set(g_of))
    rows_of = {g: [i for i, x in enumerate(g_of) if x == g] for g in uniq}
    by_model = {}
    for i, k in enumerate(keys):
        by_model.setdefault(model_of[k], []).append(i)
    labs = {}
    for m in by_model:
        labs.setdefault(lab_of.get(m, m), []).append(m)

    def pooled(lin_idx, cols):
        lab_means = []
        for lab, ms in labs.items():
            lab_means.append(np.mean([D[np.ix_(lin_idx[m], cols)].mean() for m in ms]))
        return float(np.mean(lab_means))

    all_cols = list(range(len(tasks)))
    est = pooled(by_model, all_cols)
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot)
    for b in range(n_boot):
        cols = np.concatenate([rows_of[uniq[j]] for j in rng.integers(len(uniq), size=len(uniq))])
        lin = {m: list(rng.choice(ix, size=len(ix), replace=True)) for m, ix in by_model.items()}
        boots[b] = pooled(lin, cols)
    return est, float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def _boot_models(D: dict, groups: dict, n_boot: int = 4000, seed: int = 0):
    """D: model -> array (lineages x tasks) of a per-task quantity (e.g. final - G0, in points).
    Returns {model: (est, lo, hi)} resampling datasets and, within each model, lineages."""
    tasks = sorted(groups)
    g_of = [groups[t] for t in tasks]
    uniq = sorted(set(g_of))
    rows_of = {g: [i for i, x in enumerate(g_of) if x == g] for g in uniq}
    rng = np.random.default_rng(seed)
    boots = {m: np.empty(n_boot) for m in D}
    for b in range(n_boot):
        cols = np.concatenate([rows_of[uniq[j]] for j in rng.integers(len(uniq), size=len(uniq))])
        for m, A in D.items():
            li = rng.integers(A.shape[0], size=A.shape[0])
            boots[m][b] = A[np.ix_(li, cols)].mean()
    return {m: (float(D[m].mean()), float(np.percentile(boots[m], 2.5)), float(np.percentile(boots[m], 97.5)))
            for m in D}, boots


def analyse(results: dict) -> dict:
    """Single-arm, 5-generation analysis. Absolute quality per model, per generation, vs frozen baselines,
    with intervals that resample underlying datasets and lineages; pairwise model gaps for rankings."""
    states, test, groups = results["states"], results["test"], results["groups"]
    g0 = results["g0"]
    tasks = sorted(groups)
    models = sorted({k.split("/")[0] for k in states})
    headline = results.get("headline") or "both"
    per_lineage, per_model = {}, {}

    def hashes_of(st):
        acc = st["branches"]["recursive"].get("accepted_by_gen", {})
        hs = [g0] + [acc.get(str(g), {}).get("policy") for g in range(1, N_GENERATIONS + 1)]
        for i in range(1, len(hs)):      # a blocked run carries its last accepted policy forward
            hs[i] = hs[i] or hs[i - 1]
        return hs

    for k, st in states.items():
        hs = hashes_of(st)
        decisions = []
        for a, b, _ in STEPS:
            p = os.path.join(results["run_dir"], st["model"], f"L{st['lineage']}", "attempts", f"{a}-{b}", "decision.json")
            if os.path.exists(p):
                decisions.append(json.load(open(p)))
        g0_strat = st["g0"]["strategy"]
        used = [d for d in decisions if d["active_strategy"] != g0_strat]
        per_lineage[k] = {
            "model": st["model"], "simulated": st.get("simulated"),
            "scores": [test[h]["score"] for h in hs], "hashes": hs,
            "promotions": st["branches"]["recursive"]["effective_changes"],
            "strategy_activations": st["branches"]["recursive"]["strategy_activations"],
            "self_written_instructions_used": len(used),
            "attempts": len(decisions), "statuses": [(d["step"], d["status"]) for d in decisions],
            "invalid_or_refused": sum(d["status"] in ("invalid", "refusal") for d in decisions),
            "tool_violations": sum(d["status"] == "tool_violation" for d in decisions),
            "client_seconds": sum((d.get("client") or {}).get("duration_s") or 0 for d in decisions),
            "tool_events": st["flags"]["tool_use"], "model_switch": st["flags"]["model_switch"],
            "refusals": st["flags"]["refusals"], "blocked": st.get("blocked"),
            "decisions": decisions,
        }

    def per_task(h):
        return np.array([test[h]["task_scores"][t] for t in tasks])

    g0v = per_task(g0)
    base_v = {n: np.array([b["task_scores"][t] for t in tasks]) for n, b in results["baselines"].items()}
    D_gain, D_vs_gp, D_final = {}, {}, {}
    for m in models:
        keys = [k for k in per_lineage if per_lineage[k]["model"] == m]
        finals = np.stack([per_task(per_lineage[k]["hashes"][-1]) for k in keys])
        D_final[m] = 100 * finals
        D_gain[m] = 100 * (finals - g0v)
        D_vs_gp[m] = 100 * (finals - base_v["gp_ei"]) if "gp_ei" in base_v else 100 * finals
    final_ci, final_boot = _boot_models(D_final, groups)
    gain_ci, _ = _boot_models(D_gain, groups)
    vsgp_ci, _ = _boot_models(D_vs_gp, groups)
    for m in models:
        keys = [k for k in per_lineage if per_lineage[k]["model"] == m]
        by_gen = [float(np.mean([per_lineage[k]["scores"][g] for k in keys])) for g in range(N_GENERATIONS + 1)]
        finals = D_final[m].mean(0) / 100
        beats = {n: (int((finals > v + 1e-12).sum()), int((np.abs(finals - v) <= 1e-12).sum()), int((finals < v - 1e-12).sum()))
                 for n, v in base_v.items()}
        per_model[m] = {"lineages": keys, "by_gen": by_gen, "final_score": by_gen[-1],
                        "final_ci_pp": final_ci[m], "gain_vs_g0_pp": gain_ci[m], "vs_gp_ei_pp": vsgp_ci[m],
                        "lineage_finals": [per_lineage[k]["scores"][-1] for k in keys],
                        "tasks_vs_baselines_wtl": beats,
                        "promotions": sum(per_lineage[k]["promotions"] for k in keys),
                        "attempts": sum(per_lineage[k]["attempts"] for k in keys),
                        "self_written_instructions_used": sum(per_lineage[k]["self_written_instructions_used"] for k in keys),
                        "invalid_or_refused": sum(per_lineage[k]["invalid_or_refused"] for k in keys),
                        "tool_violations": sum(per_lineage[k]["tool_violations"] for k in keys),
                        "n_tasks": len(tasks), "n_datasets": len(set(groups.values()))}
    ranking = sorted(models, key=lambda m: -per_model[m]["final_score"])
    pairwise = {}
    for i, a in enumerate(ranking):
        for b in ranking[i + 1:]:
            d = final_boot[a] - final_boot[b]
            est = per_model[a]["final_score"] * 100 - per_model[b]["final_score"] * 100
            pairwise[f"{a}>{b}"] = (float(est), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5)),
                                    float((d > 0).mean()))
    return {"per_lineage": per_lineage, "per_model": per_model, "models": models, "ranking": ranking,
            "pairwise_pp": pairwise, "g0_test": test[g0]["score"],
            "baselines": {n: b["score"] for n, b in results["baselines"].items()},
            "simulated": results["simulated"], "budget": results["budget"], "bench": results["bench"],
            "transfer": results.get("transfer"), "split": results.get("split", "test"), "headline": headline,
            "n_generations": N_GENERATIONS, "n_tasks": len(tasks), "n_datasets": len(set(groups.values()))}
