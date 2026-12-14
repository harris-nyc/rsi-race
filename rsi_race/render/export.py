"""Everything the public visuals need, as machine-readable files in runs/<name>/viz/.

  viz_data.json   one object with every table below (the viewer and any later chart read this)
  attempts.csv    one row per rewrite request: model, lineage, step, timing, usage, tool calls,
                  status, reason, selection/dev scores, post-hoc held-out score, code-size delta
  policies.csv    one row per distinct policy: held-out score, CPU per decision, LOC, technique tags
  curves.csv      mean best-so-far curve over the held-out tasks, per policy (anytime search chart)
  task_scores.csv held-out score per task per policy (per-task wins/losses, per-space heatmap)
  strategies.csv  every accepted researcher.md version per lineage, with length and diff size
"""
from __future__ import annotations

import csv
import difflib
import json
import os
import re

TECHNIQUES = {  # deterministic keyword tags for the "what did each model build" chart
    "gaussian process": r"gaussian.?process|\bgp\b|matern|rbf|cholesky",
    "expected improvement": r"expected.?improvement|\bei\b|norm\.cdf|ndtr",
    "ucb / optimism": r"\bucb\b|kappa|beta\s*\*\s*s(td|igma)|upper.?confidence",
    "thompson sampling": r"thompson|posterior.?sample",
    "tree ensemble": r"tree|forest|split|bagg",
    "kernel regression": r"kernel|bandwidth|nadaraya",
    "nearest neighbours": r"nearest|knn|argsort\(d",
    "rank / quantile transform": r"rankdata|argsort\(.*argsort|quantile|copula",
    "trust region / local search": r"trust.?region|local.?search|neighbou?rhood",
    "exploration schedule": r"decay|schedule|anneal|budget.?remaining|progress",
    "categorical handling": r"one.?hot|categor|binary.?col|discrete",
    "ensemble of surrogates": r"ensemble|committee|bootstrap",
}


def _code_only(code: str) -> str:
    """Drop comments and docstrings so tags reflect what the code does, not what it says."""
    import ast
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return code
    for node in ast.walk(tree):
        body = getattr(node, "body", None)
        if isinstance(body, list) and body and isinstance(body[0], ast.Expr) and \
                isinstance(getattr(body[0], "value", None), ast.Constant) and isinstance(body[0].value.value, str):
            node.body = body[1:] or [ast.Pass()]
    return ast.unparse(tree)


def tags(code: str) -> list[str]:
    low = _code_only(code).lower()
    return [k for k, pat in TECHNIQUES.items() if re.search(pat, low)]


def loc(code: str) -> int:
    return sum(1 for l in code.splitlines() if l.strip() and not l.strip().startswith("#"))


def export(run_dir: str, res: dict, an: dict) -> str:
    out = os.path.join(run_dir, "viz")
    os.makedirs(out, exist_ok=True)
    files = {}
    for st in res["states"].values():
        files.update(st["files"])
    test = res["test"]
    post = {c["policy"]: c for c in res.get("candidates", [])}

    attempts = []
    for k, pl in an["per_lineage"].items():
        for d in pl["decisions"]:
            c = d.get("client") or {}
            parent, prop = files.get(d.get("parent_policy"), ""), files.get(d.get("proposed_policy"), "")
            diff = list(difflib.unified_diff(parent.splitlines(), prop.splitlines(), n=0)) if prop else []
            attempts.append({
                "model": pl["model"], "lineage": k, "step": d["step"], "gen": d["gen"], "branch": d["branch"],
                "status": d["status"], "reason": d.get("reason", ""),
                "started_at": c.get("started_at"), "duration_s": c.get("duration_s"),
                "client": c.get("client"), "client_version": c.get("client_version"),
                "model_requested": c.get("model_requested"), "model_reported": ";".join(c.get("model_reported") or []),
                "model_switched": c.get("model_switched"), "tool_events": c.get("tool_events"),
                "usage": json.dumps(c.get("usage") or {}), "request_chars": c.get("request_chars"),
                "reply_chars": c.get("reply_chars"),
                "dev_score": d.get("dev_score"), "sel_score": d.get("sel_score"),
                "heldout_score_posthoc": test.get(d.get("proposed_policy"), {}).get("score") if prop else None,
                "parent_heldout": test.get(d.get("parent_policy"), {}).get("score"),
                "lines_added": sum(1 for l in diff if l.startswith("+") and not l.startswith("+++")),
                "lines_removed": sum(1 for l in diff if l.startswith("-") and not l.startswith("---")),
                "strategy_changed": bool(d.get("proposed_strategy")) and d.get("proposed_strategy") != d.get("active_strategy"),
                "active_strategy_is_g0": d.get("active_strategy") == res["states"][k]["g0"]["strategy"],
                "rationale": d.get("rationale", ""), "prediction": d.get("prediction", ""),
                "proposed_policy": d.get("proposed_policy"), "parent_policy": d.get("parent_policy"),
            })

    policies = []
    owners = {}
    for k, pl in an["per_lineage"].items():
        for g, h in enumerate(pl["hashes"]):
            owners.setdefault(h, set()).add(f"{k}:G{g}")
    for h, r in test.items():
        code = files.get(h, "")
        policies.append({"policy": h, "used_as": ";".join(sorted(owners.get(h, []))) or "rejected candidate (post-hoc)",
                         "heldout_score": r["score"], "valid": r["valid"], "cpu_mean_s": r["cpu_mean"],
                         "cpu_max_s": r["cpu_max"], "loc": loc(code), "chars": len(code), "tags": ";".join(tags(code)),
                         "sel_score": (post.get(h) or {}).get("sel_score")})
    for n, b in res["baselines"].items():
        policies.append({"policy": f"baseline:{n}", "used_as": "frozen baseline", "heldout_score": b["score"],
                         "valid": b["valid"], "cpu_mean_s": b["cpu_mean"], "cpu_max_s": b["cpu_max"], "loc": None,
                         "chars": None, "tags": "", "sel_score": None})

    curves = [{"policy": h, "curve": r.get("curve", [])} for h, r in test.items()]
    curves += [{"policy": f"baseline:{n}", "curve": b.get("curve", [])} for n, b in res["baselines"].items()]

    task_rows = []
    for h, r in list(test.items()) + [(f"baseline:{n}", b) for n, b in res["baselines"].items()]:
        for t, v in r["task_scores"].items():
            task_rows.append({"policy": h, "task_id": t, "space": res.get("spaces", {}).get(t, t.split(":")[1]),
                              "group": res["groups"].get(t), "score": v})

    strategies = []
    for k, st in res["states"].items():
        g0s = st["g0"]["strategy"]
        prev = files[g0s]
        for g in [str(i) for i in range(1, 10)]:
            h = st["branches"]["recursive"].get("accepted_by_gen", {}).get(g, {}).get("strategy")
            if not h:
                continue
            txt = files[h]
            dl = list(difflib.unified_diff(prev.splitlines(), txt.splitlines(), n=0))
            strategies.append({"lineage": k, "model": st["model"], "gen": int(g), "strategy": h, "is_g0": h == g0s,
                               "chars": len(txt), "lines_changed": sum(1 for l in dl if l[:1] in "+-" and l[:3] not in ("+++", "---")),
                               "text": txt})
            prev = txt

    data = {"simulated": res["simulated"], "split": res.get("split", "test"), "headline": res.get("headline"),
            "bench": res["bench"], "budget": res["budget"], "g0": res["g0"], "attempts": attempts,
            "policies": policies, "curves": curves, "task_scores": task_rows, "strategies": strategies,
            "per_model": an["per_model"], "ranking": an["ranking"], "pairwise_pp": an["pairwise_pp"],
            "baselines": an["baselines"], "g0_score": an["g0_test"], "per_lineage_summary": {
                k: {kk: v for kk, v in pl.items() if kk != "decisions"} for k, pl in an["per_lineage"].items()},
            "transfer": res.get("transfer")}
    json.dump(data, open(os.path.join(out, "viz_data.json"), "w"), indent=1, default=str)
    for name, rows in (("attempts", attempts), ("policies", policies), ("task_scores", task_rows),
                       ("strategies", strategies)):
        if rows:
            with open(os.path.join(out, f"{name}.csv"), "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)
    with open(os.path.join(out, "curves.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["policy", "trial", "mean_best_so_far", "log10_regret"])
        for c in curves:
            for i, v in enumerate(c["curve"]):
                w.writerow([c["policy"], i + 1, v, -__import__("math").log10(max(1e-4, 1 - v))])
    return out
