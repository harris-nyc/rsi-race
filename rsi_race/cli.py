"""rsi-race command line. Offline by default; anything that calls a model needs --live."""
from __future__ import annotations

import argparse
import copy
import glob
import json
import os
import sys
import time

import numpy as np
import yaml

from . import isolation
from . import manifest as M
from . import score as S
from .bench.common import ROOT, TABLES

CFG = os.path.join(ROOT, "configs")
QT_DIR_DEFAULT = os.path.join(ROOT, "data", "raw", "quicktune")


def _yaml(name):
    return yaml.safe_load(open(os.path.join(CFG, name)))


def _task_ids(bench):
    out = []
    for p in sorted(glob.glob(os.path.join(TABLES, bench, "*.npz"))):
        stem = os.path.basename(p)[:-4]
        space, ds = stem.split("_", 1)
        out.append(f"{bench}:{space}:{ds}")
    return out


# ---------------------------------------------------------------------------------------------
def cmd_data(a):
    if a.quicktune:
        from .bench import quicktune
        d = a.quicktune_dir or QT_DIR_DEFAULT
        if not os.path.exists(os.path.join(d, "micro.zip")):
            print(f"[data] Quick-Tune zips not found in {d}. Run scripts/fetch_quicktune.sh (git clone, no LFS).")
            return 1
        ids = quicktune.build(d)
        print(f"[data] quicktune: {len(ids)} tables")
    if a.hpob:
        from .bench import hpob
        roles = hpob.build(a.hpob_zip or hpob.ZIP)
        print("[data] hpob:", {k: len(v) for k, v in roles.items()})
    return 0


def _build(name, bench, budget, lock=False, spec_name=None):
    b = _yaml("budget.yaml")
    spec = b["manifests"][spec_name or name.split("-probe")[0]]
    cfg = dict(budget, **spec)   # a manifest spec may pin its own budget (e.g. the transfer set)
    if bench == "hpob":
        from .bench import hpob
        ids = _task_ids("hpob")
        roles = {"dev": [], "selection": [], "test": []}
        native = json.load(open(os.path.join(ROOT, "data", "hpob_roles.json")))
        for r in roles:
            roles[r] = native[r]
        src = {"hpob_zip_sha256": hpob.HPOB_SHA256, "hpob_source_commit": hpob.HPOB_SOURCE_COMMIT,
               "hpob_data_commit": hpob.HPOB_DATA_COMMIT}
        m = M.build_manifest(name, bench, roles, cfg, src)
    else:
        from .bench import quicktune
        m = M.build_manifest(name, bench, {"pool": _task_ids("quicktune")}, cfg, {"quicktune_zips": quicktune.PINNED})
    M.save(m, lock=lock)
    return m


def cmd_manifest(a):
    budget = _yaml("budget.yaml")["budget"]
    m = _build(a.name, a.bench, budget, lock=a.lock)
    print(json.dumps({"name": m["name"], "counts": m["counts"], "datasets": m["datasets"],
                      "excluded": len(m["exclusions"]), "sha": m["manifest_sha"][:12], "locked": a.lock}))
    return 0


def _paired(a, b):
    d = np.array(a) - np.array(b)
    return 100 * d.mean(), 100 * d.std(ddof=1) / np.sqrt(len(d))


def cmd_headroom(a):
    """Baselines only, no model calls. Applies the predeclared budget rule and locks the manifest."""
    from .final import baseline_code
    budget = dict(_yaml("budget.yaml")["budget"])
    rule = _yaml("budget.yaml")["headroom_rule"]
    report = {}
    chosen = None
    for T in rule["candidates"]:
        bud = dict(budget, n_trials=T)
        m = _build(a.name + f"-probe-T{T}", a.bench, bud)
        rows = m["roles"]["dev"] + m["roles"]["selection"]
        res = {}
        for n, code in (("g0", open(os.path.join(ROOT, "agents/g0/policy.py")).read()),
                        ("random", baseline_code("random")), ("gp_ei", baseline_code("gp_ei")),
                        ("extratrees_ucb", baseline_code("extratrees_ucb"))):
            r = S.evaluate(code, m, "dev", trusted=True, tasks_override=rows)
            res[n] = [r["task_scores"][x["task_id"]] for x in rows]
        best = max(("gp_ei", "extratrees_ucb", "g0"), key=lambda n: np.mean(res[n]))
        mean, se = _paired(res[best], res["random"])
        report[T] = {n: float(np.mean(v)) for n, v in res.items()}
        report[T].update(best=best, best_minus_random_pp=mean, se_pp=se, n_tasks=len(rows))
        print(f"[headroom] T={T}: " + ", ".join(f"{n}={np.mean(v):.4f}" for n, v in res.items())
              + f" | {best} - random = {mean:+.2f} pp (SE {se:.2f})")
        if chosen is None and mean >= rule["min_se_multiple"] * se:
            chosen = T
    chosen = chosen or rule["candidates"][-1]
    budget["n_trials"] = chosen
    m = _build(a.name, a.bench, budget, lock=True)
    out = {"chosen_n_trials": chosen, "rule": rule, "probe": report, "manifest_sha": m["manifest_sha"],
           "counts": m["counts"], "datasets": m["datasets"]}
    json.dump(out, open(os.path.join(M.MANIFESTS, f"{a.name}.headroom.json"), "w"), indent=1)
    print(f"[headroom] locked manifest {a.name} with n_trials={chosen}: {m['counts']}")
    return 0


def cmd_tune_baselines(a):
    """Small grids on DEV tasks only, then frozen in baselines/frozen.json."""
    import re
    from .final import BASELINES
    m = M.load(a.manifest)
    grids = {"extratrees_ucb": {"KAPPA": [0.5, 1.0, 2.0]}, "gp_ei": {"XI": [0.0, 0.01, 0.1]}}
    frozen = {}
    for name, grid in grids.items():
        base = open(os.path.join(ROOT, BASELINES[name])).read()
        (k, vals), = grid.items()
        scores = {}
        for v in vals:
            code = re.sub(rf"^{k}\s*=\s*[0-9.eE+-]+", f"{k} = {v}", base, flags=re.M)
            scores[v] = S.evaluate(code, m, "dev", trusted=True)["score"]
        best = max(scores, key=scores.get)
        frozen[name] = {k: best}
        print(f"[tune] {name}: {scores} -> {k}={best}")
    json.dump(frozen, open(os.path.join(ROOT, "baselines", "frozen.json"), "w"), indent=1)
    return 0


def cmd_doctor(a):
    from .clients.cli import doctor_spec
    lvl = isolation.detect()
    print(f"[doctor] isolation level: {lvl}")
    ok = True
    if lvl in isolation.ALLOWED_FOR_UNTRUSTED:
        res = isolation_selftest(lvl)
        print(f"[doctor] isolation canary: {res}")
        ok &= res == "blocked"
    else:
        print("[doctor] no isolation available: only trusted fixtures can run")
        ok = False
    specs = _yaml("models.yaml")["contestants"]
    reports = []
    for k in (a.models or specs):
        r = doctor_spec(k, specs[k])
        reports.append(r)
        print(f"[doctor] {k:6s} {'OK ' if r['ok'] else 'BAD'} {r.get('version', '')} {'; '.join(r['problems'])}")
    if getattr(a, "probe", False):
        from .clients.cli import CLIClient
        import tempfile
        for r in reports:
            if not r["ok"]:
                continue
            res = CLIClient(r["key"], specs[r["key"]], timeout_s=180).propose(
                "Reply with the single word PONG and nothing else.", tempfile.mkdtemp(prefix="rsi-probe-"), {})
            r["probe"] = {"text": (res.text or "")[:40], "infra_error": res.infra_error, "model_reported": res.model_reported,
                          "tool_events": res.tool_events, "duration_s": round(res.duration_s, 1)}
            good = bool(res.text) and "PONG" in res.text.upper() and not res.infra_error
            r["ok"] &= good
            print(f"[doctor] probe {r['key']}: {'OK' if good else 'FAILED'} {r['probe']}")
    os.makedirs(os.path.join(ROOT, "runs"), exist_ok=True)
    json.dump({"isolation": lvl, "contestants": reports, "time": time.time()},
              open(os.path.join(ROOT, "runs", "doctor.json"), "w"), indent=1)
    return 0 if ok and all(r["ok"] for r in reports) else 1


def isolation_selftest(level: str) -> str:
    """Canary policy tries the network and a data file. Returns 'blocked' if both fail."""
    from .bench.common import Task
    targets = [os.path.join(ROOT, "data", "manifests"), os.path.join(ROOT, "runs", "doctor.json")]
    probe = next(iter(glob.glob(os.path.join(TABLES, "*", "*.npz"))), None)
    if probe:
        targets.append(probe)
    code = isolation.CANARY % (targets,)
    t = Task("canary:0:0", "canary", "0", "g", np.random.default_rng(0).random((30, 3)), np.arange(30.0))
    rec = S.run_episode(code, t, {"name": "s0", "init": [0, 1, 2, 3, 4]}, 1, level)
    if rec["status"] != "ok":
        if "out of range" in (rec["error"] or ""):
            return f"LEAK ({rec['error']})"
        return f"canary failed to run: {rec['error']}"
    idx = rec["picked_rows"][0] if rec["picked_rows"] else None
    # pending rows are in permuted order; the canary returns the leak count as an index
    perm = S.perm_for(t.task_id, "s0", t.n)
    pend = [int(r) for r in perm if int(r) not in {0, 1, 2, 3, 4}]
    leaks = pend.index(idx) if idx is not None else -1
    return "blocked" if leaks == 0 else f"LEAK (code {leaks}: 1=network, 10s=files)"


def _clients(keys, live, fixture_map=None):
    from .clients.cli import CLIClient
    from .clients.fixture import FixtureClient
    out = {}
    specs = _yaml("models.yaml")["contestants"]
    for k in keys:
        if k.startswith("fixture-"):
            out[k] = FixtureClient(k)
        else:
            if not live:
                raise SystemExit(f"'{k}' is a live model. Re-run with --live (uses your subscription quota).")
            out[k] = CLIClient(k, specs[k], timeout_s=int(_yaml("budget.yaml")["request_timeout_s"]))
    return out


def cmd_run(a):
    from .controller import run_all
    cfg = _yaml(os.path.basename(a.config))
    if a.models:   # run one lab per terminal in parallel; they share the run dir and the evaluation cache
        bad = [k for k in a.models if k not in cfg["contestants"]]
        if bad:
            print(f"Refusing: {bad} not in {a.config}")
            return 2
        cfg["contestants"] = a.models
        cfg["workers"] = cfg.get("workers") or max(1, (os.cpu_count() or 4) // 4)   # ~4 terminals share the CPU
    if a.lineages:
        if a.lineages > cfg["lineages"]:
            print(f"Refusing: {a.config} allows at most {cfg['lineages']} lineages")
            return 2
        cfg["lineages"] = a.lineages
    live_models = [k for k in cfg["contestants"] if not k.startswith("fixture-")]
    if live_models and not a.live:
        print("Refusing: this config calls live models. Add --live to spend subscription quota.")
        return 2
    if live_models:
        if cmd_doctor(argparse.Namespace(models=live_models, probe=False)) != 0:
            print("Refusing: doctor checks failed (see runs/doctor.json).")
            return 2
    if cfg.get("headline") not in ("both", "fable", "opus"):
        print("Refusing: set `headline` in the config (both | fable | opus) before the run starts.")
        return 2
    m = M.load(cfg["manifest"])
    if not m.get("locked"):
        print(f"Refusing: manifest {cfg['manifest']} is not locked (run `rsi-race headroom`).")
        return 2
    run_dir = a.run_dir or os.path.join(ROOT, "runs", f"{cfg['name']}")
    clients = _clients(cfg["contestants"], a.live)
    rj = os.path.join(run_dir, "run.json")
    if os.path.exists(rj):
        old = json.load(open(rj))
        if old.get("headline") and old["headline"] != cfg["headline"]:
            print(f"Refusing: this run was started with headline={old['headline']}; it cannot change mid-run.")
            return 2
    states = run_all(run_dir, m, clients, cfg["lineages"], {"workers": cfg.get("workers")},
                     order_seed=cfg.get("order_seed", 0),
                     extra={"headline": cfg["headline"], "final_split": cfg.get("final_split", "test"), "config": cfg["name"]})
    stuck = {k: st["blocked"] for k, st in (states or {}).items() if st.get("blocked")}
    if stuck:
        for k, b in stuck.items():
            print(f"[run] NOT FINISHED {k} at {b['step']}: {b['error'][:120]}")
        print("[run] fix the cause above, then re-run the same command; finished steps are kept.")
        return 1
    print(f"[run] done: {run_dir} (all lineages complete)")
    return 0


def cmd_final(a):
    from .final import freeze_and_score, analyse
    run = json.load(open(os.path.join(a.run_dir, "run.json")))
    m = M.load(run.get("manifest") or a.manifest) if (run.get("manifest") or a.manifest) else None
    if m is None:
        for p in glob.glob(os.path.join(M.MANIFESTS, "*.json")):
            if p.endswith(".headroom.json"):
                continue
            mm = json.load(open(p))
            if mm.get("manifest_sha") == run["manifest_sha"]:
                m = M.load(p)
    split = a.split or run.get("final_split", "test")
    tm = M.load(a.transfer) if (a.transfer and split == "test") else None
    res = freeze_and_score(a.run_dir, m, allow_incomplete=a.allow_incomplete, transfer_manifest=tm, split=split)
    an = analyse(res)
    json.dump(an, open(os.path.join(a.run_dir, "analysis.json"), "w"), indent=1, default=str)
    from .render.report import write_report
    from .render.export import export
    print(write_report(a.run_dir, res, an))
    print(f"[final] visual data: {export(a.run_dir, res, an)}")
    return 0


def cmd_render(a):
    from .render.viewer import render_all
    render_all(a.run_dir, video=not a.no_video)
    return 0


def cmd_smoke(a):
    """Offline end-to-end: real Quick-Tune tables, scripted (SIMULATED) contestants, no model calls."""
    from .controller import run_all
    from .final import analyse, freeze_and_score
    from .render.report import write_report
    if not _task_ids("quicktune"):
        if cmd_data(argparse.Namespace(quicktune=True, hpob=False, quicktune_dir=a.quicktune_dir, hpob_zip=None)):
            return 1
    name = "quicktune-smoke"
    try:
        m = M.load(name)
    except FileNotFoundError:
        m = _build(name, "quicktune", _yaml("budget.yaml")["budget"], lock=True)
    run_dir = a.run_dir or os.path.join(ROOT, "runs", "smoke")
    clients = _clients(["fixture-improver", "fixture-regressor", "fixture-invalid"], live=False)
    run_all(run_dir, m, clients, 1, {"workers": None}, order_seed=0)
    res = freeze_and_score(run_dir, m)
    an = analyse(res)
    json.dump(an, open(os.path.join(run_dir, "analysis.json"), "w"), indent=1, default=str)
    print(write_report(run_dir, res, an))
    from .render.export import export
    export(run_dir, res, an)
    if not a.no_render:
        from .render.viewer import render_all
        render_all(run_dir, video=not a.no_video)
    return 0


def cmd_transfer_replay(a):
    """CPU only: replay G0, every final agent and the baselines on the real-GPU table."""
    from .final import baseline_code
    from .transfer import gpt_space as T
    tab = T.load_table(a.table)
    an = json.load(open(os.path.join(a.run_dir, "analysis.json")))
    res = json.load(open(os.path.join(a.run_dir, "results.json")))
    files = {}
    for st in res["states"].values():
        files.update(st["files"])
    lvl = isolation.detect()
    out = {"simulated": tab["simulated"], "failed_runs": tab["failed"], "best_possible_test_bpb": float(tab["test"].min()),
           "g0": T.replay(files[res["g0"]], tab, lvl),
           "baselines": {n: T.replay(baseline_code(n), tab, lvl) for n in ("random", "gp_ei", "extratrees_ucb")},
           "models": {}}
    for k, pl in an["per_lineage"].items():
        out["models"].setdefault(pl["model"], {})[k] = T.replay(files[pl["hashes"][-1]], tab, lvl)
    nominees = sorted({o["nominee"] for v in out["models"].values() for r in v.values() for o in r["episodes"]})
    out["nominees_to_confirm"] = nominees
    json.dump(out, open(os.path.join(a.run_dir, "transfer_gpt.json"), "w"), indent=1)
    print(f"[transfer] G0 {out['g0']['mean_test_bpb']:.4f} | " + " | ".join(
        f"{n} {v['mean_test_bpb']:.4f}" for n, v in out["baselines"].items()))
    for m, v in out["models"].items():
        print(f"[transfer] {m}: " + ", ".join(f"{r['mean_test_bpb']:.4f}" for r in v.values()))
    print(f"[transfer] confirm with 2 more seeds: --ids {' '.join(map(str, nominees))} --seeds 1 2")
    return 0


def cmd_transfer_estimate(a):
    from .transfer.gpt_space import estimate
    print(json.dumps(estimate(a.gpu_hourly), indent=1))
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(prog="rsi-race")
    sp = p.add_subparsers(dest="cmd", required=True)
    s = sp.add_parser("data"); s.add_argument("--hpob", action="store_true"); s.add_argument("--quicktune", action="store_true")
    s.add_argument("--hpob-zip"); s.add_argument("--quicktune-dir"); s.set_defaults(f=cmd_data)
    s = sp.add_parser("manifest"); s.add_argument("--name", required=True); s.add_argument("--bench", required=True)
    s.add_argument("--lock", action="store_true"); s.set_defaults(f=cmd_manifest)
    s = sp.add_parser("headroom"); s.add_argument("--name", default="hpob-core"); s.add_argument("--bench", default="hpob")
    s.set_defaults(f=cmd_headroom)
    s = sp.add_parser("tune-baselines"); s.add_argument("--manifest", default="hpob-core"); s.set_defaults(f=cmd_tune_baselines)
    s = sp.add_parser("doctor"); s.add_argument("--models", nargs="*")
    s.add_argument("--probe", action="store_true", help="send one tiny PONG prompt per CLI (uses a little quota)")
    s.set_defaults(f=cmd_doctor)
    s = sp.add_parser("run"); s.add_argument("--config", required=True); s.add_argument("--live", action="store_true")
    s.add_argument("--models", nargs="*", help="subset of the config's contestants (e.g. one lab per terminal)")
    s.add_argument("--lineages", type=int, help="run only the first N lineages (N=1 is the pilot)")
    s.add_argument("--run-dir"); s.set_defaults(f=cmd_run)
    s = sp.add_parser("final"); s.add_argument("--run-dir", required=True); s.add_argument("--manifest")
    s.add_argument("--transfer"); s.add_argument("--allow-incomplete", action="store_true")
    s.add_argument("--split", choices=["test", "selection"], help="default: the run config's final_split")
    s.set_defaults(f=cmd_final)
    s = sp.add_parser("render"); s.add_argument("--run-dir", required=True); s.add_argument("--no-video", action="store_true")
    s.set_defaults(f=cmd_render)
    s = sp.add_parser("smoke"); s.add_argument("--run-dir"); s.add_argument("--quicktune-dir")
    s.add_argument("--no-render", action="store_true"); s.add_argument("--no-video", action="store_true"); s.set_defaults(f=cmd_smoke)
    s = sp.add_parser("transfer-estimate"); s.add_argument("--gpu-hourly", type=float, default=2.75)
    s.set_defaults(f=cmd_transfer_estimate)
    s = sp.add_parser("transfer-replay"); s.add_argument("--table", required=True); s.add_argument("--run-dir", required=True)
    s.set_defaults(f=cmd_transfer_replay)
    a = p.parse_args(argv)
    return a.f(a)


if __name__ == "__main__":
    sys.exit(main())
