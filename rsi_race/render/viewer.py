"""Public assets for the single-arm, 5-generation race.

  viewer.html          interactive: hero chart (all models G0 -> G5), per-model lineages, tap a point to see
                       the code diff + rationale, search-speed curves, selection-vs-held-out scatter,
                       "what each model built" table
  hero_4x5.png         the lead image: every model's agent climbing G0 -> G5 vs random / ExtraTrees / GP-EI
  still_curves_4x5.png how fast each final agent finds a good configuration
  race_20s.mp4         generations revealed one by one, then the final ranking

Refuses to mix simulated and real data; simulated and pilot runs are watermarked on every asset.
"""
from __future__ import annotations

import difflib
import json
import os
import shutil
import subprocess
import tempfile

from .report import display_models, label

GRAY, INK, INK2, GRID = "#8a8a8a", "#191919", "#666666", "#e6e6e6"
MODEL_COLORS = {"astra": "#257de0", "neon": "#f47230", "fable": "#2aa775", "opus": "#a957d6", "carbon": "#c98a00"}
FALLBACK = ["#257de0", "#f47230", "#2aa775", "#a957d6", "#e0b200", "#20a6b8"]
BASE_NAMES = {"gp_ei": "GP-EI (Bayesian opt.)", "extratrees_ucb": "ExtraTrees", "random": "Random search"}


def color(m: str, models: list) -> str:
    return MODEL_COLORS.get(m) or FALLBACK[models.index(m) % len(FALLBACK)]


def _data(run_dir: str) -> dict:
    an = json.load(open(os.path.join(run_dir, "analysis.json")))
    res = json.load(open(os.path.join(run_dir, "results.json")))
    if an["simulated"] != res["simulated"]:
        raise RuntimeError("analysis and results disagree on simulated/real; refusing to render")
    sims = {bool(pl.get("simulated")) for pl in an["per_lineage"].values()}
    if len(sims) != 1 or sims.pop() != bool(an["simulated"]):
        raise RuntimeError("renderer cannot mix fixture and real lineages")
    files = {}
    for st in res["states"].values():
        files.update(st["files"])
    points = []
    for k, pl in an["per_lineage"].items():
        decs = {d["step"]: d for d in pl["decisions"]}
        for g, h in enumerate(pl["hashes"]):
            d = decs.get(f"G{g}-recursive") if g else None
            diff = ""
            if d and d.get("proposed_policy") and d["proposed_policy"] in files:
                parent = files.get(d["parent_policy"], "")
                diff = "".join(difflib.unified_diff(parent.splitlines(True), files[d["proposed_policy"]].splitlines(True),
                                                    "parent/policy.py", "proposed/policy.py", n=1))[:2500]
            points.append({"lineage": k, "model": pl["model"], "gen": g, "score": pl["scores"][g], "policy": h,
                           "status": d["status"] if d else ("start" if g == 0 else "n/a"),
                           "reason": (d or {}).get("reason", ""), "rationale": (d or {}).get("rationale", ""),
                           "prediction": (d or {}).get("prediction", ""), "diff": diff})
    return {"an": an, "res": res, "points": points, "models": display_models(an), **_extra(run_dir, an, res)}


def _extra(run_dir: str, an: dict, res: dict) -> dict:
    vp = os.path.join(run_dir, "viz", "viz_data.json")
    if not os.path.exists(vp):
        return {"curves": {}, "scatter": [], "tags": {}}
    import numpy as np
    v = json.load(open(vp))
    cur = {c["policy"]: c["curve"] for c in v["curves"]}
    curves = {"G0 (shared start)": cur.get(res["g0"], [])}
    for n in ("gp_ei", "random"):
        curves[BASE_NAMES[n]] = cur.get(f"baseline:{n}", [])
    for m in display_models(an):
        cs = [cur[pl["hashes"][-1]] for pl in an["per_lineage"].values() if pl["model"] == m and cur.get(pl["hashes"][-1])]
        if cs:
            curves[label(m) + " (G5)"] = np.mean(cs, axis=0).tolist()
    scatter = [{"model": a["model"], "step": a["step"], "lineage": a["lineage"], "status": a["status"],
                "sel": a["sel_score"], "held": a["heldout_score_posthoc"]}
               for a in v["attempts"] if a["sel_score"] is not None and a["heldout_score_posthoc"] is not None]
    pol = {p["policy"]: p for p in v["policies"]}
    tags = {}
    for pl in an["per_lineage"].values():
        for h in set(pl["hashes"][1:]) - {res["g0"]}:
            for t in (pol.get(h, {}).get("tags") or "").split(";"):
                if t:
                    tags.setdefault(label(pl["model"]), {}).setdefault(t, set()).add(h)
    return {"curves": curves, "scatter": scatter,
            "tags": {m: {t: len(hs) for t, hs in d.items()} for m, d in tags.items()}}


def render_all(run_dir: str, video: bool = True) -> dict:
    d = _data(run_dir)
    out = {"viewer": _viewer(run_dir, d), "hero": _hero(run_dir, d), "still_curves": _still_curves(run_dir, d)}
    if video:
        out["video"] = _video(run_dir, d)
    print(json.dumps(out, indent=1))
    return out


def _watermark(fig, an):
    if an["simulated"] or an.get("split") == "selection":
        fig.text(0.5, 0.5, "SIMULATED / PILOT — NOT RESULTS", fontsize=30, color="#ec4647", alpha=0.35, rotation=30,
                 ha="center", va="center", fontweight="bold")


def _ylim(d):
    an = d["an"]
    vals = [p["score"] for p in d["points"] if p["model"] in d["models"]] + [an["g0_test"]] + list(an["baselines"].values())
    lo, hi = min(vals), max(vals)
    pad = max(0.003, (hi - lo) * 0.12)
    return lo - pad, hi + pad


def _hero_axes(ax, d, upto: int, lo: float, hi: float, show_labels: bool = True):
    an = d["an"]
    G = an["n_generations"]
    refs = sorted(((v, BASE_NAMES.get(n, n)) for n, v in an["baselines"].items()))
    for v, name in refs:
        ax.axhline(v, color=GRAY, lw=1.2, ls=(0, (4, 3)), zorder=1)
    ends = []
    for m in d["models"]:
        c = color(m, d["models"])
        pts = [p for p in d["points"] if p["model"] == m]
        for lin in sorted({p["lineage"] for p in pts}):
            ps = sorted([p for p in pts if p["lineage"] == lin and p["gen"] <= upto], key=lambda p: p["gen"])
            ax.plot([p["gen"] for p in ps], [p["score"] for p in ps], color=c, lw=1, alpha=0.28, zorder=2)
            ax.scatter([p["gen"] for p in ps], [p["score"] for p in ps], s=14, color=c, alpha=0.45, zorder=3, linewidths=0)
        mean = an["per_model"][m]["by_gen"][:upto + 1]
        ax.plot(range(len(mean)), mean, color=c, lw=3, zorder=4, solid_capstyle="round")
        ax.scatter([len(mean) - 1], [mean[-1]], s=60, color=c, zorder=5, edgecolors="white", linewidths=1.5)
        ends.append((mean[-1], label(m), c))
    ax.set_xlim(-0.25, G + 0.25)
    ax.set_ylim(lo, hi)
    ax.set_xticks(range(G + 1), [f"G{g}" for g in range(G + 1)])
    ax.tick_params(colors=INK2, labelsize=11, length=0)
    ax.grid(axis="y", color=GRID, lw=1)
    for s in ax.spines.values():
        s.set_visible(False)
    if show_labels:
        items = sorted([(v, n, c, True) for v, n, c in ends] + [(v, n, GRAY, False) for v, n in refs])
        gap = (hi - lo) * 0.045
        pos = [it[0] for it in items]
        for i in range(1, len(pos)):
            pos[i] = max(pos[i], pos[i - 1] + gap)
        over = pos[-1] - hi
        if over > 0:
            pos = [p - over for p in pos]
        for (v, n, c, is_model), y in zip(items, pos):
            ax.text(G + 0.42, y, ("● " if is_model else "– – ") + n, color=c if is_model else INK2,
                    fontsize=10.5 if is_model else 9.5, va="center", fontweight="bold" if is_model else "normal",
                    clip_on=False)


def _ranking_lines(fig, d, y, size=10.5):
    an = d["an"]
    for r, m in enumerate([m for m in an["ranking"] if m in d["models"]], 1):
        pm = an["per_model"][m]
        e, l, u = pm["vs_gp_ei_pp"][:3]
        fig.text(0.06, y, f"{r}. {label(m)}", color=color(m, d["models"]), fontsize=size, fontweight="bold")
        fig.text(0.36, y, f"final {pm['final_score']:.3f} · vs GP-EI {e:+.1f} pts ({l:+.1f} to {u:+.1f})",
                 color=INK2, fontsize=size - 1)
        y -= 0.025


def _hero(run_dir: str, d: dict) -> str:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    an = d["an"]
    lo, hi = _ylim(d)
    fig = plt.figure(figsize=(8, 10), dpi=135)    # 1080 x 1350
    fig.text(0.06, 0.955, "The RSI Race: which AI improves\nits own research agent the most?", fontsize=20,
             fontweight="bold", color=INK, va="top")
    b = an["budget"]
    fig.text(0.06, 0.872, f"Each model redesigned the same ML research agent {an['n_generations']}× in a row, following "
             f"instructions it wrote for itself.\n{an['n_tasks']} held-out ML tasks · recorded results replayed "
             f"({b['n_init']} shared starts + {b['n_trials']} picks) · higher = finds good configs sooner",
             fontsize=9.5, color=INK2, va="top")
    ax = fig.add_axes([0.1, 0.2, 0.6, 0.6])
    _hero_axes(ax, d, an["n_generations"], lo, hi)
    ax.set_ylabel("held-out score", color=INK2, fontsize=10)
    _ranking_lines(fig, d, 0.13)
    fig.text(0.06, 0.025, "Thin lines/dots = individual lineages · thick = mean · dashed = frozen baselines. "
             "Model weights never change (agent-level RSI).", fontsize=8.5, color=INK2)
    _watermark(fig, an)
    p = os.path.join(run_dir, "hero_4x5.png")
    fig.savefig(p, facecolor="white")
    plt.close(fig)
    return p


def _still_curves(run_dir: str, d: dict) -> str | None:
    if not d["curves"]:
        return None
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    an = d["an"]
    fig = plt.figure(figsize=(8, 10), dpi=135)
    fig.text(0.06, 0.955, "How fast does each final agent\nfind a good configuration?", fontsize=20, fontweight="bold",
             color=INK, va="top")
    fig.text(0.06, 0.875, f"Best result found so far, normalized per task, averaged over {an['n_tasks']} held-out tasks",
             fontsize=9.5, color=INK2)
    ax = fig.add_axes([0.1, 0.12, 0.6, 0.7])
    ends, T = [], 1
    for name, c in d["curves"].items():
        if not c:
            continue
        mkey = next((m for m in d["models"] if name.startswith(label(m))), None)
        if name.startswith("G0"):
            kw = dict(color=INK, lw=2)
        elif mkey is None:
            kw = dict(color=GRAY, lw=1.5, ls=(0, (3, 3)))
        else:
            kw = dict(color=color(mkey, d["models"]), lw=2.4)
        ax.plot(range(1, len(c) + 1), c, **kw)
        ends.append((c[-1], name, kw["color"]))
        T = len(c)
    ends.sort()
    lo_, hi_ = ax.get_ylim()
    gap = (hi_ - lo_) * 0.035
    pos = [v for v, _, _ in ends]
    for i in range(1, len(pos)):
        pos[i] = max(pos[i], pos[i - 1] + gap)
    over = pos[-1] - hi_ if pos else 0
    if over > 0:
        pos = [p - over for p in pos]
    for (v, name, col), y in zip(ends, pos):
        ax.text(T + 0.5, y, name, fontsize=9, color=INK2 if col == GRAY else col, va="center", clip_on=False)
    ax.set_xlabel("trial (after 5 shared warm-start results)", color=INK2)
    ax.grid(axis="y", color=GRID)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.tick_params(colors=INK2, length=0)
    _watermark(fig, an)
    p = os.path.join(run_dir, "still_curves_4x5.png")
    fig.savefig(p, facecolor="white")
    plt.close(fig)
    return p


def _video(run_dir: str, d: dict, fps: int = 15, seconds: float = 20.0) -> str | None:
    """Generations revealed one by one (G0..G5), then the final ranking. Silent, 1080x1350."""
    if not shutil.which("ffmpeg"):
        return None
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    an = d["an"]
    G = an["n_generations"]
    lo, hi = _ylim(d)
    tmp = tempfile.mkdtemp(prefix="rsi-frames-")
    per_gen = 14.0 / (G + 1)
    last = None
    for f in range(int(fps * seconds)):
        t = f / fps
        upto = min(G, int(t / per_gen))
        final = t >= 14.0
        fp = os.path.join(tmp, f"f{f:04d}.png")
        if (upto, final) == last:
            shutil.copy(os.path.join(tmp, f"f{f - 1:04d}.png"), fp)
            continue
        last = (upto, final)
        fig = plt.figure(figsize=(8, 10), dpi=135)
        fig.text(0.06, 0.955, "The RSI Race", fontsize=24, fontweight="bold", color=INK, va="top")
        fig.text(0.06, 0.895, "G0: everyone starts from the same simple agent" if upto == 0 else
                 f"G{upto}: each model redesigns its agent using instructions it wrote itself", fontsize=12, color=INK2)
        ax = fig.add_axes([0.1, 0.22, 0.6, 0.6])
        _hero_axes(ax, d, upto, lo, hi)
        if final:
            _ranking_lines(fig, d, 0.14, size=12)
        _watermark(fig, an)
        fig.savefig(fp, facecolor="white")
        plt.close(fig)
    out = os.path.join(run_dir, "race_20s.mp4")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps), "-i", os.path.join(tmp, "f%04d.png"),
                    "-vf", "scale=1080:1350:flags=lanczos,format=yuv420p", "-c:v", "libx264", "-preset", "veryfast",
                    "-crf", "20", "-an", out], check=True)
    shutil.rmtree(tmp, ignore_errors=True)
    return out


def _viewer(run_dir: str, d: dict) -> str:
    an = d["an"]
    lo, hi = _ylim(d)
    payload = json.dumps({
        "points": [p for p in d["points"] if p["model"] in d["models"]], "models": d["models"],
        "labels": {m: label(m) for m in d["models"]}, "colors": {m: color(m, d["models"]) for m in d["models"]},
        "byGen": {m: an["per_model"][m]["by_gen"] for m in d["models"]},
        "ranking": [m for m in an["ranking"] if m in d["models"]],
        "vsgp": {m: an["per_model"][m]["vs_gp_ei_pp"] for m in d["models"]},
        "baselines": {BASE_NAMES.get(n, n): v for n, v in an["baselines"].items()}, "ylo": lo, "yhi": hi,
        "G": an["n_generations"], "simulated": an["simulated"], "split": an.get("split", "test"),
        "n_tasks": an["n_tasks"], "budget": an["budget"], "curves": d["curves"], "scatter": d["scatter"],
        "tags": d["tags"]})
    tpl = open(os.path.join(os.path.dirname(__file__), "viewer_template.html")).read()
    p = os.path.join(run_dir, "viewer.html")
    open(p, "w").write(tpl.replace("__DATA__", payload.replace("</", "<\\/")))
    return p
