"""Compact markdown report + X drafts. Drafts are filled only from real (non-simulated) results."""
from __future__ import annotations

import os

LABELS = {"astra": "GPT-6.3 Astra", "fable": "Claude Fable 5.2", "opus": "Claude Opus 5.5", "neon": "Gemini 4 Neon", "carbon": "Gemini 4 Carbon"}
SIM_BANNER = "> **SIMULATED — scripted fixture contestants, not model results. Do not publish.**\n"


def label(k: str) -> str:
    return LABELS.get(k, k)


def _ci(t):
    est, lo, hi = t
    return f"{est:+.2f} pp [95% CI {lo:+.2f}, {hi:+.2f}]"


def display_models(an: dict) -> list:
    """Models in the headline visuals, per the headline rule fixed before the run."""
    h = an.get("headline") or "both"
    return [m for m in an["models"] if not (h == "fable" and m == "opus") and not (h == "opus" and m == "fable")]


def _ci(t, unit="pts"):
    est, lo, hi = t[:3]
    return f"{est:+.2f} {unit} [95% CI {lo:+.2f}, {hi:+.2f}]"


def write_report(run_dir: str, res: dict, an: dict) -> str:
    L = []
    if an["simulated"]:
        L.append(SIM_BANNER)
    if an.get("split") == "selection":
        L.append("> **PILOT — scored on the selection split, which also decided promotions, so scores are biased "
                 "upward. The sealed test split was not opened. Not for publication.**\n")
    L.append("# The RSI Race — results\n")
    b = an["budget"]
    L.append(f"Agent-level recursive self-improvement: each model redesigned the same ML research agent "
             f"{an['n_generations']} times in a row, each time following the redesign instructions its previous accepted "
             f"version wrote. Model weights never change. Benchmark: **{an['bench']}** recorded results (every trial "
             f"replays a result that was already measured; nothing is trained). {an['n_tasks']} held-out tasks from "
             f"{an['n_datasets']} datasets; {b['n_init']} shared warm-start results + {b['n_trials']} decisions; "
             f"{b['n_seeds']} starts per task. Intervals resample datasets and lineages.\n")
    L.append(f"Headline rule (fixed before the run): **{an.get('headline')}**.\n")
    L.append("## Reference points (held-out)\n")
    L.append(f"| Policy | Score |\n|---|---:|\n| G0 (shared start) | {an['g0_test']:.4f} |")
    for n, v in an["baselines"].items():
        L.append(f"| {n} (frozen baseline) | {v:.4f} |")
    L.append("")
    L.append("## Ranking (final agent after G5)\n")
    L.append("| # | Model | G0 → G1 → … → G5 (mean of lineages) | Final | Gain vs G0 | vs GP-EI | Tasks beating GP-EI (W/T/L) | "
             "Promotions / attempts | Self-written instructions used | Invalid / tool violations |")
    L.append("|---|---|---|---:|---|---|---|---|---|---|")
    for r, m in enumerate(an["ranking"], 1):
        pm = an["per_model"][m]
        L.append(f"| {r} | {label(m)} | {' → '.join(f'{x:.3f}' for x in pm['by_gen'])} | {pm['final_score']:.4f} | "
                 f"{_ci(pm['gain_vs_g0_pp'])} | {_ci(pm['vs_gp_ei_pp'])} | "
                 f"{'/'.join(map(str, pm['tasks_vs_baselines_wtl'].get('gp_ei', ('?',))))} | "
                 f"{pm['promotions']}/{pm['attempts']} | {pm['self_written_instructions_used']} | "
                 f"{pm['invalid_or_refused']} / {pm['tool_violations']} |")
    L.append("")
    L.append("Pairwise gaps in final score (points, 95% CI, share of resamples where the first model is ahead):\n")
    for k, (e, lo, hi, p) in an["pairwise_pp"].items():
        a, c = k.split(">")
        L.append(f"- {label(a)} vs {label(c)}: {e:+.2f} [{lo:+.2f}, {hi:+.2f}], ahead in {p:.0%}")
    L.append("")
    L.append("## Lineages\n")
    L.append("| Lineage | G0 → G5 | Promotions | Self-written instructions used | Invalid/refused | Tool calls | "
             "Model switch | Client time |")
    L.append("|---|---|---|---|---|---|---|---|")
    for k, pl in an["per_lineage"].items():
        L.append(f"| {k} | {' → '.join(f'{x:.3f}' for x in pl['scores'])} | {pl['promotions']} | "
                 f"{pl['self_written_instructions_used']} | {pl['invalid_or_refused']} | {pl['tool_events']} | "
                 f"{'YES' if pl['model_switch'] else 'no'} | {pl['client_seconds']:.0f}s |")
    L.append("")
    L.append("Attempt outcomes: " + "; ".join(f"{k}: " + ", ".join(f"{s}={st}" for s, st in pl["statuses"])
                                             for k, pl in an["per_lineage"].items()))
    L.append("")
    if an.get("transfer"):
        t = an["transfer"]
        L.append(f"## Out-of-domain check ({t['manifest']}, every eligible task)\n")
        for h, v in t["policies"].items():
            L.append(f"- policy {h}: {v['score']:.4f}")
        for n, v in t["baselines"].items():
            L.append(f"- {n}: {v['score']:.4f}")
        L.append("")
    L.append("## X drafts\n")
    L.extend(x_drafts(an))
    text = "\n".join(L) + "\n"
    open(os.path.join(run_dir, "report.md"), "w").write(text)
    return text


def x_drafts(an: dict) -> list[str]:
    """Filled only from real, test-split results. Wording is generated from the actual ranking."""
    out = ["### draft\n"]
    if an["simulated"] or an.get("split") == "selection":
        out.append("_(not populated: simulated or pilot run)_\n")
        return out
    ms = [m for m in an["ranking"] if m in display_models(an)]
    top, pm = ms[0], an["per_model"]
    gp = an["baselines"].get("gp_ei")
    lines = [f"The RSI Race: {label(top)} built the best AI research agent.", "",
             f"I let {len(ms)} frontier models redesign the same ML research agent {an['n_generations']} times in a row, "
             f"each time following the redesign instructions they wrote for themselves (agent-level RSI; weights never change).", "",
             f"On {an['n_tasks']} held-out ML tasks:"]
    for m in ms:
        e, lo, hi = pm[m]["vs_gp_ei_pp"][:3]
        lines.append(f"- {label(m)}: {pm[m]['by_gen'][0]:.3f} -> {pm[m]['final_score']:.3f} "
                     f"({e:+.1f} pts vs textbook Bayesian optimization, 95% CI {lo:+.1f} to {hi:+.1f})")
    lines += ["", "Every trial replays a recorded training result, so anyone can rerun this on a laptop. "
              "Code, every rewrite and every rejection: [REPRO LINK]"]
    out.append("```\n" + "\n".join(lines) + "\n```\n")
    return out
