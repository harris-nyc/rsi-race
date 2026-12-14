# The RSI Race

**Can a frontier model improve its own ML research agent, generation after generation?**

Four models each got the same deliberately weak hyperparameter-search agent and rewrote it 5 times in a row. Every generation the model rewrites two things: the agent's code (`policy.py`) and a short instruction file (`researcher.md`) that the *next* generation must follow. A rewrite survives only if it beats its parent on held-out tasks. Model weights never change: this is agent-level recursive self-improvement, not training.

- **Contestants:** GPT-6.3 Astra (Codex CLI), Gemini 4 Neon (Antigravity CLI), Claude Opus 5.5 and Claude Fable 5.2 (Claude Code). Each CLI at its "high" effort, text only (any tool call disqualifies an attempt; none happened).
- **Scale:** 4 models × 5 independent lineages × 5 generations = **100 self-rewrites**, 50 of which survived.
- **Benchmark:** [HPO-B](https://github.com/machinelearningnuremberg/HPO-B) recorded results. Every "trial" replays a training result that was already measured, so nothing is trained and the whole race reruns on a laptop.

## Results (82 held-out tasks, scored once at the end)

| # | Model | Start → final | vs textbook Bayesian optimization (GP-EI), 95% CI |
|---|---|---|---|
| 1 | **Gemini 4 Neon** | 0.890 → **0.932** | **+2.0 pts** [+1.1, +3.0] |
| 2–4 (tied) | Claude Fable 5.2 | 0.890 → 0.924 | +1.3 pts [+0.2, +2.2] |
| 2–4 (tied) | Claude Opus 5.5 | 0.890 → 0.924 | +1.2 pts [+0.2, +2.2] |
| 2–4 (tied) | GPT-6.3 Astra | 0.890 → 0.921 | +1.0 pts [−0.1, +1.9] |

Score = mean normalized best-so-far over 25 decisions (1.0 = the best configuration in the table on every trial). Intervals come from a two-level bootstrap over datasets and lineages.

- **Neon wins.** It is ahead of each rival in 97–98% of bootstrap resamples (gaps of +0.8 to +1.1 pts).
- **Fable, Opus and Astra are statistically tied** (head-to-head shares of 50–70%).
- **Every model's first rewrite reinvented Bayesian optimization.** All 20 lineages wrote a Gaussian-process optimizer at generation 1 (19 of 20 with expected improvement), gaining 2.3–3.2 pts in one step.
- **Compute was not equal.** At each CLI's "high" effort, Neon averaged ~78k output tokens per rewrite (67k thinking), Fable ~38k, Opus ~22k, Astra ~8k.
- **Out of domain, the lead disappears.** On Quick-Tune (Arango et al., ICLR 2024; 86 tasks, never seen during the race), every final agent still beats the starting agent, but all four land about level with GP-EI (Opus 0.873, Astra 0.871, Neon 0.870, Fable 0.868; GP-EI 0.873).
- **Real-GPU sanity check.** 112 GPT training recipes × 90 s each on one H100 (via [neon-autoresearch](https://github.com/harris-nyc/neon-autoresearch)). Given 5 starts + 15 picks, every agent found the best recipe (1.1279 bpb). That space was too easy to separate them.

Full numbers: `runs/full/report.md`, `runs/full/analysis.json`, `runs/full/results.json`. Charts: `runs/full/viewer.html` (open in a browser). Every request, reply, rewrite, rejection and score: `runs/full/<model>/L<n>/attempts/`.

## Protocol

- **Splits** (disjoint by OpenML dataset): 12 practice tasks (models see per-task traces), 30 selection tasks (decide promotion; models only see "promoted / rejected"), 82 test tasks (opened once, after every run finished).
- **Budget:** 5 shared warm-start results + 25 decisions per episode, 3 starts per task. Fixed before any model call by a pre-declared headroom rule.
- **Promotion:** valid on every selection episode and better than the parent by > 0.001.
- **Starting agent (G0):** 1-nearest-neighbour greedy + 10% random, chosen to start below GP-EI.
- **Sandbox:** model code runs in a fresh process per episode with no network, no file access and 1 s CPU per decision.
- **Same prompt for everyone:** the G1 request was byte-identical across models.

## Everything that changed, and other things you should know

All changes below were made before the test split was opened; dated comments are in `configs/`.

1. Two pilot runs were discarded (`runs/discarded-pilot-v1`, `-v2`) because length caps threw away whole turns. Over-long explanation fields are now trimmed and flagged instead.
2. Lineages were raised from 3 to 5 after the pilot (selection split only) showed lineage-to-lineage swings as large as the model gaps.
3. The policy length cap was raised from 20k to 40k characters after pilot v2. Neon writes the longest policies (24–28k for 4 of its 5 finals; no other final exceeds 16.2k).
4. The per-request timeout was raised from 10 to 30 minutes mid-run because Neon's replies (median 8.3 min) were hitting it. Timed-out, quota-blocked and out-of-credit requests were re-sent and never scored.
5. One Neon attempt was invalid (policy over 40k characters). Two scored agents failed part of the test split; those failures count against them.
6. Codex and Antigravity do not report which model served a request, so for Astra and Neon the requested model is not independently confirmed.
7. There is no fixed-instruction control arm, so gains in generations 2–5 can't be attributed specifically to the self-written instructions.

## Reproduce

```bash
make setup && source .venv/bin/activate
make data        # downloads HPO-B (261 MB, SHA-256 checked) + Quick-Tune and builds tables
make test        # no model calls
```

Re-scoring is `make score-full` (CPU only, a few hours on a laptop). Running the race yourself needs the three CLIs signed in (`make doctor`, `make probe`, then `make full-lab LIVE=1 MODELS=<astra|fable|opus|neon>`).

## Data and licences

HPO-B (MIT) and Quick-Tune data are downloaded and checksum-verified by `make data`, never redistributed here. Code in this repo is MIT-licensed.
