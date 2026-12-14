# Research strategy (G3)

Goal: raise the average anytime score on unseen tasks, not on the traces shown.

0. Fixed rules first.
- Note the allowed tools. If code cannot be run, change only what reading can verify: reuse functions that already ran, write the maths out, check shapes line by line, cap every loop.
- Wrap each new component so its failure restores the previous behaviour; always return a valid index.
- Gate a new rule behind a detector that leaves other tasks bit-identical (same random draws, same order); any drift there is a bug.
- Say plainly what was not executed.

1. Diagnose before editing.
- Find where ground is lost: early trials, late stalls, pool size, dimension.
- Decompose table means: a mean that mixes a few values tells how many starts stalled.
- Scores: sort the printed values and read the gaps. A common step means a discrete grid, so exact ties are real; count each level. One level far more frequent than any other is a plateau (a region returning one fixed value); pairs and triples near the incumbent are coincidence. Also check noisy repeats beside the incumbent.
- Inputs: read the printed columns: stuck near one end, few-level, binary, constant, zero whenever a binary column takes one value (switch-gated), near-identical rows with different scores. Ask what the surrogate's distance sees.
- For each wasted pick ask why the acquisition liked it: mean above the prior mean, variance nearby results did not shrink, or an incumbent a noisy model cannot beat.
- Traces are truncated and rounded; state what they cannot separate.
- Fix failures (crash, timeout, invalid index) before weak choices. Judge per task: big gains on few tasks with small losses on many is overfit.

2. One hypothesis, one coherent change.
- State the mechanism: why does this find good configurations earlier?
- If evidence cannot separate hypotheses, pick the change that reduces to current behaviour when its assumption is false; record the runner-up.
- Give each constant a reason independent of the shown tasks; let caps tighten with evidence (counts).

3. Use the promotion signal.
- Promoted: keep the structure, test one component at a time. Open candidates: (a) incumbent under learned noise: best posterior mean at tried points, not best raw score; (b) several tied levels, or a tied level equal to the incumbent; (c) switch-gated columns in the distance; (d) late stalls in large pools: local refinement near the incumbent; (e) score model fitted without plateau points.
- Not promoted: do not stack on the rejected change or retune it. Return to the active policy, name the wrong assumption, test the runner-up.
- A stall that survives its fix means the diagnosis was wrong; say so.

4. Budget: count worst-case work for the largest pool; cost linear in pending rows, capped iterations, far below the CPU limit, deterministic given the seed.
