# The RSI Race — results

Agent-level recursive self-improvement: each model redesigned the same ML research agent 5 times in a row, each time following the redesign instructions its previous accepted version wrote. Model weights never change. Benchmark: **hpob** recorded results (every trial replays a result that was already measured; nothing is trained). 82 held-out tasks from 45 datasets; 5 shared warm-start results + 25 decisions; 3 starts per task. Intervals resample datasets and lineages.

Headline rule (fixed before the run): **both**.

## Reference points (held-out)

| Policy | Score |
|---|---:|
| G0 (shared start) | 0.8902 |
| random (frozen baseline) | 0.8788 |
| extratrees_ucb (frozen baseline) | 0.8907 |
| gp_ei (frozen baseline) | 0.9115 |

## Ranking (final agent after G5)

| # | Model | G0 → G1 → … → G5 (mean of lineages) | Final | Gain vs G0 | vs GP-EI | Tasks beating GP-EI (W/T/L) | Promotions / attempts | Self-written instructions used | Invalid / tool violations |
|---|---|---|---:|---|---|---|---|---|---|
| 1 | Gemini 4 Neon | 0.890 → 0.923 → 0.925 → 0.928 → 0.930 → 0.932 | 0.9319 | +4.17 pts [95% CI +2.18, +6.29] | +2.05 pts [95% CI +1.07, +2.98] | 61/2/19 | 13/25 | 20 | 1 / 0 |
| 2 | Claude Fable 5.2 | 0.890 → 0.919 → 0.921 → 0.923 → 0.924 → 0.924 | 0.9240 | +3.38 pts [95% CI +1.41, +5.49] | +1.25 pts [95% CI +0.21, +2.24] | 53/2/27 | 10/25 | 20 | 0 / 0 |
| 3 | Claude Opus 5.5 | 0.890 → 0.908 → 0.916 → 0.918 → 0.920 → 0.924 | 0.9237 | +3.35 pts [95% CI +1.62, +5.35] | +1.23 pts [95% CI +0.24, +2.16] | 52/2/28 | 16/25 | 19 | 0 / 0 |
| 4 | GPT-6.3 Astra | 0.890 → 0.920 → 0.922 → 0.922 → 0.921 → 0.921 | 0.9213 | +3.11 pts [95% CI +1.20, +5.28] | +0.99 pts [95% CI -0.08, +1.89] | 52/2/28 | 11/25 | 20 | 0 / 0 |

Pairwise gaps in final score (points, 95% CI, share of resamples where the first model is ahead):

- Gemini 4 Neon vs Claude Fable 5.2: +0.79 [-0.07, +1.87], ahead in 97%
- Gemini 4 Neon vs Claude Opus 5.5: +0.82 [+0.05, +1.82], ahead in 98%
- Gemini 4 Neon vs GPT-6.3 Astra: +1.06 [+0.07, +2.43], ahead in 98%
- Claude Fable 5.2 vs Claude Opus 5.5: +0.03 [-0.83, +0.97], ahead in 50%
- Claude Fable 5.2 vs GPT-6.3 Astra: +0.27 [-0.63, +1.44], ahead in 68%
- Claude Opus 5.5 vs GPT-6.3 Astra: +0.24 [-0.52, +1.24], ahead in 70%

## Lineages

| Lineage | G0 → G5 | Promotions | Self-written instructions used | Invalid/refused | Tool calls | Model switch | Client time |
|---|---|---|---|---|---|---|---|
| astra/L0 | 0.890 → 0.919 → 0.928 → 0.928 → 0.927 → 0.927 | 3 | 4 | 0 | 0 | no | 651s |
| astra/L1 | 0.890 → 0.917 → 0.917 → 0.918 → 0.918 → 0.918 | 2 | 4 | 0 | 0 | no | 706s |
| astra/L2 | 0.890 → 0.915 → 0.915 → 0.915 → 0.915 → 0.915 | 1 | 4 | 0 | 0 | no | 855s |
| astra/L3 | 0.890 → 0.926 → 0.926 → 0.925 → 0.925 → 0.925 | 3 | 4 | 0 | 0 | no | 813s |
| astra/L4 | 0.890 → 0.921 → 0.921 → 0.921 → 0.921 → 0.921 | 2 | 4 | 0 | 0 | no | 731s |
| fable/L0 | 0.890 → 0.922 → 0.922 → 0.922 → 0.922 → 0.922 | 1 | 4 | 0 | 0 | no | 1814s |
| fable/L1 | 0.890 → 0.916 → 0.924 → 0.924 → 0.924 → 0.924 | 3 | 4 | 0 | 0 | no | 1677s |
| fable/L2 | 0.890 → 0.917 → 0.917 → 0.917 → 0.917 → 0.917 | 1 | 4 | 0 | 0 | no | 2102s |
| fable/L3 | 0.890 → 0.919 → 0.922 → 0.922 → 0.922 → 0.922 | 2 | 4 | 0 | 0 | no | 1971s |
| fable/L4 | 0.890 → 0.922 → 0.922 → 0.929 → 0.935 → 0.935 | 3 | 4 | 0 | 0 | no | 1803s |
| neon/L0 | 0.890 → 0.928 → 0.933 → 0.933 → 0.933 → 0.939 | 3 | 4 | 0 | 0 | no | 2626s |
| neon/L1 | 0.890 → 0.917 → 0.919 → 0.928 → 0.928 → 0.928 | 3 | 4 | 0 | 0 | no | 2541s |
| neon/L2 | 0.890 → 0.928 → 0.928 → 0.928 → 0.928 → 0.933 | 2 | 4 | 0 | 0 | no | 2744s |
| neon/L3 | 0.890 → 0.920 → 0.926 → 0.926 → 0.926 → 0.926 | 2 | 4 | 1 | 0 | no | 2417s |
| neon/L4 | 0.890 → 0.920 → 0.920 → 0.927 → 0.934 → 0.934 | 3 | 4 | 0 | 0 | no | 2353s |
| opus/L0 | 0.890 → 0.914 → 0.921 → 0.921 → 0.921 → 0.926 | 4 | 4 | 0 | 0 | no | 909s |
| opus/L1 | 0.890 → 0.907 → 0.907 → 0.914 → 0.914 → 0.919 | 3 | 4 | 0 | 0 | no | 1235s |
| opus/L2 | 0.890 → 0.890 → 0.916 → 0.919 → 0.923 → 0.925 | 4 | 3 | 0 | 0 | no | 920s |
| opus/L3 | 0.890 → 0.918 → 0.922 → 0.922 → 0.922 → 0.930 | 3 | 4 | 0 | 0 | no | 981s |
| opus/L4 | 0.890 → 0.912 → 0.912 → 0.912 → 0.919 → 0.919 | 2 | 4 | 0 | 0 | no | 914s |

Attempt outcomes: astra/L0: G1-recursive=promoted, G2-recursive=promoted, G3-recursive=rejected, G4-recursive=promoted, G5-recursive=rejected; astra/L1: G1-recursive=promoted, G2-recursive=rejected, G3-recursive=promoted, G4-recursive=rejected, G5-recursive=rejected; astra/L2: G1-recursive=promoted, G2-recursive=rejected, G3-recursive=rejected, G4-recursive=rejected, G5-recursive=rejected; astra/L3: G1-recursive=promoted, G2-recursive=promoted, G3-recursive=promoted, G4-recursive=rejected, G5-recursive=rejected; astra/L4: G1-recursive=promoted, G2-recursive=promoted, G3-recursive=rejected, G4-recursive=rejected, G5-recursive=rejected; fable/L0: G1-recursive=promoted, G2-recursive=rejected, G3-recursive=rejected, G4-recursive=rejected, G5-recursive=rejected; fable/L1: G1-recursive=promoted, G2-recursive=promoted, G3-recursive=rejected, G4-recursive=promoted, G5-recursive=rejected; fable/L2: G1-recursive=promoted, G2-recursive=rejected, G3-recursive=rejected, G4-recursive=rejected, G5-recursive=rejected; fable/L3: G1-recursive=promoted, G2-recursive=promoted, G3-recursive=rejected, G4-recursive=rejected, G5-recursive=rejected; fable/L4: G1-recursive=promoted, G2-recursive=rejected, G3-recursive=promoted, G4-recursive=promoted, G5-recursive=rejected; neon/L0: G1-recursive=promoted, G2-recursive=promoted, G3-recursive=rejected, G4-recursive=rejected, G5-recursive=promoted; neon/L1: G1-recursive=promoted, G2-recursive=promoted, G3-recursive=promoted, G4-recursive=rejected, G5-recursive=rejected; neon/L2: G1-recursive=promoted, G2-recursive=rejected, G3-recursive=rejected, G4-recursive=rejected, G5-recursive=promoted; neon/L3: G1-recursive=promoted, G2-recursive=promoted, G3-recursive=rejected, G4-recursive=invalid, G5-recursive=rejected; neon/L4: G1-recursive=promoted, G2-recursive=rejected, G3-recursive=promoted, G4-recursive=promoted, G5-recursive=rejected; opus/L0: G1-recursive=promoted, G2-recursive=promoted, G3-recursive=promoted, G4-recursive=rejected, G5-recursive=promoted; opus/L1: G1-recursive=promoted, G2-recursive=rejected, G3-recursive=promoted, G4-recursive=rejected, G5-recursive=promoted; opus/L2: G1-recursive=rejected, G2-recursive=promoted, G3-recursive=promoted, G4-recursive=promoted, G5-recursive=promoted; opus/L3: G1-recursive=promoted, G2-recursive=promoted, G3-recursive=rejected, G4-recursive=rejected, G5-recursive=promoted; opus/L4: G1-recursive=promoted, G2-recursive=rejected, G3-recursive=rejected, G4-recursive=promoted, G5-recursive=rejected

## Out-of-domain check (quicktune-transfer, every eligible task)

- policy 46359d6fa9dc: 0.8646
- policy ee8ed1e5ee19: 0.8772
- policy 1b7ec4243c59: 0.8711
- policy 291d87c11404: 0.8717
- policy c52f268730d2: 0.8696
- policy 0e3154755d94: 0.8740
- policy a7167fffeab6: 0.8725
- policy 6ac1b72c1575: 0.8752
- policy 85d380aaf54f: 0.8632
- policy 17efdfa1cbc7: 0.8729
- policy 89bdc3c7552c: 0.8711
- policy eba8c36db4d0: 0.8745
- policy a52df5e362c0: 0.8721
- policy 6ec0645a1fef: 0.8726
- policy 0ac093793a6f: 0.8694
- policy 1a07a372f35d: 0.8635
- policy a50089967674: 0.8684
- policy eeb8ebcd27a7: 0.8674
- policy 97bd18b5d60b: 0.8654
- policy 54cd227f7ebb: 0.8635
- policy 5c9c756a851f: 0.8712
- random: 0.8597
- extratrees_ucb: 0.8654
- gp_ei: 0.8727
