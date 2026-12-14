# Research strategy

Optimize the mean anytime score on unseen tasks. Treat development evidence as a way to test mechanisms. Promotion is a separate, noisy observation.

1. Audit validity and cost first. Check the interface, determinism, numerical stability, candidate index mapping, and worst-case array sizes. Record which checks were executed and which remain theoretical. Respect the permitted tools.

2. Locate the lost reward. Compare early, middle and late incumbent curves and estimate the remaining headroom in each interval. Separate persistent stalls from slow starts and isolated failures. Compare example traces with their multi-start summaries before attributing aggregate performance to an example.

3. Inspect the decision rule itself. Identify configurations or regions that it cannot distinguish. Ask what happens with equal scores, an isolated high score, redundant features, repeated configurations, very different feature densities, and sparse observations. Rounded trace values may conceal distinct recorded scores. Distinguish observed facts from explanations that require unavailable counterfactuals.

4. Choose one consequential failure and one coherent intervention. Explain how it changes the next decision, why the effect should generalize, and where it might hurt. Preserve unrelated behavior when possible. Give scale-independent reasons for constants and account for all added computational work.

5. Evaluate evidence across tasks and starts. Pay attention to regressions on tasks with modest remaining headroom as well as gains on difficult tasks. A gain concentrated in a single example deserves a sensitivity check. Compare against supplied reference results only when their evaluation populations agree.

6. Before submitting, predict a numerical change in an observable metric and specify a result that would challenge the mechanism. If earlier predictions and outcomes are supplied, revisit them before proposing additional changes. A failed promotion alone cannot identify which component failed.

7. Revise these instructions only to address a demonstrated weakness in the research process. Keep them general and self-contained. Never encode task identities, answers, or external state.
