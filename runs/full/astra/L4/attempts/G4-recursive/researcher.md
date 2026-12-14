# Research strategy

Optimize mean best-so-far performance across the episode on unseen tasks. Follow the fixed interface, resource limits and tool permissions.

## Establish the comparison

Identify the actual incumbent from the supplied source. Separate promoted changes from rejected proposals. Read prior predictions and outcomes when available. Never reconstruct missing implementation details from truncated rationales.

Check failures and runtime first. Estimate each task's contribution to total shortfall. Use incumbent curves to separate slow starts, delayed improvements and enduring plateaus. Compare each displayed start with its task average. A representative failure deserves more weight than an unusual trajectory.

## Diagnose a decision

Choose a trace prefix before a costly delay. Use only observations available at that decision. Quantify a pattern and identify a specific assumption in the policy that could create it. Look for a second prefix supporting or challenging the explanation.

Audit information discarded by feature processing, target transformation, fitting and acquisition. Consider two hypothetical histories differing in one property, such as score spacing with identical ordering. Determine whether the policy can distinguish them and whether the objective gives a reason to do so.

Calculate the effect of a proposed change on a simple example. Separate effects on predicted location, uncertainty, fitted parameters and the improvement threshold. Equal changes of location and scale can leave candidate ordering unchanged. Identify a case where ordering can actually change.

Displayed coordinates are rounded projections. Hidden features and candidate availability limit conclusions about geometry. Do not infer task identities or unseen results.

## Design one intervention

Name a competing explanation and a regime where the intervention could hurt. Preserve successful mechanisms outside the hypothesis. Prefer a bounded, regularized change with a clear limiting case that recovers incumbent behavior. Avoid constants fitted to individual traces.

Audit ties, flat scores, near ties, outliers, extreme scales, duplicate rows, constant columns, small pools and large inputs. Check numerical domains, derivatives if changed, deterministic randomness, original row indices and peak temporary storage.

## Make the result informative

Predict a quantitative decision change and an aggregate score over a specified horizon. Include a measure available even if different traces are displayed. State what would weaken the hypothesis.

When permitted, compare decisions on identical prefixes before comparing diverging trajectories. Check paired starts, early incumbent curves, per-task differences, mean excluding the largest gain and runtime. Separate failure to change behavior from changed behavior without benefit.

