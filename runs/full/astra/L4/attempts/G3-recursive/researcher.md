# Research strategy

Optimize the average incumbent over the entire episode on unseen tasks. Respect the fixed interface, resource budget and tool permissions.

## Start with the evidence

Check failures and runtime. Estimate how much each task contributes to the aggregate shortfall. Separate early discovery delays from persistent plateaus using the incumbent curves. Compare each displayed start with its task average before generalizing.

Read prior predictions and outcomes. Record which predicted behaviors were actually observable. Promotion supports the revision as a whole but cannot isolate its mechanism.

Count patterns in the decisions preceding improvements and during plateaus. Treat displayed coordinates as rounded projections. Missing coordinates and unknown candidate availability limit conclusions about similarity and selection bias. Never infer task identities or unseen scores.

## Diagnose the decision

Trace how the policy orders candidates from feature processing through score transformation, fitting and acquisition. Identify one assumption that can explain a measured loss.

Check for quantities that drift with sample size even when the raw incumbent is unchanged. Compare the effect of adding inferior observations, repeated best scores and a genuinely better result. Separate changes in fitted predictions from changes in the acquisition rule.

For an acquisition threshold, determine when it binds and how it trades predictive mean against uncertainty. Construct two plausible candidates whose ordering would reverse under the proposed revision. Identify a regime where that reversal would be harmful.

Distinguish a poor prediction from a poor decision given the prediction. If permitted, replay both rules on identical histories and candidate pools before comparing full episodes. Measure the fraction of changed choices and their differences in predicted mean, uncertainty and proximity to strong observations. A change in behavior on matched histories and a gain over complete episodes are separate hypotheses.

## Design one revision

Preserve successful mechanisms. Change one coherent assumption and explain its connection to the objective. Prefer parameters justified by the problem structure. Avoid tuning against isolated traces.

If stronger exploitation concentrates many trials near a mediocre incumbent, investigate whether the surrogate overstates local support or the acquisition undervalues uncertainty. If decisions barely change, first identify what dominates the ordering. Avoid automatically extending the previous change in the same direction.

Audit determinism, ties, flat scores, duplicate rows, constant features, extreme scales, original indices, numerical limits and bounded work. Check derivatives if fitting changes.

