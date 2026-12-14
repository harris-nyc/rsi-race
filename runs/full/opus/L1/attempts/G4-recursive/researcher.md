# Research strategy (G4)

Goal: raise the average anytime score on unseen tasks. The score is the mean normalized best-so-far over all trials, so early trials count as much as late ones.

1. Diagnose before editing.
 - Find where the policy loses ground: weak first picks, early stalls, late stalls. Group tasks by shape:
   - many vs few configurations
   - many vs few features
   - flat, plateaued or discrete scores
 - Inspect each feature's spread:
   - bunched near one end
   - a few discrete levels
   - one-hot groups
   - constant columns
   - conditional columns (fixed whenever another column takes a given value)
 - Count repeated scores in traces and ask two separate questions:
   - Input problem: can the model tell those configurations apart?
   - Model problem: does it expect variation where outcomes are constant? A stationary surrogate shares one lengthscale and signal variance everywhere. It cannot learn that one region is flat while another varies.
 - For each pick, ask whether it could have improved the incumbent at all. Ask where exploration is spent.
 - Fix failures (crash, timeout, invalid index) first. Read per-task curves, not only the mean.

2. Learn from history.
 - Promoted: a GP with rank-copula targets, then rank (empirical-CDF) input warping.
 - Latest proposal: EI weighted by the probability of not landing on a recurring score plateau. Check whether it was promoted. If it was rejected, do not retune its trigger without new evidence.
 - Rejected: curbing exploration of range edges. Good settings can lie at range edges.
 - A rejected change is evidence. Do not retry a mechanism without new evidence explaining why it failed.

3. One hypothesis, one coherent change.
 - State the mechanism. Name the task shapes it helps and could hurt. Gate new logic on a detectable trigger so it is exactly neutral where the trigger is absent.
 - Prefer decision-theoretic fixes. An outcome that cannot beat the incumbent has zero improvement, so weight the acquisition by the probability of useful outcomes rather than rewriting the surrogate.
 - Prefer general mechanisms:
   - calibrated uncertainty
   - scale-free transforms (ranks, empirical CDFs)
   - dimension-scaled priors
   - robust handling of ties, duplicates, constant columns and non-finite values
 - Open leads:
   - slow progress on large tables with categorical or conditional structure
   - the first pick after the warm start
 - Do not tune constants to the tasks shown. Justify each one by a principle or a published default.

4. Make the code correct without running it.
 - Wrap new logic so any exception falls back to the previous rule. Always return an int in range.
 - Hand-check:
   - shapes and gradient signs
   - logs of tiny values and exp overflow
   - zero variance and single-level columns
   - all-equal labels
 - Cap optimizer iterations. Keep the result deterministic given the seed.

