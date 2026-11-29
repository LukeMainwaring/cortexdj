# 03: How small-sample studies compare models honestly

**Type:** research
**Status:** resolved

## Question

When several models are compared on the same cross-validation folds and the best one's score is then reported, how do careful small-sample studies keep that reported number honest? The setting: 32 participants, 40 trials each, one model per participant, stratified 5-fold by trial, balanced accuracy averaged over participants. Cover nested cross-validation, a held-out set of trials or of participants, repeated cross-validation, and paired tests across participants (which test, and what its assumptions need from 32 paired differences). For each: what it costs in data and runs at this size, how much optimism it removes when only a handful of candidates are compared, and what EEG decoding and general machine-learning methodology sources recommend.

## Answer

Resolved 2026-11-23. Full note: `docs/research/honest-model-comparison-on-small-samples.md` on branch `refs/heads/research/honest-model-comparison-on-small-samples` (commit e59b1a3, pushed, never merged). Nothing was trained; every figure for our setting is arithmetic or simulation from 0.583 ± 0.053.

- **How big the problem is:** with 2 to 5 declared candidates and a mean over 32 independent participants, picking the best inflates the gain by about 0.002 to 0.012 when none is truly better, against the 0.03 bar. The note's own arithmetic, not a measurement. Every informal try counts as a candidate.
- **Nested folds over trials:** removes that optimism, but inner models train on 24 trials instead of 32, at about 640 fits a candidate.
- **Nested over participants:** each participant is scored by the model that won on the other participants. Removes the same bias with no extra fits and no trials given up. The note built this from Cawley and Talbot's principle; no source describes it as such.
- **A held-out set:** the cleanest claim and the weakest measurement. Eight held-out trials a participant puts the standard error of the mean at about 0.02 to 0.03 (about 0.009 today). Eight held-out participants confirm a 0.03 gain only if the spread of paired differences is about 0.03 or less.
- **Repeated folds:** costs only compute and removes no selection bias. It averages out the luck of one partition per participant, which sharpens the paired test.
- **The paired test:** one number per participant, never folds or windows. An exact one-sided Wilcoxon signed-rank on the 32 differences, each candidate against the linear classifier, Holm-corrected. A paired t-test is also defensible at 32. Report the mean difference and its interval beside it.
- **A test alone is too lenient:** with 32 differences a gain of about 0.009 can pass at 5%, so a rule needs the test and the margin together.
- **Shortlist A:** candidates declared up front (five at most, default settings), the same folds, every candidate reported, Holm-corrected Wilcoxon against the linear classifier, and the headline taken from the participant-nested estimate.
- **Shortlist B:** A plus a set of participants locked away for one final confirmation. Worth it only if the spread of paired differences turns out small.
- **Not verified:** the spread of paired differences across participants is unmeasured, and everything above depends on it; ticket 01 or the comparison run supplies it. Several sources were read through a fetch summary or an earlier version, and no DEAP emotion papers were surveyed for their comparison protocols; the note lists which.

## Comments
