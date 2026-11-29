# 02: What trial-safe work says about bigger models on band features

**Type:** research
**Status:** resolved

## Question

On differential-entropy or other band-power features of EEG, with a within-subject split that keeps a trial's windows on one side and only tens of training trials per person, which models beat a linear classifier, and by how much? Cover small MLPs and any other model that reads one window's feature vector and could be written as a torch module. For each: the reported gain over linear on a trial-safe split (DEAP first, SEED and similar where DEAP has nothing), the regularization that made it work at that sample size (dropout, weight decay, width, early stopping), and whether the result came from a leaking window-level split. Say plainly if the honest answer is "nothing reliably beats linear here".

## Answer

Resolved 2026-11-23. Full note: `docs/research/bigger-models-on-band-features.md` on branch `refs/heads/research/bigger-models-on-band-features` (commit 12fe5da, pushed, never merged). No model was trained.

- **Verdict:** nothing reliably beats a simple classifier on DEAP at this sample size. The only trial-safe DEAP comparison of feature-vector models is LibEER (arXiv 2410.09767v3; 24/8/8 trials, differential entropy, epoch picked on validation trials). Its best macro-F1 gain over the SVM is +2.0 on arousal and +1.7 on valence, with a 14 to 20 point spread across participants, and more than half the bigger models score below the SVM.
- **MLP family on DEAP:** the deep belief network (300 and 400 hidden units) scores -1.1 and -0.7 macro-F1 against the SVM; the domain-alignment MLPs (DAN, DANN) score -4.7 to +1.2.
- **Graph convolutions over channels by bands (DGCNN, GCBNet):** the only family with a repeatable gain, and only on SEED-type data: +4.6 to +7.5 accuracy on SEED and SEED-IV, but -0.7 to +2.0 macro-F1 on DEAP.
- **The classic "deep beats linear" result is small and did not reproduce.** Zheng and Lu 2015 (SEED, 9 training and 6 test trials) report the network at 86.08 against a linear SVM at 83.99 and logistic regression at 82.70; LibEER reproduced the network at 81.18.
- **Leaking or unstated splits:** an MLP on exactly our input shape reports 94% F1 under 5-fold over windows (CEUR-WS Vol-3368). torcheeg's `KFoldGroupbyTrial` splits inside each trial despite its name.
- **Regularization:** no source shows a recipe that makes a bigger model win here. The trial-safe runs used dropout 0.5 to 0.7 on the last layer, AdamW weight decay 1e-4, one or two layers of 64 to 400 units, and an epoch picked on validation trials. That early stopping was worth 1 to 3 points on average, inside a spread of about 20, and costs a fifth of the trials.
- **Against the 0.03 bar:** the reported DEAP gains (0 to 2 points) are below it.
- **Not verified:** no source compares a plain MLP with a linear model on DEAP band features under a trial-safe split, so the MLP conclusion is by proxy. LibEER's baseline is an untuned RBF SVM, not linear; it reports accuracy and macro-F1, not balanced accuracy; and its features are 1-second, five-band and smoothed across windows, so its numbers do not line up with 0.583. No source reports a paired test. The note lists the rest.

## Comments
