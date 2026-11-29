# 04: How candidates are compared

**Type:** grilling
**Status:** resolved
**Blocked by:** 01, 03

## Question

What is the comparison protocol: on which trials or participants candidates are scored against the linear classifier, and on which the reported headline is scored, so that picking the best of several does not inflate it? ADR 0005's within-subject 5-fold headline stays the reported number; decide what is added on top (nested folds, held-out trials, held-out participants, repeated folds, or nothing because the candidates are few) and how many reruns a comparison takes, given how far the headline moves by chance.

## Answer

Resolved 2026-11-23, in a grilling session with the user.

- **Ten partitions, the same for every model.** The linear classifier and every candidate are run on fold seeds 0 to 9, with the init seed fixed. A participant's score for a model is the average of its 10 runs, and nothing is compared before that averaging. The partition is where the drift comes from (ticket 01), and seed 0 is slightly lucky for the linear classifier.
- **The comparison figure is nested over participants.** For each participant, look only at the other 31, find the model with the best single number on them, and take that model's score for this participant; then average over the 32. When one model wins whoever is left out, this equals its plain score; it drops only when the winner changes with who is left out, which is when the win is luck. The linear classifier is one of the models the selection picks among, and the selection is on the single number (the mean of arousal and valence balanced accuracy), as ADR 0005 says for comparing runs. These two points follow from the answers and were not asked separately.
- **No trials and no participants are set aside.** Nesting over trials would train on 24 trials instead of 32, and 8 locked-away participants are too few to confirm a 0.03 gain (ticket 03).
- **The app's headline does not change meaning.** It stays the shipped checkpoint's own 5-fold figure on fold seed 0, for whichever model ships, as ADR 0005 fixed it. The 10-seed nested figure decides the winner and is written down once in the comparison record, with a note that seed 0 runs about 0.003 above the 10-seed average for the linear classifier.
- **Declared up front.** The candidates and their settings are written down before any candidate is scored, three at most, and every one's result is reported.
- **No peeking.** While a candidate's code is being made to work, only training loss is looked at. Any run that looks at held-out scores counts as a candidate.
- **Described in plain words.** Scoring nested over participants is the research note's own construction from a published principle, so the record explains it and does not cite it as a standard method.
- **No ADR, no glossary term:** this is the protocol of one throwaway comparison, and ADR 0005 is unchanged.

## Comments
