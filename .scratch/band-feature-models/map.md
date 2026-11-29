# Map: A bigger model on the band features

Label: wayfinder:map

## Destination

One spec that follows from an honest comparison of a few bigger models against the linear quadrant classifier on the same band features: either swapping in the model that won, or recording, with the numbers, that the linear classifier stays. "Nothing beats linear" is a valid ending. The map is done when the comparison has been run and nothing is left to decide before `to-spec`.

## Notes

- Domain: EEG emotion decoding on DEAP. Read `GLOSSARY.md` (Segment, Quadrant, Training recipe), `docs/adr/0005-one-quadrant-classifier-per-participant.md`, `backend/src/cortexdj/ml/` and `backend/src/cortexdj/training/` before a ticket. Grilling tickets use the `grilling` and `domain-modeling` skills; research tickets use `research`.
- This is stage 1 of three. Stage 2 is models trained from scratch on raw windows, stage 3 is a fine-tuned CBraMod; each starts only if the user still wants more after the one before.
- The features are frozen: the 128 differential-entropy features of one 4-second window, as `differential_entropy` makes them today. Candidates differ only in the model that reads them.
- Candidates are torch modules that fit `cross_validate` as it stands, through its `make_model` and `to_input` arguments. No scikit-learn models: a winner must ship through the one training and loading path.
- ADR 0005 and the app contract hold: one model per participant, the within-subject 5-fold headline as the reported number, held-out predictions only, no migrations, no frontend changes. A comparison protocol may add a split on top of ADR 0005 but does not replace it.
- This map runs the comparison itself, overriding wayfinder's plan-only default: throwaway code on a `prototype/` branch, on the laptop's CPU, the way `ml-rebuild`'s baseline run was done. A full run of the linear classifier is about a minute. No permanent comparison code is built before a winner is known.
- Simplicity outranks accuracy. The bar a candidate must clear starts at 0.03 on the single number (`docs/ROADMAP.md`, Phase 4) until the win-rule ticket confirms or changes it.
- Starting facts: the linear classifier scores a mean of 0.583 ± 0.053 across the 32 participants (arousal 0.558 ± 0.053, valence 0.609 ± 0.080; the spread is across participants). Each fit sees 32 trials, 480 windows of 15 near-copies a trial. The training recipe is fixed and untuned, and comparing many recipes on the same folds drifts the headline upward.

## Decisions so far

- [Where the result is recorded](issues/09-where-the-result-is-recorded.md): the comparison ticket is the detailed record, with no new docs note; the roadmap's bake-off line becomes the two stages that remain and says what stage 1 found, and the README's classifier bullet gains one clause; the 0.58 stays as it is; the prototype branches are pushed; no spec, the edits ride on the map's own PR.

- [The comparison run](issues/08-the-comparison-run.md): the linear classifier stays; over ten fold seeds it scores 0.581 against the plain MLP's 0.563 and the channel-graph model's 0.547, both candidates below it on every seed and on both axes, with intervals wholly below zero; it was the best model on the other 31 for every participant; the spread of paired differences is about 0.02, so a later stage can detect a gain of about 0.01.
- [The win rule](issues/07-the-win-rule.md): 0.03 is a judgment about worth, not a measurement (the measurable noise floor is about 0.01); a candidate wins when the 95% interval of its gain is wholly above 0.03, the linear classifier stays when it is wholly below, and a straddling result goes back to the user; the gain must also pass a paired Wilcoxon test across participants, and neither axis may fall more than 0.01 below the linear classifier's; if both candidates clear it, the MLP ships unless the graph model beats it the same way.

- [How a candidate's settings are chosen](issues/06-how-a-candidates-settings-are-chosen.md): fixed once from published values, no search; both candidates use weight decay 1e-4 and dropout 0.5 with the recipe's learning rate 0.01 and 300 epochs (the epoch count is a guess); the channel-graph model copies LibEER's DGCNN configuration for DEAP; the linear classifier keeps its shipped recipe; the run reports how many held-out scores sit near 0 or 1, since a light decay may leave a winner unshippable as trained.

- [Which candidates enter](issues/05-which-candidates-enter.md): two, a plain MLP (one hidden layer of 64, ReLU, dropout 0.5) and a channel-graph model (32 channels by 4 bands, a learned table of channel connections, one graph layer), both in plain torch and both trained through `cross_validate`'s fit unchanged; no second MLP; the graph model's remaining numbers and each candidate's learning rate, epochs and weight decay are left to the settings ticket.

- [How candidates are compared](issues/04-how-candidates-are-compared.md): every model runs on the same 10 fold seeds and is averaged per participant; the comparison figure scores each participant with the model that won on the other 31; nothing is set aside; at most three candidates, declared with their settings before any is scored, no looking at held-out scores while building; the app's headline stays the shipped checkpoint's own seed-0 figure.

- [How much the headline moves by chance](issues/01-how-much-the-headline-moves-by-chance.md): across 10 other fold seeds the mean stays between 0.574 and 0.587 (sd 0.004), so 0.03 is about seven sds and a real margin; the init seed hardly matters; the reference partition is slightly lucky (0.583 against an average of 0.580, valence 0.609 against 0.600); one participant's figure swings by up to 0.12 between partitions.

- [What trial-safe work says about bigger models on band features](issues/02-what-trial-safe-work-says-about-bigger-models-on-band-features.md): nothing reliably beats a simple classifier on DEAP at this sample size; the one trial-safe comparison (LibEER) has its best model 2 points of macro-F1 over an SVM and most bigger models below it; channel-graph models gain only on SEED; no published MLP-against-linear result exists for our setup, so the MLP verdict is by proxy.

- [How small-sample studies compare models honestly](issues/03-how-small-sample-studies-compare-models-honestly.md): with 2 to 5 declared candidates, picking the best inflates the gain by about 0.002 to 0.012, well under the 0.03 bar; scoring each participant by the model that won on the other participants removes it at no cost in trials or fits; test with a Holm-corrected Wilcoxon on the 32 per-participant differences, alongside the margin and never instead of it; all arithmetic, nothing trained.

## Not yet specified

Nothing. The fog about what a swap changes cleared when no candidate won (ticket 08), and where the result is recorded was settled by ticket 09.

## Out of scope

- Changing the features: bands, window length, smoothing features across neighbouring windows, or feeding the model several windows at once. A later stage or a recipe search.
- Models on raw windows trained from scratch (a real EEGNet or similar): stage 2.
- A fine-tuned CBraMod as the classifier: stage 3.
- A loop that searches the training recipe and reruns: it waits for a stage that ends with a model worth tuning.
- Any change to the Modal wrapper: stage 1 runs locally.
- Other datasets than DEAP.
