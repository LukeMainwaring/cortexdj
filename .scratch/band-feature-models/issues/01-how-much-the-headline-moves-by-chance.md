# 01: How much the headline moves by chance

**Type:** task
**Status:** resolved

## Question

Rerun the linear quadrant classifier, unchanged, under other fold seeds and other init seeds, and report how far the three figures (arousal, valence, their mean, each averaged over the 32 participants) move from the reference run's 0.558, 0.609 and 0.583. Vary the fold seed alone, the init seed alone, and both, at least 10 values each. Report the range and standard deviation of each figure across reruns, and the same for the per-participant figures, so the comparison and the win rule can tell a real margin from drift.

Throwaway code on a `prototype/` branch that calls `train_participant` with a changed `TrainingRecipe`; `recipe.seed` drives both the folds and the init today, so the code has to separate them without changing `backend/src/cortexdj/`. Not the build.

## Answer

Resolved 2026-11-23. Code: `prototypes/band-feature-models/chance_drift.py` on branch `refs/heads/prototype/band-feature-models-chance-drift` (commit 58fe203, local only, never merged). Output: `evidence/chance-drift.log` and `evidence/chance-drift.json` (every run's per-participant figures). Run with `uv run --directory backend python ../prototypes/band-feature-models/chance_drift.py data/deap <out.json>`.

**Setup.** The linear classifier and its recipe unchanged, 31 full runs of 160 fits: the reference (fold seed 0, init seed 0), 10 other fold seeds with init 0, 10 other init seeds with fold 0, and 10 with both changed. The reference reproduces 0.558, 0.609 and 0.583.

Headline figures (each a mean over the 32 participants) across the 10 reruns of each kind:

| what changed | figure | min | max | mean | sd | furthest from reference |
|---|---|---|---|---|---|---|
| fold seed | arousal | 0.553 | 0.567 | 0.560 | 0.005 | 0.010 |
| fold seed | valence | 0.594 | 0.607 | 0.600 | 0.004 | 0.015 |
| fold seed | mean | 0.574 | 0.587 | 0.580 | 0.004 | 0.009 |
| init seed | arousal | 0.554 | 0.560 | 0.556 | 0.002 | 0.004 |
| init seed | valence | 0.608 | 0.610 | 0.609 | 0.001 | 0.001 |
| init seed | mean | 0.581 | 0.584 | 0.582 | 0.001 | 0.002 |
| both | arousal | 0.552 | 0.566 | 0.560 | 0.005 | 0.008 |
| both | valence | 0.592 | 0.607 | 0.600 | 0.004 | 0.017 |
| both | mean | 0.573 | 0.587 | 0.580 | 0.004 | 0.010 |

One participant's own figure across the 10 reruns:

| what changed | figure | sd, median participant | sd, worst participant | range, median | range, worst |
|---|---|---|---|---|---|
| fold seed | arousal | 0.024 | 0.042 | 0.077 | 0.152 |
| fold seed | valence | 0.018 | 0.042 | 0.062 | 0.159 |
| fold seed | mean | 0.016 | 0.035 | 0.052 | 0.123 |
| init seed | arousal | 0.004 | 0.009 | 0.015 | 0.032 |
| init seed | valence | 0.004 | 0.010 | 0.012 | 0.030 |
| init seed | mean | 0.003 | 0.005 | 0.009 | 0.021 |

- **The headline moves by about 0.004 (one sd) when the folds change, and 0.03 is about seven of those.** Across 10 other partitions the mean stayed between 0.574 and 0.587. A 0.03 gain is far outside drift; a 0.01 gain is not.
- **The init seed hardly matters** (sd 0.001 on the mean). The partition is the source of drift, so changing both looks the same as changing the folds alone.
- **The reference run is a slightly lucky partition.** Its mean of 0.583 sits 0.003 above the average of the other ten (0.580), and its valence of 0.609 is higher than all ten of them (average 0.600). The honest figure for this model is nearer 0.580, with valence nearer 0.600.
- **One participant's figure is much noisier than the headline**: a median sd of 0.016 on the mean, 0.035 for the worst, and a single participant's figure can swing by 0.12 between partitions. Nothing should be read off one participant from one partition.
- **What a paired difference has to stand out against:** the same model on two different partitions differs per participant with an sd of about 0.025 on the mean (0.036 arousal, 0.035 valence), which is a standard error of about 0.004 over 32 participants. Two models scored on the same folds share that partition, so their paired difference should be tighter than this; that is unmeasured until a second model is run.
- **Time:** 162 seconds for all 31 runs on one CPU thread (20 for features, about 4.6 a run).
- **Limits:** 10 seeds of each kind; the linear classifier only; the fold seed and init seed were separated by repeating `train_participant`'s few lines in the script, not by changing the training code.

## Comments
